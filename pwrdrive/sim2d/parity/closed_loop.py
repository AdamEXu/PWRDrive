"""The same waypoint follower drives the same trips in MuJoCo and in 2D.

Two robots cross the 2026 field from opposite ends, each through a trench or over a bump on either
side, to a pose on the far side. The follower sees its own true pose and nothing else, so the two
also run into each other; what differs between the simulators is only their physics.
"""

from __future__ import annotations

import math
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pwrdrive.sim2d.bumpers import BumperSim, load_field
from pwrdrive.sim2d.robots import load_robots

from .mujoco_ref import Touches, make_config
from .new import OURS
from .scenarios import DT, LENGTH, TRENCH_Y, VMAX, WIDTH, WMAX, Case

EPISODES = 60
LIMIT = 900  # ticks
REACH = 0.35  # m from a waypoint that counts as passed
ARRIVE = (0.10, math.radians(6.0), 0.30)  # m, rad, m/s
APART = 25  # ticks out of touch before the next touch is a new contact
BUMP_LANES = (2.45, WIDTH - 2.45)
CROSSINGS = (4.6256, LENGTH - 4.6256)
SIMULATORS = ("MuJoCo", "2D as it was", "2D now")
SOLID = 1 | 2


def trip(rng: np.random.Generator, flip: bool) -> np.ndarray:
    """Start and waypoints (K, 3), the last one the target."""
    yaw = rng.uniform(-math.pi, math.pi)
    points = [(rng.uniform(1.9, 3.0), rng.uniform(1.2, WIDTH - 1.2), yaw)]
    for x in CROSSINGS:
        square = 0.5 * math.pi * rng.integers(0, 4)
        if rng.random() < 0.5:
            y, yaw = rng.choice([TRENCH_Y, WIDTH - TRENCH_Y]), square
        else:
            y, yaw = rng.choice(BUMP_LANES) + rng.uniform(-0.15, 0.15), square + rng.uniform(-0.3, 0.3)
        points += [(x - 1.35, y, yaw), (x + 1.35, y, yaw)]
    points.append((rng.uniform(13.6, 14.6), rng.uniform(1.2, WIDTH - 1.2), rng.uniform(-3.1, 3.1)))
    p = np.array(points)
    if flip:
        p[:, 0], p[:, 1], p[:, 2] = LENGTH - p[:, 0], WIDTH - p[:, 1], p[:, 2] + math.pi
    return p


def trips(count: int = EPISODES) -> np.ndarray:
    """(count, 2, K, 3)"""
    return np.array([[trip(np.random.default_rng((3000, e, r)), r == 1) for r in range(2)]
                     for e in range(count)])  # fmt: skip


def follow(points: np.ndarray, at: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Commands (..., 3) towards waypoint `at` (...), which moves on in place."""
    last = points.shape[-2] - 1
    goal = np.take_along_axis(points, at[..., None, None], -2)[..., 0, :]
    near = np.hypot(*np.moveaxis(goal - pose, -1, 0)[:2]) < REACH
    at += near & (at < last)
    goal = np.take_along_axis(points, at[..., None, None], -2)[..., 0, :]
    d = goal - pose
    away = np.hypot(d[..., 0], d[..., 1])
    speed = np.where(at < last, 0.85 * VMAX, np.minimum(3.0 * away, 0.85 * VMAX))
    out = np.empty_like(pose)
    out[..., :2] = d[..., :2] / np.maximum(away, 1e-6)[..., None] * speed[..., None]
    turn = (d[..., 2] + math.pi) % (2.0 * math.pi) - math.pi
    out[..., 2] = np.clip(4.0 * turn, -0.6 * WMAX, 0.6 * WMAX)
    return out


class Judge:
    """Arrival time, path length and contacts of every robot in a batch of worlds."""

    def __init__(self, points: np.ndarray):
        shape = points.shape[:2]
        self.points, self.at = points, np.ones(shape, int)
        self.time, self.path = np.full(shape, np.nan), np.zeros(shape)
        self.contacts, self.clear = np.zeros(shape, int), np.full(shape, APART)
        self.pose = points[:, :, 0].copy()

    def commands(self) -> np.ndarray:
        cmd = follow(self.points, self.at, self.pose)
        cmd[~np.isnan(self.time)] = 0.0
        return cmd

    def note(self, tick: int, pose, vel, touch) -> None:
        busy = np.isnan(self.time)
        self.path += busy * np.hypot(*np.moveaxis(pose - self.pose, -1, 0)[:2])
        hit = (np.asarray(touch) & SOLID) != 0
        self.contacts += busy & hit & (self.clear >= APART)
        self.clear = np.where(hit, 0, self.clear + 1)
        self.pose = np.array(pose, float)
        d = self.points[:, :, -1] - self.pose
        turn = np.abs((d[..., 2] + math.pi) % (2 * math.pi) - math.pi)
        there = (np.hypot(d[..., 0], d[..., 1]) < ARRIVE[0]) & (turn < ARRIVE[1])
        there &= (np.hypot(vel[..., 0], vel[..., 1]) < ARRIVE[2]) & (
            self.at == self.points.shape[2] - 1
        )
        self.time[busy & there] = tick * DT

    def result(self) -> dict:
        return dict(time=self.time, path=self.path, contacts=self.contacts)


def in_mujoco(points: np.ndarray) -> dict:
    """One episode, (1, 2, K, 3)."""
    from pwrdrive.core.sim import Controls, Sim

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = Sim(make_config(points[0, :, 0]))
        sim.reset(0)
    touches, ctl, judge = Touches(sim), Controls.zeros(2), Judge(points)
    for _ in range(75):
        s = sim.step(ctl)
    touches.take()
    judge.pose[0] = s.robot_pose
    for t in range(1, LIMIT + 1):
        ctl.chassis[:] = judge.commands()[0]
        s = sim.step(ctl)
        judge.note(t, s.robot_pose[None], s.robot_vel[None, :, :2], touches.take()[None])
        if not np.isnan(judge.time).any():
            break
    return judge.result()


def in_2d(points: np.ndarray) -> dict:
    n = len(points)
    sim = BumperSim(n, 2, field=load_field(mujoco_bumps=True), table=load_robots(names=[OURS]),
                    randomize=False)  # fmt: skip
    sim.reset(points[:, :, 0], np.zeros(n, int), kinds=0)
    for _ in range(25):
        sim.step(np.zeros((n, 2, 3)))
    judge = Judge(points)
    for t in range(1, LIMIT + 1):
        s = sim.step(judge.commands())
        judge.note(t, s.pose, s.vel, s.touch)
    return judge.result()


def as_it_was(points: np.ndarray) -> dict:
    """The trainers' kernel before, stepped by `old.Arena`."""
    from .old import Arena

    judge = Judge(points)
    case = Case("trip", 0, points[0, :, 0], np.zeros((0, 2, 3)))
    world = Arena(case)
    for t in range(1, LIMIT + 1):
        pose, vel, touch = world.step(judge.commands()[0])
        judge.note(t, pose[None], vel[None], touch[None].astype(np.uint8))
        if not np.isnan(judge.time).any():
            break
    return judge.result()


def compare(episodes: int = EPISODES, workers: int = 6) -> dict:
    points = trips(episodes)
    one = [points[e : e + 1] for e in range(episodes)]
    join = lambda rs: {k: np.concatenate([r[k] for r in rs]) for k in rs[0]}  # noqa: E731
    with ProcessPoolExecutor(workers) as pool:
        truth, before = pool.map(in_mujoco, one), pool.map(as_it_was, one)
        return dict(zip(SIMULATORS, (join(list(truth)), join(list(before)), in_2d(points)), strict=True))


def markdown(runs: dict) -> str:
    lines = [
        f"| {2 * len(next(iter(runs.values()))['time'])} trips | arrived | same verdict as MuJoCo | "
        "time s, median / p95 | path m, median | contacts per trip | trips with a contact |",
        "|---" * 7 + "|",
    ]
    truth = runs["MuJoCo"]
    for name, r in runs.items():
        ok = ~np.isnan(r["time"])
        t, same = r["time"][ok], ok == ~np.isnan(truth["time"])
        lines.append(
            f"| {name} | {100 * ok.mean():.1f}% | {100 * same.mean():.1f}% | {np.median(t):.2f} / "
            f"{np.percentile(t, 95):.2f} | {np.median(r['path'][ok]):.2f} | "
            f"{r['contacts'].mean():.2f} | {100 * (r['contacts'] > 0).mean():.1f}% |"
        )
    for name, r in list(runs.items())[1:]:
        both = ~np.isnan(r["time"]) & ~np.isnan(truth["time"])
        d = r["time"][both] - truth["time"][both]
        lines.append(f"\n{name}, trip by trip: time {np.median(d):+.2f} s median, "
                     f"{np.percentile(np.abs(d), 95):.2f} s p95 of the size.")  # fmt: skip
    return "\n".join(lines) + "\n"
