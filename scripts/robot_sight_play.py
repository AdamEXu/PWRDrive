"""Six robots at play for `/dash/robots`, and what the camera model makes of them.

uv run python -m scripts.robot_sight_play stats [--seconds 300] [--seeds 0 1 2]
uv run python -m scripts.robot_sight_play record DIR [--seconds 60] [--port N]

The simulator's scripted drivers stall after some 20 s, so here every robot is driven through the
physics to one place after another: it crosses the BUMPS, waits as if it scored or loaded, and
yields to whoever is ahead of it. ``record`` writes feed-perception-Ns.wpilog and, from the same
States at the same timestamps, feed-truth-Ns.wpilog.
"""

from __future__ import annotations

import argparse
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from pwrdrive.config.models import Config
from pwrdrive.core.match import TICK_HZ
from pwrdrive.core.sim import Controls, Sim, State
from pwrdrive.dash_sim import contract as c
from pwrdrive.fakerobot.dash_feed import TELEOP
from pwrdrive.fakerobot.nt_server import FakeRobotNTServer
from pwrdrive.fakerobot.robot_sight import RobotSight
from pwrdrive.workers import WorkerPool, add_memory_options
from scripts.record_dash_feed import realtime, six_robots

LANES = (2.4, 5.669)
PLACES = (
    ((2.6, 1.2), (2.0, 5.6), (2.5, 6.9), (2.6, 2.7), (3.1, 4.0)),
    ((6.3, 1.0), (6.3, 4.0), (6.4, 7.0), (8.3, 1.4), (8.3, 6.7), (10.2, 1.0), (10.3, 4.0),
     (10.2, 7.0)),
    ((13.9, 1.2), (14.5, 2.5), (14.0, 6.9), (13.9, 5.4), (13.4, 4.0)),
)  # fmt: skip
EDGES = ((3.4, 5.9), (10.7, 13.2))  # x just before and after each line of structures
RANGES = ((0, 2), (2, 4), (4, 6), (6, 8), (8, 11))
AGES = ((0, 0.15), (0.15, 0.5), (0.5, 1.0), (1.0, 2.0))


def region(x: float) -> int:
    return 0 if x < 4.6256 else 1 if x < 11.9154 else 2


class Play:
    def __init__(self, seed: int):
        self.config: Config = six_robots().model_copy(update={"seed": seed})
        self.sim = Sim(self.config)
        self.state = self.sim.reset(seed)
        self.rng = np.random.default_rng([seed, 77])
        self.n = self.config.num_robots
        self.path: list[list[tuple[float, float]]] = [[] for _ in range(self.n)]
        self.wait = np.zeros(self.n)
        self.stuck = np.zeros(self.n)
        self.speed = self.rng.uniform(2.0, 3.6, self.n)

    def _plan(self, i: int) -> None:
        x, y = map(float, self.state.robot_pose[i, :2])
        here, there = region(x), int(self.rng.integers(3))
        goal = PLACES[there][self.rng.integers(len(PLACES[there]))]
        path = []
        while here != there:
            step = 1 if there > here else -1
            line = EDGES[min(here, here + step)]
            lane = LANES[self.rng.integers(2)]
            path += [(line[0], lane), (line[1], lane)][::step]
            here += step
        self.path[i] = [*path, goal]
        self.stuck[i] = 0.0

    def _drive(self, i: int) -> tuple[float, float, float]:
        if self.wait[i] > 0:
            self.wait[i] -= c.LOOP_S
            return 0.0, 0.0, 0.0
        if not self.path[i] or self.stuck[i] > 1.5:
            self._plan(i)
        pose = self.state.robot_pose[i]
        gap = np.array(self.path[i][0]) - pose[:2]
        away = float(np.hypot(*gap))
        if away < 0.35:
            self.path[i].pop(0)
            if not self.path[i]:
                self.wait[i] = self.rng.uniform(0.2, 1.5)
                self.speed[i] = self.rng.uniform(2.0, 3.6)
            return 0.0, 0.0, 0.0
        ahead = gap / away
        speed = min(self.speed[i], 1.0 + 2.5 * away if len(self.path[i]) == 1 else 9.0)
        for j in range(self.n):
            to = self.state.robot_pose[j, :2] - pose[:2]
            d = float(np.hypot(*to))
            if j != i and d < 1.7 and to @ ahead > 0.6 * d:
                side = np.array([-ahead[1], ahead[0]]) * (1 if i < j else -1)
                ahead, speed = 0.35 * ahead + 0.65 * side, 1.4
        moving = float(np.hypot(*self.state.robot_vel[i, :2]))
        self.stuck[i] = self.stuck[i] + c.LOOP_S if moving < 0.3 else 0.0
        turn = math.remainder(math.atan2(gap[1], gap[0]) - pose[2], 2 * math.pi)
        return ahead[0] * speed, ahead[1] * speed, float(np.clip(3.0 * turn, -3.0, 3.0))

    def step(self) -> State:
        controls = Controls.zeros(self.n)
        for i in range(self.n):
            controls.chassis[i] = self._drive(i)
        self.state = self.sim.step(controls)
        return self.state


def measure(seed: int, seconds: float) -> dict:
    play = Play(seed)
    names = play.sim.robot_alliance_names
    alliances = [{"red": 1, "blue": 2}[a] for a in names]
    us, others = 0, list(range(1, play.n))
    sight = RobotSight(play.sim, us, others, alliances)
    n = len(others)
    truth_xy = lambda j: play.state.robot_pose[others[j], :2]  # noqa: E731
    share, tracks, follows = np.zeros((n, 4)), [], {}
    count, cost, physics, listed = defaultdict(int), 0.0, 0.0, set()
    travelled, ego_seen = np.zeros(play.n), play.state.robot_pose[:, :2].copy()
    for k in range(round(seconds * TICK_HZ)):
        a = time.perf_counter()
        play.step()
        b = time.perf_counter()
        sight.step(play.state)
        rows = sight.estimate() if k % c.ROBOTS_LOOPS == 0 else None
        cost, physics = cost + time.perf_counter() - b, physics + b - a
        travelled += np.hypot(*(play.state.robot_pose[:, :2] - ego_seen).T)
        ego_seen = play.state.robot_pose[:, :2].copy()
        if rows is None:
            continue
        robot_of = {m.id: m.robot for m in sight.tracker.memory.values() if m.id}
        best: dict[int, c.DetectedRobot] = {}
        for r in rows:
            j = robot_of[r.id]
            if j == n:
                count["look-alike"] += r.id not in listed
            elif j in best:
                if r.id not in listed:
                    count["duplicate"] += 1
                if r.age < best[j].age:
                    best[j] = r
            else:
                best[j] = r
            was, since = follows.get(r.id, (j, k))
            if was != j and k - since >= TICK_HZ // 2:
                if n not in (was, j):
                    gap = float(np.hypot(*(truth_xy(was) - truth_xy(j))))
                    count["swap"] += 1
                    count["swap, robots under 2 m apart"] += gap < 2.0
                follows[r.id] = (j, k)
            elif was == j:
                follows[r.id] = (j, k)
            listed.add(r.id)
        gone = {i for i in listed if i not in robot_of}
        count["dropped"] += len(gone)
        listed -= gone
        for i in gone:
            follows.pop(i, None)
        for j in range(n):
            seen, known = sight.shown[j] >= 0.05, j in best
            share[j, 0 if seen and known else 1 if seen else 2 if known else 3] += 1
        ego = play.state.robot_pose[us, :2]
        for j, r in best.items():
            x, y = truth_xy(j)
            tracks.append((j, math.hypot(r.x - x, r.y - y), r.sigma, r.conf, r.age,
                           math.hypot(x - ego[0], y - ego[1]), r.heading is not None,
                           r.alliance, alliances[others[j]], r.vx is not None))  # fmt: skip
    ticks = round(seconds * TICK_HZ)
    return {
        "seed": seed, "share": share / share.sum(axis=1, keepdims=True), "count": dict(count),
        "tracks": np.array(tracks, float), "cost_ms": 1e3 * cost / ticks,
        "physics_ms": 1e3 * physics / ticks, "travelled": travelled,
    }  # fmt: skip


def stats(seeds: list[int], seconds: float) -> None:
    with WorkerPool(len(seeds)) as pool:
        runs = list(pool.map(measure, seeds, [seconds] * len(seeds)))
    print(f"{len(seeds)} seeds x {seconds:g} s, five other robots, values at 10 Hz\n")
    print("| seed | robot | in view, tracked | in view, no track | unseen, tracked | absent |")
    print("|---|---|---|---|---|---|")
    for run in runs:
        for j, row in enumerate(run["share"]):
            print(f"| {run['seed']} | {j + 1} | " + " | ".join(f"{v:.0%}" for v in row) + " |")
    mean = np.mean([r["share"].mean(axis=0) for r in runs], axis=0)
    print("| all | all | " + " | ".join(f"{v:.0%}" for v in mean) + " |")

    t = np.vstack([r["tracks"] for r in runs])
    error, sigma, conf, age, away = t[:, 1:6].T

    def table(title: str, column: np.ndarray, bands, rows: np.ndarray) -> None:
        print(f"\n| {title} | values | error p50 | error p95 | sigma p50 | in 1 sigma (39%) "
              "| in 2 sigma (86%) | confidence p50 |")  # fmt: skip
        print("|---" * 8 + "|")
        for lo, hi in (*bands, (0, math.inf)):
            m = rows & (column >= lo) & (column < hi)
            if m.any():
                name = f"{lo:g} to {hi:g}" if hi < math.inf else "all"
                e, s = error[m], sigma[m]
                print(f"| {name} | {m.sum()} | {np.median(e):.2f} | {np.quantile(e, 0.95):.2f} | "
                      f"{np.median(s):.2f} | {np.mean(e <= s):.0%} | {np.mean(e <= 2 * s):.0%} | "
                      f"{np.median(conf[m]):.2f} |")  # fmt: skip

    fresh = age < AGES[0][1]
    table("fresh, range m", away, RANGES, fresh)
    table("age s", age, AGES, np.ones(len(t), bool))
    q = ", ".join(f"{v * 1e3:.0f}" for v in np.quantile(age[fresh], (0.05, 0.5, 0.95)))
    print(f"\nage of fresh tracks, ms, p5 p50 p95: {q}; fresh are {fresh.mean():.0%} of values")
    known = t[:, 7] > 0
    wrong = np.mean(t[known, 7] != t[known, 8])
    print(f"alliance known {known.mean():.0%}, wrong {wrong:.1%} of those; "
          f"heading known {t[:, 6].mean():.0%}; velocity known {t[:, 9].mean():.0%}")  # fmt: skip
    minutes = len(seeds) * seconds / 60
    for name in ("swap", "swap, robots under 2 m apart", "look-alike", "duplicate", "dropped"):
        total = sum(r["count"].get(name, 0) for r in runs)
        print(f"{name}: {total}, {total / minutes:.2f} per minute")
    print("cost per tick, ms: " + ", ".join(f"{r['cost_ms']:.3f}" for r in runs)
          + "; physics " + ", ".join(f"{r['physics_ms']:.1f}" for r in runs))  # fmt: skip
    print("metres driven per robot: " + "; ".join(
        " ".join(f"{v:.0f}" for v in r["travelled"]) for r in runs))  # fmt: skip


def record(folder: Path, seconds: float, port: int, seed: int) -> None:
    play = Play(seed)
    play.sim.start_match()
    while play.state.match.match_state < TELEOP:
        play.step()
    servers = []
    for k, (name, truth) in enumerate((("perception", False), ("truth", True))):
        path = folder / f"feed-{name}-{seconds:g}s.wpilog"
        servers.append(FakeRobotNTServer(play.sim, port=port + k, dash=True, dash_record=path,
                                         robots_truth=truth))  # fmt: skip
        servers[-1].start()

    def tick(deadline: int) -> None:
        state = play.step()
        for server in servers:
            server.dash.now = lambda: deadline
            server.publish(state)

    try:
        late = realtime(round(seconds * TICK_HZ), tick)
    finally:
        for server in servers:
            server.close()
    print(f"{folder}: {seconds:g} s, {late} ticks more than one tick late")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("stats")
    a.add_argument("--seconds", type=float, default=300.0)
    a.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = sub.add_parser("record")
    a.add_argument("folder", type=Path)
    a.add_argument("--seconds", type=float, default=60.0)
    a.add_argument("--port", type=int, default=5897)
    a.add_argument("--seed", type=int, default=0)
    add_memory_options(p)
    args = p.parse_args()
    if args.command == "stats":
        stats(args.seeds, args.seconds)
    else:
        record(args.folder, args.seconds, args.port, args.seed)


if __name__ == "__main__":
    main()
