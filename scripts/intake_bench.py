"""Pickup in controlled runs: one robot, balls laid out on purpose, no window.

    uv run python -m scripts.intake_bench --intake new --seeds 100:116
    uv run python -m scripts.intake_bench --intake old --json OUT.json

A ball is offered when the intake's own width passes over it. `pushed` balls were offered or touched,
not caught, and moved 0.15 m or more. A robot that shows a jam for a second backs its balls out for
six ticks, as a driver does; `spat` counts the balls that leave that way. `old` is the intake before
our_intake.py, with the three balls it could hold. `flow` drives past our hub through loose fuel and
shoots on the way: the only layout whose shots are aimed at a hub.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HALF_WIDTH = 0.337  # m, the intake's
FRONT = 0.636  # m, robot centre to the front of the intake
DT = 0.02
Y0 = 4.0345
WALL_X, SIDE_Y = 16.541, 8.05
WALL_Y = 0.8  # clear of the depot and the tower
JAM_TICKS, UNCLOG_TICKS = 50, 6


@dataclass(frozen=True)
class Case:
    kind: str  # single, row, loose, pile, wall, wallrow, corner, flow
    speed: float = 1.0
    angle: float = 0.0  # deg, the robot's heading off its way
    offset: float = 0.0  # m, sideways in the robot's frame


def cases() -> list[Case]:
    out = [Case("single", v) for v in (0.3, 0.6, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)]
    out += [Case("single", 1.5, a) for a in (15.0, 30.0, 45.0, 60.0, 90.0)]
    out += [Case("single", 1.5, 0.0, o) for o in (0.1, 0.2, 0.26, 0.3, 0.36, 0.42)]
    out += [Case("row", v) for v in (0.6, 1.0, 1.5, 2.0, 3.0)]
    out += [Case("loose", v) for v in (1.0, 1.5, 2.0, 3.0)]
    out += [Case("pile", v) for v in (0.5, 1.0, 1.5, 2.0)]
    out += [Case("flow", v) for v in (0.5, 1.0, 1.5)]
    out += [Case("wall", 1.0, a, o) for a, o in ((0, 0), (0, 0.2), (0, 0.3), (30, 0), (45, 0))]
    out += [Case("wallrow", 1.0, 0.0)]
    out += [Case("corner", 1.0, a) for a in (0.0, 45.0)]
    return out


def config(case: Case, balls: int, intake: str, seed: int, changes: dict | None = None):
    from pwrdrive.config.models import Config, FuelConfig, MatchConfig, RobotEntry

    more = {}
    if "our_intake" in Config.model_fields:
        more["our_intake"] = {"enabled": intake == "new"} | (changes or {})
    return Config(
        seed=seed, match=MatchConfig(practice_mode=True),
        fuel=FuelConfig(pool_size=balls, depot_count=0, chute_count=0, preload=0),
        robots=(RobotEntry(name="ours", alliance="blue", control="idle", cameras=False,
                           start_pose=start(case)[0], stores_balls=intake == "old"),), **more,
    )  # fmt: skip


def start(case: Case) -> tuple[tuple[float, float, float], np.ndarray]:
    """The robot's pose and its velocity's direction, both in the field."""
    a = math.radians(case.angle)
    if case.kind in ("wall", "wallrow"):
        reach = FRONT * math.cos(a) + HALF_WIDTH * math.sin(a)
        return (WALL_X - reach - 1.0, WALL_Y, a), np.array((1.0, 0.0))
    if case.kind == "corner":
        if case.angle:
            return (WALL_X - 1.7, SIDE_Y - 1.7, a), np.array((1.0, 1.0)) / math.sqrt(2.0)
        return (WALL_X - FRONT - 1.0, SIDE_Y - 0.47, 0.0), np.array((1.0, 0.0))
    if case.kind == "flow":
        return (2.6, 1.0, math.pi / 2), np.array((0.0, 1.0))
    return (5.9, Y0, a), np.array((1.0, 0.0))


def layout(case: Case, rng) -> np.ndarray:
    (x, y, yaw), way = start(case)
    c, s = math.cos(yaw), math.sin(yaw)
    at = lambda f, o: np.array((x + c * f - s * o, y + s * f + c * o))  # noqa: E731
    if case.kind == "single":
        run = max(0.8, 0.6 * case.speed)
        return (at(0.7, case.offset) + run * way)[None] + rng.uniform(-0.01, 0.01, (1, 2))
    if case.kind == "row":
        off = rng.uniform(-0.2, 0.2, 9)
        return np.column_stack([x + 1.7 + 0.35 * np.arange(9), y + off])
    if case.kind in ("loose", "flow"):
        count, far = (30, 4.8) if case.kind == "loose" else (50, 5.8)
        pts: list = []
        while len(pts) < count:
            p = at(rng.uniform(1.6, far), rng.uniform(-0.75, 0.75))
            if all(np.hypot(*(p - q)) > 0.16 for q in pts):
                pts.append(p)
        return np.array(pts)
    if case.kind == "pile":
        gx, gy = np.meshgrid(np.arange(12) * 0.158, (np.arange(9) - 4) * 0.158)
        pts = np.column_stack([x + 1.6 + gx.ravel(), y + gy.ravel()])
        return pts + rng.uniform(-0.003, 0.003, pts.shape)
    r = 0.077
    if case.kind == "corner":
        return np.array([(WALL_X - r, SIDE_Y - r)])
    if case.kind == "wallrow":
        return np.column_stack([np.full(4, WALL_X - r), y + (np.arange(4) - 1.5) * 0.17])
    a, aim = math.radians(case.angle), case.offset
    if a:  # where a ball touching the wall can lie between the plates
        reach = FRONT * math.cos(a) + HALF_WIDTH * math.sin(a) - r
        ahead = (reach - 0.25 * math.sin(a)) / math.cos(a)
        aim = ahead * math.sin(a) - 0.25 * math.cos(a)
    return np.array([(WALL_X - r, y + aim + rng.uniform(-0.01, 0.01))])


def run(job, watch=None) -> dict:
    """`watch(sim, taken, shots)` is called after every tick."""
    case, intake, seed, trace, changes = job
    warnings.simplefilter("ignore")
    from pwrdrive.core.fuel import FuelState
    from pwrdrive.core.sim import Controls, Sim

    balls = layout(case, np.random.default_rng(seed))
    sim = Sim(config(case, len(balls), intake, seed, changes))
    cap = sim._config.path_limit(0)  # noqa: SLF001
    sim.reset(seed)
    sim.start_match()
    d, fuel = sim._data, sim.fuel  # noqa: SLF001
    free = np.flatnonzero(fuel.state == FuelState.IN_PLAY)[: len(balls)]
    for b, p in zip(free, balls, strict=True):
        q, v = fuel.qpos_slice(b), fuel.dof_slice(b)
        d.qpos[q.start : q.start + 3] = *p, 0.075
        d.qvel[v.start : v.stop] = 0.0
    (x0, y0, yaw), way = start(case)
    across = np.array((-way[1], way[0]))
    c = Controls.zeros(1)
    c.intake_active[0] = c.shoot[0] = True
    seat = int(sim.model.joint("robot0_free").qposadr[0])
    length = {"single": 1.8 + 0.6 * case.speed, "row": 5.0, "loose": 5.2, "pile": 4.2}.get(case.kind)
    ticks = round((0.6 + length / case.speed if length else 1.6 / case.speed + 3.0) / DT)
    collecting = round((0.6 + 5.4 / case.speed) / DT) if case.kind == "flow" else ticks
    ticks = collecting + 250 if case.kind == "flow" else ticks
    offered, took, frames = set(), {}, []
    spat = jams = jam_for = unclog = 0
    was_jammed, scored, tick_s, inside, open_ticks = 0, 0, [], 0, 0
    shots: list[int] = []
    waited: dict[int, int] = defaultdict(int)
    cy, sy = math.cos(yaw), math.sin(yaw)
    began = {int(b): balls[k].copy() for k, b in enumerate(free)}
    for t in range(ticks):
        c.extake[0] = unclog > 0
        off = float(across @ (d.qpos[seat : seat + 2] - (x0, y0)))
        c.chassis[0, :2] = case.speed * way - np.clip(3.0 * off, -0.3, 0.3) * across
        if t >= collecting:
            c.chassis[:], c.intake_active[0] = 0.0, False
        unclog = max(unclog - 1, 0)
        t0 = time.perf_counter()
        s = sim.step(c)
        tick_s.append(time.perf_counter() - t0)
        for e in sim.last_events:
            kind = getattr(e, "kind", "")
            if kind == "CAPTURE":
                took.setdefault(int(e.data[0]), t)
            spat += kind == "EXTAKE"
            if kind == "FIRED":
                shots.append(t)
            scored += kind == "ARRIVAL" and bool(e.data[2])
        x, y, yw = s.robot_pose[0]
        cy, sy = math.cos(yw), math.sin(yw)
        rel = s.fuel_pos[free, :2] - (x, y)
        lx, ly = cy * rel[:, 0] + sy * rel[:, 1], cy * rel[:, 1] - sy * rel[:, 0]
        live = s.fuel_state[free] == 0
        near = live & (lx > 0.0) & (lx < FRONT + 0.075)
        offered |= {int(free[k]) for k in np.flatnonzero(near & (np.abs(ly) < HALF_WIDTH))}
        if int(s.robot_hopper[0]) < cap:
            for k in np.flatnonzero(near & (np.abs(ly) < HALF_WIDTH)):
                waited[int(free[k])] += 1
            open_ticks += bool((near & (np.abs(ly) < HALF_WIDTH)).any())
        inside += bool((live & (lx > 0.3) & (lx < 0.8) & (np.abs(ly) < HALF_WIDTH)).any())
        now = int(s.robot_path_jammed[0])
        jams += max(now - was_jammed, 0)
        was_jammed = now
        jam_for = jam_for + 1 if now else 0
        if jam_for > JAM_TICKS:
            unclog, jam_for = UNCLOG_TICKS, 0
        if trace:
            frames.append(d.qpos.copy())
        if watch:
            watch(sim, len(took), len(shots))
    offered |= {b for b in took if b in began}
    left = offered - set(took)
    passed = sum(waited[b] >= 5 for b in left)
    moved = [b for b in left if np.hypot(*(s.fuel_pos[b, :2] - began[b])) > 0.15]
    times = sorted(v for b, v in took.items() if b in began)
    span = (times[-1] - times[0]) * DT if len(times) > 1 else 0.0
    out = asdict(case) | {
        "intake": intake, "seed": seed, "offered": len(offered), "caught": len(times),
        "pushed": len(moved), "jams": jams, "spat": spat, "fired": len(shots), "scored": scored,
        "fire_rate": (len(shots) - 1) / ((shots[-1] - shots[0]) * DT) if len(shots) > 2 else math.nan,
        "rate": len(times) / (inside * DT) if inside and case.kind != "single" else math.nan,
        "passed": passed, "open_rate": len(times) / (open_ticks * DT) if open_ticks else math.nan,
        "span": span, "tick_ms": 1e3 * float(np.median(tick_s)),
    }  # fmt: skip
    if trace:
        out["qpos"] = np.array(frames)
    return out


def table(rows: list[dict]) -> None:
    group = defaultdict(list)
    for r in rows:
        group[r["kind"], r["speed"], r["angle"], r["offset"], r["intake"]].append(r)
    print(f"{'layout':8s}{'m/s':>5s}{'deg':>5s}{'aside':>6s}{'':>7s}{'offered':>8s}{'caught':>8s}"
          f"{'share':>7s}{'pushed':>7s}{'jams':>6s}{'spat':>6s}{'balls/s':>8s}"
          f"{'with room':>10s}{'shots/s':>8s}{'fired':>7s}{'scored':>7s}")
    for (kind, v, a, o, who), rs in group.items():
        m = lambda k: float(np.mean([r[k] for r in rs]))  # noqa: E731
        some = lambda k: float(np.mean([r[k] for r in rs if r[k] == r[k]] or [math.nan]))  # noqa: E731
        print(f"{kind:8s}{v:5.1f}{a:5.0f}{o:6.2f}{who:>7s}{m('offered'):8.2f}{m('caught'):8.2f}"
              f"{100 * m('caught') / max(m('offered'), 1e-9):6.0f}%{m('pushed'):7.2f}{m('jams'):6.2f}"
              f"{m('spat'):6.2f}{some('rate'):8.2f}"
              f"{some('open_rate'):10.2f}{some('fire_rate'):8.2f}{m('fired'):7.2f}{m('scored'):7.2f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--intake", choices=("old", "new", "both"), default="both")
    p.add_argument("--seeds", default="0:12", help="first:last, the last left out")
    p.add_argument("--kinds", default="", help="only these layouts, by comma")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="of the new intake")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    a, b = map(int, args.seeds.split(":"))
    who = ("old", "new") if args.intake == "both" else (args.intake,)
    want = [c for c in cases() if not args.kinds or c.kind in args.kinds.split(",")]
    changes = {k: json.loads(v) for k, v in (x.split("=") for x in args.set)}
    jobs = [(c, w, s, False, changes) for c in want for w in who for s in range(a, b)]
    with ProcessPoolExecutor(args.workers, get_context("spawn")) as pool:
        rows = list(pool.map(run, jobs, chunksize=4))
    table(rows)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rows) + "\n")


if __name__ == "__main__":
    main()
