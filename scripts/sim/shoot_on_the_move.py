"""How many shots and passes of a driving robot get there, by range, speed, direction and turning.

uv run python scripts/sim/shoot_on_the_move.py --out shots.json --procs 8 --seed 1000
uv run python scripts/sim/shoot_on_the_move.py --show before.json after.json

One robot, no obstacles, balls put in its path so that they reach the muzzle on time. A "burst" is
five balls as fast as the robot feeds them, the third at the given range. `--root` measures another
checkout's simulator, `--check` sets how often the wheels' speed is checked. Seeds from 1000 up were
not looked at while the aim was written.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

from pwrdrive.workers import WorkerPool, add_memory_options

RANGES = (1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
SPEEDS = (0.0, 1.0, 2.0, 3.0, 4.0)
WAYS = {"towards": 0.0, "across": 90.0, "away": 180.0}
TURNS = (1.0, 2.0, 2.5, 3.0)
PASS_RANGES = (4.0, 5.0, 6.0, 7.0, 8.0)
GIVE, WAIT, EARLY = 45, 30, 45  # ticks; a ball is put in the path up to EARLY before it is to go
BURST = 5
WEAVES, CHUNK = 4, 25  # weaving runs for each run of another line; runs in one job
SENSORS = dict(gyro_noise=0.01, gyro_hold_hz=10.0, vel_noise=0.02, obs_latency_ticks=1)


class Rig:
    def __init__(self, noisy: bool = False, check: str | None = None):
        from pwrdrive.config.models import Config, ObservationConfig, RobotEntry
        from pwrdrive.core import strikes
        from pwrdrive.core.sim import Controls, Sim

        c = Config(**({"our_shooter": {"spinup_check": check}} if check else {}))
        fuel = dict(pool_size=6, depot_count=0, chute_count=0, preload=0)
        self.sim = Sim(
            c.model_copy(
                update=dict(
                    robots=(RobotEntry(name="b", alliance="blue", control="idle"),),
                    fuel=c.fuel.model_copy(update=fuel),
                    mechanism=c.mechanism.model_copy(update={"jam_end_rate": 0.0}),
                    render=c.render.model_copy(update={"meshes": False}),
                    observation=ObservationConfig(**(SENSORS if noisy else {})),
                )
            )
        )
        self.controls = Controls
        m = self.sim.model
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) == 0 and m.geom(g).name != "carpet":
                m.geom_contype[g] = m.geom_conaffinity[g] = 0
        self.sim.shooting._solid_boxes = []
        self.sim.shooting._parts = strikes.NONE
        self.sim._validate_start_poses = lambda: None
        path, ours = self.sim.intake, self.sim.intake.ours
        if isinstance(ours, dict):  # one intake or None in a --root from before robot lists
            ours = ours.get(0)
        self.feed = path._feed_speed if ours is None else ours.c.turret_feed or path._feed_speed
        self.lane = self.feed if ours is None else ours.c.lane_speed
        self.end = path._route(0).length
        self.last = c.fuel.diameter
        through = (self.end - self.last) / self.lane + self.last / self.feed
        self.early = min(EARLY, int(through / 0.02))
        self.gap = math.ceil(self.last / self.feed / 0.02 - 1e-6)
        self.hub = np.array(self.sim.shooting._field.hub_opening_center("blue", 1.8288)[:2])

    def start(self, seed, pose, vel):
        s = self.sim
        q, v = s._qpos_adr[0], s._qvel_adr[0]
        s._home_qpos[q : q + 2] = pose[:2]
        s._home_qpos[q + 3 : q + 7] = math.cos(pose[2] / 2), 0.0, 0.0, math.sin(pose[2] / 2)
        s.reset(seed)
        for b in range(s.fuel.pool_size):
            s.fuel._park_ball(s._data, b)
            s.fuel.state[b], s.fuel.owner[b] = 3, -1
        s._data.qvel[v : v + 2], s._data.qvel[v + 5] = vel[:2], vel[2]

    def give(self, ball):
        from pwrdrive.core.fuel import FuelState
        from pwrdrive.core.intake import PathState

        s = self.sim
        s.fuel.state[ball], s.fuel.owner[ball] = FuelState.HOPPERED, 0
        before = self.early * 0.02 - self.last / self.feed
        back = self.last + before * (self.lane if before > 0.0 else self.feed)
        s.intake._s[ball] = max(self.end - back, 0.0)
        s.intake._path_state[ball] = PathState.MOVING
        s.fuel.hoppers[0].append(ball)

    def fly(self, commands, gives, to=None):
        """One row per ball given: what the robot did as it left, and where it went."""
        s, rows = self.sim, {}
        for tick in range(gives[-1] + WAIT):
            if tick + self.early in gives:
                self.give(gives.index(tick + self.early))
            c = self.controls.zeros(1)
            c.chassis[0] = commands(tick)
            if to is not None:
                c.aim, c.shoot = np.array([to]), np.ones(1, bool)
            was = s.state()
            s.step(c)
            for fl in s.shooting.pending_flights():
                if fl.ball in rows or fl.recirc_tick is not None:
                    continue
                pose, vel = was.robot_pose[0], was.robot_vel[0, [0, 1, 5]]
                line = (self.hub if to is None else np.array(to)) - pose[:2]
                across = vel[0] * line[1] - vel[1] * line[0]
                rows[fl.ball] = dict(
                    range=float(np.hypot(*line)),
                    speed=float(np.hypot(*vel[:2])),
                    way=abs(math.degrees(math.atan2(across, vel[:2] @ line))),
                    turn=abs(float(vel[2])),
                    into=fl.arrival_tick is not None,
                    says=self.says(pose, float(was.robot_z[0]), vel, to),
                    waited=tick - gives[fl.ball],
                )
                rows[fl.ball].update(self.landing(fl, line, to))
            if len(rows) == len(gives):
                break
        return [rows.get(b) for b in range(len(gives))]

    def landing(self, fl, line, to):
        from pwrdrive.core import ballistics

        p, v = fl.p0, fl.v0
        z = 1.8288 if to is None else 0.075
        t = ballistics.descent_time(float(p[2]), float(v[2]), z)
        if t is None:
            return dict(long=None, left=None, air=None)
        off = p[:2] + v[:2] * t - (self.hub if to is None else np.array(to))
        u = line / np.hypot(*line)
        return dict(long=float(off @ u), left=float(off @ (-u[1], u[0])), air=float(t))

    def says(self, pose, z, vel, to):
        try:
            from pwrdrive.core import aiming
        except ImportError:
            return None
        target = (*self.hub, 1.8288) if to is None else (*to, 0.075)
        x, y, yaw = pose
        return aiming.shot(self.sim.config, (x, y, z, yaw), vel, target).ok


def trial(rig, seed, r, speed, way, turn, passing, balls=1):
    """A steady drive that is `r` m from the target when the (middle) ball reaches the muzzle."""
    rng = np.random.default_rng(seed)
    r, speed = r + rng.uniform(-0.1, 0.1), speed and speed + rng.uniform(-0.1, 0.1)
    side, bearing = rng.choice((-1, 1)), rng.uniform(-math.pi, math.pi)
    target = rig.hub if passing is None else rig.hub + (3.0, 0.0)
    at = target + r * np.array((math.cos(bearing), math.sin(bearing)))
    heading = bearing + math.pi + side * math.radians(way + rng.uniform(-8, 8))
    vel = speed * np.array((math.cos(heading), math.sin(heading)))
    spin = turn * rng.choice((-1, 1))
    yaw = rng.uniform(-math.pi, math.pi)
    gives = [GIVE + rig.gap * k for k in range(balls)]
    rig.start(seed, (*(at - vel * gives[balls // 2] * 0.02), yaw), (*vel, spin))
    to = None if passing is None else tuple(target)
    return rig.fly(lambda t: (*vel, spin), gives, to)


def weave(rig, seed, passing):
    """A robot that keeps changing its mind, a ball every 0.44 s as when it collects."""
    rng = np.random.default_rng(seed)
    r, bearing = rng.uniform(1.8, 5.5), rng.uniform(-math.pi, math.pi)
    at = rig.hub + r * np.array((math.cos(bearing), math.sin(bearing)))
    legs = []
    for _ in range(12):
        s, a = rng.uniform(0.0, 4.0), rng.uniform(-math.pi, math.pi)
        legs.append((s * math.cos(a), s * math.sin(a), rng.uniform(-2.0, 2.0)))
    rig.start(seed, (*at, rng.uniform(-math.pi, math.pi)), (0.0, 0.0, 0.0))
    to = None if passing is None else tuple(rig.hub + (3.0, 0.0))
    gives = [GIVE + 22 * k for k in range(6)]
    return rig.fly(lambda t: legs[min(t // 20, 11)], gives, to)


def cells(passing):
    ranges = PASS_RANGES if passing else RANGES
    for r, v, way in itertools.product(ranges, SPEEDS, WAYS):
        if v or way == "towards":
            yield "steady", r, v, way, 0.0
    for r, v, w in itertools.product((5.0,) if passing else (3.0, 5.0), (0.0, 2.0), TURNS):
        yield "turning", r, v, "across", w
    yield "weaving", 0.0, 0.0, "any", 0.0
    for r in ranges:
        yield "burst", r, 0.0, "towards", 0.0
    for r, way in itertools.product((5.0,) if passing else (3.0, 5.0), WAYS):
        yield "burst", r, 2.0, way, 0.0


_rigs: dict = {}


def use_checkout(root: str) -> None:
    """Takes `pwrdrive` from the checkout at `root` from now on."""
    if root in sys.path:
        return
    sys.path.insert(0, root)
    for name in list(sys.modules):
        # The pool's jobs are unpickled from `workers`, which an older checkout does not have.
        if name.split(".")[0] == "pwrdrive" and name != "pwrdrive.workers":
            del sys.modules[name]


def work(job):
    (kind, r, v, way, turn), seeds, noisy, passing, root, check = job
    if root:
        use_checkout(root)
    if noisy not in _rigs:
        _rigs[noisy] = Rig(noisy, check)
    rig, rows = _rigs[noisy], []
    for seed in seeds:
        if kind == "weaving":
            rows += weave(rig, seed, passing)
        else:
            balls = BURST if kind == "burst" else 1
            rows += trial(rig, seed, r, v, WAYS[way], turn, passing, balls)
    return dict(kind=kind, r=r, v=v, way=way, turn=turn, rows=rows)


def wilson(k, n, z=1.96):
    if not n:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max((mid - half) / d, 0.0), min((mid + half) / d, 1.0)


def good(row, passing):
    if not passing:
        return row["into"]
    return row["long"] is not None and math.hypot(row["long"], row["left"]) < 0.5


def text(cell, passing):
    rows = [r for r in cell["rows"] if r]
    n, k = len(rows), sum(good(r, passing) for r in rows)
    if not n:
        return "none let go"
    lo, hi = wilson(k, n)
    held = len(cell["rows"]) - n
    off = [r["long"] for r in rows if r["long"] is not None]
    bias = f" {np.mean(off):+.2f}±{np.std(off):.2f} m" if off else ""
    return f"{100 * k / n:.0f}% ({100 * lo:.0f}-{100 * hi:.0f}){bias}" + (
        f", {held} of {len(cell['rows'])} held" if held else ""
    )


def show(paths):
    runs = [json.loads(Path(p).read_text()) for p in paths]
    print("| robot | " + " | ".join(Path(p).stem for p in paths) + " |")
    print("|---|" + "---|" * len(paths))
    for same in zip(*(r["cells"] for r in runs), strict=True):
        c = same[0]
        name = f"{c['r']:g} m, {c['v']:g} m/s {c['way'] if c['v'] else ''}"
        name += f" turning {c['turn']:g} rad/s" if c["turn"] else ""
        name = f"burst, {name}" if c["kind"] == "burst" else name
        cols = [text(x, r["passing"]) for x, r in zip(same, runs, strict=True)]
        print(f"| {'changing speed' if c['kind'] == 'weaving' else name} | {' | '.join(cols)} |")
    for p, r in zip(paths, runs, strict=True):
        rows = [q for c in r["cells"] for q in c["rows"] if q and q["says"] is not None]
        if rows and not r["passing"]:
            yes = [q["into"] for q in rows if q["says"]]
            no = [q["into"] for q in rows if not q["says"]]
            print(f"{Path(p).stem}: aiming.shot said yes to {len(yes)}, {np.mean(yes):.1%} went in; "
                  f"no to {len(no)}, {np.mean(no) if no else 0:.1%} went in")  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--show", nargs="+", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--root", default="")
    p.add_argument("--runs", type=int, default=25, help="per line of the table")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--procs", type=int, default=1)
    p.add_argument("--noisy", action="store_true", help="the robot's sensors as measured")
    p.add_argument("--only", default="", help="kinds of lines, by comma: steady, turning, ...")
    p.add_argument("--check", choices=("ball", "burst"))
    p.add_argument("--passing", action="store_true", help="passes to a point on the floor")
    add_memory_options(p)
    a = p.parse_args()
    if a.show:
        show(a.show)
        return
    passing = True if a.passing else None
    jobs = []
    for k, cell in enumerate(cells(passing)):
        if a.only and cell[0] not in a.only.split(","):
            continue
        first = a.seed + 10_000 * k
        last = first + a.runs * (WEAVES if cell[0] == "weaving" else 1)
        jobs += [
            (cell, range(s, min(s + CHUNK, last)), a.noisy, passing, a.root, a.check)
            for s in range(first, last, CHUNK)
        ]
    if a.procs == 1:
        done = [work(j) for j in jobs]
    else:
        with WorkerPool(a.procs, "spawn") as pool:
            done = pool.map(work, jobs, chunksize=1)
    whole = {}
    for part, (cell, *_) in zip(done, jobs, strict=True):
        whole.setdefault(cell, {**part, "rows": []})["rows"] += part["rows"]
    kept = dict(passing=bool(passing), noisy=a.noisy, cells=list(whole.values()))
    a.out.write_text(json.dumps(kept))


if __name__ == "__main__":
    main()
