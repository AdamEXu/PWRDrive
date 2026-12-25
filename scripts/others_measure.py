"""Whole matches with the drivers of `pwrdrive/others`, one line of JSON each, no window.

    uv run python -m scripts.others_measure 0 1 2 --out DIR           # self-driving is robot 0
    uv run python -m scripts.others_measure 0 --alone                 # one of them is
    uv run python -m scripts.others_measure 0 --strength 0 --keep DIR # the old ones; states kept
    uv run python -m scripts.others_measure --table DIR/*.json

moving: share of TELEOP over 0.1 m/s. stuck: s told to drive at over 0.5 m/s and under 0.15 m/s for
more than a second. passes: balls launched from outside the own zone, and how many came down in it.
touches: of two robots, by the speed they closed at.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from pwrdrive.config import load_config
from pwrdrive.config.models import ControlSource, OthersConfig
from pwrdrive.core.match import FULL_MATCH_DURATION, PAUSE_DURATION
from pwrdrive.fsd.rig import CONFIG, Rig

DT = 0.02
WHOLE = FULL_MATCH_DURATION + PAUSE_DURATION
AUTO, TELEOP = 1, 2
SPEEDS = (0.5, 1.5, 2.5)  # m/s, edges of the touch classes
CLASSES = ("under 0.5", "0.5 to 1.5", "1.5 to 2.5", "over 2.5")
APART = 15  # ticks that end a touch
KEYS = ("moving", "taken", "points", "shots", "passes", "landed", "stuck", "clogs", "held_s")


class Touches:
    """Every pair of robots that touch, with the speed they closed at."""

    def __init__(self, sim, n: int):
        self.sim, m = sim, sim.model
        self.robot = np.full(m.ngeom, -1)
        for g in range(m.ngeom):
            name = m.geom(g).name
            if name.startswith("robot") and name.endswith(("_box", "_intake")):
                self.robot[g] = int(name.split("_")[0][5:])
        self.last = {}
        self.began = {}
        self.all = []  # tick, i, j, closing speed
        self.longest = Counter()

    def step(self, tick: int, pose, vel) -> set:
        d = self.sim._data  # noqa: SLF001
        k = d.ncon
        a, b = self.robot[d.contact.geom1[:k]], self.robot[d.contact.geom2[:k]]
        now = set()
        for c in np.flatnonzero((a >= 0) & (b >= 0) & (a != b)):
            if d.contact.dist[c] <= 0.0:
                now.add((int(min(a[c], b[c])), int(max(a[c], b[c]))))
        for i, j in now:
            if tick - self.last.get((i, j), -99) > APART:
                way = pose[j, :2] - pose[i, :2]
                speed = float((vel[i, :2] - vel[j, :2]) @ way / max(np.hypot(*way), 1e-6))
                self.all.append((tick, i, j, max(speed, 0.0)))
                self.began[i, j] = tick
            self.last[i, j] = tick
            self.longest[i, j] = max(self.longest[i, j], tick - self.began[i, j])
        return now


def play(seed: int, strength: float | None, fsd: bool, seconds: float = WHOLE):
    config = load_config(CONFIG)
    if strength is not None:
        config = config.model_copy(update={"others": OthersConfig(strength=strength)})
    if not fsd:
        first = config.robots[0].model_copy(
            update={"control": ControlSource.SCRIPTED, "stores_balls": True}
        )
        config = config.model_copy(update={"robots": (first, *config.robots[1:])})
    rig = Rig(seed, config)
    n = config.num_robots
    crew = next((s.crew for s in rig.sources if hasattr(s, "crew")), None)
    red = np.array([r.alliance == "red" for r in config.robots])
    lines = rig.sim._shooting._field  # noqa: SLF001
    zone = {True: lines.alliance_zone("red")[0], False: lines.alliance_zone("blue")[2]}
    touches, count = Touches(rig.sim, n), [Counter() for _ in range(n)]
    slow, passed, moving, teleop = np.zeros(n), {}, np.zeros(n), 0
    stands, stalls, spent = 0, [], []
    log = {k: [] for k in ("pose", "vel", "ball", "kind", "held", "sent", "score", "mode", "goal",
                           "hub", "shoot", "z")}  # fmt: skip
    if crew is not None:
        real = crew.observe

        def timed(state):
            t = time.perf_counter()
            real(state)
            if state.tick != timed.last:
                spent.append(time.perf_counter() - t)
            timed.last = state.tick

        timed.last = -1
        crew.observe = timed
    began = time.time()
    if fsd:
        rig.pilot.engage(rig.state)
    for tick in range(round(seconds / DT)):
        was = rig.state
        rig.step()
        s = rig.state
        for e in rig.sim.last_events:
            kind, i = getattr(e, "kind", None), getattr(e, "robot", -1)
            if kind == "CAPTURE":
                count[i]["taken"] += 1
            elif kind == "EXTAKE":
                count[i]["clogs"] += 1
            elif kind == "FIRED":
                x = was.robot_pose[i, 0]
                outside = x < zone[True] - 0.46 if red[i] else x > zone[False] + 0.46
                count[i]["passes" if outside else "shots"] += 1
                passed[e.data[0]] = i if outside else -1
            elif kind == "ARRIVAL":
                count[i]["points"] += bool(e.data[2])
            elif kind == "PASSED" and passed.pop(e.data[0], -1) == i:
                x = e.data[1]
                count[i]["landed"] += x > zone[True] if red[i] else x < zone[False]
        touches.step(tick, was.robot_pose, was.robot_vel)
        speed = np.hypot(s.robot_vel[:, 0], s.robot_vel[:, 1])
        asked = np.hypot(s.robot_last_controls[:, 0], s.robot_last_controls[:, 1])
        if s.match.match_state in (AUTO, TELEOP):
            still = (asked > 0.5) & (speed < 0.15)
            slow = np.where(still, slow + 1, 0)
            for i in np.flatnonzero(slow == 50):
                count[i]["stuck"] += 1.0
            for i in np.flatnonzero(slow > 50):
                count[i]["stuck"] += DT
        if s.match.match_state == TELEOP:
            teleop += 1
            moving += speed > 0.1
            stands = stands + 1 if speed[0] < 0.15 else 0
            if stands == 100:
                stalls.append(round(float(s.match.elapsed), 1))
        q = crew.mind if crew else None
        for k, v in dict(
            pose=s.robot_pose, vel=s.robot_vel[:, [0, 1, 5]], ball=s.fuel_pos.astype(np.float16),
            kind=s.fuel_state, held=s.robot_hopper, sent=s.robot_last_controls, z=s.robot_z,
            score=s.match.match_points, hub=s.match.hub_active, shoot=s.robot_shot_exit,
            mode=q.mode[0] if q else np.zeros(n), goal=q.goal[0] if q else np.zeros((n, 2)),
        ).items():  # fmt: skip
            if tick % 2 == 0:
                log[k].append(np.array(v))
    robots = []
    for i in range(n):
        c = count[i]
        mine = [t for t in touches.all if i in t[1:3]]
        kinds = np.bincount(np.searchsorted(SPEEDS, [t[3] for t in mine]), minlength=4)
        held = max((t for p, t in touches.longest.items() if i in p and red[p[0]] != red[p[1]]),
                   default=0)  # fmt: skip
        robots.append(dict(
            role="ours" if fsd and i == 0 else crew.source(i).role if crew else "old",
            red=bool(red[i]), skill=round(float(crew.mind.skill[0, i]), 2) if crew else 0.0,
            moving=round(100.0 * moving[i] / max(teleop, 1), 1), taken=c["taken"],
            points=c["points"], shots=c["shots"], passes=c["passes"], landed=c["landed"],
            stuck=round(c["stuck"], 1), clogs=c["clogs"], held_s=round(held * DT, 1),
            touches=kinds.tolist(),
            damage=round(float(s.robot_intake_damage[i]), 2),
        ))  # fmt: skip
    out = dict(
        seed=seed, strength=config.others.strength, fsd=fsd, score=s.match.match_points.tolist(),
        robots=robots, stalls=stalls, off=rig.pilot.why_off if fsd else "",
        engaged=bool(rig.pilot.engaged), wall=round(time.time() - began, 1),
        crew_us=[round(1e6 * float(np.percentile(spent[50:], p)), 1) for p in (50, 99, 100)]
        if len(spent) > 50 else [],
    )  # fmt: skip
    return out, log


def table(files) -> None:
    runs = [json.loads(Path(f).read_text()) for f in files]
    rows = [(r, m) for m in runs for r in m["robots"]]
    print(f"{len(runs)} matches, red {np.mean([m['score'][0] for m in runs]):.0f}, "
          f"blue {np.mean([m['score'][1] for m in runs]):.0f} points; alliances 10/50/90%: "
          f"{np.percentile([m['score'] for m in runs], (10, 50, 90)).round()}")  # fmt: skip
    print(f"{'role':9s}{'n':>4s}" + "".join(f"{k:>8s}" for k in KEYS)
          + "".join(f"{c:>12s}" for c in CLASSES))  # fmt: skip
    for role in ("ours", "scorer", "feeder", "defender", "old"):
        mine = [r for r, _ in rows if r["role"] == role]
        if not mine:
            continue
        print(f"{role:9s}{len(mine):4d}" + "".join(
            f"{np.mean([r[k] for r in mine]):8.1f}" for k in KEYS
        ) + "".join(f"{v:12.1f}" for v in np.mean([r["touches"] for r in mine], 0)))  # fmt: skip
        if role != "ours":
            low = [min(r[k] for r in mine) for k in KEYS]
            high = [max(r[k] for r in mine) for k in KEYS]
            print(f"{'  range':13s}" + "".join(
                f"{f'{a:.0f}-{b:.0f}':>8s}" for a, b in zip(low, high, strict=True)
            ))  # fmt: skip
    for m in runs:
        ours = m["robots"][0]
        print(m["seed"], m["score"], [(r["role"][0], r["points"]) for r in m["robots"]],
              "ours touched", sum(ours["touches"]), "stalls", m["stalls"], m["off"],
              "us", m["crew_us"], f"{m['wall']} s")  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("what", nargs="+")
    p.add_argument("--table", action="store_true")
    p.add_argument("--alone", action="store_true", help="no self-driving")
    p.add_argument("--strength", type=float)
    p.add_argument("--seconds", type=float, default=WHOLE)
    p.add_argument("--out", type=Path)
    p.add_argument("--keep", type=Path)
    a = p.parse_args()
    if a.table:
        return table(a.what)
    for seed in map(int, a.what):
        out, log = play(seed, a.strength, not a.alone, a.seconds)
        name = f"{'alone' if a.alone else 'fsd'}_{seed:03d}"
        print(json.dumps(out), flush=True)
        if a.out:
            a.out.mkdir(parents=True, exist_ok=True)
            (a.out / f"{name}.json").write_text(json.dumps(out))
        if a.keep:
            a.keep.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(a.keep / f"{name}.npz", **{k: np.array(v) for k, v in log.items()})


if __name__ == "__main__":
    main()
