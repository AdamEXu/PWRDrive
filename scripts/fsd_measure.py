"""Measure self-driving in the MuJoCo simulator, box build, no window.

    uv run python -m scripts.fsd_measure                     # both parts, about 6 minutes
    uv run python -m scripts.fsd_measure --part drive --record DIR    # and keep the states

drive: whole matches among the five scripted robots, engaged from the start of TELEOP to the end.
engage: random poses, headings and speeds; engaged at once, given 2 s to get 0.5 m of route
nearer to its goal.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from pwrdrive.fsd.field_map import BUMP, HALF, REACH, STRUCTURE
from pwrdrive.fsd.goals import REACHED_M, Kind
from pwrdrive.fsd.pilot import DT
from pwrdrive.fsd.rig import Rig

AUTO_TICKS = 1000
SLOW = 0.15  # m/s
STUCK_S = 2.0
WINDOW = 25  # ticks either side of a goal change
PATH_POINTS = 91
PROGRESS_M = 0.5
ENGAGE_TICKS = 100
FIELD_NAMES = ("guardrail", "alliance_wall", "hub", "tower", "outpost", "bump", "trench", "depot")
OLD = {"low_median": 0.031, "low_share": 1.0, "slow_share": 0.124, "mean_speed": 1.26}


class Log:
    """What the film needs of every tick, and what the table is worked out from."""

    def __init__(self, rig: Rig):
        self.rig, self.rows = rig, {}

    def tick(self) -> None:
        r = self.rig
        p, st = r.pilot, r.state
        path = np.full((PATH_POINTS, 2), np.nan, np.float32)
        if p.path is not None:
            path[:] = p.path.xy[-1]
            n = min(len(p.path.xy), PATH_POINTS)
            path[:n] = p.path.xy[:n]
        goal = lambda g: (np.nan,) * 3 if g is None else (g.x, g.y, g.kind is Kind.SCORE)  # noqa: E731
        row = {
            "tick": st.tick, "qpos": r.sim._data.qpos.astype(np.float32),  # noqa: SLF001
            "pose": st.robot_pose.copy(), "vel": st.robot_vel[0, :3].copy(), "path": path,
            "goal": goal(p.goal), "beyond": goal(p.beyond), "engaged": p.engaged,
            "held": st.robot_hopper[0],
        }  # fmt: skip
        for k, v in row.items():
            self.rows.setdefault(k, []).append(v)

    def save(self, path: Path, **more) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{k: np.array(v) for k, v in self.rows.items()}, **more)


def drive(seed: int, seconds: float, record: Path | None) -> dict:
    warnings.simplefilter("ignore")
    rig = Rig(seed)
    while rig.state.tick < AUTO_TICKS:
        rig.step()
    rig.contacts.touches.clear()
    rig.pilot.engage(rig.state)
    log = Log(rig)
    speed, xy, events, start = [], [], Counter(), rig.state.tick
    fuel0 = int(rig.state.match.teleop_fuel[1])
    for _ in range(round(seconds / DT)):
        rig.step()
        if not rig.pilot.engaged:
            break
        speed.append(float(np.hypot(*rig.state.robot_vel[0, :2])))
        xy.append(rig.state.robot_pose[0, :2].copy())
        for e in rig.sim.last_events:
            if getattr(e, "robot", None) == 0:
                events[e.kind] += 1
        if record:
            log.tick()
    changes = [(c.tick - start, c.goal.kind.value, c.reached, c.why) for c in rig.pilot.changes]
    if record:
        log.save(record / f"drive_{seed}.npz", seed=seed,
                 changes=np.array([(t + start, r) for t, _, r, _ in changes]))  # fmt: skip
    return {
        "seed": seed, "speed": speed, "xy": np.array(xy).tolist(), "changes": changes,
        "touches": [(t - start, n, v) for t, n, v in rig.contacts.touches],
        "events": dict(events), "alliance_fuel": int(rig.state.match.teleop_fuel[1]) - fuel0,
        "off": rig.pilot.why_off, "damage": float(rig.state.robot_intake_damage[0]),
    }  # fmt: skip


def _spans(mask: np.ndarray) -> list[tuple[int, int]]:
    edge = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(int), [0]))))
    return list(zip(edge[::2], edge[1::2], strict=True))


def drive_summary(runs: list[dict]) -> dict:
    lows, slow, counted, still = [], 0, 0, []
    for r in runs:
        v = np.array(r["speed"])
        lows += [v[max(t - WINDOW, 0) : t + WINDOW + 1].min() for t, *_ in r["changes"]]
        slow += int((v[50:] < SLOW).sum())
        counted += max(len(v) - 50, 0)
        still += [(r["seed"], a * DT, (b - a) * DT) for a, b in _spans(v < SLOW)
                  if (b - a) * DT > STUCK_S]  # fmt: skip
        xy, k = np.array(r["xy"]), round(STUCK_S / DT)
        gone = [np.hypot(*(xy[j : len(xy) - k + j] - xy[:-k]).T) for j in range(5, k + 1, 5)]
        near = np.max(gone, axis=0) < 0.3
        r["penned"] = [(r["seed"], a * DT, (b - a) * DT + STUCK_S) for a, b in _spans(near)]
    lows = np.array(lows)
    seconds = sum(len(r["speed"]) for r in runs) * DT
    done = [c for r in runs for c in r["changes"]]
    touches = [t for r in runs for t in r["touches"]]
    robots = [v for _, n, v in touches if n.startswith("robot")]
    field = [(n, v) for _, n, v in touches if not n.startswith("robot")]
    events = sum((Counter(r["events"]) for r in runs), Counter())
    kinds = Counter(next((k for k in FIELD_NAMES if n.startswith(k)), n) for n, _ in field)
    per = 135.0 / seconds
    return {
        "matches": len(runs), "engaged_s": seconds, "changes": len(done),
        "low_median": float(np.median(lows)), "low_share": float((lows < SLOW).mean()),
        "slow_share": slow / max(counted, 1),
        "mean_speed": float(np.mean(np.concatenate([r["speed"] for r in runs]))),
        "reached": sum(c[2] for c in done),
        "reached_pickup": sum(c[2] and c[1] == "pickup" for c in done),
        "reached_score": sum(c[2] and c[1] == "score" for c in done),
        "dropped": dict(Counter(c[3] for c in done if not c[2])),
        "reached_per_135s": sum(c[2] for c in done) * per,
        "balls_picked_up": events["CAPTURE"], "events": dict(events),
        "alliance_fuel": sum(r["alliance_fuel"] for r in runs),
        "field_contacts": len(field), "field_kinds": dict(kinds),
        "field_peak": max((v for _, v in field), default=0.0),
        "robot_contacts": len(robots), "robot_peak": max(robots, default=0.0),
        "still": still, "penned": [p for r in runs for p in r["penned"]],
        "ended": dict(Counter(r["off"] or "still engaged" for r in runs)),
        "intake_damage": [round(r["damage"], 2) for r in runs],
    }  # fmt: skip


def _corners(x, y, yaw, x0, x1, half):
    c, s = math.cos(yaw), math.sin(yaw)
    pts = np.array([(x0, -half), (x1, -half), (x1, half), (x0, half)])
    return pts @ np.array([[c, s], [-s, c]]) + (x, y)


def _overlap(a: np.ndarray, b: np.ndarray) -> bool:
    for poly in (a, b):
        for k in range(2):
            n = np.array([poly[k + 1, 1] - poly[k, 1], poly[k, 0] - poly[k + 1, 0]])
            p, q = a @ n, b @ n
            if p.max() <= q.min() or q.max() <= p.min():
                return False
    return True


def _fits(rig: Rig, x, y, yaw) -> bool:
    """Not inside a structure or another robot, the deployed intake included. The simulator accepts
    a start inside a wall, so this has to say no."""
    ours = _corners(x, y, yaw, -HALF, HALF, HALF), _corners(x, y, yaw, 0.0, REACH, 0.337)
    for x0, y0, x1, y1 in rig.pilot.field.solid:
        rect = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        if any(_overlap(p, rect) for p in ours):
            return False
    for ox, oy, oyaw in rig.state.robot_pose[1:]:
        theirs = _corners(ox, oy, oyaw, -HALF, REACH, HALF)
        if any(_overlap(p, theirs) for p in ours):
            return False
    return True


def _place_kind(rig: Rig, x, y) -> str:
    f = rig.pilot.field
    if f.trench_at(x, y, 0.0):
        return "in a trench"
    if f.kind[f.cell(x, y)] == BUMP:
        return "on a bump"
    if min(np.hypot(*(rig.state.robot_pose[1:, :2] - (x, y)).T)) < 1.3:
        return "against a robot"
    return "near a structure" if f.clearance(x, y) < 0.8 else "open"


def _sample(rig: Rig, rng) -> tuple:
    """Half anywhere, half within 0.15 m of touching something."""
    f, close = rig.pilot.field, rng.random() < 0.5
    while True:
        x, y = rng.uniform(0.0, f.length), rng.uniform(0.0, f.width)
        yaw = rng.uniform(-math.pi, math.pi)
        if not _fits(rig, x, y, yaw):
            continue
        if close and all(_fits(rig, x + 0.15 * math.cos(a), y + 0.15 * math.sin(a), yaw)
                         for a in np.linspace(0.0, math.tau, 8, endpoint=False)):  # fmt: skip
            continue
        v, way = rng.uniform(0.0, 2.0), rng.uniform(-math.pi, math.pi)
        return x, y, yaw, v * math.cos(way), v * math.sin(way)


def _to_go(field, goal) -> np.ndarray:
    """Metres of route to a goal, without the planner's prices: a bump is not a way through."""
    cost = np.where(field.kind == STRUCTURE, np.inf, np.where(field.kind == BUMP, 1e3, 1.0))
    return field.distances(*goal.xy, cost)


def _metres(field, dist, x, y) -> float:
    i, j = field.cell(x, y)
    if field.kind[i, j] == BUMP:
        free = np.argwhere(field.kind == 0)
        k = free[np.argmin(((free - (i, j)) ** 2).sum(axis=1))]
        return float(dist[tuple(k)] + 0.1 * np.hypot(*(k - (i, j))))
    return float(dist[i, j])


def engage(seed: int, count: int, record: Path | None, linger: int = 0) -> list[dict]:
    """`linger`: ticks to go on driving after each try is judged, for the film."""
    warnings.simplefilter("ignore")
    rig, rng = Rig(1000 + seed), np.random.default_rng(seed)
    while rig.state.tick < AUTO_TICKS:
        rig.step()
    log, out = Log(rig), []
    for k in range(count):
        rig.pilot.disengage()
        for _ in range(10):
            rig.step()
        x, y, yaw, vx, vy = _sample(rig, rng)
        kind = _place_kind(rig, x, y)
        field = rig.pilot.field
        rig.place(x, y, yaw, vx, vy, 0.17 if kind == "on a bump" else 0.0)
        refused = rig.pilot.engage(rig.state)
        rows0 = len(log.rows.get("tick", ()))
        first, best, reached, goal, top = len(rig.pilot.changes), 0.0, False, None, 0.0
        for _ in range(0 if refused else ENGAGE_TICKS):
            rig.step()
            if record:
                log.tick()
            px, py = rig.state.robot_pose[0, :2]
            top = max(top, float(np.hypot(*rig.state.robot_vel[0, :2])))
            reached |= any(c.reached for c in rig.pilot.changes[first:])
            if rig.pilot.goal is None or reached:
                break
            if rig.pilot.goal is not goal:
                if goal is None:
                    goal, dist = rig.pilot.goal, _to_go(field, rig.pilot.goal)
                    began = _metres(field, dist, x, y)
                else:
                    goal, dist = rig.pilot.goal, _to_go(field, rig.pilot.goal)
                    began = _metres(field, dist, px, py)
            best = max(best, began - _metres(field, dist, px, py))
        good = not refused and (reached or best >= PROGRESS_M)
        moved = float(np.hypot(*(rig.state.robot_pose[0, :2] - (x, y))))
        for _ in range(linger if rig.pilot.engaged else 0):
            rig.step()
            log.tick()
        rows = len(log.rows.get("tick", ()))
        out.append({"seed": seed, "k": k, "where": kind, "pose": (x, y, yaw), "vel": (vx, vy),
                    "refused": refused, "ok": bool(good), "progress": best,
                    "moved": moved, "rows": (rows0, rows)})  # fmt: skip
        if int(rig.state.match.match_state) == 3:
            break
    if record:
        log.save(record / f"engage_{seed}.npz", seed=seed)
    return out


def _when(spans: list) -> str:
    return ", ".join(f"seed {a} at {t:.0f} s for {d:.1f} s" for a, t, d in spans[:6])


def report_drive(s: dict) -> None:
    row = lambda name, new, old="", need="": print(f"  {name:58s}{new:>12s}{old:>10s}  {need}")  # noqa: E731
    print(f"\nDriving: {s['matches']} matches, {s['engaged_s']:.0f} s engaged, "
          f"{s['changes']} goal changes")  # fmt: skip
    row("", "MuJoCo", "old rig", "threshold")
    row("lowest speed within 0.5 s of a goal change, median, m/s", f"{s['low_median']:.2f}",
        f"{OLD['low_median']:.3f}", ">= 0.30")  # fmt: skip
    row("goal changes with that speed under 0.15 m/s", f"{100 * s['low_share']:.1f}%", "100%",
        "<= 20%")  # fmt: skip
    row("engaged time under 0.15 m/s", f"{100 * s['slow_share']:.1f}%", "12.4%", "<= 5%")
    row("mean speed, m/s", f"{s['mean_speed']:.2f}", f"{OLD['mean_speed']:.2f}")
    row(f"goals reached (robot centre within {REACHED_M} m)", str(s["reached"]))
    row("  pickup / score", f"{s['reached_pickup']} / {s['reached_score']}")
    row("goals reached per 135 s", f"{s['reached_per_135s']:.1f}")
    row("goals dropped before arrival", str(s["changes"] - s["reached"]), "", str(s["dropped"]))
    row("balls our robot picked up / fired",
        f"{s['balls_picked_up']} / {s['events'].get('FIRED', 0)}")  # fmt: skip
    row("contacts with field structures, peak m/s",
        f"{s['field_contacts']} / {s['field_peak']:.2f}", "", str(s["field_kinds"]))  # fmt: skip
    row("contacts with other robots, peak m/s", f"{s['robot_contacts']} / {s['robot_peak']:.2f}")
    row("times under 0.15 m/s for more than 2 s", str(len(s["still"])), "",
        _when(s["still"]))  # fmt: skip
    row("times within 0.3 m for more than 2 s", str(len(s["penned"])), "",
        _when(s["penned"]))  # fmt: skip
    print(f"  ended: {s['ended']}; intake damage per match (1 is broken): {s['intake_damage']}")


def report_engage(rows: list[dict]) -> None:
    ok = sum(r["ok"] for r in rows)
    print(f"\nEngaging: {ok} of {len(rows)} ({100 * ok / len(rows):.1f}%), threshold 95%")
    for kind in sorted({r["where"] for r in rows}):
        of = [r for r in rows if r["where"] == kind]
        print(f"  {kind:18s} {sum(r['ok'] for r in of):4d} of {len(of)}")
    for r in rows:
        if not r["ok"]:
            x, y, yaw = r["pose"]
            why = r["refused"] or f"{r['progress']:.2f} m nearer, moved {r['moved']:.2f} m"
            print(f"  failed {r['where']}: ({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f} deg) "
                  f"at {math.hypot(*r['vel']):.1f} m/s: {why}")  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--part", choices=("both", "drive", "engage"), default="both")
    p.add_argument("--matches", type=int, default=4)
    p.add_argument("--seconds", type=float, default=139.0, help="engaged per match, at most 139")
    p.add_argument("--poses", type=int, default=240)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--record", type=Path, help="keep the states of every tick here")
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    began, out = time.time(), {}
    batches = max(1, math.ceil(args.poses / 30))
    each = math.ceil(args.poses / batches)
    with ProcessPoolExecutor(args.workers, get_context("spawn")) as pool:
        drives = [pool.submit(drive, args.first_seed + i, args.seconds, args.record)
                  for i in range(args.matches)] if args.part != "engage" else []  # fmt: skip
        tries = [pool.submit(engage, args.first_seed + i, each, args.record)
                 for i in range(batches)] if args.part != "drive" else []  # fmt: skip
        if drives:
            out["drive"] = drive_summary([f.result() for f in drives])
        if tries:
            out["engage"] = [r for f in tries for r in f.result()]
    if "drive" in out:
        report_drive(out["drive"])
    if "engage" in out:
        report_engage(out["engage"])
    print(f"\n{time.time() - began:.0f} s")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
