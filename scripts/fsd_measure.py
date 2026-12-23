"""Measure self-driving in the MuJoCo simulator, box build, no window.

    uv run python -m scripts.fsd_measure                     # both parts, about 6 minutes
    uv run python -m scripts.fsd_measure --part drive --record DIR    # and keep the states

drive: whole matches among the five scripted robots, engaged from the start of TELEOP to the end,
and the same matches again with the simulator's scripted driver in our robot's place.
engage: random poses, headings and speeds, a third of them standing still; whether each engage is
accepted, and whether the robot is 0.5 m of route nearer to its goal within 2 s. One that is not
is followed for 10 s more.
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

from pwrdrive.fakerobot.dash_feed import TELEOP
from pwrdrive.fsd.field_map import BUMP, HALF, REACH, STRUCTURE
from pwrdrive.fsd.goals import Kind
from pwrdrive.fsd.lookahead import OUTLINE
from pwrdrive.fsd.pilot import DT
from pwrdrive.fsd.rig import Rig

SLOW = 0.15  # m/s
STUCK_S = 2.0
WINDOW = 25  # ticks either side of a goal change
PATH_POINTS = 91
PROGRESS_M = 0.5
ENGAGE_TICKS = 100
FOLLOW_TICKS = 500  # more, for a try that has made no progress by then
MOVING = 0.3  # m/s
BETWEEN_TICKS = 50
STANDING = 1 / 3  # of the tries
FIELD_NAMES = ("guardrail", "alliance_wall", "hub", "tower", "outpost", "bump", "trench", "depot")
FULL = 3  # balls, all the robot holds
HARD = 0.3  # m/s, a contact above this is a hit
HANG_S = 1.0  # s under SLOW on a bump or in a trench mouth


class Log:
    """What the film needs of every tick, and what the table is worked out from."""

    def __init__(self, rig: Rig):
        self.rig, self.rows = rig, {}

    def tick(self, scored: int = 0, points: int = 0) -> None:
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
            "held": st.robot_hopper[0], "scored": scored, "points": points,
        }  # fmt: skip
        for k, v in row.items():
            self.rows.setdefault(k, []).append(v)

    def save(self, path: Path, **more) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{k: np.array(v) for k, v in self.rows.items()}, **more)


class Game:
    """Robot 0's balls. A load is every ball taken in since the robot was last empty; it is a full
    cycle once one of them has gone into the hub."""

    def __init__(self):
        self.count, self.loads, self.load_of = Counter(), [], {}
        self.empty = True

    def tick(self, events, held: int) -> None:
        for e in events:
            if getattr(e, "robot", None) != 0:
                continue
            self.count[e.kind] += 1
            if e.kind == "CAPTURE":
                if self.empty:
                    self.loads.append([0, 0])
                    self.empty = False
                self.loads[-1][0] += 1
                self.load_of[e.data[0]] = len(self.loads) - 1
            elif e.kind == "ARRIVAL":
                self.count["points"] += bool(e.data[2])
                k = self.load_of.pop(e.data[0], None)
                if k is not None:
                    self.loads[k][1] += 1
        if held == 0:
            self.empty = True

    def summary(self) -> dict:
        c = self.count
        return {
            "picked_up": c["CAPTURE"], "fired": c["FIRED"], "scored": c["ARRIVAL"],
            "points": c["points"], "missed": c["MISSED"], "spat_out": c["EXTAKE"],
            "cycles": sum(hit > 0 for _, hit in self.loads),
            "full_loads": sum(n >= FULL for n, _ in self.loads),
        }  # fmt: skip


def _place(rig: Rig) -> str:
    """Where the robot is, as far as it can get stuck there."""
    x, y, yaw = rig.state.robot_pose[0]
    f = rig.pilot.field
    c, s = math.cos(yaw), math.sin(yaw)
    pts = OUTLINE @ np.array([[c, s], [-s, c]]) + (x, y)
    if any(((pts > b[:2]) & (pts < b[2:])).all(axis=1).any() for b in f.bumps):
        return "bump"
    if f.trench_at(x, y, 0.0):
        return "trench"
    return "trench mouth" if f.trench_at(x, y, 0.75) else "open"


def drive(seed: int, seconds: float, record: Path | None, scripted: bool = False) -> dict:
    warnings.simplefilter("ignore")
    rig = Rig(seed)
    while rig.state.match.match_state < TELEOP:
        rig.step()
    rig.contacts.touches.clear()
    if scripted:
        rig.hand_to_script()
    else:
        rig.pilot.engage(rig.state)
    game, places = Game(), []
    points0 = int(rig.state.match.match_points[1])
    log = Log(rig)
    speed, xy, start = [], [], rig.state.tick
    for _ in range(round(seconds / DT)):
        rig.step()
        if not (scripted or rig.pilot.engaged):
            break
        speed.append(float(np.hypot(*rig.state.robot_vel[0, :2])))
        xy.append(rig.state.robot_pose[0, :2].copy())
        places.append(_place(rig))
        game.tick(rig.sim.last_events, int(rig.state.robot_hopper[0]))
        if record:
            log.tick(game.count["ARRIVAL"], game.count["points"])
    changes = [(c.tick - start, c.goal.kind.value, c.reached, c.why) for c in rig.pilot.changes]
    if record:
        log.save(record / f"drive_{seed}.npz", seed=seed,
                 changes=np.array([(t + start, r) for t, _, r, _ in changes]))  # fmt: skip
    return {
        "seed": seed, "speed": speed, "xy": np.array(xy).tolist(), "changes": changes,
        "touches": [(t - start, n, v, *(round(float(q), 2) for q in xy[t - start - 1]))
                    for t, n, v in rig.contacts.touches],
        "places": places, "game": game.summary(),
        "alliance_points": int(rig.state.match.match_points[1]) - points0,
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
        r["penned"] = [(r["seed"], a * DT, (b - a) * DT + STUCK_S, r["places"][a])
                       for a, b in _spans(near)]  # fmt: skip
        r["hung"] = [(r["seed"], a * DT, (b - a) * DT, r["places"][a]) for a, b in _spans(v < SLOW)
                     if (b - a) * DT > HANG_S and r["places"][a] != "open"]  # fmt: skip
    lows = np.array(lows)
    seconds = sum(len(r["speed"]) for r in runs) * DT
    done = [c for r in runs for c in r["changes"]]
    touches = [t for r in runs for t in r["touches"]]
    robots = [v for _, n, v, *_ in touches if n.startswith("robot")]
    field = [(n, v) for _, n, v, *_ in touches if not n.startswith("robot")]
    hung = [h for r in runs for h in r["hung"]]
    kinds = Counter(next((k for k in FIELD_NAMES if n.startswith(k)), n) for n, _ in field)
    per = 135.0 / seconds
    return {
        "matches": len(runs), "engaged_s": seconds, "changes": len(done),
        "low_median": float(np.median(lows)) if len(lows) else math.nan,
        "low_share": float((lows < SLOW).mean()) if len(lows) else math.nan,
        "slow_share": slow / max(counted, 1),
        "mean_speed": float(np.mean(np.concatenate([r["speed"] for r in runs]))),
        "reached": sum(c[2] for c in done),
        "reached_pickup": sum(c[2] and c[1] == "pickup" for c in done),
        "reached_score": sum(c[2] and c[1] == "score" for c in done),
        "dropped": dict(Counter(c[3] for c in done if not c[2])),
        "reached_per_135s": sum(c[2] for c in done) * per,
        "games": [r["game"] | {"seed": r["seed"], "alliance_points": r["alliance_points"]}
                  for r in runs],
        "touches": [(r["seed"], *t) for r in runs for t in r["touches"]],
        "field_contacts": len(field), "field_kinds": dict(kinds),
        "field_peak": max((v for _, v in field), default=0.0),
        "field_hard": sum(v > HARD for _, v in field),
        "hung_bump": [h for h in hung if h[3] == "bump"],
        "hung_trench": [h for h in hung if h[3] != "bump"],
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
    if f.trench_at(x, y, 0.9):
        return "in a trench mouth"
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
        v *= rng.random() >= STANDING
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


def _another(new, old) -> bool:
    """A pickup goal moves with its ball; that is still the same goal."""
    return new.kind is not old.kind or new.distance(*old.xy) > 0.6


def _doing(rig: Rig) -> str:
    p = rig.pilot
    if p.goal is None:
        return "no goal, holding still"
    moving = np.hypot(*rig.state.robot_vel[0, :2]) > SLOW
    return f"{'driving' if moving else 'standing'} to {p.goal.kind.value}"


def engage(seed: int, count: int, record: Path | None, linger: int = 0,
           only: tuple[int, ...] = ()) -> list[dict]:  # fmt: skip
    """Every try starts from a world no earlier try has touched, so a seed gives the same starts
    whatever the pilot does. `linger`: ticks to go on driving after each try is judged, for the
    film."""
    warnings.simplefilter("ignore")
    rig, rng = Rig(1000 + seed), np.random.default_rng(seed)
    while rig.state.match.match_state < TELEOP:
        rig.step()
    log, out, saved = Log(rig), [], rig.save()
    for k in range(count):
        rig.pilot.disengage()
        rig.load(saved)
        for _ in range(BETWEEN_TICKS):
            rig.step()
        saved = rig.save()
        x, y, yaw, vx, vy = _sample(rig, rng)
        kind = _place_kind(rig, x, y)
        field = rig.pilot.field
        if only and k not in only:
            continue
        rig.place(x, y, yaw, vx, vy)
        refused = rig.pilot.engage(rig.state)
        rows0 = len(log.rows.get("tick", ()))
        first, best, goal, took, moving, trail = len(rig.pilot.changes), 0.0, None, None, None, []
        for n in range(1, 1 if refused else ENGAGE_TICKS + FOLLOW_TICKS + 1):
            rig.step()
            if record:
                log.tick()
            px, py = rig.state.robot_pose[0, :2]
            speed = float(np.hypot(*rig.state.robot_vel[0, :2]))
            if moving is None and speed > MOVING and n > 10:
                moving = n * DT
            if n <= ENGAGE_TICKS:
                trail.append((speed, _doing(rig)))
            if not rig.pilot.engaged:
                break
            if best >= PROGRESS_M or any(c.reached for c in rig.pilot.changes[first:]):
                took = n * DT
                break
            if rig.pilot.goal is None:
                continue
            if goal is None or _another(rig.pilot.goal, goal):
                if goal is None:
                    goal, dist = rig.pilot.goal, _to_go(field, rig.pilot.goal)
                    began = _metres(field, dist, x, y)
                else:
                    goal, dist = rig.pilot.goal, _to_go(field, rig.pilot.goal)
                    began = _metres(field, dist, px, py)
            best = max(best, began - _metres(field, dist, px, py))
        good = took is not None and took <= ENGAGE_TICKS * DT
        doing = Counter(d for _, d in trail).most_common(2)
        moved = float(np.hypot(*(rig.state.robot_pose[0, :2] - (x, y))))
        for _ in range(linger if rig.pilot.engaged else 0):
            rig.step()
            log.tick()
        rows = len(log.rows.get("tick", ()))
        out.append({"seed": seed, "k": k, "where": kind, "pose": (x, y, yaw), "vel": (vx, vy),
                    "refused": refused, "ok": good, "progress": best, "took": took,
                    "moving": moving, "off": "" if refused else rig.pilot.why_off,
                    "mean_speed": float(np.mean([v for v, _ in trail] or [0.0])),
                    "doing": ", ".join(f"{d} {c * DT:.1f} s" for d, c in doing),
                    "moved": moved, "rows": (rows0, rows)})  # fmt: skip
    if record:
        log.save(record / f"engage_{seed}.npz", seed=seed)
    return out


def _when(spans: list) -> str:
    return ", ".join(f"seed {a} at {t:.0f} s for {d:.1f} s {' '.join(w)}"
                     for a, t, d, *w in spans[:6])  # fmt: skip


GAME = ("picked_up", "fired", "scored", "points", "missed", "spat_out", "cycles", "full_loads",
        "alliance_points")  # fmt: skip


def report_game(ours: dict, theirs: dict) -> None:
    print("\nThe game, per match: self-driving / scripted driver in the same robot, same seeds")
    print("  seed  " + "".join(f"{k.replace('_', ' '):>16s}" for k in GAME))
    pairs = list(zip(ours["games"], theirs["games"], strict=True))
    for a, b in pairs:
        print(f"  {a['seed']:<6d}" + "".join(f"{f'{a[k]} / {b[k]}':>16s}" for k in GAME))
    mean = lambda j, k: np.mean([p[j][k] for p in pairs])  # noqa: E731
    print("  mean  " + "".join(f"{f'{mean(0, k):.1f} / {mean(1, k):.1f}':>16s}" for k in GAME))


def report_drive(s: dict, t: dict) -> None:
    def row(name, key, need="", note=""):
        print(f"  {name:58s}{key(s):>14s}{key(t):>12s}  {need:8s}{note}")

    per = lambda n, d: f"{n} ({n * 135.0 / d['engaged_s']:.1f})"  # noqa: E731
    print(f"\nDriving: {s['matches']} matches, {s['engaged_s']:.0f} s engaged, "
          f"{s['changes']} goal changes; counts per 135 s in brackets")  # fmt: skip
    print(f"  {'':58s}{'self-driving':>14s}{'scripted':>12s}  threshold")
    row("lowest speed within 0.5 s of a goal change, median, m/s",
        lambda d: f"{d['low_median']:.2f}", ">= 0.30")  # fmt: skip
    row("goal changes with that speed under 0.15 m/s",
        lambda d: f"{100 * d['low_share']:.1f}%", "<= 20%")  # fmt: skip
    row("time under 0.15 m/s", lambda d: f"{100 * d['slow_share']:.1f}%", "<= 5%")
    row("mean speed, m/s", lambda d: f"{d['mean_speed']:.2f}")
    row("goals reached: pickup / score", lambda d: f"{d['reached_pickup']} / {d['reached_score']}")
    row("goals dropped before arrival", lambda d: str(d["changes"] - d["reached"]), "",
        str(s["dropped"]))  # fmt: skip
    row("contacts with field structures", lambda d: per(d["field_contacts"], d), "<= (2)",
        str(s["field_kinds"]))  # fmt: skip
    row("  above 0.3 m/s", lambda d: str(d["field_hard"]), "0")
    row("  peak, m/s", lambda d: f"{d['field_peak']:.2f}", "<= 0.3")
    row("contacts with other robots", lambda d: per(d["robot_contacts"], d))
    row("  peak, m/s", lambda d: f"{d['robot_peak']:.2f}")
    row("hangs on a bump over 1 s", lambda d: str(len(d["hung_bump"])), "0", _when(s["hung_bump"]))
    row("jams in a trench or its mouth over 1 s", lambda d: str(len(d["hung_trench"])), "0",
        _when(s["hung_trench"]))  # fmt: skip
    row("times under 0.15 m/s for more than 2 s", lambda d: str(len(d["still"])), "",
        _when(s["still"]))  # fmt: skip
    row("times within 0.3 m for more than 2 s", lambda d: str(len(d["penned"])), "0",
        _when(s["penned"]))  # fmt: skip
    print(f"  ended: {s['ended']}; intake damage per match (1 is broken): {s['intake_damage']}")
    for seed, tick, name, v, x, y in s["touches"]:
        print(f"  touched {name}: seed {seed} at {tick * DT:.1f} s, ({x}, {y}), {v:.2f} m/s")


def report_engage(rows: list[dict]) -> None:
    def share(name, of, key, need=""):
        n = sum(map(key, of))
        print(f"  {name:24s}{n:4d} of {len(of):3d} ({100 * n / max(len(of), 1):.1f}%)  {need}")

    print("\nEngaging")
    share("accepted", rows, lambda r: not r["refused"], "100%")
    share("progress within 2 s", rows, lambda r: r["ok"], ">= 95%")
    share("progress within 12 s", rows, lambda r: r["took"] is not None, "100%")
    print("  progress within 2 s by start:")
    for kind in sorted({r["where"] for r in rows}):
        share("  " + kind, [r for r in rows if r["where"] == kind], lambda r: r["ok"])
    share("  standing still", [r for r in rows if not any(r["vel"])], lambda r: r["ok"])
    for r in rows:
        if not r["ok"]:
            x, y, yaw = r["pose"]
            after = lambda t: "never" if t is None else f"after {t:.1f} s"  # noqa: E731
            why = f"refused: {r['refused']}" if r["refused"] else (
                f"moving {after(r['moving'])}, 0.5 m nearer {after(r['took'])}; first 2 s: "
                f"{r['doing']}, mean {r['mean_speed']:.1f} m/s"
                + (f"; off: {r['off']}" if r["off"] else "")
            )  # fmt: skip
            print(f"  late {r['where']}, seed {r['seed']} try {r['k']}: "
                  f"({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f} deg) "
                  f"at {math.hypot(*r['vel']):.1f} m/s: {why}")  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--part", choices=("both", "drive", "engage"), default="both")
    p.add_argument("--matches", type=int, default=4)
    p.add_argument("--seconds", type=float, default=139.0, help="engaged per match, at most 139")
    p.add_argument("--poses", type=int, default=240)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--no-baseline", action="store_true", help="skip the scripted driver's matches")
    p.add_argument("--record", type=Path, help="keep the states of every tick here")
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    began, out = time.time(), {}
    batches = max(1, math.ceil(args.poses / 30))
    each = math.ceil(args.poses / batches)
    with ProcessPoolExecutor(args.workers, get_context("spawn")) as pool:
        seeds = range(args.first_seed, args.first_seed + args.matches)
        drives, scripts = ([], []) if args.part == "engage" else (
            [pool.submit(drive, k, args.seconds, args.record) for k in seeds],
            [] if args.no_baseline
            else [pool.submit(drive, k, args.seconds, None, True) for k in seeds],
        )  # fmt: skip
        tries = [pool.submit(engage, args.first_seed + i, each, args.record)
                 for i in range(batches)] if args.part != "drive" else []  # fmt: skip
        if drives:
            out["drive"] = drive_summary([f.result() for f in drives])
            out["scripted"] = drive_summary([f.result() for f in scripts]) if scripts else None
        if tries:
            out["engage"] = [r for f in tries for r in f.result()]
    if "drive" in out:
        report_drive(out["drive"], out["scripted"] or out["drive"])
        report_game(out["drive"], out["scripted"] or out["drive"])
    if "engage" in out:
        report_engage(out["engage"])
    print(f"\n{time.time() - began:.0f} s")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
