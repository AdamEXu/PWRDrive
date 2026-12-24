"""The human players, the clock, the hubs' schedule, points and fouls."""

import math

import numpy as np

from ..api import FIELD, FLYING, IN_HUB, WAITING
from ..scenario import AT_MUZZLE, DT, Robot
from .base import (
    BLUE_HUB,
    BLUE_OUTPOST,
    HALF,
    MID,
    RED_HUB,
    RULES,
    behaviour,
    first,
    go,
    polar,
    scenario,
)

SHARE = ("share", 0.05)


@behaviour(
    "human player feeding",
    ("robot 1.8 m away", "robot 2.8 m away", "robot 3.3 m away", "other alliance's robot"),
    {
        "balls in 10 s": ("balls", 0.3),
        "first ball after": ("s", 0.04),
        "time between two": ("s", 0.04),
        "speed": ("m/s", 0.05),
        "direction": ("deg", 2.0),
        "comes out, sideways from the middle": ("m", 0.03),
        "distance from the wall after 3 s": ("m", 0.08),
    },
    runs=32,
)
class Feeding:
    @staticmethod
    def make(c, rng):
        r, a = (float(c.split()[1]) if "m away" in c else 1.8), math.radians(rng.uniform(0, 1.5))
        outpost = np.array([-0.4749, 0.6658])
        x, y = outpost + polar(r, a)
        side = "red" if c.startswith("other") else "blue"
        return scenario(660, [Robot(side, (x, y, a))], waiting=(24, 0), notes={"far": r})

    @staticmethod
    def measure(rec):
        out = [c for c in rec.went(WAITING, FIELD) if c.tick <= 500]
        ticks = [c.tick for c in out]
        v = np.array([rec.ball_vel[c.tick, c.ball, :2] for c in out]).reshape(-1, 2)
        y = [rec.ball_pos[c.tick, c.ball, 1] - BLUE_OUTPOST[1] for c in out]
        far = [rec.ball_pos[c.tick + 150, c.ball, 0] for c in out]
        return {
            "balls in 10 s": len(out),
            "first ball after": ticks[0] * DT if ticks else math.nan,
            "time between two": np.diff(ticks) * DT,
            "speed": np.hypot(*v.T),
            "direction": np.degrees(np.arctan2(v[:, 1], v[:, 0])),
            "comes out, sideways from the middle": y,
            "distance from the wall after 3 s": far,
        }


PHASES = {
    "AUTO": (0, 20),
    "transition": (20, 30),
    "shift 1": (30, 55),
    "shift 2": (55, 80),
    "shift 3": (80, 105),
    "shift 4": (105, 130),
    "endgame": (130, 160),
}


@behaviour(
    "clock, hubs and points",
    ("red ahead after AUTO", "blue ahead after AUTO", "level after AUTO"),
    {f"red hub on in {p}": ("share", 0.01) for p in PHASES}
    | {f"blue hub on in {p}": ("share", 0.01) for p in PHASES}
    | {
        "AUTO ends at": ("s", 0.03),
        "match ends at": ("s", 0.03),
        "red hub announced off at": ("s", 0.05),
        "counts with the hub on": SHARE,
        "counts 0-2.8 s after it goes off": SHARE,
        "counts from 3.2 s after it goes off": SHARE,
        "counts after the end, shot before it": SHARE,
        "counts, shot after the end": SHARE,
        "points per ball counted": ("points", 0.01),
        "AUTO balls counted up to": ("s", 0.6),
        "AUTO balls": ("balls", 0.5),
    },
    runs=8,
)
class Clock:
    @staticmethod
    def make(c, rng):
        side = float(rng.uniform(-0.4, 0.4))
        robots = [
            Robot("red", (RED_HUB[0] + 2.4, RED_HUB[1] + side, math.pi), held=0),
            Robot("blue", (BLUE_HUB[0] - 2.4, BLUE_HUB[1] - side, 0.0)),
        ]
        gives = []
        for i, first_half in ((0, c.startswith("blue")), (1, c.startswith("red"))):
            start = 1000 if first_half else 60
            gives += [(t, i, AT_MUZZLE) for t in range(start + int(rng.integers(20)), 8140, 40)]
        return scenario(8300, robots, spare=40, gives=sorted(gives), match="running", ball_every=5)

    @staticmethod
    def measure(rec):
        out, t = {}, np.arange(rec.scenario.ticks + 1) * DT
        for i, who in enumerate(("red", "blue")):
            for p, (a, b) in PHASES.items():
                k = (t > a + 0.05) & (t < b - 0.05)
                out[f"{who} hub on in {p}"] = rec.hub_on[k, i].mean()
        state = rec.match_state
        out["AUTO ends at"] = (first(state == 2) or math.nan) * DT
        out["match ends at"] = (first(state == 3) or math.nan) * DT
        off = first(rec.hub_on[:, 0] == 0)
        out["red hub announced off at"] = math.nan if off is None else off * DT
        count = rec.auto_fuel + rec.teleop_fuel
        rose = np.diff(count, axis=0, prepend=count[:1]) > 0
        went = {k: [] for k in ("on", "grace", "late", "end", "over")}
        off_at = {}
        for c in rec.changes:
            if c.now == FLYING:
                off_at[c.ball] = c.tick
            if (c.was, c.now) != (FLYING, IN_HUB):
                continue
            i = c.robot
            counted = float(rose[c.tick : c.tick + 1, i].any())
            on = rec.hub_on[: c.tick, i].astype(bool)
            since = 0.0 if on[-1] else (len(on) - 1 - np.flatnonzero(on)[-1]) * DT
            now = c.tick * DT
            if now > 160.0:
                went["end" if off_at[c.ball] <= 8000 else "over"].append(counted)
            elif on[-1]:
                went["on"].append(counted)
            elif since < 2.8:
                went["grace"].append(counted)
            elif since > 3.2:
                went["late"].append(counted)
        out |= {
            "counts with the hub on": went["on"],
            "counts 0-2.8 s after it goes off": went["grace"],
            "counts from 3.2 s after it goes off": went["late"],
            "counts after the end, shot before it": went["end"],
            "counts, shot after the end": went["over"],
        }
        total = count[-1].sum()
        out["points per ball counted"] = rec.points[-1].sum() / total if total else math.nan
        last = np.flatnonzero(np.diff(rec.auto_fuel, axis=0).any(1))
        out["AUTO balls counted up to"] = (last[-1] + 1) * DT if len(last) else math.nan
        out["AUTO balls"] = rec.auto_fuel[-1].sum()
        return out


@behaviour(
    "fouls",
    ("over the middle in AUTO", "touching the middle in AUTO", "shot from outside its zone"),
    {
        "points for the other side": ("points", 0.5),
        "points for its own side": ("points", 0.5),
        "given at": ("s", 0.1),
    },
    runs=12,
    stale=(RULES,),
    proof_runs=6,
)
class Fouls:
    @staticmethod
    def make(c, rng):
        y = rng.uniform(3.5, 4.5)
        if c.startswith("shot"):
            robot = Robot("blue", (BLUE_HUB[0] + 2.8, y, 0.0))
            return scenario(1200, [robot], spare=1, gives=[(1040, 0, AT_MUZZLE)], match="running")
        to = MID[0] + HALF * (1.0 if c.startswith("over") else 0.0) + 0.25 * c.startswith("over")
        x = to - 1.2
        rows = [go(10, 0, 1.0), go(10 + round(1.22 * 50), 0)]
        return scenario(200, [Robot("blue", (x, y, 0.0))], schedule=rows, match="running")

    @staticmethod
    def measure(rec):
        k = first(rec.points[:, 0] > 0)
        return {
            "points for the other side": rec.points[-1, 0],
            "points for its own side": rec.points[-1, 1],
            "given at": math.nan if k is None else k * DT,
        }
