"""Balls going in at the intake, through the robot and out at the shooter. Robot 0 is ours and keeps
none: what is aboard is on its way through. The others, robot 1 here, have an older intake that can
be full."""

import math

import numpy as np

from ..api import FIELD, FLYING, HELD, IN_HUB
from ..scenario import AT_MOUTH, DT, Robot
from .base import (
    BLUE_HUB,
    INTAKE,
    MID,
    REACH,
    ahead,
    ball,
    behaviour,
    first,
    go,
    hexagon,
    polar,
    scenario,
    wrap,
)

LATER = dict(stale=(INTAKE,))
SHARE = ("share", 0.05)
M = ("m", 0.06)


PARKED = Robot("blue", (2.0, 6.2, 0.0))  # our robot, out of the way


def meet(rng, v, turn=0.0, off=0.0, ours=True):
    """The robot drives at `v` towards a ball at the middle of the field, its nose `turn` rad off
    its way, so that the ball meets the intake `off` metres from its middle. A robot that did not
    slow down would have it at the intake at tick 40."""
    way = float(rng.choice((-1, 1))) * math.radians(90 + rng.uniform(-30, 30))
    yaw = way + turn
    nose = np.array(MID) - (np.array(polar(REACH, yaw)) - np.array(polar(off, yaw + math.pi / 2)))
    at = nose - np.array(polar(0.8 * v, way))
    vel = (*polar(v, way), 0.0)
    robots = [Robot("blue", (*at, yaw), vel=vel)]
    k = 0 if ours else 1
    if not ours:
        robots.insert(0, PARKED)
    stop = 40 + round(50 * 0.8 / max(v, 0.4))
    rows = [go(0, k, *vel[:2], intake=True), go(stop, k, intake=True)]
    return scenario(stop + 60, robots, schedule=rows, balls=[ball(*MID)])


APPROACH = {
    "0.5 m/s": (0.5, 0, 0),
    "1 m/s": (1.0, 0, 0),
    "2 m/s": (2.0, 0, 0),
    "3 m/s": (3.0, 0, 0),
    "1 m/s, 0.2 m off the middle": (1.0, 0, 0.2),
    "1 m/s, 0.3 m off the middle": (1.0, 0, 0.3),
    "1 m/s, nose turned 30 deg": (1.0, 30, 0),
    "1 m/s, nose turned 60 deg": (1.0, 60, 0),
    "1 m/s, sideways": (1.0, 90, 0),
}


ONE = {
    "taken in": SHARE,
    "taken in after": ("s", 0.03),
    "ball pushed before that": M,
    "ball's distance from the start if missed": ("m", 0.15),
    "jams": ("share", 0.04),
}


@behaviour(
    "taking in one ball",
    APPROACH,
    ONE,
    runs=150,
    proof_runs=100,
    **LATER,
)
class One:
    @staticmethod
    def make(c, rng):
        v, turn, off = APPROACH[c]
        side = float(rng.choice((-1, 1)))
        return meet(rng, v, side * math.radians(turn), off * float(rng.choice((-1, 1))))

    @staticmethod
    def measure(rec):
        me = len(rec.scenario.robots) - 1
        into = rec.went(FIELD, HELD, me)
        p = rec.ball_pos[:, 0, :2]
        far = np.hypot(*(p - p[0]).T)
        out = {"taken in": float(bool(into)), "jams": float((rec.jammed[:, me] > 0).any())}
        if into:
            k = into[0].tick
            return out | {"taken in after": (k - 40) * DT, "ball pushed before that": far[k - 1]}
        return out | {"ball's distance from the start if missed": far[-1]}


OTHERS = {k: APPROACH[k] for k in ("0.5 m/s", "1 m/s", "2 m/s", "3 m/s")}
OTHERS |= {"1 m/s, 0.3 m off the middle": (1.0, 0, 0.3), "1 m/s, nose turned 60 deg": (1.0, 60, 0)}


@behaviour("another robot taking in one ball", OTHERS, ONE, runs=150)
class OtherOne:
    @staticmethod
    def make(c, rng):
        v, turn, off = OTHERS[c]
        side, end = float(rng.choice((-1, 1))), float(rng.choice((-1, 1)))
        return meet(rng, v, side * math.radians(turn), off * end, ours=False)

    measure = One.measure


@behaviour(
    "how soon another robot takes a ball in",
    ("1 m/s",),
    {"taken in after": ("s", 0.005)},
    runs=1500,
)
class OtherSoon:
    """So many runs because a catch rate 15% off comes to 0.01 s here."""

    @staticmethod
    def make(c, rng):
        s = meet(rng, 1.0, ours=False)
        s.ticks = 75
        return s

    @staticmethod
    def measure(rec):
        return {"taken in after": One.measure(rec).get("taken in after", math.nan)}


@behaviour(
    "another robot filling up",
    ("pile, 0.7 m/s", "pile, 1.5 m/s"),
    {
        "aboard at the end": ("balls", 0.15),
        "taken in after 1 s": ("balls", 0.2),
        "taken in after 2 s": ("balls", 0.2),
        "most aboard": ("balls", 0.15),
        "full after": ("s", 0.15),
        "jams": ("share", 0.05),
    },
    runs=60,
)
class Filling:
    @staticmethod
    def make(c, rng):
        v = float(c.split()[-2])
        robot = Robot("blue", (6.0, MID[1] + rng.uniform(-0.3, 0.3), 0.0))
        return scenario(
            300,
            [PARKED, robot],
            balls=hexagon(72, (8.4, MID[1]), 9, 0.16, 1, rng),
            trigger=True,
            schedule=[go(0, 1, v, intake=True)],
        )

    @staticmethod
    def measure(rec):
        held = rec.held[:, 1]
        ticks = [c.tick for c in rec.changes if c.now == HELD and c.robot == 1]
        start = first(rec.pose[:, 1, 0] > 8.4 - 4 * 0.1386 - REACH)
        full = first(held >= 3)
        count = lambda t: sum(k <= start + 50 * t for k in ticks) if start else math.nan  # noqa: E731
        return {
            "aboard at the end": held[-1],
            "most aboard": held.max(),
            "taken in after 1 s": count(1),
            "taken in after 2 s": count(2),
            "full after": (full - start) * DT if full and start else math.nan,
            "jams": float((rec.jammed[:, 1] > 0).any()),
        }


THROUGH = {
    "from intake to shot": ("s", 0.06),
    "balls per second out": ("1/s", 0.1),
    "time between two shots": ("s", 0.05),
    "gets out by itself": SHARE,
    "jams": ("share", 0.04),
}


@behaviour(
    "way through the robot",
    ("one ball", "a ball every 0.5 s", "a ball every 0.2 s"),
    THROUGH,
    runs=60,
    proof_runs=16,
    **LATER,
)
class Through:
    @staticmethod
    def make(c, rng, ours=True):
        every = {"one ball": 0, "a ball every 0.5 s": 25, "a ball every 0.2 s": 10}[c]
        gives = (
            [(60, 0, AT_MOUTH)] if not every else [(t, 0, AT_MOUTH) for t in range(60, 460, every)]
        )
        robots = [Robot("blue", (BLUE_HUB[0] - 2.6, BLUE_HUB[1] + rng.uniform(-0.8, 0.8), 0.0))]
        if not ours:
            robots.insert(0, PARKED)
            gives = [(t, 1, where) for t, _, where in gives]
        return scenario(
            760,
            robots,
            spare=len(gives),
            gives=gives,
            schedule=[go(0, len(robots) - 1, intake=True)],
        )

    @staticmethod
    def measure(rec):
        into = {c.ball: c.tick for c in rec.changes if c.now == HELD}
        me = len(rec.scenario.robots) - 1
        outs = {c.ball: c.tick for c in rec.went(HELD, FLYING, me)}
        ticks = sorted(outs.values())
        steady = [t for t in ticks if 260 < t <= 460]
        many = len(rec.scenario.gives) > 1
        return {
            "from intake to shot": [(outs[b] - into[b]) * DT for b in outs if b in into],
            "balls per second out": len(steady) / 4.0 if many else math.nan,
            "time between two shots": np.diff(ticks) * DT,
            "gets out by itself": [float(b in outs) for b in into],
            "jams": float((rec.jammed[:, me] > 0).any()),
        }


@behaviour(
    "another robot's way through",
    ("one ball", "a ball every 0.5 s", "a ball every 0.2 s"),
    THROUGH,
    runs=60,
)
class OtherThrough:
    @staticmethod
    def make(c, rng):
        return Through.make(c, rng, ours=False)

    measure = Through.measure


@behaviour(
    "collecting and shooting at once",
    ("loose balls, 1 m/s", "loose balls, 2 m/s", "pile, 1 m/s"),
    {
        "balls taken in per second": ("1/s", 0.15),
        "balls shot per second": ("1/s", 0.15),
        "shots that go in": SHARE,
        "from intake to shot": ("s", 0.06),
        "balls offered that are taken in": SHARE,
        "balls lying there moved by": M,
        "jams": ("1/s", 0.03),
        "robot's speed": ("m/s", 0.05),
    },
    runs=60,
    proof_runs=16,
    **LATER,
)
class Flow:
    @staticmethod
    def make(c, rng):
        v = float(c.split()[-2])
        x0, y0 = BLUE_HUB[0] - 2.7, 0.9 if not c.startswith("pile") else 1.2
        ticks = round(50 * 5.0 / v)
        if c.startswith("pile"):
            balls = hexagon(72, (x0, 3.2), 6, 0.16, 1, rng, math.pi / 2)
        else:
            balls = [
                ball(x0 + rng.uniform(-0.45, 0.45), 2.0 + 0.2 * k + rng.uniform(-0.02, 0.02))
                for k in range(20)
            ]
        robot = Robot("blue", (x0, y0, math.pi / 2))
        rows = [go(0, 0, 0.0, v, intake=True), go(ticks, 0, intake=True)]
        return scenario(ticks + 200, [robot], balls=balls, schedule=rows, notes={"stop": ticks})

    @staticmethod
    def measure(rec):
        stop, n = rec.scenario.notes["stop"], len(rec.scenario.balls)
        into = [c for c in rec.changes if c.now == HELD]
        first_in = {}
        for c in into:
            first_in.setdefault(c.ball, c.tick)
        rows = [c for c in rec.changes if c.was == HELD and c.now == FLYING]
        hits = len(rec.went(FLYING, IN_HUB))
        local = ahead(rec, 0)
        met = (
            (np.abs(local[..., 1]) < 0.337) & (local[..., 0] < REACH + 0.1) & (local[..., 0] > 0.2)
        ).any(0)
        p = rec.ball_pos[..., :2]
        left = np.array([b not in first_in for b in range(n)])
        busy = rec.scenario.ticks * DT
        jam = np.maximum(np.diff(rec.jammed[:, 0].astype(int)), 0).sum()
        return {
            "balls taken in per second": len(into) / (stop * DT),
            "balls shot per second": len(rows) / busy,
            "shots that go in": hits / len(rows) if rows else math.nan,
            "from intake to shot": [
                (c.tick - first_in[c.ball]) * DT for c in rows if c.ball in first_in
            ],
            "balls offered that are taken in": np.mean(
                [b in first_in for b in np.flatnonzero(met)]
            ),
            "balls lying there moved by": np.hypot(*(p[-1] - p[0]).T)[left].mean()
            if left.any()
            else math.nan,
            "jams": jam / busy,
            "robot's speed": np.hypot(*rec.vel[25:stop, 0, :2].T).mean(),
        }


@behaviour(
    "spitting balls out",
    ("three balls inside",),
    {
        "balls out": ("balls", 0.2),
        "first one after": ("s", 0.04),
        "time between two": ("s", 0.03),
        "speed": ("m/s", 0.06),
        "direction off the nose": ("deg", 2.0),
        "ball ahead of the robot after 2 s": M,
    },
    runs=60,
    proof_runs=16,
    **LATER,
)
class Eject:
    @staticmethod
    def make(c, rng):
        robot = Robot("blue", (*MID, rng.uniform(-math.pi, math.pi)))
        gives = [(57 + 11 * k, 0, AT_MOUTH) for k in range(3)]
        return scenario(
            260,
            [robot],
            spare=3,
            gives=gives,
            trigger=True,
            schedule=[go(0, 0, intake=True), go(80, 0, extake=True), go(140, 0)],
        )

    @staticmethod
    def measure(rec):
        outs = rec.went(HELD, FIELD, 0)
        ticks = [c.tick for c in outs]
        v = [rec.ball_vel[c.tick, c.ball, :2] for c in outs]
        yaw = rec.pose[80, 0, 2]
        off = [abs(math.degrees(wrap(math.atan2(u[1], u[0]) - yaw))) for u in v]
        end = rec.scenario.ticks
        far = [ahead(rec, 0, [c.ball])[min(c.tick + 100, end), 0, 0] for c in outs]
        return {
            "balls out": len(outs),
            "first one after": (ticks[0] - 80) * DT if ticks else math.nan,
            "time between two": np.diff(ticks) * DT,
            "speed": [float(np.hypot(*u)) for u in v],
            "direction off the nose": off,
            "ball ahead of the robot after 2 s": far,
        }
