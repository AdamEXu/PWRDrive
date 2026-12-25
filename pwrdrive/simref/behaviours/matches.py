"""Whole matches with six robots and all 504 balls, the line-up of configs/battleroom-boxes.toml.
Robot 0, a red one, is ours."""

import math

import numpy as np

from ..api import FIELD, FLYING, HELD, IN_HUB, WAITING
from ..api import ROBOT as TOUCHES_ROBOT
from ..api import STRUCTURE as TOUCHES_WALL
from ..scenario import DT, Robot, Scenario
from .base import (
    BLUE_HUB,
    BLUE_ZONE,
    INTAKE,
    LENGTH,
    RED_HUB,
    RED_ZONE,
    RULES,
    WIDTH,
    behaviour,
    scenario,
    tilt,
)

START = [
    ("red", 14.141, 1.3),
    ("red", 14.141, 4.0345),
    ("red", 14.141, 6.769),
    ("blue", 2.4, 1.3),
    ("blue", 2.4, 4.0345),
    ("blue", 2.4, 6.769),
]
SCRIPTED = (1, 3, 4)


def match(ours: str, seconds: float) -> Scenario:
    robots = []
    for i, (side, x, y) in enumerate(START):
        drive = ours if i == 0 else "script" if i in SCRIPTED else "idle"
        auto = "idle" if i == 0 and ours != "script" else "script"
        robots.append(
            Robot(side, (x, y, math.pi if side == "red" else 0.0), drive=drive, auto=auto)
        )
    return scenario(
        round(seconds * 50),
        robots,
        layout="match",
        match="running",
        cold=True,
        trigger=ours == "fsd",
        ball_every=10,
    )


def places(rec, tick) -> dict[str, float]:
    k = tick // rec.scenario.ball_every
    p = rec.ball_pos[k]
    p = p[(p[:, 2] > 0) & (p[:, 1] > 0)]
    x, y = p[:, 0], p[:, 1]
    wall = (y < 0.35) | (y > WIDTH - 0.35) | (x < 0.35) | (x > LENGTH - 0.35)
    cells = np.histogram2d(x, y, (24, 12), ((0, LENGTH), (0, WIDTH)))[0]
    middle = (x > BLUE_HUB[0] + 0.6) & (x < RED_HUB[0] - 0.6)
    counts = [
        (x < BLUE_ZONE).sum(),
        (x > RED_ZONE).sum(),
        middle.sum(),
        wall.sum(),
        (cells > 0).mean(),
    ]
    return dict(zip(PLACES, counts, strict=True))


def one_robot(rec, i) -> dict[str, float]:
    minutes = rec.scenario.ticks * DT / 60
    live = slice(50, None)
    speed = np.hypot(*rec.vel[live, i, :2].T)
    touch = rec.touch[:, i].astype(int)
    starts = lambda bit: ((touch[1:] & bit > 0) & (touch[:-1] & bit == 0)).sum() / minutes  # noqa: E731
    shots = [c for c in rec.changes if c.now == FLYING and c.robot == i]
    hits = [c for c in rec.changes if c.was == FLYING and c.now == IN_HUB and c.robot == i]
    return {
        "speed": speed.mean(),
        "standing still": (speed < 0.1).mean(),
        "fastest": np.quantile(speed, 0.99),
        "balls taken in": sum(c.now == HELD and c.robot == i for c in rec.changes) / minutes,
        "shots": len(shots) / minutes,
        "shots that go in": len(hits) / len(shots) if shots else math.nan,
        "balls aboard": rec.held[live, i].mean(),
        "stuck balls": (rec.jammed[live, i] > 0).mean(),
        "touches a robot": starts(TOUCHES_ROBOT),
        "touches a wall": starts(TOUCHES_WALL),
        "tilted over 5 deg": (tilt(rec)[live, i] > 5).mean(),
        "in its own zone": (rec.pose[live, i, 0] < BLUE_ZONE).mean()
        if START[i][0] == "blue"
        else (rec.pose[live, i, 0] > RED_ZONE).mean(),
        "intake damage": min(rec.damage[-1, i], 1.5),
    }


ROBOT_METRICS = {
    "speed": ("m/s", 0.06),
    "standing still": ("share", 0.03),
    "fastest": ("m/s", 0.15),
    "balls taken in": ("1/min", 2.0),
    "shots": ("1/min", 2.0),
    "shots that go in": ("share", 0.05),
    "balls aboard": ("balls", 0.15),
    "stuck balls": ("share", 0.04),
    "touches a robot": ("1/min", 1.5),
    "touches a wall": ("1/min", 2.0),
    "tilted over 5 deg": ("share", 0.02),
    "in its own zone": ("share", 0.05),
    "intake damage": ("share", 0.1),
}
PLACES = {
    "balls in the blue zone": ("balls", 10.0),
    "balls in the red zone": ("balls", 10.0),
    "balls in the middle": ("balls", 10.0),
    "balls within 0.35 m of a wall": ("balls", 10.0),
    "carpet covered": ("share", 0.04),
}


def metrics(times, ours=False):
    out = {f"another robot: {k}": v for k, v in ROBOT_METRICS.items()}
    if ours:
        out |= {f"our robot: {k}": v for k, v in ROBOT_METRICS.items()}
    for t in times:
        out |= {f"{k}, {t} s": v for k, v in PLACES.items()}
    out |= {
        "balls handed out by the human players": ("balls", 2.0),
        "balls over the wall": ("balls", 0.7),
    }
    return out | {
        "red points": ("points", 5.0),
        "blue points": ("points", 5.0),
        "foul points": ("points", 3.0),
    }


def measures(rec, times, ours=False):
    each = [one_robot(rec, i) for i in SCRIPTED]
    out = {f"another robot: {k}": [r[k] for r in each] for k in ROBOT_METRICS}
    if ours:
        out |= {f"our robot: {k}": v for k, v in one_robot(rec, 0).items()}
    for t in times:
        out |= {f"{k}, {t} s": v for k, v in places(rec, t * 50).items()}
    return out | {
        "balls handed out by the human players": len(rec.went(WAITING, FIELD)),
        "balls over the wall": len(rec.went(FIELD, WAITING)),
        "red points": rec.points[-1, 0],
        "blue points": rec.points[-1, 1],
        "foul points": rec.fouls[-1].sum(),
    }


@behaviour(
    "the other robots in the first minute", ("ours standing still",), metrics((10, 30, 60)), runs=20
)
class Others:
    @staticmethod
    def make(c, rng):
        return match("idle", 60)

    @staticmethod
    def measure(rec):
        return measures(rec, (10, 30, 60))


@behaviour(
    "whole match",
    ("ours self-driving", "ours scripted"),
    metrics((20, 60, 100, 160), ours=True),
    runs=20,
    proof_runs=3,
    stale=(INTAKE, RULES),
)
class Match:
    @staticmethod
    def make(c, rng):
        return match("fsd" if c.endswith("self-driving") else "script", 160)

    @staticmethod
    def measure(rec):
        return measures(rec, (20, 60, 100, 160), ours=True)
