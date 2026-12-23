"""The robot itself, apart from driving on the flat: tilt, jumps, the arm and damage."""

import math

import numpy as np

from ..scenario import ARM_DOWN, ARM_UP, DT, Robot
from .base import (
    BLUE_HUB,
    BUMP_HALF,
    HALF,
    INTAKE,
    MID,
    REACH,
    behaviour,
    down,
    first,
    go,
    scenario,
    tilt,
    wrap,
)

DEG = ("deg", 1.0)


@behaviour(
    "tilt over a bump",
    ("1 m/s", "2 m/s", "3.5 m/s", "2 m/s at 30 deg"),
    {
        "highest tilt": DEG,
        "highest above the carpet": ("m", 0.015),
        "time tilted over 5 deg": ("s", 0.06),
        "time off the carpet": ("s", 0.06),
        "gets over": ("share", 0.05),
        "turned by": ("deg", 2.0),
        "topples": ("share", 0.03),
    },
    runs=32,
)
class Tilt:
    @staticmethod
    def make(c, rng):
        v = float(c.split()[0])
        yaw = math.radians(30) * rng.choice((-1, 1)) if "deg" in c else 0.0
        y = 2.4 + rng.uniform(-0.3, 0.3)
        x = BLUE_HUB[0] + BUMP_HALF + 1.6 + rng.uniform(-0.15, 0.15)
        robot = Robot("blue", (x, y, math.pi + yaw))
        return scenario(round(50 * (3.6 / v + 1.2)), [robot], schedule=[go(0, 0, -v, arm=ARM_UP)])

    @staticmethod
    def measure(rec):
        a, z = tilt(rec)[:, 0], rec.z[:, 0]
        return {
            "highest tilt": a.max(),
            "highest above the carpet": z.max(),
            "time tilted over 5 deg": (a > 5).sum() * DT,
            "time off the carpet": (z > 0.02).sum() * DT,
            "gets over": float(rec.pose[-1, 0, 0] < BLUE_HUB[0] - BUMP_HALF),
            "turned by": abs(math.degrees(wrap(rec.pose[-1, 0, 2] - rec.pose[0, 0, 2]))),
            "topples": float(a[-1] > 45),
        }


@behaviour(
    "tilt when rammed",
    ("in the side, 2 m/s", "in the side, 4 m/s", "against a wall, 4 m/s"),
    {
        "highest tilt": DEG,
        "highest above the carpet": ("m", 0.015),
        "the other one's highest tilt": DEG,
        "topples": ("share", 0.03),
    },
    runs=32,
)
class Rammed:
    @staticmethod
    def make(c, rng):
        v = float(c.split()[-2])
        y = HALF + 0.08 if "wall" in c else MID[1]
        x = MID[0] + rng.uniform(-0.2, 0.2)
        robots = [
            Robot("blue", (MID[0], y, 0.0)),
            Robot("red", (x, y + 2.2, rng.uniform(-math.pi, math.pi)), vel=(0.0, -v, 0.0)),
        ]
        return scenario(130, robots, schedule=[go(0, 0, arm=ARM_UP), go(0, 1, 0.0, -v, arm=ARM_UP)])

    @staticmethod
    def measure(rec):
        a = tilt(rec)
        return {
            "highest tilt": a[:, 0].max(),
            "highest above the carpet": rec.z[:, 0].max(),
            "the other one's highest tilt": a[:, 1].max(),
            "topples": float(a[-1].max() > 45),
        }


@behaviour(
    "arm moving",
    ("up from down", "down from up"),
    {"half way after": ("s", 0.03), "there after": ("s", 0.03), "comes to rest at": ("rot", 0.004)},
    runs=12,
    stale=(INTAKE,),
    proof_runs=4,
)
class Arm:
    @staticmethod
    def make(c, rng):
        a, b = (ARM_DOWN, ARM_UP) if c.startswith("up") else (ARM_UP, ARM_DOWN)
        t = 100 + int(rng.integers(5))
        return scenario(
            250,
            [Robot("blue", (*MID, 0.0))],
            schedule=[go(0, 0, arm=a), go(t, 0, arm=b)],
            notes={"t": t},
        )

    @staticmethod
    def measure(rec):
        t = rec.scenario.notes["t"]
        u = rec.wrist[:, 0]
        way = (u[t:] - u[t]) / (u[-1] - u[t]) if abs(u[-1] - u[t]) > 1e-6 else np.full(3, np.nan)
        half, done = first(way > 0.5), first(way > 0.95)
        return {
            "half way after": math.nan if half is None else half * DT,
            "there after": math.nan if done is None else done * DT,
            "comes to rest at": u[-1],
        }


HITS = {
    "into the guardrail, 1 m/s": 1.0,
    "into the guardrail, 2 m/s": 2.0,
    "into the guardrail, 3.5 m/s": 3.5,
    "into a robot, 3 m/s": 3.0,
    "over a bump, arm down": 2.0,
    "under a trench, arm up": 2.0,
}


@behaviour(
    "damage to the intake",
    HITS,
    {
        "damage": ("share", 0.04),
        "broken": ("share", 0.05),
        "stopped dead": ("share", 0.05),
        "distance driven": ("m", 0.08),
    },
    runs=24,
    stale=(INTAKE,),
    proof_runs=6,
)
class Damage:
    @staticmethod
    def make(c, rng):
        v = HITS[c]
        if "guardrail" in c:
            robot = Robot(
                "blue", (rng.uniform(6.8, 9.7), REACH + 1.5, -math.pi / 2 + rng.uniform(-0.2, 0.2))
            )
            return scenario(150, [robot], schedule=[down(0, 0, 0.0, -v)])
        if "robot" in c:
            robots = [
                Robot("blue", (6.2, MID[1], 0.0)),
                Robot("red", (8.6, MID[1] + rng.uniform(-0.2, 0.2), rng.uniform(-3, 3))),
            ]
            return scenario(130, robots, schedule=[down(0, 0, v)])
        y = 2.4 + rng.uniform(-0.3, 0.3) if "bump" in c else 0.66 + rng.uniform(-0.03, 0.03)
        robot = Robot("blue", (BLUE_HUB[0] + 2.4, y, math.pi))
        return scenario(
            200,
            [robot],
            schedule=[
                go(0, 0, arm=ARM_UP if "up" in c else ARM_DOWN),
                go(70, 0, -v, arm=ARM_UP if "up" in c else ARM_DOWN),
            ],
        )

    @staticmethod
    def measure(rec):
        d, v = rec.damage[:, 0], np.hypot(*rec.vel[:, 0, :2].T)
        stop = (v[1:] < 0.02) & (v[:-1] > 0.8)
        return {
            "damage": min(d[-1], 1.5),
            "broken": float(d[-1] >= 1),
            "stopped dead": float(stop.any()),
            "distance driven": np.hypot(*(rec.pose[-1, 0, :2] - rec.pose[0, 0, :2])),
        }
