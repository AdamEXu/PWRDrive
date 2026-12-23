"""Shots, passes and what the hub does with a ball. Balls are put at the muzzle, so nothing here
depends on the intake, except for shots in a row: those come through the robot, at its own pace."""

import math

import numpy as np

from ..api import FIELD, FLYING, HELD, IN_HUB
from ..scenario import AT_MOUTH, AT_MUZZLE, DT, Robot
from .base import (
    ALL,
    BLUE_HUB,
    HUB_TOP,
    INTAKE,
    MID,
    RULES,
    WIDTH,
    G,
    behaviour,
    go,
    polar,
    scenario,
    wrap,
)

M = ("m", 0.05)
S = ("s", 0.03)
SHARE = ("share", 0.04)
SHOTS = ("balls", 0.4)


def place(rng, r, spread=60.0):
    """A point `r` metres from the blue hub on its alliance's side, clear of tower, depot and bumps."""
    while True:
        a = math.radians(180 + rng.uniform(-spread, spread))
        x, y = BLUE_HUB[0] + r * math.cos(a), BLUE_HUB[1] + r * math.sin(a)
        at_tower = x < 1.8 and abs(y - 3.75) < 1.3
        at_depot = x < 1.4 and abs(y - 5.965) < 1.25
        if 0.65 < x < 3.3 and 0.7 < y < WIDTH - 0.7 and not (at_tower or at_depot):
            return x, y


def launch(rec, tick, ball):
    """Position one tick after the launch, and the speed there from the next two ticks' positions:
    MuJoCo's own ball speed in flight has a tick of rolling drag in it."""
    p, q = rec.ball_pos[tick + 1, ball], rec.ball_pos[tick + 3, ball]
    return p, (q - p) / (2 * DT) + np.array([0.0, 0.0, G * DT])


def crossing(p, v, target):
    """Where a ball flying at `p` comes down through the hub's opening height: metres (too far, to
    the left) of `target` along the line from `p`. NaN if it never gets that high."""
    root = v[2] ** 2 - 2 * G * (HUB_TOP - p[2])
    if root < 0:
        return math.nan, math.nan
    at = p[:2] + v[:2] * (v[2] + math.sqrt(root)) / G
    line = np.array(target) - p[:2]
    u, off = line / np.hypot(*line), at - np.array(target)
    return float(off @ u), float(off @ (-u[1], u[0]))


def flights(rec, robot=0):
    """(launch tick, ball, end tick, end state) of every ball the robot sends off."""
    out = []
    for c in rec.went(HELD, FLYING, robot):
        end = next((d for d in rec.changes if d.ball == c.ball and d.tick > c.tick), None)
        out.append((c.tick, c.ball, end and end.tick, end and end.now))
    return out


def shot_numbers(rec, target=BLUE_HUB, rows=None):
    rows = flights(rec) if rows is None else rows
    out = {k: [] for k in SHOT}
    for t, b, end, now in rows:
        if end is None or end < t + 4:
            continue
        p, v = launch(rec, t, b)
        long, left = crossing(p, v, target)
        out["goes in"].append(float(now == IN_HUB))
        out["lands too far by"].append(long)
        out["lands to the left by"].append(left)
        out["time in the air to the hub"].append((end - t) * DT if now == IN_HUB else math.nan)
        out["speed at the muzzle"].append(np.linalg.norm(v))
        out["highest point"].append(p[2] + v[2] ** 2 / (2 * G))
    return out


SHOT = {
    "goes in": SHARE,
    "lands too far by": M,
    "lands to the left by": M,
    "time in the air to the hub": S,
    "speed at the muzzle": ("m/s", 0.05),
    "highest point": M,
}


@behaviour(
    "shot from standstill",
    ("1.5 m", "2.5 m", "4 m", "5.5 m"),
    SHOT | {"waits at the muzzle": S, "comes out at the height": ("m", 0.02)},
    runs=32,
)
class Still:
    @staticmethod
    def make(c, rng):
        r = float(c.split()[0])
        if r > 4.5:
            x, y = polar(r, math.radians(rng.uniform(-25, 25)))
            x, y = BLUE_HUB[0] + x, BLUE_HUB[1] + y
        else:
            x, y = place(rng, r)
        robot = Robot("blue", (x, y, rng.uniform(-math.pi, math.pi)))
        return scenario(260, [robot], spare=3, gives=[(t, 0, AT_MUZZLE) for t in (70, 110, 150)])

    @staticmethod
    def measure(rec):
        rows = flights(rec)
        given = [g[0] for g in rec.scenario.gives]
        return shot_numbers(rec) | {
            "waits at the muzzle": [(r[0] - 1 - g) * DT for r, g in zip(rows, given, strict=False)],
            "comes out at the height": [rec.ball_pos[r[0], r[1], 2] for r in rows],
        }


@behaviour(
    "shots in a row",
    ("8 balls, 3 m",),
    SHOT
    | {
        "time between two": ("s", 0.02),
        "wheel speed lost": ("rpm", 25.0),
    },
    runs=32,
    stale=(INTAKE,),
)
class Burst:
    @staticmethod
    def make(c, rng):
        robot = Robot("blue", (*place(rng, 3.0), rng.uniform(-math.pi, math.pi)))
        gives = [(70 + 10 * k, 0, AT_MOUTH) for k in range(8)]
        return scenario(400, [robot], spare=8, gives=gives, schedule=[go(0, 0, intake=True)])

    @staticmethod
    def measure(rec):
        ticks = [r[0] for r in flights(rec)]
        out = shot_numbers(rec) | {"time between two": np.diff(ticks) * DT}
        if not ticks:
            return out
        k, rpm = ticks[0], rec.rpm.mean(-1)[:, 0]
        return out | {"wheel speed lost": rpm[k - 1] - rpm[k : k + 4].min()}


MOVES = {
    "towards the hub, 1.5 m/s": (1.5, 0),
    "away from the hub, 1.5 m/s": (-1.5, 0),
    "across, 1 m/s": (1.0, 90),
    "across, 2.5 m/s": (2.5, 90),
}


@behaviour("shot while driving", MOVES, SHOT | {"held back by the robot": S}, runs=40)
class Moving:
    @staticmethod
    def make(c, rng):
        v, across = MOVES[c]
        side = float(rng.choice((-1, 1)))
        x, y = (
            BLUE_HUB[0] - (2.8 if across else 1.95 if v > 0 else 2.65),
            BLUE_HUB[1] + rng.uniform(-0.3, 0.3),
        )
        gives = [30, 44, 58]
        if across:
            vx, vy = 0.0, side * v
            y -= vy * 44 * DT
        else:
            vx, vy = v, 0.0
            x -= vx * 44 * DT
            y += side * 1.9
        robot = Robot("blue", (x, y, rng.uniform(-0.6, 0.6)), vel=(vx, vy, 0.0))
        return scenario(
            200,
            [robot],
            spare=3,
            gives=[(t, 0, AT_MUZZLE) for t in gives],
            schedule=[go(0, 0, vx, vy), go(72 if vx > 0 else 80, 0)],
        )

    @staticmethod
    def measure(rec):
        rows, given = flights(rec), [g[0] for g in rec.scenario.gives]
        return shot_numbers(rec) | {
            "held back by the robot": [
                (r[0] - 1 - g) * DT for r, g in zip(rows, given, strict=False)
            ]
        }


STOP = 170
TURNING, STOPPED = "during the turn", "after the stop"


@behaviour(
    "shot while turning",
    ("2 rad/s", "5 rad/s"),
    {f"{when}: {k}": v for when in (TURNING, STOPPED) for k, v in ({"shots": SHOTS} | SHOT).items()}
    | {"shots off in 2 s": SHOTS, "turret behind by": ("deg", 1.0)},
    runs=32,
    stale=(INTAKE,),
)
class Turning:
    @staticmethod
    def make(c, rng):
        w = float(c.split()[0]) * rng.choice((-1, 1))
        robot = Robot("blue", (*place(rng, 2.5, 30), rng.uniform(-math.pi, math.pi)))
        gives = [(t, 0, AT_MUZZLE) for t in range(60, 160, 25)]
        return scenario(
            320, [robot], spare=4, gives=gives, schedule=[go(0, 0, omega=w), go(STOP, 0)]
        )

    @staticmethod
    def measure(rec):
        rows = flights(rec)
        k = 80 + np.flatnonzero(rec.held[80:160, 0])
        to = np.arctan2(BLUE_HUB[1] - rec.pose[k, 0, 1], BLUE_HUB[0] - rec.pose[k, 0, 0])
        off = np.degrees(wrap(rec.pose[k, 0, 2] + rec.turret[k, 0] - to))
        out = {}
        for when, part in (
            (TURNING, [r for r in rows if r[0] <= STOP]),
            (STOPPED, [r for r in rows if r[0] > STOP]),
        ):
            got = {"shots": len(part)} | shot_numbers(rec, rows=part)
            out |= {f"{when}: {k}": v for k, v in got.items()}
        return out | {
            "shots off in 2 s": sum(r[0] <= 160 for r in rows),
            "turret behind by": np.abs(off).mean() if len(k) else math.nan,
        }


@behaviour(
    "shot from too far",
    ("9 m", "10.5 m", "9 m, the other hub in the way"),
    {
        "goes in": SHARE,
        "lands in front of the robot by": ("m", 0.1),
        "time in the air": S,
        "ball's distance from the robot 3 s later": ("m", 0.15),
        "speed on landing": ("m/s", 0.1),
    },
    runs=32,
)
class Far:
    @staticmethod
    def make(c, rng):
        a = rng.uniform(-3, 3) if "way" in c else rng.choice((-1, 1)) * rng.uniform(15, 17)
        x, y = polar(float(c.split()[0]), math.radians(a))
        robot = Robot("blue", (BLUE_HUB[0] + x, BLUE_HUB[1] + y, rng.uniform(-1, 1)))
        return scenario(300, [robot], spare=2, gives=[(70, 0, AT_MUZZLE), (100, 0, AT_MUZZLE)])

    @staticmethod
    def measure(rec):
        out = {k: [] for k in ALL["shot from too far"].metrics}
        for t, b, end, now in flights(rec):
            out["goes in"].append(float(now == IN_HUB))
            if now != FIELD:
                continue
            at = rec.pose[t, 0, :2]
            out["lands in front of the robot by"].append(np.hypot(*(rec.ball_pos[end, b, :2] - at)))
            out["time in the air"].append((end - t) * DT)
            out["speed on landing"].append(np.linalg.norm(rec.ball_vel[end, b]))
            later = min(end + 150, rec.scenario.ticks)
            out["ball's distance from the robot 3 s later"].append(
                np.hypot(*(rec.ball_pos[later, b, :2] - at))
            )
        return out


@behaviour(
    "hub giving a ball back",
    ("8 balls",),
    {
        "stays inside": S,
        "comes out, sideways from the middle": ("m", 0.06),
        "comes out in front of the hub's middle by": ("m", 0.02),
        "speed": ("m/s", 0.05),
        "direction": ("deg", 2.0),
        "distance from the hub 3 s later": ("m", 0.08),
    },
    runs=48,
)
class HubOut:
    @staticmethod
    def make(c, rng):
        robot = Robot("blue", (*place(rng, 2.5), 0.0))
        gives = [(60 + 12 * k, 0, AT_MUZZLE) for k in range(8)]
        return scenario(480, [robot], spare=8, gives=gives)

    @staticmethod
    def measure(rec):
        out = {k: [] for k in ALL["hub giving a ball back"].metrics}
        went_in = {c.ball: c.tick for c in rec.went(FLYING, IN_HUB)}
        for c in rec.went(IN_HUB, FIELD):
            p, v = rec.ball_pos[c.tick, c.ball], rec.ball_vel[c.tick, c.ball]
            later = rec.ball_pos[min(c.tick + 150, rec.scenario.ticks), c.ball]
            row = (
                (c.tick - went_in[c.ball]) * DT,
                p[1] - BLUE_HUB[1],
                p[0] - BLUE_HUB[0],
                np.hypot(v[0], v[1]),
                math.degrees(math.atan2(v[1], v[0])),
                np.hypot(*(later[:2] - BLUE_HUB)),
            )
            for k, x in zip(out, row, strict=True):
                out[k].append(x)
        return out


@behaviour(
    "pass to a point",
    ("3 m", "6 m", "6 m, driving 1.5 m/s"),
    {
        "lands from the point": ("m", 0.1),
        "time in the air": S,
        "ball's distance from the point 3 s later": ("m", 0.15),
    },
    runs=32,
    stale=(RULES,),
    proof_runs=16,
    needs=("aim",),
)
class Pass:
    @staticmethod
    def make(c, rng):
        r, v = float(c.split()[0]), 1.5 if "driving" in c else 0.0
        a = math.pi + math.radians(rng.uniform(0 if v else -10, 10))  # past the hub, not into it
        x, y = MID[0] + 2.0, 2.2 + rng.uniform(-0.2, 0.2) if v else 2.0 + rng.uniform(-0.5, 0.5)
        to = (x + r * math.cos(a), y + r * math.sin(a))
        robot = Robot("blue", (x, y + v * 1.6, rng.uniform(-1, 1)), vel=(0.0, -v, 0.0))
        row = lambda t, on: go(t, 0, 0.0, -v, shoot=on)  # noqa: E731
        return scenario(
            280,
            [robot],
            spare=2,
            gives=[(70, 0, AT_MUZZLE), (90, 0, AT_MUZZLE)],
            aims=[(0, 0, *to)],
            schedule=[row(0, True), go(110 if v else 150, 0)],
            notes={"to": to},
        )

    @staticmethod
    def measure(rec):
        out = {k: [] for k in ALL["pass to a point"].metrics}
        to = np.array(rec.scenario.notes["to"])
        for t, b, end, now in flights(rec):
            if now == FIELD:
                later = min(end + 150, rec.scenario.ticks)
                out["lands from the point"].append(np.hypot(*(rec.ball_pos[end, b, :2] - to)))
                out["time in the air"].append((end - t) * DT)
                out["ball's distance from the point 3 s later"].append(
                    np.hypot(*(rec.ball_pos[later, b, :2] - to))
                )
        return out
