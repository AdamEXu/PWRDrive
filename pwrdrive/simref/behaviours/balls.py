"""Balls on the carpet, against things, in piles and in front of a bumper."""

import math

import numpy as np

from ..scenario import DT, Robot
from .base import (
    BLUE_HUB,
    BUMP_HALF,
    HALF,
    HUB_HALF,
    MID,
    RADIUS,
    ahead,
    ball,
    behaviour,
    first,
    hexagon,
    polar,
    raised,
    scenario,
    tilt,
    wrap,
)

S = ("s", 0.04)
M = ("m", 0.05)
SHARE = ("share", 0.03)


@behaviour(
    "ball rolling",
    ("1 m/s", "2 m/s", "3 m/s"),
    runs=40,
    metrics={
        f"distance after {t:g} s, per m/s": ("m", 0.03 * max(t, 1.0) ** 0.5)
        for t in (0.5, 1.0, 2.0, 4.0)
    }
    | {f"speed after {t:g} s, of the start": ("share", 0.02) for t in (0.3, 2.0)},
)
class Rolling:
    @staticmethod
    def make(c, rng):
        v = float(c.split()[0])
        vx, vy = polar(v, math.radians(90 + rng.uniform(-12, 12)))
        return scenario(200, balls=[ball(rng.uniform(6.6, 9.9), 0.5, vx=vx, vy=vy)], notes={"v": v})

    @staticmethod
    def measure(rec):
        v, p = rec.scenario.notes["v"], rec.ball_pos[:, 0, :2]
        far = np.hypot(*(p - p[0]).T) / v
        speed = np.hypot(*rec.ball_vel[:, 0, :2].T) / v
        out = {f"distance after {t:g} s, per m/s": far[round(t * 50)] for t in (0.5, 1.0, 2.0, 4.0)}
        return out | {
            f"speed after {t:g} s, of the start": speed[round(t * 50)] for t in (0.3, 2.0)
        }


@behaviour(
    "ball against a wall",
    ("guardrail 2 m/s", "guardrail 5 m/s", "alliance wall 3 m/s", "hub 3 m/s", "robot 3 m/s"),
    runs=48,
    metrics={
        "speed kept off the wall": ("share", 0.03),
        "speed kept along the wall": ("share", 0.05),
        "distance from the wall 2 s later": M,
    },
)
class Wall:
    @staticmethod
    def make(c, rng):
        what, v = c.rsplit(" ", 2)[0], float(c.split()[-2])
        a = math.radians(rng.uniform(-50, 50))
        robots, schedule = [], []
        if what == "guardrail":
            at, n = (rng.uniform(6.5, 10.0), 0.6), (0.0, -1.0)
        elif what == "alliance wall":
            at, n = (0.6, rng.uniform(1.8, 2.2)), (-1.0, 0.0)
        elif what == "hub":
            at, n = (BLUE_HUB[0] + HUB_HALF + 0.5, 4.0345 + rng.uniform(-0.1, 0.1)), (-1.0, 0.0)
            a *= 0.4
        else:
            robots = [Robot("blue", (8.27, 4.03, 0.0))]
            schedule = [raised(0, 0)]
            at, n = (8.27 - HALF - 0.5, 4.03 + rng.uniform(-0.1, 0.1)), (1.0, 0.0)
            a *= 0.4
        t = (-n[1], n[0])
        vn, vt = v * math.cos(a), v * math.sin(a)
        b = ball(*at, vx=vn * n[0] + vt * t[0], vy=vn * n[1] + vt * t[1])
        return scenario(150, robots, balls=[b], schedule=schedule, notes={"n": n})

    @staticmethod
    def measure(rec):
        n = np.array(rec.scenario.notes["n"])
        v = rec.ball_vel[:, 0, :2]
        vn, vt = v @ n, np.abs(v @ (-n[1], n[0]))
        k = first(vn <= 0.02)
        if k is None:
            return {}
        a, b = max(k - 4, 0), min(k + 4, len(vn) - 1)
        out = max(-vn[k : b + 1].min(), 0.0) / vn[a:k].max()
        touch, later = (
            rec.ball_pos[k, 0, :2] @ n,
            rec.ball_pos[min(k + 100, len(vn) - 1), 0, :2] @ n,
        )
        return {
            "speed kept off the wall": out,
            "speed kept along the wall": vt[b] / vt[a] if vt[a] > 0.4 else math.nan,
            "distance from the wall 2 s later": touch - later,
        }


@behaviour(
    "ball falling",
    ("from 0.6 m", "from 1.5 m", "from 2.5 m"),
    runs=40,
    metrics={
        "first bounce, of the fall": ("share", 0.02),
        "in the air for": S,
        "distance 1 s after the start": M,
        "distance 3 s after the start": M,
    },
)
class Falling:
    @staticmethod
    def make(c, rng):
        h = float(c.split()[1])
        vx, vy = polar(1.5, rng.uniform(-math.pi, math.pi))
        at = MID[0] + rng.uniform(-1, 1), MID[1] + rng.uniform(-1, 1)
        return scenario(160, balls=[ball(*at, RADIUS + h, vx, vy)], notes={"h": h})

    @staticmethod
    def measure(rec):
        p, h = rec.ball_pos[:, 0], rec.scenario.notes["h"]
        up = p[:, 2] - RADIUS
        k = first(rec.ball_vel[1:, 0, 2] > 0.02)
        far = np.hypot(*(p - p[0])[:, :2].T)
        off = np.flatnonzero(up > 0.02)
        return {
            "first bounce, of the fall": 0.0 if k is None else up[k + 1 : k + 60].max() / h,
            "in the air for": (off[-1] + 1) * DT,
            "distance 1 s after the start": far[50],
            "distance 3 s after the start": far[150],
        }


@behaviour(
    "ball hitting a ball",
    ("full on", "off centre", "into a row of three"),
    runs=48,
    metrics={
        "struck ball's distance after 1.5 s": M,
        "moving ball's distance after 1.5 s": M,
        "struck ball goes off at": ("deg", 2.0),
    },
)
class BallBall:
    @staticmethod
    def make(c, rng):
        off = (
            rng.uniform(-0.02, 0.02)
            if c != "off centre"
            else rng.choice((-1, 1)) * rng.uniform(0.05, 0.11)
        )
        x, y = 7.0, MID[1] + rng.uniform(-1, 1)
        row = [ball(x + 0.6 + 0.16 * k, y) for k in range(3 if c.startswith("into") else 1)]
        return scenario(100, balls=[ball(x, y + off, vx=2.5), *row])

    @staticmethod
    def measure(rec):
        p = rec.ball_pos[:, :, :2]
        gone = p[85] - p[0]
        return {
            "struck ball's distance after 1.5 s": np.hypot(*gone[-1]),
            "moving ball's distance after 1.5 s": np.hypot(*gone[0]),
            "struck ball goes off at": abs(math.degrees(math.atan2(gone[-1, 1], gone[-1, 0]))),
        }


@behaviour(
    "ball rolling onto a bump",
    ("1.5 m/s", "2.5 m/s", "4 m/s"),
    runs=48,
    metrics={
        "gets over": SHARE,
        "distance past the middle after 3 s": M,
        "highest point": ("m", 0.03),
        "speed after 2 s": ("m/s", 0.05),
    },
)
class Bump:
    @staticmethod
    def make(c, rng):
        vx, vy = polar(float(c.split()[0]), math.radians(180 + rng.uniform(-12, 12)))
        x = BLUE_HUB[0] + BUMP_HALF + rng.uniform(0.3, 0.5)
        return scenario(150, balls=[ball(x, rng.uniform(1.9, 2.9), vx=vx, vy=vy)])

    @staticmethod
    def measure(rec):
        past = BLUE_HUB[0] - rec.ball_pos[:, 0, 0]
        return {
            "gets over": float(past[-1] > 0),
            "distance past the middle after 3 s": past[-1],
            "highest point": rec.ball_pos[:, 0, 2].max() - RADIUS,
            "speed after 2 s": np.hypot(*rec.ball_vel[100, 0, :2]),
        }


@behaviour(
    "ball rolling into a depot",
    ("1 m/s", "2 m/s"),
    runs=32,
    metrics={
        "gets in": SHARE,
        "distance past the curb after 3 s": M,
        "speed after 1.5 s": ("m/s", 0.05),
    },
)
class Depot:
    @staticmethod
    def make(c, rng):
        vx, vy = polar(float(c.split()[0]), math.radians(180 + rng.uniform(-10, 10)))
        return scenario(
            150, balls=[ball(rng.uniform(1.0, 1.2), 5.965 + rng.uniform(-0.2, 0.2), vx=vx, vy=vy)]
        )

    @staticmethod
    def measure(rec):
        past = 0.6858 - rec.ball_pos[:, 0, 0]
        return {
            "gets in": float(past[-1] > 0),
            "distance past the curb after 3 s": past[-1],
            "speed after 1.5 s": np.hypot(*rec.ball_vel[75, 0, :2]),
        }


@behaviour(
    "heap falling apart",
    ("45 balls, 3 high", "80 balls, 2 high"),
    runs=32,
    metrics={f"spread after {t:g} s": ("m", 0.02) for t in (0.5, 1.0, 2.0, 4.0)}
    | {
        "on top of others after 1 s": SHARE,
        "on top of others after 4 s": SHARE,
        "still moving after 2 s": ("share", 0.05),
        "still moving after 4 s": ("share", 0.05),
        "farthest ball after 4 s": ("m", 0.1),
    },
)
class Heap:
    @staticmethod
    def make(c, rng):
        n, high = int(c.split()[0]), int(c.split()[2])
        turn = rng.uniform(0, math.pi)
        at = MID[0] + rng.uniform(-0.3, 0.3), MID[1] + rng.uniform(-0.3, 0.3)
        wide = 4 if high == 3 else 7
        return scenario(200, balls=hexagon(n, at, wide, 0.152, high, rng, turn))

    @staticmethod
    def measure(rec):
        p, v = rec.ball_pos, np.hypot(*rec.ball_vel[..., :2].transpose(2, 0, 1))
        r = np.hypot(*(p - p.mean(1, keepdims=True))[..., :2].transpose(2, 0, 1))
        out = {
            f"spread after {t:g} s": np.sqrt((r[round(50 * t)] ** 2).mean())
            for t in (0.5, 1.0, 2.0, 4.0)
        }
        for t in (1, 4):
            out[f"on top of others after {t} s"] = (p[50 * t, :, 2] > 0.12).mean()
        for t in (2, 4):
            out[f"still moving after {t} s"] = (v[50 * t] > 0.05).mean()
        return out | {"farthest ball after 4 s": r[200].max()}


@behaviour(
    "robot pushing a pile",
    ("1.5 m/s", "3 m/s", "3 m/s, corner first", "1.5 m/s, 2 high"),
    runs=32,
    metrics={
        "robot's distance": M,
        "robot's speed in the pile": ("m/s", 0.05),
        "robot's turn": ("deg", 2.0),
        "robot's tilt": ("deg", 1.0),
        "balls moved over 0.3 m": ("share", 0.02),
        "balls' way forward": ("m", 0.05),
        "balls' way sideways": ("m", 0.03),
        "balls thrown over 0.3 m high": ("share", 0.02),
        "highest ball": ("m", 0.05),
        "balls within 1 m of the bumper": ("share", 0.03),
        "spread at the end": ("m", 0.04),
    },
)
class Pile:
    @staticmethod
    def make(c, rng):
        v, corner = float(c.split()[0]), "corner" in c
        yaw = math.pi / 4 if corner else 0.0
        y = MID[1] + rng.uniform(-0.25, 0.25)
        push = round((3.0 / v + 0.35) * 50)
        robot = Robot("blue", (6.1, y, yaw))
        return scenario(
            push + 100,
            [robot],
            schedule=[raised(0, 0, v), raised(push, 0)],
            balls=hexagon(84, MID, 12, 0.16, 2 if "high" in c else 1, rng),
            notes={"push": push},
        )

    @staticmethod
    def measure(rec):
        push = rec.scenario.notes["push"]
        p, x = rec.ball_pos, rec.pose[:, 0, 0]
        way = p[-1] - p[0]
        front = ahead(rec, 0)[-1]
        inside = (x[1:] + HALF > MID[0] - 0.4) & (x[1:] < MID[0] + 0.4)
        inside[push:] = False
        high = p[:, :, 2].max(0)
        r = np.hypot(*(p[-1] - p[-1].mean(0))[:, :2].T)
        return {
            "robot's distance": x[-1] - x[0],
            "robot's speed in the pile": rec.vel[1:, 0, 0][inside].mean()
            if inside.any()
            else math.nan,
            "robot's turn": abs(math.degrees(wrap(rec.pose[-1, 0, 2] - rec.pose[0, 0, 2]))),
            "robot's tilt": tilt(rec)[:, 0].max(),
            "balls moved over 0.3 m": (np.hypot(*way[:, :2].T) > 0.3).mean(),
            "balls' way forward": way[:, 0].mean(),
            "balls' way sideways": np.abs(way[:, 1]).mean(),
            "balls thrown over 0.3 m high": (high > 0.3).mean(),
            "highest ball": high.max(),
            "balls within 1 m of the bumper": (np.hypot(*front.T) < 1.0 + HALF).mean(),
            "spread at the end": np.sqrt((r**2).mean()),
        }


@behaviour(
    "robot pushing one ball",
    ("1 m/s", "3 m/s", "2 m/s, near the corner", "2 m/s, robot at 30 deg"),
    runs=48,
    metrics={
        "ball's speed when hit, of the robot's": ("share", 0.05),
        "slips off the side": SHARE,
        "ball ahead of the bumper at the stop": M,
        "ball's way after the stop": ("m", 0.08),
        "ball's way sideways": M,
    },
)
class PushOne:
    @staticmethod
    def make(c, rng):
        v = float(c.split()[0])
        off = rng.uniform(0.32, 0.44) if "corner" in c else rng.uniform(0.0, 0.25)
        off *= rng.choice((-1, 1))
        yaw = math.radians(30) if "deg" in c else 0.0
        push = round((2.6 / v + 0.3) * 50)
        robot = Robot("blue", (6.1, MID[1], yaw))
        return scenario(
            push + 100,
            [robot],
            schedule=[raised(0, 0, v), raised(push, 0)],
            balls=[ball(7.8, MID[1] + off)],
            notes={"push": push},
        )

    @staticmethod
    def measure(rec):
        push, p = rec.scenario.notes["push"], rec.ball_pos[:, 0]
        speed = np.hypot(*rec.ball_vel[:, 0, :2].T)
        hit = first(speed > 0.1)
        if hit is None:
            return {}
        rel = ahead(rec, 0)[push, 0]
        end = push + 98
        return {
            "ball's speed when hit, of the robot's": speed[hit : hit + 8].max()
            / rec.vel[max(hit - 2, 0), 0, 0],
            "slips off the side": float(p[push, 0] < rec.pose[push, 0, 0] + HALF - 0.02),
            "ball ahead of the bumper at the stop": float(np.hypot(*rel)) - HALF,
            "ball's way after the stop": np.hypot(*(p[end] - p[push])[:2]),
            "ball's way sideways": abs(p[end, 1] - p[0, 1]),
        }


@behaviour(
    "balls between a robot and a wall",
    ("one ball, 1.5 m/s", "five balls, 1.5 m/s", "one ball, 3 m/s"),
    runs=40,
    metrics={
        "gap left at the end": ("m", 0.02),
        "balls squeezed out": ("share", 0.05),
        "fastest ball": ("m/s", 0.2),
        "highest ball": ("m", 0.05),
        "robot's tilt": ("deg", 1.0),
        "robot's turn": ("deg", 2.0),
    },
)
class Pinch:
    @staticmethod
    def make(c, rng):
        n, v = 5 if c.startswith("five") else 1, float(c.split()[-2])
        x = MID[0] + rng.uniform(-1, 1)
        off = rng.uniform(-0.1, 0.1) if n == 5 else rng.uniform(-0.35, 0.35)
        balls = [
            ball(x + off + 0.16 * (k - (n - 1) / 2), 1.2 + rng.uniform(-0.01, 0.01))
            for k in range(n)
        ]
        robot = Robot("blue", (x, 3.0, math.pi))
        return scenario(200, [robot], balls=balls, schedule=[raised(0, 0, 0.0, -v)])

    @staticmethod
    def measure(rec):
        yaw = wrap(rec.pose[-1, 0, 2] - rec.pose[0, 0, 2])
        gap = rec.pose[-1, 0, 1] - 0.05 - HALF * (abs(math.cos(yaw)) + abs(math.sin(yaw)))
        out = np.abs(ahead(rec, 0)[-1, :, 0]) > HALF + 0.02
        return {
            "gap left at the end": gap,
            "balls squeezed out": out.mean(),
            "fastest ball": np.linalg.norm(rec.ball_vel, axis=-1).max(),
            "highest ball": rec.ball_pos[..., 2].max(),
            "robot's tilt": tilt(rec)[:, 0].max(),
            "robot's turn": abs(math.degrees(yaw)),
        }


@behaviour(
    "ball leaving the field",
    ("over the guardrail",),
    runs=24,
    metrics={"handed to a human player": SHARE, "handed over after": S},
)
class Out:
    @staticmethod
    def make(c, rng):
        x = rng.uniform(5.5, 11.0)
        b = ball(x, 1.0, 0.5, rng.uniform(-1, 1), -rng.uniform(2.0, 3.0), 3.5)
        return scenario(100, balls=[b])

    @staticmethod
    def measure(rec):
        gone = rec.went(0, 3)
        return {
            "handed to a human player": float(bool(gone)),
            "handed over after": gone[0].tick * DT if gone else math.nan,
        }
