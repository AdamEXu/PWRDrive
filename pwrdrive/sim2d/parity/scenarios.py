"""The manoeuvres of the parity table.

A case is a start pose and a field-relative command per 20 ms tick for every robot; nothing in it
looks at the result, so both simulators get exactly the same commands. `cases(split)` draws
`VARIANTS` of every manoeuvre. The bump model is fitted on "fit" and the table is made on "test".
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

DT = 0.02
TICKS = 200
VARIANTS = 16
SPLITS = {"fit": 1000, "test": 2000}
HALF = 0.4572
NOSE = 0.65  # m, how far the intake reaches ahead of the centre
VMAX, WMAX = 3.5, 7.6

WIDTH, LENGTH = 8.069, 16.541
HUB = (4.6256, 4.0345, 0.5969)
LEG_Y, LEG_X = (1.2773, 1.5834), (4.0287, 5.2225)
BUMP_X = 4.6256
BUMP_LANES = (1.95, 2.95)  # y of a robot centre; at the low end its bumper meets the trench leg
TRENCH_Y = 0.6387


@dataclass
class Case:
    name: str
    variant: int
    start: np.ndarray  # (N, 3)
    commands: np.ndarray  # (TICKS, N, 3)
    lot: bool = False  # on empty carpet instead of the 2026 field
    delays: bool = False  # MuJoCo's own command delay and loop overruns, drawn from its ranges
    plants: bool = False  # and its other randomised parameters
    seed: int = 0
    tags: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.name}/{self.variant}"


def _hold(v, ticks: int = TICKS) -> np.ndarray:
    return np.tile(np.asarray(v, float), (ticks, 1))


def _tilt(rng) -> float:
    """A degree or two. A command at exactly 90 degrees to the wheels turns them either way,
    depending on the last bit, and no two simulators agree on that."""
    return rng.choice([-1.0, 1.0]) * rng.uniform(0.02, 0.05)


def _clip(cmd: np.ndarray) -> np.ndarray:
    cmd[..., :2] = np.clip(cmd[..., :2], -VMAX, VMAX)
    cmd[..., 2] = np.clip(cmd[..., 2], -WMAX, WMAX)
    return cmd


def _lot(rng, cmd, yaw=None, **kw):
    yaw = rng.uniform(-math.pi, math.pi) if yaw is None else yaw
    return dict(start=[(30.0, 20.0, yaw)], cmd=[cmd], lot=True, **kw)


def straight(rng):
    a, v = rng.uniform(-math.pi, math.pi), rng.uniform(2.0, 3.5)
    cmd = _hold((v * math.cos(a), v * math.sin(a), 0.0))
    cmd[int(rng.uniform(1.2, 2.4) / DT) :] = 0.0
    return _lot(rng, cmd, yaw=a + rng.choice([0.0, 0.0, math.pi, 0.5 * math.pi]) + _tilt(rng))


def strafe(rng):
    """Forward, then sideways without turning, then back the other way."""
    v = rng.uniform(1.5, 3.5)
    cmd = _hold((v, 0.0, 0.0))
    t1, t2 = int(rng.uniform(0.8, 1.4) / DT), int(rng.uniform(2.0, 2.8) / DT)
    side = rng.choice([-1.0, 1.0])
    cmd[t1:t2] = (0.0, side * v, 0.0)
    cmd[t2:] = (0.0, -side * v, 0.0)
    return _lot(rng, cmd, yaw=rng.uniform(-0.3, 0.3))


def spin(rng):
    w = rng.uniform(1.5, 7.6) * rng.choice([-1.0, 1.0])
    cmd = _hold((0.0, 0.0, w))
    t1, t2 = int(rng.uniform(1.0, 1.8) / DT), int(rng.uniform(2.4, 3.2) / DT)
    cmd[t1:t2] *= -1.0
    cmd[t2:] = 0.0
    return _lot(rng, cmd)


def drive_and_turn(rng):
    a, v = rng.uniform(-math.pi, math.pi), rng.uniform(1.0, 3.5)
    w = rng.uniform(0.8, 5.0) * rng.choice([-1.0, 1.0])
    cmd = _hold((v * math.cos(a), v * math.sin(a), w))
    cmd[int(rng.uniform(2.2, 3.2) / DT) :, 2] = 0.0
    return _lot(rng, cmd)


def _weave(rng):
    t = np.arange(TICKS) * DT
    v, amp = rng.uniform(1.8, 3.2), rng.uniform(1.5, 3.0)
    f, p = rng.uniform(0.5, 1.0), rng.uniform(0, 2 * math.pi)
    vy = amp * np.sin(2 * math.pi * f * t + p)
    heading = np.arctan2(vy, v)
    return _clip(np.stack((np.full(TICKS, v), vy, np.gradient(heading, DT)), -1)), heading[0]


def slalom(rng):
    cmd, yaw = _weave(rng)
    return _lot(rng, cmd, yaw=yaw)


def delay_and_jitter(rng):
    return dict(slalom(rng), delays=True)


def other_plants(rng):
    return dict(slalom(rng), delays=True, plants=True)


def _into_wall(rng, angle, yaw_error, back=(1.0, 2.6)):
    """Toward the low guardrail (y = 0) in the neutral zone, `angle` from its normal."""
    v, d = rng.uniform(1.0, 3.5), rng.uniform(*back)
    side = rng.choice([-1.0, 1.0])
    direction = -0.5 * math.pi + side * angle
    facing = rng.choice([0.0, 0.0, math.pi, 0.5 * math.pi])
    x = 8.27 - math.cos(direction) * d
    y = NOSE + 0.1 + d * math.cos(angle)
    cmd = _hold((v * math.cos(direction), v * math.sin(direction), 0.0))
    return dict(start=[(x, y, direction + facing + yaw_error)], cmd=[cmd])


def wall_head_on(rng):
    return _into_wall(rng, 0.0, rng.uniform(-0.12, 0.12))


def wall_45(rng):
    return _into_wall(rng, 0.25 * math.pi, rng.uniform(-0.1, 0.1), back=(0.8, 1.6))


def wall_slide(rng):
    side = rng.choice([-1.0, 1.0])
    along, into = side * rng.uniform(1.5, 3.2), -rng.uniform(0.3, 1.2)
    yaw = rng.choice([0.0, 0.5 * math.pi, math.pi]) + rng.uniform(-0.05, 0.05)
    cmd = _hold((along, into, 0.0))
    cmd[int(rng.uniform(1.4, 1.8) / DT) :] = 0.0
    return dict(start=[(8.27 - side * 2.4, rng.uniform(0.75, 1.1), yaw)], cmd=[cmd])


def corner(rng):
    """The corner between the red alliance wall and the low guardrail, which nothing stands in."""
    v, a = rng.uniform(1.0, 3.0), -0.25 * math.pi + rng.uniform(-0.25, 0.25)
    d = rng.uniform(0.8, 1.6)
    cx, cy = LENGTH - NOSE - 0.1, NOSE + 0.1
    yaw = rng.choice([0.0, -0.5 * math.pi, math.pi]) + rng.uniform(-0.3, 0.3)
    start = (cx - d * math.cos(a), cy - d * math.sin(a), yaw)
    return dict(start=[start], cmd=[_hold((v * math.cos(a), v * math.sin(a), 0.0))])


def hub(rng):
    """Into the blue hub's neutral-zone face, off its centre often enough to catch a corner."""
    v, off = rng.uniform(1.0, 3.5), rng.uniform(-0.95, 0.95)
    a = math.pi + rng.uniform(-0.35, 0.35)
    d = rng.uniform(0.6, 1.6)
    x = HUB[0] + HUB[2] + NOSE + 0.1 - d * math.cos(a)
    y = HUB[1] + off - d * math.sin(a)
    yaw = a + rng.choice([0.0, 0.0, math.pi, 0.5 * math.pi]) + rng.uniform(-0.2, 0.2)
    return dict(start=[(x, y, yaw)], cmd=[_hold((v * math.cos(a), v * math.sin(a), 0.0))])


def trench_leg(rng):
    """Toward the trench from the neutral zone, too far over: the leg catches the bumper."""
    v, off = rng.uniform(1.0, 3.2), rng.uniform(0.25, 0.75)
    a = math.pi + rng.uniform(-0.15, 0.15)
    d = rng.uniform(0.6, 1.4)
    x = LEG_X[1] + NOSE + 0.1 - d * math.cos(a)
    y = TRENCH_Y + off - d * math.sin(a)
    yaw = a + rng.choice([0.0, math.pi]) + rng.uniform(-0.1, 0.1)
    return dict(start=[(x, y, yaw)], cmd=[_hold((v * math.cos(a), v * math.sin(a), 0.0))])


def _pair(rng, offset, yaw_a, yaw_b, cmd_b, v, gap):
    """Robot 0 drives along +x at robot 1, which is `offset` to the side."""
    a = rng.uniform(-math.pi, math.pi)
    c, s = math.cos(a), math.sin(a)
    d = 2 * NOSE + gap
    bx, by = 30.0 + c * d - s * offset, 20.0 + s * d + c * offset
    turn = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    return dict(
        start=[(30.0, 20.0, a + yaw_a), (bx, by, a + yaw_b)],
        cmd=[_clip(_hold((v, 0.0, 0.0)) @ turn), _clip(cmd_b @ turn)],
        lot=True,
    )


def _quarter(rng):
    return 0.5 * math.pi * rng.integers(0, 4) + _tilt(rng)


def push_head_on(rng):
    return _pair(rng, rng.uniform(-0.05, 0.05), rng.choice([0.0, math.pi]), _quarter(rng),
                 _hold((0, 0, 0)), rng.uniform(1.0, 2.4), rng.uniform(0.1, 0.8))  # fmt: skip


def push_offset(rng):
    off = rng.choice([-1.0, 1.0]) * rng.uniform(0.25, 0.7)
    return _pair(rng, off, rng.choice([0.0, math.pi]) + rng.uniform(-0.15, 0.15),
                 _quarter(rng) + rng.uniform(-0.15, 0.15), _hold((0, 0, 0)),
                 rng.uniform(1.0, 2.4), rng.uniform(0.1, 0.8))  # fmt: skip


def being_pushed(rng):
    """Both drive: the other one comes from ahead or from the side while ours tries to go on."""
    head_on = rng.random() < 0.5
    v = rng.uniform(1.0, 2.4)
    other = (-rng.uniform(1.0, 2.4), 0.0, 0.0) if head_on else (0.0, rng.uniform(1.0, 2.4), 0.0)
    out = _pair(rng, 0.0, rng.choice([0.0, math.pi]), _quarter(rng), _hold(other), v,
                rng.uniform(0.3, 1.0))  # fmt: skip
    if not head_on:
        # Meets robot 0's flank: starts to the side of the point robot 0 reaches as it arrives.
        a = out["start"][0][2]
        run = rng.uniform(0.9, 1.5)
        c, s = out["cmd"][0][0, :2] / v
        ahead = v * run / other[1] if other[1] > v else run
        px, py = 30.0 + c * ahead, 20.0 + s * ahead
        back = 2 * NOSE + 0.1 + max(run * other[1] / v - 1.3, 0.0)
        out["start"][1] = (px + s * back, py - c * back, a + _quarter(rng))
    return out


def glance(rng):
    """Head-on lanes that overlap by a few centimetres, bumper corner on bumper corner."""
    off = rng.choice([-1.0, 1.0]) * rng.uniform(0.72, 0.9)
    v, u = rng.uniform(1.0, 2.6), rng.uniform(1.0, 2.6)
    return _pair(rng, off, rng.choice([0.0, math.pi]) + rng.uniform(-0.1, 0.1),
                 rng.choice([0.0, math.pi]) + rng.uniform(-0.1, 0.1), _hold((-u, 0, 0)), v,
                 rng.uniform(0.5, 1.5))  # fmt: skip


def _bump(rng, v, angle):
    """From the neutral zone over a blue bump."""
    a = math.pi + angle
    d = 1.7 + rng.uniform(0.0, 0.6)
    y = rng.uniform(*BUMP_LANES)
    x0 = BUMP_X - d * math.cos(a)
    y0 = np.clip(y - d * math.sin(a), 1.7, 6.2)
    yaw = rng.choice([a, a + math.pi, a + 0.5 * math.pi, a - 0.5 * math.pi])
    cmd = _hold((v * math.cos(a), v * math.sin(a), 0.0))
    cmd[int((d + 1.5) / v / DT) :] = 0.0  # stops short of the tower and the alliance wall
    return dict(start=[(x0, y0, yaw + rng.uniform(-0.08, 0.08))], cmd=[cmd])


def bump_slow(rng):
    return _bump(rng, rng.uniform(0.9, 1.3), rng.uniform(-0.05, 0.05))


def bump_medium(rng):
    return _bump(rng, rng.uniform(1.9, 2.4), rng.uniform(-0.05, 0.05))


def bump_fast(rng):
    return _bump(rng, rng.uniform(3.1, 3.5), rng.uniform(-0.05, 0.05))


def _diagonal(rng, v):
    side = rng.choice([-1.0, 1.0])
    return _bump(rng, v, side * rng.uniform(0.3, 0.6))


def bump_diagonal_slow(rng):
    return _diagonal(rng, rng.uniform(0.9, 1.3))


def bump_diagonal_medium(rng):
    return _diagonal(rng, rng.uniform(1.9, 2.4))


def bump_diagonal_fast(rng):
    return _diagonal(rng, rng.uniform(3.1, 3.5))


def bump_any_way(rng):
    """Any speed and direction, turning on the bump or changing its mind there."""
    out = _bump(rng, rng.uniform(0.5, 3.5), rng.uniform(-0.6, 0.6))
    cmd, kind = out["cmd"][0], rng.integers(0, 4)
    out["start"][0] = (*out["start"][0][:2], rng.uniform(-math.pi, math.pi))
    if kind == 0:
        cmd[:, 2] = rng.uniform(-2.5, 2.5)
    elif kind == 1:
        v = np.hypot(*cmd[0, :2])
        t = int(rng.uniform(1.3, 2.1) / v / DT)
        cmd[t : t + 75] = -cmd[0] * rng.uniform(0.3, 1.0)
    return out


def trench(rng):
    """Through the trench along its lane, sometimes brushing the leg."""
    v, off = rng.uniform(1.0, 3.5), rng.uniform(-0.1, 0.17)
    a = math.pi + rng.uniform(-0.02, 0.02)
    d = rng.uniform(1.6, 2.4)
    start = (BUMP_X + d, TRENCH_Y + off, a + rng.choice([0.0, math.pi]) + rng.uniform(-0.04, 0.04))
    cmd = _hold((v * math.cos(a), v * math.sin(a), 0.0))
    cmd[int((d + 1.2) / v / DT) :] = 0.0
    return dict(start=[start], cmd=[cmd])


MANOEUVRES = (
    straight, strafe, spin, drive_and_turn, slalom, delay_and_jitter, other_plants,
    wall_head_on, wall_45, wall_slide, corner, hub, trench_leg,
    push_head_on, push_offset, being_pushed, glance,
    bump_slow, bump_medium, bump_fast, bump_diagonal_slow, bump_diagonal_medium,
    bump_diagonal_fast, trench, bump_any_way,
)  # fmt: skip


def cases(split: str = "test", names=None, variants: int = VARIANTS) -> list[Case]:
    out = []
    for m, make in enumerate(MANOEUVRES):
        if names and make.__name__ not in names:
            continue
        for k in range(variants):
            rng = np.random.default_rng((SPLITS[split], m, k))
            d = make(rng)
            out.append(
                Case(
                    make.__name__, k, np.array(d["start"], float),
                    np.stack(d["cmd"], 1).astype(float), d.get("lot", False),
                    d.get("delays", False), d.get("plants", False), int(rng.integers(1 << 30)),
                )
            )  # fmt: skip
    return out
