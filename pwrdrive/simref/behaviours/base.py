from __future__ import annotations

import math
import zlib
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..api import Recording
from ..scenario import ARM_DOWN, ARM_UP, AUTO_ARM, Scenario

LENGTH, WIDTH = 16.541, 8.069
MID = (LENGTH / 2.0, WIDTH / 2.0)
BLUE_HUB, RED_HUB = (4.6256, 4.0345), (11.9154, 4.0345)
HUB_HALF, HUB_TOP = 0.5969, 1.8288  # m: half width, height of the opening
BLUE_ZONE, RED_ZONE = 4.0033, 12.5377
BLUE_OUTPOST = (0.0077, 0.6658)  # the wall face in front of its middle
RADIUS, LYING = 0.075, 0.077
HALF, REACH = 0.4572, 0.636  # m: the bumper, the intake when it is down
BUMP_HALF = 0.5638  # m along x
G = 9.81
INTAKE, RULES = "feat/better-intake", "feat/mujoco-fsd-rules"
SPLITS = {"reference": 0, "check": 1_000_000}


@dataclass(frozen=True)
class Metric:
    """`floor`: a difference nobody watching or driving would notice, in the metric's unit."""

    unit: str
    floor: float


@dataclass
class Behaviour:
    """`make(condition, rng)` gives a scenario and `measure(recording)` numbers or lists of them,
    NaN where the thing did not happen. `stale`: branches after which the reference is void."""

    name: str
    conditions: tuple[str, ...]
    make: Callable[[str, np.random.Generator], Scenario]
    measure: Callable[[Recording], dict]
    metrics: dict[str, Metric]
    runs: int
    stale: tuple[str, ...] = ()
    proof_runs: int = 0  # while it is stale
    needs: tuple[str, ...] = ()

    def scenarios(self, split: str, runs: int | None = None) -> list[Scenario]:
        runs = runs or (self.proof_runs if self.stale and self.proof_runs else self.runs)
        out = []
        for c in self.conditions:
            for k in range(SPLITS[split], SPLITS[split] + runs):
                rng = np.random.default_rng([zlib.crc32(f"{self.name}/{c}".encode()), k])
                s = self.make(c, rng)
                s.behaviour, s.condition, s.seed, s.needs = self.name, c, k, self.needs
                out.append(s)
        return out


ALL: dict[str, Behaviour] = {}


def behaviour(name, conditions, metrics, runs, **more):
    """Decorates a class with `make` and `measure`."""

    def add(cls):
        table = {k: Metric(*v) for k, v in metrics.items()}
        ALL[name] = Behaviour(name, tuple(conditions), cls.make, cls.measure, table, runs, **more)
        return cls

    return add


def scenario(ticks: int, robots=(), **more) -> Scenario:
    return Scenario("", "", 0, ticks, list(robots), **more)


def go(
    tick, robot, vx=0.0, vy=0.0, omega=0.0, intake=False, extake=False, shoot=False, arm=AUTO_ARM
):
    return (
        tick,
        robot,
        float(vx),
        float(vy),
        float(omega),
        bool(intake),
        bool(extake),
        bool(shoot),
        int(arm),
    )


def down(tick, robot, vx=0.0, vy=0.0, omega=0.0):
    return go(tick, robot, vx, vy, omega, arm=ARM_DOWN)


def raised(tick, robot, vx=0.0, vy=0.0, omega=0.0):
    return go(tick, robot, vx, vy, omega, arm=ARM_UP)


def ball(x, y, z=LYING, vx=0.0, vy=0.0, vz=0.0):
    return tuple(float(v) for v in (x, y, z, vx, vy, vz))


def polar(r, a):
    return r * math.cos(a), r * math.sin(a)


def hexagon(count: int, at, wide: int, pitch=0.16, layers=1, rng=None, turn=0.0):
    """Balls in rows of `wide` along y, further rows along +x, more layers on top."""
    out, each = [], math.ceil(count / layers)
    deep = math.ceil(each / wide)
    for k in range(count):
        layer, j = divmod(k, each)
        r, c = divmod(j, wide)
        x = (r - (deep - 1) / 2) * pitch * math.sin(math.pi / 3)
        y = (c - (wide - 1) / 2 + 0.5 * (r % 2)) * pitch
        if rng is not None:
            x, y = x + rng.uniform(-0.004, 0.004), y + rng.uniform(-0.004, 0.004)
        cs, sn = math.cos(turn), math.sin(turn)
        out.append(ball(at[0] + cs * x - sn * y, at[1] + sn * x + cs * y, LYING + layer * 0.1425))
    return out


def tilt(rec: Recording) -> np.ndarray:
    """(ticks, robots) degrees from upright."""
    q = rec.quat
    return np.degrees(np.arccos(np.clip(1.0 - 2.0 * (q[..., 1] ** 2 + q[..., 2] ** 2), -1.0, 1.0)))


def ahead(rec: Recording, robot: int, balls=slice(None)) -> np.ndarray:
    """(ticks, balls, 2) ball positions as the robot sees them: ahead, to the left."""
    p = rec.pose[:: rec.scenario.ball_every, robot]
    d = rec.ball_pos[:, balls, :2] - p[:, None, :2]
    c, s = np.cos(p[:, 2])[:, None], np.sin(p[:, 2])[:, None]
    return np.stack((c * d[..., 0] + s * d[..., 1], c * d[..., 1] - s * d[..., 0]), -1)


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def first(mask) -> int | None:
    k = np.flatnonzero(mask)
    return int(k[0]) if len(k) else None
