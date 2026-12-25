"""The sizes of a field as built: probed in the compiled model, next to the official ones."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

from pwrdrive import official_field as of
from pwrdrive.config.models import Config, FuelConfig
from pwrdrive.core.model import build_model, load_field

BALL, STEP = 0.075, 0.001
CORRECTED = Path(__file__).parents[1] / "assets" / "field" / "rebuilt_2026_v2.toml"


class Probe:
    def __init__(self, field_file=CORRECTED):
        fuel = FuelConfig(pool_size=0, depot_count=0, chute_count=0, preload=0)
        config = Config(fuel=fuel, field_file=field_file)
        config = config.model_copy(
            update={"render": config.render.model_copy(update={"meshes": False}), "robots": ()}
        )
        self.model = build_model(config)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.field = load_field(config.field_file)

    def ray(self, at, way) -> float:
        hit = np.zeros(1, np.int32)
        at, way = np.array(at, float), np.array(way, float)
        far = mujoco.mj_ray(self.model, self.data, at, way, None, 1, -1, hit, None)
        return far if far >= 0 else math.inf

    def x(self, at, way=1) -> float:
        return at[0] + way * self.ray(at, (way, 0, 0))

    def y(self, at, way=1) -> float:
        return at[1] + way * self.ray(at, (0, way, 0))

    def top(self, x, y, under=5.0) -> float:
        return under - self.ray((x, y, under), (0, 0, -1))

    def span(self, solid, lo, hi) -> float:
        """Length over which `solid` is true, in steps of a millimetre."""
        return sum(map(solid, np.arange(lo + STEP / 2, hi, STEP))) * STEP


def turned(x: float, y: float, red: bool) -> tuple[float, float]:
    return (of.LENGTH.m - x, of.WIDTH.m - y) if red else (x, y)


def rows(p: Probe) -> list[tuple[str, float, float, str]]:
    """What, the official size, the size as built, where the official one is from. Metres."""
    out = []
    L, W, hub_y = of.LENGTH.m, of.WIDTH.m, of.WIDTH.m / 2

    def row(name, official, built, source=None):
        size = official if isinstance(official, of.Size) else None
        out.append((name, size.m if size else official, built, size.source if size else source))

    row("length between the walls", of.LENGTH, p.x((8.27, 2.5, 0.3)) - p.x((8.27, 2.5, 0.3), -1))
    row("width between the rails", of.WIDTH, p.y((8.27, 4.0, 0.3)) - p.y((8.27, 4.0, 0.3), -1))
    row("blue alliance zone, its line", of.ZONE, p.field.alliance_zone("blue")[2])
    row("red alliance zone, its line", of.ZONE, L - p.field.alliance_zone("red")[0])

    for side, cx in (("blue", of.HUB_X.m), ("red", L - of.HUB_X.m)):
        for end, y, clear, arm in (("low", 0.5, 0.9, of.FIXED_ARM),
                                   ("high", 7.6, 7.0, of.HINGED_ARM)):  # fmt: skip
            t = f"{side} {end} trench"
            row(f"{t}, opening", of.TRENCH_OPENING, p.y((cx, y, 0.1)) - p.y((cx, y, 0.1), -1))
            row(f"{t}, free height", of.TRENCH_CLEAR, 0.1 + p.ray((cx, y, 0.1), (0, 0, 1)))
            roof = p.span(lambda x, c=clear: p.ray((x, c, 0.1), (0, 0, 1)) < 1.0, cx - 1, cx + 1)
            row(f"{t}, depth of the arm", arm, roof)
            tag = of.TAG_MOUNT_Y[end == "high"].m
            row(f"{t}, top", of.TRENCH_TOP, p.top(cx, tag))
            leg = 1.43 if end == "low" else 6.64
            depth = p.x((cx + 1, leg, 0.1), -1) - p.x((cx - 1, leg, 0.1))
            row(f"{t}, depth of the base", of.TRENCH_DEPTH, depth)

        red = side == "red"
        out_x = -1 if red else 1  # towards the middle of the field
        face = p.x((cx - out_x, hub_y, 0.3), out_x)
        back = p.x((cx + out_x, hub_y, 0.3), -out_x)
        row(f"{side} hub, side", of.HUB_SIDE, abs(back - face))
        row(f"{side} hub, middle to its wall", of.HUB_X, abs((face + back) / 2 - (L if red else 0)))
        row(f"{side} hub, height of the opening", of.HUB_RIM, p.top(cx, hub_y))
        flat = p.y((cx, hub_y + 1.0, 1.75), -1) - p.y((cx, hub_y - 1.0, 1.75))
        row(f"{side} hub, opening flat to flat", of.HUB_OPENING, flat)
        corner = abs(p.x((cx - out_x * 0.75, hub_y, 1.75), out_x) - cx)
        tip = of.HUB_OPENING.m / math.sqrt(3.0)
        row(f"{side} hub, middle to a corner", tip, corner, of.HUB_OPENING.source)
        net = p.x((cx - 2 * out_x, hub_y, 2.4), out_x)
        gap = (net - cx) * out_x - of.HUB_SIDE.m / 2 + 0.03
        row(f"{side} hub, net behind the face", of.NET_BEHIND, gap)
        row(f"{side} hub, top of the net", of.NET_TOP, p.top(net + 0.01 * out_x, hub_y))
        at, way = p.field.hub_exits(side, BALL, 0.05)
        for k, (lane, turn) in enumerate(zip((1, 0, 0, 1), (-43, 0, 0, 43), strict=True)):
            off = of.EXIT_LANES[lane]
            row(f"{side} hub, exit {k + 1} off the middle", off, abs(at[k, 1] - hub_y))
            row(f"{side} hub, exit {k + 1} sill", of.EXIT_SILL, at[k, 2] - BALL)
            angle = math.degrees(math.atan2(way[k, 1], way[k, 0] * out_x))
            row(f"{side} hub, exit {k + 1} turned, degrees", turn, angle, "CAD GE-26300")

        ty = hub_y - of.TOWER_BELOW_MIDDLE.m
        wall = L if red else 0.0
        tx, ty = turned(of.UPRIGHT_X.m + of.UPRIGHT[0].m / 2, ty, red)
        inner = p.y((tx, ty, 0.3)) - p.y((tx, ty, 0.3), -1)
        row(f"{side} tower, between the uprights", of.UPRIGHT_GAP, inner)
        up = ty + of.UPRIGHT_GAP.m / 2 + of.UPRIGHT[1].m / 2
        row(f"{side} tower, wall to upright", of.UPRIGHT_X,
            abs(p.x((wall + 0.5 * out_x, up, 0.3), out_x) - wall))  # fmt: skip
        row(f"{side} tower, plate", of.TOWER_PLATE_TOP, p.top(wall + 0.4 * out_x, ty))
        row(f"{side} tower, height of the uprights", of.UPRIGHT_TOP, p.top(tx, up))
        for k, rung in enumerate(of.RUNGS):
            top = p.top(tx, ty, rung.m + 0.1)
            row(f"{side} tower, rung {k + 1}", rung, top - of.RUNG.m / 2)

        dy = np.mean([b["center"][1] for b in p.field.raw["depots"] if (b["center"][0] > 8) == red])
        front = of.DEPOT[0].m - of.DEPOT_BAR.m / 2
        row(f"{side} depot, height of its edge", of.DEPOT_BAR_TOP, p.top(wall + front * out_x, dy))
        bar = p.span(lambda d, w=wall, o=out_x, y=dy: p.top(w + d * o, y) > 0.004, 0.4, 0.9)
        row(f"{side} depot, width of its edge", of.DEPOT_BAR, bar)
        long = p.span(lambda d, x=wall + front * out_x, y=dy: p.top(x, y + d) > 0.004, -1, 1)
        row(f"{side} depot, length of its edge", of.DEPOT[1], long)

        k = next(i for i, o in enumerate(p.field.raw["outposts"]) if (o["center"][0] > 8) == red)
        chute, _ = p.field.chute(k, BALL)
        oy = turned(0, of.OUTPOST_Y.m, red)[1]
        row(f"{side} outpost, middle of the chute", of.OUTPOST_Y,
            W - chute[1] if red else chute[1])  # fmt: skip
        row(f"{side} outpost, bottom of the chute", of.CHUTE_BOTTOM, chute[2] - BALL)
        inside = wall + 0.3 * out_x
        low, high = of.FLOOR_OPENING_BOTTOM.m, of.FLOOR_OPENING[1].m

        def through(y, z, x=inside, way=-out_x):
            return p.ray((x, y, z), (way, 0, 0)) > 0.5

        def beside(y, x=inside, way=-out_x, z=low + high / 2):
            """Open, or closed only by the pipe behind the wall's face."""
            return p.ray((x, y, z), (way, 0, 0)) > 0.303

        wide = p.span(beside, oy - 0.6, oy + 0.6)
        row(f"{side} outpost, floor opening, width", of.FLOOR_OPENING[0], wide)
        tall = p.span(lambda z, y=oy: through(y + 0.2, z), 0.0, 0.5)
        row(f"{side} outpost, floor opening, height", of.FLOOR_OPENING[1], tall)
        row(f"{side} outpost, floor opening, bottom", of.FLOOR_OPENING_BOTTOM,
            p.span(lambda z, y=oy: not through(y + 0.2, z), 0.0, 0.1))  # fmt: skip
    return out
