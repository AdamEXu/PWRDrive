"""Frame rails, swerve modules, electronics and wiring."""

import numpy as np

from mesh import rot

RAIL_LOW, RAIL_HIGH = 0.052, 0.103
DECK = 0.112
WHEEL_RADIUS = 0.0508
WIRES = ("red", "black", "yellow", "green", "white", "red", "black")


def motor(mb, base, axis, length=0.10, radius=0.030):
    base, axis = np.asarray(base, float), np.asarray(axis, float)
    mb.cylinder("motor", base, base + axis * length * 0.86, radius)
    mb.cylinder("alu", base + axis * length * 0.86, base + axis * length, radius * 0.97)
    mb.cylinder("steel", base - axis * 0.02, base, 0.004, 8)


def roller(mb, p0, p1, key, wheel_radius=0.05, wheels=4, width=0.022):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    mb.cylinder("steel", p0, p1, 0.0065, 8)
    direction = (p1 - p0) / np.linalg.norm(p1 - p0)
    if wheels == 0:
        mb.cylinder(key, p0 + direction * 0.01, p1 - direction * 0.01, wheel_radius)
        return
    for f in np.linspace(0.1, 0.9, wheels):
        c = p0 + (p1 - p0) * f
        mb.cylinder(key, c - direction * width / 2, c + direction * width / 2, wheel_radius, 20)
        mb.cylinder("black", c - direction * width * 0.6, c + direction * width * 0.6, wheel_radius * 0.45, 12)


def swerve_module(mb, x, y, sx, sy, steer, tall, cover):
    mb.box("alu", (x, y, DECK - 0.004), (0.13, 0.13, 0.008))
    mb.box("black", (x, y, DECK + 0.012), (0.10, 0.10, 0.02))
    with mb.at((x - sx * 0.012, y - sy * 0.012, 0), rot((0, 0, 1), steer)):
        mb.cylinder("rubber", (0, -0.019, WHEEL_RADIUS), (0, 0.019, WHEEL_RADIUS), WHEEL_RADIUS, 24)
        mb.cylinder("alu", (0, -0.021, WHEEL_RADIUS), (0, 0.021, WHEEL_RADIUS), 0.034, 16)
        for side in (-1, 1):
            mb.box("black", (0, side * 0.028, 0.075), (0.05, 0.008, 0.06))
        mb.cylinder("alu", (0, 0, 0.098), (0, 0, 0.108), 0.048, 24)
    if cover == "shell":
        _swerve_shell(mb, x, y, sx, sy)
        return
    if cover == "box":
        mb.box("print", (x, y, DECK + 0.05), (0.118, 0.118, 0.06))
        mb.cylinder("black", (x, y, DECK + 0.08), (x, y, DECK + 0.084), 0.045, 20)
        return
    for dx, dy in ((-0.035, 0.03), (0.035, 0.03)):
        motor(mb, (x - sy * dx, y - sy * dy, DECK + 0.02), (0, 0, 1), 0.075 + 0.03 * tall)
    mb.cylinder(
        "print", (x + sx * 0.03, y + sy * 0.035, DECK + 0.02), (x + sx * 0.03, y + sy * 0.035, DECK + 0.04), 0.02
    )


def _swerve_shell(mb, x, y, sx, sy):
    """Printed cover filling the corner of the frame, cut off diagonally towards the middle."""
    outline = np.array([(0.07, 0.07), (-0.10, 0.07), (-0.11, 0.05), (0.0, -0.09), (0.05, -0.11), (0.07, -0.10)])
    for low, high, size in ((0.0, 0.045, 1.0), (0.045, 0.06, 0.9)):
        z = DECK + (low + high) / 2
        mb.plate("shell", outline * size, (x, y, z), (sx, 0, 0), (0, sy, 0), high - low)
    middle = np.array((x + sx * 0.015, y + sy * 0.015, DECK + 0.061))
    for r, key, lift in ((0.026, "ink", 0), (0.02, "shell", 0.0006), (0.011, "ink", 0.0012)):
        mb.cylinder(key, middle, middle + (0, 0, lift + 0.0005), r, 18)
    for dx, dy in ((0.055, 0.055), (-0.085, 0.055), (0.055, -0.085)):
        mb.cylinder("steel", (x + sx * dx, y + sy * dy, z), (x + sx * dx, y + sy * dy, z + 0.012), 0.004, 6)


def build_chassis(mb, spec, rng):
    hx, hy = spec["length"] / 2, spec["width"] / 2
    mid = (RAIL_LOW + RAIL_HIGH) / 2
    tall = RAIL_HIGH - RAIL_LOW
    for side in (-1, 1):
        mb.beam("holes", (-hx, side * (hy - 0.0127), mid), (hx, side * (hy - 0.0127), mid), 0.0254, tall)
        mb.beam("holes", (side * (hx - 0.0127), -hy, mid), (side * (hx - 0.0127), hy, mid), 0.0254, tall)
    mb.box(("alu", "black", "wood")[rng.integers(3)], (0, 0, RAIL_LOW + 0.002), (2 * hx - 0.02, 2 * hy - 0.02, 0.004))
    for x in (-hx * 0.45, hx * 0.45):
        mb.beam("holes", (x, -hy, mid), (x, hy, mid), 0.0254, tall)

    steer = rng.uniform(-np.pi, np.pi)
    cover = (None, "box", "shell")[rng.choice(3, p=(0.45, 0.15, 0.4))]
    crossed = rng.random() < 0.2
    for sx in (-1, 1):
        for sy in (-1, 1):
            angle = np.arctan2(sy, sx) if crossed else steer + rng.normal(0, 0.12)
            swerve_module(mb, sx * (hx - 0.072), sy * (hy - 0.072), sx, sy, angle, rng.random(), cover)
    _electronics(mb, hx, hy, rng)


def _electronics(mb, hx, hy, rng):
    floor = RAIL_LOW + 0.004
    side = rng.choice((-1, 1))
    bx, by = -hx * rng.uniform(0.1, 0.55), side * hy * rng.uniform(0.0, 0.3)
    mb.box("battery", (bx, by, floor + 0.084), (0.077, 0.181, 0.167))
    mb.box("black", (bx, by, floor + 0.17), (0.04, 0.2, 0.004))
    for dy, key in ((-0.05, "red"), (0.05, "black")):
        mb.tube(
            key, [(bx, by + dy, floor + 0.17), (bx + 0.05, by + dy, floor + 0.2), (bx + 0.12, by, floor + 0.05)], 0.006
        )

    px, py = hx * rng.uniform(0.0, 0.35), -side * hy * rng.uniform(0.1, 0.4)
    mb.box("black", (px, py, floor + 0.015), (0.12, 0.22, 0.03))
    for i in range(10):
        key = ("yellow", "red", "accent")[i % 3]
        mb.box(key, (px + 0.045, py - 0.09 + i * 0.02, floor + 0.035), (0.02, 0.012, 0.012))
    rx, ry = -hx * 0.1, -side * hy * 0.45
    mb.box("pcb", (rx, ry, floor + 0.04), (0.14, 0.14, 0.03))
    mb.box("white", (rx - 0.1, ry + side * 0.05, floor + 0.09), (0.03, 0.09, 0.09))
    for _ in range(rng.integers(8, 18)):
        x, y = rng.uniform(-hx * 0.8, hx * 0.8), rng.uniform(-hy * 0.8, hy * 0.8)
        mb.box("black", (x, y, floor + 0.02), (0.07, 0.035, 0.03))
        mb.box("green" if rng.random() < 0.5 else "white", (x, y, floor + 0.0365), (0.02, 0.02, 0.003))
    for _ in range(rng.integers(45, 90)):
        a = np.array((rng.uniform(-hx, hx) * 0.85, rng.uniform(-hy, hy) * 0.85, floor + rng.uniform(0.02, 0.09)))
        b = a + (rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), 0)
        b[:2] = np.clip(b[:2], (-hx * 0.88, -hy * 0.88), (hx * 0.88, hy * 0.88))
        m1 = a * 0.65 + b * 0.35 + (rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04), rng.uniform(0.01, 0.08))
        m2 = a * 0.3 + b * 0.7 + (rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04), rng.uniform(0.0, 0.06))
        mb.tube(WIRES[rng.integers(len(WIRES))], [a, m1, m2, b], rng.uniform(0.0015, 0.004), 4, 4)


def signal_light(mb, position):
    p = np.asarray(position, float)
    mb.cylinder("black", p, p + (0, 0, 0.02), 0.02)
    mb.cylinder("rsl", p + (0, 0, 0.02), p + (0, 0, 0.065), 0.019)
