"""Twelve procedural mechanisms. Each draws onto a MeshBuilder in robot coordinates, +X forward."""

import numpy as np

import covering
import details
from chassis import DECK, motor, roller, signal_light
from mesh import rot

Y = np.array((0.0, 1.0, 0.0))


def _polar(angle, length):
    return np.array((np.cos(angle), 0, np.sin(angle))) * length


def _crossbar(mb, x, z, half, key="holes", w=0.0254, h=0.0254):
    mb.beam(key, (x, -half, z), (x, half, z), w, h)


def _elevator(mb, x, half, height, raised, rng, lean=0.0, stages=2):
    """Returns the carriage origin. Stages nest inward and slide up by `raised`."""
    with mb.at((x, 0, DECK), rot((0, 1, 0), lean)):
        for k in range(stages):
            h = half - 0.034 * k
            low = raised * k / max(1, stages - 1) * 0.9 if k else 0.0
            for side in (-1, 1):
                mb.beam(
                    "holes" if k == 0 else "structure", (0, side * h, low), (0, side * h, low + height), 0.0254, 0.05
                )
            _crossbar(mb, 0, low + height - 0.02, h, "structure")
            _crossbar(mb, 0, low + 0.03, h, "structure")
            mb.cylinder("steel", (0.03, -h, low + height * 0.97), (0.03, h, low + height * 0.97), 0.006, 8)
        for side in (-1, 1):
            mb.beam("black", (0.032, side * (half - 0.05), 0.04), (0.032, side * (half - 0.05), height), 0.009, 0.003)
            motor(mb, (-0.06, side * half * 0.45, 0.05), np.array((0, side, 0)), 0.09)
        loop = half + 0.045
        if rng.random() < 0.6:
            fixed, moving = height * rng.uniform(0.5, 0.95), 0.1 + raised + height * 0.15
            low = max(0.05, min(fixed, moving) - rng.uniform(0.15, 0.4))
            x0, reach = rng.uniform(-0.06, 0.02), rng.uniform(0.12, 0.2)
            path = [(x0, loop, fixed), (x0, loop, low + reach / 2), (x0 + reach / 2, loop, low), (x0 + reach, loop, low + reach / 2), (x0 + reach, loop, moving)]
            details.drag_chain(mb, path)
        details.harness(mb, [(-0.03, half, 0.02), (-0.04, half, height * 0.4), (-0.03, half, height * 0.85)], rng, 6)
        details.chain(mb, (-0.035, -half + 0.05, 0.06), 0.02, (-0.035, -half + 0.05, height * 0.93), 0.02, Y)
        for side in (-1, 1):
            for z in (0.03, height - 0.03):
                details.gusset(mb, ("alu", "accent", "black")[rng.integers(3)], (0.028, side * half, z), (1, 0, 0), 0.045)
                details.gusset(mb, "alu", (0, side * (half + 0.016), z), (0, side, 0), 0.045)
        top = min(height * 0.9, 0.06) + raised
        inner = half - 0.034 * stages
        for side in (-1, 1):
            mb.box("structure", (0.02, side * inner, top + 0.08), (0.05, 0.012, 0.18))
        _crossbar(mb, 0.03, top + 0.02, inner, "structure")
        _crossbar(mb, 0.03, top + 0.15, inner, "structure")
    carriage = np.array((0.06, 0, top + 0.08))
    c, s = np.cos(lean), np.sin(lean)
    return np.array((x + c * carriage[0] + s * carriage[2], 0, DECK - s * carriage[0] + c * carriage[2])), inner


def _claw(mb, origin, angle, half, rng, reach=0.28):
    """Two plates holding wheeled rollers."""
    with mb.at(origin, rot((0, 1, 0), -angle)):
        plate = [
            (-0.03, -0.05),
            (reach * 0.5, -0.075),
            (reach, -0.03),
            (reach, 0.03),
            (reach * 0.5, 0.085),
            (-0.03, 0.05),
        ]
        key = ("clear", "structure", "black", "print", "truss")[rng.integers(5)]
        for side in (-1, 1):
            mb.plate(key, plate, (0, side * half, 0), (1, 0, 0), (0, 0, 1), 0.006)
        roller(mb, (reach * 0.88, -half, 0), (reach * 0.88, half, 0), "wheel_a", 0.045, int(rng.integers(2, 5)))
        roller(mb, (reach * 0.45, -half, -0.04), (reach * 0.45, half, -0.04), "wheel_b", 0.032, int(rng.integers(2, 5)))
        _crossbar(mb, 0.0, 0.0, half, "structure")
        motor(mb, (reach * 0.4, half + 0.01, 0.03), Y, 0.08, 0.025)
        details.chain(mb, (reach * 0.45, half - 0.012, -0.04), 0.014, (reach * 0.88, half - 0.012, 0), 0.018, Y)
        details.bolts(mb, [(x, side * (half + 0.003), z) for side in (-1, 1) for x, z in ((0, 0.03), (0, -0.03), (reach * 0.5, 0.06))], Y)
        details.harness(mb, [(reach * 0.4, half + 0.03, 0.05), (0, half * 0.6, 0.08), (-0.08, 0, 0.03)], rng, 5)


def _braces(mb, hx, half, height, x, key="holes"):
    for side in (-1, 1):
        mb.beam(key, (x, side * half, height), (-hx + 0.03, side * half * 1.02, DECK), 0.0254)


def elevator_claw(mb, spec, hx, hy, rng):
    half = hy * rng.uniform(0.45, 0.68)
    height = rng.uniform(0.65, 0.95)
    x = -hx * rng.uniform(-0.1, 0.35)
    origin, inner = _elevator(mb, x, half, height, rng.uniform(0, 0.75) * height, rng, 0, int(rng.integers(2, 4)))
    _claw(mb, origin, rng.uniform(-1.2, 0.9), inner * 0.8, rng)
    _braces(mb, hx, half, height * 0.75, x)
    signal_light(mb, (x, half, DECK + height))
    return DECK + height


def braced_elevator(mb, spec, hx, hy, rng):
    half = hy * rng.uniform(0.3, 0.45)
    height = rng.uniform(0.8, 1.05)
    lean = rng.uniform(0.08, 0.28)
    x = -hx * 0.35
    origin, inner = _elevator(mb, x, half, height, rng.uniform(0, 0.5) * height, rng, lean)
    top = np.array((x + np.sin(lean) * height * 0.9, 0, DECK + np.cos(lean) * height * 0.9))
    for side in (-1, 1):
        mb.beam("holes", top + Y * side * half, (hx * 0.8, side * hy * 0.8, DECK), 0.03)
    arm = origin + _polar(rng.uniform(-0.5, 0.5), 0.32)
    mb.beam("structure", origin, arm, 0.04, 0.03)
    _claw(mb, arm, rng.uniform(-1.0, 0.5), 0.12, rng, 0.2)
    signal_light(mb, top + (0, half * 0.5, 0.02))
    return top[2]


def _tower(mb, x, half, height, rng, key="holes", foot=0.16):
    """A-frame uprights carrying a pivot at `height`."""
    for side in (-1, 1):
        y = side * half
        mb.beam(key, (x - foot, y, DECK), (x, y, height), 0.0254, 0.05)
        mb.beam(key, (x + foot, y, DECK), (x, y, height), 0.0254, 0.05)
        plate = [(-0.06, -0.09), (0.06, -0.09), (0.045, 0.05), (-0.045, 0.05)]
        mb.plate("accent", plate, (x, y + side * 0.02, height), (1, 0, 0), (0, 0, 1), 0.006)
        details.gusset(mb, "alu", (x - foot, y + side * 0.014, DECK + 0.05), (0, side, 0), 0.05)
        details.gusset(mb, "alu", (x + foot, y + side * 0.014, DECK + 0.05), (0, side, 0), 0.05)
        details.bolts(mb, [(x + dx, y + side * 0.023, height + dz) for dx in (-0.04, 0.04) for dz in (-0.07, 0.03)], (0, side, 0))
    _crossbar(mb, x, height * 0.6, half)
    sprocket = details.gearbox(mb, (x, half - 0.06, height * 0.5), 1, rng, 2)
    details.chain(mb, sprocket, 0.018, (x, sprocket[1], height), 0.06, Y)
    mb.cylinder("steel", (x, -half - 0.03, height), (x, half + 0.03, height), 0.013, 10)
    motor(mb, (x - 0.05, half + 0.03, height - 0.07), Y, 0.08)


def single_arm(mb, spec, hx, hy, rng):
    x, height, half = -hx * rng.uniform(0.2, 0.55), rng.uniform(0.45, 0.75), hy * rng.uniform(0.22, 0.4)
    _tower(mb, x, half, height, rng)
    angle, length = rng.uniform(-0.45, 1.35), rng.uniform(0.55, 0.85)
    pivot = np.array((x, 0, height))
    tip = pivot + _polar(angle, length)
    if tip[2] < 0.3:
        tip[2] = 0.3
    spread = half * 0.6
    for side in (-1, 1):
        mb.beam("holes", pivot + Y * side * spread, tip + Y * side * spread, 0.0254, 0.05)
    middle = (pivot + tip) / 2
    details.harness(mb, [(x, 0, DECK), (x - 0.05, 0.02, height * 0.8), pivot + (0, 0, 0.06), middle + (0, 0, 0.05), tip], rng, 7, sleeve=rng.random() < 0.4)
    mb.cylinder("accent", pivot - Y * (half * 0.8), pivot - Y * (half * 0.8 - 0.015), 0.11, 28)
    mb.beam("structure", pivot, pivot - _polar(angle, 0.2), 0.06)
    _claw(mb, tip, angle - rng.uniform(0.2, 1.3), spread, rng, 0.24)
    signal_light(mb, (x, 0, height * 0.62))
    return height


def double_arm(mb, spec, hx, hy, rng):
    x, height, half = -hx * 0.1, rng.uniform(0.55, 0.85), hy * rng.uniform(0.18, 0.3)
    _tower(mb, x, half, height, rng, "structure", 0.2)
    first = rng.uniform(0.9, 2.3)
    elbow = np.array((x, 0, height)) + _polar(first, rng.uniform(0.4, 0.6))
    tip = elbow + _polar(first - rng.uniform(1.2, 2.4), rng.uniform(0.4, 0.6))
    tip[2] = max(tip[2], 0.35)
    for side in (-1, 1):
        mb.beam("holes", (x, side * half * 0.7, height), elbow + Y * side * half * 0.7, 0.0254, 0.05)
    mb.beam("holes", elbow, tip, 0.05)
    mb.cylinder("steel", elbow - Y * half, elbow + Y * half, 0.012, 10)
    mb.cylinder("accent", elbow + Y * half * 0.75, elbow + Y * (half * 0.75 + 0.012), 0.07, 24)
    mb.tube(
        "black",
        [(x, half, height - 0.1), (x, half, height + 0.1), elbow + (0, half, 0.05), (elbow + tip) / 2, tip],
        0.01,
    )
    _claw(mb, tip, rng.uniform(-1.4, 0.2), 0.09, rng, 0.18)
    signal_light(mb, (x - 0.1, 0, height * 0.6))
    return height


def _arc_plate(radius, inner, start, end, n=12):
    a = np.linspace(start, end, n)
    outer = [(radius * np.cos(t), radius * np.sin(t)) for t in a]
    return outer + [(inner * np.cos(t), inner * np.sin(t)) for t in a[::-1]]


def _hood(mb, centre, half, radius, start, end, key):
    """Curved sheet the ball rolls under, with side plates."""
    c = np.asarray(centre, float)
    a = np.linspace(start, end, 12)
    for t0, t1 in zip(a[:-1], a[1:]):
        p0, p1 = c + _polar(t0, radius), c + _polar(t1, radius)
        mb.beam(key, p0, p1 + (p1 - p0) * 0.02, 0.004, 2 * half, up=Y)
    for side in (-1, 1):
        mb.plate(
            "structure",
            _arc_plate(radius + 0.03, 0.05, start - 0.3, end + 0.2),
            c + Y * side * half,
            (1, 0, 0),
            (0, 0, 1),
            0.006,
        )


def hooded_shooter(mb, spec, hx, hy, rng):
    half = hy * rng.uniform(0.4, 0.7)
    x, z = -hx * 0.3, rng.uniform(0.42, 0.6)
    radius = rng.uniform(0.17, 0.22)
    for side in (-1, 1):
        panel = [(-0.2, DECK), (0.28, DECK), (0.16, z + 0.02), (0.02, z + 0.1), (-0.14, z + 0.04)]
        mb.plate(
            ("structure", "black", "clear", "truss", "panel")[rng.integers(5)], panel, (x, side * half, 0), (1, 0, 0), (0, 0, 1), 0.006
        )
    _hood(mb, (x, 0, z), half * 0.95, radius, 1.2, 2.9, "clear" if rng.random() < 0.6 else "smoke")
    roller(mb, (x, -half, z), (x, half, z), "wheel_b", 0.051, int(rng.integers(3, 8)))
    roller(mb, (x + 0.06, -half, z - 0.15), (x + 0.06, half, z - 0.15), "wheel_a", 0.03, 5)
    roller(mb, (x + 0.15, -half, DECK + 0.08), (x + 0.15, half, DECK + 0.08), "wheel_a", 0.03, 6)
    for side in (-1, 1):
        motor(mb, (x + 0.02, side * (half + 0.01), z - 0.02), Y * side, 0.09)
    ramp = [(x + 0.1, 0, DECK + 0.02), (hx * 0.85, 0, DECK + 0.14)]
    mb.beam("clear", *ramp, 0.004, 2 * half * 0.9, up=Y)
    signal_light(mb, (x - 0.1, half * 0.8, z + 0.08))
    return z + radius


def _hopper(mb, x0, x1, half, z0, z1, flare, key, posts=True):
    corners = [(x0, -half), (x1, -half), (x1, half), (x0, half)]
    top = [
        (x0 - flare, -half - flare),
        (x1 + flare, -half - flare),
        (x1 + flare, half + flare),
        (x0 - flare, half + flare),
    ]
    for i in range(4):
        j = (i + 1) % 4
        a, b = np.array((*corners[i], z0)), np.array((*corners[j], z0))
        c, d = np.array((*top[j], z1)), np.array((*top[i], z1))
        n = np.cross(b - a, d - a)
        n = n / np.linalg.norm(n) * 0.003
        quad = np.array((a, b, c, d))
        mb.raw(key, np.concatenate((quad - n, quad + n)), [(3, 2, 1, 0), (4, 5, 6, 7), (2, 3, 7, 6)])
        mb.beam("structure", d, c, 0.019)
        if posts:
            mb.beam("holes", a, d, 0.0254)


def _balls(mb, key, radius, x0, x1, half, z0, count, rng):
    placed = []
    for _ in range(count * 8):
        if len(placed) >= count:
            break
        p = np.array((rng.uniform(x0 + radius, x1 - radius), rng.uniform(-half + radius, half - radius), z0 + radius))
        while any(np.linalg.norm(p - q) < 1.9 * radius for q in placed) and p[2] < z0 + 5 * radius:
            p[2] += radius * 0.4
        if p[2] < z0 + 4.5 * radius:
            placed.append(p)
            mb.sphere(key, p, radius)


def turret_hopper(mb, spec, hx, hy, rng):
    x, z = -hx * 0.35, rng.uniform(0.36, 0.46)
    mb.cylinder("black", (x, 0, z - 0.03), (x, 0, z), 0.16, 32)
    mb.cylinder("structure", (x, 0, z), (x, 0, z + 0.012), 0.15, 32)
    for sx in (-1, 1):
        for sy in (-1, 1):
            mb.beam("holes", (x + sx * 0.12, sy * 0.12, DECK), (x + sx * 0.12, sy * 0.12, z - 0.02), 0.0254)
    with mb.at((x, 0, z), rot((0, 0, 1), rng.uniform(-np.pi, np.pi))):
        for side in (-1, 1):
            mb.plate(
                "structure",
                [(-0.11, 0), (0.11, 0), (0.06, 0.16), (-0.07, 0.16)],
                (0, side * 0.07, 0),
                (1, 0, 0),
                (0, 0, 1),
                0.006,
            )
        _hood(mb, (0, 0, 0.12), 0.066, 0.13, 1.0, 2.8, "print")
        roller(mb, (0, -0.07, 0.12), (0, 0.07, 0.12), "wheel_b", 0.048, 2)
        motor(mb, (0, 0.075, 0.1), Y, 0.08)
        mb.box("black", (0.12, 0, 0.05), (0.05, 0.06, 0.04))
    front = hx * 0.92
    _hopper(mb, x + 0.19, front, hy * 0.8, DECK + 0.06, rng.uniform(0.42, 0.6), rng.uniform(0, 0.04), "clear")
    if spec["game_piece"]:
        _balls(mb, "fuel", 0.075, x + 0.2, front, hy * 0.78, DECK + 0.07, int(rng.integers(4, 14)), rng)
    signal_light(mb, (x - 0.14, 0.14, z - 0.05))
    return z


def low_box(mb, spec, hx, hy, rng):
    top = rng.uniform(0.24, 0.36)
    lx, ly = hx * 0.93, hy * 0.93
    key = ("accent", "black", "smoke", "wood")[rng.integers(4)]
    nose = rng.uniform(0.0, 0.5) * lx
    side_panel = [(-lx, DECK), (lx, DECK), (lx, DECK + 0.04), (lx - nose, top), (-lx, top)]
    for side in (-1, 1):
        mb.plate(key, side_panel, (0, side * ly, 0), (1, 0, 0), (0, 0, 1), 0.005)
    mb.box(key, (-lx, 0, (DECK + top) / 2), (0.005, 2 * ly, top - DECK))
    mb.beam("clear" if rng.random() < 0.4 else key, (lx, 0, DECK + 0.04), (lx - nose, 0, top), 0.005, 2 * ly, up=Y)
    cover = lx * rng.uniform(0.2, 1.0)
    mb.box("structure", (-lx + cover / 2, 0, top), (cover, 2 * ly, 0.005))
    for y in (-ly * 0.95, 0, ly * 0.95):
        mb.beam("holes", (-lx, y, top - 0.015), (lx - nose, y, top - 0.015), 0.0254)
    roller(mb, (lx * 0.6, -ly * 0.9, DECK + 0.09), (lx * 0.6, ly * 0.9, DECK + 0.09), "wheel_a", 0.04, 9)
    for _ in range(3):
        mb.box("black", (-lx * rng.uniform(0.1, 0.8), rng.uniform(-0.6, 0.6) * ly, top + 0.02), (0.09, 0.06, 0.04))
    signal_light(mb, (-lx * 0.85, ly * 0.8, top))
    return top


def telescope_arm(mb, spec, hx, hy, rng):
    x, height = -hx * 0.7, rng.uniform(0.3, 0.5)
    half = hy * 0.3
    plates = ("structure", "truss")[rng.integers(2)]
    for side in (-1, 1):
        mb.plate(
            plates,
            [(-0.1, DECK), (0.14, DECK), (0.05, height + 0.05), (-0.05, height + 0.05)],
            (x, side * half, 0),
            (1, 0, 0),
            (0, 0, 1),
            0.008,
        )
    pivot = np.array((x, 0, height))
    angle = rng.uniform(0.15, 1.2)
    total = 0.0
    for k, w in enumerate((0.075, 0.06, 0.045)):
        length = 0.6 - 0.05 * k
        start = pivot + _polar(angle, total)
        mb.beam(
            ("holes", "structure", "alu")[k],
            start - _polar(angle, 0.08 if k == 0 else 0),
            start + _polar(angle, length),
            w,
            w,
        )
        reach = total + length
        total += length * rng.uniform(0.25, 0.75)
    tip = pivot + _polar(angle, reach)
    _claw(mb, tip, angle - rng.uniform(0.3, 1.4), 0.11, rng, 0.22)
    mb.cylinder("steel", (x, -half, height), (x, half, height), 0.015, 12)
    for side in (-1, 1):
        mb.cylinder("accent", (x, side * (half + 0.01), height), (x, side * (half + 0.022), height), 0.12, 30)
        mb.beam("black", (hx * 0.3, side * half * 0.7, DECK), pivot + _polar(angle, 0.35) + Y * side * 0.04, 0.02)
    _tube_row(mb, hx, hy, rng)
    signal_light(mb, (x + 0.1, half + 0.06, DECK + 0.05))
    return height


def _tube_row(mb, hx, hy, rng):
    for side in (-1, 1):
        z = DECK + rng.uniform(0.08, 0.2)
        mb.beam("holes", (-hx * 0.6, side * hy * 0.75, z), (hx * 0.6, side * hy * 0.75, z), 0.0254)
        for x in (-hx * 0.55, hx * 0.55):
            mb.beam("holes", (x, side * hy * 0.75, DECK), (x, side * hy * 0.75, z), 0.0254)


def ramp_bot(mb, spec, hx, hy, rng):
    high, low = rng.uniform(0.6, 0.85), rng.uniform(0.35, 0.5)
    half = hy * rng.uniform(0.4, 0.75)
    for side in (-1, 1):
        mb.beam("holes", (-hx * 0.8, side * half, DECK), (-hx * 0.8, side * half, high), 0.0254, 0.05)
        mb.beam("holes", (hx * 0.6, side * half, DECK), (hx * 0.6, side * half, low), 0.0254, 0.05)
        mb.beam("structure", (-hx * 0.8, side * half, high), (hx * 0.9, side * half, low - 0.05), 0.0254)
        wall = [(-hx * 0.8, high), (hx * 0.9, low - 0.05), (hx * 0.9, low + 0.06), (-hx * 0.8, high + 0.15)]
        mb.plate("clear", wall, (0, side * half, 0), (1, 0, 0), (0, 0, 1), 0.005)
    sheet = "wood" if rng.random() < 0.35 else ("clear", "white")[rng.integers(2)]
    mb.beam(sheet, (-hx * 0.85, 0, high), (hx * 0.9, 0, low - 0.05), 0.006, 2 * half, up=Y)
    roller(mb, (hx * 0.8, -half, low + 0.05), (hx * 0.8, half, low + 0.05), "wheel_a", 0.05, int(rng.integers(2, 5)))
    motor(mb, (hx * 0.8, half + 0.01, low + 0.05), Y, 0.09)
    for x, z in ((-hx * 0.8, high * 0.5), (hx * 0.6, low * 0.75)):
        _crossbar(mb, x, z, half)
    if spec["game_piece"]:
        mb.cylinder(
            "white", (hx * 0.1, -0.15, (high + low) / 2 + 0.03), (hx * 0.1, 0.15, (high + low) / 2 + 0.03), 0.057, 20
        )
    signal_light(mb, (-hx * 0.8, half, high))
    return high


def climber_tower(mb, spec, hx, hy, rng):
    half, height = hy * rng.uniform(0.55, 0.85), rng.uniform(0.6, 1.0)
    x = hx * rng.uniform(-0.3, 0.3)
    for side in (-1, 1):
        y = side * half
        extend = rng.uniform(0.05, 0.4)
        mb.beam("holes", (x, y, DECK), (x, y, height), 0.05)
        mb.beam("structure", (x, y, height), (x, y, height + extend), 0.038)
        hook = [(0, 0), (0.03, 0), (0.03, 0.09), (0.09, 0.09), (0.09, 0.03), (0.12, 0.03), (0.12, 0.13), (0, 0.13)]
        mb.plate("accent", hook, (x - 0.015, y, height + extend - 0.01), (1, 0, 0), (0, 0, 1), 0.012)
        mb.beam("holes", (x, y, height * 0.8), (-hx * 0.85, y, DECK), 0.0254)
        motor(mb, (x - 0.07, y, DECK + 0.05), np.array((0, -side, 0)), 0.09)
        mb.cylinder(
            "yellow", (x - 0.06, y - side * 0.03, height * 0.3), (x - 0.06, y - side * 0.03, height * 0.75), 0.012, 10
        )
    _crossbar(mb, x, height * 0.55, half)
    _crossbar(mb, x, height - 0.02, half)
    z = rng.uniform(0.3, 0.45)
    _claw(mb, (hx * 0.25, 0, z), rng.uniform(-0.6, 0.8), half * 0.5, rng, 0.3)
    for side in (-1, 1):
        mb.beam("structure", (hx * 0.2, side * half * 0.5, DECK), (hx * 0.25, side * half * 0.5, z), 0.0254)
    signal_light(mb, (x, 0, height))
    return height


def clear_hopper(mb, spec, hx, hy, rng):
    top = rng.uniform(0.5, 0.75)
    flare = rng.uniform(0.0, 0.10)
    _hopper(mb, -hx * 0.9, hx * 0.75, hy * 0.85, DECK + 0.05, top, flare, "clear" if rng.random() < 0.7 else "smoke")
    mb.box("black", (-hx * 0.05, 0, DECK + 0.05), (hx * 1.6, hy * 1.6, 0.006))
    for x in np.linspace(-hx * 0.7, hx * 0.6, 4):
        roller(mb, (x, -hy * 0.8, DECK + 0.09), (x, hy * 0.8, DECK + 0.09), "wheel_a", 0.022, 0)
    _balls(mb, "fuel", 0.075, -hx * 0.85, hx * 0.7, hy * 0.8, DECK + 0.11, int(rng.integers(0, 30)), rng)
    for side in (-1, 1):
        mb.box("black", (-hx * 0.9, side * hy * 0.5, top + 0.03), (0.04, 0.07, 0.05))
    signal_light(mb, (-hx * 0.88, 0, top))
    return top


def tilting_shooter(mb, spec, hx, hy, rng):
    x, height, half = hx * rng.uniform(-0.1, 0.25), rng.uniform(0.35, 0.5), hy * rng.uniform(0.35, 0.55)
    plates = ("structure", "truss", "black")[rng.integers(3)]
    for side in (-1, 1):
        mb.plate(
            plates,
            [(-0.16, DECK), (0.16, DECK), (0.04, height + 0.04), (-0.04, height + 0.04)],
            (x, side * (half + 0.03), 0),
            (1, 0, 0),
            (0, 0, 1),
            0.006,
        )
    with mb.at((x, 0, height), rot((0, 1, 0), -rng.uniform(0.2, 1.1))):
        for side in (-1, 1):
            side_plate = [(-0.36, -0.05), (0.28, -0.07), (0.31, 0.07), (-0.3, 0.06)]
            mb.plate("accent", side_plate, (0, side * half, 0), (1, 0, 0), (0, 0, 1), 0.006)
        mb.box("clear", (-0.03, 0, -0.055), (0.6, 2 * half, 0.005))
        for px, pz in ((0.12, 0.07), (0.12, -0.07), (0.26, 0.07), (0.26, -0.07)):
            roller(mb, (px, -half, pz), (px, half, pz), "wheel_a", 0.05, 4, 0.04)
        for px in (0.12, 0.26):
            motor(mb, (px, half + 0.01, 0.07), Y, 0.08)
        mb.cylinder("black", (-0.2, -half, 0.02), (-0.2, half, 0.02), 0.02, 12)
        if spec["game_piece"]:
            ring = [(-0.05 + 0.15 * np.cos(a), 0.15 * np.sin(a), -0.02) for a in np.linspace(0, 2 * np.pi, 13)]
            mb.tube("wheel_a", ring, 0.025, 8, 3)
    rx = -hx * 0.75
    for side in (-1, 1):
        mb.beam("holes", (rx, side * hy * 0.7, DECK), (rx, side * hy * 0.7, 0.55), 0.0254, 0.05)
    _crossbar(mb, rx, 0.55, hy * 0.7)
    signal_light(mb, (rx, 0, 0.56))
    return 0.55


def led_strips(mb, hx, hy, top, rng):
    if rng.random() < 0.5:
        y = hy * 0.5
        for side in (-1, 1):
            mb.beam("led", (-hx * 0.2, side * y, DECK + 0.1), (-hx * 0.2, side * y, max(top * 0.8, 0.3)), 0.01, 0.004)
    else:
        for side in (-1, 1):
            mb.beam("led", (-hx * 0.8, side * (hy - 0.005), 0.108), (hx * 0.8, side * (hy - 0.005), 0.108), 0.004, 0.01)


def build_superstructure(mb, spec, rng):
    hx, hy = spec["length"] / 2, spec["width"] / 2
    top = globals()[spec["superstructure"]](mb, spec, hx, hy, rng)
    details.dress(mb, spec, hx, hy, top, rng)
    covering.cover_bumper(mb, spec, rng)
    if spec["leds"]:
        led_strips(mb, hx, hy, top, rng)
    if spec["game_piece"] and "elevator" in spec["superstructure"]:
        mb.sphere("algae", (hx * 0.35 + 0.22, 0, rng.uniform(0.55, 0.8)), 0.206, 28)
    return top
