"""Small parts that make a robot look built: gears, chain, wiring, gussets, sponsor panels, electronics."""

import numpy as np

import numerals
from chassis import DECK, WIRES, motor, roller
from mesh import basis, curve

WORDS = (
    "NORDVEX", "Halden", "KITE WORKS", "Osprey", "TRIVANT", "Maru Labs", "BOLTRIDGE", "Quillon", "FENWAY TOOL",
    "Arclight", "PIER 9", "Sundry", "VOLTARA", "Redwood Mfg", "GRANBY", "Lumen", "STEADMAN", "Copperline",
)  # fmt: skip


def gear(mb, key, centre, axis, radius, teeth=None, width=0.012):
    teeth = teeth or max(10, int(radius / 0.0022))
    a = (np.arange(teeth * 4) + 0.5) * 2 * np.pi / (teeth * 4)
    r = np.where(np.arange(teeth * 4) % 4 < 2, radius + 0.0022, radius - 0.0022)
    x, y, _ = basis(axis)
    mb.plate(key, np.stack((r * np.cos(a), r * np.sin(a)), 1), centre, x, y, width)
    c, w = np.asarray(centre, float), np.asarray(axis, float)
    mb.cylinder("steel", c - w * width * 1.3, c + w * width * 1.3, max(0.006, radius * 0.25), 8)


def chain(mb, c0, r0, c1, r1, axis):
    """Two sprockets and the chain around them. Both centres lie in the plane across `axis`."""
    c0, c1, axis = (np.asarray(v, float) for v in (c0, c1, axis))
    along = (c1 - c0) / np.linalg.norm(c1 - c0)
    side = np.cross(axis, along)
    for c, r in ((c0, r0), (c1, r1)):
        gear(mb, "steel", c, axis, r, width=0.004)
    for s in (-1, 1):
        mb.beam("chain", c0 + side * s * r0, c1 + side * s * r1, 0.011, 0.008, up=side)


def bolts(mb, points, normal, key="steel", radius=0.0045):
    normal = np.asarray(normal, float)
    for p in points:
        mb.cylinder(key, p, np.asarray(p, float) + normal * 0.004, radius, 6)


def gusset(mb, key, centre, normal, size=0.05, up=(0, 0, 1)):
    x, y, w = basis(normal, up)
    c = np.asarray(centre, float)
    s = size
    outline = [(-s, -s), (s, -s), (s, -s * 0.35), (s * 0.35, s * 0.4), (s * 0.35, s), (-s * 0.35, s), (-s * 0.35, s * 0.4), (-s, -s * 0.35)]
    mb.plate(key, outline, c, x, y, 0.004)
    spots = ((-0.75, -0.7), (0, -0.7), (0.75, -0.7), (0, 0), (0, 0.75))
    bolts(mb, [c + x * a * s + y * b * s + w * 0.002 for a, b in spots], w, "black")


def drag_chain(mb, points, width=0.045, height=0.028, link=0.026):
    """Plastic cable carrier: a row of hollow-looking links along a smooth path."""
    path = curve(points, 14)
    length = np.concatenate(([0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))))
    marks = np.arange(0, length[-1], link)
    at = np.stack([np.interp(marks, length, path[:, k]) for k in range(3)], 1)
    for a, b in zip(at[:-1], at[1:]):
        mb.beam("cable", a, a + (b - a) * 0.72, width, height, (0, 1, 0))
        mb.beam("cable", a, b, width * 0.8, height * 0.6, (0, 1, 0))


def harness(mb, points, rng, count=6, spread=0.006, sleeve=False):
    """Wires that run together, with a zip tie here and there."""
    points = np.asarray(points, float)
    if sleeve:
        mb.tube("cable", points, 0.006 + 0.0006 * count, 8, 5)
        return
    for _ in range(count):
        offset = rng.normal(0, spread, 3)
        wander = rng.normal(0, spread * 0.8, points.shape)
        mb.tube(WIRES[rng.integers(len(WIRES))], points + offset + wander, rng.uniform(0.0014, 0.003), 5, 4)
    for i in range(1, len(points) - 1):
        along = points[i + 1] - points[i - 1]
        along = along / (np.linalg.norm(along) + 1e-9)
        mb.cylinder(("black", "white")[rng.integers(2)], points[i] - along * 0.003, points[i] + along * 0.003, spread * 2.2, 8)


def _emblem(mb, centre, x, y, radius, rng):
    kind = rng.integers(3)
    a = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    circle = np.stack((np.cos(a), np.sin(a)), 1) * radius
    if kind == 0:
        mb.plate("ink", circle, centre, x, y, 0.0008)
        mb.plate("panel", circle * 0.8, centre, x, y, 0.0014)
        mb.plate("ink", circle[::5] * 0.6, centre, x, y, 0.002)
    elif kind == 1:
        teeth = circle * np.where(np.arange(20) % 4 < 2, 1.0, 0.78)[:, None]
        mb.plate("ink", teeth, centre, x, y, 0.0008)
        mb.plate("panel", circle * 0.5, centre, x, y, 0.0014)
    else:
        bars = radius * np.array([(-1, -0.6), (1, -0.6), (1, -0.1), (-1, -0.1)])
        mb.plate("ink", bars, centre, x, y, 0.0008)
        mb.plate("ink", bars * (0.6, 1) + (0, radius * 0.8), centre, x, y, 0.0008)


def sponsor_panel(mb, centre, normal, width, height, rng, key=None):
    """Flat sheet with rows of invented sponsor names on both faces."""
    x, y, w = basis(normal)
    c = np.asarray(centre, float)
    key = key or ("panel" if rng.random() < 0.75 else "clear")
    cut = rng.uniform(0, 0.35) * height
    outline = [(-width / 2, -height / 2), (width / 2, -height / 2), (width / 2, height / 2 - cut), (width / 2 - cut, height / 2), (-width / 2, height / 2)]
    mb.plate(key, outline, c, x, y, 0.004)
    bolts(mb, [c + x * a * (width / 2 - 0.012) + y * b * (height / 2 - 0.012) + w * 0.002 for a in (-1, 1) for b in (-1, 0)], w)
    rows = []
    top = height / 2 - cut * 0.6
    while top > -height / 2 + 0.03 and len(rows) < 7:
        size = rng.uniform(0.018, 0.05)
        rows.append((top - size / 2 - 0.008, size, WORDS[rng.integers(len(WORDS))], rng.random() < 0.3))
        top -= size * rng.uniform(1.25, 1.8) + 0.006
    for face in (1, -1):
        for level, size, word, emblem in rows:
            middle = c + y * level + w * face * 0.0026
            if emblem:
                _emblem(mb, middle, x * face, y, size * 0.6, rng)
                continue
            verts, faces, wide = numerals.word_mesh(word, size)
            squeeze = min(1.0, (width - 0.03) / wide)
            flat = verts * squeeze
            mb.raw("ink", middle + np.outer(flat[:, 0], x * face) + np.outer(flat[:, 1], y), faces)


def gearbox(mb, centre, side, rng, motors=2):
    """Motor plates, a gear train and a sprocket, with the output along Y."""
    c, axis = np.asarray(centre, float), np.array((0.0, side, 0.0))
    plate = [(-0.09, -0.05), (0.09, -0.05), (0.09, 0.03), (0.03, 0.07), (-0.03, 0.07), (-0.09, 0.03)]
    for k in (0, 1):
        mb.plate(("truss", "structure", "black")[rng.integers(3)], plate, c + axis * 0.04 * k, (1, 0, 0), (0, 0, 1), 0.005)
    for i in range(motors):
        x = (i - (motors - 1) / 2) * 0.075
        motor(mb, c + (x, 0, -0.015), -axis, 0.09, 0.028)
        gear(mb, "steel", c + axis * 0.018 + (x, 0, -0.015), axis, 0.012)
    gear(mb, ("alu", "black", "accent")[rng.integers(3)], c + axis * 0.018 + (0, 0, 0.012), axis, rng.uniform(0.026, 0.036))
    bolts(mb, [c + axis * 0.0425 + (x, 0, z) for x in (-0.08, 0.08) for z in (-0.04, 0.02)], axis)
    return c + axis * 0.055 + (0, 0, 0.012)


def electronics_board(mb, centre, normal, width, height, rng):
    """Upright board crowded with controllers, breakers and the wires between them."""
    x, y, w = basis(normal)
    c = np.asarray(centre, float)
    mb.plate(("black", "clear", "wood", "holes")[rng.integers(4)], [(-width / 2, -height / 2), (width / 2, -height / 2), (width / 2, height / 2), (-width / 2, height / 2)], c, x, y, 0.005)

    def block(key, a, b, wide, high, deep):
        corner = [(-wide / 2, -high / 2), (wide / 2, -high / 2), (wide / 2, high / 2), (-wide / 2, high / 2)]
        mb.plate(key, corner, c + x * a + y * b + w * deep / 2, x, y, deep)

    spots = []
    for a in np.arange(-width / 2 + 0.04, width / 2 - 0.03, 0.062):
        for b in np.arange(-height / 2 + 0.035, height / 2 - 0.03, 0.075):
            if rng.random() < 0.25:
                continue
            block(("black", "black", "cable", "motor", "pcb")[rng.integers(5)], a, b, 0.045, 0.06, 0.028)
            if rng.random() < 0.7:
                block(("white", "green", "yellow", "red", "ink")[rng.integers(5)], a, b + 0.015, 0.02, 0.014, 0.0295)
            spots.append(c + x * a + y * (b - 0.032) + w * 0.018)
    for _ in range(min(26, 3 * len(spots))):
        if len(spots) < 2:
            break
        p, q = (spots[i] for i in rng.choice(len(spots), 2, replace=False))
        sag = w * rng.uniform(0.015, 0.05) - y * rng.uniform(0, 0.05)
        mb.tube(WIRES[rng.integers(len(WIRES))], [p, p * 0.7 + q * 0.3 + sag, p * 0.3 + q * 0.7 + sag, q], rng.uniform(0.0015, 0.003), 5, 4)


def shaft(mb, p0, p1, rng):
    """Hex shaft with collars, pulleys and spacers."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    mb.cylinder("steel", p0, p1, 0.0064, 6)
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    for f in rng.uniform(0.06, 0.94, int(rng.integers(3, 7))):
        c = p0 + (p1 - p0) * f
        if rng.random() < 0.5:
            gear(mb, ("black", "alu", "print")[rng.integers(3)], c, d, rng.uniform(0.016, 0.035), width=0.01)
        else:
            mb.cylinder(("alu", "black", "print")[rng.integers(3)], c - d * 0.012, c + d * 0.012, 0.0125, 10)


def camera_pod(mb, position, rng):
    p = np.asarray(position, float)
    mb.box("black", p, (0.035, 0.09, 0.055))
    mb.cylinder("cable", p + (0.018, 0, 0), p + (0.026, 0, 0), 0.014, 14)
    if rng.random() < 0.4:
        for y in (-0.03, 0.03):
            mb.cylinder("led", p + (0.018, y, 0), p + (0.020, y, 0), 0.006, 8)


def dress(mb, spec, hx, hy, top, rng):
    """Fill the space between the mechanism and the frame the way real robots do."""
    for side in (-1, 1):
        if rng.random() < 0.4:
            high = rng.uniform(0.14, 0.42)
            where = (rng.uniform(-0.45, 0.2) * hx, side * (hy - rng.uniform(0.02, 0.12)), DECK + high / 2 + 0.01)
            sponsor_panel(mb, where, (0, side, 0), rng.uniform(0.2, 0.45), high, rng)
    if rng.random() < 0.35:
        high = rng.uniform(0.16, 0.45)
        sponsor_panel(mb, (-hx + rng.uniform(0.03, 0.12), 0, DECK + high / 2 + 0.01), (-1, 0, 0), rng.uniform(0.25, 0.5), high, rng)
    if rng.random() < 0.6:
        high = rng.uniform(0.16, 0.3)
        normal = ((-1, 0, 0), (0, 1, 0), (0, -1, 0))[rng.integers(3)]
        reach = (hx if normal[0] else hy) * rng.uniform(0.35, 0.8)
        electronics_board(mb, np.array(normal) * reach + (0, 0, DECK + high / 2 + 0.02), normal, rng.uniform(0.2, 0.36), high, rng)

    for side in (-1, 1):
        for x in (-0.5, 0.5):
            if rng.random() < 0.75:
                gusset(mb, ("alu", "structure", "print", "truss")[rng.integers(4)], (x * hx, side * (hy - 0.028), DECK + 0.04), (0, -side, 0), rng.uniform(0.03, 0.05))
        if rng.random() < 0.7:
            sprocket = gearbox(mb, (rng.uniform(-0.5, 0.45) * hx, side * hy * rng.uniform(0.35, 0.65), DECK + rng.uniform(0.05, 0.12)), side, rng, int(rng.integers(1, 3)))
            up = np.array((rng.normal(0, 0.1), 0, min(rng.uniform(0.15, 0.4), max(0.06, top - sprocket[2]))))
            post = np.array((0, side * 0.02, 0))
            mb.beam(("holes", "structure")[rng.integers(2)], sprocket + post - (0, 0, 0.06), sprocket + up * 1.08 + post, 0.0254)
            chain(mb, sprocket, 0.018, sprocket + up, rng.uniform(0.02, 0.045), (0, side, 0))
            shaft(mb, sprocket + up - (0, side * 0.04, 0), sprocket + up - (0, side * rng.uniform(0.15, hy), 0), rng)
    for _ in range(int(rng.integers(1, 4))):
        z = DECK + rng.uniform(0.05, 0.22)
        x = rng.uniform(-0.7, 0.7) * hx
        shaft(mb, (x, -hy * 0.8, z), (x, hy * 0.8, z), rng)
        for side in (-1, 1):
            mb.beam(("holes", "structure", "truss")[rng.integers(3)], (x, side * hy * 0.8, DECK), (x, side * hy * 0.8, z + 0.03), 0.0254, 0.05)
    for _ in range(int(rng.integers(3, 7))):
        a = np.array((rng.uniform(-0.8, 0.8) * hx, rng.uniform(-0.8, 0.8) * hy, DECK + 0.01))
        b = np.array((rng.uniform(-0.5, 0.5) * hx, rng.uniform(-0.5, 0.5) * hy, DECK + rng.uniform(0.1, max(0.15, top * 0.7))))
        lean = np.array((rng.normal(0, 0.06), rng.normal(0, 0.06), 0.06))
        harness(mb, [a, a * 0.7 + b * 0.3 + lean, a * 0.3 + b * 0.7 + lean, b], rng, int(rng.integers(3, 9)), sleeve=rng.random() < 0.35)
    if rng.random() < 0.2:
        x, side = -hx * rng.uniform(0.2, 0.6), rng.choice((-1, 1))
        mb.cylinder(("black", "white", "alu")[rng.integers(3)], (x - 0.1, side * hy * 0.6, DECK + 0.08), (x + 0.1, side * hy * 0.6, DECK + 0.08), 0.034, 18)
    for _ in range(int(rng.integers(0, 3))):
        camera_pod(mb, (hx * rng.uniform(0.6, 0.9), rng.uniform(-0.8, 0.8) * hy, DECK + rng.uniform(0.05, 0.2)), rng)
