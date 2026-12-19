"""Mechanisms that hang over the bumper and hide part of it.

Each takes the robot side facing local +X: `a` is the distance to the frame edge there, `b` half the width of
that side. spec.REACH limits how far past the bumper face it sticks out.
"""

import numpy as np

import details
from chassis import WIRES, motor, roller
from mesh import rot

Y = np.array((0.0, 1.0, 0.0))

def roller_intake(mb, a, b, depth, top, rng):
    """Deployed roller intake reaching over the front bumper, which it partly hides."""
    half = b * rng.uniform(0.55, 0.85)
    out = a + depth + rng.uniform(0.10, 0.2)
    top += rng.uniform(0.04, 0.09)
    path = [
        (a - 0.12, top),
        (out - 0.05, top),
        (out + 0.04, 0.12),
        (out - 0.02, 0.09),
        (out - 0.09, top - 0.05),
        (a - 0.12, top - 0.05),
    ]
    key = ("clear", "structure", "accent", "black")[rng.integers(4)]
    for side in (-1, 1):
        mb.plate(key, path, (0, side * half, 0), (1, 0, 0), (0, 0, 1), 0.007)
    count = int(rng.choice((0, 6, 9, 12)))
    roller(mb, (out - 0.005, -half, 0.12), (out - 0.005, half, 0.12), "wheel_a", 0.028 if count == 0 else 0.04, count)
    roller(mb, (a + 0.03, -half, top + 0.03), (a + 0.03, half, top + 0.03), "wheel_b", 0.025, count)
    mb.beam("structure", (a - 0.08, -half, top), (a - 0.08, half, top), 0.0254)
    motor(mb, (a - 0.05, half + 0.005, top), Y, 0.08)


def slapdown(mb, a, b, depth, top, rng):
    """Full-width roller intake folded down to the floor."""
    half = b * rng.uniform(0.6, 1.0)
    out = a + depth + rng.uniform(0.07, 0.13)
    hinge = np.array((a - 0.08, 0, top + rng.uniform(0.08, 0.16)))
    nose = np.array((out, 0, rng.uniform(0.08, 0.14)))
    knee = np.array((out - rng.uniform(0.0, 0.04), 0, top + rng.uniform(0.03, 0.1)))
    key = ("clear", "truss", "structure", "black")[rng.integers(4)]
    for side in (-1, 1):
        y = Y * side * half
        for p, q in ((hinge, knee), (knee, nose)):
            mb.beam(key, p + y, q + y, rng.uniform(0.03, 0.06), 0.008, (0, 1, 0))
        details.bolts(mb, [p + y * 1.005 + Y * side * 0.004 for p in (hinge, knee, nose)], Y * side)
        details.chain(mb, hinge + y - Y * side * 0.012, 0.02, knee + y - Y * side * 0.012, 0.02, Y)
    wheels = int(rng.choice((0, 0, 5, 8, 12)))
    key = ("wheel_a", "rubber", "black")[rng.integers(3)]
    for p, r in ((nose, rng.uniform(0.022, 0.045)), (knee, rng.uniform(0.02, 0.035)), ((hinge + knee) / 2, 0.02)):
        if p is nose or rng.random() < 0.75:
            roller(mb, p - Y * half, p + Y * half, key, r, wheels)
    for f in np.arange(int(rng.integers(0, 4))) / 4 + 0.15:
        y = Y * half * (2 * f - 1)
        mb.tube("black", [hinge + y, (hinge + knee) / 2 + y + (0, 0, 0.03), knee + y, nose + y + (0.02, 0, 0)], rng.uniform(0.008, 0.02), 8, 5)
    motor(mb, hinge + Y * (half + 0.01), Y, 0.07, 0.025)


def low_arm(mb, a, b, depth, top, rng):
    """Single arm lowered over the bumper with a small roller claw near the floor."""
    y = rng.uniform(-0.6, 0.6) * b
    base = np.array((a - 0.2, y, rng.uniform(0.3, 0.55)))
    wrist = np.array((a + depth + rng.uniform(0.02, 0.08), y + rng.normal(0, 0.05), rng.uniform(0.14, 0.3)))
    half = rng.uniform(0.06, 0.16)
    key = ("holes", "truss", "structure")[rng.integers(3)]
    for side in (-1, 1):
        mb.beam(key, base + Y * side * half * 0.5, wrist + Y * side * half * 0.5, 0.01 if key == "truss" else 0.025, 0.05)
    with mb.at(wrist, rot((0, 1, 0), rng.uniform(0.2, 1.3))):
        plate = [(-0.03, -0.05), (0.07, -0.06), (0.13, -0.02), (0.13, 0.03), (0.06, 0.07), (-0.03, 0.05)]
        for side in (-1, 1):
            mb.plate(("clear", "black", "accent", "structure")[rng.integers(4)], plate, Y * side * half, (1, 0, 0), (0, 0, 1), 0.006)
        for x, z in ((0.1, 0.0), (0.04, 0.04)):
            roller(mb, (x, -half, z), (x, half, z), "wheel_b", rng.uniform(0.022, 0.04), int(rng.integers(0, 5)))
        motor(mb, (0.0, half + 0.008, 0), Y, 0.07, 0.024)
    details.harness(mb, [base, (base + wrist) / 2 + (0, 0, 0.05), wrist], rng, 5)


def held_ball(mb, a, b, depth, top, rng):
    angle = rng.uniform(0.6, 1.4)
    where = (a + depth + 0.205 * np.cos(angle), rng.uniform(-0.4, 0.4) * b, top + 0.205 * np.sin(angle))
    mb.sphere("algae", where, 0.2, 28)
    for side in (-1, 1):
        mb.beam("structure", (a - 0.1, where[1] + side * 0.21, where[2] + 0.1), (where[0], where[1] + side * 0.21, where[2]), 0.0254)


def held_tube(mb, a, b, depth, top, rng):
    """Game piece tube resting on the intake, across or over the bumper."""
    c = np.array((a + depth * rng.uniform(0.4, 1.1), rng.uniform(-0.5, 0.5) * b, top + rng.uniform(0.0, 0.1)))
    tilt, turn = rng.normal(0, 0.35), rng.normal(np.pi / 2, 0.5)
    axis = np.array((np.cos(turn) * np.cos(tilt), np.sin(turn) * np.cos(tilt), np.sin(tilt))) * 0.15
    mb.cylinder("white", c - axis, c + axis, 0.057, 24)
    mb.cylinder("black", c - axis * 1.002, c + axis * 1.002, 0.05, 24)


def funnel(mb, a, b, depth, top, rng):
    """Sheet sloping out over the bumper from inside the robot."""
    half = b * rng.uniform(0.35, 0.8)
    inner = np.array((a - 0.12, 0, top + rng.uniform(0.18, 0.4)))
    outer = np.array((a + depth + rng.uniform(-0.03, 0.08), 0, top + rng.uniform(-0.03, 0.09)))
    key = ("clear", "smoke", "structure", "panel", "white")[rng.integers(5)]
    mb.beam(key, inner, outer, 0.004, 2 * half, up=Y)
    for side in (-1, 1):
        mb.beam("holes", inner + Y * side * half, outer + Y * side * half, 0.0254)
        mb.beam("structure", (a - 0.03, side * half, 0.11), (inner + outer) / 2 + Y * side * half, 0.0254)


def skirt(mb, a, b, depth, top, rng):
    """Panel standing outside the bumper on brackets that reach over it."""
    out = a + depth + 0.02
    low, high = rng.uniform(0.06, 0.15), top + rng.uniform(0.05, 0.25)
    wide, middle = b * rng.uniform(0.5, 1.2), rng.uniform(-0.35, 0.35) * b
    key = ("clear", "clear", "panel", "truss", "structure")[rng.integers(5)]
    if key in ("clear", "panel"):
        details.sponsor_panel(mb, (out, middle, (low + high) / 2), (1, 0, 0), wide, high - low, rng, key)
    else:
        outline = [(-wide / 2, low), (wide / 2, low), (wide / 2, high), (-wide / 2, high)]
        mb.plate(key, outline, (out, middle, 0), (0, 1, 0), (0, 0, 1), 0.005)
    for f in (-0.4, 0.4):
        mb.beam("holes", (a - 0.08, middle + f * wide, high - 0.03), (out, middle + f * wide, high - 0.03), 0.0254)


def cables(mb, a, b, depth, top, rng):
    """Loose wires, hose and straps hanging over the cloth."""
    face = a + depth
    for _ in range(int(rng.integers(2, 6))):
        y, end = rng.uniform(-0.8, 0.8) * b, rng.uniform(0.05, top - 0.02)
        path = [(a - 0.1, y, top + 0.02), (a + depth * 0.5, y + rng.normal(0, 0.03), top + 0.02), (face + 0.012, y + rng.normal(0, 0.04), top - 0.015), (face + 0.014, y + rng.normal(0, 0.05), end)]
        kind = rng.random()
        if kind < 0.35:
            details.harness(mb, path, rng, int(rng.integers(2, 6)), 0.004)
            mb.box("black", path[-1], (0.016, 0.026, 0.04))
        elif kind < 0.7:
            mb.tube("cable", path, rng.uniform(0.004, 0.011), 7, 5)
        else:
            width = rng.uniform(0.02, 0.05)
            key = ("cable", "yellow", WIRES[rng.integers(len(WIRES))])[rng.integers(3)]
            for p, q in zip(path[:-1], path[1:]):
                mb.beam(key, p, q, 0.003, width, (0, 1, 0))


def brackets(mb, a, b, depth, top, rng):
    """Mounting hooks and latches clamped over the top of the bumper."""
    key = ("alu", "black", "print", "steel", "white")[rng.integers(5)]
    width, drop = rng.uniform(0.02, 0.06), rng.uniform(0.02, 0.1)
    for f in np.linspace(-0.7, 0.7, int(rng.integers(2, 4))):
        y = f * b + rng.normal(0, 0.03)
        out = a + depth + 0.006
        mb.box(key, ((a - 0.03 + out) / 2, y, top + 0.005), (out - a + 0.03, width, 0.005))
        mb.box(key, (out, y, top - drop / 2 + 0.006), (0.005, width, drop))
        details.bolts(mb, [(out + 0.002, y, top - drop * 0.7)], (1, 0, 0))


def rails(mb, a, b, depth, top, rng):
    """Bars and a truss plate reaching out over one end, such as a climber or its hooks."""
    y = rng.choice((-1, 1)) * b * rng.uniform(0.2, 0.8)
    out = a + depth + rng.uniform(0.0, 0.05)
    for dy in (-0.05, 0.05):
        mb.beam(("holes", "truss", "structure")[rng.integers(3)], (a - 0.15, y + dy, top + rng.uniform(0.2, 0.45)), (out, y + dy, rng.uniform(0.07, top)), 0.0254, 0.05)
    mb.plate("accent", [(-0.07, -0.06), (0.07, -0.06), (0.07, 0.07), (-0.02, 0.1), (-0.07, 0.05)], (out + 0.005, y, top - 0.02), (0, 1, 0), (0, 0, 1), 0.006)
    shaft_z = top + 0.1
    details.shaft(mb, (a + 0.02, y - 0.16, shaft_z), (a + 0.02, y + 0.16, shaft_z), rng)


def cover_bumper(mb, spec, rng):
    half = (spec["length"] / 2, spec["width"] / 2)
    b = spec["bumper"]
    for name, side in spec["covers"]:
        with mb.at(rotation=rot((0, 0, 1), side * np.pi / 2)):
            globals()[name](mb, half[side % 2], half[1 - side % 2], b["depth"], b["top"], rng)
