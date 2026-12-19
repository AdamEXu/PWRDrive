"""Robot carts. Drawn under a robot whose own floor is at z = 0, so the cart stands below that."""

import numpy as np

import details
from mesh import rot


def _caster(mb, x, y, radius, rng):
    with mb.at((x, y, 0), rot((0, 0, 1), rng.uniform(-np.pi, np.pi))):
        mb.cylinder("rubber", (0.02, -0.016, radius), (0.02, 0.016, radius), radius, 18)
        mb.cylinder("steel", (0.02, -0.018, radius), (0.02, 0.018, radius), radius * 0.45, 12)
        for s in (-1, 1):
            mb.beam("steel", (0.02, s * 0.022, radius), (0, s * 0.022, 2 * radius + 0.01), 0.004, 0.03)
        mb.cylinder("steel", (0, 0, 2 * radius + 0.004), (0, 0, 2 * radius + 0.02), 0.035, 12)


def _load(mb, hx, hy, floor, room, rng):
    """Tool boxes, bins, batteries and rags on a shelf."""
    for _ in range(int(rng.integers(1, 6))):
        size = np.array((rng.uniform(0.15, 0.4), rng.uniform(0.15, 0.35), min(room * 0.85, rng.uniform(0.1, 0.3))))
        x = rng.uniform(-1, 1) * max(0.01, hx - size[0] / 2)
        y = rng.uniform(-1, 1) * max(0.01, hy - size[1] / 2)
        key = ("black", "cable", "bin_a", "bin_b", "battery", "yellow")[rng.integers(6)]
        mb.box(key, (x, y, floor + size[2] / 2), size)
        mb.box("black", (x, y, floor + size[2]), (size[0] * 1.04, size[1] * 1.04, 0.015))
        if rng.random() < 0.5:
            mb.box("steel", (x + size[0] / 2, y, floor + size[2] * 0.7), (0.008, 0.05, 0.03))


def _handle(mb, spec, hy, deck, rng, key):
    """Push bar behind the robot, clear of its bumpers."""
    hx = spec["cart"]["half"][0]
    top = max(deck + 0.2, rng.uniform(0.85, 1.1))
    x = -max(hx, spec["length"] / 2 + spec["bumper"]["depth"]) - 0.03
    for s in (-1, 1):
        mb.beam(key, (-hx + 0.05, s * hy * 0.85, deck - 0.03), (x, s * hy * 0.85, deck - 0.03), 0.03)
        mb.cylinder(key, (x, s * hy * 0.85, deck - 0.02), (x, s * hy * 0.85, top), 0.014, 12)
    mb.cylinder(key, (x, -hy * 0.85, top), (x, hy * 0.85, top), 0.014, 12)
    if rng.random() < 0.4:
        details.sponsor_panel(mb, (x - 0.01, 0, (deck + top) / 2), (-1, 0, 0), hy * 1.5, (top - deck) * 0.7, rng)


def build_cart(mb, spec, rng):
    """Cart of kind and height spec["cart"], its deck top at z = 0."""
    kind, height = spec["cart"]["kind"], spec["cart"]["height"]
    hx, hy = spec["cart"]["half"]
    frame = ("holes", "alu", "cart", "cart")[rng.integers(4)]
    radius = rng.uniform(0.035, 0.065)
    legs = [(sx * (hx - 0.05), sy * (hy - 0.05)) for sx in (-1, 1) for sy in (-1, 1)]
    with mb.at((0, 0, -height)):
        for x, y in legs:
            _caster(mb, x, y, radius, rng)
        low = 2 * radius + 0.035
        if kind == "dolly":
            for s in (-1, 1):
                mb.beam(frame, (-hx, s * (hy - 0.05), height - 0.02), (hx, s * (hy - 0.05), height - 0.02), 0.04)
                mb.beam(frame, (s * (hx - 0.05), -hy, height - 0.02), (s * (hx - 0.05), hy, height - 0.02), 0.04)
            for x, y in legs:
                mb.beam("steel", (x, y, low - 0.02), (x, y, height), 0.05)
            return
        if kind == "utility":
            for z in (low + 0.05, height - 0.04):
                mb.box("cart", (0, 0, z + 0.02), (2 * hx, 2 * hy, 0.03))
                for s in (-1, 1):
                    mb.box("cart", (0, s * hy, z + 0.02), (2 * hx, 0.02, 0.08 if z < height / 2 else 0.04))
                    mb.box("cart", (s * hx, 0, z + 0.02), (0.02, 2 * hy, 0.08 if z < height / 2 else 0.04))
            for x, y in legs:
                mb.beam("cart", (x, y, low), (x, y, height - 0.02), 0.05)
            _load(mb, hx * 0.9, hy * 0.9, low + 0.09, height - low - 0.15, rng)
            _handle(mb, spec, hy, height, rng, "cart")
            return
        mb.box(("wood", "cart", "black", "alu")[rng.integers(4)], (0, 0, height - 0.009), (2 * hx, 2 * hy, 0.018))
        for s in (-1, 1):
            mb.beam(frame, (-hx, s * (hy - 0.02), height - 0.04), (hx, s * (hy - 0.02), height - 0.04), 0.04)
            mb.beam(frame, (s * (hx - 0.02), -hy, height - 0.04), (s * (hx - 0.02), hy, height - 0.04), 0.04)
        for x, y in legs:
            mb.beam(frame, (x, y, low - 0.02), (x, y, height - 0.04), 0.04)
        if height > 0.42:
            mb.box(("wood", "cart", "black")[rng.integers(3)], (0, 0, low + 0.01), (2 * hx, 2 * hy, 0.015))
            _load(mb, hx * 0.9, hy * 0.9, low + 0.02, height - low - 0.1, rng)
        if kind == "frame":
            for s in (-1, 1):
                mb.beam(frame, (-hx + 0.05, s * (hy - 0.05), low), (hx - 0.05, s * (hy - 0.05), height - 0.06), 0.025)
                for x, y in legs[:2]:
                    details.gusset(mb, "alu", (s * x, s * (hy - 0.028), height - 0.08), (0, s, 0), 0.05)
        if rng.random() < 0.75:
            _handle(mb, spec, hy, height, rng, "alu" if frame != "cart" else "cart")
