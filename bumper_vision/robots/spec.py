"""Random robot descriptions. Plain Python, so specs can be sampled and checked outside Blender."""

import math
import random

IN = 0.0254

SUPERSTRUCTURES = (
    "elevator_claw",
    "braced_elevator",
    "single_arm",
    "double_arm",
    "hooded_shooter",
    "turret_hopper",
    "low_box",
    "telescope_arm",
    "ramp_bot",
    "climber_tower",
    "clear_hopper",
    "tilting_shooter",
)

# Cover colour as linear light: (median of the main channel, its log spread, lowest, highest), then the share of
# the two other channels as (median, log spread). Fitted so that bumpers match SFR training frames once rendered
# and put through render/camera.py, which roughly halve the light and add haze. Refit with robots/colour.py.
RED_CLOTH = ((0.45, 0.20, 0.20, 0.75), (0.030, 0.35), (0.020, 0.45))
BLUE_CLOTH = ((0.120, 0.70, 0.04, 0.75), (0.004, 0.8), (0.19, 0.35))

FONTS = (
    "block",
    "block",
    "block",
    "block",
    "AlfaSlabOne-Regular",
    "Anton-Regular",
    "ArchivoBlack-Regular",
    "Barlow-Bold",
    "BarlowCondensed-Bold",
    "BebasNeue-Regular",
    "BlackOpsOne-Regular",
    "ComicNeue-Bold",
    "CourierPrime-Bold",
    "FiraSans-ExtraBold",
    "Graduate-Regular",
    "Poppins-Bold",
    "Poppins-ExtraBoldItalic",
    "RussoOne-Regular",
    "SairaStencilOne-Regular",
    "SecularOne-Regular",
    "SquadaOne-Regular",
    "TitilliumWeb-Black",
)

# Teams legible in our own footage; synthetic robots must not reuse them.
REAL_TEAMS_IN_FOOTAGE = {4765, 7667, 8840, 4973, 4159, 8793, 417, 9986, 9121, 10281, 199, 682, 254}

# What hangs over a bumper, with how often. Drawn by covering.py.
COVERS = (
    ("roller_intake", 0.20),
    ("slapdown", 0.22),
    ("low_arm", 0.14),
    ("held_ball", 0.05),
    ("held_tube", 0.06),
    ("funnel", 0.10),
    ("skirt", 0.10),
    ("cables", 0.16),
    ("brackets", 0.12),
    ("rails", 0.10),
)

# How far each may stick out past the bumper face, in metres.
REACH = {
    "roller_intake": 0.22,
    "slapdown": 0.22,
    "low_arm": 0.22,
    "held_ball": 0.37,
    "held_tube": 0.08,
    "funnel": 0.10,
    "skirt": 0.04,
    "cables": 0.03,
    "brackets": 0.01,
    "rails": 0.06,
}
FRONT_ONLY = ("roller_intake", "slapdown", "low_arm", "held_ball", "held_tube")
CART_HEIGHT = {"platform": (0.30, 0.75), "frame": (0.45, 0.85), "utility": (0.60, 0.90), "dolly": (0.15, 0.24)}

BUMPER_LAYOUTS = (
    ("continuous", 0.30),
    ("four_piece", 0.18),
    ("two_halves", 0.20),
    ("front_gap", 0.32),
)


def _weighted(rng, pairs):
    return rng.choices([p[0] for p in pairs], [p[1] for p in pairs])[0]


def _team_number(rng):
    while True:
        digits = rng.choices((1, 2, 3, 4, 5), (1, 3, 12, 68, 16))[0]
        number = rng.randint(10 ** (digits - 1), 11999 if digits == 5 else 10**digits - 1)
        if number not in REAL_TEAMS_IN_FOOTAGE:
            return str(number)


def _shade(rng, alliance):
    """sRGB cover colour."""
    (main, spread, low, high), *others = RED_CLOTH if alliance == "red" else BLUE_CLOTH
    main = min(high, max(low, main * math.exp(rng.gauss(0, spread))))
    first, second = (main * min(0.5, share * math.exp(rng.gauss(0, s))) for share, s in others)
    colour = (main, first, second) if alliance == "red" else (first, second, main)
    return tuple(12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055 for c in colour)


def _frame_size(rng):
    while True:
        length = rng.uniform(24, 33)
        width = length if rng.random() < 0.4 else rng.uniform(24, 33)
        if 2 * (length + width) <= 120:
            return length * IN, width * IN


def _bumper(rng, alliance, width):
    layout = _weighted(rng, BUMPER_LAYOUTS)
    bottom = rng.uniform(1.4, 2.5) * IN
    top = max(rng.uniform(5.8, 6.9) * IN, bottom + 4.5 * IN)
    corner_protection = rng.uniform(5.2, 8.0) * IN
    boxy = rng.random() < 0.55
    return {
        "layout": layout,
        "bottom": bottom,
        "top": top,
        "depth": rng.uniform(3.0, 3.9) * IN,
        "corner_radius": rng.uniform(0.010, 0.028) if boxy else rng.uniform(0.03, 0.075),
        "edge_radius": rng.uniform(0.008, 0.024),
        "gap": rng.uniform(0.35, 1.2) * IN,
        "front_gap": max(0.2, width - 2 * corner_protection),
        "lumps": rng.uniform(0.0015, 0.003) if rng.random() < 0.2 else rng.uniform(0.0003, 0.0013),
        "noodle_groove": rng.uniform(0.0, 0.0025),
        "dents": rng.choice((0, 0, 1, 2, 3)),
        "shade": _shade(rng, alliance),
        "cloth": rng.choice(("cordura", "cordura", "nylon", "canvas")),
        "wear": rng.random() ** 1.5,
        "wrinkle": rng.uniform(0.25, 1.0),
        "patches": rng.choice((0, 0, 0, 1, 2)),
    }


def _number(rng):
    return {
        "text": _team_number(rng),
        "font": rng.choice(FONTS),
        "height": rng.uniform(3.75, 4.6) * IN,
        "stretch": rng.uniform(0.85, 1.2),
        "spacing": rng.uniform(1.0, 1.18),
        "align": rng.choice(("centre", "centre", "centre", "left", "right")),
        "sides": 4 if rng.random() < 0.7 else 3,
        "drop": rng.uniform(-0.006, 0.006),
        "tilt": rng.gauss(0, 0.012),
        "white": rng.uniform(0.78, 0.93),
        "peel": rng.uniform(0.3, 1.0) if rng.random() < 0.15 else 0.0,
    }


def _covers(rng):
    """(name, side) pairs; sides are 0 front, 1 left, 2 back, 3 right. Deep ones only go on the front."""
    chosen = []
    for _ in range(rng.choices((0, 1, 2, 3), (40, 33, 19, 8))[0]):
        name = _weighted(rng, COVERS)
        side = 0 if name in FRONT_ONLY else rng.randrange(4)
        if side not in [s for _, s in chosen]:
            chosen.append((name, side))
    return chosen


def footprint(spec):
    """Distances from the origin that a robot or its cart takes up: (front, back, half width)."""
    hx, hy = spec["length"] / 2, spec["width"] / 2
    if spec["cart"]:
        cx, cy = spec["cart"]["half"]
        hx, hy = hx + spec["bumper"]["depth"], hy + spec["bumper"]["depth"]
        return max(hx, cx + 0.06), max(hx, cx + 0.06), max(hy, cy + 0.06)
    depth = spec["bumper"]["depth"] if spec["bumpers_on"] else 0.0
    past = [0.0] * 4
    for name, side in spec["covers"]:
        past[side] = REACH[name]
    return hx + depth + past[0], hx + depth + past[2], hy + depth + max(past[1], past[3])


def _cart(rng, length, width):
    kind = _weighted(rng, (("platform", 0.35), ("frame", 0.25), ("utility", 0.2), ("dolly", 0.2)))
    low, high = CART_HEIGHT[kind]
    half = tuple(size / 2 * rng.uniform(0.85, 1.12) for size in (length, width))
    return {"kind": kind, "height": rng.uniform(low, high), "half": half}


def sample_spec(seed, alliance=None, superstructure=None, cart=False, bumpers_on=True):
    """`cart` puts the robot on a cart, stowed. Without bumpers there is nothing to label."""
    rng = random.Random(seed)
    alliance = alliance or rng.choice(("red", "blue"))
    length, width = _frame_size(rng)
    superstructure = superstructure or rng.choice(SUPERSTRUCTURES)
    covers = [] if cart or not bumpers_on else _covers(rng)
    return {
        "seed": seed,
        "alliance": alliance,
        "length": length,
        "width": width,
        "superstructure": superstructure,
        "bumper": _bumper(rng, alliance, width),
        "number": _number(rng),
        "leds": rng.random() < 0.4,
        "game_piece": rng.random() < 0.3 and not cart,
        "covers": covers,
        # True when something sticks out past the front bumper.
        "intake": any(name in FRONT_ONLY for name, _ in covers),
        "cart": _cart(rng, length, width) if cart else None,
        "bumpers_on": bumpers_on,
    }


# Fabrics beyond the ones in our own footage: linear colour ranges, then roughness, sheen, weave and specular level.
NEW_RED = (
    ((0.55, 0.80), (0.015, 0.04), (0.015, 0.04)),
    ((0.14, 0.26), (0.006, 0.014), (0.010, 0.030)),
    ((0.50, 0.72), (0.05, 0.10), (0.012, 0.03)),
    ((0.40, 0.60), (0.06, 0.12), (0.06, 0.11)),
    ((0.35, 0.55), (0.008, 0.02), (0.035, 0.08)),
)
NEW_BLUE = (
    ((0.010, 0.03), (0.05, 0.10), (0.35, 0.60)),
    ((0.004, 0.012), (0.008, 0.02), (0.035, 0.08)),
    ((0.02, 0.06), (0.14, 0.24), (0.45, 0.70)),
    ((0.03, 0.06), (0.03, 0.06), (0.25, 0.45)),
    ((0.006, 0.02), (0.10, 0.18), (0.30, 0.45)),
    ((0.06, 0.12), (0.10, 0.17), (0.30, 0.45)),
)
FINISHES = {
    "vinyl": (0.30, 0.0, 0.015, 0.45),
    "satin": (0.42, 0.10, 0.03, 0.25),
    "ripstop": (0.55, 0.03, 0.22, 0.12),
    "fleece": (0.98, 0.55, 0.20, 0.02),
    "duck": (0.90, 0.15, 0.24, 0.04),
}
EDGES = (("plain", 0.60), ("black_edge", 0.18), ("white_edge_black", 0.12), ("white_edge_cloth", 0.10))


def broaden(spec):
    """Give a spec a fabric, wear and number style from a wider range than sample_spec() draws."""
    rng = random.Random(f"broad {spec['seed']}")
    bumper, number = spec["bumper"], spec["number"]
    if rng.random() < 0.5:
        ranges = rng.choice(NEW_RED if spec["alliance"] == "red" else NEW_BLUE)
        colour = [rng.uniform(*limits) for limits in ranges]
        bumper["shade"] = tuple(1.055 * c ** (1 / 2.4) - 0.055 if c > 0.0031308 else 12.92 * c for c in colour)
    if rng.random() < 0.5:
        bumper["cloth"] = rng.choice(list(FINISHES))
    if rng.random() < 0.35:
        bumper["wear"] = rng.uniform(0.6, 1.4)
    if rng.random() < 0.35:
        bumper["wrinkle"] = rng.uniform(0.9, 2.0)
        bumper["lumps"] = rng.uniform(0.0010, 0.0032)
    number["edge"] = _weighted(rng, EDGES)
    number["edge_width"] = rng.uniform(0.003, 0.0055)
    if rng.random() < 0.2:
        number["white"] = rng.uniform(0.5, 0.78)
    return spec
