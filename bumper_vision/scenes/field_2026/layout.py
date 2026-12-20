"""Floor plan of the 2026 field. Plain Python. Metres, WPILib blue origin; measured from the CAD.

Every size is for the blue half; the red half is the same turned half a turn about the field centre.
"""

import numpy as np

LENGTH, WIDTH = 16.541, 8.069
FUEL_RADIUS = 0.075
HUBS = {"blue": (4.6256, WIDTH / 2), "red": (LENGTH - 4.6256, WIDTH / 2)}
HUB_HALF, HUB_FACE = 0.597, 0.6005
HUB_TOP = 1.83
TOWERS = {"blue": (0.0, 3.745), "red": (LENGTH, WIDTH - 3.745)}
DEPOTS = {"blue": (0.35, 5.965), "red": (LENGTH - 0.35, WIDTH - 5.965)}
OUTPOSTS = {"blue": (0.0, 0.666), "red": (LENGTH, WIDTH - 0.666)}
# Driver stations are not evenly spread: the tower and the outpost stand between them.
STATIONS = {"blue": (2.205, 5.285, 7.115), "red": (WIDTH - 2.205, WIDTH - 5.285, WIDTH - 7.115)}

# Tags 1 to 32 of the 36h11 family: 6 x 6 cells from the top left, 1 is black. The black border is not included.
TAG_CELLS = (
    0x6d2e70164, 0x8f76feb44, 0xe6c6861d8, 0xbbeac2c28, 0xca32a4730, 0x5ef45a95f,
    0xd478b59f7, 0x4a80472bb, 0xb1df4a59b, 0x9e27680d3, 0x54cb96003, 0xa6b35ba3d,
    0x05e3d2d1d, 0x683db468d, 0x8a6d79db5, 0xe35501665, 0xcdc9223e9, 0x77b1ad829,
    0xa88e57381, 0x0ad6da47e, 0xd1a633e5e, 0x805a754ce, 0x14bcc7b06, 0xc6ec2acba,
    0x2864e5c4a, 0xf20418972, 0xa3285fce2, 0x4637085b4, 0xb96781f94, 0x91f3a2ad8,
    0xa43a9844b, 0xe19cfd43d,
)
TAG_SIDE = 0.1651

# x0, x1, y0, y1 on the blue half.
_SOLID = {
    "hub": (4.6256 - HUB_HALF, 4.6256 + HUB_HALF, WIDTH / 2 - HUB_HALF, WIDTH / 2 + HUB_HALF),
    "bump_low": (4.06, 5.19, 1.283, 3.44),
    "bump_high": (4.06, 5.19, 4.63, 6.786),
    "riser_low": (4.02, 5.23, 1.27, 1.59),
    "riser_high": (4.02, 5.23, 6.48, 6.80),
    "upright_low": (1.0, 1.13, 3.28, 3.36),
    "upright_high": (1.0, 1.13, 4.15, 4.23),
}
_CURBS = {
    "depot_front": (0.61, 0.70, 5.43, 6.50),
    "depot_low": (0.0, 0.69, 5.42, 5.50),
    "depot_high": (0.0, 0.69, 6.43, 6.51),
}
_DEPOT = {"depot": (0.0, 0.70, 5.42, 6.51)}
# Room below, structure above: the trench arms (from 0.565 m up) and the tower's rungs and braces (from 0.69 m up).
_LOW = {
    "trench_low": (4.5, 4.75, 0.0, 1.3),
    "trench_high": (4.5, 4.75, 6.77, WIDTH),
    "tower": (0.0, 1.15, 3.13, 4.36),
}


def _both(rects):
    out = []
    for x0, x1, y0, y1 in rects.values():
        blue = np.array([(x1, y1), (x0, y1), (x0, y0), (x1, y0)])
        out += [blue, np.array([LENGTH, WIDTH]) - blue]
    return out


def solid():
    return _both(_SOLID)


def tall():
    """What blocks a robot camera's view entirely: hubs, tower uprights and the blocks under the trench ends."""
    return _both({name: rect for name, rect in _SOLID.items() if not name.startswith("bump")})


def bumps():
    return _both({name: rect for name, rect in _SOLID.items() if name.startswith("bump")})


def curbs():
    return _both(_CURBS)


def depots():
    return _both(_DEPOT)


def low():
    return _both(_LOW)


def outside(points, poly):
    """How far each point lies outside a convex counter-clockwise polygon's edge lines; negative inside."""
    points = np.atleast_2d(points)
    edges = np.roll(poly, -1, 0) - poly
    normals = np.stack((edges[:, 1], -edges[:, 0]), 1) / np.linalg.norm(edges, axis=1)[:, None]
    return ((points[:, None] - poly[None]) * normals[None]).sum(2).max(1)
