"""The official sizes of the 2026 field, each with where it is written down.

DWG   2026 field dimension drawings, FE-2026 (welded), sheet
HUB   GE-26300 hub drawing, sheet 4
MAN   game manual TU22, section
ACC   field acceptance checklist, welded
CAD   official field CAD, part

`scripts/gen_field_from_cad.py` builds the field file from them where the converted CAD meshes do
not show a part on its own, and `tests/test_real_field.py` measures the compiled model against them.
Blue side, from the inner corner of the blue wall and the scoring table. Red is the same turned by
180 degrees, but for the trenches: both fixed arms are on the scoring table's side, low y, and both
hinged arms on the audience's side, high y (MAN 5.6, field manual 3.7 and 3.8, `TRENCH_TAGS`).
"""

from __future__ import annotations

from typing import NamedTuple

IN = 0.0254


class Size(NamedTuple):
    inches: float
    source: str

    @property
    def m(self) -> float:
        return self.inches * IN


def _cad(metres: float, part: str) -> Size:
    return Size(metres / IN, f"CAD {part}")


LENGTH = Size(651.22, "DWG 3")
WIDTH = Size(317.69, "DWG 3")
WALL_TOP = Size(78.25, "DWG 3")
ZONE = Size(158.6, "MAN 5.3, the starting line included")
START_LINE = Size(2.0, "MAN 5.3, width of the tape")

HUB_X = Size(182.11, "DWG 4, middle of the hub to the alliance wall")
HUB_SIDE = Size(47.0, "MAN 5.4")
HUB_BODY_TOP = _cad(1.273, "GE-26300 side panels")
HUB_RIM = Size(72.0, "MAN 5.4, front edge of the opening")
HUB_OPENING = Size(41.7, "MAN 5.4, hexagon, flat to flat")
NET_TOP = Size(120.36, "HUB")
NET_WIDTH = Size(58.41, "HUB")
NET_BEHIND = Size(10.26, "HUB, behind the face to the neutral zone")
NET_BOTTOM = _cad(1.636, "GE-26300 net, bottom bar")
NET_FRONT_X = _cad(4.812, "GE-26300 net, side panels")
NET_POLE = ((4.626, 1.317), (5.490, 3.042))  # m, x and z of the slanted poles, CAD GE-26300
EXIT_SILL = Size(30.13, "HUB")
EXIT_LANES = (_cad(0.13, "GE-26300 lane walls"), _cad(0.40, "GE-26300 lane walls"))
EXIT_TURN_DEG = 43.0  # CAD GE-26300, plates that turn the outer lanes away from the middle

TRENCH_OPENING = Size(50.34, "DWG 4")
TRENCH_CLEAR = Size(22.25, "DWG 4, carpet to the arm")
TRENCH_TOP = Size(40.25, "MAN 5.6, with the tag's mount")
TRENCH_DEPTH = Size(47.0, "MAN 5.6, of the base")
ARM_TOP = _cad(0.667, "GE-26200 arm")
FIXED_ARM = _cad(0.153, "GE-26200 fixed arm, depth")
HINGED_ARM = _cad(0.101, "GE-26200 hinged arm, depth")
FORK_FROM_BASE = _cad(0.185, "GE-26200 fork of the hinged arm, reach over the opening")
FORK_OVER_BASE = _cad(0.280, "GE-26200 fork of the hinged arm, reach over the base")
FORK_DEPTH = _cad(0.355, "GE-26200 fork of the hinged arm, outside")
FORK_TUBE = _cad(0.076, "GE-26200 fork of the hinged arm, a side tube")
# The AprilTags on each arm, by the CAD parts they are fixed to: GE-26202 and GE-26201.
TRENCH_TAGS = {"fixed": (6, 7, 17, 28), "hinged": (1, 12, 22, 23)}
TAG_MOUNT = (_cad(0.075, "GE-26200 tag mount, depth"), _cad(0.292, "GE-26200 tag mount, width"))
TAG_MOUNT_Y = (_cad(0.644, "GE-26200 low side"), _cad(7.425, "GE-26200 high side"))
SKIRT_FOOT = _cad(0.200, "GE-26200 base, top of its upright face")
SKIRT_TOP = _cad(0.500, "GE-26200 base, where its slopes meet the riser")
RISER = _cad(0.153, "GE-26200 riser, depth")
HINGE_TOP = _cad(0.743, "GE-26200 riser of the hinged arm")

TOWER_BELOW_MIDDLE = Size(11.38, "DWG 4")
UPRIGHT_X = Size(40.0, "MAN 5.8, wall to the uprights")
UPRIGHT_GAP = Size(32.25, "MAN 5.8")
UPRIGHT = (Size(3.5, "MAN 5.8"), Size(1.5, "MAN 5.8"))
UPRIGHT_TOP = Size(72.1, "MAN 5.8")
RUNGS = (Size(27.0, "MAN 5.8"), Size(45.0, "MAN 5.8"), Size(63.0, "MAN 5.8"))
RUNG = Size(1.66, "MAN 5.8, outside diameter")
RUNG_LENGTH = Size(47.0, "MAN 5.8, 5.875 past each upright")
TOWER_PLATE = (Size(45.18, "MAN 5.8"), Size(39.0, "MAN 5.8"))
TOWER_PLATE_TOP = _cad(0.005, "GE-26501, the manual allows 0.3 in")
TOWER_TUBE_Z = (_cad(0.892, "GE-26510"), _cad(0.937, "GE-26510"))
TOWER_TUBE = _cad(0.044, "GE-26510")

DEPOT = (Size(27.0, "MAN 5.7"), Size(42.0, "MAN 5.7"))
DEPOT_BAR = Size(3.0, "MAN 5.7")
DEPOT_BAR_TOP = Size(1.125, "MAN 5.7, on its hook fastener")

OUTPOST_Y = Size(26.22, "DWG 4")
CHUTE = (Size(31.8, "MAN 5.9"), Size(7.0, "MAN 5.9"))
CHUTE_BOTTOM = Size(28.1, "MAN 5.9")
FLOOR_OPENING = (Size(32.0, "MAN 5.9"), Size(7.0, "MAN 5.9"))
FLOOR_OPENING_BOTTOM = Size(1.88, "MAN 5.9")
DIVIDER = Size(1.66, "CAD GE-26001-04, a pipe in the middle of the floor opening")
DIVIDER_X = _cad(-0.027, "GE-26001-04")
