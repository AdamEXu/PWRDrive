"""MJCF scene assembly from config + field data file (DESIGN §3.3, §3.4, §3.6).

Builds a MuJoCo MjModel: plane carpet, static field colliders, N robot floating
bodies (bumper-zone collision box + mass/MOI from config), and the fixed fuel body
pool (build step 2). Solver options are pinned from config exactly (DESIGN §3.1).

Purity: imports only mujoco / numpy / stdlib / config. No renderer, no GL.
"""

from __future__ import annotations

import functools
import math
import tomllib
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np

from pwrdrive.config.models import Alliance, Config, Lighting, MechanismConfig, OurIntakeConfig
from pwrdrive.core.bump_shape import bump_shape
from pwrdrive.core.field_plan import trench_legs

if TYPE_CHECKING:
    # Type-only import: the plain-data VisualAssets bundle is prepared OUTSIDE core
    # (pwrdrive.assets.scene) and handed to build_mjcf as data — core never imports the
    # asset/render layers at runtime, keeping the dependency arrow pointing inward and
    # the headless-purity contract intact (no GL, no renderer here).
    from pwrdrive.assets.scene import CameraMountData, VisualAssets, VisualMesh

# Visual bumper colors (DESIGN §3.4 / dashboard parity): red 0xdd1111 / blue 0x1111dd.
_RED_RGBA = "0.867 0.067 0.067 1"
_BLUE_RGBA = "0.067 0.067 0.867 1"
_FIELD_RGBA = "0.55 0.55 0.58 1"
_HUB_RGBA = "0.75 0.65 0.2 1"
_NET_RGBA = "0.75 0.65 0.15 0.25"
_BUMP_RGBA = "0.85 0.45 0.15 1"
_TRENCH_RGBA = "0.4 0.42 0.45 0.9"
_CARPET_RGBA = "0.2 0.22 0.25 1"
_FUEL_RGBA = "0.95 0.82 0.15 1"

# Bumper material RGB tuples (dashboard parity), for the visual mesh materials.
_RED_RGB = "0.867 0.067 0.067 1"
_BLUE_RGB = "0.067 0.067 0.867 1"

# An AprilTag is matte paper. Emission is self-luminance, so an emissive tag cannot be
# shadowed, dimmed or reddened — precisely the variable a real detector has to survive,
# and the one this simulator existed to rehearse. 0.55 was propping the tags up against a
# camera-attached headlight; with fixed overhead lights there is nothing left to prop up.
#
# Measured cost of dropping it (scripts/perception/lighting_ab.py tags, tag 20 head-on):
# the detection envelope is 1.5-6.0 m either way — the 6.5 m cliff is angular resolution,
# the tag subtending ~12 px — and corner reprojection error is identical to 0.01 px. What
# changes is decision margin, which halves (120 -> 59 at 2 m, 42 -> 20 at 6 m): the
# detector keeps the same reach with realistic headroom instead of a 2x synthetic cushion.
#
# The tag now reads DIMMER than a real one would (white modules ~99/255 against a p99
# frame level of ~194), because MuJoCo has no global illumination: a vertical surface
# under downward fixtures is lit by grazing light plus the flat `ambient` term, with no
# bounce off the venue's walls. That errs pessimistic on tag detection, which is the safe
# direction for sim2real.
_TAG_EMISSION = 0.0

def cad_material_name(rgba: tuple[float, float, float, float]) -> str:
    """MJCF material name for a CAD base color — keyed by the color so it is shared."""
    r, g, b, a = (int(round(min(1.0, max(0.0, c)) * 255)) for c in rgba)
    return f"mat_cad_{r:02x}{g:02x}{b:02x}{a:02x}"


# --- Field-mesh materials (M6 visual readability) ------------------------------------
# The meshed field was one flat light grey over every group (hub/bump/trench/carpet all
# indistinguishable, grey-on-grey on a light carpet — a regression vs the readable
# primitive view). Instead each structural group gets a distinct material matching the
# primitive view's color language, so the top-down reads at a glance while the perspective
# feeds still look like the real field. Visual-only; zero physics impact.
_FIELD_STRUCT_RGBA = "0.50 0.52 0.56 1"  # perimeter / towers / generic structure (quiet)
# HUB mesh: a MUTED structural gold (was a garish all-over bright gold "0.90 0.78 0.25"
# that read badly up close in the feeds). This quieter, less-saturated bronze-gold keeps
# the hub as an unmistakable top-down landmark (still clearly the gold goal) without the
# shouty up-close tint. (The hub is a single CAD mesh group, so the tint is uniform; a
# per-face opening/top accent would need the mesh split, which is out of scope here.)
_HUB_MESH_RGBA = "0.72 0.60 0.30 1"  # HUB: muted bronze-gold landmark
_TRENCH_MESH_RGBA = "0.46 0.49 0.54 1"  # TRENCH: visible structure, muted (not shouting)
_DEPOT_MESH_RGBA = "0.80 0.70 0.22 1"  # DEPOT curbs: gold outline (staging tray)
# BUMP HDPE ramps are alliance-tinted orange (the real HDPE is orange); tint slightly
# warm-red on the red side / warm on the blue side so a driver reads which BUMP is which.
_BUMP_BLUE_RGBA = "0.88 0.52 0.16 1"  # blue-side BUMP (warm orange)
_BUMP_RED_RGBA = "0.90 0.42 0.14 1"  # red-side BUMP (deeper orange-red)
# The field carpet MESH is dropped from rendering (it z-fights the carpet collision plane
# at z~=0 and renders as a broken black/grey triangle patchwork in the feeds); the dark
# carpet plane is the floor. Tape/line MESHES are lifted a hair above the carpet and get
# bright matte materials so the zone / center / starting lines read as 2 in tape.
_TAPE_LIFT_Z = 0.004  # m: raise tape line meshes above the carpet plane to stop z-fight
_TAPE_WHITE_RGBA = "0.92 0.93 0.95 1"
_TAPE_RED_RGBA = "0.85 0.16 0.16 1"
_TAPE_BLUE_RGBA = "0.18 0.30 0.85 1"
_TAPE_BLACK_RGBA = "0.10 0.11 0.13 1"

# Joint articulation targets (DESIGN §3.4). The visual rig joints are position-driven
# from core mechanism state each tick (turret yaw-tracks the own hub while hopper>0;
# intake wrist mirrors deployed/stowed). Names of the two driven joints:
TURRET_JOINT = "turret"
WRIST_JOINT = "index_wrist"

# Robot visual-mesh yaw alignment (orientation-coherence fix). The sim's forward is local
# +X — the intake capture volume (intake.py, capture_center x=+0.58), the heading nose
# marker, and W-forward at yaw 0 all agree on +X. The CAD/GLB robot frame, however, has
# its over-bumper front intake on local -Y (glb_inventory.md: IndexWristRControl at
# y = -0.416). The mesh root is therefore rotated +90 deg about Z so the mesh's -Y intake
# face aligns with the robot's +X forward: R_z(+90) maps (0,-1,0) -> (+1,0,0). Camera
# mounts are config extrinsics in the SIM frame (render/cameras.reconciled_mounts), so
# they hang off a separate UNROTATED camroot body — never the rotated mesh root.
# sim._update_visual_joints compensates the turret hinge by the same yaw (MESH_YAW).
MESH_YAW = math.pi / 2.0  # rad about +Z applied to the robot mesh root
_MESH_YAW_QUAT = f"{math.cos(MESH_YAW / 2):.9f} 0 0 {math.sin(MESH_YAW / 2):.9f}"
# Intake wrist rig joint, in the encoder's own coordinate: q = -2*pi*u rad, u in
# rotations on the unwrapped absolute-encoder axis (docs/mechanism_parameters.md §1.1,
# validated three ways: the 0.338 rot span against the 128.3 deg rig limit, CAD direction,
# and the three March hold plateaus).
#
# The two constants below used to be hand-picked at -2.0 (called DEPLOYED) and -0.05
# (called STOWED), which is BACKWARDS: sweeping the compiled rig puts the wrist geom at
# z = 0.080 m at q = 0 and z = 0.508 m at q = -2.0, i.e. q = 0 is the arm down and out.
# The articulation had been raising the wrist to intake and dropping it to stow.
def wrist_qpos(u: float) -> float:
    return -2.0 * math.pi * u


_MC = MechanismConfig()
WRIST_DEPLOYED = wrist_qpos(_MC.wrist_u_bottom)  # -0.0314 rad, resting on the hard stop
WRIST_IDLE = wrist_qpos(_MC.wrist_u_mid)  # -0.6283 rad, the MID setpoint it idles at
WRIST_STOWED = wrist_qpos(_MC.wrist_u_top)  # -2.1237 rad, onto the rear stop

# --- Intake collider (docs/intake_damage_and_trench.md §2.1a) -------------------------
# ONE capsule per robot, lying along the wrist hinge axis at the far end of the arm: the
# ROLLER BAR, which is the only part of the mechanism that reaches past the bumper and
# therefore the only part that hits anything. Dimensions come from the `index_wrist` CAD
# group's joint-local bbox (0.674 m along the hinge, 0.259 x 0.436 m swept cross-section):
# radius = half the cross-section thickness, centred a radius in from the arm's far face,
# so the capsule's reach reproduces the measured mesh envelope to within 1 mm at BOTTOM
# (x 0.636 vs 0.634, z -0.011..0.247 in the robot frame) instead of over-reaching it by the
# 76 mm a corner of the full CAD bbox adds at MIDDLE.
#
# The shape is not decoration. The design doc's OBB wedges: two frictionless boxes meeting
# corner-first pick a tilted separating axis, and a 671 N duel through a 30-degree normal
# flips a 57 kg robot (measured: up_z -0.002 in the step-7 single-ball wedge scenario, i.e.
# on its side). A capsule has no corners, so the contact normal against a wall or another
# robot's box always runs from that surface to the capsule axis — horizontal whenever the
# roller is at the same height, which it is. Same scenario with the capsule: up_z 0.998.
# The arm between hinge and roller is NOT modelled; it sits inside the bumper footprint for
# most of the sweep and behind the roller for the rest.
#
# The numbers are transcribed from `assets/build/robot/manifest.json` rather than read
# from it: the collider must exist on the primitive path too, where no VisualAssets bundle
# (and possibly no built manifest) is present.
INTAKE_RADIUS = 0.129244  # m, half the CAD cross-section thickness
INTAKE_TOP = 0.6  # m, no structure that begins higher is in the way of a raised intake
# m, a lowered intake's plates ride 0.058 up, though the capsule that stands for them does not
INTAKE_BOTTOM = 0.05
INTAKE_HALF_LEN = 0.337138 - INTAKE_RADIUS  # m, capsule cylinder half-length along the hinge
_INTAKE_CENTER = (0.260912, 0.093690, -0.270806)  # m, joint-local roller axis centre
# index_wrist `attachment_transform_zup` rotation/translation: joint frame -> mesh-root
# frame (CAD z-up, origin at the robot centre on the carpet). Pre-composed with the mesh
# root's own +90 deg yaw (MESH_YAW), since both are constant.
_INTAKE_M = (
    (0.0, -0.004118, -0.999992),
    (1.0, 0.0, 0.0),
    (0.0, -0.999992, 0.004118),
)
_INTAKE_T = (0.233869, -0.260294, 0.204286)  # R_z(MESH_YAW) @ attachment translation

# Collision bitmasks. Bit 0 is the ordinary world (carpet, FUEL, trench ceilings, robot
# boxes); bit 1 is the INTAKE layer, which only the geoms the intake is allowed to hit opt
# into — walls, HUB, TOWER, OUTPOST, trench LEGS, the BUMP and the robot boxes.
# The exclusions are deliberate and each is load-bearing (§2.1a): FUEL, because the intake
# collider sits exactly on top of intake.py's kinematic capture volume and a solid one
# would bat balls away before capture; the carpet, because the CAD roller bottoms 11 mm
# below z = 0 at BOTTOM and would jack the robot up on its own intake; and the trench
# ceilings, because a 29 mm rigid interference between carpet and slab is exactly the
# over-constrained squeeze MuJoCo resolves by squirting the body sideways (the trench is
# handled analytically instead, sim._check_trench_strike).
#
# The BUMP is deliberately NOT excluded: a deployed intake is meant to foul it, which is why
# the team raises to MIDDLE or TOP first (docs/bump_terrain.md §4.6).
MASK_WORLD = 1
MASK_INTAKE = 2
MASK_BOTH = MASK_WORLD | MASK_INTAKE

VISUAL_GROUP = 1

# --- Wheel colliders + bumper ground clearance (DESIGN §3.5) --------------------------
# The robot stands on four WHEEL colliders at the module track, not on the bumper box.
# That is the whole of the support polygon: a pitch or roll moment is resisted about
# +-module_offset (0.2921 m), the track a real swerve base stands on, and not about the
# +-0.4572 m bumper perimeter, which is 1.57x wider and puts traction-induced tip-over out
# of reach at any achievable acceleration. It is also what makes the per-module normal
# force a MEASURED quantity: `drivetrain._load_share` reads these four contacts, so load
# transfer reaches the friction circle instead of every module being handed m*g/4.
#
# The box is lifted BUMPER_CLEARANCE off the carpet so it cannot short-circuit that support
# polygon -- and it is also the robot's UNDERSIDE, which is what grounds out on the BUMP
# crest and what `drivetrain._load_share` weighs against the wheels. So it is the real
# chassis underside clearance, 60 mm on 4765's 2026 frame, 3.5 mm below the 63.5 mm BUMPER
# ZONE floor the bumper's own bottom edge sits at. DERIVED (frame CAD).
#
# Do not lower it for margin. On a 15 deg ramp a 20 mm underside grounds 75 mm past the toe,
# BEFORE the front wheels reach the ramp, so the frame lifts the robot off its own wheels at
# the foot of every bump (measured: beached 77 mm short of the toe, all four wheels reading
# full support, 80% of the weight on the box). 60 mm grounds 224 mm past the toe, by which
# point the pitch has carried the bumper edge clear. docs/bump_terrain.md 3.2.
#
# The box TOP stays at robot_height (the trench clearance the superstructure is checked
# against), so the box is shorter rather than higher; a 75 mm FUEL ball still cannot pass
# under it.
BUMPER_CLEARANCE = 0.06
# Vertical compliance of one wheel: tread + module + frame, the only path by which a
# suspension-free robot pitches at all. An ESTIMATE, in the same class as cg_height. The
# constraint timeconst is stated rather than a stiffness because that is MuJoCo's unit;
# what it buys is calibratable: it puts the robot's own bounce frequency at 11.9 Hz
# (1.77 mm of static sag under m*g, measured off the compiled model), and hard braking then
# pitches the nose down 0.19 deg where the MuJoCo default 0.02 gives 0.013. Load transfer
# itself does NOT depend on this number -- the braking front/rear split is 216.6/63.0 N at
# every value swept from 0.02 to 0.20 -- so softening it further buys visible attitude and
# nothing else, at the cost of sinking into the BUMP ramps.
WHEEL_SOLREF = 0.12
# Canonical module order FL, FR, RL, RR -- `drivetrain._r_m` and `dynamics.MODULE_SIGNS`.
# The wheel colliders must be index-aligned with it: the drivetrain attributes a measured
# contact normal to a module by geom name.
MODULE_SIGNS = ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0))


def frame_drag_mu(model: Any, carpet_mu: float, bump_mu: float) -> np.ndarray:
    """(ngeom,) Coulomb coefficient for the robot's UNDERSIDE sliding on each geom.

    The shell is condim=1, so MuJoCo contributes no tangential force anywhere and
    `drivetrain._add_belly_drag` is the whole friction model for a grounded frame. Carpet and
    HDPE differ by more than a factor of two (RobotParams.bump_drag_mu) and only the geom
    knows which it is.

    The WHEELS are deliberately NOT split this way; see docs/bump_terrain.md §4.7 for the
    measurement that rejected it.
    """
    mu = np.full(model.ngeom, carpet_mu)
    for g in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if name.startswith("bump_"):
            mu[g] = bump_mu
    return mu


@functools.lru_cache(maxsize=256)
def intake_collider_pose(
    u: float, box_hz: float
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """(pos, quat) of the intake collider in the robot BASE body frame at wrist angle `u`
    (rotations). The rotation is `R_z(MESH_YAW) @ T_attach @ R_x(q) @ R_y(90 deg)`; the last
    factor maps the capsule's own +Z axis onto the hinge axis (joint-local +X), and the
    translation adds the mesh root's -box_hz drop so the collider lands on the same carpet
    datum as the visual mesh it stands in for."""
    q = wrist_qpos(u)
    c, s = math.cos(q), math.sin(q)
    # R_x(q) columns, then M @ R_x(q). Written out because this runs per robot per tick.
    rx = ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))
    rot = tuple(
        tuple(sum(_INTAKE_M[r][k] * rx[k][col] for k in range(3)) for col in range(3))
        for r in range(3)
    )
    rot = tuple((-row[2], row[1], row[0]) for row in rot)  # @ R_y(+90 deg)
    local = tuple(sum(rx[r][k] * _INTAKE_CENTER[k] for k in range(3)) for r in range(3))
    pos = tuple(
        sum(_INTAKE_M[r][k] * local[k] for k in range(3)) + _INTAKE_T[r] - (box_hz if r == 2 else 0)
        for r in range(3)
    )
    return pos, _mat3_to_quat(rot)


def our_roller_pose(
    c: OurIntakeConfig, u: float, box_hz: float, x: float | None = None, z: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """(centre, axis) of our intake's roller in the robot's frame with the wrist at `u`. It is
    fixed to the arm that carries the intake collider. `x`, `z`: another point of the arm."""
    down = MechanismConfig().wrist_u_bottom
    p0, q0 = intake_collider_pose(down, box_hz)
    p1, q1 = intake_collider_pose(u, box_hz)
    r0, r1 = np.zeros(9), np.zeros(9)
    mujoco.mju_quat2Mat(r0, np.array(q0))
    mujoco.mju_quat2Mat(r1, np.array(q1))
    turn = r1.reshape(3, 3) @ r0.reshape(3, 3).T
    at = np.array((c.roller_x if x is None else x, 0.0, (c.roller_z if z is None else z) - box_hz))
    return np.array(p1) + turn @ (at - np.array(p0)), turn @ np.array((0.0, 1.0, 0.0))


# Out-of-play parking grid for fuel bodies (DESIGN §3.6 / fuel.py). Below the carpet
# plane so parked balls are hidden from every camera (the floor occludes them), well
# clear of the field. Contacts are disabled while parked, so the plane never "sees"
# them. Grid layout is a pure function of ball id -> stable parking pose.
PARK_Z = -5.0
PARK_X0 = 1.0
PARK_Y0 = -3.0
PARK_PITCH = 0.3
PARK_COLS = 24


def parking_pos(ball_id: int) -> tuple[float, float, float]:
    """Stable out-of-play parking slot for a ball id (same for the whole session)."""
    col = ball_id % PARK_COLS
    row = ball_id // PARK_COLS
    return (PARK_X0 + col * PARK_PITCH, PARK_Y0 - row * PARK_PITCH, PARK_Z)


@dataclass(frozen=True)
class FieldData:
    """Parsed field data file (assets/field/rebuilt_2026.toml). Pure data; the frame
    is WPILib blue-origin (x length, y width, z up)."""

    length: float
    width: float
    wall_height: float
    carpet_friction: tuple[float, float, float]
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def center(self) -> tuple[float, float]:
        return (self.length / 2.0, self.width / 2.0)

    def zones(self) -> dict[str, tuple[float, float, float, float]]:
        """Named axis-aligned zone rectangles [x_min, y_min, x_max, y_max]."""
        return {z["name"]: tuple(z["rect"]) for z in self.raw.get("zones", [])}

    def alliance_zone(self, alliance: str) -> tuple[float, float, float, float]:
        """The ALLIANCE ZONE rectangle [x_min, y_min, x_max, y_max] for `alliance`
        ("blue"/"red"), used by the G407 shot-legality check (DESIGN §3.6)."""
        return self.zones()[f"alliance_zone_{alliance}"]

    def hub(self, alliance: str) -> dict[str, Any]:
        """The HUB element dict for `alliance` ("blue"/"red")."""
        for h in self.raw.get("hubs", []):
            if h.get("alliance") == alliance:
                return h
        raise KeyError(f"no hub for alliance {alliance!r}")

    def hub_opening_center(self, alliance: str, opening_z: float) -> tuple[float, float, float]:
        """World-frame center of `alliance`'s HUB top opening at height `opening_z`
        (the LOS raycast target and the fuel-arrival reference point)."""
        h = self.hub(alliance)
        cx, cy = h["center"]
        return (float(cx), float(cy), float(opening_z))

    @property
    def opening_flats(self) -> float:
        """Half the hub opening's width between two sides of its hexagon, or 0 for a field file in
        which the opening is a circle and the hub a closed box."""
        return float(self.raw["hubs"][0].get("opening_flats", 0.0)) / 2.0

    def hub_exits(
        self, alliance: str, radius: float, inset: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Where a ball comes out of each of the four exits, (4, 3), and which way, (4, 2)."""
        h = self.hub(alliance)
        if "exits" in h:
            rows = np.array(h["exits"], float)
            return rows[:, :3], rows[:, 3:]
        cx, cy = h["center"]
        hx, hy, _ = h["half"]
        way = 1.0 if self.center[0] >= cx else -1.0
        # One ball further out than the face, so that none starts in a ball that lies there.
        x = cx + way * (hx + (inset + radius + 2.0 * radius))
        offsets = np.array([-0.85, -0.3, 0.3, 0.85]) * hy
        at = np.array([[x, cy + oy, radius + 0.002] for oy in offsets])
        return at, np.tile([way, 0.0], (4, 1))

    def chute(self, outpost: int, radius: float) -> tuple[np.ndarray, np.ndarray]:
        """Where the human player's balls come onto the field, (3,), and which way, (2,)."""
        o = self.raw["outposts"][outpost]
        if "chute" in o:
            row = np.array(o["chute"], float)
            return row[:3], row[3:]
        cx, cy = o["center"]
        hx, hy, _ = o["half"]
        d = np.array(self.center, float) - (cx, cy)
        d /= float(np.hypot(d[0], d[1]))
        at = [cx + d[0] * (hx + 3 * radius), cy + d[1] * (hy + 3 * radius), radius + 0.002]
        return np.array(at), d


def belly_drag_at_contact(config: Config) -> bool:
    given = config.robot_params.belly_drag_at_contact
    return "solids" in load_field(config.field_file).raw if given is None else given


def load_field(path: str | Path) -> FieldData:
    with Path(path).open("rb") as fh:
        raw = tomllib.load(fh)
    f = raw["field"]
    return FieldData(
        length=f["length"],
        width=f["width"],
        wall_height=f["wall_height"],
        carpet_friction=tuple(f["carpet_friction"]),
        raw=raw,
    )


def _quat_about_y(angle: float) -> str:
    """MuJoCo quaternion (w x y z) for a rotation of `angle` rad about the y axis."""
    return f"{math.cos(angle / 2):.9f} 0 {math.sin(angle / 2):.9f} 0"


def _add_box_geom(
    parent: ET.Element,
    name: str,
    center_xy: tuple[float, float],
    z: float,
    half: tuple[float, float, float],
    rgba: str,
    cost: float,
    quat: str | None = None,
    intake: bool = False,
) -> None:
    attrs = {
        "name": name,
        "type": "box",
        "pos": f"{center_xy[0]:.6f} {center_xy[1]:.6f} {z:.6f}",
        "size": f"{half[0]:.6f} {half[1]:.6f} {half[2]:.6f}",
        "rgba": rgba,
        "class": "field",
    }
    if intake:
        attrs["contype"] = str(MASK_BOTH)
        attrs["conaffinity"] = str(MASK_BOTH)
    if quat is not None:
        attrs["quat"] = quat
    g = ET.SubElement(parent, "geom", attrs)
    # cost weight for future pathfinding (DESIGN §3.3), carried on the geom as userdata.
    g.set("user", f"{cost:.4f}")


# Anti-tunneling wall pad. MuJoCo has no CCD and contact detection runs on the
# start-of-step pose, so a ball only gets caught once its center is within
# (half_thin + r_ball) of the wall midplane — a ball moving at v must satisfy
# half_thin >= v*dt - r_ball or it can free-fly past the midplane in one step and be
# ejected OUTWARD by the wrong-side contact (measured: escape at 49.4 m/s normal /
# 67.5 m/s at 45 deg with the old 0.05 m half walls; every escape crossed at ball-center
# height z~0.075, none went over the top). With dt=0.004 s, r_ball=0.075 m and a 150 m/s
# design speed (21x the 7.15 m/s max emergent gameplay ball speed — the shooter is
# abstracted and never gives a ball a physical velocity) that needs
# half_thin >= 150*0.004 - 0.075 = 0.525, rounded up to 0.55 (pad = 0.55 - 0.05 = 0.50).
# That bound guarantees DETECTION to 156 m/s; STOPPING is the real limiter above
# ~110 m/s — a deep-pen foam contact sheds only ~20 m/s per 4 ms step (measured), so the
# as-built containment envelope is ~110 m/s everywhere (15x the gameplay max, vs
# 49.4 m/s before the pad), then ballistic over-the-top exits (never through) up to
# ~165 m/s where true tunneling returns. The pad is added OUTWARD into dead space, so
# every inner face plane, geom name, top height — and thus gameplay, tag alignment, what any
# onboard camera can see (all mounts sit below the wall tops) — is bit-for-bit unchanged.
_WALL_TUNNEL_PAD = 0.50  # m, added outward to the thin axis of each perimeter wall


def _build_walls(world: ET.Element, fd: FieldData) -> None:
    """Perimeter walls. A wall entry may override the field-wide `wall_height` with its
    own `height` (the alliance walls are ~2.0 m — base + polycarb, manual p29 — while
    the guardrails stay 0.508 m).

    Each wall's thin collision axis is thickened outward by ``_WALL_TUNNEL_PAD`` (a
    build-time physics overlay, not persisted to the field toml); the center shifts out
    by exactly the pad so the inner face the game plays against does not move."""
    cx, cy = fd.length / 2.0, fd.width / 2.0
    for w in fd.raw.get("walls", []):
        hx, hy = w["half"]
        height = float(w.get("height", fd.wall_height))
        wx, wy = w["center"]
        if hx < hy:
            out = -1.0 if wx < cx else 1.0
            hx += _WALL_TUNNEL_PAD
            wx += out * _WALL_TUNNEL_PAD
        else:
            out = -1.0 if wy < cy else 1.0
            hy += _WALL_TUNNEL_PAD
            wy += out * _WALL_TUNNEL_PAD
        parts = [("", wy - hy, wy + hy, 0.0, height)]
        if "opening" in w:
            y0, y1, z0, z1 = w["opening"]
            near, far = ("_corner", "") if y0 < cy else ("", "_corner")
            parts = [
                (near, wy - hy, y0, 0.0, height), (far, y1, wy + hy, 0.0, height),
                ("_sill", y0, y1, 0.0, z0), ("_lintel", y0, y1, z1, height),
            ]  # fmt: skip
        for tag, y0, y1, z0, z1 in parts:
            _add_box_geom(
                world,
                w["name"] + tag,
                (wx, (y0 + y1) / 2.0),
                (z0 + z1) / 2.0,
                (hx, (y1 - y0) / 2.0, (z1 - z0) / 2.0),
                _FIELD_RGBA,
                w.get("cost", 1.0),
                intake=True,
            )


def _build_boxes(world: ET.Element, fd: FieldData, key: str, rgba: str) -> None:
    """Generic solid box elements (hubs, towers, outposts)."""
    for e in fd.raw.get(key, []):
        hx, hy, hz = e["half"]
        _add_box_geom(
            world,
            e["name"],
            tuple(e["center"]),
            hz,
            (hx, hy, hz),
            rgba,
            e.get("cost", 1.0),
            intake=True,
        )


def _build_solids(world: ET.Element, fd: FieldData) -> None:
    rgba = {"hub": _HUB_RGBA, "trench": _TRENCH_RGBA, "depot": _HUB_RGBA}
    for b in fd.raw["solids"]["boxes"]:
        name, (x, y, z), half = b["name"], b["at"], tuple(b["half"])
        about_y, about_z = (math.radians(a) / 2.0 for a in b.get("turn", (0.0, 0.0)))
        w, s = (math.cos(about_y), math.sin(about_y)) if about_y else (math.cos(about_z), 0.0)
        # A raised arm under a trench is `sim._check_trench_strike`'s, not a contact.
        over = name.endswith(("_ceiling", "_tag")) or z - half[2] > INTAKE_TOP
        _add_box_geom(
            world,
            name,
            (x, y),
            z,
            half,
            _NET_RGBA if "_net" in name else rgba.get(name.split("_")[0], _FIELD_RGBA),
            1.0,
            quat=f"{w:.9f} 0 {s:.9f} {math.sin(about_z):.9f}",
            intake=not over and z + half[2] > INTAKE_BOTTOM,
        )


def _build_bumps(world: ET.Element, fd: FieldData) -> None:
    """BUMP: two inclined plates along x, which end in the toe lip, and a flat crest cap."""
    for b in fd.raw.get("bumps", []):
        cx, cy = b["center"]
        shape = bump_shape(b)
        ang = math.radians(b["ramp_angle_deg"])
        cost = b.get("cost", 0.0)
        thick = 0.04
        hy = b["width_y"] / 2.0
        half = (shape.run / math.cos(ang) / 2.0, hy, thick / 2.0)
        # The plate's top face is the ramp, so its centre lies half a thickness below, along
        # the ramp's normal.
        dx, dz = thick / 2.0 * math.sin(ang), thick / 2.0 * math.cos(ang)
        mid_x = shape.top + shape.run / 2.0 - dx
        mid_z = (shape.height + shape.lip) / 2.0 - dz
        for tag, side in (("lo", -1.0), ("hi", 1.0)):
            _add_box_geom(
                world,
                f"{b['name']}_ramp_{tag}",
                (cx + side * mid_x, cy),
                mid_z,
                half,
                _BUMP_RGBA,
                cost,
                quat=_quat_about_y(side * ang),
                intake=True,
            )
        _add_box_geom(
            world,
            f"{b['name']}_crest",
            (cx, cy),
            shape.height - thick / 2.0,
            (shape.top, hy, thick / 2.0),
            _BUMP_RGBA,
            cost,
            intake=True,
        )


def _build_trenches(world: ET.Element, fd: FieldData) -> None:
    """TRENCH: leg boxes framing the drive-through opening + a ceiling collider whose
    underside sits at exactly `ceiling_z` (DESIGN §3.3). The arm runs along y (guardrail
    toward the bump); robots drive under it along x through the opening between
    `clear_lo` and `clear_hi`. Robots short enough pass under; the ceiling enforces it.

    The opening is asymmetric in the CAD — one arm end is carried by the guardrail with no
    leg at all — so the legs are built to fill the arm on EITHER SIDE of the measured
    opening rather than as a symmetric pair. A symmetric pair centred on the arm put a
    full-height leg across carpet the mesh shows as open (Adam's invisible wall in the
    trench); the leg-free end must stay leg-free."""
    for t in fd.raw.get("trenches", []):
        cx, cy = t["center"]
        depth_x = t["depth_x"]
        struct_h = t["structure_height"]
        ceil_z = t["ceiling_z"]
        clear = t["clear_span"]
        cost = t.get("cost", 0.0)
        hx = depth_x / 2.0

        for name, lx, ly, lhx, lhy in trench_legs(t):
            _add_box_geom(
                world,
                name,
                (lx, ly),
                struct_h / 2.0,
                (lhx, lhy, struct_h / 2.0),
                _TRENCH_RGBA,
                cost,
                intake=True,
            )
        # Ceiling collider: underside exactly at ceil_z, spanning the clear opening. NOT on
        # the intake layer — see MASK_INTAKE; sim._check_trench_strike is the honest test.
        ceil_thick = struct_h - ceil_z
        _add_box_geom(
            world,
            f"{t['name']}_ceiling",
            (cx, cy),
            ceil_z + ceil_thick / 2.0,
            (hx, clear / 2.0, ceil_thick / 2.0),
            _TRENCH_RGBA,
            cost,
        )


def _build_depots(world: ET.Element, fd: FieldData) -> list[str]:
    """DEPOT: 4 curb boxes framing a tray (DESIGN §3.3). Curbs `curb_height` (25.4 mm) tall
    retain staged FUEL.

    Fix for Adam's "invisible wall at the depot": the curbs keep the ordinary field
    collision mask (they retain FUEL exactly as before — masks/heights unchanged, so the
    24-ball settle is byte-identical), but each depot's four curbs live in their OWN body
    so we can add explicit ``<exclude>`` pairs that suppress ROBOT–curb contacts only (see
    the caller). The real 25.4 mm steel curb sits below the 63.5 mm BUMPER ZONE floor
    (manual §5), so a robot's bumper reaches OVER it; but our robot collision box spans the
    full superstructure down to the carpet, so with contacts on it climbs/hangs on the low
    curb and stalls ~0.1 m short of the tray — the wall Adam hit. Excluding just the
    robot–curb pair models the honest "bumper clears the low rail" without perturbing the
    fuel-retention physics at all.

    Returns the list of curb body names so the caller can emit the robot-exclude pairs."""
    curb_bodies: list[str] = []
    for d in fd.raw.get("depots", []):
        cx, cy = d["center"]
        tx = d["tray_x"]
        ty = d["tray_y"]
        ch = d["curb_height"]
        thick = d["curb_thickness"]
        cost = d.get("cost", 0.0)
        hx, hy = tx / 2.0, ty / 2.0
        body_name = f"{d['name']}_curbs"
        curb_body = ET.SubElement(world, "body", {"name": body_name, "pos": "0 0 0"})
        curb_bodies.append(body_name)
        # Four curbs around the tray perimeter (field mask + heights UNCHANGED from baseline).
        specs = [
            (f"{d['name']}_curb_xlo", (cx - hx, cy), (thick / 2, hy, ch / 2)),
            (f"{d['name']}_curb_xhi", (cx + hx, cy), (thick / 2, hy, ch / 2)),
            (f"{d['name']}_curb_ylo", (cx, cy - hy), (hx, thick / 2, ch / 2)),
            (f"{d['name']}_curb_yhi", (cx, cy + hy), (hx, thick / 2, ch / 2)),
        ]
        for name, ctr, half in specs:
            _add_box_geom(curb_body, name, ctr, ch / 2.0, half, _HUB_RGBA, cost)
    return curb_bodies


# ROBOT STARTING LINE x offset from each alliance wall (manual §2: "at edge of an
# ALLIANCE ZONE, in front of two BUMPS and an ALLIANCE HUB"). x = 2.4 sits inside the
# alliance zone on a band ([1.5, 2.9] blue / mirrored red) clear of every field collider
# — the same datum battleroom.toml uses. Auto-staggered robots spread along y at the
# battleroom pitch.
_START_LINE_X = 2.4
_START_STAGGER_Y = 2.7345  # battleroom spacing (y = 1.3 / 4.0345 / 6.769)
# Fallback lone-robot y when a field carries no trenches to aim at (see _lone_runway_y).
_START_LONE_Y_OFFSET = _START_STAGGER_Y


def _lone_runway_y(fd: FieldData, x: float) -> float:
    """Starting-line y for a lone auto-placed robot: the middle of the widest gap in the
    wall of structure it is pointed at.

    Each alliance's solid structures share one x line 1.63 m ahead of the starting line —
    HUB and both trench arms at x = 4.6256 blue / 11.9154 red — so a slot either lines up
    with a gap or faces a face about a metre away. Dead-center faces the HUB (bug 7,
    cold-start review) and the battleroom outer slot y = 6.769, the previous choice here,
    faces trench_blue_high_leg_lo: full throttle downfield travelled 1.00 m and stopped.
    The four gaps are the two trench lanes (1.26 m) and the two HUB-to-trench-arm gaps
    (1.86 m); the widest is picked because clearance is what survives CAD regeneration —
    the 2026 rebuild already moved a trench opening 0.05 m and narrowed it 0.107 m — and
    because the trench lanes leave a robot boxed against the guardrail with 0.12 m of
    strafe. The winning gap spans a drive-over BUMP, which costs 0.25 m of the 2 s
    downfield run and none of the cruise speed. Ties break high, keeping the documented
    outer-slot placement clear of the hub's y-shadow."""
    on_own_half = [
        e
        for key in ("hubs", "trenches")
        for e in fd.raw.get(key, [])
        if (float(e["center"][0]) < fd.length / 2.0) == (x < fd.length / 2.0)
    ]
    blocked: list[tuple[float, float]] = []
    for e in on_own_half:
        if "clear_span" in e:  # a trench arm blocks only where its legs stand
            blocked += [(cy - hy, cy + hy) for _, _, cy, _, hy in trench_legs(e)]
        else:
            cy, hy = float(e["center"][1]), float(e["half"][1])
            blocked.append((cy - hy, cy + hy))
    if not blocked:
        return fd.width / 2.0 + _START_LONE_Y_OFFSET
    gaps: list[tuple[float, float]] = []
    edge = 0.0
    for lo, hi in sorted(blocked):
        if lo > edge:
            gaps.append((edge, lo))
        edge = max(edge, hi)
    if edge < fd.width:
        gaps.append((edge, fd.width))
    # Width to the millimetre, then the outer gap: the two HUB-to-trench gaps are the same
    # 1.854 m to 15 decimal places, so an exact compare picks between them on float noise.
    lo, hi = max(gaps, key=lambda g: (round(g[1] - g[0], 3), g[0] + g[1]))
    return (lo + hi) / 2.0


def _default_start_poses(config: Config, fd: FieldData) -> list[tuple[float, float, float]]:
    """Auto-place robots that lack an explicit start_pose on their alliance's ROBOT
    STARTING LINE, inside their own ALLIANCE ZONE, facing their own hub (blue faces +x,
    red faces -x). Robots of the same alliance stagger along y; the stagger is offset off
    the hub's y-shadow so no auto-placed robot starts nose-to-hub with zero runway (bug 7,
    cold-start review). A lone robot is aimed at the widest gap in the structure it faces,
    which is what actually leaves the field length open ahead of it (see _lone_runway_y).

    A field file that says where the starting line is gets robots with their front bumper on it."""
    n_blue = sum(
        1 for e in config.robots if e.start_pose is None and e.alliance == Alliance.BLUE
    )
    n_red = sum(
        1 for e in config.robots if e.start_pose is None and e.alliance != Alliance.BLUE
    )
    if "start" in fd.raw:
        return _poses_on_the_line(config, fd, n_blue, n_red)
    poses: list[tuple[float, float, float]] = []
    blue_i = red_i = 0
    for entry in config.robots:
        if entry.start_pose is not None:
            poses.append(entry.start_pose)
            continue
        if entry.alliance == Alliance.BLUE:
            x, yaw = _START_LINE_X, 0.0
            idx, count = blue_i, n_blue
            blue_i += 1
        else:
            x, yaw = fd.length - _START_LINE_X, math.pi
            idx, count = red_i, n_red
            red_i += 1
        # Center the stagger on the field width for multi-robot alliances (they straddle the
        # center line, none dead-ahead of the hub). A LONE auto-placed robot goes to the
        # trench lane instead, the only slot where W/forward has open runway.
        if count == 1:
            y = _lone_runway_y(fd, x)
        else:
            y = fd.width / 2.0 + (idx - (count - 1) / 2.0) * _START_STAGGER_Y
        poses.append((x, y, yaw))
    return poses


def _poses_on_the_line(
    config: Config, fd: FieldData, n_blue: int, n_red: int
) -> list[tuple[float, float, float]]:
    """Trench lanes first, then the hub, then the bumps. In front of a hub or a bump a lowered
    intake has no room, so a robot there faces its own wall."""
    x = sum(fd.raw["start"]["line"]) / 2.0 - config.robot_params.bumper_length / 2.0
    lanes = sorted(float(t["center"][1]) for t in fd.raw["trenches"][:2])
    bumps = sorted({float(b["center"][1]) for b in fd.raw["bumps"]})
    slots = [*lanes, float(fd.hub("blue")["center"][1]), *bumps]
    taken = {}
    for blue, n in ((True, n_blue), (False, n_red)):
        spread = [fd.width / 2.0 + (i - (n - 1) / 2.0) * _START_STAGGER_Y for i in range(n)]
        taken[blue] = sorted(slots[:n]) if 1 < n <= len(slots) else spread
        if n == 1:
            taken[blue] = [lanes[-1]]
    poses = []
    for entry in config.robots:
        if entry.start_pose is not None:
            poses.append(entry.start_pose)
            continue
        blue = entry.alliance == Alliance.BLUE
        y = taken[blue].pop(0)
        yaw = 0.0 if blue == (y in lanes) else math.pi
        poses.append((x if blue else fd.length - x, y, yaw))
    return poses


def _add_robot(
    world: ET.Element,
    config: Config,
    entry_index: int,
    pose: tuple[float, float, float],
    visual: VisualAssets | None = None,
    with_cameras: bool = False,
) -> None:
    entry = config.robots[entry_index]
    rp = config.robot_params
    x, y, yaw = pose
    rgba = _BLUE_RGBA if entry.alliance == Alliance.BLUE else _RED_RGBA

    # Free-floating base body. Spawn at bumper-zone mid-height so the collision box
    # sits in the BUMPER ZONE; z is refined by the free joint under gravity.
    box_hz = rp.robot_height / 2.0
    spawn_z = box_hz  # wheel colliders flush with carpet -> in contact at reset
    quat = f"{math.cos(yaw / 2):.9f} 0 0 {math.sin(yaw / 2):.9f}"

    body = ET.SubElement(
        world,
        "body",
        {
            "name": f"robot{entry_index}",
            "pos": f"{x:.6f} {y:.6f} {spawn_z:.6f}",
            "quat": quat,
        },
    )
    ET.SubElement(body, "freejoint", {"name": f"robot{entry_index}_free"})
    # Inertial: mass + MOI (about z drives yaw dynamics). ixx/iyy from box, izz = MOI.
    # The CoM sits `cg_height` above the wheel contact patches, which is what sets the
    # overturning moment a tractive force generates (drivetrain applies module forces at
    # the patch). The default 0.25 m is exactly box_hz, so this offset is zero and the
    # pre-existing trajectories are untouched; raising cg_height makes the robot tippier
    # in the 3D sim as well as in the planar one.
    ixx = rp.mass * (rp.bumper_width**2 + rp.robot_height**2) / 12.0
    iyy = rp.mass * (rp.bumper_length**2 + rp.robot_height**2) / 12.0
    ET.SubElement(
        body,
        "inertial",
        {
            "pos": f"0 0 {rp.cg_height - box_hz:.6f}",
            "mass": f"{rp.mass:.6f}",
            "diaginertia": f"{ixx:.6f} {iyy:.6f} {rp.moi:.6f}",
        },
    )
    # Collision box: bumper footprint, spanning the superstructure height above
    # BUMPER_CLEARANCE. When real meshes are shown the box stays as the collider but
    # becomes invisible (group 3, so it is not drawn) — the mesh is decoration.
    box_hz2 = (rp.robot_height - BUMPER_CLEARANCE) / 2.0
    box_attrs = {
        "name": f"robot{entry_index}_box",
        "type": "box",
        "pos": f"0 0 {BUMPER_CLEARANCE / 2:.6f}",
        "size": f"{rp.bumper_length / 2:.6f} {rp.bumper_width / 2:.6f} {box_hz2:.6f}",
        "rgba": rgba,
        "class": "robot",
        "contype": str(MASK_BOTH),
        "conaffinity": str(MASK_BOTH),
    }
    if visual is not None:
        box_attrs["group"] = "3"  # hidden render group; collision unaffected
        box_attrs["rgba"] = f"{rgba.rsplit(' ', 1)[0]} 0"  # alpha 0 as a belt-and-braces
    ET.SubElement(body, "geom", box_attrs)

    # Wheel colliders: the support polygon (see BUMPER_CLEARANCE). Massless — the
    # calibrated mass/MOI come from the <inertial> above — and condim=1 like the rest of
    # the shell, because the drivetrain IS the tangential model and applies its forces at
    # these patches itself. Hidden on both render paths: they sit inside the box footprint
    # and only their bottom caps clear it.
    for k, (sx, sy) in enumerate(MODULE_SIGNS):
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"robot{entry_index}_wheel{k}",
                "type": "sphere",
                "pos": (
                    f"{sx * rp.module_offset:.6f} {sy * rp.module_offset:.6f} "
                    f"{rp.wheel_radius - box_hz:.6f}"
                ),
                "size": f"{rp.wheel_radius:.6f}",
                "mass": "0",
                "class": "robot",
                "contype": str(MASK_WORLD),
                "conaffinity": str(MASK_WORLD),
                "group": "3",
                "rgba": "0.1 0.1 0.1 0",
                "solref": f"{WHEEL_SOLREF} 1",
            },
        )

    # Articulated intake collider. It rides the SAME body as the box (massless, so the
    # robot's calibrated mass/MOI are untouched) and its geom_pos/geom_quat are rewritten
    # from the wrist state each control tick by sim._update_intake_collider. Giving the
    # wrist a real hinge with real mass instead would change the inertia tensor the
    # drivetrain fit was calibrated against, and a stiff servo on a 1e-6 kg body fighting a
    # contact is a reliable MuJoCo blow-up; a massless geom welded to the base routes
    # contacts into the base's inertia, which is where they belong — what stops when the
    # intake hits a wall is the whole 57 kg robot. Geoms of one body never self-collide, so
    # the tucked-in TOP pose costs nothing.
    ipos, iquat = intake_collider_pose(config.mechanism.wrist_u_bottom, box_hz)
    intake_attrs = {
        "name": f"robot{entry_index}_intake",
        "type": "capsule",
        "pos": f"{ipos[0]:.6f} {ipos[1]:.6f} {ipos[2]:.6f}",
        "quat": _quat_str(iquat),
        "size": f"{INTAKE_RADIUS:.6f} {INTAKE_HALF_LEN:.6f}",
        "mass": "0",
        "class": "robot",
        "contype": str(MASK_INTAKE),
        "conaffinity": str(MASK_INTAKE),
        # Compliant, and priority 3 so these params always win over the near-rigid robot
        # shell. The intake is polycarbonate and rubber on a back-drivable 80:1 arm that
        # measurably deflects under load (the 74-125 A back-drive transients in
        # docs/intake_damage_and_trench.md §3.4), not a steel bumper: measured 7 mm of give
        # under a full 671 N traction-capped shove into a wall. It also keeps a start pose
        # authored before the collider existed — one that buries the deployed roller in the
        # HUB, say — from being ejected across the field by the reset settle.
        "priority": "3",
        "solref": "0.05 1",
        "solimp": "0.6 0.95 0.03",
        "rgba": "0.95 0.62 0.10 1",
    }
    ours = config.our_intake
    if ours.on(entry_index):
        intake_attrs["priority"] = "4"
        intake_attrs["solref"] = " ".join(map(str, ours.collider_solref))
        intake_attrs["solimp"] = " ".join(map(str, ours.collider_solimp))
        if visual is None:
            intake_attrs["rgba"] = "0.95 0.62 0.10 0.25"
            _add_our_intake(body, entry_index, ours, box_hz)
    if visual is not None:
        intake_attrs["group"] = "3"  # the CAD wrist mesh is the visible intake
        intake_attrs["rgba"] = "0.95 0.62 0.10 0"
    ET.SubElement(body, "geom", intake_attrs)

    if visual is None:
        # Primitive-visual path (steps 1-4): a small heading marker (visual only).
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"robot{entry_index}_nose",
                "type": "box",
                "pos": f"{rp.bumper_length / 2:.4f} 0 {box_hz:.4f}",
                "size": "0.06 0.06 0.02",
                "rgba": "1 1 1 1",
                "contype": "0",
                "conaffinity": "0",
            },
        )
    else:
        # Real converted CAD meshes: chassis + bumper + articulated joint bodies. The
        # robot GLB frame is Z-up with origin at the robot center at carpet level; the
        # base body sits at box_hz above carpet, so shift meshes down by box_hz to plant
        # the mesh on the floor (mesh z=0 == carpet). We do this by nesting the meshes in
        # an offset child body. The mesh root is ALSO yawed by MESH_YAW (+90 deg about Z)
        # so the CAD frame's -Y intake face aligns with the robot's +X forward — the
        # orientation-coherence fix (see the MESH_YAW doc above): without it the visual
        # robot reads 90 deg off from its physics (nose/capture-volume/drive direction).
        mesh_root = ET.SubElement(
            body,
            "body",
            {
                "name": f"robot{entry_index}_meshroot",
                "pos": f"0 0 {-box_hz:.6f}",
                "quat": _MESH_YAW_QUAT,
            },
        )
        _add_robot_visual_meshes(mesh_root, entry_index, entry.alliance, visual)
        if with_cameras:
            # Cameras are config extrinsics in the SIM frame (robot body frame, +X
            # forward) — they must NOT inherit the mesh yaw. They live on a separate
            # UNROTATED body at the same carpet-level origin the mounts are authored to.
            cam_root = ET.SubElement(
                body,
                "body",
                {"name": f"robot{entry_index}_camroot", "pos": f"0 0 {-box_hz:.6f}"},
            )
            _add_robot_cameras(cam_root, entry_index, visual.camera_mounts)


def _add_our_intake(body: ET.Element, i: int, c: OurIntakeConfig, box_hz: float) -> None:
    """What box visuals show of core/our_intake.py. Nothing collides with these."""
    look = {"mass": "0", "contype": "0", "conaffinity": "0"}
    roller = {"type": "cylinder", "size": f"{c.roller_radius} {c.half_width}",
              "rgba": "0.15 0.75 0.35 1"}  # fmt: skip
    plate = {"type": "box", "size": f"{(c.plate_x[1] - c.plate_x[0]) / 2} {c.plate_radius} 0.07",
             "rgba": "0.20 0.22 0.25 1"}  # fmt: skip
    # Placed off the body's own frame: MuJoCo ignores later moves of a geom compiled onto it.
    for name, pos, quat in our_intake_geoms(c, MechanismConfig().wrist_u_bottom, box_hz):
        ET.SubElement(body, "geom", look | (roller if name == "intake_roller" else plate) | {
            "name": f"robot{i}_{name}", "pos": " ".join(f"{v:.9f}" for v in pos),
            "quat": _quat_str(quat),
        })  # fmt: skip


def our_intake_geoms(
    c: OurIntakeConfig, u: float, box_hz: float
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """(name after the robot's, position, quaternion) of the shapes `_add_our_intake` adds."""
    centre, axis = our_roller_pose(c, u, box_hz)
    middle, _ = our_roller_pose(c, u, box_hz, sum(c.plate_x) / 2, 0.13)
    front, _ = our_roller_pose(c, u, box_hz, c.plate_x[1], 0.13)
    x = (front - middle) / np.linalg.norm(front - middle)
    turn = np.zeros(4)
    mujoco.mju_mat2Quat(turn, np.column_stack([x, axis, np.cross(x, axis)]).ravel())
    roll = np.zeros(4)
    mujoco.mju_quatZ2Vec(roll, axis)
    out = [("intake_roller", centre, roll)]
    for k, y in enumerate((-c.half_width, c.half_width)):
        out.append((f"intake_plate{k}", middle + y * axis, turn))
    return out


def _quat_str(q: tuple[float, float, float, float]) -> str:
    return f"{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}"


def _mat3_to_quat(m: Any) -> tuple[float, float, float, float]:
    """3x3 rotation (list-of-rows) -> (w, x, y, z) quaternion."""
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        return (0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s)
    if m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0
        return ((m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s)
    if m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0
        return ((m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s)
    s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0
    return ((m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s)


def _add_visual_asset_block(
    mujoco_el: ET.Element, visual: VisualAssets, num_robots: int
) -> None:
    """Emit the <asset> block: field + robot meshes (loaded once, instanced per robot)
    and one texture+material per AprilTag panel. Meshes are visual-only; the material
    per group keeps the CAD grey / alliance-bumper look."""
    asset = ET.SubElement(mujoco_el, "asset")
    # Skybox gradient so the camera feeds read as a room (not black void) above the
    # field horizon — a subtle grey-blue ceiling gradient, battleroom-neutral.
    ET.SubElement(
        asset,
        "texture",
        {
            "name": "skybox",
            "type": "skybox",
            "builtin": "gradient",
            "rgb1": "0.45 0.48 0.55",
            "rgb2": "0.18 0.19 0.22",
            "width": "256",
            "height": "256",
        },
    )
    # Materials (shared).
    ET.SubElement(asset, "material", {"name": "mat_bumper_red", "rgba": _RED_RGB})
    ET.SubElement(asset, "material", {"name": "mat_bumper_blue", "rgba": _BLUE_RGB})
    # Per-group field-mesh materials (M6 readability): distinct colors per structural
    # element so the top-down view reads at a glance (matte, low specular so they stay
    # legible under the top-down headlight and don't blow out white). Emitted for every
    # material the field-mesh classifier can return.
    for mat_name, rgba in _FIELD_MESH_MATERIALS.values():
        ET.SubElement(
            asset,
            "material",
            {
                "name": mat_name,
                "rgba": rgba,
                "specular": "0.1",
                "shininess": "0.1",
                "reflectance": "0",
            },
        )

    # One <mesh> per single-color part, plus one shared material per distinct CAD color.
    # MuJoCo binds a single material per geom, so the split is what makes the CAD's own
    # colors renderable at all; the materials are keyed by color so six robots and every
    # repeated part share them.
    # inertia="shell": splitting by material yields parts that are legitimately flat (a
    # single sheet-metal panel, a decal), and MuJoCo's default volume-based inertia
    # refuses to compile a zero-volume mesh. Every one of these is a massless visual geom,
    # so the inertia it computes is never read.
    cad_colors: set[tuple[float, float, float, float]] = set()
    for fm in visual.field_meshes:
        for part in fm.parts:
            ET.SubElement(
                asset, "mesh", {"name": part.name, "file": part.file, "inertia": "shell"}
            )
    for rm in visual.robot_meshes.values():
        for part in rm.parts:
            ET.SubElement(
                asset, "mesh", {"name": part.name, "file": part.file, "inertia": "shell"}
            )
            cad_colors.add(part.rgba)
    for rgba in sorted(cad_colors):
        ET.SubElement(
            asset,
            "material",
            {
                "name": cad_material_name(rgba),
                "rgba": " ".join(f"{c:.4f}" for c in rgba),
                # CAD baseColor is already the diffuse albedo; a broad specular highlight
                # keeps machined aluminium from reading as flat paper without blowing the
                # darker anodized and polycarbonate parts out to white.
                "specular": "0.3",
                "shininess": "0.25",
                "reflectance": "0",
            },
        )

    # Shared AprilTag panel quad (UV-mapped slab; MuJoCo won't texture a box face).
    if visual.tag_panels and visual.tag_quad_obj:
        ET.SubElement(asset, "mesh", {"name": "tag_panel_quad", "file": visual.tag_quad_obj})

    # AprilTag textures + materials (2D file textures on the panel quads).
    for tp in visual.tag_panels:
        tex_name = f"tex_tag{tp.tag_id}"
        ET.SubElement(
            asset,
            "texture",
            {"name": tex_name, "type": "2d", "file": tp.texture_png},
        )
        ET.SubElement(
            asset,
            "material",
            {
                "name": f"mat_tag{tp.tag_id}",
                "texture": tex_name,
                # UV-mapped quad mesh -> texuniform stays false (explicit texcoords).
                "specular": "0",
                "shininess": "0",
                "reflectance": "0",
                "emission": f"{_TAG_EMISSION}",
            },
        )


# Field visual meshes render at their NATIVE converted CAD positions — NO anchoring.
#
# HISTORY: the field colliders once sat at the game manual's PROSE position for the HUB /
# BUMP / TRENCH ("158.6 in / 4.028 m from the alliance wall"), which is ~0.6 m off the
# built field. The visual CAD meshes and the WPILib AprilTag map both use the real
# geometry, so a former "anchoring" step translated each structural mesh ~0.6-0.73 m onto
# its (wrong) collider — a self-consistency hack that left the AprilTags (rendered at
# their true WPILib poses) FLOATING off the shifted hub faces (Adam's screenshot bug).
#
# FIX (2026-07, Adam: "why can't we just use the CAD?"): the colliders are now GENERATED
# FROM the same field CAD as the meshes (scripts/gen_field_from_cad.py). Collider == mesh
# == tag frame, so the meshes render at their native converted positions with NO shift and
# everything coincides by construction:
#   * BUMP / TRENCH / TOWER / OUTPOST mesh bbox centers land ON their colliders (residual
#     ~0, sub-mm) — the collider IS the CAD bbox (or base slice).
#   * The HUB collider uses the CAD *base-slice* footprint (the structural 1.19 m square
#     the robot contacts and the tag panels mount on); the HUB mesh renders its full CAD
#     silhouette (base + ~0.13 m of upper neutral-side trim/backboard). The tags sit FLUSH
#     on the base faces by construction (tests/test_visual_scene.py::
#     test_tag_quads_flush_on_cad_faces).
# There is intentionally NO offset map anymore — a mesh drawn anywhere but its native CAD
# pose would re-introduce the tag-float bug.


# Field-mesh material table for the top-down readability pass (M6). Maps the visual group
# name (the CAD group key, e.g. "field_GE-26300_Hub_1") to a shared material name. Groups
# not listed fall back to the quiet structure material. BUMP groups are alliance-side
# tinted; carpet groups are dropped from rendering (return None -> skip the geom).
_FIELD_MESH_MATERIALS: dict[str, tuple[str, str]] = {
    "mat_field_struct": ("mat_field_struct", _FIELD_STRUCT_RGBA),
    "mat_field_hub": ("mat_field_hub", _HUB_MESH_RGBA),
    "mat_field_trench": ("mat_field_trench", _TRENCH_MESH_RGBA),
    "mat_field_depot": ("mat_field_depot", _DEPOT_MESH_RGBA),
    "mat_bump_blue": ("mat_bump_blue", _BUMP_BLUE_RGBA),
    "mat_bump_red": ("mat_bump_red", _BUMP_RED_RGBA),
    "mat_tape_white": ("mat_tape_white", _TAPE_WHITE_RGBA),
    "mat_tape_red": ("mat_tape_red", _TAPE_RED_RGBA),
    "mat_tape_blue": ("mat_tape_blue", _TAPE_BLUE_RGBA),
    "mat_tape_black": ("mat_tape_black", _TAPE_BLACK_RGBA),
}


def _field_mesh_material(group_name: str) -> str | None:
    """Material name for a field visual-mesh group (M6 readability), or ``None`` when the
    group is DROPPED from rendering (the carpet mesh, which z-fights the carpet collision
    plane and renders as a broken triangle patchwork in the feeds — the dark carpet plane
    is the visible floor instead).

    The classifier keys off the CAD group name (``field_<GROUP>``). It is a pure lookup;
    the actual geom pose lift for tape lines happens in ``_add_field_visuals``."""
    g = group_name
    # Carpet mesh: dropped (see module notes) — the carpet plane is the floor.
    if "Playing_Field_Carpet" in g or "Carpet_Seaming_Tape" in g:
        return None
    # HDPE BUMP ramps: alliance-orange, side-tinted (Bump_1/2 = blue side, 3/4 = red side).
    if "Bump_1" in g or "Bump_2" in g:
        return "mat_bump_blue"
    if "Bump_3" in g or "Bump_4" in g:
        return "mat_bump_red"
    if "Hub" in g:
        return "mat_field_hub"
    if "Trench" in g:
        return "mat_field_trench"
    if "Depot" in g:
        return "mat_field_depot"
    # Line tape (zone / center / starting lines): colored 2 in tape look.
    if "Gaffer_Tape_White" in g:
        return "mat_tape_white"
    if "Gaffer_Tape_Red" in g:
        return "mat_tape_red"
    if "Gaffer_Tape_Blue" in g:
        return "mat_tape_blue"
    if "Gaffer_Tape_Black" in g:
        return "mat_tape_black"
    # Perimeter / towers / outposts / anything else: quiet neutral structure.
    return "mat_field_struct"


def _is_tape_group(group_name: str) -> bool:
    """True for the flat line-tape groups that must be lifted above the carpet plane so
    they read as tape instead of z-fighting the floor to a flicker."""
    return "Gaffer_Tape" in group_name


def _add_field_visuals(world: ET.Element, fd: FieldData, visual: VisualAssets) -> None:
    """Field group meshes as visual-only geoms (contype/conaffinity 0) over the collision
    primitives (DESIGN §5, step 5 deliverable 1). Frame is WPILib blue-corner Z-up == the
    MJCF field frame. Meshes render at their NATIVE converted CAD positions (NO anchoring):
    the colliders are generated from the same CAD, so mesh, collider and AprilTag all
    coincide by construction (see the module note above _add_tag_panels' neighbours)."""
    for fm in visual.field_meshes:
        material = _field_mesh_material(fm.name)
        if material is None:
            continue  # carpet mesh: dropped; the dark carpet plane is the floor (M6).
        # Tape line meshes sit at z~=0.0002 (coplanar with the carpet plane) and z-fight it
        # to a flicker; lift them a few mm so they read as crisp 2 in tape (M6). Structure
        # meshes keep z=0 (they stand well proud of the carpet already). XY is always the
        # native CAD position — no re-anchoring.
        dz = _TAPE_LIFT_Z if _is_tape_group(fm.name) else 0.0
        # The field keeps its per-group readability palette rather than the CAD's own
        # colors (M6): a top-down driver has to tell hub from bump from trench instantly,
        # which the real field's uniform greys do not do. Its parts exist only because the
        # pipeline splits every group by material; they all take the group's material.
        for i, part in enumerate(fm.parts):
            attrs = {
                "name": f"vis_{fm.name}__p{i:02d}",
                "type": "mesh",
                "mesh": part.name,
                "material": material,
                "contype": "0",
                "conaffinity": "0",
                "group": str(VISUAL_GROUP),
            }
            if dz:
                attrs["pos"] = f"0.000000 0.000000 {dz:.6f}"
            if "Trench" in fm.name and "solids" in fd.raw:
                # The converted CAD is half a turn from the WPILib frame, and the trenches are
                # the one structure that looks different after it (scripts/gen_field_from_cad.py).
                attrs["pos"] = f"{fd.length:.6f} {fd.width:.6f} 0.000000"
                attrs["quat"] = "0 0 0 1"
            ET.SubElement(world, "geom", attrs)


def _add_tag_panels(world: ET.Element, visual: VisualAssets) -> None:
    """AprilTag panels as thin UV-textured quads at the exact WPILib poses (deliverable 3).

    Each panel is the shared thin-slab quad mesh (26.67 cm square in the body Y-Z plane,
    +X normal) with a per-tag textured material. A quad MESH (not a box) is required —
    MuJoCo does not map a 2D texture onto a primitive box face. Visual only."""
    for tp in visual.tag_panels:
        body = ET.SubElement(
            world,
            "body",
            {
                "name": f"tag{tp.tag_id}",
                "pos": f"{tp.pos[0]:.6f} {tp.pos[1]:.6f} {tp.pos[2]:.6f}",
                "quat": f"{math.cos(tp.yaw / 2):.9f} 0 0 {math.sin(tp.yaw / 2):.9f}",
            },
        )
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"tag{tp.tag_id}_panel",
                "type": "mesh",
                "mesh": "tag_panel_quad",
                "material": f"mat_tag{tp.tag_id}",
                "contype": "0",
                "conaffinity": "0",
                "group": str(VISUAL_GROUP),
            },
        )


def _add_robot_visual_meshes(
    body: ET.Element,
    entry_index: int,
    alliance: Alliance,
    visual: VisualAssets,
) -> None:
    """Add the robot's visual mesh geoms + articulated joint bodies to its base body
    (DESIGN §3.4). Chassis + bumper are rigid on the base; the 5 rig groups hang off
    child bodies at their CAD attachment transforms, two of which (turret, index_wrist)
    carry a position-driven visual joint. Visual-only: contype/conaffinity 0."""
    rm = visual.robot_meshes
    bumper_mat = "mat_bumper_red" if alliance == Alliance.RED else "mat_bumper_blue"

    # Common visual-mesh geom attrs: no collision AND no mass — these are pure decoration
    # over the collision box (which carries all the robot's mass/inertia). mass=0 keeps the
    # articulated joint bodies out of the dynamics (they are position-set, not simulated),
    # avoiding a free hinge/slide swinging under gravity into a solver blow-up.
    #
    # One geom per single-color part; each takes its own CAD material unless ``material``
    # overrides (the bumper, which is alliance-colored, not CAD-colored).
    def _vis_geoms(
        parent: ET.Element, name: str, mesh: VisualMesh, material: str | None = None
    ) -> None:
        for i, part in enumerate(mesh.parts):
            ET.SubElement(
                parent,
                "geom",
                {
                    "name": f"{name}__p{i:02d}",
                    "type": "mesh",
                    "mesh": part.name,
                    "material": material or cad_material_name(part.rgba),
                    "contype": "0",
                    "conaffinity": "0",
                    "mass": "0",
                    "group": str(VISUAL_GROUP),
                },
            )

    # Chassis + bumper: rigid on the base body.
    if "chassis" in rm:
        _vis_geoms(body, f"robot{entry_index}_mesh_chassis", rm["chassis"])
    if "bumper" in rm:
        _vis_geoms(body, f"robot{entry_index}_mesh_bumper", rm["bumper"], bumper_mat)

    # Articulated rig groups: one child body per group at its attachment transform.
    for group, mesh in rm.items():
        if group in ("chassis", "bumper"):
            continue
        meta = mesh.meta
        att = meta.get("attachment_transform_zup")
        if att is None:
            continue
        pos = (att[0][3], att[1][3], att[2][3])
        rot3 = [row[:3] for row in att[:3]]
        quat = _mat3_to_quat(rot3)
        child = ET.SubElement(
            body,
            "body",
            {
                "name": f"robot{entry_index}_{group}",
                "pos": f"{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}",
                "quat": _quat_str(quat),
            },
        )
        # Tiny explicit inertial so a body carrying a joint is well-formed yet dynamically
        # inert (its mesh geom is massless). The joint qpos is set kinematically each tick;
        # this inertial just satisfies the compiler and never perturbs the robot dynamics.
        ET.SubElement(
            child,
            "inertial",
            {"pos": "0 0 0", "mass": "1e-6", "diaginertia": "1e-9 1e-9 1e-9"},
        )
        joint = meta.get("joint") or {}
        jtype = joint.get("type")
        axis = joint.get("axis_local") or [0.0, 0.0, 1.0]
        limits = joint.get("limits") or {}
        # Only the two display-driven joints get an actual MJCF joint; the climber and
        # turret_gear are carried as static child bodies (they follow their parent). The
        # turret + wrist joints are position-set from core mechanism state each tick.
        if group in (TURRET_JOINT, WRIST_JOINT) and jtype in ("revolute", "prismatic"):
            mj_type = "hinge" if jtype == "revolute" else "slide"
            lo = limits.get("min", -math.pi)
            hi = limits.get("max", math.pi)
            ET.SubElement(
                child,
                "joint",
                {
                    "name": f"robot{entry_index}_{group}_joint",
                    "type": mj_type,
                    "axis": f"{axis[0]:.6f} {axis[1]:.6f} {axis[2]:.6f}",
                    "range": f"{lo:.6f} {hi:.6f}",
                    "limited": "true",
                    # No dynamics: the joint is position-set each tick (kinematic).
                    "damping": "0",
                    "stiffness": "0",
                },
            )
        _vis_geoms(child, f"robot{entry_index}_mesh_{group}", mesh)


def _add_robot_cameras(
    body: ET.Element, entry_index: int, mounts: list[CameraMountData]
) -> None:
    """Add the 4 perspective cameras to a robot body at the reconciled mounts (§5)."""
    for m in mounts:
        ET.SubElement(
            body,
            "camera",
            {
                "name": f"robot{entry_index}_cam_{m.name}",
                "mode": "fixed",
                "pos": f"{m.pos[0]:.6f} {m.pos[1]:.6f} {m.pos[2]:.6f}",
                "quat": _quat_str(m.quat),
                "fovy": f"{m.fovy_deg:.6f}",
            },
        )


def _add_lighting_visual(visual_el: ET.Element, lt: Lighting) -> None:
    """The <visual> half of the lighting model: headlight level and shadow-map size.

    Under ``overhead`` the headlight is switched off entirely rather than merely dimmed.
    A dim headlight is not a cheap approximation of bounce light — it is still glued to
    the lens, so it reintroduces exactly the artefact the fixed rig exists to remove
    (measured: with a 0.10 headlight a carpet patch still brightens 1.15x as the camera
    tilts from grazing to overhead; with it off, 1.06x). World-invariant fill belongs in
    the headlight's `ambient` term, which is a constant and does not track the camera.
    """
    if lt.mode == "headlight":
        ET.SubElement(
            visual_el, "headlight", {"diffuse": "0.7 0.7 0.7", "ambient": "0.4 0.4 0.4"}
        )
        return
    amb = f"{lt.ambient:.4f}"
    ET.SubElement(
        visual_el,
        "headlight",
        {"diffuse": "0 0 0", "specular": "0 0 0", "ambient": f"{amb} {amb} {amb}"},
    )
    ET.SubElement(
        visual_el,
        "quality",
        {"shadowsize": str(lt.shadowsize if lt.shadows and lt.shadow_casters else 0)},
    )


def _add_field_lights(world: ET.Element, fd: FieldData, lt: Lighting) -> None:
    """A grid of downward fixtures over the field, high-bay style (DESIGN §5).

    Geometry: MuJoCo renders at most 8 lights, so the grid is 4 along the 16.54 m length
    by 2 across the 8.07 m width — the squarest 8-cell tiling of a 2:1 field — hung at
    9 m. Height is what buys uniformity once the count is capped: measured max/min over
    plain carpet is 1.56 at 6 m, 1.42 at 9 m, 1.34 at 12 m, against the <=2:1 an arena
    lighting spec asks for. 9 m is a real arena high-bay height and takes most of that.

    `cutoff`/`exponent` are set explicitly because MuJoCo's <light> defaults (45 deg,
    exponent 10) are a tightly focused theatre spot, not an area fixture; left alone they
    put a bright pool under each unit and leave the field between them dark.
    """
    if lt.mode != "overhead":
        return
    # Shadow cost is per CASTING light and independent of shadowsize (measured: 1024,
    # 2048 and 4096 all render in 186 ms with 8 casters; the map resolution is free, the
    # extra geometry pass is not). So the casters are the centre fixtures, which are the
    # ones whose shadows fall on the played area rather than off the field edge.
    order = sorted(
        ((i, j) for i in range(lt.cols) for j in range(lt.rows)),
        key=lambda c: (abs(c[0] + 0.5 - lt.cols / 2), abs(c[1] + 0.5 - lt.rows / 2)),
    )
    casters = set(order[: lt.shadow_casters]) if lt.shadows else set()
    for i, j in ((i, j) for i in range(lt.cols) for j in range(lt.rows)):
        ET.SubElement(
            world,
            "light",
            {
                "name": f"highbay_{i}_{j}",
                "pos": f"{fd.length * (i + 0.5) / lt.cols:.4f} "
                f"{fd.width * (j + 0.5) / lt.rows:.4f} {lt.height:.4f}",
                "dir": "0 0 -1",
                "directional": "false",
                "diffuse": f"{lt.diffuse:.4f} {lt.diffuse:.4f} {lt.diffuse:.4f}",
                "specular": "0.05 0.05 0.05",
                "castshadow": "true" if (i, j) in casters else "false",
                "attenuation": "1 0 0",
                "cutoff": "120",
                "exponent": "0",
            },
        )


def build_mjcf(config: Config, visual: VisualAssets | None = None) -> str:
    """Assemble the full MJCF XML string for this config.

    When ``visual`` is provided (a plain-data ``VisualAssets`` bundle prepared outside
    core), the scene additionally carries the real converted CAD meshes (field visual
    geoms + robot chassis/bumper/joint meshes), the AprilTag panels, and the per-robot
    camera feeds. Core never imports the asset/render layers — ``visual`` is data."""
    fd = load_field(config.field_file)
    s = config.solver
    # Single-threaded MuJoCo is a hard determinism contract (DESIGN §3.1): contact-island
    # threading is a nondeterminism source, so the model is only ever built single-threaded.
    # `solver.threads` is a header-documented key; enforce it at build time so a config that
    # sets it otherwise fails loudly instead of silently recording a false contract.
    if s.threads != 1:
        raise ValueError(
            f"solver.threads must be 1 (single-threaded MuJoCo is required for the "
            f"determinism contract, DESIGN §3.1); got {s.threads}"
        )
    rw = config.render.width
    rh = config.render.height

    mujoco_el = ET.Element("mujoco", {"model": "pwrdrive"})

    option_el = ET.SubElement(
        mujoco_el,
        "option",
        {
            "timestep": f"{s.timestep}",
            "integrator": s.integrator,
            "solver": s.solver,
            "iterations": str(s.iterations),
            "cone": s.cone,
            "jacobian": s.jacobian,
            "gravity": "0 0 -9.81",
        },
    )
    # Warmstart flag (DESIGN §3.1). MuJoCo expects <flag> nested under <option>.
    ET.SubElement(
        option_el,
        "flag",
        {"warmstart": "enable" if s.warmstart else "disable"},
    )

    # Offscreen buffer sizing (engine_benchmark.md note). The buffer must fit BOTH the
    # top-down renderer (render.width/height — which the app may scale DOWN to fit the
    # display) and the fixed 800x600 camera feeds (render/cameras.py CAMERA_RES): a
    # window-fitted 688x386 top-down with an 800x600 feed renderer killed the feed
    # workers ("image size > offscreen buffer") until this floor.
    visual_el = ET.SubElement(mujoco_el, "visual")
    ET.SubElement(
        visual_el,
        "global",
        {"offwidth": str(max(rw, 800)), "offheight": str(max(rh, 600))},
    )
    # Near-plane fix: MuJoCo's default map.znear (fraction 0.01 of stat.extent, ~0.25 m
    # here) put the render near plane BEYOND the camera-to-bumper-face distances
    # (0.133-0.227 m), so any wall the robot scraped was near-clipped out of the onboard
    # feeds ("camera sees through the wall") even though no camera center ever crossed
    # the wall face. Fatal for MiDaS depth (inside-of-wall pixels); harmless-looking for
    # tags, which is why it survived. 0.001 x extent ~= 0.02-0.03 m keeps the near plane
    # well inside the collider face for all four mounts (worst measured scrape leaves a
    # camera 0.118 m from the wall). Fraction form self-scales with stat.extent.
    ET.SubElement(visual_el, "map", {"znear": "0.001"})
    _add_lighting_visual(visual_el, config.render.lighting)

    ET.SubElement(mujoco_el, "compiler", {"angle": "radian", "autolimits": "true"})

    # Real-mesh visual asset block (build step 5): field + robot meshes, tag textures.
    if visual is not None:
        _add_visual_asset_block(mujoco_el, visual, config.num_robots)

    # Default classes.
    default = ET.SubElement(mujoco_el, "default")
    field_def = ET.SubElement(default, "default", {"class": "field"})
    ET.SubElement(
        field_def,
        "geom",
        {"contype": "1", "conaffinity": "1", "condim": "3", "friction": "1.0 0.005 0.0001"},
    )
    # Robot geoms glide on the carpet: the swerve motion model (drivetrain.py) IS the
    # friction/traction model — it applies traction-capped tractive forces. A high box-
    # on-carpet friction would double-count and fight the PD tracker (a sliding box is
    # not a rolling wheel). `priority=2` makes the robot's slick params win the contact
    # (MuJoCo takes the higher-priority geom's params), so the traction cap governs
    # planar motion. BUMP ramps still work geometrically.
    #
    # condim=1 (frictionless), NOT condim=3 with a tiny mu: with pyramidal cones a
    # mu=0.002 pyramid is numerically degenerate — its facet directions n ± mu*t are
    # near-identical, which makes the Newton Hessian near-singular whenever several
    # robot contacts grind at once (two robots wedging, a robot ground into a wall).
    # Measured: Newton hits the pinned 20-iteration cap and emits a non-converged
    # ~66 kN contact impulse that launched both robots to 100+ m/s (the step-7 wedge
    # blocker). condim=1 states the same physics — the robot shell is a slick surface,
    # all tractive force comes from the drivetrain model — in a well-conditioned form.
    # The friction triple is kept for documentation but unused at condim=1.
    robot_def = ET.SubElement(default, "default", {"class": "robot"})
    ET.SubElement(
        robot_def,
        "geom",
        {
            "contype": "1",
            "conaffinity": "1",
            "condim": "1",
            "priority": "2",
            "friction": "0.002 0.0005 0.0001",
        },
    )
    # Fuel contact class (DESIGN §3.6). priority=1: ball params win against carpet /
    # field geoms (priority 0) so ball-carpet contacts roll with the ball's friction
    # triple and condim (rolling resistance!), while the robot's priority=2 still wins
    # ball-robot contacts (slick bumpers shove, they don't grip).
    #
    # Restitution -> solref damping ratio, EMPIRICALLY calibrated (drop test, 150 mm /
    # 215 g sphere, dt=4 ms, timeconst=0.01, Newton/implicitfast). The textbook
    # log-decrement mapping under-damps badly at these settings: dampratio <= 0.4
    # measures e > 0.7 and at 0.32 actually GAINS energy (e > 1 — popcorn) and leaves
    # a persistent synchronized micro-bounce in resting piles. Interpolate measured
    # points instead; valid at the default timeconst (recalibrate if that changes).
    fc = config.fuel
    _e_pts = (0.417, 0.329, 0.254, 0.071)  # measured e at dampratio 0.5 / 0.6 / 0.7 / 1.0
    _d_pts = (0.5, 0.6, 0.7, 1.0)
    e = min(max(fc.restitution, _e_pts[-1]), _e_pts[0])
    dampratio = _d_pts[-1]
    for k in range(len(_e_pts) - 1):
        if _e_pts[k] >= e >= _e_pts[k + 1]:
            f = (e - _e_pts[k]) / (_e_pts[k + 1] - _e_pts[k])
            dampratio = _d_pts[k] + f * (_d_pts[k + 1] - _d_pts[k])
            break
    fuel_def = ET.SubElement(default, "default", {"class": "fuel"})
    ET.SubElement(
        fuel_def,
        "geom",
        {
            "contype": "1",
            "conaffinity": "1",
            "condim": str(fc.condim),
            "priority": "1",
            "friction": (f"{fc.sliding_friction} {fc.torsional_friction} {fc.rolling_friction}"),
            "solref": f"{fc.solref_timeconst} {dampratio:.6f}",
            "solimp": f"{fc.solimp[0]} {fc.solimp[1]} {fc.solimp[2]}",
        },
    )

    world = ET.SubElement(mujoco_el, "worldbody")

    _add_field_lights(world, fd, config.render.lighting)

    # Carpet plane.
    fr = fd.carpet_friction
    ET.SubElement(
        world,
        "geom",
        {
            "name": "carpet",
            "type": "plane",
            "pos": f"{fd.length / 2:.4f} {fd.width / 2:.4f} 0",
            "size": f"{fd.length / 2 + 1:.4f} {fd.width / 2 + 1:.4f} 0.1",
            "rgba": _CARPET_RGBA,
            "contype": "1",
            "conaffinity": "1",
            "condim": "3",
            "friction": f"{fr[0]} {fr[1]} {fr[2]}",
        },
    )

    _build_walls(world, fd)
    depot_curb_bodies: list[str] = []
    if "solids" in fd.raw:
        _build_bumps(world, fd)
        _build_solids(world, fd)
    else:
        _build_boxes(world, fd, "hubs", _HUB_RGBA)
        _build_boxes(world, fd, "towers", _FIELD_RGBA)
        _build_boxes(world, fd, "outposts", _FIELD_RGBA)
        _build_bumps(world, fd)
        _build_trenches(world, fd)
        depot_curb_bodies = _build_depots(world, fd)

    # Real-mesh field visuals + AprilTag panels (build step 5). When meshes are on, the
    # primitive field colliders stay (collision-only) but are hidden from rendering
    # (render group 3) so the converted CAD meshes are the visible field; the mesh geoms
    # are visual-only (contype/conaffinity 0) sitting exactly on the colliders.
    if visual is not None:
        # Recurse with iter() (not findall): field colliders now include the depot curbs,
        # which live one level down inside their dedicated `*_curbs` bodies. Robot/fuel
        # geoms are filtered out by the class check, so recursing is safe.
        for g in world.iter("geom"):
            if g.get("name") == "carpet":
                continue  # keep the carpet plane visible under the field mesh
            if g.get("class") == "field":
                g.set("group", "3")
        _add_field_visuals(world, fd, visual)
        _add_tag_panels(world, visual)

    # Top-down orthographic camera (DESIGN §5). Placed high above field center looking
    # straight down, +x to the right, +y up in the image. fovy for an orthographic
    # MuJoCo camera is the half-height of the view volume in meters; size it to the
    # field's long axis so the whole field fits the 16:9 buffer with a margin. Defining
    # it in the MJCF (not core code touching a renderer) keeps core display-free.
    m = config.render.margin
    # MuJoCo orthographic `fovy` is the FULL VERTICAL extent of the view volume in metres
    # (frustum half-height = fovy/2; the horizontal extent follows from the buffer
    # aspect). Verified against rendered pixel positions: a 1600x900 buffer with fovy F
    # shows exactly F metres of world y and F*aspect metres of world x. The previous
    # "half-extent along the longer axis" reading over-showed nothing vertically but cut
    # ~1 m off EACH field end horizontally (the first-real-session framing bug: alliance
    # walls / towers / depots off-screen). Frame the full field for ANY buffer aspect:
    # need fovy/2 >= half_wid (y fits) and (fovy/2)*aspect >= half_len (x fits) — take
    # the max; the slack axis is letterboxed with margin/skybox.
    aspect = rw / rh
    half_len = fd.length / 2.0 + m  # x half-extent needed
    half_wid = fd.width / 2.0 + m  # y half-extent needed
    fovy = 2.0 * max(half_wid, half_len / aspect)
    ET.SubElement(
        world,
        "camera",
        {
            "name": "topdown",
            "mode": "fixed",
            "pos": f"{fd.length / 2:.4f} {fd.width / 2:.4f} 10.0",
            "quat": "1 0 0 0",  # looking straight down -z, image +x right / +y up
            "projection": "orthographic",
            "fovy": f"{fovy:.5f}",
        },
    )

    poses = _default_start_poses(config, fd)
    camera_robots = set(config.camera_robots) if visual is not None else set()
    for i in range(config.num_robots):
        _add_robot(world, config, i, poses[i], visual=visual, with_cameras=i in camera_robots)

    # Fixed fuel body pool (DESIGN §3.6): pool_size free spheres, compiled once, never
    # created/destroyed at runtime. Added AFTER the robots so the fuel free-joint
    # qpos/qvel block is contiguous at the end (fuel.py relies on the stride). All
    # balls compile at their parking slots; reset() stages them.
    radius = config.fuel.diameter / 2.0
    for b in range(config.fuel.pool_size):
        px, py, pz = parking_pos(b)
        # gravcomp=1 at compile time: balls start parked (fuel.py zeroes it on
        # activation). Compiling with nonzero gravcomp is REQUIRED for the parking
        # mechanism — mjModel.ngravcomp is a compile-time count and the whole gravcomp
        # pass is skipped when it is zero, so a runtime-only mutation would be ignored
        # and parked balls would free-fall.
        body = ET.SubElement(
            world,
            "body",
            {"name": f"fuel{b}", "pos": f"{px:.6f} {py:.6f} {pz:.6f}", "gravcomp": "1"},
        )
        ET.SubElement(body, "freejoint", {"name": f"fuel{b}_free"})
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"fuel{b}_geom",
                "type": "sphere",
                "size": f"{radius:.6f}",
                "mass": f"{config.fuel.mass:.6f}",
                "rgba": _FUEL_RGBA,
                "class": "fuel",
            },
        )

    # Robot-ball contact override (step-7 wedge-blocker fix). The default priority
    # resolution gives robot-ball contacts the ROBOT's near-rigid solref (0.02, 1) —
    # so a 215 g foam ball trapped between two 57 kg boxes (robot-ball-robot wedge,
    # or ball pinched robot-vs-wall) transmits rigid-body wedge forces at a 265:1
    # mass ratio, an ill-conditioned contact problem that seeds solver energy
    # injection. Physically the ball is FOAM: it compresses several cm and squirts
    # out; it never rigidly couples two 57 kg bodies. These explicit pairs soften
    # exactly the robot-ball interaction (ball-ball / ball-carpet / robot-field are
    # untouched): longer timeconst = lower stiffness, dampratio 1 = dissipative
    # crush (no rebound), and a wide low-saturation solimp lets the ball give ~half
    # a radius under load instead of going rigid. condim=1 matches the slick robot
    # shell (see the robot default class). Explicit pairs bypass contype filtering, so
    # zeroing a ball's contype is NOT enough to take it out of the physics -- fuel.py drives
    # these pairs' margin far negative alongside it (a held ball rides inside its robot).
    need_contact = config.num_robots > 0 and (
        config.fuel.pool_size > 0 or bool(depot_curb_bodies)
    )
    if need_contact:
        contact_el = ET.SubElement(mujoco_el, "contact")
        # DEPOT curb <-> robot exclusion (Adam's "invisible wall" fix). The low 25.4 mm
        # curb retains FUEL but sits below the BUMPER ZONE floor, so a real bumper clears
        # it. Our robot collision box spans to the carpet and would climb/hang on the curb,
        # so we drop just the robot–curb contacts here — fuel retention is untouched.
        for i in range(config.num_robots):
            for cb in depot_curb_bodies:
                ET.SubElement(
                    contact_el, "exclude", {"body1": f"robot{i}", "body2": cb}
                )
        if config.fuel.pool_size > 0:
            rb_solref = f"{fc.robot_ball_solref[0]} {fc.robot_ball_solref[1]}"
            rb_solimp = (
                f"{fc.robot_ball_solimp[0]} {fc.robot_ball_solimp[1]} {fc.robot_ball_solimp[2]}"
            )
            for i in range(config.num_robots):
                for b in range(config.fuel.pool_size):
                    ET.SubElement(
                        contact_el,
                        "pair",
                        {
                            "geom1": f"robot{i}_box",
                            "geom2": f"fuel{b}_geom",
                            "condim": "1",
                            "solref": rb_solref,
                            "solimp": rb_solimp,
                        },
                    )

    ET.indent(mujoco_el, space="  ")
    return ET.tostring(mujoco_el, encoding="unicode")


def _free_compile_leftovers() -> None:
    # MuJoCo keeps the last compiled spec for mj_saveLastXML. mj_freeLastXML has no
    # Python binding; compiling an empty model replaces that spec.
    mujoco.MjModel.from_xml_string("<mujoco/>")
    mujoco.mj_clearCache(mujoco.mj_getCache())


def build_model(config: Config, visual: VisualAssets | None = None) -> mujoco.MjModel:
    """Compile the MJCF into an MjModel. Pins single-thread execution post-compile
    (DESIGN §3.1): MuJoCo threading is a runtime option, not an MJCF attribute.

    ``visual`` (optional) is a plain-data ``VisualAssets`` bundle (real CAD meshes,
    tag panels, camera mounts) prepared outside core; when present the model carries the
    step-5 visuals + per-robot camera feeds."""
    xml = build_mjcf(config, visual=visual)
    model = mujoco.MjModel.from_xml_string(xml)
    if visual is not None:
        _free_compile_leftovers()

    # Carpet rolling-resistance surrogate for the cheap contact model (see FuelConfig):
    # viscous damping on fuel LINEAR dofs only. Set directly in dof_damping — the MJCF
    # joint `damping` attribute is per-joint (all 6 dofs) and would kill ball spin at
    # these tiny inertias, turning rolling into a mu*g skid-brake. Deterministic:
    # applied identically at every build; implicitfast integrates damping implicitly.
    fc = config.fuel
    if fc.condim < 6 and fc.linear_damping > 0.0 and fc.pool_size > 0:
        for b in range(fc.pool_size):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"fuel{b}_free")
            adr = int(model.jnt_dofadr[jid])
            model.dof_damping[adr : adr + 3] = fc.linear_damping
    return model
