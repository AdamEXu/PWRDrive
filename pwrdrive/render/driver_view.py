"""Driver-station perspective view (DESIGN §5).

The alternative to the top-down framing: a FIXED perspective camera at the centre of the
driver's own alliance station, looking down the field — the view the driver actually has
during a match, and therefore the one that makes the sim's drive feel judgeable. It never
follows the robot; the robot moves across it exactly as it does in front of a real driver.

The pose is derived from the field data (``assets/field/rebuilt_2026_v2.toml``), so it follows
the CAD rather than hand-tuned numbers: ``y`` = the centre of the alliance wall (the field
centre line), ``x`` = :data:`_DRIVER_STANDOFF` behind that wall's plane, ``z`` = standing
eye height. The red station is the same derivation against the red wall, so its view is the
mirror image looking -x.

Seeing through your own station
-------------------------------
A real driver looks through clear polycarbonate and stands beside — not behind — the
structures bolted to their end of the field. The sim has neither: the alliance wall is an
opaque 2 m containment box (field toml: "safety-wall overlay", thickened further by the
anti-tunnelling pad) and the 2026 TOWER stands on the wall centreline, 2 m tall and 1.2 m
wide, so a literal eye behind the glass renders a grey slab and nothing else. This view
therefore drops the driver's OWN station structures from the scene — and only those: the
hidden set is the STATIC geoms within :func:`station_depth` of that wall
(:func:`station_geom_ids`), applied to the renderer's own ``MjvScene``, never to the shared
model. Robots and fuel carry DOFs and can never be hidden however close they park.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from pwrdrive.core.model import FieldData

# Eye height. A driver stands ON the driver-station platform, which is raised above the
# carpet, so this is higher than a 1.65 m standing eye at field level. At field level the
# near ~2.6 m of carpet falls below the frustum and the driver cannot see their own end of
# the field — which is exactly what a driver looks at most.
DEFAULT_EYE_HEIGHT = 2.20

# Horizontal field of view. A human scanning a field has a usable horizontal field far
# wider than a camera's: 70 deg framed a keyhole that read like standing well INTO the
# field with the near half cut off. 100 deg shows wall-to-wall without the barrel-ish
# edge stretch that sets in past ~105 deg.
DEFAULT_HFOV_DEG = 100.0

# Where the eye aims, as a fraction of field length from the driver's own wall. Aiming at
# the far-away field CENTRE tips the frustum up and drops the near carpet out of frame;
# aiming into the driver's own half keeps their end of the field on screen and still
# reaches the far wall inside the vertical FOV.
_AIM_FRACTION = 0.363

# How far behind the alliance wall PLANE the eye stands. The wall itself is 0.1 m thick,
# and drivers stand at the glass, so this is essentially "at the wall".
_DRIVER_STANDOFF = 0.75

# A structure whose near face is within this of the wall plane counts as standing ON the
# alliance wall (the tower's CAD footprint actually overhangs the wall by 6 cm).
_STATION_TOUCH = 0.15
# Margin past the last station structure, so its geoms are inside the hidden box.
_STATION_MARGIN = 0.30


@dataclass(frozen=True)
class DriverEye:
    """A driver-station viewpoint: where the eye is and what it looks at (world frame)."""

    pos: tuple[float, float, float]
    target: tuple[float, float, float]
    hfov_deg: float

    @property
    def forward(self) -> tuple[float, float, float]:
        """Unit look direction (eye -> target)."""
        v = np.asarray(self.target) - np.asarray(self.pos)
        return tuple(v / float(np.linalg.norm(v)))

    @property
    def distance(self) -> float:
        return float(np.linalg.norm(np.asarray(self.target) - np.asarray(self.pos)))

    @property
    def azimuth_deg(self) -> float:
        fx, fy, _ = self.forward
        return math.degrees(math.atan2(fy, fx))

    @property
    def elevation_deg(self) -> float:
        return math.degrees(math.asin(self.forward[2]))

    def fovy_deg(self, aspect: float) -> float:
        """Vertical FOV for a buffer of ``aspect`` (w/h) — what MuJoCo actually takes."""
        return math.degrees(2.0 * math.atan(math.tan(math.radians(self.hfov_deg) / 2.0) / aspect))

    def mjv_camera(self) -> mujoco.MjvCamera:
        """A free MjvCamera at this eye (MuJoCo parameterises free cameras by the
        lookat point + orbit angles, so the eye position is expressed as an orbit)."""
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = self.target
        cam.distance = self.distance
        cam.azimuth = self.azimuth_deg
        cam.elevation = self.elevation_deg
        return cam


def driver_eye(
    field: FieldData,
    alliance: str,
    *,
    eye_height: float = DEFAULT_EYE_HEIGHT,
    hfov_deg: float = DEFAULT_HFOV_DEG,
) -> DriverEye:
    """The driver-station viewpoint for ``alliance`` ("blue" / "red"). Aims into the
    driver's own half at carpet level, so their end of the field — where their robot spends
    most of the match — stays in frame along with the far wall."""
    _, cy = field.center
    aim = field.length * _AIM_FRACTION
    if alliance == "blue":
        x, tx = -_DRIVER_STANDOFF, aim
    else:
        x, tx = field.length + _DRIVER_STANDOFF, field.length - aim
    return DriverEye(pos=(x, cy, eye_height), target=(tx, cy, 0.0), hfov_deg=hfov_deg)


def station_depth(field: FieldData, alliance: str) -> float:
    """How far into the field (m from the alliance wall plane) the structures standing on
    ``alliance``'s wall reach.

    Elements are the field toml's axis-aligned centre/half boxes, kept when they touch the
    wall AND stay inside that ALLIANCE ZONE — the zone bound is what rejects the two
    guardrails, which also start at the wall plane but run the full field length."""
    blue = alliance == "blue"
    zx0, _, zx1, _ = field.alliance_zone(alliance)
    zone_depth = zx1 if blue else field.length - zx0
    depth = 0.0
    for section in field.raw.values():
        if not isinstance(section, list):
            continue
        for element in section:
            if not isinstance(element, dict):
                continue
            center, half = element.get("center"), element.get("half")
            if not center or not half:
                continue
            lo, hi = float(center[0]) - float(half[0]), float(center[0]) + float(half[0])
            near, far = (lo, hi) if blue else (field.length - hi, field.length - lo)
            if near <= _STATION_TOUCH and far <= zone_depth:
                depth = max(depth, far)
    return depth


def station_geom_ids(model, field: FieldData, alliance: str) -> frozenset[int]:
    """Geoms of ``alliance``'s own station: the ones the driver looks through or past.

    STATIC geoms only — a body with DOFs (every robot, every fuel ball) is excluded by
    construction, so nothing that plays the game can be hidden by parking at the wall. The
    carpet is excluded too: it is an infinite plane whose origin happens to sit at the blue
    corner, and dropping the floor out of the view is not what anyone meant."""
    depth = station_depth(field, alliance) + _STATION_MARGIN
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    ids = []
    for gid in range(model.ngeom):
        body = int(model.geom_bodyid[gid])
        if model.body_dofnum[body] or (body and model.body_parentid[body]):
            continue
        if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        x = float(data.geom_xpos[gid][0])
        if (x if alliance == "blue" else field.length - x) < depth:
            ids.append(gid)
    return frozenset(ids)


class DriverViewRenderer:
    """Renders the shared MuJoCo scene from the driver-station eye.

    Same contract as :class:`~pwrdrive.render.topdown.TopDownRenderer` — a core CONSUMER
    that only ever draws — so it drops into the render pipeline in its place.
    """

    def __init__(
        self,
        sim,
        alliance: str,
        width: int | None = None,
        height: int | None = None,
        *,
        model: mujoco.MjModel | None = None,
        eye_height: float | None = None,
        hfov_deg: float | None = None,
    ):
        """``model`` (optional) renders against a private model copy instead of the live
        ``sim.model``, exactly like the top-down renderer; construct in the thread that
        will call ``render*``."""
        from pwrdrive.core.model import load_field
        from pwrdrive.render.static_meshes import StaticMeshRenderer

        self._sim = sim
        self._model = sim.model if model is None else model
        r = sim.config.render
        self._width = width or r.width
        self._height = height or r.height
        field = load_field(sim.config.field_file)
        self.eye = driver_eye(
            field,
            alliance,
            eye_height=r.driver_eye_height if eye_height is None else eye_height,
            hfov_deg=r.driver_hfov_deg if hfov_deg is None else hfov_deg,
        )
        self._hidden = station_geom_ids(self._model, field, alliance)
        self._renderer = StaticMeshRenderer(
            self._model, height=self._height, width=self._width, hidden=self._hidden
        )
        self._cam = self.eye.mjv_camera()
        # A FREE camera takes its vertical FOV from the model's visual globals (fixed
        # cameras carry their own fovy, so the robot feeds are unaffected). Visual-only
        # field: nothing in physics or determinism reads it.
        self._model.vis.global_.fovy = self.eye.fovy_deg(self._width / self._height)
        self._scene_option = mujoco.MjvOption()

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    def render(self) -> np.ndarray:
        return self.render_from(self._sim._data)  # noqa: SLF001  (render is a core consumer)

    def render_from(self, data: mujoco.MjData) -> np.ndarray:
        self._renderer.update_scene(data, camera=self._cam, scene_option=self._scene_option)
        self._clear_station()
        return self._renderer.render()

    def close(self) -> None:
        self._renderer.close()

    def _clear_station(self) -> None:
        """Blank the driver's own station structures in THIS renderer's scene (see the
        module docstring). Done per-frame on the scene rather than once on the model
        because the model copy is shared read-only with the perception export worker."""
        scene = self._renderer.scene
        for i in range(scene.ngeom):
            g = scene.geoms[i]
            if g.objtype == mujoco.mjtObj.mjOBJ_GEOM and int(g.objid) in self._hidden:
                g.rgba[3] = 0.0
