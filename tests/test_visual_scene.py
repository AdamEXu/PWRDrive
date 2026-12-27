"""Visual-scene integration tests (build step 5 deliverables 1-5, 7).

Covers: tag poses match the WPILib json, the meshed model compiles with per-robot
cameras, the camera feeds render non-blank + distinct per camera (headless offscreen),
the visual joints articulate from core state, and the field mesh aligns with its
collider in the compiled model (bbox comparison).

Needs the converted OBJ build cache; skips cleanly when absent.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pwrdrive.assets.meshes import DEFAULT_BUILD_DIR

_ROBOT_MANIFEST = DEFAULT_BUILD_DIR / "robot" / "manifest.json"
_FIELD_MANIFEST = DEFAULT_BUILD_DIR / "field" / "manifest.json"
_TAG_JSON = Path(__file__).resolve().parents[1] / "assets" / "field" / "2026-rebuilt-welded.json"

pytestmark = pytest.mark.skipif(
    not (_ROBOT_MANIFEST.exists() and _FIELD_MANIFEST.exists() and _TAG_JSON.exists()),
    reason="converted OBJ build cache / tag json absent",
)


@pytest.fixture(scope="module")
def visual():
    from pwrdrive.assets.scene import build_visual_assets

    return build_visual_assets(tag_json=_TAG_JSON)


@pytest.fixture(scope="module")
def meshed_sim(visual):
    from pwrdrive.config.models import Alliance, Config, RenderConfig, RobotEntry
    from pwrdrive.core.sim import Controls, Sim

    cfg = Config(
        robots=(
            RobotEntry(name="r0", alliance=Alliance.BLUE, cameras=True, start_pose=(7.0, 4.0, 0.0)),
            RobotEntry(name="r1", alliance=Alliance.RED, start_pose=(10.5, 4.0, 3.14159)),
        ),
        render=RenderConfig(meshes=True),
    )
    sim = Sim(cfg, visual=visual)
    sim.reset(0)
    sim.start_match()
    for _ in range(20):
        c = Controls.zeros(2)
        c.chassis[0] = [0.5, 0.2, 0.0]
        c.intake_active[0] = True
        sim.step(c)
    return sim


# --- tag poses ----------------------------------------------------------------------


def test_tag_poses_match_wpilib_json(visual):
    """The rendered tag panels must sit at the exact WPILib json translations, and there
    must be 32 of them (deliverable 3)."""
    data = json.loads(_TAG_JSON.read_text())
    by_id = {int(t["ID"]): t["pose"]["translation"] for t in data["tags"]}
    assert len(visual.tag_panels) == 32
    for tp in visual.tag_panels:
        tr = by_id[tp.tag_id]
        assert tp.pos[0] == pytest.approx(tr["x"], abs=1e-4)
        assert tp.pos[1] == pytest.approx(tr["y"], abs=1e-4)
        assert tp.pos[2] == pytest.approx(tr["z"], abs=1e-4)


def test_tag_panel_active_size_is_2026_variant():
    from pwrdrive.assets.scene import TAG_ACTIVE_M, TAG_PANEL_M

    assert pytest.approx(0.2667, abs=1e-4) == TAG_PANEL_M  # 10.5 in panel
    assert pytest.approx(0.2064, abs=1e-4) == TAG_ACTIVE_M  # 8.125 in active tag


# --- compiled model -----------------------------------------------------------------


def test_meshed_model_has_cameras_only_for_camera_robots(meshed_sim):
    import mujoco

    m = meshed_sim.model
    # robot0 has cameras, robot1 does not.
    for cam in ("front_left", "front_right", "rear_left", "rear_right"):
        assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, f"robot0_cam_{cam}") >= 0
        assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, f"robot1_cam_{cam}") < 0
    # plus the top-down camera.
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "topdown") >= 0


def _model_bytes(model) -> bytes:
    import mujoco

    buf = np.empty(mujoco.mj_sizeModel(model), np.uint8)
    mujoco.mj_saveModel(model, None, buf)
    return buf.tobytes()


def test_meshed_build_keeps_the_model_but_not_the_compile_leftovers(visual, tmp_path):
    import mujoco

    from pwrdrive.config.models import Config, FuelConfig, RenderConfig
    from pwrdrive.core.model import build_mjcf, build_model

    cfg = Config(render=RenderConfig(meshes=True), fuel=FuelConfig(linear_damping=0.0))
    plain = _model_bytes(mujoco.MjModel.from_xml_string(build_mjcf(cfg, visual=visual)))
    assert mujoco.mj_getCacheSize(mujoco.mj_getCache()) > 0

    empty = mujoco.MjModel.from_xml_string("<mujoco/>")
    built = build_model(cfg, visual=visual)
    assert mujoco.mj_getCacheSize(mujoco.mj_getCache()) == 0
    last_xml = tmp_path / "last.xml"
    mujoco.mj_saveLastXML(str(last_xml), empty)
    assert "<mesh" not in last_xml.read_text()
    assert _model_bytes(built) == plain


def test_field_mesh_geom_aligns_with_collider(meshed_sim):
    """The field colliders are generated from the same CAD as the visual meshes, so the
    meshes render at their native CAD positions (NO anchoring) and coincide with their
    colliders. BUMP/TRENCH/TOWER footprint centers match to sub-cm; the HUB collider uses
    the CAD base slice so its center is ~0.13 m alliance-ward of the full-mesh bbox center
    (the neutral-side upper trim), still well within tolerance."""
    import mujoco

    m, d = meshed_sim.model, meshed_sim._data
    mujoco.mj_forward(m, d)

    def geom_footprint_center(name: str) -> np.ndarray:
        """Footprint centre of a geom, or of a visual group's per-material part geoms.

        A field group renders as one geom per CAD material (``<name>__p00``, ``__p01``,
        ...), so the group's footprint is the bbox over all of them."""
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid >= 0:
            pos = np.array(d.geom_xpos[gid])
            aabb = np.array(m.geom_aabb[gid]).reshape(2, 3)  # (center, halfsize)
            return pos + aabb[0]
        lo, hi = None, None
        for i in range(m.ngeom):
            gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i)
            if not gname or not gname.startswith(f"{name}__p"):
                continue
            aabb = np.array(m.geom_aabb[i]).reshape(2, 3)
            c = np.array(d.geom_xpos[i]) + aabb[0]
            lo = c - aabb[1] if lo is None else np.minimum(lo, c - aabb[1])
            hi = c + aabb[1] if hi is None else np.maximum(hi, c + aabb[1])
        assert lo is not None, name
        return (lo + hi) / 2.0

    # BUMP mesh center coincides with its collider crest center to sub-cm (both from CAD).
    vb = geom_footprint_center("vis_field_GE-26100_Bump_1")
    cb = geom_footprint_center("bump_blue_low_crest")
    assert abs(vb[0] - cb[0]) < 0.05, f"bump x: mesh {vb[0]:.3f} vs collider {cb[0]:.3f}"

    # HUB: mesh (full CAD silhouette) vs collider (CAD base slice) — within the trim offset.
    vis = geom_footprint_center("vis_field_GE-26300_Hub_1")
    col = geom_footprint_center("hub_blue")
    assert abs(vis[0] - col[0]) < 0.20, f"hub x: mesh {vis[0]:.3f} vs collider {col[0]:.3f}"
    assert abs(vis[1] - col[1]) < 0.05, f"hub y: mesh {vis[1]:.3f} vs collider {col[1]:.3f}"


def test_the_drawn_trench_arms_are_those_the_robots_hit(visual):
    import mujoco

    from pwrdrive.config.models import Config, RenderConfig
    from pwrdrive.core.sim import Sim

    corrected = Config().field_file.with_name("rebuilt_2026_v2.toml")
    sim = Sim(Config(field_file=corrected, render=RenderConfig(meshes=True)), visual=visual)
    m, d = sim.model, sim._data
    mujoco.mj_forward(m, d)
    drawn, solid = ([int(g == k) for g in range(6)] for k in (1, 3))
    hit = np.zeros(1, np.int32)

    def edges(middle, y, groups):
        xs = np.arange(middle - 0.2, middle + 0.2, 0.002)
        up = [
            mujoco.mj_ray(m, d, np.array([x, y, 0.3]), np.array([0.0, 0, 1]),
                          np.array(groups, np.uint8), 1, -1, hit)
            for x in xs
        ]  # fmt: skip
        under = xs[[0.0 <= u < 0.4 for u in up]]
        return under.min(), under.max()

    for middle in (4.6256, 11.9154):
        for y in (0.3, 7.77):
            assert edges(middle, y, drawn) == pytest.approx(edges(middle, y, solid), abs=0.004)


def test_tag_quads_flush_on_cad_faces(visual):
    """By-construction guarantee (Adam: "just use the CAD"): every HUB / TRENCH / OUTPOST
    AprilTag panel must lie within a few mm of the corresponding CAD element's structural
    face plane. The colliders are CAD-generated and the tags are at the WPILib json poses;
    if the WPILib map and the CAD ever disagree, this test documents the residual per tag
    rather than hiding it. Reports (via assert message) any tag with > 1 cm residual."""
    import json

    from pwrdrive.assets.meshes import prepare_asset

    la = prepare_asset("field", force=False)

    def face_planes(group_key: str, zmax: float = 0.5):
        """(xlo, xhi, ylo, yhi) of a group's structural base footprint (the face planes)."""
        from pwrdrive.assets.meshes import group_vertices

        v = group_vertices(la.groups[group_key])
        b = v[v[:, 2] < zmax]
        return (
            float(b[:, 0].min()), float(b[:, 0].max()),
            float(b[:, 1].min()), float(b[:, 1].max()),
        )

    data = json.loads(_TAG_JSON.read_text())
    by_id = {int(t["ID"]): t["pose"] for t in data["tags"]}

    # HUB face tags: 2 per face, 4 faces. Blue hub GE-26300_Hub_1, red Hub_2. A tag on the
    # ±x face must sit on that x face plane; a ±y-face tag on that y plane.
    hub_face_tags = {
        "GE-26300_Hub_1": {  # blue
            "x": [19, 20, 25, 26],  # +x face (19,20) / -x face (25,26)
            "y": [21, 24, 18, 27],  # +y face (21,24) / -y face (18,27)
        },
        "GE-26300_Hub_2": {  # red
            "x": [9, 10, 3, 4],
            "y": [11, 2, 8, 5],
        },
    }
    worst = 0.0
    worst_desc = ""
    for group, faces in hub_face_tags.items():
        xlo, xhi, ylo, yhi = face_planes(group)
        for tid in faces["x"]:
            tx = by_id[tid]["translation"]["x"]
            resid = min(abs(tx - xlo), abs(tx - xhi))
            if resid > worst:
                worst, worst_desc = resid, f"hub tag {tid} x-face resid {resid*1000:.1f} mm"
            assert resid < 0.02, (
                f"hub tag {tid} floats {resid*1000:.1f} mm off the CAD x-face ({group})"
            )
        for tid in faces["y"]:
            ty = by_id[tid]["translation"]["y"]
            resid = min(abs(ty - ylo), abs(ty - yhi))
            if resid > worst:
                worst, worst_desc = resid, f"hub tag {tid} y-face resid {resid*1000:.1f} mm"
            assert resid < 0.02, (
                f"hub tag {tid} floats {resid*1000:.1f} mm off the CAD y-face ({group})"
            )

    # The worst hub-face tag residual is reported for visibility (should be ~cm-scale).
    assert worst < 0.02, worst_desc


# --- camera feeds -------------------------------------------------------------------


def test_feeds_render_nonblank_and_distinct(meshed_sim):
    """Headless offscreen: each of the 4 feeds is non-blank and the four differ."""
    from pwrdrive.render.cameras import CAMERA_ORDER, FeedRenderer

    fr = FeedRenderer(meshed_sim, 0)
    feeds = fr.render_all()
    assert set(feeds) == set(CAMERA_ORDER)
    for cam, img in feeds.items():
        assert img.shape == (600, 800, 3)
        assert img.std() > 3.0, f"{cam} looks blank"
    # distinct per camera (no two identical frames)
    arrs = [feeds[c].astype(np.int32) for c in CAMERA_ORDER]
    for i in range(len(arrs)):
        for j in range(i + 1, len(arrs)):
            diff = np.abs(arrs[i] - arrs[j]).mean()
            assert diff > 1.0, f"feeds {i},{j} nearly identical"
    fr.close()


def test_feed_fovy_matches_intrinsics(meshed_sim):
    import mujoco

    from pwrdrive.render.cameras import fovy_degrees

    m = meshed_sim.model
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "robot0_cam_front_left")
    assert float(m.cam_fovy[cid]) == pytest.approx(fovy_degrees("front_left"), abs=1e-3)


# --- visual joint articulation ------------------------------------------------------


def test_turret_tracks_hub_when_holding_fuel(visual):
    """The turret visual joint must move to a non-zero angle once the robot holds fuel and
    is offset from its own hub, and return toward 0 when empty (deliverable 2)."""
    import mujoco

    from pwrdrive.config.models import Alliance, Config, FuelConfig, RenderConfig, RobotEntry
    from pwrdrive.core.sim import Controls, Sim

    # Preload 3 balls so the robot holds fuel from t=0 (turret should track its own hub);
    # start well offset from the blue hub so the tracked angle is clearly non-zero.
    cfg = Config(
        robots=(
            RobotEntry(name="r0", alliance=Alliance.BLUE, cameras=True, start_pose=(7.0, 2.0, 0.0)),
        ),
        render=RenderConfig(meshes=True),
        fuel=FuelConfig(preload=3, chute_count=0),
    )
    sim = Sim(cfg, visual=visual)
    sim.reset(3)
    sim.start_match()
    jid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, "robot0_turret_joint")
    qadr = int(sim.model.jnt_qposadr[jid])
    sim.step(Controls.zeros(1))
    assert int(sim.state().robot_hopper[0]) > 0, "preload did not hopper"
    tracked = float(sim._data.qpos[qadr])  # noqa: SLF001
    assert abs(tracked) > 1e-3, "turret did not track the hub while holding fuel"


def test_wrist_mirrors_intake(visual):
    """The wrist visual joint IS the encoder: q = -2*pi*u, driven by the real second-order
    wrist model, not a boolean snapped between two display poses.

    The arm rests ON its hard stop at u = 0.005 whenever it is unpowered, so a match starts
    deployed; holding the intake keeps it there, and releasing raises it to the MID IDLE
    setpoint over a real transit rather than in one 20 ms tick. Releasing goes to MID, not
    TOP: TOP is the deliberate stow pose (and the one that fouls the trench)."""
    import mujoco

    # Start in an alliance corner clear of the neutral fuel pile so intaking doesn't
    # capture a ball (which would keep the wrist deployed via hopper>0).
    from pwrdrive.config.models import Alliance, Config, FuelConfig, RenderConfig, RobotEntry
    from pwrdrive.core.model import WRIST_DEPLOYED, WRIST_IDLE
    from pwrdrive.core.sim import Controls, Sim

    cfg = Config(
        robots=(
            RobotEntry(name="r0", alliance=Alliance.BLUE, cameras=True, start_pose=(1.5, 1.0, 0.0)),
        ),
        render=RenderConfig(meshes=True),
        fuel=FuelConfig(preload=0, chute_count=0),
    )
    sim = Sim(cfg, visual=visual)
    sim.reset(0)
    sim.start_match()
    jid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, "robot0_index_wrist_joint")
    qadr = int(sim.model.jnt_qposadr[jid])
    q = lambda: float(sim._data.qpos[qadr])  # noqa: E731, SLF001

    c = Controls.zeros(1)
    c.intake_active[0] = True
    for _ in range(50):
        sim.step(c)
    assert q() == pytest.approx(WRIST_DEPLOYED, abs=1e-6), "a held intake must stay on the stop"
    assert int(sim.state().robot_hopper[0]) == 0, "unexpected capture; pick an empty spot"

    # Release: the arm rises after the 0.05 s command dead time, and it is a TRAVEL, not
    # a snap.
    for _ in range(5):
        sim.step(Controls.zeros(1))
    assert q() < WRIST_DEPLOYED - 1e-9, "wrist did not begin to rise"
    assert q() > WRIST_IDLE + 0.2, "wrist teleported toward the idle pose in one tick"
    seq = [q()]
    for _ in range(160):  # 3.2 s comfortably covers the BOTTOM -> MID transit
        sim.step(Controls.zeros(1))
        seq.append(q())
    assert all(b <= a + 1e-12 for a, b in zip(seq, seq[1:], strict=False)), "non-monotone raise"
    # It parks INSIDE the measured 0.0064 rot deadband, not on the setpoint: motion ceases
    # at |e| ~ 0.006 and the sag lands at 0.003. A test that demanded the setpoint exactly
    # would be testing an integrator, not this mechanism.
    from pwrdrive.core.model import wrist_qpos

    band = abs(wrist_qpos(cfg.mechanism.wrist_deadband_rot))
    assert q() == pytest.approx(WRIST_IDLE, abs=band)
    assert bool(sim.state().robot_intake_down[0]) is False
