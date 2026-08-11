"""The field is lit from overhead, not from the camera lens.

The regression these guard is silent and expensive: a scene lit only by MuJoCo's
camera-attached headlight has its brightness track the camera instead of the world, so
every rendered frame the perception stack trains or is measured on carries a lighting
model the hardware will never see. The mesh-free tests run everywhere; the ones that
render need the converted CAD build cache and skip cleanly without it.

Reproduce the numbers behind the thresholds with:
    uv run python scripts/perception/lighting_measure.py incidence
    uv run python scripts/perception/lighting_measure.py cost
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from pwrdrive.assets.meshes import DEFAULT_BUILD_DIR
from pwrdrive.config.models import Config, Lighting, RenderConfig, RobotEntry
from pwrdrive.core.model import build_mjcf

_FIELD_MANIFEST = DEFAULT_BUILD_DIR / "field" / "manifest.json"
_ROBOT_MANIFEST = DEFAULT_BUILD_DIR / "robot" / "manifest.json"
_TAG_JSON = Path(__file__).resolve().parents[1] / "assets" / "field" / "2026-rebuilt-welded.json"

needs_meshes = pytest.mark.skipif(
    not (_FIELD_MANIFEST.exists() and _ROBOT_MANIFEST.exists() and _TAG_JSON.exists()),
    reason="converted OBJ build cache / tag json absent",
)


def _xml(**lighting) -> ET.Element:
    cfg = Config(render=RenderConfig(lighting=Lighting(**lighting)))
    return ET.fromstring(build_mjcf(cfg))


def test_default_scene_has_fixed_lights_and_no_headlight():
    root = _xml()
    lights = root.findall("worldbody/light")
    assert len(lights) == 8, "the field must be lit by fixed fixtures, not by the camera"
    for lg in lights:
        assert float(lg.get("pos").split()[2]) > 3.0, "fixtures belong overhead"
        assert lg.get("dir") == "0 0 -1"
    hl = root.find("visual/headlight")
    assert [float(v) for v in hl.get("diffuse").split()] == [0.0, 0.0, 0.0], (
        "a dim headlight is still glued to the lens; world-invariant fill is `ambient`"
    )


def test_headlight_mode_still_reproduces_the_old_scene():
    root = _xml(mode="headlight")
    assert root.findall("worldbody/light") == []
    assert root.find("visual/headlight").get("diffuse") == "0.7 0.7 0.7"


def test_more_fixtures_than_mujoco_can_render_is_rejected():
    """MuJoCo renders at most 8 lights; a 4x3 grid would silently drop four."""
    with pytest.raises(ValueError, match="most 8 lights"):
        Lighting(cols=4, rows=3)


def test_shadows_are_off_by_default():
    """+21 ms/frame per casting light, against a <=9% carpet luminance change."""
    assert Lighting().shadows is False
    root = _xml()
    assert all(lg.get("castshadow") == "false" for lg in root.findall("worldbody/light"))
    assert root.find("visual/quality").get("shadowsize") == "0"


def test_shadow_casters_are_a_subset_when_asked_for():
    root = _xml(shadows=True, shadow_casters=2)
    casters = [lg.get("castshadow") for lg in root.findall("worldbody/light")]
    assert casters.count("true") == 2
    assert root.find("visual/quality").get("shadowsize") == "2048"


def test_apriltags_are_not_self_luminous():
    """An emissive tag cannot be shadowed or dimmed — the one thing a real detector has
    to survive. Costs no detection range to remove (lighting_ab.py tags: 1.5-6.0 m either
    way), only the synthetic 2x decision-margin cushion."""
    from pwrdrive.assets.scene import build_visual_assets

    if not _TAG_JSON.exists() or not _FIELD_MANIFEST.exists():
        pytest.skip("tag json / build cache absent")
    visual = build_visual_assets(tag_json=_TAG_JSON)
    cfg = Config(render=RenderConfig(meshes=True))
    root = ET.fromstring(build_mjcf(cfg, visual=visual))
    tag_mats = [
        m for m in root.findall("asset/material") if (m.get("name") or "").startswith("mat_tag")
    ]
    assert tag_mats, "expected AprilTag panel materials"
    for m in tag_mats:
        assert float(m.get("emission", "0")) == 0.0


@pytest.fixture(scope="module")
def lit_model():
    import mujoco

    from pwrdrive.assets.scene import build_visual_assets

    cfg = Config(
        robots=(RobotEntry(name="r0", cameras=True, start_pose=(7.0, 4.0, 0.0)),),
        render=RenderConfig(meshes=True, width=800, height=600),
    )
    visual = build_visual_assets(tag_json=_TAG_JSON)
    return mujoco.MjModel.from_xml_string(build_mjcf(cfg, visual=visual))


def _carpet_luma_vs_tilt(model, elevations):
    """Luminance of ONE carpet patch as the camera tilts, world frozen."""
    import mujoco

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    r = mujoco.Renderer(model, height=300, width=300)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [8.27, 1.6, 0.0]  # open carpet, clear of hub / bump / trench
    cam.distance = 2.5
    cam.azimuth = 90.0
    out = []
    try:
        for e in elevations:
            cam.elevation = e
            r.update_scene(data, camera=cam)
            px = r.render()[140:160, 140:160].astype(np.float64)
            luma = 0.2126 * px[..., 0] + 0.7152 * px[..., 1] + 0.0722 * px[..., 2]
            out.append(float(luma.mean()))
    finally:
        r.close()
    return out


@needs_meshes
def test_scene_brightness_does_not_track_the_camera(lit_model):
    """The headlight's signature: one carpet patch swung 2.18x in luminance purely
    because the camera moved. Fixed fixtures measure 1.03x."""
    vals = _carpet_luma_vs_tilt(lit_model, [-90.0, -60.0, -45.0, -30.0, -20.0])
    assert min(vals) > 10.0, f"carpet unlit at some camera angle: {vals}"
    assert max(vals) / min(vals) < 1.20, (
        f"carpet luminance swung {max(vals) / min(vals):.2f}x with only the camera "
        f"moving — the scene is being lit from the lens: {vals}"
    )


@needs_meshes
def test_onboard_frames_use_the_dynamic_range(lit_model):
    """Neither rail: clipping distorts a saturated colour's hue enough to move a chroma
    threshold (it flipped fuel_detect's yellow gate on the depot floor), and crushed
    blacks are what the headlight did to every near-field floor."""
    import mujoco

    from pwrdrive.render.cameras import CAMERA_ORDER, camera_name

    data = mujoco.MjData(lit_model)
    mujoco.mj_forward(lit_model, data)
    r = mujoco.Renderer(lit_model, height=600, width=800)
    try:
        for cam in CAMERA_ORDER:
            cid = mujoco.mj_name2id(
                lit_model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name(0, cam)
            )
            r.update_scene(data, camera=cid)
            v = r.render().max(axis=2)
            assert (v >= 254).mean() < 0.02, f"{cam}: {(v >= 254).mean():.1%} of pixels clipped"
            assert (v < 25).mean() < 0.05, f"{cam}: {(v < 25).mean():.1%} of pixels crushed"
    finally:
        r.close()


@needs_meshes
def test_top_down_never_pays_for_shadow_maps():
    """A shadow cast from 9 m up hides under the object that cast it when the view is
    from straight above, so the top-down renderer opts out at the scene flag whatever the
    model declares."""
    import mujoco

    from pwrdrive.assets.scene import build_visual_assets
    from pwrdrive.core.sim import Sim
    from pwrdrive.render.topdown import TopDownRenderer

    cfg = Config(
        render=RenderConfig(
            meshes=True, width=800, height=600, lighting=Lighting(shadows=True)
        )
    )
    sim = Sim(cfg, visual=build_visual_assets(tag_json=_TAG_JSON))
    sim.reset(0)
    td = TopDownRenderer(sim)
    try:
        td.render()
        assert td._renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] == 0  # noqa: SLF001
    finally:
        td.close()
