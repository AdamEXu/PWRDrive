"""The CAD meshes look the same drawn from vertex buffers as from MuJoCo's display lists."""

from __future__ import annotations

import sys

import mujoco
import numpy as np
import pytest

from pwrdrive.render.static_meshes import StaticMeshRenderer

SCENE = """
<mujoco>
  <visual><global offwidth="320" offheight="240"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="32" height="32"
             rgb1="1 0 0" rgb2="0 0 1"/>
    <material name="grid" texture="grid"/>
    <material name="steel" rgba=".5 .6 .7 1" specular=".9" shininess=".8"/>
    <mesh name="box" vertex="-1 -1 -1  1 -1 -1  -1 1 -1  1 1 -1
                             -1 -1 1  1 -1 1  -1 1 1  1 1 1" scale=".3 .2 .1"/>
    <mesh name="ball" builtin="sphere" params="3" scale=".25 .25 .25"/>
    <mesh name="tag" builtin="sphere" params="1" scale=".2 .2 .2"/>
  </asset>
  <worldbody>
    <light pos="1 -2 3" dir="-.3 .5 -1" castshadow="{shadow}"/>
    <light pos="-2 -1 3" dir=".5 .3 -1" diffuse=".4 .4 .4" castshadow="false"/>
    <camera name="eye" pos="0 -2 1.6" xyaxes="1 0 0 0 .62 .78"/>
    <geom type="plane" size="3 3 .1" rgba=".3 .3 .3 1"/>
    <geom name="steel" type="mesh" mesh="box" material="steel" pos="-.5 0 .4" euler="20 30 40"/>
    <geom name="red" type="mesh" mesh="box" rgba=".9 .1 .1 1" pos=".5 .3 .3" euler="0 -30 70"/>
    <geom name="round" type="mesh" mesh="ball" rgba=".1 .8 .2 1" pos="0 .4 .4"/>
    <geom name="glass" type="mesh" mesh="ball" rgba=".2 .4 1 .4" pos="-.1 -.4 .5"/>
    <geom name="film" type="mesh" mesh="box" rgba="1 1 .2 .3" pos=".1 -.7 .5" euler="60 0 0"/>
    <geom name="tag" type="mesh" mesh="tag" material="grid" pos=".6 -.4 .3"/>
    <geom name="collider" type="mesh" mesh="ball" group="3" pos="0 0 .8"/>
    <geom type="sphere" size=".12" rgba=".9 .8 .1 1" pos=".2 0 .3"/>
  </worldbody>
</mujoco>
"""

mac_only = pytest.mark.skipif(sys.platform != "darwin", reason="other systems keep the lists")


def _model(shadow: str = "false") -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = mujoco.MjModel.from_xml_string(SCENE.format(shadow=shadow))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def _picture(renderer, data) -> np.ndarray:
    renderer.update_scene(data, camera="eye")
    return renderer.render().astype(int)


def _pixels_apart(a: np.ndarray, b: np.ndarray) -> int:
    return int((np.abs(a - b).max(axis=2) > 8).sum())


def _drawn(renderer: StaticMeshRenderer, model) -> set[str]:
    return {model.geom(g).name for g in renderer._geoms}


@pytest.fixture
def pair():
    model, data = _model()
    with (
        mujoco.Renderer(model, 240, 320) as lists,
        StaticMeshRenderer(model, 240, 320) as buffers,
    ):
        yield model, data, lists, buffers


@mac_only
def test_only_plain_visible_meshes_leave_the_display_lists(pair):
    model, _, _, buffers = pair
    assert _drawn(buffers, model) == {"steel", "red", "round", "glass", "film"}


def test_the_picture_is_the_one_mujoco_draws(pair):
    _, data, lists, buffers = pair
    expected = _picture(lists, data)
    for _ in range(2):
        assert _pixels_apart(_picture(buffers, data), expected) < 40


def test_poses_colours_and_groups_changed_later_show(pair):
    model, data, lists, buffers = pair
    before = _picture(buffers, data)
    data.geom_xpos[model.geom("red").id] += (-0.2, 0.1, 0.2)
    model.geom("round").rgba[:] = (0.9, 0.2, 0.9, 1)
    model.mat_rgba[model.mat("steel").id] = (0.9, 0.5, 0.1, 0.5)
    model.geom("film").group[:] = 3
    after = _picture(buffers, data)
    assert _pixels_apart(before, after) > 1000
    assert _pixels_apart(after, _picture(lists, data)) < 40


def test_hidden_geoms_are_not_drawn(pair):
    model, data, lists, _ = pair
    red = model.geom("red").id
    whole = _picture(lists, data)
    with StaticMeshRenderer(model, 240, 320, hidden={red}) as buffers:
        buffers.update_scene(data, camera="eye")
        for g in buffers.scene.geoms[: buffers.scene.ngeom]:
            if g.objid == red:
                g.rgba[3] = 0
        without = buffers.render().astype(int)
    model.geom("red").rgba[3] = 0
    assert _pixels_apart(without, whole) > 500
    assert _pixels_apart(without, _picture(lists, data)) < 40


def test_a_model_with_shadows_keeps_the_lists_unless_the_caller_turns_them_off():
    model, data = _model(shadow="true")
    with (
        mujoco.Renderer(model, 240, 320) as lists,
        StaticMeshRenderer(model, 240, 320) as shadowed,
        StaticMeshRenderer(model, 240, 320, shadows=False) as flat,
    ):
        assert not _drawn(shadowed, model)
        np.testing.assert_array_equal(_picture(shadowed, data), _picture(lists, data))
        for r in (lists, flat):
            r.update_scene(data, camera="eye")
            r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        assert _pixels_apart(flat.render().astype(int), lists.render().astype(int)) < 40


@pytest.mark.parametrize("why", ["reflective material", "clear primitive", "clear textured mesh"])
def test_scenes_that_need_mujocos_order_keep_the_lists(why):
    model, _ = _model()
    if why == "reflective material":
        model.mat_reflectance[model.mat("steel").id] = 0.5
    elif why == "clear textured mesh":
        model.mat_rgba[model.mat("grid").id, 3] = 0.5
    else:
        model.geom_rgba[model.ngeom - 1, 3] = 0.5
    with StaticMeshRenderer(model, 240, 320) as renderer:
        assert not _drawn(renderer, model)
