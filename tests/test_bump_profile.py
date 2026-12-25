"""The bumps' cross-section measured from the field CAD (scripts/measure_bump_profile.py), the
colliders of rebuilt_2026_v2.toml, which have it, and those of rebuilt_2026.toml, which stay wrong
because old recordings and learned drivers name that file."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
import pygltflib
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import measure_bump_profile as bump  # noqa: E402

pytestmark = pytest.mark.field("2026_v2")
BUMPS = ["bump_blue_low", "bump_blue_high", "bump_red_low", "bump_red_high"]
GROUP = dict(zip(BUMPS, (1, 2, 3, 4), strict=True))
CENTRE_X = {"blue": 4.6256, "red": 11.9154}
DOWN = np.array([0.0, 0.0, -1.0])
IN = 0.0254
OLD_FIELD = REPO / "assets/field/rebuilt_2026.toml"


@pytest.fixture(scope="module")
def stored(p0_fixture) -> dict:
    return json.loads(p0_fixture("BUMP-PROFILE").read_text())


@pytest.fixture(scope="module")
def cad(p0_fixture) -> dict[str, np.ndarray]:
    names = [*bump.GROUPS, *bump.LANDMARKS.values()]
    return bump.read_glb(p0_fixture("CAD-FIELD-GLB"), names, 16.541, 8.069)


@pytest.fixture(scope="module")
def fresh(cad) -> dict[str, dict]:
    marks = {name: cad[node] for name, node in bump.LANDMARKS.items()}
    return {
        name: {"reachable_y_m": bump.clear_width(marks, name, 8.069)} | bump.measure(cad[node])
        for node, name in bump.GROUPS.items()
    }


# --- a wedge of known shape -----------------------------------------------------------------


def _prism(outline_xz: list[tuple[float, float]], y0: float, y1: float) -> np.ndarray:
    a = [(x, y0, z) for x, z in outline_xz]
    b = [(x, y1, z) for x, z in outline_xz]
    n = len(outline_xz)
    triangles = []
    for i in range(1, n - 1):
        triangles += [(a[0], a[i], a[i + 1]), (b[0], b[i], b[i + 1])]
    for i in range(n):
        j = (i + 1) % n
        triangles += [(a[i], a[j], b[j]), (a[i], b[j], b[i])]
    return np.array(triangles)


def _write_glb(path: Path, name: str, field_points: np.ndarray) -> None:
    """On a 10 m by 6 m field: the mesh in inches, its node scaled to metres, inside a node that is
    a quarter turn about the vertical and stands 0.5 m along glTF X and 0.25 m along glTF Z."""
    x, y, z = field_points.reshape(-1, 3).T
    east, up, south = x - 5.0, z, 3.0 - y
    local = np.column_stack([-(south - 0.25), up, east - 0.5]) / IN
    data = local.astype("<f4").tobytes()
    doc = pygltflib.GLTF2(
        scene=0,
        scenes=[pygltflib.Scene(nodes=[0])],
        nodes=[
            pygltflib.Node(name="field", children=[1]),
            pygltflib.Node(name=name, children=[2], translation=[0.5, 0.0, 0.25],
                           rotation=[0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5)]),
            pygltflib.Node(name="plate", mesh=0, scale=[IN, IN, IN]),
        ],
        meshes=[pygltflib.Mesh(primitives=[
            pygltflib.Primitive(attributes=pygltflib.Attributes(POSITION=0))])],
        accessors=[pygltflib.Accessor(
            bufferView=0, componentType=pygltflib.FLOAT, count=len(local), type="VEC3",
            min=local.min(0).tolist(), max=local.max(0).tolist())],
        bufferViews=[pygltflib.BufferView(buffer=0, byteLength=len(data))],
        buffers=[pygltflib.Buffer(byteLength=len(data))],
    )  # fmt: skip
    doc.set_binary_blob(data)
    doc.save(str(path))


WEDGE = [(2.0, 0.0), (2.0, 0.010), (2.4, 0.110), (2.45, 0.110), (2.95, 0.030), (2.95, 0.0)]
DENTED = [(2.0, 0.0), (2.0, 0.010), (2.1, 0.035), (2.1, 0.020), (2.2, 0.045), (2.2, 0.060),
          (2.4, 0.110), (2.45, 0.110), (2.95, 0.030), (2.95, 0.0)]  # fmt: skip


@pytest.fixture(scope="module")
def wedge(tmp_path_factory) -> dict:
    """Slopes 1:4 and 4:25, y from 1.0 to 1.8 m, over a lower frame from 0.8 to 1.85 m. Between
    1.10 and 1.24 m a pocket, 15 mm deep, is cut into the first ramp."""
    path = tmp_path_factory.mktemp("wedge") / "wedge.glb"
    parts = [_prism(WEDGE, 1.0, 1.1), _prism(DENTED, 1.1, 1.24), _prism(WEDGE, 1.24, 1.8),
             _prism([(2.05, 0.0), (2.05, 0.005), (2.9, 0.005), (2.9, 0.0)], 0.8, 1.85)]  # fmt: skip
    _write_glb(path, "a wedge", np.concatenate(parts))
    return bump.measure(bump.read_glb(path, ["a wedge"], 10.0, 6.0)["a wedge"])


# The mesh is stored in 32 bit floats of inches: a hundredth of a millimetre is far above that.
def test_a_known_wedge_is_measured_in_metres_at_its_place_on_the_field(wedge):
    assert wedge["toe_lo_x_m"] == pytest.approx(2.0, abs=1e-5)
    assert wedge["toe_hi_x_m"] == pytest.approx(2.95, abs=1e-5)
    assert wedge["depth_x_m"] == pytest.approx(0.95, abs=1e-5)
    assert wedge["height_m"] == pytest.approx(0.110, abs=1e-5)
    assert (wedge["y_lo_m"], wedge["y_hi_m"]) == pytest.approx((1.0, 1.8), abs=1e-5)
    assert wedge["all_parts_bbox_m"][0] == pytest.approx([2.0, 0.8, 0.0], abs=1e-5)
    assert wedge["all_parts_bbox_m"][1] == pytest.approx([2.95, 1.85, 0.110], abs=1e-5)


def test_a_known_wedges_ramps_crest_and_lips_are_told_apart(wedge):
    assert wedge["ramp_lo"]["angle_deg"] == pytest.approx(14.0362, abs=1e-3)
    assert wedge["ramp_hi"]["angle_deg"] == pytest.approx(9.0903, abs=1e-3)
    assert wedge["crest_width_mm"] == pytest.approx(50.0, abs=0.01)
    assert wedge["ridge_lo_x_m"] == pytest.approx(2.4, abs=1e-5)
    assert wedge["toe_lip_top_lo_mm"] == pytest.approx(10.0, abs=0.01)
    assert wedge["toe_lip_top_hi_mm"] == pytest.approx(30.0, abs=0.01)
    assert np.array(wedge["outline_xz_m"]) == pytest.approx(np.array(WEDGE), abs=1e-5)
    assert wedge["outline_worst_mm"] < 0.01


def _at(measured: dict, z_mm: list[float], x: float) -> float:
    return z_mm[round((x - measured["x_start_m"]) / measured["x_step_m"])]


def test_a_known_wedges_heights_are_those_of_its_uppermost_surface(wedge):
    for x, z in (
        (1.9, 0.0),
        (2.04, 20.0),
        (2.15, 47.5),
        (2.3, 85.0),
        (2.42, 110.0),
        (2.7, 70.0),
        (3.0, 0.0),
    ):
        assert _at(wedge, wedge["surface_z_mm"], x) == pytest.approx(z, abs=0.01), f"x = {x}"
    pocket = [_at(wedge, s["z_mm"], 2.15) for s in wedge["sections"] if 1.1 < s["y_m"] < 1.24]
    ramp = [_at(wedge, s["z_mm"], 2.15) for s in wedge["sections"] if not 1.1 < s["y_m"] < 1.24]
    assert len(pocket) == 2 and len(ramp) == 9
    assert pocket == pytest.approx([32.5] * 2, abs=0.01)
    assert ramp == pytest.approx([47.5] * 9, abs=0.01)


# --- the stored profile ---------------------------------------------------------------------


def test_the_cad_lies_in_the_wpilib_field_frame(stored, cad):
    """The towers stand 0.29 m off the field's centre line, on opposite sides: of the parts used
    here only they show a mirrored field. Positions are those of the AprilTags."""

    def middle(what: str, axis: int) -> float:
        points = cad[bump.LANDMARKS[what]][:, :, axis]
        return (points.min() + points.max()) / 2.0

    limit = 2e-4  # the CAD and WPILib's layout are rounded apart by up to 0.14 mm
    assert middle("tower_blue", 1) == pytest.approx(3.7457, abs=limit)
    assert middle("tower_red", 1) == pytest.approx(4.3236, abs=limit)
    assert middle("tower_blue", 0) < 1.0 and middle("tower_red", 0) > 15.5
    for name in BUMPS:
        side = name.split("_")[1]
        assert stored["bumps"][name]["centre_x_m"] == pytest.approx(CENTRE_X[side], abs=limit)
    assert len(stored["frame_checks"]) == 8
    assert max(abs(c["difference_mm"]) for c in stored["frame_checks"]) < 0.2


@pytest.mark.parametrize("name", BUMPS)
@pytest.mark.parametrize("source", ["stored", "fresh"])
def test_the_bump_is_two_15_degree_plates_that_end_in_a_15_mm_lip(stored, fresh, source, name):
    b = (stored["bumps"] if source == "stored" else fresh)[name]
    centre = CENTRE_X[name.split("_")[1]]
    tight = 2e-6
    assert b["depth_x_m"] == pytest.approx(1.127636, abs=tight)
    assert b["toe_lo_x_m"] - centre == pytest.approx(-0.563818, abs=tight)
    assert b["toe_hi_x_m"] - centre == pytest.approx(0.563818, abs=tight)
    assert b["height_m"] == pytest.approx(0.165423, abs=tight)
    assert b["crest_width_mm"] == pytest.approx(8.162, abs=0.005)
    assert b["toe_lip_top_lo_mm"] == pytest.approx(15.442, abs=0.005)
    assert b["toe_lip_top_hi_mm"] == pytest.approx(15.442, abs=0.005)
    assert b["toe_lip_underside_mm"] == pytest.approx(3.175, abs=0.005)
    for ramp in ("ramp_lo", "ramp_hi"):
        assert b[ramp]["angle_deg"] == pytest.approx(15.0, abs=0.001)
    assert b["outline_worst_mm"] < 0.01
    low = name.endswith("low")
    reach, plate = ((1.5834, 3.4376), (1.584162, 3.440425)) if low else (
        (4.6314, 6.4856), (4.628575, 6.484838))  # fmt: skip
    assert b["reachable_y_m"] == pytest.approx(reach, abs=tight)
    assert (b["y_lo_m"], b["y_hi_m"]) == pytest.approx(plate, abs=tight)


def test_height_angle_and_depth_agree_once_the_lip_is_counted(stored, fresh):
    for b in (stored["bumps"]["bump_blue_low"], fresh["bump_blue_low"]):
        rise = b["height_m"] - b["toe_lip_top_lo_mm"] / 1e3
        run = (b["depth_x_m"] - b["crest_width_mm"] / 1e3) / 2.0
        assert math.degrees(math.atan2(rise, run)) == pytest.approx(15.0, abs=0.001)


@pytest.mark.parametrize("name", BUMPS)
def test_a_fresh_measurement_of_the_cad_equals_the_stored_profile(stored, fresh, name):
    kept, live = stored["bumps"][name], fresh[name]
    lists = ("sections", "across", "surface_z_mm")
    for key in live.keys() - set(lists) - {"ramp_lo", "ramp_hi"}:
        assert np.array(live[key]) == pytest.approx(np.array(kept[key]), abs=2e-6), key
    for ramp in ("ramp_lo", "ramp_hi"):
        assert live[ramp] == pytest.approx(kept[ramp], abs=1e-3), ramp
    assert live["surface_z_mm"] == pytest.approx(kept["surface_z_mm"], abs=2e-3)
    for key, at in (("sections", "y_m"), ("across", "x_m")):
        assert len(live[key]) == len(kept[key]) == {"sections": 11, "across": 2}[key]
        for now, then in zip(live[key], kept[key], strict=True):
            assert now[at] == pytest.approx(then[at], abs=2e-6)
            assert now["z_mm"] == pytest.approx(then["z_mm"], abs=2e-3), f"{key} at {then[at]}"


def _ray_height(model, data, x: float, y: float) -> tuple[float, str]:
    """(height in mm, name) of what a ray from 0.5 m above the carpet meets."""
    geom = np.zeros(1, np.int32)
    fall = mujoco.mj_ray(model, data, np.array([x, y, 0.5]), DOWN, None, 1, -1, geom)
    if fall < 0:
        return 0.0, ""
    return (0.5 - fall) * 1e3, mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(geom[0]))


@pytest.mark.parametrize("name", BUMPS)
def test_mujocos_rays_on_the_raw_obj_meshes_find_the_measured_heights(stored, fresh, name):
    files = sorted((REPO / "assets/build/field").glob(f"GE-26100_Bump_{GROUP[name]}__p??.obj"))
    assert len(files) == 4, "assets/build/field holds no raw OBJ groups of this bump"
    meshes = "".join(f'<mesh name="m{i}" file="{f}" inertia="shell"/>' for i, f in enumerate(files))
    geoms = "".join(f'<geom name="g{i}" type="mesh" mesh="m{i}"/>' for i in range(len(files)))
    model = mujoco.MjModel.from_xml_string(
        f"<mujoco><asset>{meshes}</asset><worldbody>{geoms}</worldbody></mujoco>"
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    for source, kept in (("stored", stored["bumps"][name]), ("fresh", fresh[name])):
        rays, cuts = [], []
        for section in kept["sections"][::3]:
            for i in range(100, len(section["z_mm"]) - 100, 7):
                x = kept["x_start_m"] + i * kept["x_step_m"]
                rays.append(_ray_height(model, data, x, section["y_m"])[0])
                cuts.append(section["z_mm"][i])
        assert len(rays) > 600 and max(rays) > 160.0
        # The seam's walls and the pockets' are nearly upright: a few rays graze them.
        off = np.abs(np.subtract(rays, cuts))
        assert np.percentile(off, 99) < 0.02, f"the rays disagree with the {source} sections"


def test_the_glb_and_the_raw_obj_groups_are_the_same_solid(stored, cad):
    for name in BUMPS:
        kept = stored["glb_against_obj"][name]
        assert kept["triangles_glb"] == kept["triangles_obj"] == 119588
        assert kept["farthest_vertex_um"] <= 1.0
        assert kept["largest_height_difference_mm"] <= 0.005
    group = stored["bumps"]["bump_red_high"]["cad_group"]
    obj = bump.read_obj_group(REPO / "assets/build/field", group)
    fresh = bump.agreement(group, cad[group], obj, bump.measure(cad[group]))
    assert fresh == stored["glb_against_obj"]["bump_red_high"]


@pytest.mark.parametrize("axis", ["length", "width"])
def test_a_cad_2_cm_out_of_the_field_frame_is_refused(tmp_path, monkeypatch, p0_fixture, axis):
    layout = json.loads(bump.LAYOUT.read_text())
    layout["field"][axis] += 0.04
    moved = tmp_path / "layout.json"
    moved.write_text(json.dumps(layout))
    monkeypatch.setattr(bump, "LAYOUT", moved)
    with pytest.raises(ValueError, match="not in the field frame"):
        bump.make_profile(p0_fixture("CAD-FIELD-GLB"), REPO / "assets/build/field")


# --- the colliders ------------------------------------------------------------------------


def _compiled(**config):
    from pwrdrive.config.models import Config
    from pwrdrive.core.model import build_model

    model = build_model(Config(**config))
    assert model.nmesh == 0
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


@pytest.fixture(scope="module")
def box_field():
    return _compiled()


@pytest.fixture(scope="module")
def old_field():
    return _compiled(field_file=OLD_FIELD)


def _span(box_field, points: list[tuple[float, float]], axis: int, name: str):
    """(first, last) coordinate at which the rays meet a collider of that bump above the carpet."""
    model, data = box_field
    met = []
    for x, y in points:
        z, geom = _ray_height(model, data, x, y)
        if geom.startswith(f"{name}_") and z > 0.0:
            met.append((x, y)[axis])
    assert met, f"no ray met {name}"
    return min(met), max(met)


@pytest.mark.parametrize("name", BUMPS)
def test_the_collider_has_the_cads_height_everywhere_along_x(stored, box_field, name):
    kept = stored["bumps"][name]
    centre, y = CENTRE_X[name.split("_")[1]], kept["sections"][5]["y_m"]
    line = [(centre + i * 5e-4, y) for i in range(-1500, 1501)]
    lo, hi = _span(box_field, line, 0, name)
    assert (lo - kept["toe_lo_x_m"]) * 1e3 == pytest.approx(0.0, abs=0.6)
    assert (hi - kept["toe_hi_x_m"]) * 1e3 == pytest.approx(0.0, abs=0.6)
    for offset in (0.0, 0.003, 0.02, 0.05, 0.3, 0.56, 0.57, 0.66):
        for x in (centre - offset, centre + offset):
            cad = float(bump.outline_height(kept["outline_xz_m"], np.array([x]))[0]) * 1e3
            z, _ = _ray_height(*box_field, x, y)
            assert z == pytest.approx(cad, abs=0.05), f"x = {x:.3f}"


@pytest.mark.parametrize("name", BUMPS)
def test_the_collider_is_as_wide_as_the_cads_ramp_plates(stored, box_field, name):
    kept = stored["bumps"][name]
    boxes = [box_field[0].geom(f"{name}_{part}") for part in ("ramp_lo", "crest", "ramp_hi")]
    for box in boxes:
        ends = box.pos[1] - box.size[1], box.pos[1] + box.size[1]
        assert ends == pytest.approx((kept["y_lo_m"], kept["y_hi_m"]), abs=1.5e-4)
    # In front of the HUB and the TRENCH leg, whose faces are at 0.597 m, there is carpet.
    x = CENTRE_X[name.split("_")[1]] - 0.62
    for y in np.arange(kept["y_lo_m"] - 0.4, kept["y_hi_m"] + 0.4, 0.01):
        assert _ray_height(*box_field, x, y)[0] == pytest.approx(0.0, abs=0.01), f"y = {y:.3f}"


def test_no_part_of_the_corrected_fields_bumps_is_off_the_cad(stored, box_field):
    live = bump.make_comparison(stored, box_field[0], 0.0445)
    for name in BUMPS:
        x, y = live["bumps"][name]["F-BUMP-X"], live["bumps"][name]["F-BUMP-Y"]
        assert x.pop("ramp_angle_deg") == pytest.approx(0.0, abs=0.01)
        x.pop("surface_highest_above_cad_at_x_m")
        # At the toe itself the two outlines step 15 mm within a hundredth of a millimetre.
        for edge in ("surface_highest_above_cad_mm", "surface_deepest_below_cad_mm"):
            assert abs(x.pop(edge)) < 15.5
        assert max(map(abs, x.values())) < 0.1, x
        assert max(abs(y[k]) for k in ("width_y_mm", "y_lo_mm", "y_hi_mm")) < 0.15, y


def test_the_old_field_still_has_the_bumps_its_recordings_were_made_on(
    p0_fixture, stored, old_field
):
    kept = json.loads((p0_fixture("BUMP-COLLIDER-P0") / "comparison.json").read_text())
    live = bump.make_comparison(stored, old_field[0], 0.0445)
    assert kept["wheel_radius_m"] == 0.0445
    for name in BUMPS:
        x, y = kept["bumps"][name]["F-BUMP-X"], kept["bumps"][name]["F-BUMP-Y"]
        now = live["bumps"][name]["F-BUMP-X"]
        # Both toes stand equally far above the CAD, so rounding decides which one is named.
        centre = CENTRE_X[name.split("_")[1]]
        for outline in (x, now):
            at = outline.pop("surface_highest_above_cad_at_x_m")
            outline["highest_from_centre_m"] = abs(at - centre)
        assert now == pytest.approx(x, abs=2e-3)
        assert x["depth_x_mm"] == pytest.approx(207.08, abs=0.01)
        assert x["crest_width_mm"] == pytest.approx(91.84, abs=0.01)
        assert y["width_y_mm"] == pytest.approx(377.04, abs=0.01)
        assert live["bumps"][name]["F-BUMP-Y"]["width_y_mm"] == y["width_y_mm"]


def test_a_wheel_meets_the_lip_before_its_axle_is_over_it():
    """33.70 mm = sqrt(2 * 44.5 * 15.442 - 15.442^2), for a wheel of 44.5 mm radius."""
    x = np.arange(-0.2, 0.2, 1e-4)
    lifted = bump.wheel_height(x, np.where(x >= 0.0, 0.015442, 0.0), 0.0445)
    assert x[lifted > 0][0] == pytest.approx(-0.0337, abs=2e-4)
    assert lifted[-1] == pytest.approx(0.015442, abs=1e-9)


# --- the command ----------------------------------------------------------------------------


def test_two_runs_write_the_same_bytes_and_draw_both_profiles(tmp_path, stored):
    runs = []
    for seed in ("1", "2"):
        out = tmp_path / seed
        for command in (
            ["profile", out / "bump_profile.json"],
            ["compare", out / "plots", "--profile", out / "bump_profile.json",
             "--field-file", OLD_FIELD],
        ):
            done = subprocess.run(
                [sys.executable, REPO / "scripts/measure_bump_profile.py", *command],
                env=os.environ | {"PYTHONHASHSEED": seed}, cwd=REPO, capture_output=True, text=True,
            )  # fmt: skip
            assert done.returncode == 0, done.stderr[-2000:]
        files = sorted(p for p in out.rglob("*") if p.is_file())
        runs.append({p.relative_to(out).as_posix(): p.read_bytes() for p in files})
    assert sorted(runs[0]) == sorted(
        ["bump_profile.json", "plots/comparison.json", *(f"plots/{n}.png" for n in BUMPS)]
    )
    assert [n for n in runs[0] if runs[0][n] != runs[1][n]] == []
    made = json.loads(runs[0]["bump_profile.json"])
    assert made["source"] == stored["source"]
    for now, then in zip(made["frame_checks"], stored["frame_checks"], strict=True):
        assert now["what"] == then["what"]
        assert now["difference_mm"] == pytest.approx(then["difference_mm"], abs=2e-3)
    for name in BUMPS:
        assert made["bumps"][name]["reachable_y_m"] == stored["bumps"][name]["reachable_y_m"]
        assert made["bumps"][name]["outline_xz_m"] == stored["bumps"][name]["outline_xz_m"]
        picture = cv2.imdecode(np.frombuffer(runs[0][f"plots/{name}.png"], np.uint8), 1)
        for what, bgr in (("CAD", (0xE0, 0x7D, 0x25)), ("collider", (0x30, 0x72, 0xF4))):
            drawn = np.all(picture == bgr, axis=2)
            assert drawn.sum() > 2000, f"{name}: no {what} line"
            assert np.ptp(np.nonzero(drawn[:420])[1]) > 900, f"{name}: the {what} line is short"
