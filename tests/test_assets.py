"""Tests for the GLB -> OBJ asset pipeline (pwrdrive.assets.pipeline).

These tests require the external CAD exports and rig metadata from the
PWRUP admin panel checkout; they skip cleanly when those are absent.
"""

import hashlib
import json
from pathlib import Path

import pytest

from pwrdrive.assets import pipeline

ROBOT_GLB = pipeline.DEFAULT_ROBOT_GLB
FIELD_GLB = pipeline.DEFAULT_FIELD_GLB
RIG_JSON = pipeline.DEFAULT_RIG_JSON
FIELD_META = pipeline.DEFAULT_FIELD_META

_SOURCES = [ROBOT_GLB, FIELD_GLB, RIG_JSON, FIELD_META]

pytestmark = pytest.mark.skipif(
    not all(p.exists() for p in _SOURCES),
    reason="external CAD assets not present: " + ", ".join(str(p) for p in _SOURCES),
)

RIG_JOINT_KEYS = {"index_wrist", "turret", "turret_gear", "climber_inner", "climber_outer"}


@pytest.fixture(scope="session")
def build(tmp_path_factory):
    out = tmp_path_factory.mktemp("assets_build")
    results = pipeline.run(out_dir=out)
    manifests = {
        name: json.loads(Path(res["manifest"]).read_text()) for name, res in results.items()
    }
    return out, results, manifests


def _bbox_size(group: dict) -> list[float]:
    return [hi - lo for hi, lo in zip(group["bbox_max"], group["bbox_min"], strict=True)]


def _bbox_center(group: dict) -> list[float]:
    return [(hi + lo) / 2 for hi, lo in zip(group["bbox_max"], group["bbox_min"], strict=True)]


# ---------------------------------------------------------------------------
# manifest integrity


def test_build_statuses(build):
    _, results, _ = build
    assert results["robot"]["status"] == "built"
    assert results["field"]["status"] == "built"


def test_build_dir_gitignored(build):
    out, _, _ = build
    assert (out / ".gitignore").read_text() == "*\n!.gitignore\n"


@pytest.mark.parametrize("asset", ["robot", "field"])
def test_manifest_integrity(build, asset):
    out, _, manifests = build
    manifest = manifests[asset]
    assert manifest["schema"] == pipeline.SCHEMA_VERSION
    assert manifest["asset"] == asset
    assert manifest["coordinate_frame"]["up"] == "z"
    # recorded source sha1 matches the actual file
    src = ROBOT_GLB if asset == "robot" else FIELD_GLB
    assert manifest["source"]["sha1"] == hashlib.sha1(src.read_bytes()).hexdigest()
    assert manifest["source"]["bytes"] == src.stat().st_size
    # every group's per-material part files exist, are non-empty, and have sane counts
    totals_tris = 0
    for group in manifest["groups"].values():
        assert group["parts"], "a group must emit at least one color part"
        part_tris = 0
        for part in group["parts"]:
            path = out / asset / part["file"]
            assert path.exists() and path.stat().st_size > 0
            assert part["triangles"] > 0
            assert part["vertices"] > 0
            assert len(part["rgba"]) == 4
            assert all(0.0 <= c <= 1.0 for c in part["rgba"])
            part_tris += part["triangles"]
        assert group["triangles"] == part_tris
        assert group["vertices"] > 0
        assert group["node_count"] == len(group["nodes"])
        assert len(group["bbox_min"]) == 3 and len(group["bbox_max"]) == 3
        totals_tris += group["triangles"]
    assert manifest["totals"]["triangles"] == totals_tris


# ---------------------------------------------------------------------------
# robot


def test_robot_all_rig_subtrees_present(build):
    _, _, manifests = build
    groups = manifests["robot"]["groups"]
    assert set(groups) >= RIG_JOINT_KEYS
    assert {"chassis", "bumper"} <= set(groups)
    rig = json.loads(RIG_JSON.read_text())
    for key in RIG_JOINT_KEYS:
        group = groups[key]
        assert group["control_node"] == rig["joints"][key]["nodeName"]
        assert group["triangles"] > 0
        assert group["joint"]["axis_local"] == rig["joints"][key]["axis"]
        assert len(group["attachment_transform_zup"]) == 4


def test_robot_chassis_bbox_zup(build):
    """Frame height ~0.568 m along Z (Z-up output), footprint in FRC range."""
    _, _, manifests = build
    size = _bbox_size(manifests["robot"]["groups"]["chassis"])
    assert size[2] == pytest.approx(0.568, abs=0.005)  # height (Z up)
    assert 0.6 < size[0] < 0.9  # footprint X
    assert 0.6 < size[1] < 0.9  # footprint Y


def test_robot_bumper_bbox(build):
    """Bumper ring: ~0.876 x 0.864 footprint, thin (0.127 m) along Z."""
    _, _, manifests = build
    group = manifests["robot"]["groups"]["bumper"]
    assert group["matched_by"] == "mesh name == 'Plane'"
    size = _bbox_size(group)
    assert size[0] == pytest.approx(0.876, abs=0.005)
    assert size[1] == pytest.approx(0.864, abs=0.005)
    assert size[2] == pytest.approx(0.127, abs=0.005)
    assert size[2] == min(size)  # flat ring in the horizontal plane => Z-up is correct


def test_robot_turret_attachment_is_vertical(build):
    """Turret rig axis (local [0,1,0]) must map to world +/-Z via the attachment."""
    _, _, manifests = build
    turret = manifests["robot"]["groups"]["turret"]
    rot = [row[:3] for row in turret["attachment_transform_zup"][:3]]
    axis = turret["joint"]["axis_local"]
    world_axis = [sum(rot[i][j] * axis[j] for j in range(3)) for i in range(3)]
    assert abs(world_axis[2]) == pytest.approx(1.0, abs=1e-3)


# ---------------------------------------------------------------------------
# field


def test_field_fuel_stripped(build):
    _, _, manifests = build
    manifest = manifests["field"]
    assert manifest["stripped_fuel"]["count"] == 456
    assert manifest["stripped_fuel"]["count"] == manifest["stripped_fuel"]["expected"]
    for key, group in manifest["groups"].items():
        assert "fuel" not in key.lower()
        assert not any("fuel" in name.lower() for name in group["nodes"])


def test_field_wpilib_frame(build):
    """After the Y-up->Z-up conversion + blue-corner shift, the perimeter must be
    centered on the WPILib field center and contain the 16.541 x 8.069 m rect."""
    _, _, manifests = build
    groups = manifests["field"]["groups"]
    perimeter = groups["FE-2026-02_Welded_Perimeter_Assy_1"]
    center = _bbox_center(perimeter)
    assert center[0] == pytest.approx(16.541 / 2, abs=0.02)
    assert center[1] == pytest.approx(8.069 / 2, abs=0.02)
    # WPILib playing area fits inside the perimeter's outer bbox
    assert perimeter["bbox_min"][0] < 0.0 < 16.541 < perimeter["bbox_max"][0]
    assert perimeter["bbox_min"][1] < 0.0 < 8.069 < perimeter["bbox_max"][1]
    # floor at z~0, walls ~2 m tall
    assert perimeter["bbox_min"][2] == pytest.approx(0.0, abs=0.02)
    assert _bbox_size(perimeter)[2] == pytest.approx(1.99, abs=0.05)


def test_field_group_bboxes_vs_inventory(build):
    """Spot-check group sizes against docs/ground_truth/glb_inventory.md."""
    _, _, manifests = build
    groups = manifests["field"]["groups"]
    carpet = _bbox_size(groups["FE-2026-01_Playing_Field_Carpet"])
    assert carpet[0] == pytest.approx(22.555, abs=0.01)
    assert carpet[1] == pytest.approx(9.144, abs=0.01)
    hub1 = groups["GE-26300_Hub_1"]
    assert _bbox_size(hub1)[2] == pytest.approx(3.057, abs=0.01)  # tallest structure
    # hubs mirror across the field center
    hub2 = groups["GE-26300_Hub_2"]
    x1, x2 = _bbox_center(hub1)[0], _bbox_center(hub2)[0]
    assert (x1 + x2) / 2 == pytest.approx(16.541 / 2, abs=0.02)
    # trench clearance structure exists on both sides
    assert "GE-26200_Trench_1" in groups and "GE-26200_Trench_2" in groups


# ---------------------------------------------------------------------------
# idempotency / determinism


def test_idempotent_rerun_skips(build):
    out, _, manifests = build
    before = {a: (out / a / "manifest.json").read_bytes() for a in ("robot", "field")}
    results = pipeline.run(out_dir=out)
    assert results["robot"]["status"] == "skipped"
    assert results["field"]["status"] == "skipped"
    for asset in ("robot", "field"):
        assert (out / asset / "manifest.json").read_bytes() == before[asset]


def test_deterministic_forced_rebuild(build):
    """A forced rebuild must reproduce a byte-identical manifest (no timestamps,
    stable ordering, deterministic decode)."""
    out, _, _ = build
    manifest_path = out / "robot" / "manifest.json"
    before = manifest_path.read_bytes()
    results = pipeline.run(out_dir=out, force=True, assets=("robot",))
    assert results["robot"]["status"] == "built"
    assert manifest_path.read_bytes() == before
