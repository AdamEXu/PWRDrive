"""Visual-mesh loader + alignment tests (build step 5 deliverable 1, 6, 7).

These need the converted OBJ build cache (assets/build/{robot,field}/manifest.json),
which is produced by the GLB->OBJ pipeline from the external CAD exports; they skip
cleanly when that cache is absent.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from pwrdrive.assets.meshes import (
    DEFAULT_BUILD_DIR,
    _weld,
    group_vertices,
    prepare_asset,
)

_ROBOT_MANIFEST = DEFAULT_BUILD_DIR / "robot" / "manifest.json"
_FIELD_MANIFEST = DEFAULT_BUILD_DIR / "field" / "manifest.json"

pytestmark = pytest.mark.skipif(
    not (_ROBOT_MANIFEST.exists() and _FIELD_MANIFEST.exists()),
    reason="converted OBJ build cache absent (run pwrdrive.assets.pipeline)",
)


def _bbox(group) -> tuple[np.ndarray, np.ndarray]:
    v = group_vertices(group)
    return v.min(axis=0), v.max(axis=0)


def test_weld_preserves_bbox_and_reduces_vertices():
    """Welding coincident vertices must not move the bounding box; it only merges."""
    verts = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float
    )
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    wv, wf = _weld(verts, faces)
    assert len(wv) == 4  # two duplicate corners merged
    assert np.allclose(wv.min(0), verts.min(0))
    assert np.allclose(wv.max(0), verts.max(0))
    assert wf.max() < len(wv)


def test_field_prepare_decimates_and_caches():
    la = prepare_asset("field", force=True)
    assert la.out_triangles < la.src_triangles  # heavy groups were decimated
    # cache load_manifest written
    lm = DEFAULT_BUILD_DIR / "field" / "decimated" / "load_manifest.json"
    assert lm.exists()
    # a second run reuses the cache (no re-decimation) and matches counts
    la2 = prepare_asset("field", force=False)
    assert la2.out_triangles == la.out_triangles


def test_decimation_preserves_group_bboxes():
    """Decimated meshes must keep their world placement: a decimated field group's bbox
    must match the source group bbox (from the pipeline manifest) so it still sits on its
    collider. Quadric decimation moves interior vertices but preserves the silhouette."""
    manifest = json.loads(_FIELD_MANIFEST.read_text())
    la = prepare_asset("field", force=False)
    for key, g in la.groups.items():
        src = manifest["groups"][key]
        lo, hi = _bbox(g)
        src_lo = np.array(src["bbox_min"])
        src_hi = np.array(src["bbox_max"])
        # tolerance scales with group size; quadric decimation can nibble a few cm off
        # extremes of thin CAD features (~5% of the largest dimension worst case).
        tol = 0.03 + 0.05 * float(np.max(src_hi - src_lo))
        assert np.allclose(lo, src_lo, atol=tol), f"{key} min drifted"
        assert np.allclose(hi, src_hi, atol=tol), f"{key} max drifted"


def test_hub_mesh_footprint_is_sane():
    """The hub visual mesh full footprint is ~1.48 m (the CAD hub incl. upper rails/trim),
    while the collider uses the 1.19 m structural BASE slice. Both are CAD-derived; the
    mesh renders at its native CAD position (no anchoring) and the collider base footprint
    is where the AprilTags mount, so tags sit flush (test_visual_scene)."""
    la = prepare_asset("field", force=False)
    lo, hi = _bbox(la.groups["GE-26300_Hub_1"])
    assert 0.9 < (hi[0] - lo[0]) < 2.0
    assert 0.9 < (hi[1] - lo[1]) < 2.0
    assert (hi[2] - lo[2]) == pytest.approx(3.057, abs=0.05)  # tallest structure


def test_hub_collider_is_cad_base_slice_not_full_bbox():
    """The HUB collider is now GENERATED from the CAD BASE slice (structural footprint the
    robot contacts + the tag panels mount on), NOT the full mesh bbox. So the collider
    center sits ~0.13 m ALLIANCE-ward of the full-mesh bbox center — that gap is the CAD
    hub's asymmetric neutral-side upper trim/backboard, and it must stay bounded (a silent
    regression to the old ~0.73 m manual offset, or to 0, fails loudly)."""
    import tomllib

    la = prepare_asset("field", force=False)
    lo, hi = _bbox(la.groups["GE-26300_Hub_1"])
    field = tomllib.loads((DEFAULT_BUILD_DIR.parent / "field" / "rebuilt_2026_v2.toml").read_text())
    blue_hub = next(h for h in field["hubs"] if h["alliance"] == "blue")
    mesh_full_cx = (lo[0] + hi[0]) / 2
    collider_cx = blue_hub["center"][0]
    # full-mesh-bbox center minus base-slice collider center = the upper-trim offset.
    trim_offset = mesh_full_cx - collider_cx
    assert trim_offset == pytest.approx(0.129, abs=0.03), (
        f"hub collider (base slice, x={collider_cx:.4f}) vs full mesh bbox center "
        f"(x={mesh_full_cx:.4f}) offset {trim_offset:.4f} — expected ~0.13 m of CAD trim"
    )
    # The collider footprint is the ~1.19 m structural square (CAD base), not the ~1.48 m
    # full mesh footprint.
    assert blue_hub["half"][0] * 2 == pytest.approx(1.19, abs=0.02)


def test_field_toml_is_generated_from_current_cad():
    """The field collider TOML is GENERATED from the CAD (scripts/gen_field_from_cad.py).
    Assert it is up to date with the current build manifest — if someone hand-edits the
    toml or swaps the CAD without regenerating, this fails loudly (run `make field`)."""
    import subprocess
    import sys

    repo = DEFAULT_BUILD_DIR.parent.parent  # <repo>/assets/build -> <repo>
    r = subprocess.run(
        [sys.executable, "-m", "scripts.gen_field_from_cad", "--check"],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, (
        f"assets/field/rebuilt_2026_v2.toml is out of date with the field CAD — run "
        f"`make field` (uv run python -m scripts.gen_field_from_cad).\n{r.stdout}\n{r.stderr}"
    )


def test_manual_dims_are_sane_vs_cad():
    """Manual dimensions are no longer the SOURCE (the CAD is), but they remain SANITY
    references: the CAD-generated colliders must land within tolerance of the manual's
    published numbers. WARNs-with-numbers (fails with the measured value) if a future CAD
    swap drifts an element beyond tolerance — so a geometry change is never silent."""
    import tomllib

    field = tomllib.loads((DEFAULT_BUILD_DIR.parent / "field" / "rebuilt_2026_v2.toml").read_text())

    # Field size: manual 16.541 x 8.069.
    assert field["field"]["length"] == pytest.approx(16.541, abs=0.02), field["field"]["length"]
    assert field["field"]["width"] == pytest.approx(8.069, abs=0.02), field["field"]["width"]

    # HUB: ~1.19 m square (manual), tallest structure ~3.06 m (CAD).
    blue_hub = next(h for h in field["hubs"] if h["alliance"] == "blue")
    assert blue_hub["half"][0] * 2 == pytest.approx(1.19, abs=0.03), blue_hub["half"]
    assert blue_hub["half"][1] * 2 == pytest.approx(1.19, abs=0.03), blue_hub["half"]

    # BUMP: crest height ~0.165 m (manual 6.513 in) — the behaviour-critical dim.
    bump = next(b for b in field["bumps"] if "blue_low" in b["name"])
    assert bump["height"] == pytest.approx(0.16537, abs=0.005), bump["height"]
    # 73.0 in wide, 44.4 in deep.
    assert bump["width_y"] == pytest.approx(1.854, abs=0.005), bump["width_y"]
    assert bump["depth_x"] == pytest.approx(1.128, abs=0.005), bump["depth_x"]

    # TRENCH: pass-under clearance ~0.565 m (manual 22.25 in).
    trench = next(t for t in field["trenches"] if "blue_low" in t["name"])
    assert trench["ceiling_z"] == pytest.approx(0.565, abs=0.01), trench["ceiling_z"]
    # 50.34 in between the guardrail and the leg.
    for t in field["trenches"]:
        assert t["clear_span"] == pytest.approx(1.2786, abs=0.001), t["name"]
