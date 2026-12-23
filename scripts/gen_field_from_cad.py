"""Generate the field collision TOML from the converted field CAD (single source of truth).

Adam's directive (2026-07): stop hand-authoring / reconciling manual-vs-CAD field
positions — make the converted field CAD the ONE geometric source of truth. This script
reads the CAD group geometry from the build cache (``assets/build/field``: the manifest
bboxes + the converted OBJ meshes, already transformed into the WPILib blue-corner Z-up
frame by ``pwrdrive.assets.pipeline``) and emits ``assets/field/rebuilt_2026_v2.toml`` with
every element's POSITION and SIZE derived from CAD, annotated with provenance.

What is CAD-derived vs. a physics-only overlay:
  * DERIVED FROM CAD: field size (perimeter bbox), every element's center + footprint +
    height. The HUB / TOWER / OUTPOST footprints use the CAD *base slice* (z < BASE_Z) so
    upper trim / backboard / rails do not inflate the collision box — the base slice is the
    structural footprint the robot actually contacts and the plane the AprilTags mount on.
  * PHYSICS-ONLY OVERLAY (not geometry, kept as authored): the ``cost`` pathfinding weight,
    the alliance-wall 2.0 m safety-wall height override (intentionally taller than the CAD
    ~1.99 m polycarb — containment defence), and the carpet friction triple.

Manual dimensions are NO LONGER a source — they become the sanity assertions in
``tests/test_field.py`` / ``tests/test_meshes.py`` (WARN-with-numbers if a future CAD swap
drifts beyond tolerance).

``rebuilt_2026.toml`` is the field before its bumps were corrected. Old recordings and the
learned drivers up to v3 name it, so it stays as it is and nothing generates it any more.

Run:  uv run python -m scripts.gen_field_from_cad          # regenerate the toml
      uv run python -m scripts.gen_field_from_cad --check   # verify the toml is up to date
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
_BUILD_FIELD = _REPO / "assets" / "build" / "field"
_MANIFEST = _BUILD_FIELD / "manifest.json"
_OUT_TOML = _REPO / "assets" / "field" / "rebuilt_2026_v2.toml"

# Height below which a group's XY footprint is read as its structural (contact) footprint,
# so upper trim/backboard/rails on the HUB etc. do not inflate the collision box.
BASE_Z = 0.5


def _load_manifest() -> dict:
    return json.loads(_MANIFEST.read_text())


def _read_obj_verts(path: Path) -> np.ndarray:
    """Minimal OBJ vertex reader (positions only) — avoids importing the mesh pipeline."""
    xs = []
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            _, a, b, c = line.split()[:4]
            xs.append((float(a), float(b), float(c)))
    return np.asarray(xs, dtype=float)


def _group_verts(man: dict, key: str) -> np.ndarray:
    """All vertices of a group — the pipeline splits each group into per-material parts."""
    parts = [_read_obj_verts(_BUILD_FIELD / p["file"]) for p in man["groups"][key]["parts"]]
    parts = [p for p in parts if len(p)]
    return np.concatenate(parts) if parts else np.zeros((0, 3))


def _bbox(man: dict, key: str) -> tuple[np.ndarray, np.ndarray]:
    g = man["groups"][key]
    return np.array(g["bbox_min"], float), np.array(g["bbox_max"], float)


def _base_footprint(man: dict, key: str, zmax: float = BASE_Z) -> tuple[float, float, float, float]:
    """(cx, cy, size_x, size_y) of the group's footprint below ``zmax`` (structural base)."""
    v = _group_verts(man, key)
    b = v[v[:, 2] < zmax]
    if len(b) == 0:  # degenerate: fall back to full bbox
        b = v
    xl, xh = float(b[:, 0].min()), float(b[:, 0].max())
    yl, yh = float(b[:, 1].min()), float(b[:, 1].max())
    return (xl + xh) / 2.0, (yl + yh) / 2.0, xh - xl, yh - yl


def _f(x: float) -> str:
    return f"{x:.4f}"


def build_toml(man: dict) -> str:
    L, W = man["coordinate_frame"]["field_size_m"]
    L, W = float(L), float(W)

    # --- perimeter / field size from the welded-perimeter group -----------------------
    pmin, pmax = _bbox(man, "FE-2026-02_Welded_Perimeter_Assy_1")
    perim_h = float(pmax[2] - pmin[2])

    # --- per-element CAD extraction ---------------------------------------------------
    # HUB: base-slice footprint (excludes upper trim); full-bbox height.
    hub = {}
    for side, key in (("blue", "GE-26300_Hub_1"), ("red", "GE-26300_Hub_2")):
        cx, cy, sx, sy = _base_footprint(man, key)
        _, mx = _bbox(man, key)
        hub[side] = {"cx": cx, "cy": cy, "sx": sx, "sy": sy, "h": float(mx[2])}

    # BUMP: the group's bbox also spans the frame ends, which stand inside the HUB and the
    # TRENCH legs. The width is that of the ramp plates, by what lies in the ramps' planes.
    bump = {}
    for name, key in (
        ("bump_blue_low", "GE-26100_Bump_1"),
        ("bump_blue_high", "GE-26100_Bump_2"),
        ("bump_red_low", "GE-26100_Bump_3"),
        ("bump_red_high", "GE-26100_Bump_4"),
    ):
        mn, mx = _bbox(man, key)
        v = _group_verts(man, key)
        out = np.abs(v[:, 0] - (mn[0] + mx[0]) / 2)
        depth = float(mx[0] - mn[0])
        crest = 2.0 * float(out[v[:, 2] > mx[2] - 1e-6].max())
        lip = float(v[out > depth / 2 - 1e-6, 2].max())
        slope = (float(mx[2]) - lip) / ((depth - crest) / 2)
        plate = v[np.abs(v[:, 2] - lip - slope * (depth / 2 - out)) < 1e-4, 1]
        lo, hi = float(plate.min()), float(plate.max())
        bump[name] = {
            "cx": float((mn[0] + mx[0]) / 2),
            "cy": (lo + hi) / 2,
            "height": float(mx[2]),
            "depth_x": depth,
            "crest_x": crest,
            "width_y": hi - lo,
            "angle": math.degrees(math.atan(slope)),
        }

    # TRENCH: split the single per-side group into its two arms by the y-gap, per arm
    # derive the x-line, arm y-extent, depth, structure height, and the CAD ceiling
    # underside (lowest z of structure spanning the opening).
    trench = {}
    for side, key in (("blue", "GE-26200_Trench_1"), ("red", "GE-26200_Trench_2")):
        v = _group_verts(man, key)
        mn, mx = _bbox(man, key)
        depth_x = float(mx[0] - mn[0])
        cx = float((mn[0] + mx[0]) / 2)
        struct_h = float(v[:, 2].max())
        # ceiling underside: lowest z of structure sitting ABOVE robot pass height. The
        # clear-open columns (no legs to the floor) expose the ceiling underside as their
        # min z. Take the low-y arm's ceiling as representative (both arms identical).
        for arm, lo, hi in (("low", -0.5, W / 2.0), ("high", W / 2.0, W + 0.5)):
            a = v[(v[:, 1] > lo) & (v[:, 1] < hi)]
            ay_lo, ay_hi = float(a[:, 1].min()), float(a[:, 1].max())
            # ceiling underside = the pass-under clearance. Scan the arm in fine y-columns;
            # a CLEAR (leg-free) column has NO structure near the carpet (all its verts are
            # high — that is the ceiling overhead) while a LEG column runs to the floor. The
            # clearance is the minimum vertex z over the clear columns (the ceiling underside
            # a robot's roof meets). Robust to the CAD's asymmetric leg placement.
            ceil_candidates = []
            ys = np.arange(ay_lo, ay_hi, 0.05)
            for y0 in ys:
                col = a[(a[:, 1] >= y0) & (a[:, 1] < y0 + 0.05)]
                if len(col) < 5:
                    continue
                col_zmin = float(col[:, 2].min())
                # clear column: its lowest structure sits well above the carpet (a ceiling,
                # not a leg). 0.2 m floor-band excludes leg/foot columns.
                if col_zmin > 0.2:
                    ceil_candidates.append(col_zmin)
            ceil_z = min(ceil_candidates) if ceil_candidates else 0.565
            # The opening: the widest stretch without a leg. Only one end of an arm has one,
            # the other is carried by the guardrail.
            legs = np.sort(a[a[:, 2] <= 0.2][:, 1])
            edges = np.concatenate(([max(ay_lo, 0.0)], legs, [min(ay_hi, W)]))
            k = int(np.argmax(np.diff(edges)))
            clear_lo, clear_hi = float(edges[k]), float(edges[k + 1])
            # `center` is the OPENING centre, not the arm centre: every consumer treats
            # (center, clear_span) as the drive-through gate, so anchoring it here makes
            # them all correct without each having to know the arm is asymmetric.
            trench[f"trench_{side}_{arm}"] = {
                "cx": cx,
                "cy": (clear_lo + clear_hi) / 2.0,
                "span_y": ay_hi - ay_lo,
                "arm_lo": round(ay_lo, 4),
                "arm_hi": round(ay_hi, 4),
                "depth_x": depth_x,
                "structure_height": struct_h,
                "ceiling_z": round(ceil_z, 4),
                "clear_span": round(clear_hi - clear_lo, 4),
            }

    # TOWER / OUTPOST: base-slice footprint; full-bbox height.
    def _box_elem(key: str) -> dict:
        cx, cy, sx, sy = _base_footprint(man, key)
        _, mx = _bbox(man, key)
        return {"cx": cx, "cy": cy, "sx": sx, "sy": sy, "h": float(mx[2])}

    tower = {"blue": _box_elem("GE-26500_Tower_1"), "red": _box_elem("GE-26500_Tower_2")}
    outpost = {"blue": _box_elem("GE-26000_Outpost_1"), "red": _box_elem("GE-26000_Outpost_2")}

    # DEPOT: the tray footprint (full bbox; it is a flat tray).
    depot = {}
    for side, key in (("blue", "GE-26600_Depot_1"), ("red", "GE-26600_Depot_2")):
        mn, mx = _bbox(man, key)
        depot[side] = {
            "cx": float((mn[0] + mx[0]) / 2),
            "cy": float((mn[1] + mx[1]) / 2),
            "tray_x": float(mx[0] - mn[0]),
            "tray_y": float(mx[1] - mn[1]),
        }

    # ZONES: derive the alliance-zone / scoring boundary from the CAD painted tape lines.
    # The full-width 317-in tape lines are the ALLIANCE ZONE boundaries; the 316-in white
    # line is the center line. Zone boundary != hub line (the hub sits inboard of it).
    def _tape_x(key: str) -> float:
        mn, mx = _bbox(man, key)
        return float((mn[0] + mx[0]) / 2)

    blue_zone_x = _tape_x("Gaffer_Tape_Red_2in_Wide_317.19in_Long")  # blue zone boundary
    red_zone_x = _tape_x("Gaffer_Tape_Blue_2in_Wide_317.19in_Long")  # red zone boundary

    # --- emit -------------------------------------------------------------------------
    out: list[str] = []
    A = out.append
    A("# PWRDrive field geometry — 2026 REBUILT")
    A("#")
    A("# GENERATED FILE — do not hand-edit positions/sizes. Regenerate with:")
    A("#     uv run python -m scripts.gen_field_from_cad")
    A("# (CI/tests check it is up to date via `--check`.)")
    A("#")
    A("# SINGLE SOURCE OF TRUTH = the converted field CAD (assets/build/field, transformed")
    A("# into the WPILib blue-corner Z-up frame by pwrdrive.assets.pipeline). Every element")
    A("# center / footprint / height below is read directly from that CAD — NOT from the")
    A("# game manual's prose (whose HUB '158.6 in from the wall' number is ~0.6 m off the")
    A("# built field). Because the visual meshes render at these same native CAD positions")
    A("# and the WPILib AprilTag map is the same frame, tags sit FLUSH on the CAD faces by")
    A("# construction (tests/test_visual_scene.py::test_tag_quads_flush_on_cad_faces).")
    A("#")
    A(f"# HUB / TOWER / OUTPOST footprints use the CAD BASE SLICE (z < {BASE_Z:.2f} m) so upper")
    A("# trim / backboard / rails do not inflate the collision box; height is the full CAD")
    A("# bbox height. Manual dims are now only")
    A("# sanity assertions (tests WARN-with-numbers on CAD drift), never the source.")
    A("#")
    A("# PHYSICS-ONLY OVERLAY (kept, not geometry): `cost` pathfinding weights, the alliance-")
    A("# wall 2.0 m safety-wall height (intentionally taller than CAD ~1.99 m polycarb —")
    A("# containment defence) and carpet friction.")
    A("#")
    A(f"# Frame: WPILib blue-origin, right-handed. x length {L:.3f} m, y width {W:.3f} m, z up.")
    A(f"# Origin at the blue alliance-wall corner. Field center = ({L / 2:.4f}, {W / 2:.4f}).")
    A("")
    A("[field]")
    A(f"length = {_f(L)}   # x, alliance-to-alliance (CAD perimeter + WPILib json)")
    A(f"width = {_f(W)}      # y, scoring-table-to-far-side")
    A("wall_height = 0.508  # 20.0 in guardrails (physics overlay; alliance walls override below)")
    A("carpet_friction = [1.0, 0.005, 0.0001]  # MuJoCo geom friction: slide, torsional, rolling")
    A(f"# CAD welded-perimeter envelope height = {_f(perim_h)} m (guardrail/polycarb; info).")
    A("")
    A("# --- Perimeter: guardrails (long edges) + alliance walls (short edges) -------------")
    A("# Thin boxes framing the field rectangle, inner faces flush with the field edges.")
    A("# Guardrails stay 0.508 m; alliance walls override to 2.0 m (safety-wall overlay).")
    for nm, cx, cy, hx, hy in (
        ("guardrail_low_y", L / 2, 0.0, L / 2, 0.05),
        ("guardrail_high_y", L / 2, W, L / 2, 0.05),
    ):
        A("[[walls]]")
        A(f'name = "{nm}"')
        A('kind = "wall"')
        A(f"center = [{_f(cx)}, {_f(cy)}]")
        A(f"half = [{_f(hx)}, {_f(hy)}]")
        A("cost = 1.0")
        A("")
    for nm, cx in (("alliance_wall_blue", 0.0), ("alliance_wall_red", L)):
        A("[[walls]]")
        A(f'name = "{nm}"')
        A('kind = "wall"')
        A(f"center = [{_f(cx)}, {_f(W / 2)}]")
        A(f"half = [0.05, {_f(W / 2)}]")
        A("# Safety-wall overlay: full ~2.0 m barrier (base + polycarb, manual p29) so nothing")
        A("# physical ever leaves the field over an alliance wall (containment defence-in-depth).")
        A("height = 2.0")
        A("cost = 1.0")
        A("")

    A("# --- ALLIANCE ZONE boundary markers (from the CAD painted tape lines) --------------")
    A("# The full-width 317-in gaffer-tape lines ARE the ALLIANCE ZONE / scoring boundaries")
    A(f"# in the CAD (blue boundary x={blue_zone_x:.4f}, red x={red_zone_x:.4f}); the white")
    A(f"# 316-in line is the center line (x={L / 2:.4f}). The zone boundary is NOT the hub")
    A(f"# line — the HUB (x={hub['blue']['cx']:.4f} blue) sits "
      f"~{hub['blue']['cx'] - blue_zone_x:.2f} m inboard of its zone boundary, in the")
    A("# structure.")
    for nm, x0, x1 in (
        ("alliance_zone_blue", 0.0, blue_zone_x),
        ("alliance_zone_red", red_zone_x, L),
    ):
        A("[[zones]]")
        A(f'name = "{nm}"')
        A('kind = "zone"')
        A(f"rect = [{_f(x0)}, 0.0, {_f(x1)}, {_f(W)}]")
        A("")
    A("[[zones]]")
    A('name = "neutral_zone"')
    A('kind = "zone"')
    A(f"rect = [{_f(blue_zone_x)}, 0.0, {_f(red_zone_x)}, {_f(W)}]")
    A("")

    A("# --- HUB x2 (goal): CAD base-slice footprint (structural, excl. upper trim) --------")
    A(f"# Center + footprint from the CAD hub base (z < {BASE_Z:.2f}); height = full CAD bbox.")
    for side in ("blue", "red"):
        h = hub[side]
        A("[[hubs]]")
        A(f'name = "hub_{side}"')
        A('kind = "box"')
        A(f'alliance = "{side}"')
        A(f"center = [{_f(h['cx'])}, {_f(h['cy'])}]")
        A(f"half = [{_f(h['sx'] / 2)}, {_f(h['sy'] / 2)}, {_f(h['h'] / 2)}]  # CAD base, height")
        A("cost = 1.0")
        A("")

    A("# --- BUMP x4: the two ramp plates of the CAD ---------------------------------------")
    A("# The ramps rise at the CAD's own angle to the flat top and end short of the carpet, in")
    A("# a lip of height - (depth_x - crest_x) / 2 * tan(angle).")
    for nm in ("bump_blue_low", "bump_blue_high", "bump_red_low", "bump_red_high"):
        b = bump[nm]
        A("[[bumps]]")
        A(f'name = "{nm}"')
        A('kind = "ramp_bump"')
        A(f"center = [{_f(b['cx'])}, {_f(b['cy'])}]")
        A(f"width_y = {_f(b['width_y'])}              # CAD y-span of the ramp plates")
        A(f"crest_x = {b['crest_x']:.5f}             # CAD x-span of the flat top")
        A(f"depth_x = {_f(b['depth_x'])}              # CAD x-footprint")
        A(f"height = {b['height']:.5f}              # CAD crest height")
        A(f"ramp_angle_deg = {b['angle']:.2f}       # CAD slope")
        A("cost = 0.0")
        A("")

    A("# --- TRENCH x4: driven under. CAD footprint + CAD ceiling underside ----------------")
    A("# Two arms per side (low/high y). depth_x, structure_height and the ceiling underside")
    A("# (`ceiling_z`) are read from the CAD; the builder frames the clear opening with legs.")
    for nm in ("trench_blue_low", "trench_blue_high", "trench_red_low", "trench_red_high"):
        t = trench[nm]
        A("[[trenches]]")
        A(f'name = "{nm}"')
        A('kind = "trench"')
        A(f"center = [{_f(t['cx'])}, {_f(t['cy'])}]   # x line, y centre of the OPENING")
        A(f"span_y = {_f(t['span_y'])}               # CAD arm length along y")
        A(f"arm_lo = {_f(t['arm_lo'])}                # CAD arm y extent, low edge")
        A(f"arm_hi = {_f(t['arm_hi'])}                # CAD arm y extent, high edge")
        A(f"depth_x = {_f(t['depth_x'])}              # CAD arm depth along x")
        A(f"structure_height = {_f(t['structure_height'])}     # CAD top of structure")
        A(f"ceiling_z = {_f(t['ceiling_z'])}             # CAD clearance (ceiling underside)")
        A(f"clear_span = {_f(t['clear_span'])}            # CAD drive-through opening width")
        A("cost = 0.0")
        A("")

    A("# --- DEPOT x2: CAD tray footprint against the alliance wall, inside the zone --------")
    A("# Tray center + size from the CAD depot group; the builder frames it with 4 curbs.")
    for side in ("blue", "red"):
        d = depot[side]
        A("[[depots]]")
        A(f'name = "depot_{side}"')
        A('kind = "depot"')
        A(f'alliance = "{side}"')
        A(f"center = [{_f(d['cx'])}, {_f(d['cy'])}]")
        A(f"tray_x = {_f(d['tray_x'])}                # CAD tray x-size")
        A(f"tray_y = {_f(d['tray_y'])}                # CAD tray y-size")
        A("curb_height = 0.0254           # 1.0 in retaining curb (physics overlay)")
        A("curb_thickness = 0.02")
        A("cost = 0.0")
        A("")

    A("# --- TOWER x2: CAD base-slice footprint at the alliance wall -----------------------")
    A(f"# Center + footprint from the CAD tower base (z < {BASE_Z:.2f}); height = full CAD bbox.")
    for side in ("blue", "red"):
        t = tower[side]
        A("[[towers]]")
        A(f'name = "tower_{side}"')
        A('kind = "box"')
        A(f'alliance = "{side}"')
        A(f"center = [{_f(t['cx'])}, {_f(t['cy'])}]")
        A(f"half = [{_f(t['sx'] / 2)}, {_f(t['sy'] / 2)}, {_f(t['h'] / 2)}]")
        A("cost = 1.0")
        A("")

    A("# --- OUTPOST x2: CAD base-slice footprint in the corner ----------------------------")
    A(f"# Center + footprint from the CAD outpost base (z < {BASE_Z:.2f}); height = CAD bbox.")
    for side in ("blue", "red"):
        o = outpost[side]
        A("[[outposts]]")
        A(f'name = "outpost_{side}"')
        A('kind = "box"')
        A(f'alliance = "{side}"')
        A(f"center = [{_f(o['cx'])}, {_f(o['cy'])}]")
        A(f"half = [{_f(o['sx'] / 2)}, {_f(o['sy'] / 2)}, {_f(o['h'] / 2)}]")
        A("cost = 1.0")
        A("")

    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="verify the toml matches CAD (CI)")
    args = ap.parse_args()

    if not _MANIFEST.exists():
        print(
            f"field build cache absent ({_MANIFEST}); run the asset pipeline first.",
            file=sys.stderr,
        )
        return 2
    man = _load_manifest()
    text = build_toml(man)

    if args.check:
        current = _OUT_TOML.read_text() if _OUT_TOML.exists() else ""
        if current != text:
            print(
                "rebuilt_2026_v2.toml is STALE — regenerate with "
                "`uv run python -m scripts.gen_field_from_cad`",
                file=sys.stderr,
            )
            return 1
        print("rebuilt_2026_v2.toml is up to date with CAD.")
        return 0

    _OUT_TOML.write_text(text)
    print(f"wrote {_OUT_TOML} from CAD ({len(man['groups'])} CAD groups).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
