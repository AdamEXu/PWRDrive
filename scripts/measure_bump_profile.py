"""The four field bumps as the field CAD has them, and how far the colliders are from that.

    uv run python scripts/measure_bump_profile.py profile OUT.json [--field-glb GLB] [--obj-dir DIR]
    uv run python scripts/measure_bump_profile.py compare OUT_DIR --profile OUT.json \\
        [--field-file assets/field/rebuilt_2026.toml]

`profile` cuts the triangles of the CAD, and of the converted OBJ files, with vertical planes. It
reads nothing of the simulator, so its result does not change when the colliders do. `compare` cuts
the colliders of the working tree's compiled model in the same places.

Everything written is in the simulator's field frame: metres, origin at the blue alliance wall's
corner, x toward the red wall, y to the left of a robot that faces red, z up from the carpet.
Heights are in millimetres, 0 where there is only carpet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

INCH = 0.0254
LAYOUT = REPO / "assets" / "field" / "2026-rebuilt-welded.json"
OBJ_DIR = REPO / "assets" / "build" / "field"

GROUPS = {
    "GE-26100: Bump <1>": "bump_blue_low",
    "GE-26100: Bump <2>": "bump_blue_high",
    "GE-26100: Bump <3>": "bump_red_low",
    "GE-26100: Bump <4>": "bump_red_high",
}
LANDMARKS = {
    "hub_blue": "GE-26300: Hub <1>",
    "hub_red": "GE-26300: Hub <2>",
    "trench_blue": "GE-26200: Trench <1>",
    "trench_red": "GE-26200: Trench <2>",
    "tower_blue": "GE-26500: Tower <1>",
    "tower_red": "GE-26500: Tower <2>",
}

GRID_M = 0.001
MARGIN_M = 0.15
SECTIONS = 11
ACROSS_GRID_M = 0.002
WHEEL_GRID_M = 0.0001
FLAT_M = 2e-5
FRAME_LIMIT_MM = 1.0


# --- reading --------------------------------------------------------------------------------


def field_from_gltf(points: np.ndarray, length: float, width: float) -> np.ndarray:
    """glTF is Y up with this file's origin at the field centre: its +X is the field's +x and its
    +Z is the field's -y."""
    x, y, z = np.moveaxis(points, -1, 0)
    return np.stack([x + length / 2.0, width / 2.0 - z, y], axis=-1)


def read_glb(path: Path, names: list[str], length: float, width: float) -> dict[str, np.ndarray]:
    """{node name: triangles (n, 3, 3) in the field frame} for the named subtrees."""
    from pwrdrive.assets import gltf

    doc, blob = gltf.load_glb(path)
    world, children = gltf.world_matrices(doc), gltf.children_map(doc)
    wanted: dict[str, list[int]] = {name: [] for name in names}
    for i, node in enumerate(doc.nodes):
        if node.name in wanted:
            wanted[node.name].append(i)
    out = {}
    for name, nodes in wanted.items():
        if len(nodes) != 1:
            raise ValueError(f"{path}: {len(nodes)} nodes are named {name!r}, not 1")
        parts = []
        for i in gltf.subtree_indices(children, nodes[0]):
            if doc.nodes[i].mesh is None:
                continue
            for primitive in doc.meshes[doc.nodes[i].mesh].primitives:
                decoded = gltf.decode_primitive(doc, blob, primitive)
                if decoded is not None:
                    points, faces = decoded
                    points = points @ world[i][:3, :3].T + world[i][:3, 3]
                    parts.append(field_from_gltf(points, length, width)[faces])
        out[name] = np.concatenate(parts)
    return out


def read_obj_group(folder: Path, name: str) -> np.ndarray:
    key = name.replace(": ", "_").replace(" <", "_").replace(">", "")
    files = sorted(folder.glob(f"{key}__p??.obj"))
    if not files:
        raise FileNotFoundError(f"no {key}__p??.obj in {folder}")
    parts = []
    for file in files:
        rows = [line.split() for line in file.read_text().splitlines()]
        points = np.array([r[1:4] for r in rows if r[0] == "v"], dtype=float)
        faces = np.array([r[1:4] for r in rows if r[0] == "f"], dtype=int) - 1
        parts.append(points[faces])
    return np.concatenate(parts)


# --- cutting --------------------------------------------------------------------------------


def cut(triangles: np.ndarray, axis: int, at: float) -> np.ndarray:
    """The segments (n, 2, 2) in which the plane `axis` = `at` cuts the triangles, as (s, z) where
    s is the other horizontal axis."""
    side = triangles[:, :, axis] >= at
    crossed = side.any(1) & ~side.all(1)
    points, side = triangles[crossed], side[crossed]
    ends = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        pa, pb = points[:, a], points[:, b]
        apart = side[:, a] != side[:, b]
        t = (at - pa[:, axis]) / np.where(apart, pb[:, axis] - pa[:, axis], 1.0)
        end = pa + t[:, None] * (pb - pa)
        end[~apart] = np.nan
        ends.append(end[:, [1 - axis, 2]])
    ends = np.stack(ends, axis=1)
    return ends[~np.isnan(ends[:, :, 0])].reshape(-1, 2, 2)


def top(segments: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Height of the uppermost segment over each s of `at`, or 0 (the carpet)."""
    segments = segments[np.arange(len(segments))[:, None], np.argsort(segments[:, :, 0], axis=1)]
    s0, z0 = segments[:, 0, 0, None], segments[:, 0, 1, None]
    s1, z1 = segments[:, 1, 0, None], segments[:, 1, 1, None]
    run = s1 - s0
    t = np.clip((at - s0) / np.where(run > 0, run, 1.0), 0.0, 1.0)
    z = np.where(run > 0, z0 + t * (z1 - z0), np.maximum(z0, z1))
    z = np.where((at >= s0) & (at <= s1), z, 0.0)
    return np.maximum(z.max(axis=0, initial=0.0), 0.0)


def grid(lo: float, hi: float, step: float) -> np.ndarray:
    return np.round(np.arange(np.floor(lo / step), np.ceil(hi / step) + 1) * step, 6)


# --- measuring ------------------------------------------------------------------------------


def _line(x: np.ndarray, z: np.ndarray) -> tuple[float, float, float]:
    """(slope, intercept, worst residual) of the straight part of a ramp. Points off the first fit
    are fastener holes and are left out of the second."""
    slope, base = np.polyfit(x, z, 1)
    for _ in range(3):
        kept = np.abs(z - slope * x - base) < 2e-4
        slope, base = np.polyfit(x[kept], z[kept], 1)
    return float(slope), float(base), float(np.abs(z - slope * x - base)[kept].max())


def driving_width(triangles: np.ndarray, x_planes: list[float]) -> tuple[float, float]:
    """The y range in which every plane x = const finds the ramp's own top surface. The frame under
    the ramps is wider than they are and lies lower."""
    ranges = []
    for x in x_planes:
        segments = cut(triangles, 0, x)
        surface = segments[segments[:, :, 1] > segments[:, :, 1].max() - 1e-3]
        ranges.append((surface[:, 0].min(), surface[:, 0].max()))
    return float(max(lo for lo, _ in ranges)), float(min(hi for _, hi in ranges))


def measure(
    triangles: np.ndarray, sections: int = SECTIONS, across_x: list[float] | None = None
) -> dict:
    """The cross-section along x at several y, and the numbers a collider is built from. across_x
    are the x at which the bump is cut the other way; by default both ramps' middles."""
    lo, hi = triangles.min((0, 1)), triangles.max((0, 1))
    centre, half = (lo[0] + hi[0]) / 2.0, (hi[0] - lo[0]) / 2.0
    y_lo, y_hi = driving_width(triangles, [centre + f * half for f in (-0.75, -0.4, 0.4, 0.75)])
    ys = [y_lo + (y_hi - y_lo) * (i + 0.5) / sections for i in range(sections)]
    x = grid(lo[0] - MARGIN_M, hi[0] + MARGIN_M, GRID_M)

    cuts = [cut(triangles, 1, y) for y in ys]
    heights = np.array([top(c, x) for c in cuts])
    surface = np.median(heights, axis=0)
    height = float(max(c[:, :, 1].max() for c in cuts))

    toes, lips, undersides, ridges = [], [], [], []
    for c in cuts:
        points = c.reshape(-1, 2)
        for sign in (-1.0, 1.0):
            tip = points[:, 0].max() if sign > 0 else points[:, 0].min()
            face = points[np.abs(points[:, 0] - tip) < 1e-4]
            near = points[np.abs(points[:, 0] - tip) < 0.02]
            toes.append(tip)
            lips.append(max(face[:, 1].max(), 0.0))
            undersides.append(max(near[:, 1].min(), 0.0))
        crest = points[points[:, 1] > height - FLAT_M]
        if len(crest):
            ridges.append((crest[:, 0].min(), crest[:, 0].max()))
    toe_lo, toe_hi = float(np.median(toes[0::2])), float(np.median(toes[1::2]))
    ridge_lo = float(np.median([r[0] for r in ridges]))
    ridge_hi = float(np.median([r[1] for r in ridges]))

    ramps = {}
    for name, a, b in (("lo", toe_lo, ridge_lo), ("hi", ridge_hi, toe_hi)):
        inside = (x > a + 0.005) & (x < b - 0.005)
        slope, base, off = _line(x[inside], surface[inside])
        ramps[name] = {
            "angle_deg": round(float(np.degrees(np.arctan(abs(slope)))), 4),
            "worst_residual_mm": round(off * 1e3, 3),
            "reaches_carpet_at_x_m": round(-base / slope, 6),
        }
    lip_lo, lip_hi = float(np.median(lips[0::2])), float(np.median(lips[1::2]))
    outline = [
        (toe_lo, 0.0), (toe_lo, lip_lo), (ridge_lo, height),
        (ridge_hi, height), (toe_hi, lip_hi), (toe_hi, 0.0),
    ]  # fmt: skip
    between = (x > ridge_lo) & (x < ridge_hi)
    outline_off = np.abs(surface - outline_height(outline, x))[~between].max()
    seam = float(surface[between].min()) if between.any() else height

    x_mid = across_x or [(toe_lo + ridge_lo) / 2.0, (ridge_hi + toe_hi) / 2.0]
    y = grid(lo[1] - 0.05, hi[1] + 0.05, ACROSS_GRID_M)
    return {
        "centre_x_m": round((toe_lo + toe_hi) / 2.0, 6),
        "depth_x_m": round(toe_hi - toe_lo, 6),
        "height_m": round(height, 6),
        "toe_lo_x_m": round(toe_lo, 6),
        "toe_hi_x_m": round(toe_hi, 6),
        "toe_lip_top_lo_mm": round(lip_lo * 1e3, 3),
        "toe_lip_top_hi_mm": round(lip_hi * 1e3, 3),
        "toe_lip_underside_mm": round(float(np.median(undersides)) * 1e3, 3),
        "ramp_lo": ramps["lo"],
        "ramp_hi": ramps["hi"],
        "ridge_lo_x_m": round(ridge_lo, 6),
        "ridge_hi_x_m": round(ridge_hi, 6),
        "crest_width_mm": round((ridge_hi - ridge_lo) * 1e3, 3),
        "lowest_between_ridges_mm": round(seam * 1e3, 3),
        "outline_xz_m": [_metres(np.array(p)) for p in outline],
        "outline_worst_mm": round(float(outline_off) * 1e3, 3),
        "y_lo_m": round(y_lo, 6),
        "y_hi_m": round(y_hi, 6),
        "width_y_m": round(y_hi - y_lo, 6),
        "all_parts_bbox_m": [_metres(lo), _metres(hi)],
        "x_start_m": float(x[0]),
        "x_step_m": GRID_M,
        "surface_z_mm": _millimetres(surface),
        "sections": [
            {"y_m": round(float(at), 6), "z_mm": _millimetres(z)}
            for at, z in zip(ys, heights, strict=True)
        ],
        "y_start_m": float(y[0]),
        "y_step_m": ACROSS_GRID_M,
        "across": [
            {"x_m": round(float(at), 6), "z_mm": _millimetres(top(cut(triangles, 0, at), y))}
            for at in x_mid
        ],
    }


def outline_height(outline: list, x: np.ndarray) -> np.ndarray:
    points = np.array(outline)
    inside = (x >= points[0, 0]) & (x <= points[-1, 0])
    return np.where(inside, np.interp(x, points[1:-1, 0], points[1:-1, 1]), 0.0)


def _metres(values: np.ndarray) -> list[float]:
    return [round(float(v), 6) + 0.0 for v in values]


def _millimetres(values: np.ndarray) -> list[float]:
    return [round(float(v) * 1e3, 3) for v in values]


# --- the CAD --------------------------------------------------------------------------------


def frame_checks(bumps: dict, marks: dict[str, np.ndarray], layout: dict) -> list[dict]:
    """Distances that would come out wrong under another unit, origin, axis order or sign. The
    towers stand off the field's centre line, so a mirrored y shows there and nowhere on a bump.
    The expected values are AprilTag positions of the WPILib field layout and the manual's
    inches."""
    tag = {t["ID"]: t["pose"]["translation"] for t in layout["tags"]}

    def base(name: str) -> np.ndarray:
        t = marks[name]
        return t[t[:, :, 2].max(1) < 0.5].reshape(-1, 3)

    def middle(points: np.ndarray, axis: int) -> float:
        return float((points[:, axis].min() + points[:, axis].max()) / 2.0)

    blue, red = bumps["bump_blue_low"], bumps["bump_red_low"]
    hub, tower_blue, tower_red = base("hub_blue"), marks["tower_blue"], marks["tower_red"]
    legs = base("trench_blue")
    leg = legs[legs[:, 1] < layout["field"]["width"] / 2.0]
    rows = [
        ("blue bumps' centre x, midway between AprilTags 20 and 26 on the blue HUB",
         blue["centre_x_m"], (tag[20]["x"] + tag[26]["x"]) / 2.0),
        ("red bumps' centre x, midway between AprilTags 4 and 10 on the red HUB",
         red["centre_x_m"], (tag[4]["x"] + tag[10]["x"]) / 2.0),
        ("blue TOWER's centre y, AprilTag 31", middle(tower_blue.reshape(-1, 3), 1), tag[31]["y"]),
        ("red TOWER's centre y, AprilTag 15", middle(tower_red.reshape(-1, 3), 1), tag[15]["y"]),
        ("blue HUB's width in y, manual 47 in",
         float(hub[:, 1].max() - hub[:, 1].min()), 47.0 * INCH),
        ("bump height, manual 6.513 in", blue["height_m"], 6.513 * INCH),
        ("bump depth in x, manual 44.4 in", blue["depth_x_m"], 44.4 * INCH),
        ("clear width between TRENCH leg and HUB, manual 73.0 in",
         float(hub[:, 1].min() - leg[:, 1].max()), 73.0 * INCH),
    ]  # fmt: skip
    return [
        {"what": what, "measured_m": round(got, 6), "expected_m": round(want, 6),
         "difference_mm": round((got - want) * 1e3, 3)}
        for what, got, want in rows
    ]  # fmt: skip


def agreement(name: str, glb: np.ndarray, obj: np.ndarray, measured: dict) -> dict:
    from scipy.spatial import cKDTree

    a, b = glb.reshape(-1, 3), obj.reshape(-1, 3)
    apart = max(cKDTree(a).query(b)[0].max(), cKDTree(b).query(a)[0].max())
    other = measure(obj)
    height = max(
        float(np.abs(np.subtract(one["z_mm"], two["z_mm"])).max())
        for one, two in zip(measured["sections"], other["sections"], strict=True)
    )
    return {
        "obj_group": name.replace(": ", "_").replace(" <", "_").replace(">", ""),
        "triangles_glb": len(glb),
        "triangles_obj": len(obj),
        "farthest_vertex_um": round(float(apart) * 1e6, 1),
        "largest_height_difference_mm": round(height, 3),
    }


def clear_width(marks: dict[str, np.ndarray], name: str, width: float) -> tuple[float, float]:
    """The y range of a bump that a robot can reach: from the TRENCH leg's face to the HUB's."""
    side = name.split("_")[1]
    faces = {}
    for what in ("hub", "trench"):
        t = marks[f"{what}_{side}"]
        points = t[t[:, :, 2].max(1) < 0.5].reshape(-1, 3)
        faces[what] = points[:, 1]
    middle = width / 2.0
    if name.endswith("low"):
        leg = faces["trench"][faces["trench"] < middle].max()
        return round(float(leg), 6), round(float(faces["hub"].min()), 6)
    leg = faces["trench"][faces["trench"] > middle].min()
    return round(float(faces["hub"].max()), 6), round(float(leg), 6)


def make_profile(glb: Path, obj_dir: Path) -> dict:
    layout = json.loads(LAYOUT.read_text())
    length, width = layout["field"]["length"], layout["field"]["width"]
    solids = read_glb(glb, [*GROUPS, *LANDMARKS.values()], length, width)
    marks = {name: solids[node] for name, node in LANDMARKS.items()}
    bumps = {}
    for node, name in GROUPS.items():
        reach = clear_width(marks, name, width)
        bumps[name] = {"cad_group": node, "reachable_y_m": list(reach)} | measure(solids[node])
    checks = frame_checks(bumps, marks, layout)
    for check in checks:
        if abs(check["difference_mm"]) > FRAME_LIMIT_MM:
            raise ValueError(f"the CAD is not in the field frame: {check}")
    agree = {
        name: agreement(node, solids[node], read_obj_group(obj_dir, node), bumps[name])
        for node, name in GROUPS.items()
    }
    return {
        "schema": 1,
        "source": {
            "file": glb.name,
            "sha256": hashlib.sha256(glb.read_bytes()).hexdigest(),
            "layout": LAYOUT.relative_to(REPO).as_posix(),
        },
        "frame": "x_m, y_m: field, origin at the blue wall's corner, x to red. z_mm: above the "
        "carpet. The heights at x_start_m + i * x_step_m are z_mm[i]. surface_z_mm is the median "
        "of the sections, so fastener holes are not in it; the sections have them. outline_xz_m "
        "is the ground a wheel meets: the surface without the seam between the two ramp plates, "
        "outline_worst_mm its greatest distance from surface_z_mm outside that seam. "
        "reachable_y_m is from the TRENCH leg's face to the HUB's face.",
        "frame_checks": checks,
        "glb_against_obj": agree,
        "bumps": bumps,
    }


# --- the colliders --------------------------------------------------------------------------


def collider_triangles(model, name: str) -> np.ndarray:
    """The twelve triangles of each box `<name>_*` of a compiled model."""
    import mujoco

    corners = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float)
    quads = ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5))
    faces = np.array([f for a, b, c, d in quads for f in ((a, b, c), (a, c, d))])
    out = []
    for i in range(model.ngeom):
        geom = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if not geom.startswith(f"{name}_") or not model.geom_contype[i]:
            continue
        if model.geom_type[i] != mujoco.mjtGeom.mjGEOM_BOX:
            raise ValueError(f"{geom} is not a box")
        turn = np.zeros(9)
        mujoco.mju_quat2Mat(turn, model.geom_quat[i])
        points = (corners * model.geom_size[i]) @ turn.reshape(3, 3).T + model.geom_pos[i]
        out.append(points[faces])
    if not out:
        raise ValueError(f"no collider of the model is named {name}_*")
    return np.concatenate(out)


def wheel_height(x: np.ndarray, z: np.ndarray, radius: float) -> np.ndarray:
    """How far a wheel of that radius is lifted when its axle is over each x, z being the ground."""
    step = float(x[1] - x[0])
    reach = int(radius / step)
    offsets = np.arange(-reach, reach + 1)
    drop = np.sqrt(np.maximum(radius**2 - (offsets * step) ** 2, 0.0)) - radius
    padded = np.pad(z, reach, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, len(offsets))
    return np.maximum((windows + drop).max(axis=1), 0.0)


def make_comparison(profile: dict, model, wheel_radius: float) -> dict:
    out = {}
    for name, cad in profile["bumps"].items():
        box = measure(
            collider_triangles(model, name), across_x=[cut["x_m"] for cut in cad["across"]]
        )
        x = grid(min(cad["toe_lo_x_m"], box["toe_lo_x_m"]) - 0.1,
                 max(cad["toe_hi_x_m"], box["toe_hi_x_m"]) + 0.1, GRID_M)  # fmt: skip
        there, here = resample(cad, x), resample(box, x)
        off = here - there
        fine = np.arange(x[0], x[-1], WHEEL_GRID_M)
        lifts = [wheel_height(fine, outline_height(m["outline_xz_m"], fine), wheel_radius) * 1e3
                 for m in (box, cad)]  # fmt: skip
        ramp = np.zeros(len(x), bool)
        for a, b in ((cad["toe_lo_x_m"], box["ridge_lo_x_m"]),
                     (box["ridge_hi_x_m"], cad["toe_hi_x_m"])):  # fmt: skip
            ramp |= (x > a + 0.005) & (x < b - 0.005)
        at = np.concatenate([x, [cad["toe_lo_x_m"] - 1e-6, cad["toe_hi_x_m"] + 1e-6]])
        ground = np.subtract(*(outline_height(m["outline_xz_m"], at) * 1e3 for m in (box, cad)))
        out[name] = {
            "F-BUMP-X": {
                "depth_x_mm": _delta(box, cad, "depth_x_m"),
                "toe_lo_x_mm": _delta(box, cad, "toe_lo_x_m"),
                "toe_hi_x_mm": _delta(box, cad, "toe_hi_x_m"),
                "height_mm": _delta(box, cad, "height_m"),
                "crest_width_mm": round(box["crest_width_mm"] - cad["crest_width_mm"], 3),
                "ramp_angle_deg": round(
                    box["ramp_lo"]["angle_deg"] - cad["ramp_lo"]["angle_deg"], 4
                ),
                "toe_lip_top_mm": round(box["toe_lip_top_lo_mm"] - cad["toe_lip_top_lo_mm"], 3),
                "surface_over_the_ramps_mm": round(float(np.median(off[ramp])), 3),
                "surface_highest_above_cad_mm": round(float(ground.max()), 3),
                "surface_highest_above_cad_at_x_m": round(float(at[ground.argmax()]), 6),
                "surface_deepest_below_cad_mm": round(float(ground.min()), 3),
                "wheel_ride_highest_above_cad_mm": round(float((lifts[0] - lifts[1]).max()), 3),
                "wheel_ride_deepest_below_cad_mm": round(float((lifts[0] - lifts[1]).min()), 3),
            },
            "F-BUMP-Y": {
                "width_y_mm": _delta(box, cad, "width_y_m"),
                "y_lo_mm": _delta(box, cad, "y_lo_m"),
                "y_hi_mm": _delta(box, cad, "y_hi_m"),
                "past_the_reachable_y_mm": [
                    round((cad["reachable_y_m"][0] - box["y_lo_m"]) * 1e3, 3),
                    round((box["y_hi_m"] - cad["reachable_y_m"][1]) * 1e3, 3),
                ],
            },
            "collider": {k: v for k, v in box.items() if k not in ("sections", "across")},
            "collider_across": box["across"],
            "difference": {
                "x_start_m": float(x[0]),
                "x_step_m": GRID_M,
                "collider_minus_cad_mm": [round(float(v), 3) for v in off],
            },
        }
    return {
        "schema": 1,
        "meaning": "Collider minus CAD: positive is higher, wider or farther along x or y. The "
        "surface and wheel numbers are taken between the two outlines, so without the seam between "
        "the ramp plates; the difference has it.",
        "wheel_radius_m": wheel_radius,
        "bumps": out,
    }


def resample(measured: dict, x: np.ndarray) -> np.ndarray:
    """surface_z_mm at x, which lies on the same millimetre grid. Outside there is carpet."""
    z = np.array(measured["surface_z_mm"])
    i = np.round((x - measured["x_start_m"]) / measured["x_step_m"]).astype(int)
    inside = (i >= 0) & (i < len(z))
    return np.where(inside, z[np.clip(i, 0, len(z) - 1)], 0.0)


def _delta(box: dict, cad: dict, key: str) -> float:
    return round((box[key] - cad[key]) * 1e3, 3)


# --- drawing --------------------------------------------------------------------------------

INK, FAINT, HAIR = "#191919", "#666666", "#e7e7e7"
CAD_BLUE, BOX_ORANGE = "#257de0", "#f47230"


def draw(path: Path, name: str, cad: dict, found: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    box, by_x, by_y = found["collider"], found["F-BUMP-X"], found["F-BUMP-Y"]
    plt.rcParams.update(
        {"font.size": 10, "axes.edgecolor": "#c2c2c2", "text.color": INK}
        | dict.fromkeys(("axes.labelcolor", "xtick.color", "ytick.color"), FAINT)
    )
    fig, axes = plt.subplots(4, 1, figsize=(13, 15), dpi=100, layout="constrained",
                             height_ratios=[1.1, 0.9, 0.8, 1.0])  # fmt: skip
    x_cad = cad["x_start_m"] + np.arange(len(cad["surface_z_mm"])) * cad["x_step_m"]
    x_box = box["x_start_m"] + np.arange(len(box["surface_z_mm"])) * box["x_step_m"]
    limits = (box["toe_lo_x_m"] - 0.05, box["toe_hi_x_m"] + 0.05)

    def lines(ax):
        for section in cad["sections"]:
            ax.plot(x_cad, section["z_mm"], color="#9dc8f7", lw=0.8)
        ax.plot([], [], color="#9dc8f7", lw=0.8, label="CAD, each section (dips: fastener holes)")
        ax.plot(x_box, box["surface_z_mm"], color=BOX_ORANGE, lw=2, label="simulator's collider")
        ax.plot(x_cad, cad["surface_z_mm"], color=CAD_BLUE, lw=2, label="CAD, median section")

    lines(axes[0])
    axes[0].set(xlim=limits, ylabel="height above carpet, mm")
    pairs = [
        f"{what} {box_value:.{digits}f} {unit} against {cad_value:.{digits}f} {unit}"
        for what, box_value, cad_value, digits, unit in (
            ("depth", box["depth_x_m"] * 1e3, cad["depth_x_m"] * 1e3, 1, "mm"),
            ("flat crest", box["crest_width_mm"], cad["crest_width_mm"], 1, "mm"),
            ("ramps", box["ramp_lo"]["angle_deg"], cad["ramp_lo"]["angle_deg"], 2, "deg"),
        )
    ]
    axes[0].set_title(
        f"{name}: collider against {cad['cad_group']} of the field CAD\n{', '.join(pairs)}",
        loc="left", fontsize=12,
    )  # fmt: skip
    axes[0].legend(loc="upper right", frameon=False)

    lines(axes[1])
    axes[1].set(xlim=(box["toe_lo_x_m"] - 0.02, cad["toe_lo_x_m"] + 0.09), ylim=(-2, 62),
                ylabel="height above carpet, mm", aspect=1e-3)  # fmt: skip
    lip = cad["toe_lip_top_lo_mm"]
    axes[1].set_title(
        f"The foot of the ramp, to scale. The CAD plate ends in a lip, {lip:.1f} mm high",
        loc="left", fontsize=11,
    )  # fmt: skip

    off = found["difference"]
    x_off = off["x_start_m"] + np.arange(len(off["collider_minus_cad_mm"])) * off["x_step_m"]
    seam = (x_off > cad["ridge_lo_x_m"]) & (x_off < cad["ridge_hi_x_m"])
    axes[2].plot(x_off, np.where(seam, np.nan, off["collider_minus_cad_mm"]), color=INK, lw=1.5)
    axes[2].axhline(0, color="#c2c2c2", lw=1)
    axes[2].set(xlim=limits, xlabel="field x, m", ylabel="collider minus CAD, mm")
    axes[2].set_title(
        f"The collider is {by_x['surface_over_the_ramps_mm']:.1f} mm too high along the ramps and "
        f"{by_x['surface_highest_above_cad_mm']:.1f} mm at the CAD's toe",
        loc="left", fontsize=11,
    )  # fmt: skip

    for solid, across, colour, label in (
        (box, found["collider_across"][0], BOX_ORANGE, "simulator's collider"),
        (cad, cad["across"][0], CAD_BLUE, "CAD, every part"),
    ):
        y = solid["y_start_m"] + np.arange(len(across["z_mm"])) * solid["y_step_m"]
        axes[3].plot(y, across["z_mm"], color=colour, lw=2, label=label)
    for at, what in zip(cad["reachable_y_m"], ("lo", "hi"), strict=True):
        leg = (what == "lo") == name.endswith("low")
        axes[3].axvline(at, color=FAINT, lw=1, ls=(0, (4, 3)))
        side, shift = ("right", -6) if what == "lo" else ("left", 6)
        axes[3].annotate(
            "TRENCH leg's face" if leg else "HUB's face", (at, 128), color=FAINT, ha=side,
            xytext=(shift, 0), textcoords="offset points",
        )  # fmt: skip
    axes[3].set(ylim=(-4, 140), xlabel="field y, m", ylabel="height above carpet, mm")
    axes[3].set_title(f"Across the bump at x = {cad['across'][0]['x_m']:.3f} m: the collider runs "
                      f"{-by_y['y_lo_mm']:.1f} mm past the CAD's ramp at low y and "
                      f"{by_y['y_hi_mm']:.1f} mm at high y", loc="left", fontsize=11)  # fmt: skip
    axes[3].legend(loc="lower center", frameon=False)
    for ax in axes:
        ax.grid(color=HAIR, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)


# --- the commands ---------------------------------------------------------------------------


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=1, allow_nan=False)
    flat = re.compile(r"\[[-+0-9.eE,\s]+\]")
    path.write_text(flat.sub(lambda m: " ".join(m[0].split()), text) + "\n")


def default_glb() -> Path:
    from scripts import fixtures

    return fixtures.verified_path("CAD-FIELD-GLB")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The field bumps' measured cross-sections.")
    subs = parser.add_subparsers(dest="command", required=True)
    p = subs.add_parser("profile", help="measure the CAD")
    p.add_argument("out", type=Path)
    p.add_argument("--field-glb", type=Path, help="default: the fixture CAD-FIELD-GLB")
    p.add_argument("--obj-dir", type=Path, default=OBJ_DIR)
    p = subs.add_parser("compare", help="measure the colliders and draw both, one plot per bump")
    p.add_argument("out", type=Path)
    p.add_argument("--profile", type=Path, required=True)
    p.add_argument("--field-file", type=Path, help="default: the simulator's own")
    args = parser.parse_args(argv)

    if args.command == "profile":
        profile = make_profile(args.field_glb or default_glb(), args.obj_dir)
        write_json(args.out, profile)
        for check in profile["frame_checks"]:
            print(f"{check['difference_mm']:+7.3f} mm  {check['what']}")
        for name, bump in profile["bumps"].items():
            angles = [bump[ramp]["angle_deg"] for ramp in ("ramp_lo", "ramp_hi")]
            print(
                f"{name}: depth {bump['depth_x_m']:.4f} m, height {bump['height_m']:.5f} m, "
                f"ramps {angles[0]:.3f} and {angles[1]:.3f} deg, "
                f"crest {bump['crest_width_mm']:.2f} mm, lip {bump['toe_lip_top_lo_mm']:.2f} mm, "
                f"y {bump['y_lo_m']:.4f} to {bump['y_hi_m']:.4f} m"
            )
        return 0

    from pwrdrive.config.models import Config
    from pwrdrive.core.model import build_model

    config = Config(**({"field_file": args.field_file} if args.field_file else {}))
    profile = json.loads(args.profile.read_text())
    result = make_comparison(profile, build_model(config), config.robot_params.wheel_radius)
    write_json(args.out / "comparison.json", result)
    for name, found in result["bumps"].items():
        draw(args.out / f"{name}.png", name, profile["bumps"][name], found)
        print(name, json.dumps({k: found[k] for k in ("F-BUMP-X", "F-BUMP-Y")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
