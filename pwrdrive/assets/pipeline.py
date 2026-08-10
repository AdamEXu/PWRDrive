"""GLB -> OBJ asset conversion pipeline for PWRDrive's MuJoCo scene.

Usage:
    uv run python -m pwrdrive.assets.pipeline [--force] [--only robot|field] ...

Outputs (default `assets/build/`):
    robot/  chassis.obj, bumper.obj, <joint>.obj x5, manifest.json
    field/  one OBJ per top-level field group (fuel game pieces stripped),
            manifest.json

Coordinate conventions
----------------------
MuJoCo is Z-up. The two GLBs use *different* up conventions (verified
empirically, see docs/ground_truth/glb_inventory.md):

- field-2026.glb is Y-up (glTF convention; field-meta.json declares the
  matching `rotations: [{axis: x, degrees: 90}]`). Field vertices are
  converted with the change of basis  (x, y, z)_glb -> (x, -z, y)_mujoco.
- Robot-Full.glb is ALREADY Z-up in its world frame (bumper ring lies in the
  GLB X-Y plane; TurretRControl's rig axis maps to world -Z; the frame's
  square 0.72 x 0.72 footprint spans X-Y with 0.568 m height along Z).
  Robot vertices get the identity transform — applying the Y-up conversion
  would tip the robot onto its side.

Robot: `chassis` and `bumper` groups are exported in the robot root frame
(Z-up). Each of the 5 rig joint groups is exported in its *control node's
local frame* so MJCF bodies can articulate them; the manifest records each
control node's world transform ("attachment_transform_zup") and the joint
axis in the control node's local frame (as robot-rig.json defines it).

Field: exported in the WPILib blue-alliance corner frame: after the up-axis
conversion, the GLB's center origin is shifted by +(16.541/2, 8.069/2) m so
(0, 0) is the blue-side field corner and x points down-field.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

from pwrdrive.assets import gltf as g

SCHEMA_VERSION = 2

# Colors closer than this in RGB are the same material to the eye; quantizing here keeps
# near-duplicate CAD materials (83 in Robot-Full.glb, many differing in the 4th decimal)
# from each becoming its own mesh asset.
_COLOR_QUANT = 1 / 64.0
# Per-group cap on distinct-color parts. Beyond this the smallest parts are folded into
# the nearest surviving color — a part that small is a fastener, not a read.
_MAX_PARTS_PER_GROUP = 32
# glTF default base color when a primitive has no material.
_DEFAULT_RGBA = (0.7, 0.7, 0.7, 1.0)

# Change of basis Y-up (glTF) -> Z-up (MuJoCo): v' = (x, -z, y).
YUP_TO_ZUP = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)

# WPILib 2026 field: 651.22 in x 317.677 in (from field-meta.json).
FIELD_SIZE_M = (16.541, 8.069)
FIELD_ORIGIN_SHIFT = (FIELD_SIZE_M[0] / 2.0, FIELD_SIZE_M[1] / 2.0)  # (8.2705, 4.0345)

BUMPER_MESH_NAME = "Plane"  # robot-rig.json says bumperNodes: ["Plane"], but that is a
# MESH name; the node carrying it is unnamed (see docs/ground_truth/glb_inventory.md).

_CAD_ROOT = Path.home() / "Developer/PWRUP-vibecoded-admin-panel/apps/comp"
DEFAULT_ROBOT_GLB = _CAD_ROOT / "cad-assets/Robot-Full.glb"
DEFAULT_FIELD_GLB = _CAD_ROOT / "cad-assets/field-2026.glb"
DEFAULT_RIG_JSON = _CAD_ROOT / "public/cad/robot-rig.json"
DEFAULT_FIELD_META = _CAD_ROOT / "public/cad/field-meta.json"
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[2] / "assets/build"

_SETTINGS = {
    "schema": SCHEMA_VERSION,
    "decode": "DracoPy + normalized-int dequantization (int16 / 32767.0)",
    "axis_transform_robot": "identity (robot GLB world frame is already Z-up)",
    "axis_transform_field": "(x, y, z)_glb -> (x, -z, y)  [Y-up -> Z-up, +90deg about X]",
    "field_origin": "wpilib_blue_corner",
    "field_origin_shift_m": list(FIELD_ORIGIN_SHIFT),
    "obj_precision": "%.6f",
    "decimation": "skipped (no lightweight decimator; triangle counts recorded)",
    "material_split": (
        f"one OBJ part per glTF baseColorFactor, quantized to {_COLOR_QUANT}, "
        f"max {_MAX_PARTS_PER_GROUP} parts/group"
    ),
}


# ---------------------------------------------------------------------------
# helpers


def _sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _settings_sha1() -> str:
    return hashlib.sha1(_canonical_json(_SETTINGS).encode()).hexdigest()


def _sanitize(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
    return s or "unnamed"


def _round3(vec: np.ndarray) -> list[float]:
    return [round(float(v), 6) for v in vec]


def _node_name(gltf, idx: int) -> str:
    return gltf.nodes[idx].name or f"<node:{idx}>"


def _material_rgba(gltf, material_index: int | None) -> tuple[float, float, float, float]:
    """Base color of a glTF material, quantized so near-identical CAD materials merge."""
    if material_index is None or not gltf.materials:
        return _DEFAULT_RGBA
    pbr = gltf.materials[material_index].pbrMetallicRoughness
    factor = pbr.baseColorFactor if pbr is not None else None
    if not factor:
        return _DEFAULT_RGBA
    rgba = [min(1.0, max(0.0, float(c))) for c in list(factor)[:4]]
    while len(rgba) < 4:
        rgba.append(1.0)
    return tuple(round(c / _COLOR_QUANT) * _COLOR_QUANT for c in rgba)  # type: ignore[return-value]


class _MeshCache:
    """Lazy per-mesh decode cache (meshes are instanced by multiple nodes)."""

    def __init__(self, gltf, blob: bytes):
        self._gltf = gltf
        self._blob = blob
        self._cache: dict[int, list[tuple[tuple[float, ...], np.ndarray, np.ndarray]]] = {}

    def primitives(self, mesh_index: int) -> list[tuple[tuple[float, ...], np.ndarray, np.ndarray]]:
        if mesh_index not in self._cache:
            prims = []
            for prim in self._gltf.meshes[mesh_index].primitives:
                decoded = g.decode_primitive(self._gltf, self._blob, prim)
                if decoded is not None:
                    prims.append((_material_rgba(self._gltf, prim.material), *decoded))
            self._cache[mesh_index] = prims
        return self._cache[mesh_index]


def _merge_buckets(
    buckets: dict[tuple[float, ...], tuple[list[np.ndarray], list[np.ndarray], int]],
) -> list[tuple[tuple[float, ...], np.ndarray, np.ndarray]]:
    """Concatenate each color bucket, then fold the smallest ones into their nearest
    surviving color until at most ``_MAX_PARTS_PER_GROUP`` remain."""
    parts = [
        (rgba, np.concatenate(vs), np.concatenate(fs))
        for rgba, (vs, fs, _) in buckets.items()
        if vs
    ]
    parts.sort(key=lambda p: len(p[2]), reverse=True)
    if len(parts) <= _MAX_PARTS_PER_GROUP:
        return parts

    keep = parts[:_MAX_PARTS_PER_GROUP]
    merged: list[list] = [[rgba, [v], [f]] for rgba, v, f in keep]
    keep_rgb = np.array([p[0][:3] for p in keep])
    for rgba, v, f in parts[_MAX_PARTS_PER_GROUP:]:
        nearest = int(np.argmin(np.sum((keep_rgb - np.array(rgba[:3])) ** 2, axis=1)))
        merged[nearest][1].append(v)
        merged[nearest][2].append(f + sum(len(x) for x in merged[nearest][1][:-1]))
    return [(rgba, np.concatenate(vs), np.concatenate(fs)) for rgba, vs, fs in merged]


def _collect_group(
    gltf,
    cache: _MeshCache,
    node_indices: list[int],
    world: dict[int, np.ndarray],
    pre: np.ndarray,
) -> list[tuple[tuple[float, ...], np.ndarray, np.ndarray]]:
    """Concatenate the mesh geometry under `node_indices` (transformed by
    `pre @ world[node]`) into one part PER MATERIAL COLOR.

    Splitting by material is what lets the scene render the CAD's real colors: MuJoCo
    binds one material per geom, so a group that mixes black polycarbonate, bare
    aluminium and green anodizing has to become one mesh per color or lose all three.
    Returns [(rgba, vertices (n,3), faces (m,3) 0-based)], largest part first.
    """
    buckets: dict[tuple[float, ...], tuple[list[np.ndarray], list[np.ndarray], int]] = {}
    for idx in node_indices:
        node = gltf.nodes[idx]
        if node.mesh is None:
            continue
        m = pre @ world[idx]
        rot, trans = m[:3, :3], m[:3, 3]
        for rgba, positions, prim_faces in cache.primitives(node.mesh):
            if not len(positions):
                continue
            vs, fs, offset = buckets.setdefault(rgba, ([], [], 0))
            vs.append(positions @ rot.T + trans)
            fs.append(prim_faces + offset)
            buckets[rgba] = (vs, fs, offset + len(positions))
    return _merge_buckets(buckets)


def _write_obj(path: Path, group_name: str, verts: np.ndarray, faces: np.ndarray) -> int:
    """Write an OBJ (positions + triangles only; MuJoCo computes normals).

    Deterministic output: no timestamps, fixed float format. Returns bytes written.
    """
    with open(path, "w") as f:
        f.write("# pwrdrive.assets.pipeline\n")
        f.write("# frame: see manifest.json in this directory\n")
        f.write(f"o {group_name}\n")
        np.savetxt(f, verts, fmt="v %.6f %.6f %.6f")
        np.savetxt(f, faces + 1, fmt="f %d %d %d")
    return path.stat().st_size


def _group_entry(
    parts: list[tuple[tuple[float, ...], np.ndarray, np.ndarray]],
    part_files: list[str],
    node_names: list[str],
    **extra: Any,
) -> dict[str, Any]:
    all_verts = [v for _, v, _ in parts if len(v)]
    entry: dict[str, Any] = {
        "parts": [
            {
                "file": file_name,
                "rgba": [round(float(c), 6) for c in rgba],
                "vertices": int(len(v)),
                "triangles": int(len(f)),
            }
            for file_name, (rgba, v, f) in zip(part_files, parts, strict=True)
        ],
        "node_count": len(node_names),
        "nodes": node_names,
        "vertices": int(sum(len(v) for _, v, _ in parts)),
        "triangles": int(sum(len(f) for _, _, f in parts)),
    }
    if all_verts:
        entry["bbox_min"] = _round3(np.concatenate(all_verts).min(axis=0))
        entry["bbox_max"] = _round3(np.concatenate(all_verts).max(axis=0))
    entry.update(extra)
    return entry


def _write_parts(
    out_dir: Path, key: str, parts: list[tuple[tuple[float, ...], np.ndarray, np.ndarray]]
) -> tuple[list[str], int]:
    """Write one OBJ per color part; returns (file names, total bytes)."""
    names: list[str] = []
    total = 0
    for i, (_, verts, faces) in enumerate(parts):
        file_name = f"{key}__p{i:02d}.obj"
        total += _write_obj(out_dir / file_name, f"{key}_p{i:02d}", verts, faces)
        names.append(file_name)
    return names, total


def _manifest_up_to_date(out_dir: Path, source_sha1: str) -> bool:
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.exists():
        return False
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    if manifest.get("source", {}).get("sha1") != source_sha1:
        return False
    if manifest.get("settings_sha1") != _settings_sha1():
        return False
    return all(
        (out_dir / part["file"]).exists()
        for grp in manifest.get("groups", {}).values()
        for part in grp.get("parts", [])
    )


def _write_manifest(out_dir: Path, manifest: dict[str, Any]) -> Path:
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return path


def _ensure_build_gitignore(build_dir: Path) -> None:
    build_dir.mkdir(parents=True, exist_ok=True)
    gitignore = build_dir / ".gitignore"
    if not gitignore.exists():
        gitignore.write_text("*\n!.gitignore\n")


# ---------------------------------------------------------------------------
# robot


def build_robot(
    robot_glb: Path, rig_json: Path, out_dir: Path, force: bool = False
) -> dict[str, Any]:
    source_sha1 = _sha1_file(robot_glb)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not force and _manifest_up_to_date(out_dir, source_sha1):
        return {"status": "skipped", "manifest": out_dir / "manifest.json"}

    rig = json.loads(rig_json.read_text())
    gltf, blob = g.load_glb(robot_glb)
    world = g.world_matrices(gltf)
    children = g.children_map(gltf)
    cache = _MeshCache(gltf, blob)
    name_to_idx = {n.name: i for i, n in enumerate(gltf.nodes) if n.name}

    # Rig joint subtrees.
    rig_subtrees: dict[str, tuple[int, list[int]]] = {}
    claimed: set[int] = set()
    for joint_key, joint in rig["joints"].items():
        ctrl_name = joint["nodeName"]
        if ctrl_name not in name_to_idx:
            raise ValueError(f"rig control node {ctrl_name!r} not found in {robot_glb.name}")
        ctrl_idx = name_to_idx[ctrl_name]
        subtree = g.subtree_indices(children, ctrl_idx)
        rig_subtrees[joint_key] = (ctrl_idx, subtree)
        claimed.update(subtree)

    # Bumper: matched by MESH name (robot-rig.json's bumperNodes:["Plane"] names a
    # mesh; the node carrying it is unnamed).
    bumper_nodes = [
        i
        for i, node in enumerate(gltf.nodes)
        if node.mesh is not None and gltf.meshes[node.mesh].name == BUMPER_MESH_NAME
    ]
    claimed.update(bumper_nodes)

    # Chassis: every remaining mesh-bearing node (FrameControl subtree + strays).
    chassis_nodes = [
        i for i, node in enumerate(gltf.nodes) if node.mesh is not None and i not in claimed
    ]

    # Robot GLB world frame is already Z-up (see module docstring): identity.
    robot_xform = np.eye(4)
    groups: dict[str, dict[str, Any]] = {}
    totals = {"vertices": 0, "triangles": 0, "obj_bytes": 0}

    def emit(key: str, nodes: list[int], pre: np.ndarray, **extra: Any) -> None:
        parts = _collect_group(gltf, cache, nodes, world, pre)
        part_files, size = _write_parts(out_dir, key, parts)
        names = [_node_name(gltf, i) for i in nodes if gltf.nodes[i].mesh is not None]
        groups[key] = _group_entry(parts, part_files, names, **extra)
        totals["vertices"] += sum(len(v) for _, v, _ in parts)
        totals["triangles"] += sum(len(f) for _, _, f in parts)
        totals["obj_bytes"] += size

    emit("chassis", chassis_nodes, robot_xform, frame="robot_root_zup")
    emit(
        "bumper",
        bumper_nodes,
        robot_xform,
        frame="robot_root_zup",
        matched_by=f"mesh name == {BUMPER_MESH_NAME!r}",
    )
    for joint_key, (ctrl_idx, subtree) in rig_subtrees.items():
        joint = rig["joints"][joint_key]
        ctrl_world = world[ctrl_idx]
        pre = np.linalg.inv(ctrl_world)  # export in control-node local frame
        attachment = robot_xform @ ctrl_world
        emit(
            joint_key,
            subtree,
            pre,
            frame="joint_local",
            control_node=joint["nodeName"],
            attachment_transform_zup=[_round3(row) for row in attachment],
            joint={
                "type": joint["type"],
                "axis_local": [float(a) for a in joint["axis"]],
                "limits": joint.get("limits"),
            },
        )

    manifest = {
        "schema": SCHEMA_VERSION,
        "asset": "robot",
        "source": {"file": robot_glb.name, "sha1": source_sha1, "bytes": robot_glb.stat().st_size},
        "settings": _SETTINGS,
        "settings_sha1": _settings_sha1(),
        "coordinate_frame": {
            "up": "z",
            "transform_glb_to_output": "identity (robot GLB world frame is already Z-up)",
        },
        "groups": groups,
        "totals": totals,
    }
    return {"status": "built", "manifest": _write_manifest(out_dir, manifest)}


# ---------------------------------------------------------------------------
# field


def _staged_fuel_names(field_meta: Path) -> set[str]:
    meta = json.loads(field_meta.read_text())
    staged: set[str] = set()
    for piece in meta.get("gamePieces", []):
        staged.update(piece.get("stagedObjects", []))
    return staged


def build_field(
    field_glb: Path, field_meta: Path, out_dir: Path, force: bool = False
) -> dict[str, Any]:
    source_sha1 = _sha1_file(field_glb)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not force and _manifest_up_to_date(out_dir, source_sha1):
        return {"status": "skipped", "manifest": out_dir / "manifest.json"}

    staged = _staged_fuel_names(field_meta)
    # stagedObjects use sanitize+dedup names (GE-26900_Fuel, GE-26900_Fuel_1, ...);
    # base names cover any ordering mismatch between the meta and the GLB.
    staged_bases = {re.sub(r"_\d+$", "", n) for n in staged}

    gltf, blob = g.load_glb(field_glb)
    world = g.world_matrices(gltf)
    children = g.children_map(gltf)
    cache = _MeshCache(gltf, blob)

    # Output frame: Y-up -> Z-up, then shift GLB center origin to the WPILib
    # blue corner so (0, 0, 0) is the blue-side corner of the carpet at floor level.
    shift = np.eye(4)
    shift[0, 3] = FIELD_ORIGIN_SHIFT[0]
    shift[1, 3] = FIELD_ORIGIN_SHIFT[1]
    pre = shift @ YUP_TO_ZUP

    # Group depth-1 nodes by sanitized name (merging repeated instances such as
    # tape strips and the two carpet halves); strip staged fuel game pieces.
    group_nodes: dict[str, list[int]] = {}
    stripped: list[str] = []
    seen_counts: dict[str, int] = {}
    for root in g.root_indices(gltf):
        for child in children.get(root, []):
            raw = _node_name(gltf, child)
            base = _sanitize(raw)
            n = seen_counts.get(base, 0)
            seen_counts[base] = n + 1
            dedup = base if n == 0 else f"{base}_{n}"
            if dedup in staged or base in staged_bases:
                stripped.append(dedup)
                continue
            group_nodes.setdefault(base, []).append(child)

    groups: dict[str, dict[str, Any]] = {}
    totals = {"vertices": 0, "triangles": 0, "obj_bytes": 0}
    empty: list[str] = []
    for key in sorted(group_nodes):
        nodes: list[int] = []
        for top in group_nodes[key]:
            nodes.extend(g.subtree_indices(children, top))
        parts = _collect_group(gltf, cache, nodes, world, pre)
        if not any(len(f) for _, _, f in parts):
            empty.append(key)
            continue
        part_files, size = _write_parts(out_dir, key, parts)
        names = sorted({_node_name(gltf, i) for i in group_nodes[key]})
        groups[key] = _group_entry(parts, part_files, names, frame="wpilib_blue_corner_zup")
        totals["vertices"] += sum(len(v) for _, v, _ in parts)
        totals["triangles"] += sum(len(f) for _, _, f in parts)
        totals["obj_bytes"] += size

    manifest = {
        "schema": SCHEMA_VERSION,
        "asset": "field",
        "source": {"file": field_glb.name, "sha1": source_sha1, "bytes": field_glb.stat().st_size},
        "settings": _SETTINGS,
        "settings_sha1": _settings_sha1(),
        "coordinate_frame": {
            "up": "z",
            "transform_glb_to_output": "(x, y, z) -> (x + 8.2705, -z + 4.0345, y)",
            "origin": "wpilib_blue_corner",
            "field_size_m": list(FIELD_SIZE_M),
        },
        "stripped_fuel": {
            "count": len(stripped),
            "expected": len(staged),
            "match": "field-meta.json gamePieces[].stagedObjects (sanitized names)",
        },
        "empty_groups": empty,
        "groups": groups,
        "totals": totals,
    }
    return {"status": "built", "manifest": _write_manifest(out_dir, manifest)}


# ---------------------------------------------------------------------------
# entry points


def run(
    out_dir: Path = DEFAULT_OUT_DIR,
    robot_glb: Path = DEFAULT_ROBOT_GLB,
    field_glb: Path = DEFAULT_FIELD_GLB,
    rig_json: Path = DEFAULT_RIG_JSON,
    field_meta: Path = DEFAULT_FIELD_META,
    force: bool = False,
    assets: tuple[str, ...] = ("robot", "field"),
) -> dict[str, dict[str, Any]]:
    """Run the pipeline. Idempotent: skips an asset when its source sha1 and
    the pipeline settings are unchanged and all output files exist."""
    out_dir = Path(out_dir)
    _ensure_build_gitignore(out_dir)
    results: dict[str, dict[str, Any]] = {}
    if "robot" in assets:
        results["robot"] = build_robot(robot_glb, rig_json, out_dir / "robot", force=force)
    if "field" in assets:
        results["field"] = build_field(field_glb, field_meta, out_dir / "field", force=force)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m pwrdrive.assets.pipeline", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument("--robot", type=Path, default=DEFAULT_ROBOT_GLB, help="Robot GLB path")
    parser.add_argument("--field", type=Path, default=DEFAULT_FIELD_GLB, help="Field GLB path")
    parser.add_argument("--rig", type=Path, default=DEFAULT_RIG_JSON, help="robot-rig.json path")
    parser.add_argument(
        "--field-meta", type=Path, default=DEFAULT_FIELD_META, help="field-meta.json path"
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")
    parser.add_argument("--force", action="store_true", help="Rebuild even if up to date")
    parser.add_argument(
        "--only", choices=["robot", "field"], default=None, help="Build a single asset"
    )
    args = parser.parse_args(argv)

    assets = (args.only,) if args.only else ("robot", "field")
    for name, path in [("robot", args.robot), ("field", args.field)]:
        if name in assets and not path.exists():
            print(f"error: {name} GLB not found: {path}", file=sys.stderr)
            return 2

    results = run(
        out_dir=args.out,
        robot_glb=args.robot,
        field_glb=args.field,
        rig_json=args.rig,
        field_meta=args.field_meta,
        force=args.force,
        assets=assets,
    )
    for name, res in results.items():
        manifest = json.loads(Path(res["manifest"]).read_text())
        totals = manifest["totals"]
        print(
            f"{name}: {res['status']}  groups={len(manifest['groups'])} "
            f"tris={totals['triangles']:,} obj={totals['obj_bytes'] / 1e6:.1f} MB "
            f"-> {res['manifest']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
