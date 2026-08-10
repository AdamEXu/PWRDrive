"""Visual-mesh asset loader for the MuJoCo scene (build step 5 deliverable 1, 6).

Reads the converted OBJ groups + manifests produced by ``pwrdrive.assets.pipeline``
(``assets/build/{robot,field}/``) and prepares them for MJCF ``<asset><mesh>``
inclusion. The raw robot meshes total ~13M triangles (chassis alone ~11.5M) and the
field ~4M; loading them verbatim busts both MJCF compile time and render throughput.

The pipeline hands each group over already split into single-color PARTS (one per CAD
material), which is what lets the scene render the real CAD colors. This module works
per part and keeps that split intact.

So this module:

  * welds/dedups vertices per part (CAD exports carry massive positional
    duplication — one vertex per face corner), then
  * shares the group's triangle budget across its parts by source size with a floor
    (``_allocate``) and decimates each with ``fast_simplification``, then
  * writes the reduced meshes to a content-addressed cache
    (``assets/build/<asset>/decimated/``) keyed by (source sha, budget, welding),
    so the expensive reduction runs once and is skipped on every later build/run.

The output is a set of small OBJ files + a per-asset load manifest recording
in/out triangle counts (surfaced in the perf report). Alignment with the
collision primitives is preserved: welding and decimation only move/merge
vertices within a group; the group's frame (robot-root Z-up / WPILib blue-corner
Z-up) and world placement are unchanged, so a decimated field group still sits on
its collider (asserted by ``tests/test_meshes.py`` via bbox comparison).

Purity: this is a ``render``/asset-prep concern, not ``core``. It imports numpy +
fast_simplification + stdlib only; it never touches a GL context.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUILD_DIR = _REPO_ROOT / "assets" / "build"

# Per-group triangle budgets. Groups above their budget are decimated down to it;
# groups already under it are only vertex-welded (no shape change).
#
# These were an order of magnitude lower (chassis 40k from 11.5M). That reduction did not
# read as "a simplified robot", it read as a smashed 3D print: quadric collapse across a
# multi-part CAD assembly at 99.6% has to eat whole sub-parts, and what survived was
# unrecognisable. Budgets now sit where every real part keeps its silhouette.
#
# A budget is a floor on quality, not a hard cap on output: the decimator cannot collapse
# across the separate watertight sub-parts of a CAD assembly, so a group typically lands
# ~2x its budget. Measured render cost at these values is ~5.7 ms per robot instance plus
# ~14 ms for the field, resolution-independent (it is geometry submission, not fill), so
# the 6-robot scene is ~48 ms per rendered view.
ROBOT_BUDGETS: dict[str, int] = {
    "chassis": 150000,
    "bumper": 810,  # already tiny; keep exact (it is the alliance-colored ring)
    "index_wrist": 55000,
    "turret": 16000,
    "turret_gear": 10000,
    "climber_inner": 34000,
    "climber_outer": 20000,
}
# Field groups: the perimeter + hubs are the triangle hogs. Tape/carpet/depot are
# already trivial and pass through. Budgets keep field structure readable top-down.
FIELD_DEFAULT_BUDGET = 22000
FIELD_BUDGETS: dict[str, int] = {
    "FE-2026-02_Welded_Perimeter_Assy_1": 60000,
    "GE-26300_Hub_1": 45000,
    "GE-26300_Hub_2": 45000,
    # Outposts are thin/tall lattice; a harder cut collapses their fine features (~18 cm
    # boundary drift), so keep more triangles to preserve the silhouette.
    "GE-26000_Outpost_1": 45000,
    "GE-26000_Outpost_2": 45000,
}
# Groups below this triangle count are never decimated (only welded) — reduction of a
# tiny mesh buys nothing and risks visible degradation.
_MIN_DECIMATE_TRIS = 2000

# Small-component cull threshold (bbox diagonal, metres) per group. A quadric decimator
# cannot collapse ACROSS the separate watertight sub-parts of a CAD assembly, so those
# parts clamp the achievable triangle floor; culling the sub-threshold ones was how the
# chassis was forced down to its old 40k budget.
#
# That cull is why the robot rendered with pieces floating in mid-air: it deletes whole
# sub-parts by size, and the brackets and standoffs that visually CONNECT the surviving
# structure are exactly the parts it deletes. It is now limited to genuinely invisible
# hardware (sub-4 cm: bolts, nuts, washers, cable ends), with the raised budgets doing
# the real reduction.
ROBOT_CULL_DIAG: dict[str, float] = {
    "chassis": 0.04,
}
FIELD_CULL_DIAG: dict[str, float] = {
    "FE-2026-02_Welded_Perimeter_Assy_1": 0.05,
    "GE-26300_Hub_1": 0.05,
    "GE-26300_Hub_2": 0.05,
}

_CACHE_SCHEMA = 5


@dataclass(frozen=True)
class MeshPart:
    """One single-color slice of a group — the unit MuJoCo can bind a material to."""

    index: int
    obj_path: Path
    rgba: tuple[float, float, float, float]
    src_triangles: int
    triangles: int
    vertices: int


@dataclass(frozen=True)
class MeshGroup:
    """A prepared visual mesh group ready for MJCF asset inclusion."""

    key: str
    parts: tuple[MeshPart, ...]
    src_triangles: int
    triangles: int
    vertices: int
    frame: str
    # Extra manifest metadata carried through from the source group (joint spec,
    # attachment transform, bbox) so model.py can build articulated bodies.
    meta: dict


@dataclass(frozen=True)
class LoadedAssets:
    """All prepared groups for one asset (robot or field) + reduction stats."""

    asset: str
    groups: dict[str, MeshGroup]
    src_triangles: int
    out_triangles: int

    @property
    def reduction(self) -> float:
        if self.src_triangles == 0:
            return 1.0
        return self.out_triangles / self.src_triangles


def _weld(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge exactly-coincident vertices (quantized to 1e-6 m) and reindex faces.

    CAD OBJ exports duplicate a vertex for every face corner; welding collapses those,
    which both shrinks the mesh and lets the decimator collapse real edges (a decimator
    cannot merge across topological seams left by duplicate vertices)."""
    if not len(verts):
        return verts, faces
    quant = np.round(verts / 1e-6).astype(np.int64)
    unique_q, first_idx, inverse = np.unique(
        quant, axis=0, return_index=True, return_inverse=True
    )
    inverse = inverse.reshape(-1)  # old vertex index -> new (sorted-unique) index
    # Representative real (unquantized) position per unique slot: its first occurrence.
    new_verts = verts[first_idx]
    new_faces = inverse[faces]
    # Drop degenerate faces (two corners welded together).
    good = (
        (new_faces[:, 0] != new_faces[:, 1])
        & (new_faces[:, 1] != new_faces[:, 2])
        & (new_faces[:, 0] != new_faces[:, 2])
    )
    return new_verts, new_faces[good]


def _read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read positions + triangle faces from a pipeline-emitted OBJ (v / f only)."""
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                _, x, y, z = line.split()
                verts.append((float(x), float(y), float(z)))
            elif line.startswith("f "):
                parts = line.split()[1:]
                idx = [int(p.split("/")[0]) - 1 for p in parts]
                # OBJ faces are already triangles from the pipeline.
                faces.append((idx[0], idx[1], idx[2]))
    return (
        np.asarray(verts, dtype=np.float64),
        np.asarray(faces, dtype=np.int64).reshape(-1, 3),
    )


def _write_obj(path: Path, key: str, verts: np.ndarray, faces: np.ndarray) -> None:
    with open(path, "w") as fh:
        fh.write("# pwrdrive.assets.meshes (welded + decimated)\n")
        fh.write(f"o {key}\n")
        np.savetxt(fh, verts, fmt="v %.6f %.6f %.6f")
        np.savetxt(fh, faces + 1, fmt="f %d %d %d")


def _cull_tiny_components(
    verts: np.ndarray, faces: np.ndarray, min_diag: float
) -> tuple[np.ndarray, np.ndarray]:
    """Drop connected components whose bbox diagonal is below ``min_diag`` metres.

    CAD assemblies are thousands of separate watertight sub-parts (bolts, bearings,
    electronics) — a quadric decimator cannot collapse across them, so they clamp the
    triangle floor. At battleroom viewing distance these sub-cm parts are invisible;
    culling them lets the decimator actually reach its budget on the parts that matter.
    Uses union-find over shared (welded) vertex indices to find components."""
    if not len(faces) or min_diag <= 0:
        return verts, faces
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(verts)
    # Edges from triangle sides; symmetric adjacency -> connected components.
    e0 = faces[:, [0, 1, 2]].reshape(-1)
    e1 = faces[:, [1, 2, 0]].reshape(-1)
    data = np.ones(len(e0), dtype=np.int8)
    adj = coo_matrix((data, (e0, e1)), shape=(n, n))
    ncomp, labels = connected_components(adj, directed=False)
    # Per-component bbox diagonal (vectorized via min/max reduction over labels).
    lo = np.full((ncomp, 3), np.inf)
    hi = np.full((ncomp, 3), -np.inf)
    np.minimum.at(lo, labels, verts)
    np.maximum.at(hi, labels, verts)
    diag = np.linalg.norm(hi - lo, axis=1)
    keep_comp = diag >= min_diag
    if not keep_comp.any():
        return verts, faces  # never cull everything
    keep_vert = keep_comp[labels]
    # Keep faces whose vertices survive; reindex.
    face_keep = keep_vert[faces].all(axis=1)
    kept_faces = faces[face_keep]
    if not len(kept_faces):
        return verts, faces  # never cull everything
    used = np.unique(kept_faces)
    remap = np.full(n, -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return verts[used], remap[kept_faces]


def _decimate(
    verts: np.ndarray, faces: np.ndarray, target_tris: int
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce to ~target_tris triangles with fast_simplification (quadric collapse)."""
    import fast_simplification as fs

    if len(faces) <= target_tris:
        return verts, faces
    target_reduction = 1.0 - (target_tris / len(faces))
    out_v, out_f = fs.simplify(
        verts.astype(np.float32), faces.astype(np.int64), target_reduction
    )
    return out_v.astype(np.float64), out_f.astype(np.int64)


def _budget_for(asset: str, key: str) -> int:
    if asset == "robot":
        return ROBOT_BUDGETS.get(key, FIELD_DEFAULT_BUDGET)
    return FIELD_BUDGETS.get(key, FIELD_DEFAULT_BUDGET)


def _cache_key(source_sha: str, key: str, budget: int) -> str:
    h = hashlib.sha1(f"{_CACHE_SCHEMA}:{source_sha}:{key}:{budget}".encode())
    return h.hexdigest()[:16]


# A part reduced below this many triangles stops reading as a shape at all, so a group's
# budget is shared out with this as the floor rather than strictly by triangle share —
# otherwise one huge part starves every small one to nothing.
_MIN_PART_TRIS = 400


def _allocate(src_counts: list[int], budget: int) -> list[int]:
    """Share ``budget`` across parts by source triangle count, floored at _MIN_PART_TRIS.

    Parts already under the floor keep every triangle. The remainder is distributed
    proportionally, so a large flat panel absorbs the reduction rather than the small
    detailed parts that carry the robot's readable shape.
    """
    total = sum(src_counts)
    if total <= budget:
        return list(src_counts)
    floors = [min(n, _MIN_PART_TRIS) for n in src_counts]
    spare = max(0, budget - sum(floors))
    over = [max(0, n - f) for n, f in zip(src_counts, floors, strict=True)]
    over_total = sum(over)
    if over_total == 0:
        return floors
    return [f + int(spare * o / over_total) for f, o in zip(floors, over, strict=True)]


def group_vertices(group: MeshGroup) -> np.ndarray:
    """Every vertex of a prepared group, across its per-material parts.

    Callers that reason about a group's placement or footprint (collider alignment, tag
    face planes) want the whole group, not one color slice of it.
    """
    parts = [_read_obj(p.obj_path)[0] for p in group.parts]
    parts = [v for v in parts if len(v)]
    return np.concatenate(parts) if parts else np.zeros((0, 3))


def prepare_asset(
    asset: str,
    build_dir: Path = DEFAULT_BUILD_DIR,
    *,
    force: bool = False,
) -> LoadedAssets:
    """Weld + budget-decimate every group of ``asset`` ("robot"/"field"); cache results.

    Idempotent: a group whose cache file exists and matches (source sha, budget,
    schema) is reused untouched. Returns the prepared groups and reduction stats.
    """
    asset_dir = Path(build_dir) / asset
    manifest = json.loads((asset_dir / "manifest.json").read_text())
    source_sha = manifest["source"]["sha1"]
    cache_dir = asset_dir / "decimated"
    cache_dir.mkdir(parents=True, exist_ok=True)

    load_manifest_path = cache_dir / "load_manifest.json"
    prior: dict = {}
    if load_manifest_path.exists() and not force:
        try:
            prior = json.loads(load_manifest_path.read_text())
        except (OSError, json.JSONDecodeError):
            prior = {}

    groups: dict[str, MeshGroup] = {}
    src_total = 0
    out_total = 0
    load_records: dict[str, dict] = {}

    for key, grp in sorted(manifest["groups"].items()):
        budget = _budget_for(asset, key)
        ck = _cache_key(source_sha, key, budget)
        src_parts = grp["parts"]
        out_paths = [cache_dir / f"{key}__p{i:02d}.obj" for i in range(len(src_parts))]
        rec = prior.get("groups", {}).get(key)
        cached_ok = (
            rec is not None
            and rec.get("cache_key") == ck
            and len(rec.get("parts", [])) == len(src_parts)
            and all(p.exists() and p.stat().st_size > 0 for p in out_paths)
        )
        if cached_ok:
            part_stats = [(p["src_triangles"], p["triangles"], p["vertices"]) for p in rec["parts"]]
        else:
            cull_diag = (
                ROBOT_CULL_DIAG.get(key, 0.0)
                if asset == "robot"
                else FIELD_CULL_DIAG.get(key, 0.0)
            )
            prepared = []
            for sp in src_parts:
                verts, faces = _read_obj(asset_dir / sp["file"])
                part_src = len(faces)
                verts, faces = _weld(verts, faces)
                if cull_diag > 0:
                    verts, faces = _cull_tiny_components(verts, faces, cull_diag)
                prepared.append((part_src, verts, faces))
            targets = _allocate([len(f) for _, _, f in prepared], budget)
            part_stats = []
            for out_path, (part_src, verts, faces), target in zip(
                out_paths, prepared, targets, strict=True
            ):
                if len(faces) > target and part_src >= _MIN_DECIMATE_TRIS:
                    verts, faces = _decimate(verts, faces, target)
                _write_obj(out_path, out_path.stem, verts, faces)
                part_stats.append((part_src, len(faces), len(verts)))

        parts = tuple(
            MeshPart(
                index=i,
                obj_path=out_paths[i],
                rgba=tuple(float(c) for c in src_parts[i]["rgba"]),  # type: ignore[arg-type]
                src_triangles=s,
                triangles=t,
                vertices=v,
            )
            for i, (s, t, v) in enumerate(part_stats)
        )
        src_tris = sum(p.src_triangles for p in parts)
        triangles = sum(p.triangles for p in parts)
        vertices = sum(p.vertices for p in parts)

        src_total += src_tris
        out_total += triangles
        meta = {k: v for k, v in grp.items() if k not in ("parts", "nodes")}
        groups[key] = MeshGroup(
            key=key,
            parts=parts,
            src_triangles=src_tris,
            triangles=triangles,
            vertices=vertices,
            frame=grp.get("frame", ""),
            meta=meta,
        )
        load_records[key] = {
            "cache_key": ck,
            "budget": budget,
            "src_triangles": src_tris,
            "triangles": triangles,
            "vertices": vertices,
            "parts": [
                {
                    "src_triangles": p.src_triangles,
                    "triangles": p.triangles,
                    "vertices": p.vertices,
                    "rgba": list(p.rgba),
                }
                for p in parts
            ],
        }

    (cache_dir / "load_manifest.json").write_text(
        json.dumps(
            {
                "schema": _CACHE_SCHEMA,
                "asset": asset,
                "source_sha1": source_sha,
                "src_triangles": src_total,
                "out_triangles": out_total,
                "groups": load_records,
            },
            sort_keys=True,
            indent=2,
        )
        + "\n"
    )
    return LoadedAssets(
        asset=asset, groups=groups, src_triangles=src_total, out_triangles=out_total
    )
