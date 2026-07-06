"""Visual-mesh asset loader for the MuJoCo scene (build step 5 deliverable 1, 6).

Reads the converted OBJ groups + manifests produced by ``pwrdrive.assets.pipeline``
(``assets/build/{robot,field}/``) and prepares them for MJCF ``<asset><mesh>``
inclusion. The raw robot meshes total ~13M triangles (chassis alone ~11.5M) and the
field ~4M; loading them verbatim busts both MJCF compile time and render throughput.

So this module:

  * welds/dedups vertices per group (CAD exports carry massive positional
    duplication — one vertex per face corner), then
  * decimates heavy groups with ``fast_simplification`` to a per-group triangle
    budget chosen to stay crisp at battleroom viewing distance, then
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
# groups already under it are only vertex-welded (no shape change). Budgets are tuned
# for clean silhouettes at the top-down + camera-feed viewing distances: the chassis
# is a dense bolt-soup where 99% of triangles are invisible hardware, so it takes the
# hardest cut; visible articulated mechanisms (turret, intake) keep more detail.
ROBOT_BUDGETS: dict[str, int] = {
    "chassis": 40000,
    "bumper": 810,  # already tiny; keep exact (it is the alliance-colored ring)
    "index_wrist": 10000,
    "turret": 6000,
    "turret_gear": 5000,
    "climber_inner": 8000,
    "climber_outer": 6000,
}
# Field groups: the perimeter + hubs are the triangle hogs. Tape/carpet/depot are
# already trivial and pass through. Budgets keep field structure readable top-down.
FIELD_DEFAULT_BUDGET = 12000
FIELD_BUDGETS: dict[str, int] = {
    "FE-2026-02_Welded_Perimeter_Assy_1": 20000,
    "GE-26300_Hub_1": 18000,
    "GE-26300_Hub_2": 18000,
    # Outposts are thin/tall lattice; a harder cut collapses their fine features (~18 cm
    # boundary drift), so keep more triangles to preserve the silhouette.
    "GE-26000_Outpost_1": 30000,
    "GE-26000_Outpost_2": 30000,
}
# Groups below this triangle count are never decimated (only welded) — reduction of a
# tiny mesh buys nothing and risks visible degradation.
_MIN_DECIMATE_TRIS = 2000

# Small-component cull threshold (bbox diagonal, metres) per group. CAD assemblies are
# thousands of separate watertight sub-parts; a quadric decimator cannot collapse across
# them, so they clamp the triangle floor (chassis stuck at ~1.37M). Culling sub-threshold
# parts (invisible at battleroom distance — bolts, bearings, connectors) lets the decimator
# reach its budget. Only the dense chassis needs it; visible mechanisms keep everything.
ROBOT_CULL_DIAG: dict[str, float] = {
    # Drop chassis sub-parts whose bbox diagonal < 22 cm (fasteners, bearings, electronics,
    # connectors, small brackets) — invisible/negligible at battleroom viewing distance,
    # and they otherwise clamp the decimator floor. This lets the chassis reach ~40k tris
    # (from 11.5M) while keeping the parts a driver reads at a glance (frame rails, drive
    # gearboxes, shooter flywheels, intake, battery, hopper). 6 robots -> ~240k tris.
    "chassis": 0.22,
}
# Field structures are ALSO multi-part CAD (rails + fasteners), clamping the decimator
# floor. Cull their small sub-parts so the big structural surfaces reach the budget. The
# structures are large, so thresholds are bigger than the robot's (10-20 cm hardware).
FIELD_CULL_DIAG: dict[str, float] = {
    "FE-2026-02_Welded_Perimeter_Assy_1": 0.15,
    "GE-26300_Hub_1": 0.15,
    "GE-26300_Hub_2": 0.15,
    "GE-26200_Trench_1": 0.10,
    "GE-26200_Trench_2": 0.10,
    "GE-26100_Bump_1": 0.10,
    "GE-26100_Bump_2": 0.10,
    "GE-26100_Bump_3": 0.10,
    "GE-26100_Bump_4": 0.10,
}

_CACHE_SCHEMA = 4


@dataclass(frozen=True)
class MeshGroup:
    """A prepared visual mesh group ready for MJCF asset inclusion."""

    key: str
    obj_path: Path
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
        out_path = cache_dir / f"{key}.obj"
        rec = prior.get("groups", {}).get(key)
        cached_ok = (
            rec is not None
            and rec.get("cache_key") == ck
            and out_path.exists()
            and out_path.stat().st_size > 0
        )
        if cached_ok:
            triangles = rec["triangles"]
            vertices = rec["vertices"]
            src_tris = rec["src_triangles"]
        else:
            verts, faces = _read_obj(asset_dir / grp["file"])
            src_tris = len(faces)
            verts, faces = _weld(verts, faces)
            cull_diag = (
                ROBOT_CULL_DIAG.get(key, 0.0)
                if asset == "robot"
                else FIELD_CULL_DIAG.get(key, 0.0)
            )
            if cull_diag > 0:
                verts, faces = _cull_tiny_components(verts, faces, cull_diag)
            if len(faces) > budget and src_tris >= _MIN_DECIMATE_TRIS:
                verts, faces = _decimate(verts, faces, budget)
            _write_obj(out_path, key, verts, faces)
            triangles = len(faces)
            vertices = len(verts)

        src_total += src_tris
        out_total += triangles
        meta = {k: v for k, v in grp.items() if k not in ("file", "nodes")}
        groups[key] = MeshGroup(
            key=key,
            obj_path=out_path,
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
