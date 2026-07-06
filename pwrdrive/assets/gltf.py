"""Low-level GLB reading: accessors, Draco decode, dequantization, scene graph.

Why this exists instead of `trimesh.load()`: Robot-Full.glb stores POSITION as
Draco-compressed, KHR_mesh_quantization-normalized int16. trimesh 4.x either
returns all-zero vertices (no Draco decoder registered) or raw un-normalized
shorts (with `dracox` + `extension_draco=True` it decodes Draco but skips the
normalized-integer dequantization step). Both failure modes are silent. This
module decodes Draco with DracoPy and applies the glTF normalized-integer rule
explicitly, which was validated against hand-computed references (see
docs/ground_truth/glb_inventory.md).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import DracoPy
import numpy as np
from pygltflib import GLTF2

# glTF componentType -> (numpy dtype, divisor for normalized=True accessors).
# Divisor per glTF 2.0 spec section on normalized accessor component types.
_COMPONENT_INFO: dict[int, tuple[type, float | None]] = {
    5120: (np.int8, 127.0),
    5121: (np.uint8, 255.0),
    5122: (np.int16, 32767.0),
    5123: (np.uint16, 65535.0),
    5125: (np.uint32, None),
    5126: (np.float32, None),
}

_NUM_COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}

_GL_TRIANGLES = 4


def load_glb(path: str | Path) -> tuple[GLTF2, bytes]:
    """Load a GLB and return (gltf, binary_blob)."""
    gltf = GLTF2().load(str(path))
    blob = gltf.binary_blob()
    if blob is None:
        raise ValueError(f"{path}: no binary blob (external .bin buffers unsupported)")
    return gltf, blob


def read_accessor(gltf: GLTF2, blob: bytes, accessor_index: int) -> np.ndarray:
    """Vectorized read of a non-sparse accessor into an (count, ncomp) array."""
    acc = gltf.accessors[accessor_index]
    if acc.sparse is not None:
        raise NotImplementedError("sparse accessors not supported")
    if acc.bufferView is None:
        raise ValueError(
            "accessor has no bufferView (Draco-only data; use decode_primitive instead)"
        )
    dtype = np.dtype(_COMPONENT_INFO[acc.componentType][0])
    ncomp = _NUM_COMPONENTS[acc.type]
    bv = gltf.bufferViews[acc.bufferView]
    start = (bv.byteOffset or 0) + (acc.byteOffset or 0)
    tight = dtype.itemsize * ncomp
    stride = bv.byteStride or tight
    end = start + stride * (acc.count - 1) + tight
    if end > len(blob):
        raise ValueError("accessor range exceeds buffer")
    if stride == tight:
        out = np.frombuffer(blob, dtype=dtype, count=acc.count * ncomp, offset=start)
        return out.reshape(acc.count, ncomp)
    raw = np.frombuffer(blob, dtype=np.uint8, count=end - start, offset=start)
    rows = np.lib.stride_tricks.as_strided(raw, shape=(acc.count, tight), strides=(stride, 1))
    return rows.copy().view(dtype).reshape(acc.count, ncomp)


def decode_primitive(gltf: GLTF2, blob: bytes, prim) -> tuple[np.ndarray, np.ndarray] | None:
    """Decode one primitive to (positions (n,3) float64, faces (m,3) int64).

    Handles both plain accessors and KHR_draco_mesh_compression, and applies
    normalized-integer dequantization (KHR_mesh_quantization) in both paths.
    Returns None for non-triangle primitives.
    """
    mode = prim.mode if prim.mode is not None else _GL_TRIANGLES
    if mode != _GL_TRIANGLES:
        return None
    pos_acc = gltf.accessors[prim.attributes.POSITION]

    draco = (prim.extensions or {}).get("KHR_draco_mesh_compression")
    if draco is not None:
        bv = gltf.bufferViews[draco["bufferView"]]
        offset = bv.byteOffset or 0
        decoded = DracoPy.decode(blob[offset : offset + bv.byteLength])
        positions = np.asarray(decoded.points, dtype=np.float64)
        faces = np.asarray(decoded.faces, dtype=np.int64).reshape(-1, 3)
    else:
        positions = read_accessor(gltf, blob, prim.attributes.POSITION).astype(np.float64)
        if prim.indices is not None:
            faces = read_accessor(gltf, blob, prim.indices).reshape(-1, 3).astype(np.int64)
        else:
            faces = np.arange(len(positions), dtype=np.int64).reshape(-1, 3)

    if pos_acc.normalized:
        divisor = _COMPONENT_INFO[pos_acc.componentType][1]
        if divisor is not None:
            positions = positions / divisor
    return positions, faces


def local_matrix(node) -> np.ndarray:
    """4x4 local transform of a glTF node (matrix, or TRS composition)."""
    if node.matrix:
        return np.array(node.matrix, dtype=np.float64).reshape(4, 4).T
    t = np.array(node.translation or [0.0, 0.0, 0.0], dtype=np.float64)
    x, y, z, w = node.rotation or [0.0, 0.0, 0.0, 1.0]
    s = np.array(node.scale or [1.0, 1.0, 1.0], dtype=np.float64)
    rot = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    m = np.eye(4)
    m[:3, :3] = rot * s  # scale applied per-column (S then R)
    m[:3, 3] = t
    return m


def children_map(gltf: GLTF2) -> dict[int, list[int]]:
    children: dict[int, list[int]] = defaultdict(list)
    for i, node in enumerate(gltf.nodes):
        for c in node.children or []:
            children[i].append(c)
    return dict(children)


def root_indices(gltf: GLTF2) -> list[int]:
    referenced = {c for node in gltf.nodes for c in (node.children or [])}
    return [i for i in range(len(gltf.nodes)) if i not in referenced]


def world_matrices(gltf: GLTF2) -> dict[int, np.ndarray]:
    """World transform per node index, walking from scene roots."""
    children = children_map(gltf)
    world: dict[int, np.ndarray] = {}

    def recurse(idx: int, parent: np.ndarray) -> None:
        m = parent @ local_matrix(gltf.nodes[idx])
        world[idx] = m
        for c in children.get(idx, []):
            recurse(c, m)

    for r in root_indices(gltf):
        recurse(r, np.eye(4))
    return world


def subtree_indices(children: dict[int, list[int]], root: int) -> list[int]:
    """All node indices in the subtree rooted at `root` (inclusive), in tree order."""
    out: list[int] = []
    stack = [root]
    while stack:
        idx = stack.pop()
        out.append(idx)
        stack.extend(reversed(children.get(idx, [])))
    return out
