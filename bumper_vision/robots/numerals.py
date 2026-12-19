"""Team number glyphs as flat meshes, cut finely enough to drape over a padded bumper."""

import functools
import os

import bmesh
import bpy
import numpy as np

FONT_DIRS = ("/System/Library/Fonts/Supplemental", os.path.expanduser("~/bumper-vision/fonts"))
CUT = 0.0065

# Varsity-style strokes on a 6 x 10 grid. A closed stroke repeats its first point.
_C = 1.6
_BLOCK = {
    "0": [[(_C, 0), (6 - _C, 0), (6, _C), (6, 10 - _C), (6 - _C, 10), (_C, 10), (0, 10 - _C), (0, _C), (_C, 0)]],
    "1": [[(1.2, 7.8), (3.2, 10), (3.2, 0)], [(1.0, 0), (5.4, 0)]],
    "2": [[(0, 7.6), (0, 10 - _C), (_C, 10), (6 - _C, 10), (6, 10 - _C), (6, 6.4), (0, 1.6), (0, 0), (6, 0)]],
    "3": [
        [(0, 8), (0, 10 - _C), (_C, 10), (6 - _C, 10), (6, 10 - _C), (6, 6.2), (4.8, 5.1), (2, 5.1)],
        [(4.8, 5.1), (6, 4), (6, _C), (6 - _C, 0), (_C, 0), (0, _C), (0, 2)],
    ],
    "4": [[(4.4, 0), (4.4, 10), (3.6, 10), (0, 3.4), (0, 2.4), (6.2, 2.4)]],
    "5": [[(5.8, 10), (0, 10), (0, 5.6), (4.4, 6.1), (6, 4.6), (6, _C), (6 - _C, 0), (_C, 0), (0, _C), (0, 2)]],
    "6": [
        [(6, 8), (6, 10 - _C), (6 - _C, 10), (_C, 10), (0, 10 - _C), (0, _C), (_C, 0), (6 - _C, 0), (6, _C)]
        + [(6, 4.2), (6 - _C, 5.8), (0, 5.8)]
    ],
    "7": [[(0, 8.4), (0, 10), (6, 10), (6, 8.8), (2.4, 0)]],
    "8": [
        [(_C, 0), (6 - _C, 0), (6, _C), (6, 3.9), (4.9, 5.1), (1.1, 5.1), (0, 3.9), (0, _C), (_C, 0)],
        [(1.1, 5.1), (0, 6.3), (0, 10 - _C), (_C, 10), (6 - _C, 10), (6, 10 - _C), (6, 6.3), (4.9, 5.1)],
    ],
    "9": [
        [(0, 2), (0, _C), (_C, 0), (6 - _C, 0), (6, _C), (6, 10 - _C), (6 - _C, 10), (_C, 10), (0, 10 - _C)]
        + [(0, 5.8), (_C, 4.2), (6, 4.2)]
    ],
}


def _stroke(points, half):
    p = np.array(points, float)
    closed = np.allclose(p[0], p[-1])
    seg = np.diff(p, axis=0)
    seg /= np.linalg.norm(seg, axis=1)[:, None]
    normals = np.stack((-seg[:, 1], seg[:, 0]), 1)
    left = []
    for i in range(len(p)):
        a = normals[i - 1] if i > 0 else (normals[-1] if closed else normals[0])
        b = normals[i] if i < len(normals) else (normals[0] if closed else normals[-1])
        mitre = a + b
        left.append(mitre / max(0.35, mitre @ a) * half)
    left = np.array(left)
    if not closed:
        p = p.copy()
        p[0] -= seg[0] * half
        p[-1] += seg[-1] * half
    n = len(p)
    return np.concatenate((p + left, p - left)), [(i + n, i + 1 + n, i + 1, i) for i in range(n - 1)]


def _block_text(text, spacing):
    verts, faces, x = [], [], 0.0
    for char in text:
        for points in _BLOCK[char]:
            v, f = _stroke(points, 0.95)
            base = sum(map(len, verts))
            verts.append(v + (x, 0))
            faces += [tuple(base + k for k in face) for face in f]
        x += 9.6 * spacing - (1.5 if char == "1" else 0)
    return np.concatenate(verts), faces


def font_path(name):
    for folder in FONT_DIRS:
        path = os.path.join(folder, name + ".ttf")
        if os.path.exists(path):
            return path
    return None


@functools.cache
def word_mesh(text, height):
    """(verts, faces, width) of letters in Blender's own font, coarse because they stay flat."""
    verts, faces = _font_text(text, None, 1.0, 2)
    low, high = verts.min(0), verts.max(0)
    scale = height / (high[1] - low[1])
    return (verts - (low + high) / 2) * scale, faces, (high[0] - low[0]) * scale


def _font_text(text, path, spacing, resolution=4):
    curve = bpy.data.curves.new("number", "FONT")
    curve.body = text
    if path:
        curve.font = bpy.data.fonts.load(path, check_existing=True)
    curve.space_character = spacing
    curve.resolution_u = resolution
    obj = bpy.data.objects.new("number", curve)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    verts = np.array([v.co[:2] for v in mesh.vertices])
    faces = [tuple(p.vertices) for p in mesh.polygons]
    bpy.data.objects.remove(obj)
    bpy.data.curves.remove(curve)
    return verts, faces


def number_mesh(text, font, height, stretch, spacing):
    """(verts, faces, width) in metres, centred on the origin, x to the reader's right."""
    path = None if font == "block" else font_path(font)
    if path:
        verts, faces = _font_text(text, path, spacing)
    else:
        verts, faces = _block_text(text, spacing)
        stretch *= 0.95
    low, high = verts.min(0), verts.max(0)
    scale = height / (high[1] - low[1])
    verts = (verts - (low + high) / 2) * (scale * stretch, scale)
    width = (high[0] - low[0]) * scale * stretch

    bm = bmesh.new()
    made = [bm.verts.new((x, y, 0)) for x, y in verts]
    for face in faces:
        try:
            bm.faces.new([made[i] for i in face])
        except ValueError:
            pass
    for axis, extent in ((0, width), (1, height)):
        for c in np.arange(-extent / 2 + CUT, extent / 2, CUT):
            normal = [0, 0, 0]
            normal[axis] = 1
            co = [0, 0, 0]
            co[axis] = c
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=co, plane_no=normal)
    bm.normal_update()
    for face in bm.faces:
        if face.normal.z < 0:
            face.normal_flip()
    bm.verts.index_update()
    out = np.array([v.co[:2] for v in bm.verts])
    out_faces = [tuple(v.index for v in face.verts) for face in bm.faces]
    bm.free()
    return out, out_faces, width
