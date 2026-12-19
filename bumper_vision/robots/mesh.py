"""Collects primitives into one mesh object per material, to keep the object count low."""

from contextlib import contextmanager

import bpy
import numpy as np
from mathutils import Matrix, Vector


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def basis(axis, up=(0, 0, 1)):
    """Rows: side, up, axis."""
    w = unit(axis)
    up = np.asarray(up, float)
    if abs(w @ unit(up)) > 0.98:
        up = np.array((1.0, 0, 0))
    u = unit(np.cross(up, w))
    return np.array((u, np.cross(w, u), w))


def curve(points, steps):
    """Catmull-Rom path through points."""
    p = np.asarray(points, float)
    p = np.concatenate(([2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]))
    path = []
    for i in range(1, len(p) - 2):
        a, b, c, d = p[i - 1 : i + 3]
        for t in np.arange(steps) / steps:
            path.append(
                0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3)
            )
    return np.array(path + [p[-2]])


class MeshBuilder:
    def __init__(self):
        self.parts = {}
        self.matrix = Matrix()

    @contextmanager
    def at(self, location=(0, 0, 0), rotation=None):
        saved = self.matrix
        self.matrix = saved @ Matrix.Translation(location) @ (rotation or Matrix())
        try:
            yield self
        finally:
            self.matrix = saved

    def raw(self, key, verts, faces, uvs=None, smooth=False):
        part = self.parts.setdefault(key, {"v": [], "f": [], "uv": [], "s": [], "n": 0})
        m = np.array(self.matrix)
        verts = np.asarray(verts, float) @ m[:3, :3].T + m[:3, 3]
        base = part["n"]
        part["v"].append(verts)
        part["n"] += len(verts)
        for i, face in enumerate(faces):
            part["f"].append([base + k for k in face])
            part["uv"].extend(uvs[i] if uvs else [(0.0, 0.0)] * len(face))
            part["s"].append(smooth if isinstance(smooth, bool) else smooth[i])

    def beam(self, key, p0, p1, w, h=None, up=(0, 0, 1)):
        """Rectangular bar; UVs are (metres along, metres across) so hole patterns keep scale."""
        h = h or w
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        length = np.linalg.norm(p1 - p0)
        if length < 1e-5:
            return
        a, b, _ = basis(p1 - p0, up)
        ring = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
        verts = [p + a * x + b * y for p in (p0, p1) for x, y in ring]
        faces, uvs = [], []
        for i, across in enumerate((w, h, w, h)):
            j = (i + 1) % 4
            faces.append((i, j, j + 4, i + 4))
            uvs.append([(0, -across / 2), (0, across / 2), (length, across / 2), (length, -across / 2)])
        faces += [(3, 2, 1, 0), (4, 5, 6, 7)]
        uvs += [[(0, 1)] * 4] * 2
        self.raw(key, verts, faces, uvs)

    def box(self, key, centre, size):
        c, s = np.asarray(centre, float), np.asarray(size, float)
        off = np.array((s[0] / 2, 0, 0))
        self.beam(key, c - off, c + off, s[1], s[2])

    def cylinder(self, key, p0, p1, r, n=16, r1=None):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        r1 = r if r1 is None else r1
        a, b, _ = basis(p1 - p0)
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        circle = np.outer(np.cos(t), a) + np.outer(np.sin(t), b)
        verts = np.concatenate((p0 + circle * r, p1 + circle * r1))
        sides = [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)]
        caps = [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))]
        self.raw(key, verts, sides + caps, smooth=[True] * n + [False] * 2)

    def plate(self, key, outline, origin, xaxis, yaxis, thickness):
        """Extruded 2D polygon, centred on the plane through origin."""
        o, x, y = (np.asarray(v, float) for v in (origin, xaxis, yaxis))
        normal = unit(np.cross(x, y)) * thickness / 2
        flat = np.array([o + x * px + y * py for px, py in outline])
        n = len(flat)
        verts = np.concatenate((flat - normal, flat + normal))
        faces = [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)]
        faces += [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))]
        edge, flat_uv = [[(0.0, 1.0)] * 4] * n, [tuple(p) for p in outline]
        self.raw(key, verts, faces, [*edge, flat_uv[::-1], flat_uv])

    def tube(self, key, points, r, n=6, steps=5):
        path = curve(points, steps)
        tangents = np.gradient(path, axis=0)
        angle = np.linspace(0, 2 * np.pi, n, endpoint=False)
        verts = []
        for point, tangent in zip(path, tangents):
            a, b, _ = basis(tangent + 1e-9)
            verts.append(point + r * (np.outer(np.cos(angle), a) + np.outer(np.sin(angle), b)))
        faces = [
            (i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j)
            for i in range(len(path) - 1)
            for j in range(n)
        ]
        self.raw(key, np.concatenate(verts), faces, smooth=True)

    def sphere(self, key, centre, r, n=20):
        rings = n // 2
        verts = [(0, 0, r)]
        for i in range(1, rings):
            for j in range(n):
                th, ph = np.pi * i / rings, 2 * np.pi * j / n
                verts.append((r * np.sin(th) * np.cos(ph), r * np.sin(th) * np.sin(ph), r * np.cos(th)))
        verts.append((0, 0, -r))
        last = len(verts) - 1
        faces = [(0, 1 + j, 1 + (j + 1) % n) for j in range(n)]
        for i in range(rings - 2):
            a, b = 1 + i * n, 1 + (i + 1) * n
            faces += [(a + j, b + j, b + (j + 1) % n, a + (j + 1) % n) for j in range(n)]
        a = 1 + (rings - 2) * n
        faces += [(a + j, last, a + (j + 1) % n) for j in range(n)]
        self.raw(key, np.array(verts) + np.asarray(centre, float), faces, smooth=True)

    def finish(self, name, materials, collection, parent):
        objects = []
        for key, part in self.parts.items():
            mesh = bpy.data.meshes.new(f"{name}_{key}")
            mesh.from_pydata(np.concatenate(part["v"]).tolist(), [], part["f"])
            mesh.uv_layers.new(name="UVMap").uv.foreach_set("vector", np.array(part["uv"], "f").ravel())
            mesh.polygons.foreach_set("use_smooth", part["s"])
            mesh.materials.append(materials[key])
            obj = bpy.data.objects.new(mesh.name, mesh)
            collection.objects.link(obj)
            obj.parent = parent
            objects.append(obj)
        return objects


def rot(axis, angle):
    return Matrix.Rotation(angle, 4, Vector(axis))
