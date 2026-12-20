"""Fabric-over-foam bumpers, built as padded grids swept around the frame perimeter.

The surface is an analytic function of (u, t): metres along the outer edge, counter-clockwise from
the middle of the front side, and metres around the cross-section. The cover mesh samples it on a
grid; numbers and tape patches are draped on that same grid, so they never sink into the cloth.
"""

import bpy
import numpy as np

import materials
import numerals

SIDES = (((1, 0), (0, 1)), ((0, 1), (-1, 0)), ((-1, 0), (0, -1)), ((0, -1), (1, 0)))
SIDE_NAMES = ("front", "left", "back", "right")
END_CAP = 0.014
INNER_RADIUS = 0.004
WRAP = 0.03


class Surface:
    def __init__(self, spec, rng):
        b = spec["bumper"]
        self.b = b
        self.depth = b["depth"]
        self.half = [spec["length"] / 2, spec["width"] / 2]
        self.radius = b["corner_radius"]
        self.straight = [self.half[1 - k % 2] + self.depth - self.radius for k in range(4)]
        self.arc = self.radius * np.pi / 2
        self.middles, self.corners = [], []
        u = -self.straight[0]
        for k in range(4):
            self.middles.append(u + self.straight[k])
            self.corners.append(u + 2 * self.straight[k] + self.arc / 2)
            u += 2 * self.straight[k] + self.arc
        self.length = u + self.straight[0]
        self._profile(rng)
        self._relief(rng)

    def _profile(self, rng):
        b, d, r = self.b, self.depth, self.b["edge_radius"]
        z0, z1 = b["bottom"], b["top"]
        sag = rng.uniform(0.0, 0.004)
        bulge = rng.uniform(0.0, 0.003)
        a = np.linspace(0, np.pi / 2, 12)
        face = np.linspace(0, 1, 24)[1:-1]
        points = [(-0.002, z0 + WRAP), (-0.002, z0 + 0.003), (0.002, z0)]
        points += [(x, z0 - sag * np.sin(np.pi * x / d)) for x in np.linspace(0.01, d - r, 8)[:-1]]
        points += [(d - r + r * np.sin(t), z0 + r - r * np.cos(t)) for t in a]
        points += [(d + bulge * np.sin(np.pi * f), z0 + r + (z1 - z0 - 2 * r) * f) for f in face]
        points += [(d - r + r * np.cos(t), z1 - r + r * np.sin(t)) for t in a]
        points += [(x, z1 + bulge * np.sin(np.pi * x / d)) for x in np.linspace(d - r, 0.01, 8)[1:]]
        points += [(0.002, z1), (-0.002, z1 - 0.003), (-0.002, z1 - WRAP), (-0.002, z0 + WRAP)]
        self.points = np.array(points)
        self.arclen = np.concatenate(([0], np.cumsum(np.linalg.norm(np.diff(self.points, axis=0), axis=1))))
        self.perimeter = self.arclen[-1]
        self.t_board = self.arclen[-2]
        self.t_face = float(np.interp((z0 + z1) / 2, *self._face_curve()))
        self.t_top = self.arclen[np.argmax(self.points[:, 1] > z1 - r * 0.02)]

    def _face_curve(self):
        outer = self.points[:, 0] > self.depth - self.b["edge_radius"] * 0.3
        return self.points[outer, 1], self.arclen[outer]

    def _relief(self, rng):
        n = 26
        angle = rng.uniform(0, np.pi, n)
        frequency = 2 * np.pi / rng.uniform(0.09, 0.5, n)
        self.waves = np.stack((np.cos(angle) * frequency, np.sin(angle) * frequency, rng.uniform(0, 6.28, n)))
        self.dents = [
            (rng.uniform(0, self.length), rng.uniform(-0.03, 0.04), rng.uniform(0.025, 0.07), rng.uniform(0.002, 0.006))
            for _ in range(self.b["dents"])
        ]
        self.flaps = [(rng.choice((-1, 1)), rng.uniform(0.03, 0.09), rng.uniform(0.001, 0.0035)) for _ in range(4)]
        self.seams = []
        self.grids = []

    def wrap(self, du):
        return (du + self.length / 2) % self.length - self.length / 2

    def corner_distance(self, u):
        return np.min([np.abs(self.wrap(u - c)) for c in self.corners], axis=0)

    def crease(self, u, t):
        out = np.zeros(np.broadcast(u, t).shape)
        for s in self.seams:
            out = np.maximum(out, np.exp(-((self.wrap(u - s) / 0.0022) ** 2)))
        on_top = t > self.t_top
        for c in self.corners:
            out = np.maximum(out, 0.6 * on_top * np.exp(-((self.wrap(u - c) / 0.003) ** 2)))
        return out

    def relief(self, u, t):
        kx, ky, phase = self.waves
        out = np.zeros(np.broadcast(u, t).shape)
        for a, b, c in zip(kx, ky, phase):
            out += np.sin(a * u + b * t + c)
        out *= self.b["lumps"] / np.sqrt(len(kx) / 2)
        out -= self.b["noodle_groove"] * np.exp(-(((t - self.t_face) / 0.008) ** 2))
        for centre, dt, size, deep in self.dents:
            out -= deep * np.exp(-((self.wrap(u - centre) / (size * 1.5)) ** 2) - ((t - self.t_face - dt) / size) ** 2)
        for c, (side, reach, thick) in zip(self.corners, self.flaps):
            x = self.wrap(u - c) * side
            edge = reach * np.clip((self.t_top - t) / 0.1, 0, 1)
            out += thick * (x > edge) * np.exp(-np.maximum(0, x - edge) / 0.05)
        for s in self.seams:
            out -= 0.005 * np.exp(-((self.wrap(u - s) / 0.006) ** 2))
        out -= 0.004 * (t > self.t_top) * np.exp(-((self.corner_distance(u) / 0.006) ** 2))
        inner = np.clip(np.minimum(t, self.t_board - t) / 0.02, 0, 1)
        return out * inner

    def place(self, u, d, z):
        """Map outer-edge arc length, depth out from the frame and height to xyz."""
        out = np.zeros((*u.shape, 3))
        out[..., 2] = z
        r = INNER_RADIUS + (self.radius - INNER_RADIUS) * np.clip(d / self.depth, 0, 1)
        for k, (normal, tangent) in enumerate(SIDES):
            along, across = self.half[1 - k % 2], self.half[k % 2]
            s = self.straight[k]
            x = self.wrap(u - self.middles[k])
            local = along + d - r
            hold = along - 0.10
            size = np.abs(x)
            eased = np.where(size <= hold, size, hold + (size - hold) * (local - hold) / (s - hold))
            p = np.sign(x) * np.minimum(eased, local)
            q = across + d
            here = size <= s + 1e-9
            for axis in (0, 1):
                out[..., axis] = np.where(here, tangent[axis] * p + normal[axis] * q, out[..., axis])
            angle = (x - s) / self.radius
            turn = (x > s) & (x < s + self.arc)
            for axis in (0, 1):
                arc = tangent[axis] * (local + r * np.sin(angle)) + normal[axis] * (across + d - r + r * np.cos(angle))
                out[..., axis] = np.where(turn, arc, out[..., axis])
        return out

    def smooth(self, u, t, ends=None):
        d = np.interp(t, self.arclen, self.points[:, 0])
        z = np.interp(t, self.arclen, self.points[:, 1])
        if ends:
            e = np.clip(np.minimum(u - ends[0], ends[1] - u) / END_CAP, 0, 1)
            shrink = 0.84 + 0.16 * np.sqrt(np.clip(1 - (1 - e) ** 2, 0, 1))
            middle = (self.b["bottom"] + self.b["top"]) / 2
            d = np.where(d > 0, d * (0.5 + 0.5 * shrink), d)
            z = middle + (z - middle) * shrink
        return self.place(u, d, z)

    def __call__(self, u, t, ends=None):
        u, t = np.broadcast_arrays(np.asarray(u, float), np.asarray(t, float))
        eps = 5e-4
        p = self.smooth(u, t, ends)
        du = self.smooth(u + eps, t) - self.smooth(u - eps, t)
        dt = self.smooth(u, np.minimum(t + eps, self.perimeter)) - self.smooth(u, np.maximum(t - eps, 0))
        normal = np.cross(du, dt)
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-12
        return p + normal * self.relief(u, t)[..., None]

    def drape(self, u, t, lift):
        """Points `lift` above the cover mesh (not the exact surface, which it only approximates)."""
        for us, ts, grid in self.grids:
            shifted = us[0] + (u - us[0]) % self.length
            if shifted.max() <= us[-1]:
                break
        else:
            raise ValueError("decal crosses the end of a bumper piece")
        i = np.clip(np.searchsorted(us, shifted) - 1, 0, len(us) - 2)
        j = np.clip(np.searchsorted(ts, t) - 1, 0, len(ts) - 2)
        a = ((shifted - us[i]) / (us[i + 1] - us[i]))[:, None]
        b = ((t - ts[j]) / (ts[j + 1] - ts[j]))[:, None]
        low = grid[i, j] * (1 - a) + grid[i + 1, j] * a
        high = grid[i, j + 1] * (1 - a) + grid[i + 1, j + 1] * a
        normal = np.cross(grid[i + 1, j] - grid[i, j], grid[i, j + 1] - grid[i, j])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        return low * (1 - b) + high * b + normal * lift


def segments(surface, spec, rng):
    """Cloth pieces as (start, end) along u, and seams where pieces butt together."""
    b, L, m = spec["bumper"], surface.length, surface.middles
    layout = b["layout"]
    if layout == "continuous":
        surface.seams = [m[2] + rng.uniform(-0.15, 0.15)]
        return [(0.0, L)]
    if layout == "four_piece":
        near = [c + rng.choice((-1, 1)) * rng.uniform(0.075, 0.1) for c in surface.corners]
        surface.seams = near
        return [(0.0, L)]
    if layout == "two_halves":
        along = rng.random() < 0.5
        cuts = [m[0], m[2]] if along else [m[1], m[3]]
        cuts = [c + rng.uniform(-0.06, 0.06) for c in cuts]
        g = b["gap"] / 2
        return [(cuts[0] + g, cuts[1] - g), (cuts[1] + g, cuts[0] + L - g)]
    g = b["front_gap"] / 2
    return [(m[0] + g, m[0] + L - g)]


def _samples(surface, start, end, closed):
    marks = [np.arange(start, end, 0.011)]
    for c in surface.corners:
        marks.append(c + np.linspace(-0.11, 0.11, 49))
    for s in surface.seams:
        marks.append(s + np.linspace(-0.015, 0.015, 13))
    if not closed:
        ramp = END_CAP * np.linspace(0, 1, 8) ** 2
        marks += [start + ramp, end - ramp]
    u = np.concatenate([x + k * surface.length for x in marks for k in (-1, 0, 1)])
    u = np.unique(np.round(u[(u >= start) & (u <= end)], 5))
    u = u[np.concatenate(([True], np.diff(u) > 0.0015))]
    if closed:
        return u[u < end - 0.0015]
    u[0], u[-1] = start, end
    return u


def _cover_mesh(surface, pieces, closed):
    t_fine = np.unique(np.concatenate((np.linspace(0, surface.t_board, 60), [surface.perimeter])))[:-1]
    n = len(t_fine)
    verts, faces, uvs, slots, attrs, base = [], [], [], [], {"corner": [], "crease": [], "height": []}, 0
    z0, z1 = surface.b["bottom"], surface.b["top"]
    for start, end in pieces:
        u = _samples(surface, start, end, closed)
        m = len(u)
        uu, tt = np.meshgrid(u, t_fine, indexing="ij")
        grid = surface(uu, tt, None if closed else (start, end))
        verts.append(grid.reshape(-1, 3))
        if closed:
            surface.grids.append((np.append(u, u[0] + surface.length), t_fine, np.concatenate((grid, grid[:1]))))
        else:
            surface.grids.append((u, t_fine, grid))
        attrs["corner"].append(np.exp(-((surface.corner_distance(uu) / 0.09) ** 2)).ravel())
        attrs["crease"].append(surface.crease(uu, tt).ravel())
        attrs["height"].append(((grid[..., 2] - z0) / (z1 - z0)).ravel())
        for i in range(m if closed else m - 1):
            i1 = (i + 1) % m
            ua, ub = u[i], u[i1] if i1 else u[0] + surface.length
            for j in range(n):
                j1 = (j + 1) % n
                ta, tb = t_fine[j], t_fine[j1] if j1 else surface.perimeter
                faces.append([base + i * n + j, base + i1 * n + j, base + i1 * n + j1, base + i * n + j1])
                uvs += [(ua, ta), (ub, ta), (ub, tb), (ua, tb)]
                slots.append(1 if j1 == 0 else 0)
        if not closed:
            for i, flip in ((0, True), (m - 1, False)):
                ring = [base + i * n + j for j in range(n)]
                faces.append(ring[::-1] if flip else ring)
                loop = [(u[i] + grid[i, j, 2], surface.t_face + grid[i, j, 1] % 0.1) for j in range(n)]
                uvs += loop[::-1] if flip else loop
                slots.append(0)
        base += m * n
    return np.concatenate(verts), faces, uvs, slots, {k: np.concatenate(v) for k, v in attrs.items()}


def _drape(surface, flat, u0, t0, lift):
    u, t = u0 + flat[:, 0], t0 + flat[:, 1]
    return surface.drape(u, t, lift), np.stack((u, t), 1)


def _make_object(name, verts, faces, loop_uv, mats, slots, attrs, collection, parent):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], faces)
    mesh.uv_layers.new(name="UVMap").uv.foreach_set("vector", np.asarray(loop_uv, "f").ravel())
    mesh.polygons.foreach_set("use_smooth", [len(f) < 5 for f in faces])
    for mat in mats:
        mesh.materials.append(mat)
    if slots is not None:
        mesh.polygons.foreach_set("material_index", slots)
    for key, values in attrs.items():
        mesh.attributes.new(key, "FLOAT", "POINT").data.foreach_set("value", np.asarray(values, "f"))
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj.parent = parent
    return obj


def _number_slots(surface, pieces, closed):
    """Uninterrupted straight runs per side, as (start, end) along u."""
    if closed:
        pieces = [(-surface.length, 2 * surface.length)]
    slots = []
    for k in range(4):
        low = surface.middles[k] - surface.straight[k]
        high = surface.middles[k] + surface.straight[k]
        runs = []
        for start, end in pieces:
            for shift in (-surface.length, 0, surface.length):
                a, b = max(low, start + shift + END_CAP), min(high, end + shift - END_CAP)
                if b - a > 0.08:
                    runs.append((a, b))
        for s in surface.seams:
            for shift in (-surface.length, 0, surface.length):
                runs = [
                    part
                    for a, b in runs
                    for part in (((a, s + shift - 0.008), (s + shift + 0.008, b)) if a < s + shift < b else ((a, b),))
                ]
        slots.append([r for r in runs if r[1] - r[0] > 0.08])
    return slots


def _layout_numbers(surface, pieces, closed, spec, rng):
    """Yield (text, centre u, side, flat verts, faces) for each number or half number."""
    number = spec["number"]
    room = 0.008 if number.get("edge", "plain") == "plain" else 0.008 + 2 * number["edge_width"]
    height = min(number["height"], surface.b["top"] - surface.b["bottom"] - room)
    cache = {}

    def glyphs(text, stretch):
        key = (text, round(stretch, 2))
        if key not in cache:
            cache[key] = numerals.number_mesh(text, number["font"], height, stretch, number["spacing"])
        return cache[key]

    def fit(text, room):
        stretch = number["stretch"]
        width = glyphs(text, stretch)[2]
        if width > room:
            stretch *= room / width * 0.98
        return glyphs(text, stretch) if stretch > 0.55 else None

    skip = {0: None, 1: int(rng.integers(4))}[number["sides"] == 3]
    for k, runs in enumerate(_number_slots(surface, pieces, closed)):
        if k == skip or not runs:
            continue
        text = number["text"]
        runs = sorted(runs)
        if len(runs) == 2 and len(text) > 1 and max(b - a for a, b in runs) < 0.36:
            half = len(text) // 2
            parts = [(text[:half], runs[0]), (text[half:], runs[1])]
        else:
            parts = [(text, max(runs, key=lambda r: r[1] - r[0]))]
        for part, (a, b) in parts:
            made = fit(part, b - a - 0.02)
            if made is None:
                continue
            verts, faces, width = made
            slack = (b - a - width) / 2 - 0.01
            place = {"centre": rng.uniform(-0.15, 0.15), "left": -0.85, "right": 0.85}[number["align"]]
            yield part, (a + b) / 2 + slack * place, k, verts, faces


def _inks(tag, spec, offset):
    """Materials of the digits and of the outline around them, which is None for plain ones."""
    b, number = spec["bumper"], spec["number"]

    def ink(part, tint=None):
        return materials.numeral(f"{tag}_{part}", number["white"], number["peel"], b["wear"], b["wrinkle"], offset, tint)

    style = number.get("edge", "plain")
    if style == "plain":
        return ink("ink"), None
    if style == "black_edge":
        return ink("ink"), ink("edge", (0.012, 0.012, 0.013))
    dark = (0.012, 0.012, 0.013) if style == "white_edge_black" else tuple(c * 0.6 for c in materials.linear(b["shade"]))
    return ink("ink", dark), ink("edge")


def build_bumpers(spec, rng, robot_id, collection, parent):
    surface = Surface(spec, rng)
    pieces = segments(surface, spec, rng)
    closed = len(pieces) == 1 and np.isclose(pieces[0][1] - pieces[0][0], surface.length)
    b, number = spec["bumper"], spec["number"]
    tag = f"robot{robot_id:02d}"
    offset = tuple(float(x) for x in rng.uniform(0, 50, 3))
    cover = materials.fabric(f"{tag}_cloth", b["shade"], b["cloth"], b["wear"], b["wrinkle"], offset)
    board = materials.simple(f"{tag}_board", (0.62, 0.47, 0.30), 0.85, variation=0.3)

    verts, faces, uvs, slots, attrs = _cover_mesh(surface, pieces, closed)
    objects = [_make_object(f"{tag}_bumper", verts, faces, uvs, (cover, board), slots, attrs, collection, parent)]

    ink, edge = _inks(tag, spec, offset)
    sides = []
    for text, centre, k, flat, flat_faces in _layout_numbers(surface, pieces, closed, spec, rng):
        c, s = np.cos(number["tilt"]), np.sin(number["tilt"])
        turned = flat @ np.array(((c, s), (-s, c)))
        draped, uv = _drape(surface, turned, centre, surface.t_face + number["drop"], 0.0018)
        loop_uv = [uv[i] for f in flat_faces for i in f]
        corner = np.exp(-((surface.corner_distance(uv[:, 0]) / 0.09) ** 2))
        name = f"{tag}_bumper_number_{SIDE_NAMES[k]}_{len(sides)}"
        objects.append(
            _make_object(name, draped, flat_faces, loop_uv, (ink,), None, {"corner": corner}, collection, parent)
        )
        if edge:
            turns = np.pi / 4 + np.arange(4) * np.pi / 2
            wider = np.concatenate([turned + 1.3 * number["edge_width"] * np.array((np.cos(a), np.sin(a))) for a in turns])
            rim, uv = _drape(surface, wider, centre, surface.t_face + number["drop"], 0.0011)
            rim_faces = [tuple(i + n * len(turned) for i in f) for n in range(4) for f in flat_faces]
            rim_uv = [uv[i] for f in rim_faces for i in f]
            attrs = {"corner": np.tile(corner, 4)}
            objects.append(_make_object(f"{name}_edge", rim, rim_faces, rim_uv, (edge,), None, attrs, collection, parent))
        sides.append((SIDE_NAMES[k], text))

    for i in range(b["patches"]):
        low, high = pieces[int(rng.integers(len(pieces)))]
        w, h = rng.uniform(0.03, 0.10), rng.uniform(0.04, 0.12)
        centre = rng.uniform(low + END_CAP + w, high - END_CAP - w)
        nu, nt = 13, 36
        gx, gy = np.meshgrid(np.linspace(-w / 2, w / 2, nu), np.linspace(-h / 2, h / 2, nt), indexing="ij")
        flat = np.stack((gx.ravel(), gy.ravel()), 1)
        quads = [
            (a * nt + c, a * nt + nt + c, a * nt + nt + 1 + c, a * nt + 1 + c)
            for a in range(nu - 1)
            for c in range(nt - 1)
        ]
        draped, uv = _drape(surface, flat, centre, surface.t_face + rng.uniform(-0.01, 0.04), 0.0013)
        shade = tuple(float(np.clip(c * rng.uniform(0.75, 1.3), 0, 1)) for c in b["shade"])
        tape = materials.simple(f"{tag}_tape{i}", shade, 0.4)
        loop_uv = [uv[j] for f in quads for j in f]
        objects.append(
            _make_object(f"{tag}_bumper_patch_{i}", draped, quads, loop_uv, (tape,), None, {}, collection, parent)
        )

    for obj in objects:
        obj.pass_index = robot_id
        obj["bumper"] = True
        obj["robot_id"] = robot_id
        obj["alliance"] = spec["alliance"]
        obj["label"] = f"{spec['alliance']}_bumper"
    return objects, {"pieces": len(pieces), "numbers": sides}
