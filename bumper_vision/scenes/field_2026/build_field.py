"""Convert the official-CAD 2026 REBUILT field into a light, render-ready field.blend.

    <Blender> -b --factory-startup --python-exit-code 1 -P scenes/field_2026/build_field.py

Frame: WPILib blue origin, as in the 2025 scene. Copies the model from the AdvantageScope cache into
data/field_2026/src/ on the first run and writes data/field_2026/field.blend. See README.md here.
"""

import collections
import json
import math
import re
import shutil
import sys
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scenes")]
import field_materials as M
from field_2026 import layout

CACHE = Path.home() / "Library/Application Support/AdvantageScope/autoAssets/Field3d_2026FRCFieldV2"
SRC = ROOT / "data/field_2026/src"
OUT = ROOT / "data/field_2026/field.blend"

# Fasteners, hook tape under the carpet, the roller counter inside the hub, and clear panels covered by vinyl.
SKIP = re.compile(r"(Hook Tape|Loop Tape|\d+in Long 4in Wide Hook|PEM S|3/16in Rivet|Carpet Seaming|FE-2026-01|GE-26305:|GE-264(0[67]|1)|REV-|am-|Screw)")
# Flat clear sheets, rebuilt as one rectangle each because decimation buckles them.
SHEETS = re.compile(r"FE-000(08|09|10|12|44):")
WHOLE = re.compile(r"(FE-00083|GE-2650[56]|GE-26511|GE-26327|GE-2630[68]|GE-26328|GE-2600[23]|GE-26309|GE-2631[01]:|GE-26329)")


def ancestry(obj):
    names = []
    while obj:
        names.append(re.sub(r"\.\d{3}$", "", obj.name))
        obj = obj.parent
    return names[::-1]


def world_mesh(obj):
    """Vertices in the field frame. The CAD is centred on the field with red at -x, so it turns half a turn."""
    mesh = obj.data
    co = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", co)
    matrix = np.array(obj.matrix_world)
    co = co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
    co = co * np.array([-1, -1, 1]) + np.array([layout.LENGTH / 2, layout.WIDTH / 2, 0])
    mesh.calc_loop_triangles()
    tris = np.empty(len(mesh.loop_triangles) * 3, np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris)
    mat = np.empty(len(mesh.loop_triangles), np.int32)
    mesh.loop_triangles.foreach_get("material_index", mat)
    names = [s.material.name if s.material else "" for s in obj.material_slots] or [""]
    return co.astype(np.float32), tris.reshape(-1, 3), mat, names


def weld(co, tris):
    keys = np.round(co / 2e-5).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    tris = inverse.reshape(-1)[tris]
    keep = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
    return co[first], tris[keep]


def make_object(name, co, tris, material, collection, smooth_deg=35.0):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(co.tolist(), [], tris.tolist())
    mesh.materials.append(material)
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    mesh.set_sharp_from_angle(angle=math.radians(smooth_deg))
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    return obj


def decimate(co, tris, target):
    if len(tris) <= target:
        return co, tris
    mesh = bpy.data.meshes.new("tmp")
    mesh.from_pydata(co.tolist(), [], tris.tolist())
    obj = bpy.data.objects.new("tmp", mesh)
    bpy.context.scene.collection.objects.link(obj)
    mod = obj.modifiers.new("d", "DECIMATE")
    mod.ratio = target / len(tris)
    mod.use_collapse_triangulate = True
    result = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    result.calc_loop_triangles()
    co = np.array([v.co for v in result.vertices], np.float32).reshape(-1, 3)
    tris = np.array([t.vertices for t in result.loop_triangles], np.int32).reshape(-1, 3)
    bpy.data.objects.remove(obj)
    bpy.data.meshes.remove(mesh)
    return co, tris


def budget(part, co, count):
    if WHOLE.match(part):
        return count
    size = float(np.ptp(co, axis=0).max())
    if size < 0.12:
        return min(count, 90)
    if size < 0.5:
        return max(120, int(count * 0.12))
    return max(200, int(count * 0.25))


def sheet(lo, hi):
    """Vertical rectangle through the middle of a box, along its longer horizontal axis."""
    mid = (lo + hi) / 2
    if hi[0] - lo[0] > hi[1] - lo[1]:
        a, b = (lo[0], mid[1]), (hi[0], mid[1])
    else:
        a, b = (mid[0], lo[1]), (mid[0], hi[1])
    co = np.array([(*a, lo[2]), (*b, lo[2]), (*b, hi[2]), (*a, hi[2])], np.float32)
    return co, np.array([(0, 1, 2), (0, 2, 3)], np.int32)


def classify(path, part, source, middle):
    alliance = "blue" if middle[0] < layout.LENGTH / 2 else "red"
    if part.startswith(("FE-00082", "FE-00083")):
        return "white_plastic"
    if part.startswith(("GE-26309", "GE-2631", "Diffuser")) and (source == "mat_23" or part == "Diffuser"):
        return f"hub_light_{alliance}"
    if part.startswith("GE-26511"):
        return "sign_panel" if source == "mat_10" else "black_hdpe"
    if part.startswith("GE-26506"):
        return "black_hdpe"
    if part.startswith("FE-00004-01"):
        return "diamond_plate"
    if part.startswith("GE-26901"):
        return "white_plastic"
    if source in ("mat_1", "mat_3"):
        tone = "red" if source == "mat_1" else "blue"
        if "Gaffer Tape" in part:
            return f"tape_{tone}"
        return f"hdpe_{tone}" if part.startswith(("GE-26101", "GE-2621", "GE-2620")) and "Tube" not in part else f"gloss_{tone}"
    return {
        "mat_2": "tape_white",
        "mat_5": "black",
        "mat_6": "tape_black" if "Gaffer" in part else "tower_floor" if part.startswith("GE-26501") else "black_hdpe",
        "mat_8": "alu",
        "mat_9": "steel",
        "mat_10": "polycarbonate",
        "mat_11": "black",
        "mat_12": "polycarbonate",
        "mat_13": "alu",
        "mat_14": "black",
        "mat_15": "steel",
        "mat_16": "black",
        "mat_17": "black_hdpe",
        "mat_18": "alu",
        "mat_20": "black",
        "mat_21": "alu",
        "mat_22": "alu",
        "mat_24": "polycarbonate",
        "mat_25": "net",
        "mat_26": "polycarbonate",
    }.get(source, "steel")


def glowing(name):
    """Hub diffuser: white plastic that the randomizer lights up."""
    mat, n = M.new(name)
    shader = n.principled(Base_Color=(0.85, 0.86, 0.88), Roughness=0.45, Emission_Color=(1, 1, 1), Emission_Strength=0.0)
    shader.name = "glow"
    n.surface(shader)
    return mat


def build_materials():
    return {
        "alu": M.aluminium(),
        "steel": M.aluminium("steel", (0.45, 0.45, 0.46), 0.3),
        "diamond_plate": M.diamond_plate(),
        "polycarbonate": M.polycarbonate(),
        "net": M.perforated("net", (0.015, 0.015, 0.015), ("Y", "Z"), 0.045, 0.004),
        "black_hdpe": M.solid("black_hdpe", (0.012, 0.012, 0.013), 0.42, variation=0.4),
        "tower_floor": M.solid("tower_floor", (0.010, 0.010, 0.011), 0.2, variation=0.5),
        "black": M.solid("black", (0.01, 0.01, 0.01), 0.5),
        "tag_black": M.solid("tag_black", (0.008, 0.008, 0.008), 0.5),
        "white_plastic": M.solid("white_plastic", (0.78, 0.78, 0.76), 0.4),
        "gloss_red": M.solid("gloss_red", (0.42, 0.006, 0.010), 0.22, coat=0.4),
        "gloss_blue": M.solid("gloss_blue", (0.007, 0.040, 0.32), 0.22, coat=0.4),
        "hdpe_red": M.solid("hdpe_red", (0.60, 0.018, 0.020), 0.28, variation=0.25, coat=0.2),
        "hdpe_blue": M.solid("hdpe_blue", (0.010, 0.135, 0.60), 0.28, variation=0.25, coat=0.2),
        "tape_red": M.solid("tape_red", (0.60, 0.03, 0.035), 0.55, variation=0.3),
        "tape_blue": M.solid("tape_blue", (0.012, 0.10, 0.50), 0.55, variation=0.3),
        "tape_white": M.solid("tape_white", (0.70, 0.70, 0.68), 0.55, variation=0.3),
        "tape_black": M.solid("tape_black", (0.018, 0.018, 0.018), 0.65, variation=0.4),
        "sign_panel": M.solid("sign_panel", (0.065, 0.265, 0.40), 0.38),
        "sign_orange": M.solid("sign_orange", (0.75, 0.16, 0.03), 0.4),
        "sign_yellow": M.solid("sign_yellow", (0.85, 0.60, 0.03), 0.4),
        "fuel": M.solid("fuel", (0.80, 0.56, 0.012), 0.6, variation=0.12),
        "hub_light_red": glowing("hub_light_red"),
        "hub_light_blue": glowing("hub_light_blue"),
        "carpet": M.carpet(),
    }


def signs(static):
    """Teal boards on the hub sides and towers, with a made-up emblem instead of the event logo."""

    def polygon(key, frame, points):
        origin, right, normal, lift = frame
        co = [origin + right * u + np.array([0, 0, v]) + normal * lift for u, v in points]
        fan = [(0, i, i + 1) for i in range(1, len(points) - 1)]
        static[key].append((np.array(co, np.float32), np.array(fan, np.int32)))

    def board(origin, right, normal, width, height):
        origin, right, normal = (np.array(v, float) for v in (origin, right, normal))
        w, h = width / 2, height / 2
        polygon("sign_panel", (origin, right, normal, 0.003), [(-w, -h), (w, -h), (w, h), (-w, h)])
        e, left = height * 0.22, -width * 0.24
        polygon("sign_orange", (origin, right, normal, 0.005), [(left - e, -e * 0.4), (left + e * 0.3, -e), (left + e, e * 0.5), (left - e * 0.3, e)])
        polygon("sign_yellow", (origin, right, normal, 0.006), [(left - e * 0.5, -e * 0.2), (left + e * 0.2, -e * 0.5), (left + e * 0.5, e * 0.3), (left - e * 0.2, e * 0.55)])
        for k, size in enumerate((0.10, 0.065, 0.08, 0.05, 0.09)):
            u = width * (-0.02 + 0.095 * k)
            polygon("black", (origin, right, normal, 0.005), [(u, -height * 0.1), (u + width * size * 0.8, -height * 0.1), (u + width * size * 0.8 + 0.01, height * 0.1), (u + 0.01, height * 0.1)])
        for v in (-h * 0.92, h * 0.92):
            for u in np.arange(-w * 0.93, w * 0.9, 0.06):
                polygon("white_plastic", (origin, right, normal, 0.005), [(u, v - 0.003), (u + 0.035, v - 0.003), (u + 0.035, v + 0.003), (u, v + 0.003)])

    for x, _ in layout.HUBS.values():
        for side in (-1, 1):
            board((x, layout.WIDTH / 2 + side * layout.HUB_FACE, 0.56), (-side, 0, 0), (0, side, 0), 0.92, 0.60)
    for x, inward, y in ((0, 1, layout.TOWERS["blue"][1]), (layout.LENGTH, -1, layout.TOWERS["red"][1])):
        board((x + inward * 0.012, y, 1.45), (0, inward, 0), (inward, 0, 0), 1.08, 0.94)
    # Small print on the white strip above the diamond plate.
    rng = np.random.default_rng(2026)
    for alliance, x, inward in (("blue", 0, 1), ("red", layout.LENGTH, -1)):
        for station in layout.STATIONS[alliance]:
            frame = (np.array((x - inward * 0.004, station, 1.015)), np.array((0.0, inward, 0)), np.array((inward, 0.0, 0)), 0.004)
            for middle in np.arange(-0.75, 0.8, 0.25):
                key = ("black", "black", "sign_orange", "tape_blue", "tape_red")[int(rng.integers(5))]
                u = middle - 0.08
                while u < middle + 0.06:
                    wide, tall = rng.uniform(0.008, 0.022), rng.uniform(0.012, 0.022)
                    polygon(key, frame, [(u, -tall), (u + wide, -tall), (u + wide, tall), (u, tall)])
                    u += wide + 0.006


def tag_patterns(static, vinyls):
    """The CAD has blank vinyl sheets. Print each tag's cells on the side that faces away from its structure."""
    for tag, centres in sorted(vinyls.items()):
        vinyl = np.mean([c for c, _ in centres], 0)
        axis = int(np.argmin(centres[0][1]))
        normal = np.zeros(3)
        hub = min(layout.HUBS.values(), key=lambda h: abs(h[0] - vinyl[0]))
        on_hub_line = abs(hub[0] - vinyl[0]) < 0.8
        outward = vinyl[:2] - hub if on_hub_line else np.array([layout.LENGTH, layout.WIDTH]) / 2 - vinyl[:2]
        normal[axis] = np.sign(outward[axis])
        surface = max((c[axis] + s * e[axis] / 2) * normal[axis] for c, e in centres for s in (-1, 1)) * normal[axis]
        corner = vinyl.copy()
        corner[axis] = surface + 0.0004 * normal[axis]
        right, cell = np.cross((0, 0, 1), normal), layout.TAG_SIDE / 8
        inner = [bool(layout.TAG_CELLS[tag - 1] >> (35 - k) & 1) for k in range(36)]
        for row in range(8):
            for column in range(8):
                edge = row in (0, 7) or column in (0, 7)
                if edge or inner[(row - 1) * 6 + column - 1]:
                    u, v = (column - 4) * cell, (4 - row) * cell
                    quad = [corner + right * a + np.array([0, 0, b]) for a, b in ((u, v - cell), (u + cell, v - cell), (u + cell, v), (u, v))]
                    static["tag_black"].append((np.array(quad, np.float32), np.array([(0, 1, 2), (0, 2, 3)], np.int32)))


def main():
    if not (SRC / "model.glb").exists():
        if not CACHE.exists():
            sys.exit(f"Open AdvantageScope once so it downloads {CACHE.name}, or unzip that release asset into {SRC}")
        shutil.copytree(CACHE, SRC, dirs_exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(SRC / "model.glb"))
    bpy.context.view_layer.update()

    static, staged = collections.defaultdict(list), []
    vinyls = collections.defaultdict(list)
    before = after = 0
    for obj in [o for o in bpy.data.objects if o.type == "MESH"]:
        path = ancestry(obj)
        part = path[-1]
        co, tris, mat_index, names = world_mesh(obj)
        before += len(tris)
        if part.startswith("GE-26900"):
            staged.append(((co.min(0) + co.max(0)) / 2).round(4).tolist())
            continue
        tag = re.match(r"FE-00083-ID(\d+)", part)
        if tag:
            vinyls[int(tag[1])].append(((co.min(0) + co.max(0)) / 2, np.ptp(co, axis=0)))
        if any(SKIP.search(p) for p in path[1:]) or np.ptp(co, axis=0).max() < 0.03:
            continue
        for index, source in enumerate(names):
            chosen = tris[mat_index == index]
            if not len(chosen):
                continue
            used, remap = np.unique(chosen, return_inverse=True)
            c = co[used]
            if SHEETS.match(part):
                static["polycarbonate"].append(sheet(c.min(0), c.max(0)))
                continue
            key = classify(path, part, source, (c.min(0) + c.max(0)) / 2)
            c, t = weld(c, remap.reshape(-1, 3))
            c, t = decimate(c, t, budget(part, c, len(t)))
            if key.startswith("tape"):
                c[:, 2] += 0.001
            after += len(t)
            static[key].append((c, t))
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    bpy.ops.outliner.orphans_purge(do_recursive=True)
    tag_patterns(static, vinyls)
    signs(static)

    scene = bpy.context.scene
    mats = build_materials()
    field, protos = bpy.data.collections.new("FIELD"), bpy.data.collections.new("PROTO")
    scene.collection.children.link(field)
    scene.collection.children.link(protos)
    for key, parts in sorted(static.items()):
        starts = np.cumsum([0] + [len(c) for c, _ in parts[:-1]])
        co, tris = np.concatenate([c for c, _ in parts]), np.concatenate([t + s for (_, t), s in zip(parts, starts)])
        if key == "tape_black":
            # The shared randomizer hides FIELD_seam_0 to 2 one by one, so the centre tape is cut in three.
            x0, x1 = co[:, 0].min(), co[:, 0].max()
            y0, y1 = co[:, 1].min(), co[:, 1].max()
            for i in range(3):
                a, b = x0 + (x1 - x0) * i / 3, x0 + (x1 - x0) * (i + 1) / 3
                quad = np.array([(a, y0, 0.0008), (b, y0, 0.0008), (b, y1, 0.0008), (a, y1, 0.0008)], np.float32)
                make_object(f"FIELD_seam_{i}", quad, np.array([(0, 1, 2), (0, 2, 3)]), mats[key], field)
            continue
        obj = make_object(f"FIELD_{key}", co, tris, mats[key], field)
        obj["see_through"] = key in ("polycarbonate", "net")
    mx, my = (22.56 - layout.LENGTH) / 2, (9.14 - layout.WIDTH) / 2
    corners = np.array([(-mx, -my, 0), (layout.LENGTH + mx, -my, 0), (layout.LENGTH + mx, layout.WIDTH + my, 0), (-mx, layout.WIDTH + my, 0)], np.float32)
    make_object("FIELD_carpet", corners, np.array([(0, 1, 2), (0, 2, 3)]), mats["carpet"], field)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=16, radius=layout.FUEL_RADIUS)
    ball = bpy.context.object
    ball.name = ball.data.name = "PROTO_fuel"
    ball.data.materials.append(mats["fuel"])
    ball.data.polygons.foreach_set("use_smooth", np.ones(len(ball.data.polygons), bool))
    for col in list(ball.users_collection):
        col.objects.unlink(ball)
    protos.objects.link(ball)
    ball.hide_render = ball.hide_viewport = True
    bpy.ops.outliner.orphans_purge(do_recursive=True)

    # "reefs" names the two busy structures for shared code that marks the carpet around them.
    meta = {"season": 2026, "length": layout.LENGTH, "width": layout.WIDTH, "reefs": layout.HUBS, "cages": [], "staged": {"fuel": staged}}
    scene["field_meta"] = json.dumps(meta)
    scene.unit_settings.system = "METRIC"
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT), compress=True)
    final = {o.name: len(o.data.polygons) for o in bpy.data.objects if o.type == "MESH"}
    print("BUILD_FIELD", json.dumps({"tris_cad": before, "tris_kept": after, "tris_file": sum(final.values()), "fuel": len(staged), "objects": final}))


main()
