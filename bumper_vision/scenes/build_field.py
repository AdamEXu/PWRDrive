"""Convert the official-CAD field model into a light, render-ready field.blend.

    <Blender> -b --factory-startup --python-exit-code 1 -P scenes/build_field.py

Frame: WPILib blue origin. Metres, Z up, carpet at z=0, +x toward the red alliance wall, +y left of it.
Reads data/field/src/*.glb, writes data/field/field.blend. See scenes/README.md for the object list.
"""

import collections
import json
import math
import re
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import field_materials as M

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/field/src"
OUT = ROOT / "data/field/field.blend"
FIELD_LENGTH, FIELD_WIDTH = 17.548225, 8.0518
OFFSET = np.array([FIELD_LENGTH / 2, FIELD_WIDTH / 2, 0.0])

# Steel skeleton inside the reef, hidden by its side panels and top plates.
HIDDEN = re.compile(r"GE-253(03|05-01|12|14|2\d.*|3\d.*)$")
# Below the carpet or never seen from a robot.
SKIP = re.compile(r"(Hook_4_24|GE-25203-03)$")
REEF_CENTERS = {"blue": (4.489323, FIELD_WIDTH / 2), "red": (FIELD_LENGTH - 4.489323, FIELD_WIDTH / 2)}
INCH = 0.0254
TRUSS_BOTTOM = 1.585
DEEP_CAGE_Z = 3.5 * INCH


def base_name(name):
    return re.sub(r"\.\d{3}$", "", name)


def ancestry(obj):
    names = []
    while obj:
        names.append(obj.name)
        obj = obj.parent
    return names[::-1]


def world_mesh(obj):
    mesh = obj.data
    co = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", co)
    matrix = np.array(obj.matrix_world)
    co = co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3] + OFFSET
    mesh.calc_loop_triangles()
    tris = np.empty(len(mesh.loop_triangles) * 3, np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris)
    mat = np.empty(len(mesh.loop_triangles), np.int32)
    mesh.loop_triangles.foreach_get("material_index", mat)
    names = [s.material.name if s.material else "" for s in obj.material_slots] or [""]
    return co, tris.reshape(-1, 3), mat, names


def weld(co, tris):
    keys = np.round(co / 2e-5).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    tris = inverse.reshape(-1)[tris]
    keep = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
    return co[first], tris[keep], keep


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
    """Collapse-decimate one part to about `target` triangles."""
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
    # The coloured reef top and the clear dome over it lose whole facets when decimated.
    if part.startswith(("GE-25306", "GE-25307")):
        return count
    size = float(np.ptp(co, axis=0).max())
    if part.startswith("GE-25301"):
        return 900
    if part.startswith(("FE-00083", "GE-25229")):
        return 500 if part.startswith("FE") else 160
    if size < 0.12:
        return min(count, 90)
    if size < 0.5:
        return max(120, int(count * 0.12))
    return max(200, int(count * 0.2))


def sheet(lo, hi):
    """Vertical rectangle through the middle of a box, along its longer horizontal axis."""
    mid = (lo + hi) / 2
    if hi[0] - lo[0] > hi[1] - lo[1]:
        a, b = (lo[0], mid[1]), (hi[0], mid[1])
    else:
        a, b = (mid[0], lo[1]), (mid[0], hi[1])
    co = np.array([(*a, lo[2]), (*b, lo[2]), (*b, hi[2]), (*a, hi[2])], np.float32)
    return co, np.array([(0, 1, 2), (0, 2, 3)], np.int32)


def classify(assembly, part, source):
    """Render material key for a CAD part."""
    if source in ("mat_2", "mat_10", "mat_6"):
        if part.startswith(("GE-25211", "GE-25212")):
            return "sign_panel"
        if part.startswith("FE-00082"):
            return "white_plastic"
        if part.startswith("GE-25306"):
            return "reef_dome"
        return "polycarbonate"
    if source == "mat_21":
        return "net"
    if part.startswith("FE-00004-01"):
        return "diamond_plate"
    if part.startswith("GE-25307"):
        return {"mat_14": "reef_top_red", "mat_15": "reef_top_blue"}[source]
    if source == "mat_5":
        return "black_hdpe"
    return {
        "mat_0": "algae",
        "mat_1": "white_plastic",
        "mat_3": "alu",
        "mat_4": "alu",
        "mat_7": "black",
        "mat_8": "yellow",
        "mat_9": "steel",
        "mat_11": "steel",
        "mat_12": "diamond_plate",
        "mat_13": "reef_purple",
        "mat_14": "tape_red" if assembly.startswith("Carpet") else "gloss_red",
        "mat_15": "tape_blue" if assembly.startswith("Carpet") else "gloss_blue",
        "mat_16": "black",
        "mat_17": "black",
        "mat_18": "tape_blue" if assembly.startswith("Carpet") else "vinyl_blue",
        "mat_20": "vinyl_red",
        "mat_22": "steel",
        "mat_23": "steel",
    }[source]


def build_materials():
    return {
        "alu": M.aluminium(),
        "steel": M.aluminium("steel", (0.45, 0.45, 0.46), 0.3),
        "diamond_plate": M.diamond_plate(),
        "polycarbonate": M.polycarbonate(),
        "reef_dome": M.polycarbonate("reef_dome", haze=0.12),
        "reef_top_red": M.solid("reef_top_red", M.REEF_RED, 0.35),
        "reef_top_blue": M.solid("reef_top_blue", M.REEF_BLUE, 0.35),
        "net": M.perforated("net", (0.015, 0.015, 0.015), ("X", "Y"), 0.045, 0.004),
        "fence": M.perforated("fence", (0.01, 0.01, 0.01), ("X", "Z"), 0.0508, 0.004),
        "black_hdpe": M.solid("black_hdpe", (0.012, 0.012, 0.013), 0.38, variation=0.4),
        "black": M.solid("black", (0.01, 0.01, 0.01), 0.5),
        "white_plastic": M.solid("white_plastic", (0.78, 0.78, 0.76), 0.4),
        "reef_purple": M.solid("reef_purple", (0.22, 0.032, 0.16), 0.32, coat=0.2),
        "gloss_red": M.solid("gloss_red", (0.42, 0.006, 0.010), 0.22, coat=0.4),
        "gloss_blue": M.solid("gloss_blue", (0.005, 0.022, 0.26), 0.22, coat=0.4),
        "vinyl_red": M.solid("vinyl_red", (0.45, 0.012, 0.015), 0.35),
        "vinyl_blue": M.solid("vinyl_blue", (0.006, 0.05, 0.40), 0.35),
        "tape_red": M.solid("tape_red", (0.60, 0.03, 0.035), 0.55, variation=0.3),
        "tape_blue": M.solid("tape_blue", (0.012, 0.10, 0.50), 0.55, variation=0.3),
        "yellow": M.solid("yellow", (0.75, 0.55, 0.02), 0.5),
        "algae": M.solid("algae", (0.022, 0.40, 0.315), 0.48, variation=0.08),
        "coral": M.solid("coral", (0.80, 0.80, 0.77), 0.35, variation=0.08),
        "sign_panel": M.solid("sign_panel", (0.16, 0.45, 0.60), 0.4),
        "carpet": M.carpet(),
        "seam_tape": M.solid("seam_tape", (0.018, 0.018, 0.018), 0.65, variation=0.4),
    }


def strip(collection, name, material, x0, x1, y0, y1, z):
    co = np.array([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], np.float32)
    return make_object(name, co, np.array([(0, 1, 2), (0, 2, 3)]), material, collection)


def reef_coral_slots():
    """Centre and axis of a CORAL scored on every branch, from the published REEF branch geometry."""
    slots = []
    for alliance, (cx, cy) in REEF_CENTERS.items():
        for face in range(6):
            angle = math.radians(60 * face)
            for side in (-1, 1):
                for level, (height, pitch, reach) in {
                    "L2": (31.875, 35.0, 30.0),
                    "L3": (47.625, 35.0, 30.0),
                    "L4": (72.0, 90.0, 30.738),
                }.items():
                    along, across = reach * INCH, side * 6.469 * INCH
                    x = cx + along * math.cos(angle) - across * math.sin(angle)
                    y = cy + along * math.sin(angle) + across * math.cos(angle)
                    p = math.radians(pitch)
                    axis = (math.cos(p) * math.cos(angle), math.cos(p) * math.sin(angle), math.sin(p))
                    slots.append({"alliance": alliance, "face": face, "level": level, "center": [x, y, height * INCH], "axis": axis})
    return slots


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(SRC / "model.glb"))
    imported = [o for o in bpy.data.objects if o.type == "MESH"]
    bpy.context.view_layer.update()

    static = collections.defaultdict(list)
    cages = collections.defaultdict(lambda: collections.defaultdict(list))
    links = []
    staged = {"algae_reef": [], "algae_mark": [], "coral_mark": []}
    before = after = 0
    for obj in imported:
        path = ancestry(obj)
        part, assembly = base_name(path[-1]), path[1]
        co, tris, mat_index, names = world_mesh(obj)
        before += len(tris)
        if part.lower().startswith("algae"):
            center = ((co.min(0) + co.max(0)) / 2).tolist()
            near_reef = min(math.dist(center[:2], c) for c in REEF_CENTERS.values()) < 1.5
            staged["algae_reef" if near_reef else "algae_mark"].append(center)
            continue
        if part.startswith("CORAL (") and len(path) <= 2:
            staged["coral_mark"].append(((co.min(0) + co.max(0)) / 2).tolist())
            continue
        if part == "carpet" or HIDDEN.match(part) or SKIP.match(part) or np.ptp(co, axis=0).max() < 0.03:
            continue
        cage = next((n for n in path if n.startswith("CAGE (")), None)
        for index, source in enumerate(names):
            chosen = tris[mat_index == index]
            if not len(chosen):
                continue
            used, remap = np.unique(chosen, return_inverse=True)
            if part.startswith("fence"):
                static["fence"].append(sheet(co[used].min(0), co[used].max(0)))
                continue
            c, t, _ = weld(co[used], remap.reshape(-1, 3))
            if part.startswith("CORAL ("):
                key = "coral"
            else:
                key = classify(assembly, part, source)
            c, t = decimate(c, t, budget(part, c, len(t)))
            after += len(t)
            if cage and part.startswith("GE-25229"):
                links.append((c, t))
            elif cage and part.startswith("GE-25201"):
                cages[cage][key].append((c, t))
            elif cage:
                continue
            else:
                static[key].append((c, t))
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    bpy.ops.outliner.orphans_purge(do_recursive=True)

    # The CAD leaves out the clear upper windows of the driver stations.
    for x in (-0.005, FIELD_LENGTH + 0.005):
        for station in (-1, 0, 1):
            y = FIELD_WIDTH / 2 + station * 1.8288
            static["polycarbonate"].append(sheet(np.array([x, y - 0.90, 0.93]), np.array([x, y + 0.90, 1.93])))

    scene = bpy.context.scene
    mats = build_materials()
    field = bpy.data.collections.new("FIELD")
    protos = bpy.data.collections.new("PROTO")
    scene.collection.children.link(field)
    scene.collection.children.link(protos)

    def join(parts):
        offset, cos, ts = 0, [], []
        for c, t in parts:
            cos.append(c)
            ts.append(t + offset)
            offset += len(c)
        return np.concatenate(cos), np.concatenate(ts)

    for key, parts in sorted(static.items()):
        make_object(f"FIELD_{key}", *join(parts), mats[key], field)

    # One chain link, centred on the origin with its long axis vertical.
    link_co, link_tris = links[0]
    link_co = link_co - (link_co.min(0) + link_co.max(0)) / 2
    pitch = float(np.ptp(link_co[:, 2])) * 0.78
    quarter = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], np.float32)

    def chain(x, y, z0, z1):
        parts = []
        for i in range(int((z1 - z0) / pitch) + 1):
            turned = link_co if i % 2 else link_co @ quarter.T
            parts.append((turned + np.array([x, y, z0 + (i + 0.5) * pitch]), link_tris))
        return join(parts)

    cage_index = []
    for number, (name, by_key) in enumerate(sorted(cages.items(), key=lambda kv: min(c[:, 1].min() for p in kv[1].values() for c, _ in p))):
        key, parts = next(iter(by_key.items()))
        co, tris = join(parts)
        x, y = (co[:, :2].min(0) + co[:, :2].max(0)) / 2
        drop = co[:, 2].min() - DEEP_CAGE_Z
        for variant, dz in (("shallow", 0.0), ("deep", drop)):
            shifted = co - np.array([0, 0, dz], np.float32)
            body = make_object(f"CAGE_{number}_{variant}", shifted, tris, mats[key], field)
            links_obj = make_object(f"CAGE_{number}_{variant}_chain", *chain(x, y, shifted[:, 2].max(), TRUSS_BOTTOM), mats["steel"], field)
            links_obj.parent = body
            body.hide_render = links_obj.hide_render = body.hide_viewport = links_obj.hide_viewport = variant == "deep"
        cage_index.append({"x": float(x), "y": float(y), "color": key})

    margin_x, margin_y = (22.56 - FIELD_LENGTH) / 2, (9.14 - FIELD_WIDTH) / 2
    strip(field, "FIELD_carpet", mats["carpet"], -margin_x, FIELD_LENGTH + margin_x, -margin_y, FIELD_WIDTH + margin_y, 0.0)
    seam = 0.05
    for i, y in enumerate((FIELD_WIDTH / 2, FIELD_WIDTH / 2 - 3.66, FIELD_WIDTH / 2 + 3.66)):
        strip(field, f"FIELD_seam_{i}", mats["seam_tape"], -margin_x, FIELD_LENGTH + margin_x, y - seam, y + seam, 0.0008)

    for name, file, key, target in (("PROTO_coral", "model_0.glb", "coral", 288), ("PROTO_algae", "model_1.glb", "algae", 1244)):
        bpy.ops.import_scene.gltf(filepath=str(SRC / file))
        piece = next(o for o in bpy.context.selected_objects if o.type == "MESH")
        co, tris, _, _ = world_mesh(piece)
        co = co - (co.min(0) + co.max(0)) / 2
        for o in list(bpy.context.selected_objects):
            bpy.data.objects.remove(o)
        co, tris, _ = weld(co, tris)
        obj = make_object(name, co, tris, mats[key], protos)
        obj.hide_render = obj.hide_viewport = True
    bpy.ops.outliner.orphans_purge(do_recursive=True)

    meta = {"length": FIELD_LENGTH, "width": FIELD_WIDTH, "reefs": REEF_CENTERS, "cages": cage_index, "staged": staged, "reef_coral": reef_coral_slots()}
    scene["field_meta"] = json.dumps(meta)
    scene.unit_settings.system = "METRIC"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT), compress=True)
    final = sum(len(o.data.polygons) for o in bpy.data.objects if o.type == "MESH")
    print("BUILD_FIELD", json.dumps({"tris_cad": before, "tris_kept": after, "tris_file": final, "objects": len(bpy.data.objects), "staged": {k: len(v) for k, v in staged.items()}, "cages": cage_index}))


main()
