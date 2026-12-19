"""Build a small library of clothed, posed people from the CC0 MakeHuman base mesh.

    <Blender> -b --factory-startup --python-exit-code 1 -P scenes/build_people.py

Writes data/field/people.blend. Every mesh stands on z=0 facing +x at real scale, with material slots
skin, hair, top, bottom, shoes. Shirt, trouser and skin colours come from per-instance attributes
(see people_materials), so a whole crowd shares a few meshes.
"""

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import field_materials as M

ROOT = Path(__file__).resolve().parents[1]
MH = ROOT / "data/assets/makehuman"
OUT = ROOT / "data/field/people.blend"
SLOTS = ["skin", "hair", "top", "bottom", "shoes", "eye"]

# Rotations in degrees about MakeHuman axes (x: person's left, y: up, z: forward), applied parent first.
ARMS_DOWN = {"clavicle.L": (0, 0, -7), "clavicle.R": (0, 0, 7), "shoulder01.L": (0, 0, -12), "shoulder01.R": (0, 0, 12), "upperarm01.L": (0, 0, -34), "upperarm01.R": (0, 0, 34)}


def arms(forward=(0, 0), out=(0, 0), elbow=(15, 12), turn=(0, 0)):
    """Arm rotations from degrees forward, out from the side, elbow bend and forearm turned in, each (left, right)."""
    pose = dict(ARMS_DOWN)
    for i, (side, sign) in enumerate((("L", 1), ("R", -1))):
        pose[f"upperarm01.{side}"] = (-forward[i], 0, sign * (out[i] - 34))
        pose[f"lowerarm01.{side}"] = (-elbow[i], -sign * turn[i], 0)
    return pose


def legs(hip=(0, 0), knee=(0, 0), out=(0, 0)):
    pose = {}
    for i, (side, sign) in enumerate((("L", 1), ("R", -1))):
        pose[f"upperleg01.{side}"] = (-hip[i], sign * out[i], 0)
        pose[f"lowerleg01.{side}"] = (knee[i], 0, 0)
    return pose


POSES = {
    "stand": {**arms(), "head": (6, 12, 0)},
    "drive": {**arms((24, 24), (6, 6), (48, 48), (45, 45)), "head": (14, 0, 0)},
    "wave": {**arms((5, 20), (4, 124), (15, 25)), "head": (-8, 0, 0)},
    "hip": {
        **ARMS_DOWN,
        "upperarm01.L": (12, 0, -4),
        "upperarm01.R": (12, 0, 4),
        "lowerarm01.L": (-10, 0, -88),
        "lowerarm01.R": (-10, 0, 88),
        "upperleg01.L": (0, 0, 5),
        "head": (4, -18, 0),
    },
    "walk": {**arms((-22, 24), (3, 3), (22, 34)), **legs((26, -20), (8, 24))},
    "sit": {**arms((30, 30), (4, 4), (34, 34), (50, 50)), **legs((84, 84), (82, 82), (8, 8)), "spine05": (6, 0, 0), "head": (8, 0, 0)},
    "crouch": {**arms((62, 62), (14, 14), (35, 35)), **legs((100, 70), (115, 128), (8, 8)), "spine05": (18, 0, 0), "head": (-8, 0, 0)},
    "kneel": {**arms((50, 72), (10, 6), (40, 20), (20, 10)), **legs((92, 8), (96, 98)), "spine05": (14, 0, 0), "spine03": (10, 0, 0), "head": (8, 10, 0)},
    "bend": {**arms((62, 48), (4, 4), (12, 22)), **legs((12, 4), (14, 10)), "spine05": (34, 0, 0), "spine03": (22, 0, 0), "head": (-10, 0, 0)},
    "lift": {**arms((34, 34), (2, 2), (52, 52), (14, 14)), **legs((14, 6), (16, 12)), "spine05": (10, 0, 0), "head": (14, 0, 0)},
    "push": {**arms((46, 46), (4, 4), (26, 26)), **legs((22, -16), (10, 20)), "spine05": (9, 0, 0)},
}


def read_obj(path):
    verts, faces, groups, group = [], [], [], None
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            verts.append([float(v) for v in line.split()[1:4]])
        elif line.startswith("g "):
            group = line[2:].strip()
        elif line.startswith("f "):
            faces.append([int(v.split("/")[0]) - 1 for v in line.split()[1:]])
            groups.append(group)
    return np.array(verts), faces, groups


def read_target(name, count):
    delta = np.zeros((count, 3))
    for line in (MH / f"{name}.target").read_text().splitlines():
        if line and line[0] != "#":
            i, x, y, z = line.split()
            delta[int(i)] = float(x), float(y), float(z)
    return delta


def rest_joints(skeleton, verts):
    return {name: verts[ids].mean(0) for name, ids in skeleton["joints"].items()}


def curl_fingers(skeleton, verts, amount):
    """Axis-angle turns that bend every finger joint toward the palm, as Euler angles."""
    joints, pose = rest_joints(skeleton, verts), {}
    for side in "LR":
        at = {k: Vector(joints[skeleton["bones"][f"finger{k}.{side}"]["head"]]) for k in ("2-1", "5-1", "3-1", "3-2")}
        along, across = at["3-2"] - at["3-1"], at["5-1"] - at["2-1"]
        # The palm faces the ground in the rest pose.
        palm = along.cross(across).normalized()
        if palm.y > 0:
            palm.negate()
        axis = along.normalized().cross(palm)
        for finger in range(2, 6):
            for joint, most in ((1, 55), (2, 70), (3, 45)):
                euler = Matrix.Rotation(math.radians(most * amount), 3, axis).to_euler("XYZ")
                pose[f"finger{finger}-{joint}.{side}"] = tuple(math.degrees(a) for a in euler)
        thumb = Matrix.Rotation(math.radians(35 * amount), 3, axis).to_euler("XYZ")
        pose[f"finger1-2.{side}"] = tuple(math.degrees(a) for a in thumb)
    return pose


def pose_matrices(skeleton, verts, pose):
    joints = rest_joints(skeleton, verts)
    matrices = {}

    def resolve(bone):
        if bone in matrices:
            return matrices[bone]
        spec = skeleton["bones"][bone]
        parent = resolve(spec["parent"]) if spec["parent"] else Matrix.Identity(4)
        local = Matrix.Identity(4)
        if bone in pose:
            x, y, z = (math.radians(a) for a in pose[bone])
            head = Vector(joints[spec["head"]])
            turn = Matrix.Rotation(z, 4, "Z") @ Matrix.Rotation(y, 4, "Y") @ Matrix.Rotation(x, 4, "X")
            local = Matrix.Translation(head) @ turn @ Matrix.Translation(-head)
        matrices[bone] = parent @ local
        return matrices[bone]

    for bone in skeleton["bones"]:
        resolve(bone)
    return matrices


def vertex_normals(verts, faces):
    normals = np.zeros_like(verts)
    for f in faces:
        n = np.cross(verts[f[2]] - verts[f[0]], verts[f[-1]] - verts[f[1]])
        for i in f:
            normals[i] += n
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)


def smooth(values, faces, mask, rounds):
    edges = {tuple(sorted((f[i], f[(i + 1) % len(f)]))) for f in faces for i in range(len(f))}
    edges = np.array(list(edges))
    for _ in range(rounds):
        total, count = np.zeros_like(values), np.zeros(len(values))
        np.add.at(total, edges[:, 0], values[edges[:, 1]])
        np.add.at(total, edges[:, 1], values[edges[:, 0]])
        np.add.at(count, edges.ravel(), 1)
        mean = total / np.maximum(count, 1)[:, None]
        values = np.where(mask[:, None], 0.5 * values + 0.5 * mean, values)
    return values


def dominant_bones(weights, count):
    best, owner = np.zeros(count), np.array(["" for _ in range(count)], dtype=object)
    for bone, pairs in weights.items():
        for index, w in pairs:
            if w > best[index]:
                best[index], owner[index] = w, bone
    return owner


def region(bone, height, sleeve, shorts):
    if bone.startswith(("foot", "toe")):
        return "shoes"
    if bone.startswith("lowerleg"):
        return "skin" if shorts else "bottom"
    if bone.startswith(("upperleg", "pelvis", "root")):
        return "top" if height > -1.15 else "bottom"
    if bone.startswith("lowerarm"):
        return "top" if sleeve else "skin"
    if bone.startswith("upperarm"):
        return "top" if sleeve or bone.startswith("upperarm01") else "skin"
    if bone.startswith(("spine", "breast", "clavicle", "shoulder")):
        return "top" if height > -1.15 or bone != "spine05" else "bottom"
    return "skin"


def people_materials():
    """Instance colour: obj.color rgb is the shirt; "trouser", "skin", "hair", "shoe", "ink" and "inner" are rgb.

    "print" puts lettering on chest and back, "open" shows the inner shirt down the front of a jacket.
    """

    def per_person(n, key, out="Color"):
        return n.add("ShaderNodeAttribute", attribute_type="INSTANCER", attribute_name=key).outputs[out]

    def folds(n, scale):
        ridges = n.math("ABSOLUTE", n.math("SUBTRACT", n.noise(scale, 2.0, 0.45), 0.5))
        return n.ramp(ridges, [(0.0, 1.0), (0.11, 0.0)])

    def cloth(name, color, rough, n, mat, scale):
        fold = folds(n, scale)
        shade = n.ramp(n.noise(5.0, 3.0), [(0.3, 0.78), (0.7, 1.04)])
        color = n.mix(1.0, n.mix(1.0, color, shade, "MULTIPLY"), n.ramp(fold, [(0.0, 1.0), (1.0, 0.82)]), "MULTIPLY")
        height = n.math("ADD", fold, n.math("MULTIPLY", n.noise(700.0, 1.0), 0.12))
        n.surface(n.principled(Base_Color=color, Roughness=rough, Sheen_Weight=0.15, Normal=n.bump(height, 0.55, 0.010)))
        return mat

    mat, n = M.new("p_skin")
    tone = n.mix(1.0, per_person(n, "skin"), n.ramp(n.noise(22.0, 4.0), [(0.3, (0.86, 0.74, 0.72)), (0.7, (1.0, 1.0, 1.0))]), "MULTIPLY")
    n.surface(n.principled(Base_Color=tone, Roughness=0.5, Subsurface_Weight=0.12, Subsurface_Scale=0.01, Normal=n.bump(n.noise(160.0, 3.0), 0.12, 0.002)))
    skin = mat

    mat, n = M.new("p_hair")
    strand = n.add("ShaderNodeMapping", {"Vector": n.add("ShaderNodeTexCoord").outputs["Object"], "Scale": (170, 170, 16)})
    strands = n.noise(1.0, 3.0, 0.6, strand)
    tone = n.mix(1.0, per_person(n, "hair"), n.ramp(strands, [(0.35, 0.35), (0.65, 1.35)]), "MULTIPLY")
    n.surface(n.principled(Base_Color=tone, Roughness=0.5, Normal=n.bump(strands, 0.8, 0.006)))
    hair = mat

    mat, n = M.new("p_top")
    color = n.add("ShaderNodeObjectInfo").outputs["Color"]
    sep = n.add("ShaderNodeSeparateXYZ", {"Vector": n.coords()})
    x, y, z = (sep.outputs[a] for a in "XYZ")
    across = n.math("ABSOLUTE", y)
    stripe = n.math("GREATER_THAN", n.math("FRACT", n.math("DIVIDE", y, 0.07)), 0.5)
    color = n.mix(per_person(n, "stripes", "Fac"), color, n.ramp(stripe, [(0.0, 0.01), (1.0, 0.75)]))
    # Rows of lettering between chest and shoulder blades, and one small badge line.
    row = n.math("FRACT", n.math("DIVIDE", z, 0.052))
    letters = n.add("ShaderNodeMapping", {"Vector": n.add("ShaderNodeTexCoord").outputs["Object"], "Scale": (0, 62, 24)})
    ink = n.math("GREATER_THAN", n.noise(1.0, 1.0, 0.3, letters), 0.48)
    ink = n.math("MULTIPLY", ink, n.math("LESS_THAN", row, 0.68))
    ink = n.math("MULTIPLY", ink, n.math("LESS_THAN", across, 0.12))
    ink = n.math("MULTIPLY", ink, n.math("MULTIPLY", n.math("GREATER_THAN", z, 1.14), n.math("LESS_THAN", z, 1.34)))
    color = n.mix(n.math("MULTIPLY", ink, per_person(n, "print", "Fac")), color, per_person(n, "ink"))
    gap = n.math("MULTIPLY", n.math("LESS_THAN", across, 0.055), n.math("GREATER_THAN", x, 0.02))
    color = n.mix(n.math("MULTIPLY", gap, per_person(n, "open", "Fac")), color, per_person(n, "inner"))
    top = cloth("p_top", color, 0.85, n, mat, 7.0)

    mat, n = M.new("p_bottom")
    bottom = cloth("p_bottom", per_person(n, "trouser"), 0.85, n, mat, 6.0)

    mat, n = M.new("p_shoes")
    sep = n.add("ShaderNodeSeparateXYZ", {"Vector": n.coords()})
    sole = n.math("LESS_THAN", sep.outputs["Z"], 0.028)
    n.surface(n.principled(Base_Color=n.mix(sole, per_person(n, "shoe"), (0.55, 0.55, 0.53)), Roughness=0.6, Normal=n.bump(n.noise(40.0, 2.0), 0.5, 0.006)))
    return [skin, hair, top, bottom, mat, M.solid("p_eye", (0.5, 0.48, 0.45), 0.2)]


def wrinkle(co, rng, amount):
    """Broad cloth folds: warped ridges, in metres. Fine ones come from the material."""
    total = np.zeros(len(co))
    for _ in range(5):
        k = rng.normal(0, 1, 3)
        k /= np.linalg.norm(k)
        bend = rng.normal(0, 1, 3)
        phase = co @ k * rng.uniform(26, 60) + 1.7 * np.sin(co @ bend * rng.uniform(5, 11) + rng.uniform(0, 6))
        patch = 0.5 + 0.5 * np.sin(co @ rng.normal(0, 1, 3) * rng.uniform(6, 12) + rng.uniform(0, 6))
        total += (np.abs(np.sin(phase / 2)) ** 0.7 - 0.6) * patch
    return total * amount


def build(name, verts, faces, groups, skeleton, weights, owner, pose, sleeve, shorts, long_hair, mats, seed=0):
    rng = np.random.default_rng([seed, 5])
    rest = rest_joints(skeleton, verts)
    head_of = {bone: rest[spec["head"]] for bone, spec in skeleton["bones"].items()}
    hip = head_of["upperleg01.L"][1] + 0.35
    chin = head_of["head"][1]
    label = np.array([region(b or "root", verts[i, 1] - hip, sleeve, shorts) for i, b in enumerate(owner)])
    body_faces = [f for f, g in zip(faces, groups) if g == "body"]
    crown = verts[np.unique(np.concatenate(body_faces)), 1].max()

    # Clothes hang over the body instead of following it: flatten first, then stand off by more where they are loose.
    cloth = np.isin(label, ["top", "bottom", "shoes"])
    shaped = smooth(verts.copy(), body_faces, np.isin(label, ["top", "bottom"]), 16)
    shaped = smooth(shaped, body_faces, label == "shoes", 45)
    normals = vertex_normals(shaped, body_faces)
    down = np.clip((hip + 2.5 - verts[:, 1]) / 3.5, 0, 1)
    ankle = np.clip((head_of["upperleg01.L"][1] - verts[:, 1]) / 8.0, 0, 1)
    arm = np.array([(b or "").startswith(("upperarm", "lowerarm")) for b in owner])
    baggy = rng.uniform(0.6, 1.5)
    stand_off = np.select([arm & (label == "top"), label == "top", label == "bottom", label == "shoes"], [0.26, 0.20 + 0.26 * down, 0.14 + (0.10 if shorts else 0.26 * baggy) * ankle, 0.30], 0.0)
    shaped = shaped + normals * (cloth * stand_off)[:, None]
    scalp = (label == "skin") & (verts[:, 1] > crown - 0.95)
    shaped += normals * (scalp * 0.13)[:, None]

    matrices = pose_matrices(skeleton, verts, pose)
    posed, total = np.zeros_like(shaped), np.zeros(len(shaped))
    for bone, pairs in weights.items():
        if not pairs:
            continue
        index = np.array([p[0] for p in pairs], int)
        w = np.array([p[1] for p in pairs])
        m = np.array(matrices[bone])
        posed[index] += w[:, None] * (shaped[index] @ m[:3, :3].T + m[:3, 3])
        total[index] += w
    root = np.array(matrices["root"])
    loose = total < 1e-6
    posed[loose], total[loose] = shaped[loose] @ root[:3, :3].T + root[:3, 3], 1.0
    posed /= total[:, None]

    eye_front = {g: max(verts[f][:, 2].mean() for f, h in zip(faces, groups) if h == g) for g in ("helper-l-eye", "helper-r-eye")}
    out_faces, out_slots = [], []
    for f, g in zip(faces, groups):
        center = verts[f].mean(0)
        if g == "body":
            votes = [label[i] for i in f]
            slot = max(set(votes), key=votes.count)
            if slot == "skin" and center[1] > chin + 0.35:
                if center[1] > crown - 0.62 or (center[2] < 0.45 and center[1] > chin + 0.75):
                    slot = "hair"
        elif g in eye_front:
            slot = "hair" if center[2] > eye_front[g] - 0.035 else "eye"
        elif g == "helper-hair" and long_hair:
            slot = "hair"
            # The helper is a full hood: keep what falls behind the face.
            if center[1] < chin - 0.9 or center[2] > 0.55 and center[1] < crown - 0.55:
                continue
        else:
            continue
        out_faces.append(f)
        out_slots.append(SLOTS.index(slot))
    used = np.unique(np.concatenate([np.array(f) for f in out_faces]))
    remap = np.zeros(len(posed), int)
    remap[used] = np.arange(len(used))
    co = posed[used] * 0.1
    co = np.stack([co[:, 2], co[:, 0], co[:, 1]], 1)
    co[:, 2] -= co[:, 2].min()
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(co.tolist(), [], [[int(remap[i]) for i in f] for f in out_faces])
    for m in mats:
        mesh.materials.append(m)
    mesh.polygons.foreach_set("material_index", out_slots)
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    fold_cloth(obj, rng)
    return obj, float(co[:, 2].max())


def fold_cloth(obj, rng):
    """Subdivide once and push the cloth into folds."""
    mod = obj.modifiers.new("s", "SUBSURF")
    mod.levels = mod.render_levels = 1
    mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    obj.modifiers.clear()
    old, name = obj.data, obj.data.name
    obj.data = mesh
    bpy.data.meshes.remove(old)
    mesh.name = name
    count = len(mesh.vertices)
    co, normal = np.empty(count * 3), np.empty(count * 3)
    mesh.vertices.foreach_get("co", co)
    mesh.vertices.foreach_get("normal", normal)
    co, normal = co.reshape(-1, 3), normal.reshape(-1, 3)
    amount = np.zeros(count)
    depth = np.array([0.0, 0.006, 0.006, 0.006, 0.0, 0.0])
    for poly in mesh.polygons:
        amount[list(poly.vertices)] = depth[poly.material_index]
    co += normal * (wrinkle(co, rng, 1.0) * amount)[:, None]
    mesh.vertices.foreach_set("co", co.ravel())
    mesh.update()


def low_poly(obj, ratio):
    mod = obj.modifiers.new("d", "DECIMATE")
    mod.ratio = ratio
    mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    mesh.name = obj.name + "_lo"
    obj.modifiers.clear()
    twin = bpy.data.objects.new(mesh.name, mesh)
    bpy.context.scene.collection.objects.link(twin)
    return twin


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    verts, faces, groups = read_obj(MH / "base.obj")
    skeleton = json.loads((MH / "default.mhskel").read_text())
    weights = json.loads((MH / "default_weights.mhw").read_text())["weights"]
    owner = dominant_bones(weights, len(verts))
    mats = people_materials()
    looks = []
    ethnicities, builds = ["caucasian", "african", "asian"], ["minweight", "averageweight", "maxweight"]
    for p, pose in enumerate(POSES):
        for g, gender in enumerate(("male", "female")):
            for v in range(2):
                looks.append((pose, gender, ethnicities[(p + g + v) % 3], builds[(p + 2 * v + g) % 3], (p + v) % 2 == 0, (p + v) % 3 == 0, gender == "female" or (p * 7 + v) % 5 == 0))
    index = []
    for pose, gender, ethnicity, weight, sleeve, shorts, long_hair in looks:
        shape = verts + read_target(f"{ethnicity}-{gender}-young", len(verts))
        shape = shape + 0.7 * read_target(f"universal-{gender}-young-averagemuscle-{weight}", len(verts))
        name = f"P_{pose}_{gender[0]}_{ethnicity[:2]}_{weight[:3]}"
        fingers = curl_fingers(skeleton, shape, 0.45 if pose in ("stand", "walk", "sit", "wave", "kneel") else 0.8)
        obj, height = build(name, shape, faces, groups, skeleton, weights, owner, {**fingers, **POSES[pose]}, sleeve, shorts, long_hair, mats, len(index))
        low_poly(obj, 0.04)
        index.append({"name": name, "pose": pose, "height": round(height, 3), "faces": len(obj.data.polygons)})
    bpy.context.scene["people"] = json.dumps(index)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT), compress=True)
    print("BUILD_PEOPLE", json.dumps(index))


if __name__ == "__main__":
    main()
