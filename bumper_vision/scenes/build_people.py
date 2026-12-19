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
SLOTS = ["skin", "hair", "top", "bottom", "shoes"]

# Rotations in degrees about MakeHuman axes (x: person's left, y: up, z: forward), applied parent first.
ARMS_DOWN = {"upperarm01.L": (0, 0, -54), "upperarm01.R": (0, 0, 54)}
POSES = {
    "stand": {**ARMS_DOWN, "lowerarm01.L": (-18, 0, 0), "lowerarm01.R": (-12, 0, 0), "head": (6, 12, 0)},
    "drive": {
        "upperarm01.L": (-22, 0, -58),
        "upperarm01.R": (-22, 0, 58),
        "lowerarm01.L": (-38, -50, 0),
        "lowerarm01.R": (-38, 50, 0),
        "head": (14, 0, 0),
    },
    "wave": {**ARMS_DOWN, "upperarm01.R": (0, 0, -70), "lowerarm01.R": (-20, 0, -25), "head": (-8, 0, 0)},
    "hip": {
        "upperarm01.L": (12, 0, -22),
        "upperarm01.R": (12, 0, 22),
        "lowerarm01.L": (-10, 0, -88),
        "lowerarm01.R": (-10, 0, 88),
        "upperleg01.L": (0, 0, 5),
        "head": (4, -18, 0),
    },
    "walk": {
        "upperarm01.L": (22, 0, -53),
        "upperarm01.R": (-22, 0, 53),
        "lowerarm01.L": (-25, 0, 0),
        "lowerarm01.R": (-35, 0, 0),
        "upperleg01.L": (-26, 0, 0),
        "upperleg01.R": (20, 0, 0),
        "lowerleg01.L": (8, 0, 0),
        "lowerleg01.R": (24, 0, 0),
    },
    "sit": {
        "upperarm01.L": (-28, 0, -58),
        "upperarm01.R": (-28, 0, 58),
        "lowerarm01.L": (-30, -60, 0),
        "lowerarm01.R": (-30, 60, 0),
        "upperleg01.L": (-84, 8, 0),
        "upperleg01.R": (-84, -8, 0),
        "lowerleg01.L": (82, 0, 0),
        "lowerleg01.R": (82, 0, 0),
        "spine05": (6, 0, 0),
        "head": (8, 0, 0),
    },
    "crouch": {
        "upperarm01.L": (-60, 0, -30),
        "upperarm01.R": (-60, 0, 30),
        "lowerarm01.L": (-35, 0, 0),
        "lowerarm01.R": (-35, 0, 0),
        "upperleg01.L": (-100, 8, 0),
        "upperleg01.R": (-70, -8, 0),
        "lowerleg01.L": (115, 0, 0),
        "lowerleg01.R": (128, 0, 0),
        "spine05": (18, 0, 0),
        "head": (-8, 0, 0),
    },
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
        return "bottom"
    if bone.startswith("lowerarm"):
        return "top" if sleeve else "skin"
    if bone.startswith("upperarm"):
        return "top" if sleeve or bone.startswith("upperarm01") else "skin"
    if bone.startswith(("spine", "breast", "clavicle", "shoulder")):
        return "top" if height > 0 or bone != "spine05" else "bottom"
    return "skin"


def people_materials():
    """Instance colour: obj.color rgb is the shirt; obj["trouser"], obj["skin"], obj["hair"] are rgb."""

    def attribute(name, key, rough, fallback=None, pattern=False):
        mat, n = M.new(name)
        if key is None:
            color = n.add("ShaderNodeObjectInfo").outputs["Color"]
        else:
            color = n.add("ShaderNodeAttribute", attribute_type="INSTANCER", attribute_name=key).outputs["Color"]
        folds = n.ramp(n.noise(11.0, 4.0), [(0.3, 0.72), (0.7, 1.05)])
        color = n.mix(1.0, color, folds, "MULTIPLY")
        if pattern:
            flag = n.add("ShaderNodeAttribute", attribute_type="INSTANCER", attribute_name="stripes").outputs["Fac"]
            sep = n.add("ShaderNodeSeparateXYZ", {"Vector": n.coords(1 / 0.07)})
            stripe = n.math("GREATER_THAN", n.math("FRACT", sep.outputs["Y"]), 0.5)
            color = n.mix(flag, color, n.ramp(stripe, [(0.0, 0.01), (1.0, 0.75)]))
        n.surface(n.principled(Base_Color=color, Roughness=rough, Normal=n.bump(n.noise(16.0, 3.0), 0.35, 0.02)))
        return mat

    return [
        attribute("p_skin", "skin", 0.55),
        attribute("p_hair", "hair", 0.7),
        attribute("p_top", None, 0.85, pattern=True),
        attribute("p_bottom", "trouser", 0.85),
        M.solid("p_shoes", (0.05, 0.05, 0.055), 0.6, variation=0.5),
    ]


def build(name, verts, faces, groups, skeleton, weights, owner, pose, sleeve, shorts, long_hair, mats):
    hidden_rest = rest_joints(skeleton, verts)
    hip = hidden_rest[skeleton["bones"]["upperleg01.L"]["head"]][1] + 0.35
    chin = hidden_rest[skeleton["bones"]["head"]["head"]][1]
    label = np.array([region(b or "root", verts[i, 1] - hip, sleeve, shorts) for i, b in enumerate(owner)])
    crown = verts[: len(verts), 1].max()

    normals = vertex_normals(verts, [f for f, g in zip(faces, groups) if g == "body"])
    cloth = np.isin(label, ["top", "bottom", "shoes"])
    shaped = verts + normals * (cloth * np.where(label == "top", 0.22, 0.16))[:, None]
    body_faces = [f for f, g in zip(faces, groups) if g == "body"]
    shaped = smooth(shaped, body_faces, cloth, 6)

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

    out_faces, out_slots = [], []
    for f, g in zip(faces, groups):
        if g == "body":
            votes = [label[i] for i in f]
            slot = max(set(votes), key=votes.count)
            center = verts[f].mean(0)
            if slot == "skin" and center[1] > chin + 0.35:
                front = verts[f][:, 2].mean()
                if center[1] > crown - 0.75 or (front < 0.35 and center[1] > chin + 0.75):
                    slot = "hair"
        elif g == "helper-hair" and long_hair:
            slot = "hair"
            if verts[f][:, 1].mean() < chin - 0.9:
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
    return obj, float(co[:, 2].max())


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
        obj, height = build(name, shape, faces, groups, skeleton, weights, owner, POSES[pose], sleeve, shorts, long_hair, mats)
        low_poly(obj, 0.14)
        index.append({"name": name, "pose": pose, "height": round(height, 3), "faces": len(obj.data.polygons)})
    bpy.context.scene["people"] = json.dumps(index)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT), compress=True)
    print("BUILD_PEOPLE", json.dumps(index))


if __name__ == "__main__":
    main()
