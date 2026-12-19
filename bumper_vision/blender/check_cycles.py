import argparse
import json
import math
import sys
import time

import bpy


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="METAL", choices=["METAL", "CPU"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=2)
    return parser.parse_args(argv)


def select_device(scene, backend):
    if backend == "CPU":
        scene.cycles.device = "CPU"
        return ["CPU"]
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = backend
    prefs.refresh_devices()
    for device in prefs.devices:
        device.use = device.type == backend
    used = [device.name for device in prefs.devices if device.use]
    if not used:
        raise RuntimeError(f"no {backend} device found")
    scene.cycles.device = "GPU"
    return used


def material(name, color, roughness):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    shader = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = (*color, 1.0)
    shader.inputs["Roughness"].default_value = roughness
    return mat


def add_box(location, dimensions, mat):
    bpy.ops.mesh.primitive_cube_add(size=1, location=location)
    obj = bpy.context.object
    obj.scale = dimensions
    obj.data.materials.append(mat)


def build_scene(scene):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    bpy.ops.mesh.primitive_plane_add(size=20)
    bpy.context.object.data.materials.append(material("carpet", (0.18, 0.18, 0.18), 0.95))
    metal = material("frame", (0.5, 0.5, 0.52), 0.35)
    for x, color in ((-0.65, (0.6, 0.02, 0.02)), (0.65, (0.02, 0.06, 0.5))):
        add_box((x, 0, 0.12), (0.9, 0.9, 0.13), material("bumper", color, 0.8))
        add_box((x, 0, 0.4), (0.6, 0.6, 0.45), metal)
    bpy.ops.object.light_add(type="AREA", location=(1, -2, 4))
    bpy.context.object.data.energy = 250
    bpy.context.object.data.size = 3
    bpy.ops.object.camera_add(location=(0, -3.6, 1.1), rotation=(math.radians(77), 0, 0))
    scene.camera = bpy.context.object


def main():
    args = parse_args()
    scene = bpy.context.scene
    build_scene(scene)
    scene.render.engine = "CYCLES"
    devices = select_device(scene, args.device)
    scene.cycles.samples = args.samples
    scene.cycles.use_adaptive_sampling = False
    scene.render.resolution_x = scene.render.resolution_y = args.size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = args.out
    seconds = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        seconds.append(round(time.perf_counter() - start, 2))
    result = {
        "blender": bpy.app.version_string,
        "backend": args.device,
        "devices": devices,
        "size": args.size,
        "samples": args.samples,
        "seconds": seconds,
    }
    print("CHECK_CYCLES " + json.dumps(result))


main()
