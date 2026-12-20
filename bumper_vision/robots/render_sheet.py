"""Render each robot alone in a plain gym-lit scene, with its label mask.

<Blender> -b --factory-startup --python-exit-code 1 -P robots/render_sheet.py -- --out DIR --count 14
"""

import argparse
import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import labels
import materials
from robot import build_robot, remove_robot
from spec import COVERS, SUPERSTRUCTURES, broaden, sample_spec


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--count", type=int, default=14)
    parser.add_argument("--first-seed", type=int, default=100)
    parser.add_argument("--only", type=int, nargs="*", help="indices to render")
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--device", default="METAL", choices=["METAL", "CPU"])
    parser.add_argument("--close", action="store_true", help="low robot-camera view of the bumper")
    parser.add_argument("--cart", action="store_true", help="robots on carts, every third without bumpers")
    parser.add_argument("--covers", action="store_true", help="go through every way to cover the front bumper")
    parser.add_argument("--broad", action="store_true", help="also draw from the wider fabrics and number styles")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])


def setup(args):
    scene = bpy.context.scene
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    scene.render.engine = "CYCLES"
    if args.device == "CPU":
        scene.cycles.device = "CPU"
    else:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = args.device
        prefs.refresh_devices()
        for device in prefs.devices:
            device.use = device.type == args.device
        scene.cycles.device = "GPU"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = args.size, args.size * 3 // 4
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "Standard"

    bpy.ops.mesh.primitive_plane_add(size=30)
    g = materials.Graph("carpet")
    where = g.node("ShaderNodeNewGeometry")
    speckle = g.remap(g.noise(where, 260.0, 3.0), 0.3, 0.7)
    g.set(Base_Color=g.mix(speckle, (0.05, 0.05, 0.053), (0.15, 0.15, 0.155)), Roughness=0.95)
    bpy.context.object.data.materials.append(g.mat)
    world = bpy.data.worlds.new("gym")
    world.use_nodes = True
    background = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    background.inputs[0].default_value = (0.75, 0.72, 0.66, 1)
    background.inputs[1].default_value = 0.30
    scene.world = world
    for x in (-3, 0, 3):
        for y in (-3, 0, 3):
            light = bpy.data.lights.new("bay", "AREA")
            light.energy, light.size, light.color = 100, 0.7, (1.0, 0.95, 0.87)
            lamp = bpy.data.objects.new("bay", light)
            lamp.location = (x, y, 6)
            scene.collection.objects.link(lamp)
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    return scene


def aim(camera, info, rng, close):
    angle = rng.uniform(-math.pi, math.pi) if not close else rng.uniform(-0.7, 0.7)
    if close:
        distance, height, target, camera.data.lens = rng.uniform(1.1, 1.7), rng.uniform(0.2, 0.7), 0.15, 30
    else:
        distance, height, target, camera.data.lens = 3.1, rng.uniform(0.7, 1.6), 0.42, 38
    lift = info["root"].location.z
    height, target = height + lift * 0.5, target + lift * 0.5
    camera.location = (distance * math.cos(angle), distance * math.sin(angle), height)
    camera.rotation_euler = (Vector((0, 0, target)) - camera.location).to_track_quat("-Z", "Y").to_euler()


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    scene = setup(args)
    records = []
    for i in args.only or range(args.count):
        seed = args.first_seed + i
        kind = SUPERSTRUCTURES[i % len(SUPERSTRUCTURES)]
        spec = sample_spec(seed, ("red", "blue")[i % 2], kind, args.cart, not (args.cart and i % 3 == 2))
        if args.covers:
            spec["covers"] = [(COVERS[i % len(COVERS)][0], 0)]
        if args.broad:
            broaden(spec)
        start = time.perf_counter()
        info = build_robot(spec, robot_id=i + 1)
        built = time.perf_counter() - start
        aim(scene.camera, info, np.random.default_rng(seed), args.close)
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = os.path.join(args.out, f"{i:02d}.png")
        start = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        rendered = time.perf_counter() - start
        index = labels.render_index(scene, os.path.join(args.out, f"{i:02d}_index.exr"))
        np.save(os.path.join(args.out, f"{i:02d}_index.npy"), index.astype(np.uint8))
        record = {
            "index": i,
            "seed": seed,
            "kind": kind,
            "number": spec["number"]["text"],
            "font": spec["number"]["font"],
            "layout": spec["bumper"]["layout"],
            "numbers": info["numbers"],
            "faces": info["faces"],
            "build_s": round(built, 2),
            "render_s": round(rendered, 2),
            "boxes": labels.boxes(index, [info]),
        }
        records.append(record)
        print("ROBOT " + json.dumps(record), flush=True)
        remove_robot(info)
    with open(os.path.join(args.out, "records.json"), "w") as f:
        json.dump(records, f, indent=1)


main()
