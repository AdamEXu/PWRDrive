"""Render random samples of the scene, without real robots.

    <Blender> -b --factory-startup --python-exit-code 1 -P scenes/render_samples.py -- --seeds 0-7 --out runs/scenes/samples

--proxies puts plain coloured boxes on the robot spawns and checks the object-index pass.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arena
import field_materials as M
import randomize


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", default="0-7")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--size", default="960x540")
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--lens", choices=["normal", "wide", "gopro"])
    p.add_argument("--robots", type=int)
    p.add_argument("--proxies", action="store_true")
    return p.parse_args(sys.argv[sys.argv.index("--") + 1 :])


def add_proxies(spawns):
    col = bpy.data.collections[randomize.COLLECTION]
    frame = bpy.data.materials["alu"]
    for i, spawn in enumerate(spawns):
        color = arena.BUMPERLIKE[spawn["alliance"]][0]
        bumper = M.solid(f"RND_proxy_{i}", color, 0.8)
        boxes = arena.Boxes()
        for dx, dy, sx, sy in ((0.4, 0, 0.09, 0.89), (-0.4, 0, 0.09, 0.89), (0, 0.4, 0.71, 0.09), (0, -0.4, 0.71, 0.09)):
            boxes.add((dx, dy, 0.14), (sx, sy, 0.13))
        obj = boxes.build(f"RND_proxy_bumper_{i}", [bumper], col, 0.02)
        body = arena.Boxes().add((0, 0, 0.1), (0.68, 0.68, 0.06)).add((0.1, 0.2, 0.6), (0.05, 0.05, 1.0)).add((0.1, -0.2, 0.6), (0.05, 0.05, 1.0)).add((0.1, 0, 1.08), (0.05, 0.45, 0.05)).build(f"RND_proxy_body_{i}", [frame], col)
        for o in (obj, body):
            o.location, o.rotation_euler = (spawn["x"], spawn["y"], 0), (0, 0, spawn["yaw"])
        obj.pass_index = i + 1


def index_output(scene, folder, seed):
    bpy.context.view_layer.use_pass_object_index = True
    tree = bpy.data.node_groups.new("RND_passes", "CompositorNodeTree")
    scene.compositing_node_group = tree
    layers = tree.nodes.new("CompositorNodeRLayers")
    out = tree.nodes.new("CompositorNodeOutputFile")
    out.directory, out.file_name = str(folder), f"index_{seed:04d}_"
    out.format.media_type = "IMAGE"
    out.format.file_format = "OPEN_EXR"
    out.file_output_items.new("FLOAT", "index")
    tree.links.new(layers.outputs["Object Index"], out.inputs[0])


def main():
    args = parse()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    first, _, last = args.seeds.partition("-")
    width, height = (int(v) for v in args.size.split("x"))
    bpy.ops.wm.open_mainfile(filepath=str(randomize.FIELD_BLEND))
    scene = randomize.render_settings(width, height, args.samples)
    backend = randomize.use_gpu()
    for seed in range(int(first), int(last or first) + 1):
        t0 = time.perf_counter()
        info = randomize.setup(seed, args.lens, args.robots)
        if args.proxies:
            add_proxies(info["robots"])
        t1 = time.perf_counter()
        info["exposure"] = randomize.auto_expose(seed)
        t2 = time.perf_counter()
        if args.proxies:
            index_output(scene, out, seed)
        scene.render.filepath = str(out / f"{seed:04d}.png")
        bpy.ops.render.render(write_still=True)
        scene.compositing_node_group = None
        info["seconds"] = {"setup": round(t1 - t0, 2), "meter": round(t2 - t1, 2), "render": round(time.perf_counter() - t2, 2)}
        (out / f"{seed:04d}.json").write_text(json.dumps(info, indent=1, default=float))
        tris = sum(len(m.polygons) * m.users for m in bpy.data.meshes)
        print("SAMPLE", seed, backend, info["seconds"], info["camera"]["lens"], info["arena"]["venue"], len(info["robots"]), tris, flush=True)


main()
