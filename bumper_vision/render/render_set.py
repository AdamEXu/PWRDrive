"""Render synthetic match frames with per-robot bumper masks. Resumable: finished seeds are skipped.

    <Blender> -b --factory-startup --python-exit-code 1 -P render/render_set.py -- --seeds 1000-1499 --out data/synth/raw

Writes per seed: NNNNNN.png (clean render), NNNNNN.json, and two maps SCALE times larger: NNNNNN_id.png (robot ids, and
labels.COVERS for what is in front of them) and NNNNNN_whole.png (bit k is the bumper of robot k + 1 with nothing around it).
Camera effects and labels come later, from finish.py.
"""

import argparse
import json
import os
import sys
import time
import zlib
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("render", "scenes", "robots")]
import extras
import labels
import lenses
import match
import randomize
from robot import build_robot, remove_robot

SCALE = 2
REEF_TOPS = {"FIELD_reef_top_red": 250, "FIELD_reef_top_blue": 251}
# Share of the frame kept when the camera robot's own deck fills the bottom, as in the cropped real frames.
CROP_KEEP = 0.834


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", required=True, help="first-last, or a comma list")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    p.add_argument("--deadline", type=float, help="unix time after which no new frame starts")
    return p.parse_args(sys.argv[sys.argv.index("--") + 1 :])


def seeds_of(text):
    if "-" in text:
        first, last = text.split("-")
        return range(int(first), int(last) + 1)
    return [int(v) for v in text.split(",")]


def write_gray(path, pixels):
    def chunk(kind, data):
        return len(data).to_bytes(4, "big") + kind + data + zlib.crc32(kind + data).to_bytes(4, "big")

    height, width = pixels.shape
    rows = b"".join(b"\0" + row.tobytes() for row in pixels.astype(np.uint8))
    header = width.to_bytes(4, "big") + height.to_bytes(4, "big") + b"\x08\x00\x00\x00\x00"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b""))


def frame_shape(rng, scene, width, lens, mechanism):
    ratio = lenses.ASPECT if lens in lenses.NAMES else 4 / 3 if lens == "normal" and rng.random() < 0.4 else 16 / 9
    r = scene.render
    r.resolution_x, r.resolution_y = width, 2 * round(width / ratio / 2)
    crop = mechanism and ratio > 1.5 and lens not in lenses.NAMES
    r.use_border = r.use_crop_to_border = crop
    r.border_min_x, r.border_max_x = 0.0, 1.0
    r.border_min_y, r.border_max_y = (1 - CROP_KEEP) if crop else 0.0, 1.0
    return ratio


def render_one(seed, args, scene):
    times = [time.perf_counter()]
    rng = np.random.default_rng([seed, 7])
    plan = match.Plan(seed)
    lens = str(rng.choice(list(plan.lenses), p=list(plan.lenses.values())))
    mechanism = bool(rng.random() < plan.mechanism)
    scene.render.use_motion_blur = False
    scene.frame_set(1)
    info = randomize.setup(seed, lens=lens, plan=plan)
    ratio = frame_shape(rng, scene, args.width, lens, mechanism)
    col = bpy.data.collections[randomize.COLLECTION]
    field = json.loads(scene["field_meta"])
    info["barge_light"] = extras.light_barge(rng, col, field)
    info["look"]["view"] = extras.camera_response(rng, scene)
    info["view"], info["phase"] = plan.view, plan.phase
    info["loose"] = extras.loose_things(rng, col, plan, info["camera"])
    info["people_near"] = extras.field_crew(rng, col, plan, info["camera"])
    robots = [
        build_robot(plan.spec(r), k + 1, (r["x"], r["y"], r["lift"]), r["yaw"])
        for k, r in enumerate(info["robots"])
    ]
    info["own_mechanism"] = extras.own_mechanism(rng, col, info["camera"], ratio) if mechanism else []
    info["guard"] = bool(rng.random() < plan.guard)
    if info["guard"]:
        extras.clear_guard(rng, col, info["camera"])
    info["arranged"] = randomize.arrange(seed, plan, info, robots)
    times.append(time.perf_counter())
    info["exposure"] = randomize.auto_expose(seed)
    times.append(time.perf_counter())

    r = scene.render
    r.resolution_percentage = 100 * SCALE
    scratch = str(args.out / f"{seed:06d}_tmp{os.getpid()}.exr")
    labels.tag_covers(scene)
    index = labels.render_index(scene, scratch)
    whole = np.zeros_like(index)
    for robot in robots:
        if (index == robot["robot_id"]).any():
            alone = labels.render_alone(scene, scratch, robot)
            whole |= (alone == robot["robot_id"]).astype(int) << (robot["robot_id"] - 1)
    r.resolution_percentage = 100
    info["reef_top_px640"] = {}
    for name, value in REEF_TOPS.items():
        seen = index == value
        info["reef_top_px640"][name.rsplit("_", 1)[1]] = int(seen.sum() / (index.shape[1] / 640) ** 2)
        index[seen] = labels.COVERS["field"]
    write_gray(args.out / f"{seed:06d}_id.png", index)
    write_gray(args.out / f"{seed:06d}_whole.png", whole)
    times.append(time.perf_counter())

    info["motion"] = extras.set_motion(rng, scene, robots, extras.FAST if lens in lenses.NAMES else extras.SHUTTERS)
    r.image_settings.media_type = "IMAGE"
    r.image_settings.file_format, r.image_settings.color_mode, r.image_settings.color_depth = "PNG", "RGB", "8"
    r.filepath = str(args.out / f"{seed:06d}.png")
    bpy.ops.render.render(write_still=True)
    if not Path(r.filepath).exists():
        raise SystemExit(f"{seed}: render was interrupted")
    times.append(time.perf_counter())

    for spawn, robot in zip(info["robots"], robots):
        spawn["id"], spawn["label"] = robot["robot_id"], robot["label"]
        spawn["superstructure"] = robot["root"]["superstructure"]
        remove_robot(robot)
    extras.clear_motion()
    info["seconds"] = dict(zip(("setup", "meter", "index", "render"), np.diff(times).round(2).tolist()))
    info["seconds"]["total"] = round(time.perf_counter() - times[0], 2)
    # The JSON is written last and marks the seed as finished.
    (args.out / f"{seed:06d}.json").write_text(json.dumps(info, default=float))
    return info


def main():
    args = parse()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(randomize.FIELD_BLEND))
    scene = randomize.render_settings(args.width, 468, args.samples)
    if args.device == "gpu":
        randomize.use_gpu()
    # Counted to report how often the coloured reef tops are in view, then removed from the saved map.
    for name, value in REEF_TOPS.items():
        if name in bpy.data.objects:
            bpy.data.objects[name].pass_index = value
    for seed in seeds_of(args.seeds):
        if args.deadline and time.time() > args.deadline:
            print("DEADLINE", seed, flush=True)
            break
        if (args.out / f"{seed:06d}.json").exists():
            continue
        info = render_one(seed, args, scene)
        print("DONE", seed, info["seconds"], info["camera"]["lens"], info["arena"]["venue"], len(info["robots"]), flush=True)


main()
