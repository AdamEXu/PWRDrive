"""Build many robots without rendering and check bumpers against the rules and the label contract.

<Blender> -b --factory-startup --python-exit-code 1 -P robots/check_robots.py -- --count 120
"""

import argparse
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from robot import build_robot, remove_robot
from spec import IN, SUPERSTRUCTURES, sample_spec

CLOTH_SLACK = 0.012


def sunk_fraction(cover, decal):
    """Share of decal face centres that lie under the cloth, found by casting rays from outside."""
    sunk = 0
    for face in decal.data.polygons:
        start = face.center + face.normal * 0.03
        hit, where, _, _ = cover.ray_cast(start, -face.normal, distance=0.06)
        sunk += hit and (where - face.center).dot(face.normal) > 0
    return sunk / len(decal.data.polygons)


def check(spec, info):
    problems = []
    cover, decals = info["bumpers"][0], info["bumpers"][1:]
    co = np.empty(len(cover.data.vertices) * 3, "f")
    cover.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    low, high = co.min(0), co.max(0)
    if low[2] < 0.02 or low[2] > 2.5 * IN + 0.001:
        problems.append(f"bottom at {low[2] / IN:.2f} in")
    if high[2] < 5.75 * IN - 0.001 or high[2] > 7.5 * IN:
        problems.append(f"top at {high[2] / IN:.2f} in")
    for axis, size in ((0, spec["length"]), (1, spec["width"])):
        for reach in (high[axis], -low[axis]):
            depth = reach - size / 2
            if not 2.5 * IN < depth < 4 * IN + CLOTH_SLACK:
                problems.append(f"depth {depth / IN:.2f} in")
    for obj in info["bumpers"]:
        if obj.pass_index != info["robot_id"] or not obj["bumper"]:
            problems.append(f"{obj.name} is not tagged")
    for obj in info["parts"]:
        if obj.pass_index:
            problems.append(f"{obj.name} is tagged as bumper")
    for decal in decals:
        sunk = sunk_fraction(cover, decal)
        if sunk > 0.02:
            problems.append(f"{decal.name} is {sunk:.1%} under the cloth")
    sides = {side for side, _ in info["numbers"]}
    if len(sides) < 3:
        problems.append(f"numbers on {sorted(sides)} only")
    if not 10_000 < info["faces"] < 70_000:
        problems.append(f"{info['faces']} faces")
    return problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=120)
    parser.add_argument("--first-seed", type=int, default=0)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    failed, faces = 0, []
    for i in range(args.count):
        spec = sample_spec(args.first_seed + i, superstructure=SUPERSTRUCTURES[i % len(SUPERSTRUCTURES)])
        info = build_robot(spec, robot_id=1 + i % 6)
        problems = check(spec, info)
        faces.append(info["faces"])
        if problems:
            failed += 1
            print(
                f"CHECK seed {spec['seed']} {spec['bumper']['layout']} {spec['number']['font']}: {'; '.join(problems)}"
            )
        remove_robot(info)
    left = len(bpy.data.objects) + len(bpy.data.meshes) + len(bpy.data.materials)
    print(
        f"CHECK {args.count - failed}/{args.count} passed, faces {min(faces)}-{max(faces)}, {left} datablocks left over"
    )
    if failed or left:
        raise SystemExit(1)


main()
