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
from spec import IN, SUPERSTRUCTURES, broaden, footprint, sample_spec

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
    for obj in info["parts"]:
        if obj.pass_index:
            problems.append(f"{obj.name} is tagged as bumper")
    if spec["cart"]:
        lowest = min(v.co.z for o in info["parts"] for v in o.data.vertices) + info["root"].location.z
        if not -0.02 < lowest < 0.01:
            problems.append(f"cart stands at {lowest:.3f} m")
    outlined = spec["number"].get("edge", "plain") != "plain"
    if not 5_000 < info["faces"] < (120_000 if outlined else 90_000):
        problems.append(f"{info['faces']} faces")
    if not spec["bumpers_on"]:
        return problems + ["bumpers on a bare robot"] * bool(info["bumpers"])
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
    for decal in decals:
        sunk = sunk_fraction(cover, decal)
        if sunk > 0.02:
            problems.append(f"{decal.name} is {sunk:.1%} under the cloth")
    sides = {side for side, _ in info["numbers"]}
    if len(sides) < 3:
        problems.append(f"numbers on {sorted(sides)} only")
    return problems


def check_covers(spec, info):
    """Front covers must stay inside the footprint that robots are placed by."""
    if spec["cart"] or "elevator" in spec["superstructure"] or "arm" in spec["superstructure"]:
        return []
    front, *_ = footprint(spec)
    out = max(v.co.x for o in info["parts"] for v in o.data.vertices if v.co.z < 0.3)
    return [f"sticks out {out - front:.2f} m too far"] if out > front + 0.06 else []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=120)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--broad", action="store_true", help="also draw from the wider fabrics and number styles")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    failed, faces = 0, []
    for i in range(args.count):
        spec = sample_spec(args.first_seed + i, superstructure=SUPERSTRUCTURES[i % len(SUPERSTRUCTURES)], cart=i % 5 == 0, bumpers_on=i % 10 != 5)
        if args.broad:
            broaden(spec)
        info = build_robot(spec, robot_id=1 + i % 6)
        problems = check(spec, info) + check_covers(spec, info)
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
