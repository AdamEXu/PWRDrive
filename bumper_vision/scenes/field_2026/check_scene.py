"""Checks: all 32 AprilTags against the WPILib map, poses and FUEL without overlaps, labels through clear panels.

    <Blender> -b --factory-startup --python-exit-code 1 -P scenes/field_2026/check_scene.py -- runs/field_2026/tags
    uv run --no-project --with opencv-python-headless --with numpy scenes/field_2026/check_tags.py runs/field_2026/tags

The first command also photographs every tag square-on; the second reads their ids and measures their centres.
"""

import json
import math
import os
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / d) for d in ("render", "scenes", "robots")]
import labels
from field_2026 import layout, match, randomize
from robot import build_robot, remove_robot
from spec import sample_spec

TAG_MAP = ROOT.parent / "assets/field/2026-rebuilt-welded.json"
TAG_VIEW, TAG_PIXELS = 0.30, 240


def photograph_tags(out):
    """Orthographic view of each tag from 5 cm in front, centred on its WPILib pose."""
    out.mkdir(parents=True, exist_ok=True)
    scene = randomize.render_settings(TAG_PIXELS, TAG_PIXELS, 4)
    randomize.use_gpu()
    scene.view_settings.view_transform = "Standard"
    data = bpy.data.cameras.new("tag")
    data.type, data.ortho_scale, data.clip_start, data.clip_end = "ORTHO", TAG_VIEW, 0.001, 0.12
    camera = bpy.data.objects.new("tag", data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    world = scene.world = bpy.data.worlds.new("tag")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
    errors = {}
    vertices = bpy.data.objects["FIELD_tag_black"].data.vertices
    co = np.empty(len(vertices) * 3, np.float32)
    vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    for tag in json.loads(TAG_MAP.read_text())["tags"]:
        t, q = tag["pose"]["translation"], tag["pose"]["rotation"]["quaternion"]
        centre = Vector((t["x"], t["y"], t["z"]))
        normal = Quaternion((q["W"], q["X"], q["Y"], q["Z"])) @ Vector((1, 0, 0))
        ahead = (co - np.array(centre)) @ np.array(normal)
        # The back of a trench tag is another tag 75 mm behind it.
        near = (np.linalg.norm(co - np.array(centre), axis=1) < 0.12) & (np.abs(ahead) < 0.04)
        errors[tag["ID"]] = float(np.abs(ahead[near]).max())
        camera.matrix_world = Matrix.Translation(centre + normal * 0.05) @ normal.to_track_quat("Z", "Y").to_matrix().to_4x4()
        scene.render.filepath = str(out / f"{tag['ID']:02d}.png")
        bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(camera)
    return errors


def check_poses(seeds):
    """No robot, camera or ball may overlap anything it should not."""
    totals = {"robots": 0, "fuel": [], "biggest_pile": 0, "camera_z": [], "hides": {}}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        field = json.loads(bpy.context.scene["field_meta"])
        space, plan = randomize.Space(field), match.Plan(seed)
        lens, view = (("gopro", 110.0), ("b0495", 80.0), ("b0495_wide", 120.0))[seed % 3]
        x, y, z, yaw, *_ = plan.camera(rng, space, lens)
        camera = {"x": x, "y": y, "z": z, "yaw": yaw, "hfov_deg": view}
        robots = plan.robots(rng, space, camera)
        points, counts = randomize.fuel.scatter(rng, space, field["staged"]["fuel"])
        solids = [*layout.solid(), *layout.depots()]
        footprints = [plan.polys[len(solids)]] + [match.rectangle(r["x"], r["y"], r["yaw"], *plan.size(r)) for r in robots]
        low = [p for p in plan.polys if any(p is q for q in space.low)]
        assert len(plan.polys) == len(solids) + len(low) + len(footprints) + len(plan.people), seed
        if plan.hide in ("robot", "structure"):
            blockers = [(p, match.TALL) for p in layout.tall()] + [(p, match.BUMP) for p in layout.bumps()]
            others = [(p, match.BODY) for p in footprints[1:]]
            shares = [match.hidden_share(camera, p, blockers + [o for o in others if o[0] is not p]) for p in footprints[1:]]
            met = any(match.HIDDEN[0] <= s <= match.HIDDEN[1] for s in shares)
            totals["hides"].setdefault(plan.hide, []).append(met)
        for i, a in enumerate(footprints):
            assert all(match.gap(a, b) > 0 for b in (*solids, *footprints[i + 1 :])), (seed, i)
        for arm in space.low:
            assert z <= match.LOW_CAMERA or match.gap(footprints[0], arm) > 0, seed
            assert all(match.gap(poly, arm) > 0 for poly in footprints[1:]), seed
        d = np.linalg.norm(points[:, None] - points[None], axis=2) + 9 * np.eye(len(points))
        loose = points[: counts["fuel_floor"]]
        assert d[: len(loose), : len(loose)].min(initial=9) > 2 * layout.FUEL_RADIUS - 0.004, (seed, d.min())
        for poly in footprints:
            assert layout.outside(loose[:, :2], poly).min(initial=9) > layout.FUEL_RADIUS - 1e-6, seed
        totals["robots"] += len(robots)
        totals["fuel"].append(counts["fuel_floor"])
        totals["biggest_pile"] = max(totals["biggest_pile"], counts["fuel_biggest_pile"])
        totals["camera_z"].append(z)
    totals["hides"] = {k: f"{sum(v)}/{len(v)}" for k, v in totals["hides"].items()}
    totals["fuel"] = [int(v) for v in np.percentile(totals["fuel"], (0, 25, 50, 75, 100))]
    totals["camera_z"] = [round(float(v), 2) for v in np.percentile(totals["camera_z"], (0, 50, 100))]
    return totals


def check_labels():
    """Masks of a bumper behind the clear guardrail and of one in front, and of the field without robots."""
    scene = randomize.render_settings(640, 360, 4)
    randomize.use_gpu()
    randomize.setup(5, "normal", 0)
    col = bpy.data.collections[randomize.COLLECTION]
    for obj in list(col.objects):
        if obj.name.startswith(("RND_person", "RND_prop", "RND_fuel")):
            bpy.data.objects.remove(obj)
    robots = [build_robot(sample_spec(3, "red"), 1, (8.0, -0.9, 0), 0.3), build_robot(sample_spec(4, "blue"), 2, (9.2, 1.2, 0), 2.0)]
    camera = scene.camera
    camera.matrix_world = Matrix.Translation((8.6, 4.0, 0.45)) @ Vector((0, -1, -0.05)).to_track_quat("-Z", "Y").to_matrix().to_4x4()
    bpy.context.view_layer.update()
    path = os.path.join(tempfile.mkdtemp(), "index.exr")
    seen = labels.render_index(scene, path)
    clear = [o for o in scene.objects if o.get("see_through")]
    for obj in clear:
        obj["see_through"] = False
    shader_only = labels.render_index(scene, path)
    for obj in clear:
        obj["see_through"] = True
    for info in robots:
        remove_robot(info)
    empty = labels.render_index(scene, path)
    return {"behind_rail": int((seen == 1).sum()), "in_front": int((seen == 2).sum()), "shader_only": int((shader_only == 1).sum()), "field_alone": int((empty != 0).sum())}


def main():
    out = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
    bpy.ops.wm.open_mainfile(filepath=str(randomize.FIELD_BLEND))
    report = {"poses": check_poses(range(300)), "labels": check_labels()}
    bpy.ops.wm.open_mainfile(filepath=str(randomize.FIELD_BLEND))
    depth = photograph_tags(out)
    report["tag_depth_error_m"] = max(depth.values())
    print("CHECK_SCENE " + json.dumps(report))
    assert all(o.pass_index == 0 for o in bpy.data.objects)
    assert report["tag_depth_error_m"] < 0.01
    found = report["labels"]
    assert found["field_alone"] == 0 and min(found["behind_rail"], found["in_front"]) > 500
    # Dust and reflections hide part of the bumper from the shader alone; the see_through property does not.
    assert found["behind_rail"] >= found["shader_only"]


main()
