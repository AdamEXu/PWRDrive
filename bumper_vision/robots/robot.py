"""Build and remove whole robots.

    info = build_robot(sample_spec(seed, alliance="red"), robot_id=3, location=(x, y, 0), heading=0.4)

Real scale in metres, origin on the floor at the frame centre, +X forward, +Z up.
robot_id (1 and up) becomes the pass index of every bumper object; everything else stays 0.
"""

import math

import bpy
import numpy as np

import bumpers
import cart
import chassis
import materials
import superstructures
from mesh import MeshBuilder


def build_robot(spec, robot_id, location=(0, 0, 0), heading=0.0, collection=None):
    if robot_id < 1:
        raise ValueError("robot_id must be at least 1; 0 means 'not a bumper'")
    name = f"robot{robot_id:02d}"
    own = bpy.data.collections.new(name)
    (collection or bpy.context.scene.collection).children.link(own)
    root = bpy.data.objects.new(name, None)
    root.empty_display_size = 0.2
    own.objects.link(root)

    look, body, skin = (np.random.default_rng((spec["seed"], k)) for k in range(3))
    palette = materials.robot_palette(name, look)
    mb = MeshBuilder()
    chassis.build_chassis(mb, spec, body)
    superstructures.build_superstructure(mb, spec, body)
    if spec["cart"]:
        cart.build_cart(mb, spec, body)
    parts = mb.finish(name, palette, own, root)
    for obj in parts:
        if obj.data.materials[0] in (palette["clear"], palette["smoke"]):
            obj["see_through"] = True
    for key, mat in palette.items():
        if key not in mb.parts:
            bpy.data.materials.remove(mat)
    covers, detail = [], {"pieces": 0, "numbers": []}
    if spec["bumpers_on"]:
        covers, detail = bumpers.build_bumpers(spec, skin, robot_id, own, root)

    root["robot_id"] = robot_id
    root["alliance"] = spec["alliance"]
    root["superstructure"] = spec["superstructure"]
    root["team_number"] = spec["number"]["text"]
    lift = spec["cart"]["height"] if spec["cart"] else 0.0
    root.location = (location[0], location[1], location[2] + lift)
    root.rotation_euler = (0, 0, heading)
    return {
        "root": root,
        "collection": own,
        "bumpers": covers,
        "parts": parts,
        "robot_id": robot_id,
        "label": f"{spec['alliance']}_bumper",
        "reach": math.hypot(spec["length"] / 2, spec["width"] / 2) + spec["bumper"]["depth"],
        "faces": sum(len(o.data.polygons) for o in covers + parts),
        **detail,
    }


def remove_robot(info):
    for obj in list(info["collection"].objects):
        data = obj.data
        mats = list(data.materials) if data else []
        bpy.data.objects.remove(obj)
        if data and data.users == 0:
            bpy.data.meshes.remove(data)
        for mat in mats:
            if mat and mat.users == 0:
                bpy.data.materials.remove(mat)
    bpy.data.collections.remove(info["collection"])
