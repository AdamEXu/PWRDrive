"""Numeric checks: field scale against the WPILib tag map, lens projection, and labels seen through polycarbonate.

    <Blender> -b --factory-startup --python-exit-code 1 -P scenes/check_scene.py
"""

import json
import math
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import randomize as R

# Panel centres from WPILib k2025ReefscapeWelded: tag 10, 18, 3, 13.
TAGS = {10: (12.227434, 4.0259, 0.308102), 18: (3.6576, 4.0259, 0.308102), 3: (11.560810, 8.05561, 1.30175), 13: (0.851154, 7.39648, 1.4859)}
WIDTH, HEIGHT = 640, 360


def tag_error():
    """Distance from each published tag centre to the nearest black tag geometry."""
    mesh = bpy.data.objects["FIELD_black"].data
    co = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    errors = {}
    for tag, center in TAGS.items():
        near = co[np.linalg.norm(co - np.array(center), axis=1) < 0.14]
        # The printed "ID n" under the tag is black too, so use the top edge for height.
        middle = (near.min(0) + near.max(0)) / 2
        errors[tag] = math.dist((*middle[:2], near[:, 2].max() - 0.1651 / 2), center)
    return errors


def index_pass(scene):
    bpy.context.view_layer.use_pass_object_index = True
    folder = Path(tempfile.mkdtemp())
    scene.render.image_settings.media_type = "MULTI_LAYER_IMAGE"
    scene.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
    scene.render.filepath = str(folder / "pass.exr")
    bpy.ops.render.render(write_still=True)
    return folder / "pass.exr"


def read_index(path):
    import OpenImageIO as oiio

    buf = oiio.ImageInput.open(str(path))
    part = 0
    while buf.seek_subimage(part, 0):
        spec = buf.spec()
        for channel, name in enumerate(spec.channelnames):
            if "Index" in name:
                data = buf.read_image(part, 0, channel, channel + 1, "float").reshape(spec.height, spec.width)
                buf.close()
                return np.rint(data).astype(int)
        part += 1
    raise RuntimeError("no object index pass in the render")


def project(camera, obj, point):
    """Pixel of a world point, from the metadata that setup() returns."""
    p = obj.matrix_world.inverted() @ Vector(point)
    theta = math.atan2(math.hypot(p.x, p.y), -p.z)
    f = camera["focal_mm"]
    r = 2 * f * math.tan(theta / 2) if camera["projection"] == "stereographic" else f * math.tan(theta)
    phi = math.atan2(p.y, p.x)
    scale = WIDTH / camera["sensor_mm"]
    return WIDTH / 2 + r * math.cos(phi) * scale, HEIGHT / 2 - r * math.sin(phi) * scale


def main():
    bpy.ops.wm.open_mainfile(filepath=str(R.FIELD_BLEND))
    scene = R.render_settings(WIDTH, HEIGHT, 8)
    R.use_gpu()
    report = {"tag_error_m": tag_error()}
    for lens in ("normal", "wide", "gopro"):
        info = R.setup(11, lens, 0)
        col = bpy.data.collections[R.COLLECTION]
        for obj in list(col.objects):
            if obj.name.startswith(("RND_person", "RND_prop", "RND_coral", "RND_algae")):
                bpy.data.objects.remove(obj)
        cam = scene.camera
        cam.location = (3.6, 1.5, 0.45)
        cam.rotation_euler = (math.radians(86), 0, math.radians(180))
        bpy.context.view_layer.update()
        points = [(3.3, -0.45, 0.28), (3.75, -0.45, 0.30), (3.0, -0.45, 0.28), (3.9, 0.4, 0.3)]
        ball = bpy.data.objects["PROTO_algae"].data
        for i, point in enumerate(points):
            obj = bpy.data.objects.new(f"RND_ball_{i}", ball)
            obj.location, obj.scale, obj.pass_index = point, (0.2, 0.2, 0.2), i + 1
            col.objects.link(obj)
        bpy.context.view_layer.update()
        index = read_index(index_pass(scene))
        rows = []
        for i, point in enumerate(points):
            u, v = project(info["camera"], cam, point)
            ys, xs = np.nonzero(index == i + 1)
            if not 8 < u < WIDTH - 8:
                continue
            found = (float((xs.min() + xs.max() + 1) / 2), float((ys.min() + ys.max() + 1) / 2)) if len(xs) else None
            rows.append({"behind_glass": point[1] < 0, "pixels": len(xs), "error_px": round(math.dist((u, v), found), 2) if found else None})
        report[lens] = rows
    print("CHECK_SCENE " + json.dumps(report))
    assert all(e < 0.03 for e in report["tag_error_m"].values()), "field does not match the WPILib tag map"
    for lens in ("normal", "wide", "gopro"):
        assert report[lens] and all(r["pixels"] and r["error_px"] < 2 for r in report[lens]), lens


main()
