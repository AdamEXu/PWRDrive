"""Per-robot bumper masks and boxes from the Cycles object index pass."""

import os

import bpy
import numpy as np


def render_index(scene, path):
    """Render a one-sample index map (H x W ints, 0 = not bumper) with the current camera.

    Kept separate from the beauty render because motion blur, depth of field and antialiasing
    would make the index noisy. Objects with a true "see_through" property (clear panels) are left
    out, because a person can see and label a bumper behind them.
    """
    import OpenImageIO as oiio

    layer = bpy.context.view_layer
    panels = [o for o in scene.objects if o.get("see_through") and not o.hide_render]
    render, cycles, camera = scene.render, scene.cycles, scene.camera.data
    image = render.image_settings
    saved = [
        (render, "filepath"),
        (render, "use_motion_blur"),
        (render, "use_compositing"),
        (cycles, "samples"),
        (cycles, "use_denoising"),
        (cycles, "use_adaptive_sampling"),
        (cycles, "filter_width"),
        (camera.dof, "use_dof"),
        (layer, "use_pass_object_index"),
        (image, "file_format"),
        (image, "color_depth"),
    ]
    if hasattr(image, "media_type"):
        saved.insert(-2, (image, "media_type"))
    saved = [(owner, key, getattr(owner, key)) for owner, key in saved]
    render.filepath = path
    render.use_motion_blur = render.use_compositing = False
    cycles.samples, cycles.use_denoising, cycles.use_adaptive_sampling = 1, False, False
    cycles.filter_width = 0.01
    camera.dof.use_dof = False
    layer.use_pass_object_index = True
    for obj in panels:
        obj.hide_render = True
    if hasattr(image, "media_type"):
        image.media_type = "MULTI_LAYER_IMAGE"
    image.file_format, image.color_depth = "OPEN_EXR_MULTILAYER", "32"
    try:
        bpy.ops.render.render(write_still=True)
    finally:
        for obj in panels:
            obj.hide_render = False
        for owner, key, value in saved:
            setattr(owner, key, value)

    source = oiio.ImageInput.open(path)
    part = 0
    while not any("Object Index" in name for name in source.spec().channelnames):
        part += 1
        if not source.seek_subimage(part, 0):
            raise RuntimeError("no object index pass in the render")
    channel = next(i for i, name in enumerate(source.spec().channelnames) if "Object Index" in name)
    pixels = source.read_image(part, 0, channel, channel + 1, "float")
    source.close()
    os.remove(path)
    return np.rint(pixels[..., 0]).astype(int)


def boxes(index, infos, min_pixels=1):
    """Tight (x0, y0, x1, y1) pixel boxes, exclusive at the far edge, one per robot with visible bumper."""
    out = []
    for info in infos:
        ys, xs = np.nonzero(index == info["robot_id"])
        if len(xs) >= min_pixels:
            box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            out.append({"robot_id": info["robot_id"], "label": info["label"], "box": box, "pixels": len(xs)})
    return out
