"""Things the field scene lacks: lit barge, the camera robot's own mechanism, and motion blur.

Runs inside Blender with scenes/ and robots/ on sys.path.
"""

import math

import arena
import bpy
import field_materials as M
import match
import materials
from mathutils import Matrix, Quaternion, Vector
from mesh import MeshBuilder

RED, BLUE = (1.0, 0.03, 0.025), (0.015, 0.10, 1.0)
WIRES = ("black", "black", "red", "yellow", "green", "white", "accent")


def light_barge(rng, col, field):
    """Alliance-coloured light strips along the truss, with their glow on the carpet."""
    if rng.random() > 0.6:
        return None
    strength = float(rng.uniform(1.5, 9))
    middle_x, middle_y = field["length"] / 2, field["width"] / 2
    for color, sign in ((RED, -1), (BLUE, 1)):
        glow = M.emissive(f"RND_barge_{sign}", color, strength)
        boxes = arena.Boxes()
        height = rng.uniform(0.12, 0.24)
        for x_sign in (-1, 1):
            boxes.add((middle_x + x_sign * 0.50, middle_y + sign * 2.1, 1.95), (0.012, 3.1, height))
        boxes.build("RND_barge_glow", [glow], col)
        arena.area_light("RND_barge_spill", color, strength * float(rng.uniform(4, 16)), (0.9, 3.0), (middle_x, middle_y + sign * 2.1, 1.56), Matrix.Identity(4), col, visible=False)
    return strength


def camera_response(rng, scene):
    """Bumpers keep the deep colours of real footage only under the Standard and Filmic curves, not AgX."""
    view = scene.view_settings
    view.look = "None"
    view.view_transform = "Standard" if rng.random() < 0.8 else "Filmic"
    if view.view_transform == "Filmic":
        view.look = "High Contrast"
    carpet = bpy.data.materials["carpet"].node_tree.nodes
    carpet["carpet_tone"].outputs[0].default_value = float(rng.uniform(0.014, 0.045))
    return view.view_transform


def field_crew(rng, col, plan, camera):
    """People around the robots before and after a match, often close to the lens and in front of bumpers."""
    if rng.random() > 0.2:
        return 0
    people = arena.People(col, rng)
    half = math.radians(camera["hfov_deg"]) / 2
    placed = 0
    for _ in range(int(rng.integers(2, 9))):
        distance = rng.uniform(0.8, 5.5)
        bearing = camera["yaw"] + rng.uniform(-0.95, 0.95) * half
        x, y = camera["x"] + distance * math.cos(bearing), camera["y"] + distance * math.sin(bearing)
        spot = match.rectangle(x, y, 0, 0.22, 0.22, 0.22)
        if not plan.fits_field(spot):
            continue
        plan.polys.append(spot)
        people.place(str(rng.choice(("stand", "walk", "crouch", "hip"))), x, y, 0, rng.uniform(0, 6.28), None, True)
        placed += 1
    return placed


def _chain(mb, x, z, y0, y1, pitch=0.0127):
    for i in range(int((y1 - y0) / pitch)):
        y = y0 + i * pitch
        mb.cylinder("black", (x - 0.005, y, z), (x + 0.005, y, z), 0.0052, 8)
        mb.beam("steel", (x - 0.004, y, z), (x - 0.004, y + pitch, z), 0.0015, 0.008, (0, 0, 1))


def _upright(mb, rng, side, edge):
    """Elevator or arm upright beside the lens. edge is tan(half field of view)."""
    depth = rng.uniform(0.10, 0.28)
    x = side * depth * edge * rng.uniform(0.55, 0.95)
    width, thick = rng.choice((0.0254, 0.0508)), rng.choice((0.0254, 0.0508))
    lean = rng.normal(0, 0.05)
    key = str(rng.choice(("holes", "alu", "structure")))
    reach = 0.7
    with mb.at((x, 0, -depth), Matrix.Rotation(lean, 4, "Z")):
        mb.beam(key, (0, -reach, 0), (0, reach, 0), width, thick, (0, 0, 1))
        if rng.random() < 0.55:
            _chain(mb, -side * (width / 2 + 0.012), 0.0, -0.45, 0.45)
        if rng.random() < 0.5:
            offset = -side * (width / 2 + rng.uniform(0.02, 0.05))
            mb.beam("holes", (offset, -reach, -0.05), (offset, reach, -0.05), 0.0254, 0.0254, (0, 0, 1))
        for _ in range(int(rng.integers(0, 4))):
            y = rng.uniform(-0.3, 0.3)
            mb.box(str(rng.choice(("black", "white", "print"))), (-side * width / 2, y, 0.01), (0.02, 0.012, thick))


def _crossbar(mb, rng, edge_y):
    depth = rng.uniform(0.12, 0.35)
    y = rng.choice((-1, 1, 1)) * depth * edge_y * rng.uniform(0.55, 1.0)
    mb.beam(str(rng.choice(("holes", "alu", "structure", "black"))), (-0.8, y, -depth), (0.8, y + rng.normal(0, 0.03), -depth), 0.0254, 0.0254)
    for _ in range(int(rng.integers(0, 4))):
        x, r = rng.uniform(-0.2, 0.2), rng.uniform(0.018, 0.04)
        mb.cylinder(str(rng.choice(("wheel_a", "wheel_b", "rubber"))), (x, y - 0.03, -depth), (x, y - 0.005, -depth), r, 20)


def _cables(mb, rng, edge):
    for _ in range(int(rng.integers(1, 4))):
        depth = rng.uniform(0.08, 0.3)
        x = rng.uniform(-0.9, 0.9) * depth * edge
        spine = [(x + rng.normal(0, 0.012), y, -depth + rng.normal(0, 0.01)) for y in (-0.5, -0.15, 0.0, 0.15, 0.5)]
        for _ in range(int(rng.integers(1, 5))):
            jitter = rng.normal(0, 0.003, 3)
            mb.tube(str(rng.choice(WIRES)), [tuple(a + b for a, b in zip(p, jitter)) for p in spine], rng.uniform(0.0012, 0.0035), 6, 6)


def _panel(mb, rng, edge):
    depth = rng.uniform(0.15, 0.35)
    x, y = rng.uniform(-0.5, 0.5) * depth * edge, rng.uniform(-0.04, 0.08)
    w, h = rng.uniform(0.08, 0.3), rng.uniform(0.06, 0.2)
    mb.plate("clear", [(-w, -h), (w, -h), (w, h), (-w, h)], (x, y, -depth), (1, 0, 0), (0, 1, 0), 0.004)


def _deck(mb, rng, edge_y):
    """The robot's own frame rail and wiring along the bottom of the picture."""
    depth = rng.uniform(0.12, 0.3)
    y = -depth * edge_y * rng.uniform(0.75, 1.0)
    mb.beam(str(rng.choice(("holes", "alu"))), (-0.9, y, -depth), (0.9, y, -depth), 0.0254, 0.0508)
    for _ in range(int(rng.integers(2, 9))):
        a = (rng.uniform(-0.3, 0.3), y + 0.01, -depth + rng.uniform(0, 0.05))
        b = (a[0] + rng.normal(0, 0.15), y + rng.uniform(0.0, 0.02), a[2])
        mb.tube(str(rng.choice(WIRES)), [a, (a[0] * 0.6 + b[0] * 0.4, y + rng.uniform(0.015, 0.04), a[2]), b], rng.uniform(0.0015, 0.003), 6, 6)


def own_mechanism(rng, col, camera_info, aspect):
    """Parts of the camera robot that stand between the lens and the field. They move with the camera."""
    camera = bpy.context.scene.camera
    half = math.radians(min(camera_info["hfov_deg"], 125)) / 2
    edge = math.tan(half)
    edge_y = math.tan(min(half / aspect, 1.0))
    mb = MeshBuilder()
    names = []
    sides = [(-1, 1), (-1,), (1,)][int(rng.choice(3, p=(0.5, 0.25, 0.25)))]
    for side in sides:
        _upright(mb, rng, side, edge)
        names.append("upright")
    for name, chance, build in (
        ("crossbar", 0.45, lambda: _crossbar(mb, rng, edge_y)),
        ("cables", 0.6, lambda: _cables(mb, rng, edge)),
        ("panel", 0.3, lambda: _panel(mb, rng, edge)),
        ("deck", 0.5, lambda: _deck(mb, rng, edge_y)),
    ):
        if rng.random() < chance:
            build()
            names.append(name)
    palette = materials.robot_palette("RND_own", rng)
    objects = mb.finish("RND_own", palette, col, None)
    for obj in objects:
        obj.parent = camera
        if obj.data.materials[0] == palette["clear"]:
            obj["see_through"] = True
    for key, mat in palette.items():
        if key not in mb.parts:
            bpy.data.materials.remove(mat)
    return names


def _sweep(obj, matrix, shift, axis, angle):
    """Key obj so that it travels `shift` and turns `angle` about `axis` across one full shutter."""
    location, rotation, _ = matrix.decompose()
    obj.rotation_mode = "QUATERNION"
    for frame, sign in ((0, -1), (2, 1)):
        obj.location = location + sign * shift
        obj.rotation_quaternion = Quaternion(axis, sign * angle) @ rotation
        obj.keyframe_insert("location", frame=frame)
        obj.keyframe_insert("rotation_quaternion", frame=frame)


def set_motion(rng, scene, robots):
    """Camera and robot motion during the exposure. Sharp poses stay exactly at frame 1."""
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    scene.frame_set(1)
    bpy.context.view_layer.update()
    shutter = 1 / float(rng.choice((60, 100, 120, 200, 400), p=(0.12, 0.2, 0.28, 0.25, 0.15)))
    spin = 0.0 if rng.random() < 0.4 else float(rng.choice((-1, 1)) * min(rng.exponential(85), 400))
    speed, heading = float(rng.uniform(0, 3.0)), float(rng.uniform(0, 2 * math.pi))
    shake = float(rng.normal(0, 8))
    camera = scene.camera
    z = Vector((0, 0, 1))
    side = camera.matrix_world.to_3x3() @ Vector((1, 0, 0))
    turn = Quaternion(z, math.radians(spin) * shutter) @ Quaternion(side, math.radians(shake) * shutter)
    shift = Vector((math.cos(heading), math.sin(heading), 0)) * speed * shutter
    _sweep(camera, camera.matrix_world.copy(), shift, *turn.to_axis_angle())
    for info in robots:
        if rng.random() < 0.4:
            continue
        v, d = rng.uniform(0.3, 4.0) * shutter, rng.uniform(0, 2 * math.pi)
        _sweep(info["root"], info["root"].matrix_world.copy(), Vector((math.cos(d) * v, math.sin(d) * v, 0)), z, math.radians(rng.normal(0, 130)) * shutter)
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 1.0
    scene.render.motion_blur_position = "CENTER"
    scene.frame_set(1)
    return {"shutter_s": shutter, "spin_deg_s": spin, "shake_deg_s": shake, "speed_m_s": speed}


def clear_motion():
    for action in list(bpy.data.actions):
        bpy.data.actions.remove(action)
