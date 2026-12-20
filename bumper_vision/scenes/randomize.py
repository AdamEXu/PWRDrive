"""Randomize the REEFSCAPE scene. Import inside Blender after opening data/field/field.blend.

    import randomize
    info = randomize.setup(seed)      # rebuilds everything that varies; same seed, same scene
    ... place robots at info["robots"] (x, y, yaw, alliance) ...
    randomize.auto_expose(seed)       # after the robots are in

Frame: WPILib blue origin, metres, Z up. See scenes/README.md.
"""

import json
import math
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arena
import field_materials as M
import lenses

ROOT = Path(__file__).resolve().parents[1]
FIELD_BLEND = ROOT / "data/field/field.blend"
COLLECTION = "RND"
SENSOR_MM = 36.0
REEF_RADIUS = 0.96
ROBOT_RADIUS = 0.68
CORAL_RADIUS, CORAL_LENGTH, ALGAE_RADIUS = 0.05715, 0.301625, 0.2032


def use_gpu():
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("METAL", "OPTIX", "CUDA", "HIP"):
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue
        prefs.refresh_devices()
        for device in prefs.devices:
            device.use = device.type == backend
        if any(d.use for d in prefs.devices):
            bpy.context.scene.cycles.device = "GPU"
            return backend
    bpy.context.scene.cycles.device = "CPU"
    return "CPU"


def render_settings(width=960, height=540, samples=64):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_depth = "8"
    c = scene.cycles
    c.samples, c.use_adaptive_sampling, c.adaptive_threshold = samples, True, 0.05
    c.use_denoising = True
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces = 8, 2, 3
    c.transmission_bounces, c.transparent_max_bounces = 3, 24
    c.caustics_reflective = c.caustics_refractive = False
    c.sample_clamp_indirect = 4.0
    # Passes ignore surfaces more transparent than this, so labels see through polycarbonate and nets.
    bpy.context.view_layer.pass_alpha_threshold = 0.5
    return scene


def ensure_world(scene):
    world = bpy.data.worlds.get("RND_world")
    if world:
        scene.world = world
        return
    world = scene.world = bpy.data.worlds.new("RND_world")
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputWorld")
    mix = nodes.new("ShaderNodeMixShader")
    mix.name = "env_mix"
    ambient = nodes.new("ShaderNodeBackground")
    ambient.inputs["Strength"].default_value = 0.0
    background = nodes.new("ShaderNodeBackground")
    background.name = "env_bg"
    env = nodes.new("ShaderNodeTexEnvironment")
    env.name = "env"
    mapping = nodes.new("ShaderNodeMapping")
    mapping.name = "env_map"
    coord = nodes.new("ShaderNodeTexCoord")
    links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], env.inputs["Vector"])
    links.new(env.outputs["Color"], background.inputs["Color"])
    links.new(ambient.outputs[0], mix.inputs[1])
    links.new(background.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], out.inputs["Surface"])


def clear():
    """Remove everything a previous setup() created."""
    col = bpy.data.collections.get(COLLECTION)
    if col:
        for obj in list(col.objects):
            bpy.data.objects.remove(obj)
        bpy.data.collections.remove(col)
    for blocks in (bpy.data.meshes, bpy.data.curves, bpy.data.lights, bpy.data.cameras, bpy.data.materials):
        for block in [b for b in blocks if b.name.startswith("RND_")]:
            blocks.remove(block)
    for image in [i for i in bpy.data.images if i.name.startswith("RND_") or (i.users == 0 and i.name != "Render Result")]:
        bpy.data.images.remove(image)


class Space:
    """2D free-space test for things standing on the carpet."""

    def __init__(self, field):
        self.L, self.W = field["length"], field["width"]
        self.round = [(x, y, REEF_RADIUS) for x, y in field["reefs"].values()] + [(self.L / 2, self.W / 2, 0.3)]
        self.taken = []
        self.cages = [(c["x"], c["y"], 0.12) for c in field["cages"]]

    def free(self, x, y, radius, cages=True):
        # The cut corners are the coral station faces.
        corner = min(x, self.L - x) / 1.755 + min(y, self.W - y) / 1.274
        inside = radius < x < self.L - radius and radius < y < self.W - radius and corner > 1 + radius / 1.03
        circles = self.round + self.taken + (self.cages if cages else [])
        return inside and all(math.hypot(x - cx, y - cy) > radius + r for cx, cy, r in circles)

    def take(self, x, y, radius):
        self.taken.append((x, y, radius))


def spherical_polynomial(focal):
    """Lens polynomial (radius in mm to angle) of a stereographic lens, close to a GoPro's Wide view."""
    return 1 / focal, 0.0, -1 / (12 * focal**3), 0.0


def free_camera_pose(rng, space, lens):
    for _ in range(500):
        x, y = rng.uniform(0.4, space.L - 0.4), rng.uniform(0.4, space.W - 0.4)
        if space.free(x, y, 0.42):
            break
    height = float(rng.triangular(0.18, 0.45, 1.05))
    if rng.random() < 0.8:
        target = rng.uniform(0.15, 0.85) * space.L, rng.uniform(0.15, 0.85) * space.W
        yaw = math.atan2(target[1] - y, target[0] - x) + rng.normal(0, 0.15)
    else:
        yaw = rng.uniform(-math.pi, math.pi)
    pitch = math.radians(float(np.clip(rng.normal(2, 8), -22, 22)))
    roll = math.radians(float(rng.normal(0, 1.8)))
    return x, y, height, yaw, pitch, roll


def make_camera(rng, col, space, field, lens, place=None):
    data = bpy.data.cameras.new("RND_camera")
    obj = bpy.data.objects.new("RND_camera", data)
    col.objects.link(obj)
    bpy.context.scene.camera = obj
    data.clip_start, data.clip_end = 0.02, 200
    data.sensor_fit, data.sensor_width = "HORIZONTAL", SENSOR_MM
    lens = lens or arena.pick(rng, ["normal", "normal", "wide", "gopro", "gopro"])
    model = lenses.sample(rng, lens) if lens in lenses.NAMES else None
    if model:
        hfov = lenses.horizontal_view(model)
    elif lens == "normal":
        hfov = rng.uniform(58, 82)
    elif lens == "wide":
        hfov = rng.uniform(82, 102)
    else:
        hfov = rng.uniform(108, 140)
    half = math.radians(hfov) / 2
    if lens == "gopro" or model:
        data.type = "PANO"
        data.panorama_type = "FISHEYE_LENS_POLYNOMIAL"
        if model:
            focal = model["focal_mm"]
            k1, k2, k3, k4 = model["polynomial"]
        else:
            focal = (SENSOR_MM / 2) / (2 * math.tan(half / 2))
            k1, k2, k3, k4 = spherical_polynomial(focal)
        data.fisheye_fov = math.radians(220)
        data.fisheye_polynomial_k0 = 0.0
        data.fisheye_polynomial_k1, data.fisheye_polynomial_k2 = -k1, -k2
        data.fisheye_polynomial_k3, data.fisheye_polynomial_k4 = -k3, -k4
    else:
        data.lens_unit = "FOV"
        data.angle = 2 * half
        focal = (SENSOR_MM / 2) / math.tan(half)

    x, y, height, yaw, pitch, roll = (place or free_camera_pose)(rng, space, lens)
    forward = Vector((math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)))
    look = forward.to_track_quat("-Z", "Y").to_matrix().to_4x4()
    obj.matrix_world = Matrix.Translation((x, y, height)) @ look @ Matrix.Rotation(roll, 4, "Z")
    return {
        "lens": lens,
        "hfov_deg": float(hfov),
        "focal_mm": float(focal),
        "sensor_mm": SENSOR_MM,
        "projection": "radial" if model else "stereographic" if lens == "gopro" else "pinhole",
        "distortion": model,
        "x": x,
        "y": y,
        "z": height,
        "yaw": yaw,
        "pitch": pitch,
        "roll": roll,
    }


def robot_spawns(rng, space, camera, count):
    """Free poses, mostly inside the view, for another script to put robots on."""
    spawns, alliances = [], ["red"] * 3 + ["blue"] * 3
    rng.shuffle(alliances)
    half = math.radians(camera["hfov_deg"]) / 2
    for _ in range(400):
        if len(spawns) == count:
            break
        distance = 1.0 + 8.5 * rng.beta(1.4, 2.2)
        bearing = camera["yaw"] + (rng.uniform(-0.95, 0.95) * half if rng.random() < 0.9 else rng.uniform(-math.pi, math.pi))
        x, y = camera["x"] + distance * math.cos(bearing), camera["y"] + distance * math.sin(bearing)
        if space.free(x, y, ROBOT_RADIUS):
            space.take(x, y, ROBOT_RADIUS)
            spawns.append({"x": x, "y": y, "yaw": float(rng.uniform(-math.pi, math.pi)), "alliance": str(alliances[len(spawns)]), "distance": distance})
    return spawns


def along(axis):
    return Vector(axis).to_track_quat("X", "Z").to_matrix().to_4x4()


def game_pieces(rng, col, space, field):
    coral, algae = bpy.data.objects["PROTO_coral"].data, bpy.data.objects["PROTO_algae"].data
    counts = {"coral_floor": 0, "coral_reef": 0, "algae_floor": 0, "algae_reef": 0}

    def put(kind, matrix, mesh):
        obj = bpy.data.objects.new(f"RND_{kind}", mesh)
        obj.matrix_world = matrix
        col.objects.link(obj)
        counts[kind] += 1

    if rng.random() < 0.35:
        for x, y, z in field["staged"]["coral_mark"]:
            if rng.random() < 0.7 and space.free(x, y, 0.22):
                put("coral_floor", Matrix.Translation((x, y, z)) @ along((0, 0, 1)), coral)
                put("algae_floor", Matrix.Translation((x, y, CORAL_LENGTH + ALGAE_RADIUS - 0.008)), algae)
                space.take(x, y, 0.22)
    for kind, mesh, most, radius in (("coral_floor", coral, 16, 0.17), ("algae_floor", algae, 9, 0.22)):
        for _ in range(int(rng.integers(0, most))):
            x, y = rng.uniform(0.3, space.L - 0.3), rng.uniform(0.3, space.W - 0.3)
            if not space.free(x, y, radius, cages=False):
                continue
            space.take(x, y, radius)
            yaw = rng.uniform(0, 2 * math.pi)
            if kind == "algae_floor":
                put(kind, Matrix.Translation((x, y, ALGAE_RADIUS)) @ Euler(rng.uniform(0, 6, 3)).to_matrix().to_4x4(), mesh)
            elif rng.random() < 0.12:
                put(kind, Matrix.Translation((x, y, CORAL_LENGTH / 2)) @ along((0, 0, 1)), mesh)
            else:
                put(kind, Matrix.Translation((x, y, CORAL_RADIUS)) @ along((math.cos(yaw), math.sin(yaw), 0)), mesh)
    fill = {a: rng.beta(0.9, 1.6) for a in ("red", "blue")}
    for slot in field["reef_coral"]:
        if rng.random() < fill[slot["alliance"]]:
            put("coral_reef", Matrix.Translation(slot["center"]) @ along(slot["axis"]), coral)
    left = rng.random()
    for center in field["staged"]["algae_reef"]:
        if rng.random() < left:
            put("algae_reef", Matrix.Translation(center), algae)
    return counts


def set_cages(rng):
    states = []
    for number in range(6):
        deep = bool(rng.random() < 0.35)
        for variant in ("shallow", "deep"):
            hidden = (variant == "deep") != deep
            for name in (f"CAGE_{number}_{variant}", f"CAGE_{number}_{variant}_chain"):
                obj = bpy.data.objects[name]
                obj.hide_render = obj.hide_viewport = hidden
        states.append("deep" if deep else "shallow")
    return states


def scuff_map(rng, field, width=3072):
    """Tyre marks and drag scuffs, thickest around the reefs and coral stations. 0.5 is clean carpet."""
    x0, y0, x1, y1 = M.CARPET_AREA
    scale = width / (x1 - x0)
    height = round((y1 - y0) * scale)
    dark = np.zeros(width * height, np.float32)
    busy = [*field["reefs"].values(), (0.9, 0.9), (0.9, field["width"] - 0.9), (field["length"] - 0.9, 0.9), (field["length"] - 0.9, field["width"] - 0.9)]
    for _ in range(int(rng.integers(700, 4500))):
        if rng.random() < 0.6:
            cx, cy = busy[int(rng.integers(len(busy)))]
            x, y = rng.normal(cx, 1.3), rng.normal(cy, 1.3)
        else:
            x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        # Most marks are short dashes, the rest long arcs.
        length, turn = (rng.uniform(0.08, 0.5), rng.normal(0, 1.5)) if rng.random() < 0.6 else (rng.exponential(1.3) + 0.3, rng.normal(0, 1.1))
        s = np.arange(0, length, 0.6 / scale)
        angle = rng.uniform(0, 2 * math.pi) + turn * s + rng.normal(0, 0.6) * s**2
        path = np.stack((x + np.cumsum(np.cos(angle)) * 0.6 / scale, y + np.cumsum(np.sin(angle)) * 0.6 / scale))
        across = np.stack((-np.sin(angle), np.cos(angle)))
        strength = rng.uniform(0.05, 0.40) * np.sin(np.pi * np.clip(s / length, 0.02, 0.98)) * (0.6 + 0.4 * np.sin(s * rng.uniform(8, 60)))
        wheel = rng.uniform(0.004, 0.016)
        # One wheel, or the pair of one side of a drivetrain.
        for offset in ((0.0,), (0.0, rng.uniform(0.45, 0.6)))[int(rng.random() < 0.45)]:
            px = path[:, None] + across[:, None] * (offset + rng.uniform(-wheel, wheel, (7, len(s))))
            u, v = ((px[0] - x0) * scale).astype(int), ((px[1] - y0) * scale).astype(int)
            ok = (u >= 0) & (u < width) & (v >= 0) & (v < height)
            np.add.at(dark, (v * width + u)[ok], np.broadcast_to(strength, u.shape)[ok])
    marks = 0.5 * np.exp(-dark)
    for _ in range(int(rng.integers(0, 60))):
        # Dropped paper, zip ties and lint show up as pale specks.
        u, v = int(rng.integers(0, width - 4)), int(rng.integers(0, height - 4))
        marks.reshape(height, width)[v : v + int(rng.integers(1, 4)), u : u + int(rng.integers(1, 4))] = 1.0
    rgba = np.ones((width * height, 4), np.float32)
    rgba[:, :3] = marks[:, None]
    image = bpy.data.images.new("RND_scuffs", width, height, is_data=True)
    image.pixels.foreach_set(rgba.ravel())
    return image


def wear_field(rng):
    """Vary what gets dirty or is bought in different shades: clear sheets, and the coloured reef tops."""
    for name, most in (("polycarbonate", 0.10), ("reef_dome", 0.07)):
        if name in bpy.data.materials:
            M.polycarbonate(name, haze=float(rng.uniform(0.005, most)))
    for name, base in (("reef_top_red", M.REEF_RED), ("reef_top_blue", M.REEF_BLUE)):
        if name in bpy.data.materials:
            level, lift = rng.uniform(0.8, 2.2), rng.uniform(0, 0.012)
            M.solid(name, tuple(float(c * level * k + lift) for c, k in zip(base, rng.uniform(0.8, 1.25, 3))), float(rng.uniform(0.35, 0.7)))


def people_on_field(rng, people, space):
    """Field crew between matches: hard negatives in red, blue and other shirts."""
    if rng.random() > 0.18:
        return 0
    placed = 0
    for _ in range(int(rng.integers(1, 5))):
        x, y = rng.uniform(1, space.L - 1), rng.uniform(1, space.W - 1)
        if space.free(x, y, 0.35):
            space.take(x, y, 0.35)
            people.place(arena.pick(rng, ["stand", "walk", "crouch", "hip"]), x, y, 0, rng.uniform(0, 6.28), None, True)
            placed += 1
    return placed


def look(rng, scene):
    """Camera colour response: contrast, saturation, white balance."""
    view = scene.view_settings
    view.view_transform = arena.pick(rng, ["AgX", "Filmic", "Standard"])
    options = {"AgX": ["AgX - Medium High Contrast", "AgX - High Contrast"], "Filmic": ["Medium High Contrast", "High Contrast"], "Standard": ["None"]}
    view.look = arena.pick(rng, options[view.view_transform])
    view.use_white_balance = True
    view.white_balance_temperature = float(rng.normal(6300, 450))
    view.white_balance_tint = float(rng.normal(10, 5))
    return {"view": view.view_transform, "look": view.look, "temperature": view.white_balance_temperature}


def auto_expose(seed):
    """Meter a tiny render and set the exposure, as a camera would. Returns the exposure in stops."""
    rng = np.random.default_rng([seed, 99])
    scene = bpy.context.scene
    r, c = scene.render, scene.cycles
    saved = r.resolution_percentage, c.samples, c.use_denoising, r.filepath, r.image_settings.file_format
    r.resolution_percentage = max(1, round(100 * 128 / r.resolution_x))
    c.samples, c.use_denoising = 16, False
    r.image_settings.file_format = "OPEN_EXR"
    path = Path(tempfile.mkdtemp()) / "meter.exr"
    r.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(str(path))
    w, h = image.size
    pixels = np.empty(w * h * 4, np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    path.unlink()
    path.parent.rmdir()
    r.resolution_percentage, c.samples, c.use_denoising, r.filepath, r.image_settings.file_format = saved
    luminance = pixels.reshape(h, w, 4)[..., :3] @ np.array([0.2126, 0.7152, 0.0722])
    level = float(np.mean(np.minimum(luminance, np.percentile(luminance, 92))))
    stops = math.log2(0.155 / max(level, 1e-5)) + float(np.clip(rng.normal(0, 0.3), -0.8, 0.8))
    scene.view_settings.exposure = stops
    return stops


def arrange(seed, plan, info, robots):
    """Called with everything in place, before the exposure is metered. Fields may add to the scene here."""
    return None


def setup(seed, lens=None, robots=None, plan=None):
    """Build the randomized scene for `seed` and return its description.

    lens: None for random, or "normal", "wide", "gopro", "b0495", "b0495_wide" (lenses.py). robots: None for 0-5, or a fixed count.
    plan: an object with camera(rng, space, lens) -> (x, y, height, yaw, pitch, roll) and
    robots(rng, space, camera) -> spawns, replacing the random poses. A plan may pass its own crew, so none is added.
    """
    rng = np.random.default_rng(seed)
    scene = bpy.context.scene
    if "field_meta" not in scene:
        raise RuntimeError("open data/field/field.blend first")
    field = json.loads(scene["field_meta"])
    clear()
    ensure_world(scene)
    scene.world.node_tree.nodes["env_mix"].inputs["Fac"].default_value = 0.0
    col = bpy.data.collections.new(COLLECTION)
    scene.collection.children.link(col)

    carpet = bpy.data.materials["carpet"].node_tree.nodes
    carpet["carpet_tone"].outputs[0].default_value = float(rng.uniform(0.024, 0.06))
    carpet["carpet_wear"].outputs[0].default_value = float(rng.uniform(0.1, 0.8))
    if "carpet_scuff" in carpet:
        carpet["carpet_scuff"].image = scuff_map(np.random.default_rng([seed, 41]), field)
    wear_field(np.random.default_rng([seed, 42]))
    # Label passes must see through anything a person can see through.
    for name in ("polycarbonate", "reef_dome", "net", "fence"):
        if f"FIELD_{name}" in bpy.data.objects:
            bpy.data.objects[f"FIELD_{name}"]["see_through"] = True
    for i in range(3):
        bpy.data.objects[f"FIELD_seam_{i}"].hide_render = bool(rng.random() < 0.3)

    space = Space(field)
    info = {"seed": seed, "cages": set_cages(rng)}
    info["camera"] = make_camera(rng, col, space, field, lens, plan and plan.camera)
    space.take(info["camera"]["x"], info["camera"]["y"], 0.35)
    if plan:
        info["robots"] = plan.robots(rng, space, info["camera"])
    else:
        count = int(rng.integers(0, 6)) if robots is None else robots
        info["robots"] = robot_spawns(rng, space, info["camera"], count)
    info["arena"], people = arena.build(rng, col, field, scene, list(space.taken))
    info["crew_on_field"] = 0 if plan else people_on_field(rng, people, space)
    info["pieces"] = game_pieces(rng, col, space, field)
    info["look"] = look(rng, scene)
    scene.cycles.seed = seed
    bpy.context.view_layer.update()
    return info
