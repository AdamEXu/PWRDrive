"""Procedural materials. All field meshes are stored in world coordinates, so Object coordinates are metres."""

import bpy

# Extent of the carpet scuff map in field metres: x0, y0, x1, y1.
CARPET_AREA = (-2.51, -0.55, 20.06, 8.60)
# Panel under the clear dome of each reef. The CAD gives plain red and blue, the same as the cages.
REEF_RED, REEF_BLUE = (0.42, 0.006, 0.010), (0.005, 0.022, 0.26)


class Nodes:
    """Thin builder over a material node tree."""

    def __init__(self, mat):
        self.tree = mat.node_tree
        self.tree.nodes.clear()
        self.out = self.add("ShaderNodeOutputMaterial")

    def add(self, kind, inputs=None, **props):
        node = self.tree.nodes.new(kind)
        for key, value in props.items():
            setattr(node, key, value)
        for key, value in (inputs or {}).items():
            self.plug(value, node.inputs[key])
        return node

    def plug(self, value, socket):
        if isinstance(value, bpy.types.Node):
            value = value.outputs[0]
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        elif socket.type == "RGBA" and len(value) == 3:
            socket.default_value = (*value, 1.0)
        else:
            socket.default_value = value

    def surface(self, shader):
        self.plug(shader, self.out.inputs["Surface"])

    def coords(self, scale=1.0):
        tex = self.add("ShaderNodeTexCoord")
        return self.add("ShaderNodeMapping", {"Vector": tex.outputs["Object"], "Scale": (scale,) * 3})

    def noise(self, scale, detail=2.0, rough=0.5, coord=None):
        node = self.add("ShaderNodeTexNoise", {"Scale": scale, "Detail": detail, "Roughness": rough})
        self.plug(coord or self.coords(), node.inputs["Vector"])
        return node.outputs["Fac"]

    def ramp(self, fac, stops):
        node = self.add("ShaderNodeValToRGB", {"Fac": fac})
        elements = node.color_ramp.elements
        while len(elements) < len(stops):
            elements.new(0.5)
        for element, (pos, value) in zip(elements, stops):
            element.position = pos
            element.color = (*value, 1.0) if isinstance(value, tuple) else (value, value, value, 1.0)
        return node.outputs["Color"]

    def math(self, op, a, b=0.0):
        node = self.add("ShaderNodeMath", operation=op)
        self.plug(a, node.inputs[0])
        self.plug(b, node.inputs[1])
        return node.outputs[0]

    def mix(self, fac, a, b, mode="MIX"):
        node = self.add("ShaderNodeMix", data_type="RGBA", blend_type=mode)
        self.plug(fac, node.inputs[0])
        self.plug(a, node.inputs[6])
        self.plug(b, node.inputs[7])
        return node.outputs[2]

    def bump(self, height, strength, distance):
        return self.add("ShaderNodeBump", {"Height": height, "Strength": strength, "Distance": distance})

    def principled(self, **inputs):
        return self.add("ShaderNodeBsdfPrincipled", {k.replace("_", " "): v for k, v in inputs.items()})


def new(name):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    return mat, Nodes(mat)


def solid(name, color, rough=0.5, metallic=0.0, coat=0.0, variation=0.12):
    mat, n = new(name)
    wear = n.ramp(n.noise(3.0, 4.0), [(0.3, 1.0 - variation), (0.7, 1.0)])
    base = n.mix(1.0, color, wear, "MULTIPLY")
    r = n.ramp(n.noise(9.0, 5.0), [(0.3, max(rough - 0.12, 0.03)), (0.7, min(rough + 0.12, 1.0))])
    n.surface(n.principled(Base_Color=base, Roughness=r, Metallic=metallic, Coat_Weight=coat))
    return mat


def emissive(name, color, strength):
    mat, n = new(name)
    n.surface(n.add("ShaderNodeEmission", {"Color": color, "Strength": strength}))
    return mat


def aluminium(name="alu", tint=(0.62, 0.63, 0.64), rough=0.36):
    mat, n = new(name)
    r = n.ramp(n.noise(14.0, 6.0), [(0.3, rough - 0.06), (0.7, rough + 0.08)])
    n.surface(n.principled(Base_Color=tint, Roughness=r, Metallic=0.92))
    return mat


def diamond_plate():
    mat, n = new("diamond_plate")
    sep = n.add("ShaderNodeSeparateXYZ", {"Vector": n.coords()})
    y, z = sep.outputs["Y"], sep.outputs["Z"]
    pitch = 0.030
    u = n.math("DIVIDE", n.math("ADD", y, z), pitch)
    v = n.math("DIVIDE", n.math("SUBTRACT", y, z), pitch)
    checker = n.math("MODULO", n.math("ADD", n.math("FLOOR", u), n.math("ADD", n.math("FLOOR", v), 1000.0)), 2.0)

    def centred(s):
        return n.math("ABSOLUTE", n.math("SUBTRACT", n.math("FRACT", s), 0.5))

    def lug(a, b):
        ellipse = n.math("ADD", n.math("POWER", n.math("DIVIDE", a, 0.44), 2.0), n.math("POWER", n.math("DIVIDE", b, 0.14), 2.0))
        return n.math("MAXIMUM", n.math("SUBTRACT", 1.0, ellipse), 0.0)

    cu, cv = centred(u), centred(v)
    height = n.math(
        "ADD",
        n.math("MULTIPLY", lug(cu, cv), checker),
        n.math("MULTIPLY", lug(cv, cu), n.math("SUBTRACT", 1.0, checker)),
    )
    r = n.ramp(n.noise(10.0, 5.0), [(0.3, 0.31), (0.7, 0.36)])
    n.surface(
        n.principled(Base_Color=(0.6, 0.61, 0.62), Metallic=0.95, Roughness=r, Normal=n.bump(height, 0.9, 0.003))
    )
    return mat


def polycarbonate(name="polycarbonate", tint=(0.93, 0.96, 0.97), haze=0.03, detail=1.0):
    """Thin sheet: straight-through Transparent BSDF plus a Fresnel reflection.

    No refraction, so object-index and Cryptomatte passes see what is behind it. `detail` above 1 makes
    the scratches and smears finer, for sheets close to the lens.
    """
    mat, n = new(name)
    clear = n.add("ShaderNodeBsdfTransparent", {"Color": tint})
    scratches = n.ramp(n.noise(6.0 * detail, 8.0, 0.7), [(0.35, 0.02), (0.8, 0.16)])
    film = n.add("ShaderNodeBsdfDiffuse", {"Color": (0.75, 0.78, 0.8)})
    dusty = n.add("ShaderNodeMixShader", {"Fac": n.math("MULTIPLY", n.ramp(n.noise(1.7 * detail, 6.0), [(0.3, 0.2), (0.75, 1.0)]), haze)})
    n.plug(clear, dusty.inputs[1])
    n.plug(film, dusty.inputs[2])
    gloss = n.add("ShaderNodeBsdfGlossy", {"Color": (1, 1, 1), "Roughness": scratches})
    # Cycles inverts the IOR on back faces, which would turn the far side of a sheet into a mirror.
    behind = n.add("ShaderNodeNewGeometry").outputs["Backfacing"]
    ior = n.math("SUBTRACT", 1.5, n.math("MULTIPLY", behind, 1.5 - 1 / 1.5))
    fresnel = n.add("ShaderNodeFresnel", {"IOR": ior})
    facing = n.math("MINIMUM", fresnel, 0.7)
    top = n.add("ShaderNodeMixShader", {"Fac": facing})
    n.plug(dusty, top.inputs[1])
    n.plug(gloss, top.inputs[2])
    n.surface(top)
    return mat


def perforated(name, color, axes, cell, wire):
    """Net or wire fence: opaque strands, transparent holes, in the plane of the two given axes."""
    mat, n = new(name)
    sep = n.add("ShaderNodeSeparateXYZ", {"Vector": n.coords(1.0 / cell)})
    strands = [n.math("LESS_THAN", n.math("FRACT", sep.outputs[a]), wire / cell) for a in axes]
    solid_mask = n.math("MAXIMUM", *strands)
    top = n.add("ShaderNodeMixShader", {"Fac": solid_mask})
    n.plug(n.add("ShaderNodeBsdfTransparent"), top.inputs[1])
    n.plug(n.principled(Base_Color=color, Roughness=0.6), top.inputs[2])
    n.surface(top)
    return mat


def carpet():
    """Grey needle-punch carpet. The randomizer drives carpet_tone, carpet_wear and the carpet_scuff image.

    carpet_scuff covers CARPET_AREA; 0.5 leaves the carpet as it is, darker marks it, brighter fades it.
    """
    mat, n = new("carpet")
    tone = n.add("ShaderNodeValue", name="carpet_tone")
    tone.outputs[0].default_value = 0.085
    wear = n.add("ShaderNodeValue", name="carpet_wear")
    wear.outputs[0].default_value = 0.35
    fibre = n.ramp(n.noise(260.0, 2.0, 0.7), [(0.35, 0.08), (0.50, 0.68), (0.65, 2.9)])
    tufts = n.ramp(n.noise(95.0, 3.0, 0.8), [(0.33, 0.25), (0.67, 2.0)])
    clumps = n.ramp(n.noise(24.0, 4.0, 0.75), [(0.34, 0.60), (0.66, 1.45)])
    worn = n.ramp(n.noise(8.0, 5.0, 0.7), [(0.36, 0.74), (0.64, 1.27)])
    blotch = n.ramp(n.noise(1.1, 7.0, 0.65), [(0.3, 0.55), (0.7, 1.35)])
    stretched = n.add("ShaderNodeMapping", {"Vector": n.add("ShaderNodeTexCoord").outputs["Object"], "Scale": (0.5, 9.0, 1.0), "Rotation": (0, 0, 0.7)})
    streaks = n.ramp(n.noise(1.0, 5.0, 0.6, stretched), [(0.35, 0.80), (0.65, 1.10)])
    grime = n.mix(wear.outputs[0], (1, 1, 1), n.mix(1.0, blotch, streaks, "MULTIPLY"))
    x0, y0, x1, y1 = CARPET_AREA
    where = n.add("ShaderNodeMapping", {"Vector": n.add("ShaderNodeTexCoord").outputs["Object"], "Location": (-x0 / (x1 - x0), -y0 / (y1 - y0), 0), "Scale": (1 / (x1 - x0), 1 / (y1 - y0), 1)})
    plain = bpy.data.images.get("carpet_unmarked") or bpy.data.images.new("carpet_unmarked", 4, 4, is_data=True)
    plain.generated_color = (0.5, 0.5, 0.5, 1)
    scuff = n.add("ShaderNodeTexImage", {"Vector": where}, image=plain, extension="EXTEND", name="carpet_scuff")
    marks = n.math("MULTIPLY", scuff.outputs["Color"], 2.0)
    level = n.math("MULTIPLY", n.math("MULTIPLY", n.math("MULTIPLY", fibre, tufts), n.math("MULTIPLY", n.math("MULTIPLY", clumps, worn), marks)), tone.outputs[0])
    color = n.mix(1.0, n.mix(1.0, n.add("ShaderNodeCombineColor", {"Red": level, "Green": level, "Blue": level}), grime, "MULTIPLY"), (0.96, 1.0, 0.97), "MULTIPLY")
    bump = n.bump(n.math("ADD", fibre, clumps), 0.6, 0.002)
    n.surface(n.principled(Base_Color=color, Roughness=0.95, Normal=bump, Sheen_Weight=0.15, Specular_IOR_Level=0.15))
    return mat


def textured(name, image_path, metres, rough=0.5, tint=(1, 1, 1), axes="XY", grey=False):
    """Image texture tiled in world metres, projected along one axis."""
    mat, n = new(name)
    sep = n.add("ShaderNodeSeparateXYZ", {"Vector": n.coords(1.0 / metres)})
    uv = n.add("ShaderNodeCombineXYZ", {"X": sep.outputs[axes[0]], "Y": sep.outputs[axes[1]]})
    img = n.add("ShaderNodeTexImage", {"Vector": uv}, image=bpy.data.images.load(str(image_path), check_existing=True))
    base = n.add("ShaderNodeRGBToBW", {"Color": img.outputs["Color"]}) if grey else img.outputs["Color"]
    color = n.mix(1.0, base, tint, "MULTIPLY")
    n.surface(n.principled(Base_Color=color, Roughness=rough))
    return mat
