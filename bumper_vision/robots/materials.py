"""Procedural materials. UVs are in metres everywhere, so patterns keep real-world scale."""

import bpy
from spec import FINISHES


def linear(rgb):
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb)


class Graph:
    def __init__(self, name):
        self.mat = bpy.data.materials.new(name)
        self.mat.use_nodes = True
        self.tree = self.mat.node_tree
        self.shader = next(n for n in self.tree.nodes if n.type == "BSDF_PRINCIPLED")

    def node(self, kind, inputs=(), out=0, **settings):
        n = self.tree.nodes.new(kind)
        for key, value in settings.items():
            setattr(n, key, value)
        for key, value in dict(inputs).items():
            self.put(n.inputs[key], value)
        return n.outputs[out]

    def put(self, socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        elif isinstance(value, tuple) and len(value) == 3 and socket.type == "RGBA":
            socket.default_value = (*value, 1.0)
        else:
            socket.default_value = value

    def set(self, **values):
        for key, value in values.items():
            self.put(self.shader.inputs[key.replace("_", " ")], value)
        return self.mat

    def math(self, op, a, b=0.0):
        return self.node("ShaderNodeMath", {0: a, 1: b}, operation=op)

    def uv(self, scale=(1, 1, 1), offset=(0, 0, 0)):
        uv = self.node("ShaderNodeUVMap")
        return self.node("ShaderNodeMapping", {"Vector": uv, "Scale": scale, "Location": offset})

    def noise(self, vector, scale=1.0, detail=2.0, distortion=0.0):
        return self.node(
            "ShaderNodeTexNoise",
            {"Vector": vector, "Scale": scale, "Detail": detail, "Distortion": distortion},
        )

    def remap(self, value, low, high, to_low=0.0, to_high=1.0):
        return self.node(
            "ShaderNodeMapRange",
            {"Value": value, "From Min": low, "From Max": high, "To Min": to_low, "To Max": to_high},
            interpolation_type="SMOOTHSTEP",
        )

    def mix(self, fac, a, b, blend="MIX"):
        n = self.tree.nodes.new("ShaderNodeMix")
        n.data_type, n.blend_type = "RGBA", blend
        colours = [s for s in n.inputs if s.type == "RGBA"]
        self.put(n.inputs[0], fac)
        self.put(colours[0], a)
        self.put(colours[1], b)
        return next(s for s in n.outputs if s.type == "RGBA")

    def attribute(self, name):
        return self.node("ShaderNodeAttribute", out="Fac", attribute_name=name)

    def bump(self, height, strength, distance, normal=None):
        inputs = {"Height": height, "Strength": strength, "Distance": distance}
        if normal:
            inputs["Normal"] = normal
        return self.node("ShaderNodeBump", inputs)


CLOTH = {
    # roughness, sheen, weave strength, specular level
    "cordura": (0.80, 0.05, 0.10, 0.04),
    "nylon": (0.60, 0.02, 0.04, 0.04),
    "canvas": (0.92, 0.08, 0.16, 0.04),
    **FINISHES,
}


def _ridges(g, vector, width):
    """Thin creased lines where a noise field crosses its midpoint."""
    off_middle = g.math("ABSOLUTE", g.math("SUBTRACT", g.noise(vector, 1.0, 1.5, 0.4), 0.5))
    return g.remap(off_middle, 0.0, width, 1.0, 0.0)


def _wrinkles(g, amount, offset):
    """Folds gathered around corners plus faint tension lines; returns (normal, fold mask)."""
    corner = g.attribute("corner")
    gathered = _ridges(g, g.uv((15, 5, 1), offset), 0.07)
    slanted = g.node("ShaderNodeMapping", {"Vector": g.uv(), "Rotation": (0, 0, 0.7), "Scale": (17, 4, 1)})
    gathered = g.math("MAXIMUM", gathered, g.math("MULTIPLY", _ridges(g, slanted, 0.06), 0.8))
    tension = _ridges(g, g.uv((2.5, 11, 1), offset), 0.05)
    patchy = g.remap(g.noise(g.uv((4, 6, 1), offset), 1.0, 1.0), 0.45, 0.6)
    folds = g.math("MULTIPLY", gathered, g.math("MAXIMUM", corner, g.math("MULTIPLY", patchy, 0.45)))
    folds = g.math("MAXIMUM", folds, g.math("MULTIPLY", g.math("MULTIPLY", tension, patchy), 0.4))
    broad = g.noise(g.uv((9, 7, 1), offset), 1.0, 2.5, 0.8)
    height = g.math("ADD", folds, g.math("MULTIPLY", broad, 1.3))
    return g.bump(height, 1.0, 0.0012 + 0.0032 * amount), folds


def _scuffs(g, offset, wear):
    streaks = g.noise(g.uv((5, 95, 1), offset), 1.0, 4.0, 0.3)
    patches = g.noise(g.uv((3.5, 9, 1), offset), 1.0, 3.0)
    hit = g.remap(streaks, 0.60 - 0.06 * wear, 0.70)
    return g.math("MULTIPLY", hit, g.remap(patches, 0.62 - 0.17 * wear, 0.72))


def fabric(name, shade, cloth, wear, wrinkle, offset):
    rough, sheen, weave, specular = CLOTH[cloth]
    g = Graph(name)
    base = linear(shade)
    grey = sum(base) / 3
    faded = tuple(c * 1.2 + grey * 0.04 for c in base)
    deep = tuple(c * 0.78 for c in base)

    colour = g.mix(g.remap(g.noise(g.uv((3, 8, 1), offset), 1.0, 4.0), 0.3, 0.7), deep, base)
    worn = g.math("MULTIPLY", g.remap(g.noise(g.uv((5, 14, 1), offset), 1.0, 5.0), 0.42, 0.75), 0.05 + 0.6 * wear)
    colour = g.mix(worn, colour, faded)
    low = g.remap(g.attribute("height"), 0.0, 0.55, 1.0, 0.0)
    grime = g.math("MULTIPLY", low, g.remap(g.noise(g.uv((9, 22, 1), offset), 1.0, 5.0), 0.35, 0.7))
    colour = g.mix(g.math("MULTIPLY", grime, 0.05 + 0.35 * wear), colour, tuple(c * 0.35 + 0.005 for c in base))
    scuff = g.math("MULTIPLY", _scuffs(g, offset, wear), 0.08 + 0.5 * wear)
    tone = g.remap(g.noise(g.uv((2, 4, 1), offset), 1.0, 1.0), 0.45, 0.55)
    colour = g.mix(scuff, colour, g.mix(tone, (0.02, 0.02, 0.022), tuple(0.05 + 0.8 * c for c in base)))
    crease = g.math("MULTIPLY", g.attribute("crease"), 0.75)
    colour = g.mix(crease, colour, tuple(c * 0.12 for c in base))

    normal, folds = _wrinkles(g, wrinkle, offset)
    colour = g.mix(g.math("MULTIPLY", folds, 0.05 + 0.15 * wrinkle), colour, deep)
    normal = g.bump(g.noise(g.uv((900, 900, 1)), 1.0, 0.0), weave, 0.0008, normal)
    # Overhead lamps light the top of a real bumper far more than its sides; the rendered halls are more even.
    up = g.node("ShaderNodeSeparateXYZ", {0: g.node("ShaderNodeNewGeometry", out=1)}, out=2)
    lit = g.remap(up, 0.2, 0.95, 0.88, 1.45)
    colour = g.mix(1.0, colour, g.node("ShaderNodeCombineColor", {0: lit, 1: lit, 2: lit}), "MULTIPLY")
    return g.set(
        Base_Color=colour,
        Roughness=rough,
        Sheen_Weight=sheen,
        Sheen_Roughness=0.5,
        Sheen_Tint=tuple(min(1.0, c / max(base)) for c in base),
        Specular_IOR_Level=specular,
        Normal=normal,
    )


def numeral(name, white, peel, wear, wrinkle, offset, tint=None):
    g = Graph(name)
    tint = tint or (white, white * 0.99, white * 0.96)
    scuff = g.math("MULTIPLY", _scuffs(g, offset, wear), 0.3 + 0.5 * wear)
    colour = g.mix(scuff, tint, (0.16, 0.15, 0.15))
    grime = g.remap(g.noise(g.uv((8, 18, 1), offset), 1.0, 5.0), 0.5, 0.8)
    colour = g.mix(g.math("MULTIPLY", grime, 0.08 + 0.3 * wear), colour, tuple(c * 0.55 for c in tint))
    values = {"Base_Color": colour, "Roughness": 0.45, "Normal": _wrinkles(g, wrinkle, offset)[0]}
    if peel > 0.15:
        flakes = g.noise(g.uv((110, 110, 1), offset), 1.0, 5.0)
        values["Alpha"] = g.remap(flakes, 0.27 + 0.09 * peel, 0.28 + 0.09 * peel)
    return g.set(**values)


def simple(name, rgb, roughness=0.5, metallic=0.0, variation=0.15):
    g = Graph(name)
    base = linear(rgb)
    where = g.node("ShaderNodeNewGeometry")
    mottle = g.remap(g.noise(where, 14.0, 4.0), 0.35, 0.65)
    return g.set(
        Base_Color=g.mix(mottle, tuple(c * (1 - variation) for c in base), base),
        Roughness=g.remap(mottle, 0, 1, roughness, min(1.0, roughness + 0.12)),
        Metallic=metallic,
    )


def perforated(name, rgb, roughness, metallic, pitch=0.0127, radius=0.0028):
    """Tube with a row of holes painted on; far cheaper than cutting them."""
    g = Graph(name)
    split = g.node("ShaderNodeSeparateXYZ", {0: g.uv()})
    x, y = split.node.outputs[0], split.node.outputs[1]
    dx = g.math("PINGPONG", x, pitch / 2)
    r = g.math("SQRT", g.math("ADD", g.math("MULTIPLY", dx, dx), g.math("MULTIPLY", y, y)))
    hole = g.math("LESS_THAN", r, radius)
    base = linear(rgb)
    return g.set(
        Base_Color=g.mix(hole, base, (0.004, 0.004, 0.004)),
        Roughness=roughness,
        Metallic=g.math("MULTIPLY", g.math("SUBTRACT", 1.0, hole), metallic),
    )


def drilled(name, rgb, roughness, metallic, pitch=0.042, radius=0.0145):
    """Plate with lightening holes one can see through, in staggered rows."""
    g = Graph(name)
    split = g.node("ShaderNodeSeparateXYZ", {0: g.uv()})
    x, y = split.node.outputs[0], split.node.outputs[1]
    dx, dy = g.math("PINGPONG", x, pitch / 2), g.math("PINGPONG", y, pitch / 2)
    r = g.math("SQRT", g.math("ADD", g.math("MULTIPLY", dx, dx), g.math("MULTIPLY", dy, dy)))
    solid = g.math("GREATER_THAN", r, radius)
    return g.set(Base_Color=linear(rgb), Roughness=roughness, Metallic=metallic, Alpha=solid)


def links(name):
    """Roller chain: dark gaps between steel plates along the length."""
    g = Graph(name)
    split = g.node("ShaderNodeSeparateXYZ", {0: g.uv()})
    gap = g.math("LESS_THAN", g.math("PINGPONG", split.node.outputs[0], 0.00635), 0.002)
    return g.set(Base_Color=g.mix(gap, (0.10, 0.10, 0.105), (0.006, 0.006, 0.006)), Roughness=0.35, Metallic=0.6)


def clear(name, tint, alpha):
    """Alpha rather than refraction, which would need many more samples."""
    g = Graph(name)
    smears = g.remap(g.noise(g.node("ShaderNodeNewGeometry"), 9.0, 5.0), 0.45, 0.8, 0.0, 0.08)
    return g.set(Base_Color=linear(tint), Roughness=0.08, Alpha=g.math("ADD", smears, alpha))


def glow(name, rgb, strength):
    return Graph(name).set(Base_Color=rgb, Emission_Color=rgb, Emission_Strength=strength)


ACCENTS = (
    (0.03, 0.03, 0.035),
    (0.03, 0.03, 0.035),
    (0.05, 0.05, 0.055),
    (0.05, 0.05, 0.055),
    (0.62, 0.63, 0.64),
    (0.62, 0.63, 0.64),
    (0.62, 0.63, 0.64),
    (0.05, 0.05, 0.055),
    (0.05, 0.05, 0.055),
    (0.85, 0.22, 0.05),
    (0.65, 0.06, 0.07),
    (0.08, 0.16, 0.55),
    (0.95, 0.75, 0.05),
    (0.30, 0.75, 0.10),
    (0.90, 0.35, 0.04),
    (0.35, 0.10, 0.50),
    (0.80, 0.80, 0.80),
)
WHEELS = ((0.25, 0.75, 0.12), (0.05, 0.05, 0.05), (0.08, 0.08, 0.08), (0.42, 0.43, 0.44), (0.90, 0.38, 0.05), (0.05, 0.05, 0.05), (0.15, 0.35, 0.75), (0.80, 0.12, 0.08))
PRINTS = ((0.04, 0.04, 0.04), (0.04, 0.04, 0.04), (0.05, 0.05, 0.05), (0.88, 0.22, 0.04), (0.85, 0.35, 0.05), (0.10, 0.50, 0.18), (0.75, 0.75, 0.72), (0.45, 0.45, 0.46), (0.30, 0.10, 0.42))
LEDS = ((1.0, 0.02, 0.02), (0.02, 0.08, 1.0), (0.05, 1.0, 0.1), (1.0, 0.35, 0.02), (0.6, 0.05, 1.0), (1, 1, 1))


def robot_palette(name, rng):
    """Materials shared by everything that is not bumper."""

    def pick(options):
        return options[rng.integers(len(options))]

    accent = pick(ACCENTS)
    alu = pick(((0.78, 0.79, 0.80), (0.70, 0.71, 0.72), (0.84, 0.84, 0.83)))
    coated = rng.random() < 0.22
    structure = accent if coated else alu
    metal = 0.0 if coated else 1.0
    led = pick(LEDS)
    board = pick(((0.03, 0.03, 0.035),) * 5 + ((0.82, 0.82, 0.80), (0.10, 0.16, 0.42), (0.55, 0.06, 0.06)))
    cart = pick(((0.10, 0.10, 0.11), (0.10, 0.10, 0.11), (0.45, 0.46, 0.47), (0.75, 0.75, 0.73), (0.55, 0.05, 0.05), (0.05, 0.14, 0.5)))
    n = name
    return {
        "structure": simple(f"{n}_structure", structure, 0.38, metal),
        "holes": perforated(f"{n}_holes", structure, 0.38, metal),
        "alu": simple(f"{n}_alu", alu, 0.32, 1.0),
        "steel": simple(f"{n}_steel", (0.55, 0.55, 0.56), 0.28, 1.0),
        "accent": simple(f"{n}_accent", accent, 0.45),
        "black": simple(f"{n}_black", (0.07, 0.07, 0.075), 0.5),
        "rubber": simple(f"{n}_rubber", (0.09, 0.09, 0.09), 0.85),
        "motor": simple(f"{n}_motor", (0.06, 0.06, 0.065), 0.35, 0.4),
        "brass": simple(f"{n}_brass", (0.75, 0.55, 0.25), 0.35, 1.0),
        "wheel_a": simple(f"{n}_wheel_a", pick(WHEELS), 0.7),
        "wheel_b": simple(f"{n}_wheel_b", pick(WHEELS), 0.7),
        "print": simple(f"{n}_print", pick(PRINTS), 0.6),
        "clear": clear(f"{n}_clear", (0.80, 0.86, 0.88), 0.07),
        "smoke": clear(f"{n}_smoke", (0.08, 0.08, 0.09), 0.45),
        "wood": simple(f"{n}_wood", (0.66, 0.50, 0.32), 0.8, variation=0.35),
        "battery": simple(f"{n}_battery", pick(((0.06, 0.06, 0.06), (0.15, 0.15, 0.4), (0.5, 0.5, 0.5))), 0.5),
        "pcb": simple(f"{n}_pcb", pick(((0.5, 0.5, 0.52), (0.05, 0.25, 0.1), (0.06, 0.06, 0.07))), 0.5),
        "white": simple(f"{n}_white", (0.85, 0.85, 0.84), 0.5),
        "truss": drilled(f"{n}_truss", pick((structure, alu, (0.05, 0.05, 0.055))), 0.38, metal),
        "chain": links(f"{n}_chain"),
        "cable": simple(f"{n}_cable", (0.035, 0.035, 0.038), 0.42),
        "shell": simple(f"{n}_shell", pick(PRINTS), 0.5),
        "panel": simple(f"{n}_panel", board, 0.35),
        "ink": simple(f"{n}_ink", (0.06, 0.06, 0.06) if board[0] > 0.8 else (0.88, 0.88, 0.87), 0.5),
        "cart": simple(f"{n}_cart", cart, 0.55),
        "bin_a": simple(f"{n}_bin_a", (0.66, 0.05, 0.05), 0.5),
        "bin_b": simple(f"{n}_bin_b", (0.04, 0.16, 0.55), 0.5),
        "red": simple(f"{n}_red", (0.70, 0.04, 0.04), 0.5),
        "blue": simple(f"{n}_blue", (0.05, 0.15, 0.60), 0.5),
        "yellow": simple(f"{n}_yellow", (0.92, 0.72, 0.05), 0.5),
        "green": simple(f"{n}_green", (0.08, 0.50, 0.12), 0.5),
        "algae": simple(f"{n}_algae", (0.12, 0.62, 0.55), 0.75),
        "fuel": simple(f"{n}_fuel", (0.93, 0.85, 0.08), 0.8),
        "led": glow(f"{n}_led", led, float(rng.uniform(1.5, 6))),
        "rsl": glow(f"{n}_rsl", (1.0, 0.22, 0.01), float(rng.uniform(0.8, 4))),
    }
