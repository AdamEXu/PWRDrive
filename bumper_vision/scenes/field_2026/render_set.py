"""Run render/render_set.py, unchanged, on the 2026 field. Same arguments.

    <Blender> -b --factory-startup --python-exit-code 1 -P scenes/field_2026/render_set.py -- --seeds 2026000-2026009 --out data/synth/raw_2026
"""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / d) for d in ("render", "scenes", "robots")]
import bpy
import extras
from field_2026 import match, randomize

sys.modules["randomize"], sys.modules["match"] = randomize, match
# This field has no barge; its hub lights are set by randomize.setup().
extras.light_barge = lambda rng, col, field: None
camera_response = extras.camera_response


def lighter_carpet(rng, scene):
    view = camera_response(rng, scene)
    bpy.data.materials["carpet"].node_tree.nodes["carpet_tone"].outputs[0].default_value = float(rng.uniform(*randomize.CARPET_TONE))
    return view


extras.camera_response = lighter_carpet
runpy.run_path(str(ROOT / "render/render_set.py"), run_name="__main__")
