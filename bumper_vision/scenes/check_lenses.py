"""Check that Blender draws each robot camera lens where lenses.project() says: small spheres at known directions.

    <Blender> -b --factory-startup --python-exit-code 1 -P scenes/check_lenses.py
"""

import os
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("scenes", "robots")]
import labels
import lenses
import randomize

WIDTH = 960


class Still:
    """A camera at the origin looking along +x."""

    def camera(self, rng, space, lens):
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = randomize.render_settings(WIDTH, round(WIDTH / lenses.ASPECT), 1)
    col = bpy.data.collections.new("RND")
    scene.collection.children.link(col)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1)
    ball = bpy.context.object
    worst = {}
    for lens in ("normal", "gopro", *lenses.NAMES):
        for seed in range(4):
            info = randomize.make_camera(np.random.default_rng(seed), col, None, None, lens, Still().camera)
            bpy.context.view_layer.update()
            into = np.array(scene.camera.matrix_world)
            # Spread over the frame, corners included.
            grid = [(u, v) for u in (-0.47, -0.3, 0, 0.3, 0.47) for v in (-0.28, 0, 0.28)]
            angles = np.linspace(0, 1.45, 4000)
            for k, (u, v) in enumerate(grid):
                turn = np.arctan2(v, u)
                rays = np.stack((np.sin(angles) * np.cos(turn), np.sin(angles) * np.sin(turn), -np.cos(angles)), 1)
                off = np.linalg.norm(lenses.project(info, rays), axis=1)
                ray = rays[np.argmin(np.abs(off - np.hypot(u, v)))]
                ball.location = into[:3, :3] @ ray * 10
                ball.scale = (0.06,) * 3
                ball.pass_index = 1
                index = labels.render_index(scene, os.path.join(tempfile.gettempdir(), f"lens{os.getpid()}.exr"))
                ys, xs = np.nonzero(index == 1)
                assert len(xs), (lens, seed, u, v)
                seen = np.array((xs.mean() + 0.5 - WIDTH / 2, index.shape[0] / 2 - ys.mean() - 0.5))
                want = lenses.project(info, ray)[0] * WIDTH
                worst[lens] = max(worst.get(lens, 0), float(np.linalg.norm(seen - want)))
    print("CHECK_LENSES worst offset in pixels at 960 wide", {k: round(v, 2) for k, v in worst.items()})
    assert max(worst.values()) < 1.0


main()
