"""The old and the new intake side by side on the same balls, at half speed.

    uv run python -m scripts.intake_film OUT.mp4 --seed 100
"""

from __future__ import annotations

import argparse
import math
import subprocess
import tempfile
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pwrdrive.workers import WorkerPool, add_memory_options
from scripts.intake_bench import Case, run

W, H = 640, 720
SIDE, ABOVE = (125.0, -32.0), (60.0, -48.0)  # deg: off the robot's heading, and down
CLIPS = (
    ("Loose fuel, 1.0 m/s", Case("loose", 1.0), 3.8, SIDE),
    ("Loose fuel, 2.0 m/s", Case("loose", 2.0), 2.1, SIDE),
    ("Dense pile, 0.5 m/s", Case("pile", 0.5), 6.5, SIDE),
    ("Against the wall, 1.0 m/s", Case("wallrow", 1.0), 4.0, ABOVE),
    ("Against the wall at 30 deg", Case("wall", 1.0, 30.0), 3.0, (15.0, -48.0)),
    ("Past our hub, shooting, 0.5 m/s", Case("flow", 0.5), 11.0, SIDE),
)
FONT = "/System/Library/Fonts/Helvetica.ttc"


class Camera:
    def __init__(self, title: str, who: str, seconds: float, look: tuple):
        self.title, self.who, self.left = title, who, round(seconds / 0.02)
        self.view, self.frames, self.look = None, [], look
        self.big, self.small = (ImageFont.truetype(FONT, n) for n in (30, 22))

    def _open(self, sim) -> None:
        m = sim.model
        m.vis.global_.offwidth, m.vis.global_.offheight = W, H
        self.view = mujoco.Renderer(m, H, W)
        for g in range(m.ngeom):
            if m.geom(g).name.startswith("robot0_box"):
                m.geom_rgba[g, 3] = 0.35
        self.cam = mujoco.MjvCamera()
        self.cam.distance, self.cam.elevation = 2.1, self.look[1]

    def __call__(self, sim, taken: int, shots: int) -> None:
        if self.left <= 0:
            return
        self.left -= 1
        if self.view is None:
            self._open(sim)
        x, y, _, yaw = sim._robot_pose4()[0]  # noqa: SLF001
        self.cam.lookat[:] = x + 0.6 * math.cos(yaw), y + 0.6 * math.sin(yaw), 0.15
        self.cam.azimuth = math.degrees(yaw) + self.look[0]
        self.view.update_scene(sim._data, self.cam)  # noqa: SLF001
        img = Image.fromarray(self.view.render())
        d = ImageDraw.Draw(img, "RGBA")
        d.rectangle((0, 0, W, 78), fill=(0, 0, 0, 170))
        inside = int(sim.state().robot_hopper[0])
        d.text((14, 8), f"{self.who} intake", font=self.big, fill="white")
        d.text((14, 46), f"{self.title}   taken {taken}   inside {inside}   shot {shots}",
               font=self.small, fill="white")  # fmt: skip
        self.frames.append(np.asarray(img))


def clip(job) -> Path:
    title, case, seconds, look, who, seed, file = job
    camera = Camera(title, {"old": "Old", "new": "New"}[who], seconds, look)
    run((case, who, seed, False, {}), camera)
    np.save(file, camera.frames)
    return file


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--workers", type=int, default=2)
    add_memory_options(p)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{2 * W}x{H}", "-r", "25", "-i", "-", "-c:v", "libx264", "-crf", "20",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.out)],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    with tempfile.TemporaryDirectory() as tmp, WorkerPool(args.workers, "spawn") as pool:
        jobs = [(*clip_, who, args.seed, Path(tmp, f"{k}_{who}.npy"))
                for k, clip_ in enumerate(CLIPS) for who in ("old", "new")]  # fmt: skip
        done = pool.map(clip, jobs)
        for files in zip(done, done, strict=True):
            old, new = (np.load(file, mmap_mode="r") for file in files)
            n = min(len(old), len(new))
            for a, b in zip(old[:n], new[:n], strict=True):
                out.stdin.write(np.concatenate([a, b], axis=1).tobytes())
            for file in files:
                file.unlink()
    out.stdin.close()
    out.wait()


if __name__ == "__main__":
    main()
