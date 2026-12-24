"""Film of a robot that shoots and passes while it drives, two simulators side by side.

uv run python scripts/sim/shoot_film.py --record after.npz [--root OTHER_CHECKOUT] [--only pass]
uv run python scripts/sim/shoot_film.py --film out.mp4 --left before.npz --right after.npz
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

START, EVERY = 25, 22  # ticks before the first ball is taken in, and of film for each ball
FONTS = "/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/liberation/LiberationSans-Regular.ttf"
# start (x, y, yaw), drive (vx, vy, yaw rate), balls, camera (look at, distance, azimuth, elevation)
SCENES = {
    "Standing, 8 balls one behind another": (
        (1.4, 2.6, 2.6), (0.0, 0.0, 0.0), 8, None, ((3.0, 3.4, 0.9), 6.5, 118, -20)),
    "Driving towards the hub, 1.5 m/s": (
        (0.75, 6.1, 0.0), (1.3, -0.75, 0.0), 3, None, ((3.2, 4.6, 0.9), 6.5, 62, -22)),
    "Driving across, 2.5 m/s": (
        (2.4, 0.9, 0.0), (0.0, 2.5, 0.0), 5, None, ((3.2, 4.0, 0.8), 7.5, 160, -38)),
    "Driving away from the hub, 1.5 m/s": (
        (3.3, 5.0, 0.0), (-1.3, 0.75, 0.0), 4, None, ((3.0, 4.6, 0.9), 6.5, 62, -22)),
    "Driving past, 2 m/s, and turning, 2 rad/s": (
        (2.3, 7.2, 0.0), (-0.8, -2.0, 2.0), 5, None, ((3.2, 4.0, 0.8), 7.5, 160, -38)),
    "Passing to the cross, driving 2 m/s": (
        (10.4, 6.4, 0.0), (-2.0, 0.0, 0.0), 4, (1.4, 6.4), ((5.6, 6.2, 1.2), 11.5, -82, -30)),
}  # fmt: skip


def simulator():
    from pwrdrive.config.models import Config, RobotEntry
    from pwrdrive.core.sim import Sim

    c = Config()
    fuel = dict(pool_size=8, depot_count=0, chute_count=0, preload=0)
    return Sim(
        c.model_copy(
            update=dict(
                robots=(RobotEntry(name="b", alliance="blue", control="idle"),),
                fuel=c.fuel.model_copy(update=fuel),
                mechanism=c.mechanism.model_copy(update={"jam_end_rate": 0.0}),
                render=c.render.model_copy(update={"meshes": False}),
            )
        )
    )


def record(out: Path, only: str) -> None:
    from pwrdrive.core.fuel import FuelState
    from pwrdrive.core.intake import PathState
    from pwrdrive.core.sim import Controls

    sim, kept = simulator(), {}
    for k, (name, (pose, drive, balls, to, _)) in enumerate(SCENES.items()):
        if not any(word in name.lower() for word in only.split(",")):
            continue
        q = sim._qpos_adr[0]
        sim._home_qpos[q : q + 2] = pose[:2]
        sim._home_qpos[q + 3 : q + 7] = math.cos(pose[2] / 2), 0.0, 0.0, math.sin(pose[2] / 2)
        sim.reset(0)
        for b in range(sim.fuel.pool_size):
            sim.fuel._park_ball(sim._data, b)
            sim.fuel.state[b], sim.fuel.owner[b] = FuelState.CHUTE_QUEUED, -1
        qpos, counts, fired, good, down, b = [], [], [], 0, set(), 0
        for tick in range(70 + EVERY * balls + 90):
            if b < balls and tick >= START and sim.intake._lane_has_room(0):
                sim.fuel.state[b], sim.fuel.owner[b] = FuelState.HOPPERED, 0
                sim.intake._s[b] = 0.0
                sim.intake._path_state[b] = PathState.MOVING
                sim.fuel.hoppers[0].append(b)
                b += 1
            c = Controls.zeros(1)
            driving = 25 <= tick < 45 + EVERY * balls
            c.chassis[0] = drive if driving else 0.0
            if to:
                c.aim, c.shoot = np.array([to]), np.ones(1, bool)
            sim.step(c)
            for e in sim.last_events:
                kind = getattr(e, "kind", "")
                fired += [e.data[0]] if kind == "FIRED" else []
                good += kind == "ARRIVAL"
            for ball in fired if to else ():
                x, y, z = sim.fuel.positions(sim._data)[ball]
                if ball not in down and z < 0.12:
                    down.add(ball)
                    good += math.hypot(x - to[0], y - to[1]) < 0.6
            qpos.append(sim._data.qpos.copy())
            counts.append((good, len(fired)))
        kept[f"q{k}"], kept[f"n{k}"] = np.array(qpos), np.array(counts)
        print(name, counts[-1])
    np.savez_compressed(out, **kept)


def film(out: Path, left: Path, right: Path, names: list[str], only: str) -> None:
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    sim = simulator()
    m, d = sim.model, mujoco.MjData(sim.model)
    w, h = 960, 720
    m.vis.global_.offwidth, m.vis.global_.offheight = w, h
    for g in range(m.ngeom):  # the hub is modelled as one block, open side and all
        if m.geom(g).name.startswith("hub"):
            top = 1.8288
            m.geom_size[g, 2], m.geom_pos[g, 2] = top / 2, top / 2
            m.geom_rgba[g] = 0.9, 0.75, 0.15, 0.35
    m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = 0.45, 0.5
    font = next(f for f in FONTS if Path(f).exists())
    big, small = ImageFont.truetype(font, 34), ImageFont.truetype(font, 26)
    renderer, cam = mujoco.Renderer(m, h, w), mujoco.MjvCamera()
    pipe = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
         f"{2 * w}x{h + 110}", "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-crf", "20", str(out)], stdin=subprocess.PIPE)  # fmt: skip
    runs = [np.load(left), np.load(right)]
    n = sim.fuel.pool_size

    def mark(at, size, rgba, kind=mujoco.mjtGeom.mjGEOM_SPHERE):
        s = renderer.scene
        if s.ngeom < s.maxgeom:
            mujoco.mjv_initGeom(s.geoms[s.ngeom], kind, np.array(size, float), np.array(at, float),
                                np.eye(3).ravel(), np.array(rgba, np.float32))  # fmt: skip
            s.ngeom += 1

    for k, (name, (_, _, _, to, (look, far, az, el))) in enumerate(SCENES.items()):
        if not any(word in name.lower() for word in only.split(",")):
            continue
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = look, far, az, el
        for t in range(20, len(runs[0][f"q{k}"])):
            frame = Image.new("RGB", (2 * w, h + 110), (18, 20, 24))
            draw = ImageDraw.Draw(frame)
            for side, run in enumerate(runs):
                q = run[f"q{k}"]
                d.qpos[:] = q[t]
                mujoco.mj_kinematics(m, d)
                renderer.update_scene(d, cam)
                a = sim.fuel._qpos0
                for past in range(20, t, 2):
                    for p in q[past][a : a + 7 * n].reshape(n, 7)[:, :3]:
                        if p[2] > 0.62:
                            mark(p, (0.025,) * 3, (1.0, 0.75, 0.1, 0.8))
                if to:
                    box = mujoco.mjtGeom.mjGEOM_BOX
                    mark((*to, 0.02), (0.6, 0.06, 0.01), (1, 0.1, 0.6, 1), box)
                    mark((*to, 0.02), (0.06, 0.6, 0.01), (1, 0.1, 0.6, 1), box)
                frame.paste(Image.fromarray(renderer.render()), (side * w, 110))
                good, shot = run[f"n{k}"][t]
                word = "within 0.6 m" if to else "in"
                clock = max(t - START, 0) * 0.02
                label = f"{names[side]}: {shot} shot, {good} {word}, {clock:.1f} s"
                draw.text((side * w + 24, 62), label,
                          font=small, fill=(255, 255, 255))  # fmt: skip
            draw.text((24, 14), f"{name}   (0.6x speed)", font=big, fill=(255, 210, 80))
            pipe.stdin.write(frame.tobytes())
    pipe.stdin.close()
    pipe.wait()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", type=Path)
    p.add_argument("--root")
    p.add_argument("--only", default="", help="scenes with one of these words, by comma")
    p.add_argument("--film", type=Path)
    p.add_argument("--left", type=Path)
    p.add_argument("--right", type=Path)
    p.add_argument("--names", nargs=2, default=("Before", "After"))
    a = p.parse_args()
    if a.root:
        sys.path.insert(0, a.root)
    if a.record:
        record(a.record, a.only)
    if a.film:
        film(a.film, a.left, a.right, a.names, a.only)


if __name__ == "__main__":
    main()
