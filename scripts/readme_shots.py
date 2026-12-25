"""The README's pictures: two matches played with the CAD meshes, drawn offscreen.

    MUJOCO_GL=egl uv run python -m scripts.readme_shots OUT    # Linux; leave MUJOCO_GL out on macOS

Needs the mesh cache (`make assets`). Self-driving has our robot (blue) in both matches, the other
five play at strength 0.9. OUT gets each picture as a PNG and as the WebP that docs/img/readme has.
The balls roll differently on another machine, so pick the ticks again there.
"""

from __future__ import annotations

import argparse
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

W, H = 1920, 1080
CLIP_SIZE = 1280, 720
CLIP = range(1800, 1951, 2)
BRIGHT = {"shadows": True, "shadowsize": 8192, "diffuse": 0.2, "ambient": 0.35}
SHOTS = {
    0: {"match": 1940, "field-from-above": 1736, "intake-and-pass": CLIP},
    3: {"driver-view": 1570, "self-driving": 1820},
}


def _play(seed: int, config, visual) -> tuple[dict, list[str]]:
    """The wanted ticks as (qpos, state, what the HUD shows), and the HUD's robot labels."""
    from pwrdrive.app.cli import ShotFeedback
    from pwrdrive.app.shooter_line import ShooterLine
    from pwrdrive.core.model import load_field
    from pwrdrive.core.sim import Sim
    from pwrdrive.fsd import rig as rigs
    from pwrdrive.fsd.shown import overlay

    wanted = set()
    for ticks in SHOTS[seed].values():
        wanted |= {ticks} if isinstance(ticks, int) else set(ticks)
    rigs.Sim = partial(Sim, visual=visual)
    rig = rigs.Rig(seed, config)
    rig.pilot.engage(rig.state)
    shots = ShotFeedback(load_field(config.field_file), rig.sim.robot_alliance_names, [0])
    shots.told = ShooterLine(rig.sim, 0)
    kept = {}
    while rig.state.tick < max(wanted):
        rig.step()
        state, now, on = rig.state, rig.state.tick * 0.02, rig.pilot.engaged
        events = [e for e in rig.sim.last_events if tuple(getattr(e, "data", ())) != ("manual",)]
        shots.consume(events, state, now)
        shots.tell(state, on, on)
        shown = shots.snapshot(now, state.tick) | overlay(rig.pilot, state)
        if state.tick in wanted:
            kept[state.tick] = rig.sim._data.qpos.copy(), state, shown  # noqa: SLF001
    return kept, ["keyboard", *(source.role for source in rig.sources[1:])]


def _free(model, data, size, look, distance, azimuth, elevation, fovy) -> np.ndarray:
    cam = mujoco.MjvCamera()
    cam.lookat[:] = look
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    model.vis.global_.fovy = fovy
    view = mujoco.Renderer(model, size[1], size[0])
    view.update_scene(data, cam)
    rgb = view.render()
    view.close()
    return rgb


def _save(rgb: np.ndarray, out: Path, name: str) -> None:
    image = Image.fromarray(np.ascontiguousarray(rgb))
    image.save(out / f"{name}.png")
    image.save(out / f"{name}.webp", quality=88, method=6)


def shoot(seed: int, out: Path) -> None:
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    warnings.simplefilter("ignore")
    from pwrdrive.app.cli import _try_build_visual
    from pwrdrive.config import load_config
    from pwrdrive.core.sim import Sim
    from pwrdrive.fsd.rig import CONFIG
    from pwrdrive.render.driver_view import DriverViewRenderer
    from pwrdrive.render.hud import HudOverlayState, HudRenderer
    from pwrdrive.render.pipeline import sync_render_data
    from pwrdrive.render.topdown import TopDownRenderer

    c = load_config(CONFIG)
    render = c.render.model_copy(update={"meshes": True, "width": W, "height": H})
    c = c.model_copy(
        update={"render": render, "others": c.others.model_copy(update={"strength": 0.9})}
    )
    visual = _try_build_visual(c)
    if visual is None:
        raise SystemExit("the CAD mesh cache is missing: run `make assets`")
    kept, labels = _play(seed, c, visual)

    def scene(lighting: dict):
        light = render.lighting.model_copy(update=lighting)
        lit = c.model_copy(update={"render": render.model_copy(update={"lighting": light})})
        sim = Sim(lit, visual=visual)
        sim.reset(0)
        sim.model.vis.quality.offsamples = 8
        return sim, mujoco.MjData(sim.model)

    sim, data = scene({})
    for name, tick in SHOTS[seed].items():
        if name not in ("field-from-above", "driver-view", "self-driving"):
            continue
        qpos, state, shown = kept[tick]
        sync_render_data(sim.model, data, qpos)
        driver = name == "driver-view"
        view = DriverViewRenderer(sim, "blue") if driver else TopDownRenderer(sim)
        rgb = view.render_from(data)
        view.close()
        if name != "field-from-above":
            hud = HudRenderer(margin=render.margin, world_marks=not driver)
            ov = HudOverlayState(auto_human=True, strict_auto=False, **shown)
            rgb = hud.render(rgb, state, sim.robot_alliance_names, labels, None, ov)
        _save(rgb, out, name)
    if "match" not in SHOTS[seed]:
        return

    sim, data = scene(BRIGHT)
    sync_render_data(sim.model, data, kept[SHOTS[seed]["match"]][0])
    _save(_free(sim.model, data, (W, H), (8.1, 3.0, 0.7), 6.3, 118, -19, 45), out, "match")

    at = np.array([kept[t][1].robot_pose[0, :2] for t in CLIP])
    u = np.linspace(-1.0, 1.0, len(at))
    smooth = np.stack([np.polyval(np.polyfit(u, xy, 3), u) for xy in at.T], axis=1)
    frames = []
    for tick, (x, y) in zip(CLIP, smooth, strict=True):
        sync_render_data(sim.model, data, kept[tick][0])
        rgb = _free(sim.model, data, CLIP_SIZE, (x, y, 0.4), 3.4, 120, -20, 42)
        frames.append(Image.fromarray(np.ascontiguousarray(rgb)))
    (out / "intake-and-pass").mkdir(exist_ok=True)
    for n, frame in enumerate(frames):
        frame.save(out / "intake-and-pass" / f"{n:03d}.png")
    small = [f.resize((960, 540), Image.Resampling.LANCZOS) for f in frames]
    small[0].save(out / "intake-and-pass.webp", save_all=True, append_images=small[1:],
                  duration=40, loop=0, quality=60, method=4)  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    out = p.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(len(SHOTS), get_context("spawn")) as pool:
        for job in [pool.submit(shoot, seed, out) for seed in SHOTS]:
            job.result()


if __name__ == "__main__":
    main()
