"""Films of self-driving, drawn from the states `scripts.fsd_measure --record` kept.

    uv run python -m scripts.fsd_film drive STATES.npz OUT.mp4
    uv run python -m scripts.fsd_film engages OUT.mp4       # runs and films five awkward engages

The motion is the box build's, tick for tick, resampled from 50 to 30 frames a second. The view is
the simulator's own top-down camera with the box shapes, the trench roofs made see-through.
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np

FPS, TICK_HZ = 30, 50
WIDTH, HEIGHT = 1600, 900
JUMP = 0.3  # m in a tick: a ball that was parked or launched, not one that rolled


def _between(a: np.ndarray, b: np.ndarray, u: float) -> np.ndarray:
    out = a + u * (b - a)
    return np.where(np.abs(b - a) > JUMP, a if u < 0.5 else b, out)


def _render(job) -> None:
    states, frames, captions, out = job
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    warnings.simplefilter("ignore")
    import pygame

    from pwrdrive.config import load_config
    from pwrdrive.core.sim import Sim
    from pwrdrive.fsd.rig import CONFIG
    from pwrdrive.render.hud import HudOverlayState, HudRenderer
    from pwrdrive.render.pipeline import sync_render_data
    from pwrdrive.render.topdown import TopDownRenderer

    config = load_config(CONFIG)
    render = config.render.model_copy(update={"width": WIDTH, "height": HEIGHT})
    sim = Sim(config.model_copy(update={"render": render}))
    sim.reset(0)
    for g in range(sim.model.ngeom):
        if sim.model.geom(g).name.endswith("_ceiling"):
            sim.model.geom_rgba[g, 3] = 0.3
    data = mujoco.MjData(sim.model)
    view, hud = TopDownRenderer(sim), HudRenderer(margin=render.margin)
    d = dict(np.load(states))
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20",
         "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    for (at, last), caption in zip(frames, captions, strict=True):
        k = min(int(at), last)
        n = min(k + 1, last)
        sync_render_data(sim.model, data, _between(d["qpos"][k], d["qpos"][n], at - int(at)))
        rgb = view.render_from(data)
        surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
        goal, beyond = d["goal"][k], d["beyond"][k]
        kind = "SCORE" if goal[2] else "PICKUP"
        marks = () if np.isnan(goal[0]) else ((goal[0], goal[1], f"GOAL: {kind}"),)
        if not np.isnan(beyond[0]):
            marks += ((beyond[0], beyond[1], "next: " + ("score" if beyond[2] else "pickup")),)
        path = d["path"][k]
        ov = HudOverlayState(
            fsd_path=() if np.isnan(path[0, 0]) else tuple(map(tuple, path.tolist())),
            fsd_goals=marks, you_markers=((*d["pose"][k, 0, :2], 1),),
        )  # fmt: skip
        hud._fsd_marks(surf, WIDTH, HEIGHT, ov)  # noqa: SLF001
        hud._you_markers(surf, WIDTH, HEIGHT, ov)  # noqa: SLF001
        hud._panel(surf, (0, 0, WIDTH, 40), 215)  # noqa: SLF001
        speed = float(np.hypot(*d["vel"][k, :2]))
        text = f"{speed:4.1f} m/s   " + ("" if np.isnan(goal[0]) else f"going to {kind}   ")
        hud._blit_text(surf, text, hud._font_med, (80, 220, 255), (12, 5))  # noqa: SLF001
        hud._blit_text(surf, caption, hud._font_small, (235, 235, 235),  # noqa: SLF001
                       (WIDTH - 12, 10), right=True)  # fmt: skip
        ffmpeg.stdin.write(np.transpose(pygame.surfarray.array3d(surf), (1, 0, 2)).tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    view.close()


def film(states: Path, frames: list, captions: list[str], out: Path, workers: int) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    cut = np.linspace(0, len(frames), workers + 1).astype(int)
    with tempfile.TemporaryDirectory() as tmp:
        parts = [Path(tmp) / f"{i}.mp4" for i in range(workers)]
        jobs = [(states, frames[a:b], captions[a:b], p)
                for a, b, p in zip(cut[:-1], cut[1:], parts, strict=True)]  # fmt: skip
        with ProcessPoolExecutor(workers, get_context("spawn")) as pool:
            list(pool.map(_render, jobs))
        (Path(tmp) / "list").write_text("".join(f"file '{p}'\n" for p in parts))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i",
                        str(Path(tmp) / "list"), "-c", "copy", "-movflags", "+faststart", str(out)],
                       check=True)  # fmt: skip
    print(f"{out}: {len(frames) / FPS:.0f} s")


def _times(first: int, last: int) -> list[tuple[float, int]]:
    n = int((last - first) / TICK_HZ * FPS)
    return [(first + k * TICK_HZ / FPS, last) for k in range(n)]


def drive(states: Path, out: Path, seconds: float, workers: int) -> None:
    with np.load(states) as d:
        ticks, changes, seed = d["tick"], d["changes"], int(d["seed"])
    frames = _times(0, min(len(ticks) - 1, round(seconds * TICK_HZ)))
    captions = []
    for at, _ in frames:
        done = int(((changes[:, 0] <= ticks[int(at)]) & (changes[:, 1] == 1)).sum())
        captions.append(f"self-driving, hand-written   match seed {seed}   {at / TICK_HZ:5.1f} s   "
                        f"goals reached {done}")  # fmt: skip
    film(states, frames, captions, out, workers)


def engages(out: Path, seed: int, workers: int) -> None:
    from scripts.fsd_measure import engage

    keep = out.parent / "work"
    tries = engage(seed, 24, keep, linger=200)
    picked: list[dict] = []
    for kind in ("in a trench", "on a bump", "against a robot", "near a structure") * 2:
        left = [t for t in tries if t["where"] == kind and t not in picked]
        if left and len(picked) < 5:
            picked.append(left[0])
    frames, captions = [], []
    for n, t in enumerate(picked, 1):
        a, b = t["rows"]
        speed, deg = math.hypot(*t["vel"]), math.degrees(t["pose"][2])
        text = (f"engage {n} of {len(picked)}: {t['where']}, heading {deg:.0f} deg, "
                f"moving {speed:.1f} m/s")  # fmt: skip
        hold = [(float(a), a)] * FPS
        run = _times(a, b - 1)
        frames += hold + run
        captions += [text + "   engaging"] * len(hold) + [text] * len(run)
        print(text, "ok" if t["ok"] else "FAILED")
    film(keep / f"engage_{seed}.npz", frames, captions, out, workers)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="what", required=True)
    a = sub.add_parser("drive")
    a.add_argument("states", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--seconds", type=float, default=90.0)
    b = sub.add_parser("engages")
    b.add_argument("out", type=Path)
    b.add_argument("--seed", type=int, default=100)
    for q in (a, b):
        q.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.what == "drive":
        drive(args.states, args.out, args.seconds, args.workers)
    else:
        engages(args.out, args.seed, args.workers)


if __name__ == "__main__":
    main()
