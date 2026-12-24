"""Films of self-driving, drawn from the states `scripts.fsd_measure --record` kept.

    uv run python -m scripts.fsd_film drive STATES.npz OUT.mp4
    uv run python -m scripts.fsd_film engages OUT.mp4 SEED:TRY ...    # runs them again
    uv run python -m scripts.fsd_film match OUT.mp4 --seed 0 --alliance red    # plays one

`match` shows the window as `pwrdrive run --fsd` draws it, at 25 frames a second. For the others the
motion is the box build's, tick for tick, resampled from 50 to 30 frames a second. The view is
the simulator's own top-down camera with the box shapes, the trench roofs made see-through.
"""

from __future__ import annotations

import argparse
import math
import os
import pickle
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
    ffmpeg = _encoder(out, FPS)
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


def _encoder(out: Path, fps: int) -> subprocess.Popen:
    return subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{WIDTH}x{HEIGHT}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "20",
         "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE,
    )  # fmt: skip


def _join(pieces: list[Path], tmp: Path, out: Path) -> None:
    (tmp / "list").write_text("".join(f"file '{p}'\n" for p in pieces))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i",
                    str(tmp / "list"), "-c", "copy", "-movflags", "+faststart", str(out)],
                   check=True)  # fmt: skip


def _window(job) -> None:
    config, frames, out, others = job
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    warnings.simplefilter("ignore")
    import pygame

    from pwrdrive.core.sim import Sim
    from pwrdrive.render.hud import HudOverlayState, HudRenderer
    from pwrdrive.render.pipeline import sync_render_data
    from pwrdrive.render.topdown import TopDownRenderer

    sim = Sim(config)
    sim.reset(0)
    data = mujoco.MjData(sim.model)
    view, hud = TopDownRenderer(sim), HudRenderer(margin=config.render.margin)
    names = sim.robot_alliance_names
    labels = ["keyboard", *others]
    ffmpeg = _encoder(out, 25)
    for qpos, state, shown in pickle.loads(Path(frames).read_bytes()):
        sync_render_data(sim.model, data, qpos)
        ov = HudOverlayState(auto_human=True, strict_auto=False, **shown)
        surf = hud.render_surface(view.render_from(data), state, names, labels, None, ov)
        ffmpeg.stdin.write(np.transpose(pygame.surfarray.array3d(surf), (1, 0, 2)).tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    view.close()


def match(out: Path, seed: int, red: bool, config: Path | None, workers: int) -> None:
    from pwrdrive.config import load_config
    from pwrdrive.fsd.rig import CONFIG, Rig, mirrored
    from pwrdrive.fsd.shown import overlay

    warnings.simplefilter("ignore")
    c = load_config(config or CONFIG)
    c = mirrored(c) if red else c
    render = c.render.model_copy(update={"width": WIDTH, "height": HEIGHT})
    c = c.model_copy(update={"render": render})
    rig, frames = Rig(seed, c), []
    rig.pilot.engage(rig.state)
    while int(rig.state.match.match_state) != 3 and rig.pilot.engaged:
        rig.step()
        if rig.state.tick % 2 == 0:
            frames.append((rig.sim._data.qpos.astype(np.float32), rig.state,  # noqa: SLF001
                           overlay(rig.pilot, rig.state)))  # fmt: skip
    others = [getattr(source, "role", "scripted") for source in rig.sources[1:]]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        jobs = []
        for part in np.array_split(np.arange(len(frames)), workers):
            kept = Path(tmp) / f"{len(jobs)}.pkl"
            kept.write_bytes(pickle.dumps(frames[part[0] : part[-1] + 1]))
            jobs.append((c, kept, Path(tmp) / f"{len(jobs)}.mp4", others))
        frames.clear()
        with ProcessPoolExecutor(workers, get_context("spawn")) as pool:
            list(pool.map(_window, jobs))
        _join([j[2] for j in jobs], Path(tmp), out)
    points = rig.state.match.match_points
    print(f"{out}: seed {seed}, we are {'red' if red else 'blue'}, "
          f"red {int(points[0])} blue {int(points[1])}")  # fmt: skip


def film(parts: list[tuple], out: Path, workers: int) -> None:
    """`parts`: (states, frames, captions) each, shown one after another."""
    out.parent.mkdir(parents=True, exist_ok=True)
    pieces = max(1, round(workers / len(parts)))
    with tempfile.TemporaryDirectory() as tmp:
        jobs = []
        for states, frames, captions in parts:
            cut = np.linspace(0, len(frames), pieces + 1).astype(int)
            jobs += [(states, frames[a:b], captions[a:b], Path(tmp) / f"{len(jobs) + n}.mp4")
                     for n, (a, b) in enumerate(zip(cut[:-1], cut[1:], strict=True))]  # fmt: skip
        with ProcessPoolExecutor(workers, get_context("spawn")) as pool:
            list(pool.map(_render, jobs))
        _join([j[3] for j in jobs], Path(tmp), out)
    print(f"{out}: {sum(len(p[1]) for p in parts) / FPS:.0f} s")


def _times(first: int, last: int) -> list[tuple[float, int]]:
    n = int((last - first) / TICK_HZ * FPS)
    return [(first + k * TICK_HZ / FPS, last) for k in range(n)]


def drive(states: Path, out: Path, seconds: float, workers: int) -> None:
    with np.load(states) as d:
        ticks, scored, points, seed = d["tick"], d["scored"], d["points"], int(d["seed"])
        held = d["held"]
    frames = _times(0, min(len(ticks) - 1, round(seconds * TICK_HZ)))
    captions = []
    for at, _ in frames:
        k = int(at)
        captions.append(f"self-driving, match seed {seed}   {at / TICK_HZ:5.1f} s   "
                        f"holds {held[k]}   BALLS SCORED {scored[k]}   points {points[k]}"
                        )  # fmt: skip
    film([(states, frames, captions)], out, workers)


def engages(out: Path, tries: list[str], workers: int) -> None:
    from scripts.fsd_measure import engage

    keep = out.parent / "work"
    keep.mkdir(parents=True, exist_ok=True)
    wanted: dict[int, list[int]] = {}
    for t in tries:
        seed, k = map(int, t.split(":"))
        wanted.setdefault(seed, []).append(k)
    with ProcessPoolExecutor(workers, get_context("spawn")) as pool:
        runs = [pool.submit(engage, seed, max(ks) + 1, keep, 150, tuple(ks))
                for seed, ks in wanted.items()]  # fmt: skip
        done = {(t["seed"], t["k"]): t for r in runs for t in r.result()}
    parts = []
    for n, t in enumerate(tries, 1):
        t = done[tuple(map(int, t.split(":")))]
        a, b = t["rows"]
        speed, deg = math.hypot(*t["vel"]), math.degrees(t["pose"][2])
        text = (f"engage {n} of {len(tries)}: {t['where']}, heading {deg:.0f} deg, "
                f"moving {speed:.1f} m/s")  # fmt: skip
        frames = [(float(a), a)] * FPS + _times(a, b - 1)
        captions = [text + "   engaging"] * FPS
        captions += [f"{text}   {(at - a) / TICK_HZ:4.1f} s" for at, _ in frames[FPS:]]
        print(text, "ok" if t["ok"] else "LATE", "after", t["took"], "s")
        parts.append((keep / f"engage_{t['seed']}.npz", frames, captions))
    film(parts, out, workers)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="what", required=True)
    a = sub.add_parser("drive")
    a.add_argument("states", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--seconds", type=float, default=90.0)
    b = sub.add_parser("engages")
    b.add_argument("out", type=Path)
    b.add_argument("tries", nargs="+", metavar="SEED:TRY", help="as the measure names them")
    c = sub.add_parser("match")
    c.add_argument("out", type=Path)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--alliance", choices=("blue", "red"), default="blue")
    c.add_argument("--config", type=Path, help="instead of configs/fsd.toml")
    for q in (a, b, c):
        q.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.what == "drive":
        drive(args.states, args.out, args.seconds, args.workers)
    elif args.what == "match":
        match(args.out, args.seed, args.alliance == "red", args.config, args.workers)
    else:
        engages(args.out, args.tries, args.workers)


if __name__ == "__main__":
    main()
