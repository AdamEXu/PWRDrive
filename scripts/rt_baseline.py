"""How long the simulator's loop takes on this machine, tick by tick (check A-RT-0, a measurement).

    uv run python scripts/rt_baseline.py --build box --window --config configs/battleroom.toml \\
        --ticks 15000 --out rt0_m3max_box_win.csv
    uv run python scripts/rt_baseline.py --summary rt0_m3max_*.csv

It times the pwrdrive/ of the tree it lies in, and first proves that this tree is SOURCE_COMMIT of
the repository REPO. scripts/gates/a_rt_0.sh lays it over an export of a22e8e9 that way.

With --window it is the app's own run_windowed. Without, it is the same tick (poll, step, wait for
50 Hz) and nothing else, because a22e8e9 has no windowless loop at real-time pace. In both, the
match starts at tick 0 and is started again with M, as a driver would, whenever it is over: robots
stand still after a match. Nobody drives robot 0 and no controller is opened.

SDL_VIDEODRIVER is dummy unless it is set: no window opens on the desktop. Then drawing, copying and
flipping all happen, at the size the window would have on the main display, and only macOS showing
the picture is missing from render_ms.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import astuple, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = "scripts/rt_baseline.py"
SOURCE = ("pwrdrive", "configs", "assets/field")
POST_MATCH = 3
WINDOW_S = 10.0
LATE_MS = 20.0
START_UP_S = 2.0

COLUMNS = {
    "tick": "iteration of the loop, from 0",
    "start_s": "when it began, on the wall clock, from the beginning of tick 0",
    "phase": "match state after the step: 0 pre-match, 1 auto, 2 teleop, 3 over",
    "restart": "1 where the match was reset and started again before the step",
    "step_ms": "Sim.step",
    "render_ms": "what drawing costs the loop: publish the snapshot, blit, flip. The drawing itself"
                 " runs in other threads. Empty without a window",
    "iteration_ms": "all of the iteration except the wait for 50 Hz",
    "wait_ms": "the wait for 50 Hz",
    "new_picture": "1 where a newly drawn main view was put in the window. Empty without a window",
    "picture_age_ms": "at the flip, the age of the simulator state shown in the main view",
    "load_1m": "load average over the last minute",
}  # fmt: skip


class RtError(Exception):
    pass


@dataclass(slots=True)
class Tick:
    tick: int
    start_s: float
    phase: int | None = None
    restart: int = 0
    step_ms: float | None = None
    render_ms: float | None = None
    iteration_ms: float | None = None
    wait_ms: float | None = None
    new_picture: int | None = None
    picture_age_ms: float | None = None
    load_1m: float | None = None


def since(began: float) -> float:
    return (time.perf_counter() - began) * 1000.0


class Recorder:
    """One row per iteration. The loops tell it when things begin and end."""

    def __init__(self, ticks: int):
        self.ticks = ticks
        self.rows: list[Tick] = []
        self.sim = None
        self.phase: int | None = None
        self.window: dict = {}
        self._pipeline = None
        self._shown_since: float | None = None

    @property
    def row(self) -> Tick:
        return self.rows[-1]

    @property
    def last(self) -> bool:
        return len(self.rows) == self.ticks

    def begin(self) -> bool:
        """Opens a row. True: the match is over and has to be started again in this iteration."""
        now = time.perf_counter()
        if not self.rows:
            self._zero = now
        elif self.row.wait_ms is None:
            raise RtError(f"iteration {self.row.tick} began again before it ended")
        self._began = now
        over = self.phase == POST_MATCH
        self.rows.append(Tick(len(self.rows), now - self._zero, restart=int(over)))
        return over

    def step(self, real, sim, controls):
        began = time.perf_counter()
        state = real(sim, controls)
        took = since(began)
        if self.row.step_ms is not None or self.sim not in (None, sim):
            raise RtError(f"tick {self.row.tick} stepped twice, or two simulators stepped")
        self.sim = sim
        self.row.step_ms = took
        self.row.phase = self.phase = int(state.match.match_state)
        return state

    def publish(self, real, pipeline, *args, **kwargs):
        self._pipeline = pipeline
        self._render_began = time.perf_counter()
        self.row.new_picture = 0
        return real(pipeline, *args, **kwargs)

    def take(self, real, mailbox):
        packet = real(mailbox)
        if packet is not None and mailbox is self._pipeline.topdown_frames:
            self.row.new_picture = 1
            self._shown_since = packet.t_capture
        return packet

    def flipped(self) -> None:
        if not self.rows or self.row.new_picture is None:
            return
        self.row.render_ms = since(self._render_began)
        if self._shown_since is not None:
            self.row.picture_age_ms = since(self._shown_since)

    def wait(self, tick) -> object:
        self.row.iteration_ms = since(self._began)
        began = time.perf_counter()
        waited = tick()
        self.row.wait_ms = since(began)
        self.row.load_1m = os.getloadavg()[0]
        return waited


@contextmanager
def replaced(*swaps: tuple[object, str, object]) -> Iterator[None]:
    before = [(owner, name, getattr(owner, name)) for owner, name, _ in swaps]
    try:
        for owner, name, new in swaps:
            setattr(owner, name, new)
        yield
    finally:
        for owner, name, old in before:
            setattr(owner, name, old)


def pacing(cli) -> tuple[object, str]:
    """Where the loop of this tree gets its wait from. Trees before app/pacing.py used pygame's."""
    import pygame

    return (cli, "Pacer") if hasattr(cli, "Pacer") else (pygame.time, "Clock")


def rearm(cli, sources, autons) -> None:
    """Trees before the corrected field only had auton sources to start again."""
    if hasattr(cli, "_reset_scripts"):
        cli._reset_scripts([*sources, *autons])
    else:
        cli._reset_auton(autons)


def run_without_window(config, rec: Recorder) -> None:

    from pwrdrive.app import cli
    from pwrdrive.core.sim import Sim

    sim = Sim(config, visual=cli._try_build_visual(config))
    state = sim.reset(config.seed)
    sources = cli._build_sources(config, keyboard=None)
    autons = cli._build_auton_sources(config)
    sim.start_match()
    owner, name = pacing(cli)
    clock = getattr(owner, name)()
    for _ in range(rec.ticks):
        if rec.begin():
            state = sim.reset(config.seed)
            rearm(cli, sources, autons)
            sim.start_match()
        controls = cli._controls_from_sources(sources, state, config.num_robots, autons)
        state = rec.step(Sim.step, sim, controls)
        rec.wait(lambda: clock.tick(cli.TICK_HZ))


def main_display() -> tuple[int, int]:
    """Its size in points, which is what SDL calls the desktop size, without opening an app."""

    class Rect(ctypes.Structure):
        _fields_ = [(name, ctypes.c_double) for name in ("x", "y", "width", "height")]

    if sys.platform != "darwin":
        raise RtError("the size of the display is only known on a Mac: give --desktop WxH")
    frameworks = "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
    graphics = ctypes.CDLL(frameworks)
    graphics.CGMainDisplayID.restype = ctypes.c_uint32
    graphics.CGDisplayBounds.argtypes = [ctypes.c_uint32]
    graphics.CGDisplayBounds.restype = Rect
    bounds = graphics.CGDisplayBounds(graphics.CGMainDisplayID())
    if bounds.width < 1 or bounds.height < 1:
        raise RtError("this Mac has no display now: give --desktop WxH")
    return int(bounds.width), int(bounds.height)


def run_with_window(config, rec: Recorder, desktop: tuple[int, int] | None) -> None:
    import pygame

    from pwrdrive.app import cli
    from pwrdrive.core.sim import Sim
    from pwrdrive.render.pipeline import FrameMailbox, RenderPipeline

    if desktop is None and os.environ["SDL_VIDEODRIVER"] == "dummy":
        desktop = main_display()
    get_events, flip = pygame.event.get, pygame.display.flip
    clock_owner, clock_name = pacing(cli)
    clock_type = getattr(clock_owner, clock_name)
    step, publish, take = Sim.step, RenderPipeline.publish, FrameMailbox.take

    def events(*args, **kwargs):
        if rec.begin():
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_m))
        if rec.last:
            pygame.event.post(pygame.event.Event(pygame.QUIT))
        return get_events(*args, **kwargs)

    def flip_and_note():
        flip()
        rec.flipped()

    class Clock:
        def __init__(self):
            self._clock = clock_type()

        def tick(self, fps=0):
            waited = rec.wait(lambda: self._clock.tick(fps))
            if rec.last:
                rec.window = {
                    "video_driver": pygame.display.get_driver(),
                    "desktop": list(pygame.display.get_desktop_sizes()[0]),
                    "window_size": list(pygame.display.get_surface().get_size()),
                }
            return waited

    swaps = [
        (pygame.event, "get", events),
        (pygame.display, "flip", flip_and_note),
        (clock_owner, clock_name, Clock),
        (Sim, "step", lambda sim, controls: rec.step(step, sim, controls)),
        (RenderPipeline, "publish", lambda *a, **k: rec.publish(publish, *a, **k)),
        (FrameMailbox, "take", lambda mailbox: rec.take(take, mailbox)),
    ]
    if desktop is not None:
        swaps.append((pygame.display, "get_desktop_sizes", lambda: [desktop]))
    with replaced(*swaps):
        cli.run_windowed(config, auto_start=True, pads=False)


def git(repo: Path, *args: str, text: str | None = None) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), *args], input=text, capture_output=True, text=True
    )
    if done.returncode:
        raise RtError(f"git {' '.join(args)}: {done.stderr.strip()}")
    return done.stdout


def commit_id(repo: Path, name: str) -> str:
    return git(repo, "rev-parse", "--verify", f"{name}^{{commit}}").strip()


def differences(repo: Path, commit: str, paths: tuple[str, ...]) -> list[str]:
    """The files under ``paths`` of this tree that are not those of the commit, by git's hashes."""
    committed = {}
    for line in git(repo, "ls-tree", "-r", "-z", "--full-tree", commit, "--", *paths).split("\0"):
        if line:
            what, _, path = line.partition("\t")
            committed[path] = what.split()[2]
    here = sorted(
        str(p.relative_to(ROOT))
        for top in paths
        for p in ([ROOT / top] if (ROOT / top).is_file() else (ROOT / top).rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts and p.name != ".DS_Store"
    )
    listing = "".join(f"{ROOT / p}\n" for p in here)
    hashes = git(repo, "hash-object", "--no-filters", "--stdin-paths", text=listing).split()
    now = dict(zip(here, hashes, strict=True))
    return sorted(p for p in committed.keys() | now.keys() if committed.get(p) != now.get(p))


def provenance(repo: Path, source: str) -> dict:
    commit = commit_id(repo, source)
    if wrong := differences(repo, commit, SOURCE):
        raise RtError(f"{ROOT} is not {source}: {len(wrong)} files differ: {', '.join(wrong[:5])}")
    harness = commit_id(repo, "HEAD")
    return {
        "source_commit": commit,
        "harness_commit": harness,
        "harness_changed_since": bool(differences(repo, harness, (SCRIPT,))),
    }


def machine() -> str:
    if sys.platform != "darwin":
        return platform.platform()
    done = subprocess.run(["sysctl", "-n", "hw.model"], capture_output=True, text=True, check=True)
    return done.stdout.strip()


def sleep_of_10_ms() -> float:
    """What it really takes. macOS delays the timers of a process by up to half their length,
    depending on what started it, and the loop's wait for 50 Hz is such a timer."""
    took = []
    for _ in range(40):
        began = time.perf_counter()
        time.sleep(0.010)
        took.append(since(began))
    return round(float(np.median(took)), 2)


def digest(*parts: bytes) -> str:
    return hashlib.sha256(b"".join(parts)).hexdigest()[:16]


def measure(args: argparse.Namespace) -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ["PWRDRIVE_NO_JOYSTICK"] = "1"
    if args.out.exists():
        raise RtError(f"{args.out} exists: a measurement is never overwritten")
    header = provenance(args.repo, args.source_commit)

    sys.path.insert(0, str(ROOT))
    import mujoco

    import pwrdrive
    from pwrdrive.config import load_config

    if not Path(pwrdrive.__file__).resolve().is_relative_to(ROOT):
        raise RtError(f"pwrdrive comes from {pwrdrive.__file__}, not from {ROOT}")
    config = load_config(args.config)
    meshes = {"meshes": args.build == "cad"}
    config = config.model_copy(update={"render": config.render.model_copy(update=meshes)})

    rec = Recorder(args.ticks)
    slept = sleep_of_10_ms()
    started, load_before = datetime.now(UTC), os.getloadavg()
    if args.window:
        run_with_window(config, rec, args.desktop)
    else:
        run_without_window(config, rec)
    load_after = os.getloadavg()

    if len(rec.rows) != args.ticks or rec.row.wait_ms is None:
        raise RtError(f"the loop ended after {len(rec.rows)} of {args.ticks} ticks")
    model, state = rec.sim.model, rec.sim.state()
    build = "cad" if model.nmesh else "box"
    if build != args.build:
        raise RtError(f"asked for the {args.build} build, but the simulator that ran is {build}")
    header |= {
        "config": os.path.relpath(args.config.resolve(), ROOT),
        "build": build,
        "meshes": int(model.nmesh),
        "window": "yes" if rec.window else "no",
        **rec.window,
        "ticks": args.ticks,
        "tick_s": config.solver.substeps * config.solver.timestep,
        "robots": len(state.robot_pose),
        "balls": len(state.fuel_pos),
        "final_state": digest(state.robot_pose.tobytes(), state.fuel_pos.tobytes()),
        "machine": machine(),
        "cpus": os.cpu_count(),
        "python": platform.python_version(),
        "mujoco": mujoco.__version__,
        "sleep_of_10_ms": slept,
        "started": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "load_before": [round(x, 2) for x in load_before],
        "load_after": [round(x, 2) for x in load_after],
    }
    write(args.out, header, rec.rows)


def cell(value: float | int | None) -> str:
    if value is None:
        return ""
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def write(path: Path, header: dict, rows: list[Tick]) -> None:
    lines = [f"# {key}: {json.dumps(value)}" for key, value in header.items()]
    lines += [f"# column {name}: {what}" for name, what in COLUMNS.items()]
    lines.append(",".join(f.name for f in fields(Tick)))
    lines += [",".join(map(cell, astuple(row))) for row in rows]
    unfinished = path.with_name(f"{path.name}.unfinished")
    unfinished.write_text("\n".join(lines) + "\n")
    unfinished.replace(path)


def read(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    header, rows = {}, []
    for line in path.read_text().splitlines():
        if line.startswith("# column "):
            continue
        if line.startswith("# "):
            key, _, value = line[2:].partition(": ")
            header[key] = json.loads(value)
        else:
            rows.append(line.split(","))
    names, *values = rows
    if len(values) != header["ticks"]:
        raise RtError(f"{path}: {len(values)} rows, but it says {header['ticks']} ticks")
    table = np.array([[float(x) if x else np.nan for x in row] for row in values])
    return header, dict(zip(names, table.T, strict=True))


def spread(ms: np.ndarray) -> str:
    p50, p95, p99 = np.percentile(ms, (50, 95, 99))
    return f"p50 {p50:.2f}, p95 {p95:.2f}, p99 {p99:.2f}, max {ms.max():.2f} ms"


def pace(header: dict, table: dict[str, np.ndarray]) -> tuple[float, list[float]]:
    """Simulated over wall time: in all, and in each stretch of 10 simulated seconds."""
    end = table["start_s"][-1] + (table["iteration_ms"][-1] + table["wait_ms"][-1]) / 1000.0
    marks = np.append(table["start_s"], end)
    size = round(WINDOW_S / header["tick_s"])
    stretches = np.diff(marks[::size])[: header["ticks"] // size]
    whole = header["ticks"] * header["tick_s"] / end
    return whole, [size * header["tick_s"] / s for s in stretches]


def summary(path: Path) -> list[str]:
    header, table = read(path)
    window = "no window"
    if header["window"] == "yes":
        size = "x".join(map(str, header["window_size"]))
        window = f"{header['video_driver']} window {size}"
    load = table["load_1m"]
    lines = [
        f"{header['source_commit'][:7]} timed by {header['harness_commit'][:7]}"
        f"{' (changed since)' if header['harness_changed_since'] else ''} on {header['machine']},"
        f" {header['build']} build, {header['meshes']} meshes, {window}, {header['ticks']} ticks,"
        f" load average {load.min():.1f} to {load.max():.1f} on {header['cpus']} CPUs",
        f"step {spread(table['step_ms'])}",
    ]
    if header["window"] == "yes":
        lines.append(f"render {spread(table['render_ms'])}")
    # A reset is not a tick of the match: it is timed apart.
    playing = table["restart"] == 0
    settled = playing & (table["start_s"] >= START_UP_S)
    iteration = table["iteration_ms"]
    late = 100.0 * np.mean(iteration[playing] > LATE_MS)
    after = f", max after the first 2 s {iteration[settled].max():.2f} ms" if settled.any() else ""
    lines.append(f"iteration {spread(iteration[playing])}{after}, {late:.2f}% over {LATE_MS:g} ms")
    lines += [
        f"the match was started again at tick {i}: that iteration took {iteration[i]:.0f} ms"
        for i in np.flatnonzero(~playing)
    ]
    whole, stretches = pace(header, table)
    each = " ".join(f"{x:.3f}" for x in stretches) or "shorter than 10 s"
    lines.append(f"simulated over wall time {whole:.3f}, per 10 s: {each}."
                 f" A sleep of 10 ms takes {header['sleep_of_10_ms']} ms here")  # fmt: skip
    if header["window"] == "yes":
        wall = table["start_s"][-1] + (iteration[-1] + table["wait_ms"][-1]) / 1000.0
        age = table["picture_age_ms"][~np.isnan(table["picture_age_ms"])]
        shown = f", their age when shown {spread(age)}" if age.size else ""
        lines.append(f"new pictures {table['new_picture'].sum() / wall:.1f} a second{shown}")
    return [f"MEASURED {path.stem}: {line}" for line in lines]


def size(text: str) -> tuple[int, int]:
    width, _, height = text.partition("x")
    return int(width), int(height)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--summary", nargs="+", type=Path, metavar="CSV", help="read, run nothing")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/battleroom.toml")
    parser.add_argument("--ticks", type=int, default=15000)
    parser.add_argument("--build", choices=("box", "cad"))
    parser.add_argument("--window", action=argparse.BooleanOptionalAction)
    parser.add_argument("--desktop", type=size, metavar="WxH", help="fit the window to this")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--repo", type=Path, default=ROOT, help="the repository of both commits")
    parser.add_argument("--source-commit", default="HEAD", help="which one this tree must be")
    args = parser.parse_args(argv)
    needed = args.build, args.window, args.out
    if not args.summary and (None in needed or args.ticks < 1):
        parser.error("--build, --window or --no-window, --out and at least one tick are needed")
    try:
        if not args.summary:
            measure(args)
        for path in args.summary or [args.out]:
            print("\n".join(summary(path)), flush=True)
    except RtError as e:
        print(f"rt_baseline.py: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
