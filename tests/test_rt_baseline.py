"""Check A-RT-0: the timing harness, watched from outside while it runs the real loops, and its gate
script on the real export of a22e8e9."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ["PWRDRIVE_NO_JOYSTICK"] = "1"

import numpy as np
import pygame
import pytest

import pwrdrive.app.cli as cli
from pwrdrive.app.pacing import MAX_SPEED_UP
from pwrdrive.assets import meshes
from pwrdrive.core import match
from pwrdrive.core.sim import Sim
from pwrdrive.render.hud import HudRenderer
from pwrdrive.render.pipeline import RenderPipeline

REPO = Path(__file__).resolve().parents[1]
HARNESS = "scripts/rt_baseline.py"
SOURCE = ("pwrdrive", "configs", "assets/field")
PANEL = 320
AUTO, OVER = 1, 3
# In the mutation tool's copy there is no .git, and the original has the history.
HISTORY = Path(os.environ.get("LEDGER_MUTATE_ORIGINAL", REPO))

spec = importlib.util.spec_from_file_location("rt_baseline", REPO / HARNESS)
rt = sys.modules["rt_baseline"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)


def git(root: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=root, capture_output=True, text=True,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def commit(root: Path) -> str:
    git(root, "add", "--all", "--force")
    git(root, "commit", "-qm", "x")
    return git(root, "rev-parse", "HEAD")


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> Path:
    """A repository whose HEAD holds exactly the harness and the simulator of this tree."""
    root = tmp_path_factory.mktemp("history") / "repo"
    skip = shutil.ignore_patterns("__pycache__", ".DS_Store")
    for name in SOURCE:
        shutil.copytree(REPO / name, root / name, ignore=skip)
    (root / "scripts").mkdir()
    shutil.copy(REPO / HARNESS, root / HARNESS)
    git(root, "init", "-q")
    commit(root)
    return root


@pytest.fixture
def repo(template, tmp_path) -> Path:
    return Path(shutil.copytree(template, tmp_path / "repo"))


@dataclass
class Csv:
    header: dict
    names: list[str]
    rows: list[list[str]]

    @classmethod
    def read(cls, path: Path) -> Csv:
        lines = path.read_text().splitlines()
        top = [x[2:].split(": ", 1) for x in lines if x.startswith("# ")]
        names, *rows = [x.split(",") for x in lines if not x.startswith("#")]
        return cls({k: json.loads(v) for k, v in top if not k.startswith("column ")}, names, rows)

    def text(self, name: str) -> list[str]:
        at = self.names.index(name)
        return [row[at] for row in self.rows]

    def __getitem__(self, name: str) -> np.ndarray:
        return np.array([float(x) if x else np.nan for x in self.text(name)])


@dataclass
class Watch:
    """What the simulator and the window did, noted by wrappers the harness does not know of."""

    sims: list[Sim] = field(default_factory=list)
    phases: list[int] = field(default_factory=list)
    poses: list[np.ndarray] = field(default_factory=list)
    reset_ms: list[float] = field(default_factory=list)
    pipelines: list[RenderPipeline] = field(default_factory=list)
    screens: list[bytes] = field(default_factory=list)
    windows: list[tuple[int, int]] = field(default_factory=list)
    panel: int = 0
    delay: dict[str, set[int]] = field(default_factory=dict)

    @property
    def ticks(self) -> int:
        return len(self.phases)

    def dawdle(self, where: str, tick: int) -> None:
        if tick in self.delay.get(where, ()):
            time.sleep(0.030)


@pytest.fixture
def watch(monkeypatch) -> Watch:
    seen = Watch()
    step, reset, start = Sim.step, Sim.reset, RenderPipeline.start
    flip, set_mode, poll = pygame.display.flip, pygame.display.set_mode, cli._controls_from_sources

    def watched_step(sim, controls):
        seen.dawdle("step", seen.ticks)
        state = step(sim, controls)
        if not any(sim is s for s in seen.sims):
            seen.sims.append(sim)
        seen.phases.append(int(state.match.match_state))
        seen.poses.append(np.concatenate([state.robot_pose.ravel(), state.fuel_pos.ravel()]))
        return state

    def watched_reset(sim, seed):
        seen.panel = PANEL if sim.model.nmesh else 0
        began = time.perf_counter()
        state = reset(sim, seed)
        seen.reset_ms.append((time.perf_counter() - began) * 1000)
        return state

    def watched_start(pipeline):
        seen.pipelines.append(pipeline)
        start(pipeline)

    def watched_flip():
        seen.dawdle("flip", seen.ticks - 1)
        screen = pygame.display.get_surface()
        main_view = (0, 0, screen.get_width() - seen.panel, screen.get_height())
        seen.screens.append(screen.subsurface(main_view).copy().get_buffer().raw)
        flip()

    def watched_mode(size, *args, **kwargs):
        seen.windows.append(size)
        return set_mode(size, *args, **kwargs)

    def watched_poll(*args, **kwargs):
        seen.dawdle("poll", seen.ticks)
        return poll(*args, **kwargs)

    monkeypatch.setattr(Sim, "step", watched_step)
    monkeypatch.setattr(Sim, "reset", watched_reset)
    monkeypatch.setattr(RenderPipeline, "start", watched_start)
    monkeypatch.setattr(pygame.display, "flip", watched_flip)
    monkeypatch.setattr(pygame.display, "set_mode", watched_mode)
    monkeypatch.setattr(cli, "_controls_from_sources", watched_poll)
    return seen


def harness(out: Path, repo: Path, *more: object, build="box", window=False, ticks=1) -> int:
    way = "--window" if window else "--no-window"
    return rt.main([str(a) for a in (
        "--build", build, way, "--ticks", ticks, "--out", out, "--repo", repo, "--desktop",
        "1000x700", *more)])  # fmt: skip


@pytest.fixture
def run(watch, template, tmp_path, capsys):
    def go(**kwargs) -> Csv:
        out = tmp_path / "run.csv"
        code = harness(out, template, **kwargs)
        assert code == 0, capsys.readouterr().err
        return Csv.read(out)

    return go


@pytest.mark.parametrize(
    ("build", "window"),
    [
        pytest.param("box", False, marks=pytest.mark.build("box")),
        pytest.param("box", True, marks=pytest.mark.build("box")),
        pytest.param("cad", False, marks=pytest.mark.build("cad")),
        pytest.param("cad", True, marks=pytest.mark.build("cad")),
    ],
)
def test_the_file_says_which_build_and_mode_really_ran(run, watch, build, window):
    csv = run(build=build, window=window, ticks=90)

    (sim,) = watch.sims
    assert (sim.model.nmesh > 100) if build == "cad" else (sim.model.nmesh == 0)
    assert csv.header["build"] == build and csv.header["meshes"] == sim.model.nmesh
    assert (csv.header["robots"], csv.header["balls"]) == (6, 504)
    assert csv.header["config"] == "configs/battleroom.toml"
    assert watch.ticks == len(csv.rows) == 90
    assert set(watch.phases) == {AUTO}, "the match runs from the first tick"

    drawn = ("render_ms", "new_picture", "picture_age_ms")
    if not window:
        assert csv.header["window"] == "no" and "window_size" not in csv.header
        assert watch.pipelines == watch.windows == watch.screens == []
        assert all(set(csv.text(name)) == {""} for name in drawn)
        return
    assert csv.header["window"] == "yes" and csv.header["video_driver"] == "dummy"
    assert csv.header["desktop"] == [1000, 700]
    assert watch.windows == [tuple(csv.header["window_size"])]
    assert watch.windows[0][0] == pytest.approx(1000 - 16, abs=2), "it fills the desktop it is told"
    (pipeline,) = watch.pipelines
    first_paint, *screens = watch.screens
    assert len(screens) == 90
    changed = [a != b for a, b in zip([first_paint, *screens], screens, strict=False)]
    new = csv["new_picture"] == 1
    assert sum(changed) >= 3, "the window showed moving pictures"
    assert not np.any(changed & ~new), "a changed screen is counted as a new picture"
    assert new.sum() <= pipeline.frame_counts()["topdown"]


@pytest.mark.build("box")
@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("ticks", [1, 33])
def test_there_is_one_row_for_each_tick(run, watch, ticks, window):
    csv = run(window=window, ticks=ticks)
    assert watch.ticks == ticks
    assert csv.header["ticks"] == ticks
    assert csv.text("tick") == [str(i) for i in range(ticks)]
    for name in ("start_s", "step_ms", "iteration_ms", "wait_ms", "load_1m"):
        assert "" not in csv.text(name), name
    assert (csv["phase"] == watch.phases).all()


@pytest.mark.build("box")
@pytest.mark.parametrize(
    ("where", "window", "column"),
    [
        ("step", True, "step_ms"),
        ("step", False, "step_ms"),
        ("flip", True, "render_ms"),
        ("poll", True, None),
        ("poll", False, None),
    ],
)
def test_a_delay_of_30_ms_shows_in_its_own_column_and_tick_only(run, watch, where, window, column):
    slow = {4, 9, 14, 19, 24, 29, 34}
    watch.delay = {where: slow}
    csv = run(window=window, ticks=40)

    at = np.isin(np.arange(40), list(slow))
    timed = {"step_ms", "iteration_ms"} | ({"render_ms"} if window else set())
    held_up = {"iteration_ms"} | ({column} if column else set())
    for name in timed:
        ms = csv[name]
        more = np.median(ms[at]) - np.median(ms[~at])
        if name in held_up:
            assert (ms[at] >= 30).all(), name
            assert more > 20, f"{name}: only the delayed ticks are slower"
        else:
            assert more < 15, f"{name} grew by {more:.1f} ms from a delay elsewhere"
    # What the loop is late by it does not wait for as well.
    assert np.median(csv["wait_ms"][at]) < 1


@pytest.mark.build("box")
def test_slow_drawing_shows_in_the_age_and_number_of_pictures_not_in_the_loop(
    run, watch, monkeypatch
):
    draw = HudRenderer.render_surface

    def slow_draw(self, *args, **kwargs):
        if threading.current_thread() is not threading.main_thread():
            time.sleep(0.200)
        return draw(self, *args, **kwargs)

    monkeypatch.setattr(HudRenderer, "render_surface", slow_draw)
    csv = run(window=True, ticks=80)
    lasted = csv["start_s"][-1]
    pictures = csv["new_picture"].sum()
    assert 2 <= pictures <= lasted / 0.200 + 1
    age = csv["picture_age_ms"]
    first = int(np.argmax(csv["new_picture"] == 1))
    assert np.isnan(age[:first]).all() and not np.isnan(age[first:]).any()
    assert age[first:].min() >= 200
    between = [i for i in range(first + 1, 80) if csv["new_picture"][i] == 0]
    assert all(age[i] > age[i - 1] for i in between), "a picture that stays grows older"
    assert np.median(csv["render_ms"]) < 100


@pytest.mark.build("box")
@pytest.mark.parametrize("window", [False, True])
def test_the_loop_is_held_to_50_hz_and_the_wait_is_not_counted_as_work(run, watch, window):
    csv = run(window=window, ticks=60)
    start, work, wait = csv["start_s"] * 1000, csv["iteration_ms"], csv["wait_ms"]
    period = np.diff(start)
    assert start[0] == 0
    assert (period[1:] >= 20 / MAX_SPEED_UP - 1).all(), "a slow tick is made up too fast"
    assert (start >= 20 * np.arange(60) - 2).all(), "the loop runs ahead of the clock"
    assert wait.max() > 5, "no tick had to wait: too slow to tell"
    left = period - (work + wait)[:-1]
    # The file holds start_s to 0.1 ms.
    assert (left > -0.11).all(), "work and wait together are longer than the tick"
    assert np.median(left) < 2, "part of the tick is in neither column"
    parts = csv["step_ms"] + (csv["render_ms"] if window else 0)
    assert (parts <= work).all()


@pytest.mark.build("box")
def test_the_load_average_is_taken_anew_in_every_tick(run, monkeypatch):
    calls = iter(range(100, 1000))
    monkeypatch.setattr(os, "getloadavg", lambda: (float(next(calls)), 7.0, 8.0))
    csv = run(ticks=5)
    before, *each, after = [csv.header["load_before"][0], *csv["load_1m"],
                            csv.header["load_after"][0]]  # fmt: skip
    assert [before, *each, after] == [100, 101, 102, 103, 104, 105, 106]
    assert csv.header["load_before"][1:] == csv.header["load_after"][1:] == [7, 8]


@pytest.mark.build("box")
def test_both_ways_simulate_the_same_and_start_the_match_again_when_it_is_over(
    watch, template, tmp_path, monkeypatch
):
    monkeypatch.setattr(match, "AUTO_DURATION", 0.4)
    monkeypatch.setattr(match, "TELEOP_DURATION", 0.6)
    monkeypatch.setattr(match, "FULL_MATCH_DURATION", 1.0)
    monkeypatch.setattr(match, "PAUSE_DURATION", 0.0)
    poses, files = {}, {}
    for name, window, ticks in (("nowin", False, 110), ("win", True, 110), ("short", True, 109)):
        watch.phases.clear()
        watch.poses.clear()
        watch.reset_ms.clear()
        out = tmp_path / f"{name}.csv"
        assert harness(out, template, window=window, ticks=ticks) == 0
        csv = files[name] = Csv.read(out)
        poses[name] = np.array(watch.poses)

        over = [i for i, phase in enumerate(watch.phases) if phase == OVER]
        assert len(over) == 2 and set(watch.phases[:over[0]]) == {1, 2}
        again = [i for i, x in enumerate(csv["restart"]) if x]
        assert again == [i + 1 for i in over]
        assert [watch.phases[i] for i in again] == [AUTO, AUTO]
        first, *resets = watch.reset_ms
        for i, took in zip(again, resets, strict=True):
            assert csv["iteration_ms"][i] >= took
    assert np.ptp(poses["win"][:50], axis=0).max() > 0.1, "something moved"
    assert np.array_equal(poses["win"], poses["nowin"])
    state = {name: csv.header["final_state"] for name, csv in files.items()}
    assert state["win"] == state["nowin"] != state["short"]


@pytest.mark.build("box")
def test_the_file_names_the_commits_of_the_simulator_and_of_the_harness(repo, tmp_path):
    source = git(repo, "rev-parse", "HEAD")
    (repo / "pwrdrive/core/sim.py").write_text("later = True\n")
    later = commit(repo)
    assert harness(tmp_path / "a.csv", repo, "--source-commit", source[:8]) == 0
    header = Csv.read(tmp_path / "a.csv").header
    assert (header["source_commit"], header["harness_commit"]) == (source, later)
    assert header["harness_changed_since"] is False

    (repo / HARNESS).write_text("print()\n")
    newest = commit(repo)
    assert harness(tmp_path / "b.csv", repo, "--source-commit", source) == 0
    header = Csv.read(tmp_path / "b.csv").header
    assert (header["harness_commit"], header["harness_changed_since"]) == (newest, True)


@pytest.mark.parametrize("name", ["pwrdrive/core/sim.py", "configs/battleroom.toml",
                                  "assets/field/rebuilt_2026.toml"])  # fmt: skip
@pytest.mark.parametrize("how", ["other text", "not there", "one more file"])
def test_a_tree_that_is_not_the_commit_it_is_said_to_be_is_not_timed(
    repo, watch, tmp_path, capsys, name, how
):
    if how == "other text":
        (repo / name).write_text((repo / name).read_text() + "\n")
    elif how == "not there":
        (repo / name).unlink()
    else:
        name = str(Path(name).with_name("extra.py"))
        (repo / name).write_text("")
    commit(repo)
    assert harness(tmp_path / "x.csv", repo) == 2
    err = capsys.readouterr().err
    assert "1 files differ" in err and name in err
    assert not (tmp_path / "x.csv").exists() and watch.sims == []


@pytest.mark.build("box")
@pytest.mark.parametrize("window", [False, True])
def test_a_cad_run_without_the_cad_files_is_refused_not_timed_as_cad(
    watch, template, tmp_path, monkeypatch, capsys, window
):
    monkeypatch.setattr(meshes, "DEFAULT_BUILD_DIR", tmp_path / "nothing")
    assert harness(tmp_path / "x.csv", template, build="cad", window=window, ticks=2) == 2
    assert "asked for the cad build, but the simulator that ran is box" in capsys.readouterr().err
    assert watch.ticks == 2 and not list(tmp_path.glob("x.csv*"))


@pytest.mark.build("box")
def test_a_loop_that_ends_early_leaves_no_file(watch, template, tmp_path, capsys, monkeypatch):
    watched = Sim.step

    def quits(sim, controls):
        if watch.ticks == 5:
            pygame.event.post(pygame.event.Event(pygame.QUIT))
        return watched(sim, controls)

    monkeypatch.setattr(Sim, "step", quits)
    assert harness(tmp_path / "x.csv", template, window=True, ticks=30) == 2
    assert watch.ticks == 7
    assert "7 of 30 ticks" in capsys.readouterr().err
    assert not list(tmp_path.glob("x.csv*"))


@pytest.mark.build("box")
def test_the_file_says_how_long_a_sleep_really_takes_here(run, monkeypatch):
    sleep = time.sleep
    monkeypatch.setattr(time, "sleep", lambda seconds: sleep(3 * seconds))
    assert 30 <= run().header["sleep_of_10_ms"] < 100


def test_an_earlier_measurement_is_not_overwritten(watch, template, tmp_path, capsys):
    (tmp_path / "x.csv").write_text("earlier\n")
    assert harness(tmp_path / "x.csv", template) == 2
    assert (tmp_path / "x.csv").read_text() == "earlier\n" and watch.sims == []


def test_without_a_real_window_the_size_is_that_of_this_macs_display():
    script = 'ObjC.import("AppKit"); var f = $.NSScreen.screens.js[0].frame.size;' \
             "f.width + ' ' + f.height"  # fmt: skip
    done = subprocess.run(
        ["osascript", "-l", "JavaScript", "-e", script], capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr
    assert rt.main_display() == tuple(int(float(x)) for x in done.stdout.split())


# --- the summary, of a file written by hand -------------------------------------------------


def by_hand(path: Path, rows: int = 1500, window: bool = True) -> None:
    """1500 ticks. Ten simulated seconds at 20 ms a tick, ten at 25 ms, ten at 40 ms: 42.5 s."""
    names = ["tick", "start_s", "phase", "restart", "step_ms", "render_ms", "iteration_ms",
             "wait_ms", "new_picture", "picture_age_ms", "load_1m"]  # fmt: skip
    header = {"source_commit": "a" * 40, "harness_commit": "b" * 40, "machine": "Mac0,0",
              "harness_changed_since": False, "build": "box", "meshes": 0, "cpus": 14,
              "window": "yes" if window else "no", "video_driver": "dummy",
              "window_size": [800, 450], "ticks": 1500, "tick_s": 0.02,
              "sleep_of_10_ms": 12.02}  # fmt: skip
    lines = [f"# {k}: {json.dumps(v)}" for k, v in header.items()] + ["# column tick: x"]
    lines.append(",".join(names))
    now = 0.0
    for i in range(rows):
        period = 20 if i < 500 else 25 if i < 1000 else 40
        work = 90 if i == 3 else 21 if 600 <= i < 614 else 10
        restart = int(i == 1200)
        if restart:
            work = 500
        drawn = [i % 100 + 1, 0, i % 2, "" if i < 10 else i % 2 + 50] if window else ["", 0, "", ""]
        lines.append(f"{i},{now / 1000:.4f},1,{restart},{i + 1},{drawn[0]},{work},{period - work},"
                     f"{drawn[2]},{drawn[3]},{3.5 if i else 9}")  # fmt: skip
        now += period
    path.write_text("\n".join(lines) + "\n")


def test_the_summary_gives_the_figures_of_the_file(tmp_path, capsys):
    path = tmp_path / "rt0_m3max_box_win.csv"
    by_hand(path)
    assert rt.main(["--summary", str(path)]) == 0
    said = capsys.readouterr().out.splitlines()
    assert all(line.startswith("MEASURED rt0_m3max_box_win: ") for line in said)
    said = [line.removeprefix("MEASURED rt0_m3max_box_win: ") for line in said]
    # 1..1500: the 95th percentile lies 0.95 of the way from 1 to 1500, and so on.
    assert said[1] == "step p50 750.50, p95 1425.05, p99 1485.01, max 1500.00 ms"
    assert said[2] == "render p50 50.50, p95 95.05, p99 99.01, max 100.00 ms"
    # 15 of the 1499 ticks that are not a restart are over 20 ms. The 99th percentile lies 0.02 of
    # the way from the 1484th, 10 ms, to the 1485th, 21 ms.
    assert said[3] == ("iteration p50 10.00, p95 10.00, p99 10.22, max 90.00 ms,"
                       " max after the first 2 s 21.00 ms, 1.00% over 20 ms")  # fmt: skip
    assert said[4] == "the match was started again at tick 1200: that iteration took 500 ms"
    assert said[5].startswith(
        "simulated over wall time 0.706, per 10 s: 1.000 0.800 0.500. A sleep of 10 ms takes 12.02"
    )
    assert said[6] == ("new pictures 17.6 a second, their age when shown"
                       " p50 50.50, p95 51.00, p99 51.00, max 51.00 ms")  # fmt: skip
    assert len(said) == 7
    for part in ("aaaaaaa timed by bbbbbbb on Mac0,0", "box build", "dummy window 800x450",
                 "1500 ticks", "load average 3.5 to 9.0 on 14 CPUs"):  # fmt: skip
        assert part in said[0]


def test_the_summary_of_a_run_without_a_window_claims_no_drawing(tmp_path, capsys):
    path = tmp_path / "x.csv"
    by_hand(path, window=False)
    assert rt.main(["--summary", str(path)]) == 0
    said = capsys.readouterr().out
    assert "no window" in said and "nan" not in said
    assert "render" not in said and "pictures" not in said


def test_a_file_that_lost_rows_has_no_summary(tmp_path, capsys):
    path = tmp_path / "x.csv"
    by_hand(path, rows=1499)
    assert rt.main(["--summary", str(path)]) == 2
    out = capsys.readouterr()
    assert out.out == "" and "1499 rows, but it says 1500 ticks" in out.err


# --- a_rt_0.sh ------------------------------------------------------------------------------

UV = """#!/bin/sh
[ "$1 $2" = "run python" ] || exit 64
shift 2
exec "{python}" "$@"
"""

# Stands in for python: says where it is, or notes how the harness was called and writes its file.
FAKE_PYTHON = """#!{python}
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
if args[0] == "-c":
    print(__file__)
    sys.exit()
here = Path.cwd()
call = dict(args=args, video=os.environ.get("SDL_VIDEODRIVER"), path=os.environ.get("PYTHONPATH"),
            under=os.environ.get("UNDER"), harness=Path(args[0]).read_text(),
            stick=(here / "pwrdrive/control/flightstick.py").exists(),
            cad=os.path.realpath(here / "assets/build"))
with open(os.environ["CALLS"], "a") as f:
    f.write(json.dumps(call) + "\\n")
out = Path(args[args.index("--out") + 1])
if os.environ.get("BREAKS", "none") in out.name:
    sys.exit("it broke")
out.write_text("rows\\n")
print(f"MEASURED {{out.stem}}: something")
"""

NAMES = [f"rt0_m3max_{b}_{w}" for b in ("box", "cad") for w in ("nowin", "win")]


def executable(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(0o755)


class Gate:
    """A checkout that has the history of a22e8e9, the harness, and a simulator that cannot run."""

    def __init__(self, home: Path):
        self.home, self.root = home, home / "checkout"
        self.bin, self.evid = home / "bin", home / "evid"
        for folder in (self.root / "scripts/gates", self.root / "pwrdrive", self.bin, self.evid,
                       self.root / "assets", home / "tmp"):  # fmt: skip
            folder.mkdir(parents=True)
        shutil.copy(REPO / HARNESS, self.root / HARNESS)
        shutil.copy(REPO / "scripts/gates/a_rt_0.sh", self.root / "scripts/gates")
        (self.root / "pwrdrive/__init__.py").write_text("raise SystemExit('not the export')\n")
        assert (REPO / "assets/build/robot/manifest.json").exists(), "run make assets"
        (self.root / "assets/build").symlink_to(REPO / "assets/build")
        executable(self.bin / "uv", UV.format(python=sys.executable))
        git(self.root, "init", "-q")
        objects = git(HISTORY, "rev-parse", "--path-format=absolute", "--git-path", "objects")
        (self.root / ".git/objects/info/alternates").write_text(objects + "\n")
        self.sha = commit(self.root)
        # As on the M3 Max, wherever this runs.
        self.model("Mac15,10")

    def model(self, name: str) -> None:
        executable(self.bin / "sysctl", f"#!/bin/sh\necho {name}\n")

    def fake(self) -> None:
        executable(self.bin / "python", FAKE_PYTHON.format(python=sys.executable))
        executable(self.bin / "uv", UV.format(python=self.bin / "python"))
        executable(self.bin / "taskpolicy",
                   '#!/bin/sh\nexport UNDER="$1"\nshift\nexec "$@"\n')  # fmt: skip

    def run(self, *args: object, **env: str) -> tuple[int, str]:
        done = subprocess.run(
            [str(self.root / "scripts/gates/a_rt_0.sh"), *map(str, args or [self.evid])],
            cwd=self.home, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900,
            env=os.environ | {"PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}",
                              "TMPDIR": str(self.home / "tmp"),
                              "CALLS": str(self.home / "calls")} | env,
        )  # fmt: skip
        assert list((self.home / "tmp").glob("a_rt_0.*")) == [], "it left its export behind"
        return done.returncode, done.stdout

    def calls(self) -> list[dict]:
        path = self.home / "calls"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def files(self) -> list[str]:
        return sorted(p.name for p in self.evid.iterdir())


@pytest.fixture
def gate(tmp_path) -> Gate:
    return Gate(tmp_path.resolve())


def test_the_gate_script_times_the_real_a22e8e9_in_all_four_ways(gate):
    code, said = gate.run(gate.evid, "--ticks", 40)
    assert code == 0, said
    assert gate.files() == [f"{name}.csv" for name in NAMES]
    runs = {name: Csv.read(gate.evid / f"{name}.csv") for name in NAMES}
    baseline = git(HISTORY, "rev-parse", "a22e8e9^{commit}")
    for name, csv in runs.items():
        head = csv.header
        assert len(csv.rows) == head["ticks"] == 40
        assert (head["source_commit"], head["harness_commit"]) == (baseline, gate.sha)
        assert head["harness_changed_since"] is False
        assert head["config"] == "configs/battleroom.toml"
        assert (head["build"], head["window"]) == (
            "cad" if "_cad_" in name else "box", "no" if name.endswith("_nowin") else "yes"
        )  # fmt: skip
        assert (head["meshes"] > 100) == ("_cad_" in name)
        assert (np.nansum(csv["new_picture"]) >= 1) == (head["window"] == "yes")
        assert f"MEASURED {name}: a22e8e9 timed by {gate.sha[:7]}" in said
    state = {name: csv.header["final_state"] for name, csv in runs.items()}
    assert state[NAMES[0]] == state[NAMES[1]] and state[NAMES[2]] == state[NAMES[3]]


def test_a_gate_run_is_15000_ticks_of_the_export_and_opens_nothing_on_the_desktop(gate):
    gate.fake()
    code, said = gate.run(gate.evid, SDL_VIDEODRIVER="cocoa", PYTHONPATH="/elsewhere")
    assert code == 0, said
    calls = gate.calls()
    outs = []
    for call in calls:
        args = call["args"]
        value = dict(zip(args, args[1:], strict=False))
        out = Path(value["--out"])
        outs.append(out.name)
        assert out.parent == gate.evid
        assert value["--ticks"] == "15000" and value["--config"] == "configs/battleroom.toml"
        assert value["--build"] == ("cad" if "_cad_" in out.name else "box")
        assert ("--window" in args, "--no-window" in args) == (
            ("nowin" not in out.name), ("nowin" in out.name)
        )  # fmt: skip
        assert (call["video"], call["path"]) == ("dummy", None)
        assert call["under"] == "-a", "the timers of an application"
        assert call["harness"] == (REPO / HARNESS).read_text() and not call["stick"]
        assert call["cad"] == str((REPO / "assets/build").resolve())
    assert outs == gate.files() == [f"{name}.csv" for name in NAMES]


def test_a_way_that_breaks_is_named_and_does_not_stop_the_others(gate):
    gate.fake()
    code, said = gate.run(gate.evid, BREAKS="box_win")
    assert code == 1
    assert gate.files() == [f"{name}.csv" for name in NAMES if name != "rt0_m3max_box_win"]
    assert re.findall("NOT MEASURED: (.*)", said) == ["rt0_m3max_box_win"]


def test_the_files_carry_the_name_of_the_machine(gate):
    gate.fake()
    gate.model("MacBookPro18,3")
    assert gate.run(gate.evid)[0] == 0
    assert gate.files() == [f"{name}.csv".replace("m3max", "m1pro") for name in NAMES]


@pytest.mark.parametrize("wrong", ["no folder", "a word too many", "another Mac", "an earlier run",
                                   "no CAD files"])  # fmt: skip
def test_the_gate_script_refuses_before_it_times_anything(gate, wrong):
    gate.fake()
    args = [gate.evid]
    if wrong == "no folder":
        args = [gate.home / "missing"]
    elif wrong == "a word too many":
        args.append("--quick")
    elif wrong == "another Mac":
        gate.model("Mac99,1")
    elif wrong == "an earlier run":
        (gate.evid / "rt0_m3max_cad_win.csv").write_text("earlier\n")
    else:
        (gate.root / "assets/build").unlink()
    before = gate.files()
    code, said = gate.run(*args)
    assert code == 1 and "NOT MEASURED" in said
    assert gate.calls() == [] and gate.files() == before
    if before:
        assert (gate.evid / before[0]).read_text() == "earlier\n"
