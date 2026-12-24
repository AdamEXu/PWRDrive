"""``scripts/feel_check.py`` as a process: the numbers it prints and the pictures it leaves."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

os.environ["SDL_VIDEODRIVER"] = "dummy"

import numpy as np
import pygame
import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "feel_check.py"

METRICS = {
    "A release_stop": ["release_speed", "stop_time_s", "stop_dist_m"],
    "B wall_release": [
        "settle_time_s",
        "push_N_at_0.2s",
        "push_N_at_0.3s",
        "max_push_N_after_0.3s",
        "wall_slide_m_2s",
    ],
    "C transitions": [
        "sprint+x_settle_s",
        "strafe+y_settle_s",
        "diag-x-y_settle_s",
        "speed_overshoot_mps",
    ],
    "D wall_push_held": ["mean_push_N", "min_push_N", "held_slide_m_3s"],
}
STRIPS = {
    "feel_release_stop.png": 5,
    "feel_wall_release.png": 4,
    "feel_transitions.png": 9,
    "feel_wall_push_held.png": 3,
}
FRAME_W, FRAME_H = 420, 220
PIXEL = (16.541 + 2 * 0.5) / FRAME_W  # m: the field and its margin fill the width
CORNER = np.array([-0.5, 8.069 / 2 - FRAME_H / 2 * PIXEL])

# Today the first maneuver is refused where it starts (see the last test). Its robot is moved to
# the open lane at x = 6.4; everything else is the script as it is.
ON_A_LEGAL_LANE = f"""
import importlib.util, sys
spec = importlib.util.spec_from_file_location("feel_check", {str(SCRIPT)!r})
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)
start = script._sim
script._sim = lambda pose: start((6.4, 1.0, 0.0) if pose == (5.3, 1.0, 0.0) else pose)
script.main()
"""


def run(folder: Path, *argv: str) -> subprocess.CompletedProcess:
    path = os.pathsep.join(p for p in (str(REPO), os.environ.get("PYTHONPATH", "")) if p)
    return subprocess.run(
        [sys.executable, *argv],
        cwd=folder,
        env=os.environ | {"PYTHONPATH": path},
        capture_output=True,
        text=True,
        timeout=600,
    )


def metrics(output: str) -> dict[str, dict[str, float]]:
    found: dict[str, dict[str, float]] = {}
    for line in output.splitlines():
        if title := re.fullmatch(r"  (\w \w+):", line):
            found[title[1]] = {}
        elif value := re.fullmatch(r" +(?!strip)(\S+): (\S+)", line):
            found[list(found)[-1]][value[1]] = float(value[2])
    return found


def robot_track(path: Path, frames: int) -> np.ndarray:
    """Field (x, y) of the blue bumper in each frame of a strip."""
    pixels = np.transpose(pygame.surfarray.array3d(pygame.image.load(path)), (1, 0, 2)).astype(int)
    assert pixels.shape == (FRAME_H, frames * FRAME_W, 3), path.name
    track = []
    for frame in np.split(pixels, frames, axis=1):
        blue = (frame[..., 2] > 100) & (frame[..., 0] < 60) & (frame[..., 1] < 60)
        ys, xs = np.nonzero(blue)
        # The bumper is 0.914 m square, 22 pixels; an intake or a turret may cover some of it.
        assert blue.sum() > 200, f"no robot in a frame of {path.name}"
        track.append(((xs.min() + xs.max()) / 2, FRAME_H - (ys.min() + ys.max()) / 2))
    return np.array(track) * PIXEL + CORNER


def test_feel_check_writes_png_strips_and_metrics(tmp_path):
    result = run(tmp_path, "-c", ON_A_LEGAL_LANE)
    assert result.returncode == 0, result.stderr
    found = metrics(result.stdout)
    assert {k: list(v) for k, v in found.items()} == METRICS
    a, b, c, d = found.values()
    numbers = [v for m in found.values() for v in m.values()]
    assert np.isfinite(numbers).all(), found

    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(STRIPS)
    assert re.findall(r"strip: (\S+)", result.stdout) == list(STRIPS)
    stop, wall, turns, shove = (robot_track(tmp_path / n, k) for n, k in STRIPS.items())

    # Bounds of tests/test_drive_feel.py; the command is 3.5 m/s.
    assert a["release_speed"] == pytest.approx(3.5, abs=0.1)
    assert 0.3 <= a["stop_time_s"] <= 0.6
    assert 0.5 <= a["stop_dist_m"] <= 1.0
    assert np.ptp(stop[:, 0]) < 4 * PIXEL, "it drives along y"
    assert stop[1, 1] - stop[0, 1] > 5 * PIXEL, "the second frame is 0.12 s after the release"
    assert stop[-1, 1] - stop[0, 1] == pytest.approx(a["stop_dist_m"], abs=2 * PIXEL)
    assert stop[3:, 1] == pytest.approx(stop[-1, 1], abs=PIXEL), "standing 0.62 s after it"

    assert 0.0 < b["settle_time_s"] <= 0.3
    assert 30 > b["push_N_at_0.2s"] > 0
    assert b["push_N_at_0.2s"] > b["max_push_N_after_0.3s"] > 0
    assert b["wall_slide_m_2s"] < 0.02
    for against_the_wall in (wall, shove):
        assert (np.ptp(against_the_wall, axis=0) <= PIXEL).all()
        assert against_the_wall[0] == pytest.approx([15.31, 1.24], abs=2 * PIXEL)

    settle = [c[f"{leg}_settle_s"] for leg in ("sprint+x", "strafe+y", "diag-x-y")]
    assert all(0.2 < t <= 1.5 for t in settle), settle
    assert 0.0 < c["speed_overshoot_mps"] < 0.05
    sprint, strafe, diagonal = (np.diff(leg, axis=0) for leg in np.split(turns, 3))
    assert (sprint[:, 0] > 1.0).all() and (np.abs(sprint[:, 1]) < 0.15).all(), "+x"
    assert (strafe[:, 1] > 1.0).all(), "+y"
    assert (diagonal[-1] < -0.5).all(), "-x and -y, once it has stopped going +y"

    # Four modules at the supply limit stall at 474 N; the raised wrist takes some of the bus.
    assert 0.9 * 474 < d["min_push_N"] <= d["mean_push_N"] < 1.05 * 474
    assert d["held_slide_m_3s"] < 0.02


def test_feel_check_writes_where_out_says_and_only_numbers_with_no_png(tmp_path):
    pictures = run(tmp_path, "-c", ON_A_LEGAL_LANE, "--out", "a/shots")
    assert pictures.returncode == 0, pictures.stderr
    assert sorted(p.name for p in (tmp_path / "a" / "shots").iterdir()) == sorted(STRIPS)
    numbers = run(tmp_path, "-c", ON_A_LEGAL_LANE, "--out", "b", "--no-png")
    assert numbers.returncode == 0, numbers.stderr
    assert list((tmp_path / "b").iterdir()) == []
    assert "strip" not in numbers.stdout
    assert metrics(numbers.stdout) == metrics(pictures.stdout) != {}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a", "b"]


def test_today_feel_check_as_shipped_stops_at_its_first_start_pose(tmp_path):
    """No design item covers this: the script starts maneuver A inside a trench leg, which
    ``Sim.reset`` refuses."""
    result = run(tmp_path, str(SCRIPT))
    assert result.returncode == 1, "it runs again: drop ON_A_LEGAL_LANE and this test"
    assert "start pose (5.300, 1.000, 0.000) overlaps" in result.stderr
    assert "'trench_blue_low_leg_hi'" in result.stderr
    assert metrics(result.stdout) == {}
    assert list(tmp_path.iterdir()) == []
