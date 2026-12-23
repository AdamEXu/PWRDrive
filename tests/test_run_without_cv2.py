"""OpenCV and pygame each bundle SDL2, and macOS warns of crashes with both in one process."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from nt_rig import free_port

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "battleroom-boxes.toml"

HEADLESS = """
import sys
import pwrdrive.app.cli as cli
from pwrdrive.fakerobot.robot_sight import RobotSight

looks = []
step = RobotSight.step
RobotSight.step = lambda self, state: (looks.append(1), step(self, state))[1]
"""

WINDOWED = (
    HEADLESS
    + """
from types import SimpleNamespace
import pygame
from flightstick_rig import Rig

cli.StickReader = lambda _api: SimpleNamespace(start=lambda: Rig().reader)
Clock = pygame.time.Clock

class Counted:
    def __init__(self):
        self.real, self.ticks = Clock(), 0

    def tick(self, _fps=0):
        self.ticks += 1
        if self.ticks == 100:
            pygame.event.post(pygame.event.Event(pygame.QUIT))
        return self.real.tick()

pygame.time.Clock = Counted
"""
)

RUN = """
assert cli.main(sys.argv[1:]) == 0
assert len(looks) >= 100, "the robot perception did not run"
assert "pygame" in sys.modules
assert "cv2" not in sys.modules
"""


@pytest.mark.parametrize(
    "flags",
    [
        ["--headless", "--frames", "100"],
        [],
        ["--fsd", "--practice"],
        ["--flightstick"],
        ["--fsd", "--practice", "--flightstick"],
    ],
    ids=lambda flags: " ".join(flags) or "window",
)
def test_run_dash_never_imports_cv2(tmp_path, flags):
    script = (HEADLESS if "--headless" in flags else WINDOWED) + RUN
    argv = ["run", "--config", CONFIG, "--dash", "--nt-port", free_port(), *flags]
    if "--headless" in flags:
        argv += ["--out", tmp_path]
    done = subprocess.run(
        [sys.executable, "-c", script, *map(str, argv)],
        cwd=tmp_path,
        env=os.environ
        | {
            "PYTHONPATH": os.pathsep.join([str(REPO), str(REPO / "tests")]),
            "SDL_VIDEODRIVER": "dummy",
            "SDL_AUDIODRIVER": "dummy",
            "PWRDRIVE_NO_JOYSTICK": "1",
        },
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "SDL" not in done.stderr and "implemented in both" not in done.stderr
