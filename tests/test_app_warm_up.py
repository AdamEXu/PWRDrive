"""What the app compiles before its window opens."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# A kernel read from the cache counts as well, so a warm cache hides nothing.
A_SHOT = """
import sys
sys.path.insert(0, "tests")
import pygame
from app_rig import App, box_config
from numba.core.registry import CPUDispatcher
from pwrdrive.config import load_config

def compiled():
    return {(m, k): set(f.overloads) for m, mod in list(sys.modules.items())
            if m.startswith("pwrdrive") for k, f in vars(mod).items()
            if isinstance(f, CPUDispatcher)}

before, open_window = {}, pygame.display.set_mode

def window(*args, **kwargs):
    before.update(before or compiled())
    return open_window(*args, **kwargs)

def script(app):
    while not app.kinds("FIRED"):
        yield 5

pygame.display.set_mode = window
field = load_config("configs/battleroom-v4.toml").field_file
config = box_config(fuel={"preload": 3}).model_copy(update={"field_file": field})
App().run(config, script, auto_start=True, max_ticks=400)
after = compiled()
assert after["pwrdrive.core.strikes", "arc_strike"] and after["pwrdrive.core.fouls", "tick"]
late = sorted(".".join(k) for k, v in after.items() if v - before.get(k, set()))
sys.exit(f"compiled after the window opened: {late}" if late else 0)
"""


@pytest.mark.build("box")
def test_nothing_compiles_from_the_window_to_the_first_shot():
    done = subprocess.run([sys.executable, "-c", A_SHOT], cwd=REPO, capture_output=True, text=True,
                          timeout=600)  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
