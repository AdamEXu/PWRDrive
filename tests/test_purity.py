"""Headless-purity contract tests (DESIGN §3.0).

1. Grep-lint: core/ must not contain display tokens (Renderer|GLContext|glfw|egl|
   osmesa|pygame).
2. Subprocess: with MUJOCO_GL=disabled, the full construct -> reset -> step cycle runs
   without importing pygame or any GL module.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CORE = REPO / "pwrdrive" / "core"

_BANNED = re.compile(r"Renderer|GLContext|(?i:glfw|egl|osmesa|pygame)")


def test_core_contains_no_display_tokens():
    offenders: list[str] = []
    for py in sorted(CORE.glob("*.py")):
        for lineno, line in enumerate(py.read_text().splitlines(), 1):
            if _BANNED.search(line):
                offenders.append(f"{py.name}:{lineno}: {line.strip()}")
    assert not offenders, "display tokens found in core/:\n" + "\n".join(offenders)


_HEADLESS_SCRIPT = """
import sys
import numpy as np
from pwrdrive.config.models import Config, RobotEntry
from pwrdrive.core.sim import Controls, Sim

cfg = Config(robots=(RobotEntry(name="r0", start_pose=(8.0, 4.0, 0.0)),))
sim = Sim(cfg)
sim.reset(42)
c = Controls.zeros(1)
for t in range(100):
    c.chassis[0] = [2.0 * np.sin(t * 0.1), np.cos(t * 0.1), 0.5]
    sim.step(c)
state = sim.state()
assert state.tick == 100

bad = sorted(
    m
    for m in sys.modules
    if m.split(".")[0] in {"pygame", "glfw", "OpenGL"}
    or "egl" in m.lower()
    or "osmesa" in m.lower()
)
assert not bad, f"display modules imported: {bad}"
print("PURITY_OK")
"""


def test_headless_cycle_touches_no_display_libs():
    env = dict(os.environ, MUJOCO_GL="disabled")
    result = subprocess.run(
        [sys.executable, "-c", _HEADLESS_SCRIPT],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO,
        timeout=120,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "PURITY_OK" in result.stdout


# --- build step 5: visual-asset dependency direction -------------------------------

def test_core_does_not_import_render_or_assets_at_module_level():
    """DESIGN §2 dependency rule + step-5 purity: core/ modules must not import the
    render or assets layers at module scope. Camera/mesh/tag definitions reach core as
    DATA (the VisualAssets bundle passed to build_mjcf), prepared OUTSIDE core; the
    rendering stays in render/. A top-level `import pwrdrive.render`/`pwrdrive.assets`
    in core/ would invert the arrow. (A TYPE_CHECKING-guarded import is allowed — it is
    not executed at runtime — so we only flag unguarded top-level imports.)"""
    import ast

    offenders: list[str] = []
    for py in sorted(CORE.glob("*.py")):
        tree = ast.parse(py.read_text())
        for node in ast.walk(tree):
            # only module-level statements (not inside functions / TYPE_CHECKING blocks)
            if not isinstance(node, ast.Module):
                continue
            for stmt in node.body:
                mods: list[str] = []
                if isinstance(stmt, ast.Import):
                    mods = [a.name for a in stmt.names]
                elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                    mods = [stmt.module]
                for mod in mods:
                    if mod.startswith(("pwrdrive.render", "pwrdrive.assets")):
                        offenders.append(f"{py.name}: top-level import {mod}")
    assert not offenders, "core imports render/assets at module level:\n" + "\n".join(offenders)
