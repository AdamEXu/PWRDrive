"""Build step 7 (final polish) checks: the headless Linux-proof driver, the shipped
dev-task/CI/ignore artifacts, and config ergonomics.

These guard the polish deliverables against silent rot:
  * scripts/linux_proof.py runs the full reset->step->state->record + determinism cycle
    and imports only the headless core/config/record layers (no render/app/GL).
  * the Makefile, CI workflow, .gitignore, and headless-proof doc exist with their
    load-bearing targets/entries.
  * both checked-in configs load, and the all-commented default.toml == code defaults.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

from pwrdrive.config import load_config
from pwrdrive.config.models import Config

REPO = Path(__file__).resolve().parents[1]


# --- the Linux-proof driver ------------------------------------------------------------

def test_linux_proof_driver_runs_headless_cycle():
    """scripts/linux_proof.py's cycle runs and its purity/determinism assertions pass.

    Run in a FRESH subprocess with MUJOCO_GL=disable — exactly how the CI ubuntu job and
    the container invoke it. (Running it in-process would fail the driver's own purity
    assertion, since an earlier pytest test in the shared interpreter may already have
    imported pygame — which is precisely the pollution the subprocess boundary avoids.)"""
    env = dict(os.environ, MUJOCO_GL="disable")
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "linux_proof.py")],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO,
        timeout=180,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "LINUX_HEADLESS_PROOF_OK" in result.stdout


def test_linux_proof_driver_imports_only_headless_layers():
    """The proof driver must not import pwrdrive.render / pwrdrive.app (would invert the
    headless boundary — it has to run where those can't). Static import-graph check."""
    src = (REPO / "scripts" / "linux_proof.py").read_text()
    tree = ast.parse(src)
    offenders: list[str] = []
    for node in ast.walk(tree):
        mods: list[str] = []
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods = [node.module]
        for mod in mods:
            if mod.startswith(("pwrdrive.render", "pwrdrive.app")):
                offenders.append(mod)
    assert not offenders, f"linux_proof.py imports non-headless layers: {offenders}"


# --- shipped polish artifacts ----------------------------------------------------------

def test_makefile_has_required_targets():
    mk = (REPO / "Makefile").read_text()
    for target in (
        "test",
        "headless-test",
        "perf",
        "linux-proof",
        "run",
        "battleroom",
        "assets",
        "lint",
    ):
        assert f"{target}:" in mk, f"Makefile missing '{target}' target"


def test_ci_workflow_present_and_headless():
    ci = REPO / ".github" / "workflows" / "ci.yml"
    assert ci.exists(), "CI workflow missing"
    text = ci.read_text()
    # Two jobs, and the headless job pins MUJOCO_GL=disable.
    assert "macos" in text and "headless-core" in text
    assert "MUJOCO_GL: disable" in text


def test_gitignore_covers_generated_artifacts():
    gi = (REPO / ".gitignore").read_text()
    for entry in ("__pycache__", ".venv", "sessions/", "assets/build/", "MUJOCO_LOG.TXT"):
        assert entry in gi, f".gitignore missing {entry!r}"


def test_headless_proof_doc_present():
    assert (REPO / "docs" / "linux_headless_proof.md").exists()


def test_no_stray_main_stub():
    """The uv-init 'Hello from pwrdrive!' stub was removed; the entry point is the
    pwrdrive console script (pyproject [project.scripts])."""
    assert not (REPO / "main.py").exists()


# --- config ergonomics -----------------------------------------------------------------

def test_default_config_all_commented_equals_defaults():
    """configs/default.toml overrides nothing (everything commented) -> code defaults."""
    from_file = load_config(REPO / "configs" / "default.toml")
    assert from_file == Config()


def test_battleroom_config_loads_six_robots():
    cfg = load_config(REPO / "configs" / "battleroom.toml")
    assert cfg.num_robots == 6
    reds = sum(1 for r in cfg.robots if r.alliance.value == "red")
    assert reds == 3


def test_solver_threads_must_be_one_at_model_build():
    """solver.threads is a header-documented determinism contract (single-threaded MuJoCo,
    DESIGN §3.1). Building a model with threads != 1 raises loudly rather than silently
    recording a false contract; threads == 1 builds normally."""
    from pwrdrive.config.models import Config as Cfg
    from pwrdrive.config.models import SolverConfig
    from pwrdrive.core.model import build_mjcf

    build_mjcf(Cfg())  # default threads=1 builds fine.
    import pytest

    with pytest.raises(ValueError, match="solver.threads must be 1"):
        build_mjcf(Cfg(solver=SolverConfig(threads=2)))


def test_drivetrain_gains_has_no_dead_kd_keys():
    """The unread derivative gains (kd_linear/kd_angular) were removed; setting them now is
    rejected by pydantic (extra='forbid'), and only the P gains remain."""
    from pwrdrive.config.models import DrivetrainGains

    fields = set(DrivetrainGains.model_fields)
    assert fields == {"kp_linear", "kp_angular"}
