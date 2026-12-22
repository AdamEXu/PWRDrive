"""Step-5 perf smoke; scripts/step5_perf.py has the full report.

Two bars on the development Mac, both serial, with the meshed 6-robot + 504-fuel model: physics
alone, and physics plus the top-down view at 25 fps. The app renders on worker threads instead
(render/pipeline.py, covered in tests/test_render_pipeline.py).

The numbers mean something only on a quiet machine. On a busy one these tests fail and say that the
machine was busy: that is neither a regression nor a pass.
"""

from __future__ import annotations

import os
import time

import numpy as np
import pytest

from pwrdrive.assets.meshes import DEFAULT_BUILD_DIR

_TAG_JSON = DEFAULT_BUILD_DIR.parent / "field" / "2026-rebuilt-welded.json"

QUIET_LOAD = 4.0  # the development Mac's timing profiles start below this load average
TICK_DT = 0.02


def _controls(t: int):
    from pwrdrive.core.sim import Controls

    c = Controls.zeros(6)
    for i in range(6):
        c.chassis[i, 0] = 3.0 * np.sin(0.03 * t + i)
        c.chassis[i, 1] = 2.0 * np.cos(0.02 * t + i)
        c.chassis[i, 2] = 0.8 * np.sin(0.01 * t + i)
        c.intake_active[i] = True
    return c


def _require_quiet(when: str) -> float:
    load = os.getloadavg()[0]
    if load >= QUIET_LOAD:
        pytest.fail(
            f"MACHINE TOO BUSY TO TIME, nothing learned about the simulator: load average"
            f" {load:.1f} {when} the measurement, must be under {QUIET_LOAD:.0f}",
            pytrace=False,
        )
    return load


@pytest.fixture(scope="module")
def meshed():
    from pwrdrive.assets.scene import build_visual_assets
    from pwrdrive.config.models import Alliance, Config, RenderConfig, RobotEntry
    from pwrdrive.core.sim import Sim

    va = build_visual_assets(tag_json=_TAG_JSON)
    robots = tuple(
        RobotEntry(
            name=f"r{i}", alliance=Alliance.BLUE if i < 3 else Alliance.RED, cameras=(i == 0)
        )
        for i in range(6)
    )
    cfg = Config(robots=robots, render=RenderConfig(meshes=True))
    sim = Sim(cfg, visual=va)
    sim.reset(0)
    sim.start_match()
    return sim


def test_a_busy_machine_fails_the_timing_tests_and_gives_its_load(monkeypatch):
    monkeypatch.setattr(os, "getloadavg", lambda: (4.1, 0.0, 0.0))
    with pytest.raises(pytest.fail.Exception, match=r"TOO BUSY.* 4\.1 before .*under 4"):
        _require_quiet("before")
    monkeypatch.setattr(os, "getloadavg", lambda: (3.9, 90.0, 90.0))
    assert _require_quiet("before") == 3.9


@pytest.mark.build("cad")
def test_meshed_physics_holds_realtime(meshed):
    """Physics on the full meshed 6-robot + 504-fuel model runs well over realtime."""
    before = _require_quiet("before")
    for t in range(15):
        meshed.step(_controls(t))
    ticks = 150
    t0 = time.perf_counter()
    for t in range(ticks):
        meshed.step(_controls(t + 15))
    took = time.perf_counter() - t0
    after = _require_quiet("after")
    factor = ticks * TICK_DT / took
    assert factor >= 1.5, (
        f"meshed physics at {factor:.2f}x realtime (< 1.5x), {took / ticks * 1e3:.1f} ms a tick,"
        f" at load {before:.1f} to {after:.1f}"
    )


@pytest.mark.build("cad")
def test_meshed_topdown_render_is_realtime_capable(meshed):
    """0.9x leaves 44 ms for two physics ticks and one frame."""
    before = _require_quiet("before")
    from pwrdrive.render.topdown import TopDownRenderer

    td = TopDownRenderer(meshed)
    for t in range(10):
        meshed.step(_controls(t))
        td.render()
    ticks = 120
    td_period = max(1, round(50 / 30))
    rendering, frames = 0.0, 0
    t0 = time.perf_counter()
    for t in range(ticks):
        meshed.step(_controls(t + 10))
        if t % td_period == 0:
            r0 = time.perf_counter()
            td.render()
            rendering += time.perf_counter() - r0
            frames += 1
    took = time.perf_counter() - t0
    td.close()
    after = _require_quiet("after")
    factor = ticks * TICK_DT / took
    assert factor >= 0.9, (
        f"meshed top-down at {factor:.2f}x realtime (< 0.9x): {rendering / frames * 1e3:.1f} ms a"
        f" frame, {(took - rendering) / ticks * 1e3:.1f} ms a tick, at load {before:.1f} to"
        f" {after:.1f}"
    )
