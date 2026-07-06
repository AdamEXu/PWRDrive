"""Step-5 perf smoke (relaxed for CI variance; scripts/step5_perf.py has the full report).

Each offscreen mujoco render costs ~15-16 ms (almost entirely inside ``Renderer.render``
— the GL draw + readback), so rendering must stay OUT of the physics loop. The app does
exactly that (render/pipeline.py): physics publishes qpos snapshots and the views render
on worker threads, so the full top-down + 4-feed app holds realtime (~2.9x physics
headroom measured; the old serial-loop arrangement measured ~0.38x at the same gate).
The pipeline's own guarantees (never blocks physics, no torn reads, determinism with
rendering attached) are covered headlessly in tests/test_render_pipeline.py.

This smoke asserts the two machine-bound bars underneath all of that:
  * physics with the meshed model still runs well over realtime;
  * the meshed top-down driving view (the primary battleroom view) renders at a
    realtime-capable rate even when SERIAL with physics (the pipeline only improves
    on this). Needs the converted mesh cache; skips cleanly otherwise.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from pwrdrive.assets.meshes import DEFAULT_BUILD_DIR

_HAVE_MESHES = (DEFAULT_BUILD_DIR / "robot" / "manifest.json").exists() and (
    DEFAULT_BUILD_DIR / "field" / "manifest.json"
).exists()
_TAG_JSON = DEFAULT_BUILD_DIR.parent / "field" / "2026-rebuilt-welded.json"

pytestmark = pytest.mark.skipif(
    not (_HAVE_MESHES and _TAG_JSON.exists()), reason="converted mesh cache absent"
)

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


def test_meshed_physics_holds_realtime(meshed):
    """Physics on the full meshed 6-robot + 504-fuel model runs well over realtime."""
    for t in range(15):
        meshed.step(_controls(t))
    ticks = 150
    t0 = time.perf_counter()
    for t in range(ticks):
        meshed.step(_controls(t + 15))
    factor = ticks * TICK_DT / (time.perf_counter() - t0)
    assert factor >= 1.5, f"meshed physics at {factor:.2f}x realtime (< 1.5x relaxed gate)"


def test_meshed_topdown_render_is_realtime_capable(meshed):
    """The meshed top-down driving view (feeds off) renders at a realtime-capable rate
    at 30 fps (the primary battleroom view; measured ~1.4x on the M3 Max)."""
    from pwrdrive.render.topdown import TopDownRenderer

    td = TopDownRenderer(meshed)
    for t in range(10):
        meshed.step(_controls(t))
        td.render()
    ticks = 120
    td_period = max(1, round(50 / 30))
    t0 = time.perf_counter()
    for t in range(ticks):
        meshed.step(_controls(t + 10))
        if t % td_period == 0:
            td.render()
    factor = ticks * TICK_DT / (time.perf_counter() - t0)
    td.close()
    assert factor >= 0.9, f"meshed top-down at {factor:.2f}x realtime (< 0.9x relaxed gate)"
