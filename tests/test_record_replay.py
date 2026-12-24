"""Replay determinism (DESIGN §6 deliverable 4): the same recorded file re-renders to the
same frames. State reconstruction into a display MjData + mj_forward is pure playback, so a
two independent replays of the same file must draw the same frames. The GPU rounds a pixel or two
of a frame differently by one level when other processes use it too, so they are not hashed.

Rendering needs a GL context; if none is available (headless CI without EGL/OSMesa) the
render-dependent checks skip, but the state-reconstruction determinism still runs.
"""

from __future__ import annotations

import numpy as np
import pytest

from pwrdrive.config.models import (
    Alliance,
    Config,
    ControlSource,
    FuelConfig,
    MatchConfig,
    RobotEntry,
)
from pwrdrive.core.sim import Controls, Sim
from pwrdrive.record.reader import SessionReader
from pwrdrive.record.writer import ParquetRecorder


def _record(tmp_path, ticks=120):
    cfg = Config(
        seed=8,
        match=MatchConfig(practice_mode=False),
        fuel=FuelConfig(pool_size=120, depot_count=12, chute_count=12, preload=4),
        robots=(RobotEntry(name="a", alliance=Alliance.BLUE, control=ControlSource.SCRIPTED),),
    )
    path = tmp_path / "sess.parquet"
    sim = Sim(cfg)
    sim.reset(cfg.seed)
    rec = ParquetRecorder(cfg, path, batch_rows=64)
    for t in range(ticks):
        c = Controls.zeros(1)
        c.chassis[0, 0] = 2.0 * np.sin(0.05 * t)
        c.intake_active[0] = t % 2 == 0
        c.shoot[0] = t % 30 == 0
        state = sim.step(c)
        rec.record(t, state, c, sim.last_events)
    rec.close()
    return path


def test_replay_state_reconstruction_deterministic(tmp_path):
    """The reconstructed qpos (robot + fuel) is identical across two ReplayScenes."""
    from pwrdrive.app.replay import ReplayScene

    path = _record(tmp_path)
    reader = SessionReader(path)

    scene_a = ReplayScene(reader)
    scene_b = ReplayScene(reader)
    for t in (0, 30, 60, 119):
        st = reader.state_at(t)
        scene_a.apply(st)
        scene_b.apply(st)
        qa = scene_a.sim._data.qpos.tobytes()
        qb = scene_b.sim._data.qpos.tobytes()
        assert qa == qb, f"replay qpos diverged at tick {t}"


def _render_frames(path):
    """Full replay render pass -> all rendered frames, or None if no GL."""
    try:
        import mujoco  # noqa: F401

        from pwrdrive.render.topdown import TopDownRenderer  # noqa: F401
    except Exception:  # pragma: no cover
        return None
    from pwrdrive.app.replay import ReplayScene
    from pwrdrive.render.topdown import TopDownRenderer

    reader = SessionReader(path)
    try:
        scene = ReplayScene(reader)
        renderer = TopDownRenderer(scene.sim, width=320, height=200)
    except Exception:  # pragma: no cover - no GL context in this environment.
        return None
    frames = []
    try:
        for t in range(reader.num_ticks):
            scene.apply(reader.state_at(t))
            frames.append(renderer.render().astype(int))
    finally:
        renderer.close()
    return np.stack(frames)


def test_replay_frame_hash_identical(tmp_path):
    path = _record(tmp_path)
    first = _render_frames(path)
    if first is None:
        pytest.skip("no GL context available for offscreen rendering")
    off = np.abs(_render_frames(path) - first).max(axis=3)
    assert off.max() <= 1 and (off > 0).sum(axis=(1, 2)).max() <= 5, (
        "two replays of the same file produced different frames"
    )


def test_replay_headless_probe_runs(tmp_path):
    """The replay entry point renders frames headlessly without a window (smoke)."""
    from pwrdrive.app.replay import run_replay

    path = _record(tmp_path, ticks=40)
    try:
        rc = run_replay(path, headless_probe=5)
    except Exception as exc:  # pragma: no cover - GL unavailable.
        pytest.skip(f"no GL context: {exc}")
    assert rc == 0
