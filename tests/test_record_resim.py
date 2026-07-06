"""THE re-simulation proof (DESIGN §6, §3.1): a recording is a valid BC/training substrate.

Record a short scripted session (exercising captures, shots, arrivals, recirculation), then
re-run ``Sim`` from the header's seed + config feeding the recorded per-tick controls, and
assert the re-simulated ``State`` trajectory is BIT-IDENTICAL to the recording. If this
holds, a recording can be re-simulated (not just re-watched) — the core guarantee that makes
recordings valid training data.
"""

from __future__ import annotations

import numpy as np

from pwrdrive.config.models import (
    Alliance,
    Config,
    ControlSource,
    FuelConfig,
    IntakeConfig,
    MatchConfig,
    RobotEntry,
)
from pwrdrive.core.sim import Controls, Sim
from pwrdrive.record.reader import SessionReader
from pwrdrive.record.writer import ParquetRecorder

TICKS = 250


def _scripted(t: int) -> Controls:
    c = Controls.zeros(1)
    c.chassis[0, 0] = 2.2 * np.sin(0.04 * t)
    c.chassis[0, 1] = 1.2 * np.cos(0.03 * t)
    c.chassis[0, 2] = 0.8 * np.sin(0.02 * t)
    c.intake_active[0] = t % 2 == 0
    c.shoot[0] = t % 25 == 0
    return c


def _state_bytes(s) -> bytes:
    """All State array fields concatenated to bytes — the bit-exact fingerprint."""
    m = s.match
    parts = [
        s.robot_pose.tobytes(), s.robot_z.tobytes(), s.robot_quat.tobytes(),
        s.robot_vel.tobytes(), s.robot_last_controls.tobytes(), s.robot_hopper.tobytes(),
        s.fuel_pos.tobytes(), s.fuel_vel.tobytes(), s.fuel_state.tobytes(),
        s.fuel_owner.tobytes(),
        m.match_points.tobytes(), m.auto_fuel.tobytes(), m.teleop_fuel.tobytes(),
        m.tower_points.tobytes(), m.foul_points.tobytes(), m.rp_total.tobytes(),
        m.rp_flags.tobytes(), m.hub_status.tobytes(), m.hub_active.tobytes(),
        m.hub_deactivated_at.tobytes(),
        np.array([m.clock, m.elapsed], dtype=np.float64).tobytes(),
        np.array([m.period, m.shift, m.game_data, m.match_state], dtype=np.int64).tobytes(),
    ]
    return b"".join(parts)


def test_resimulation_bit_identical(tmp_path):
    cfg = Config(
        seed=11,
        match=MatchConfig(practice_mode=False),
        fuel=FuelConfig(pool_size=140, depot_count=14, chute_count=14, preload=5),
        intake=IntakeConfig(hopper_capacity=8),
        robots=(RobotEntry(name="a", alliance=Alliance.BLUE, control=ControlSource.SCRIPTED),),
    )

    # 1) Record a session.
    path = tmp_path / "sess.parquet"
    sim = Sim(cfg)
    sim.reset(cfg.seed)
    rec = ParquetRecorder(cfg, path, batch_rows=64)
    recorded_fp: list[bytes] = []
    for t in range(TICKS):
        c = _scripted(t)
        state = sim.step(c)
        rec.record(t, state, c, sim.last_events)
        recorded_fp.append(_state_bytes(state))
    rec.close()

    # 2) Re-simulate from the HEADER (seed + config), feeding the RECORDED controls.
    reader = SessionReader(path)
    resim_cfg = reader.rebuild_config()
    assert resim_cfg == cfg  # header carries the full resolved config.

    sim2 = Sim(resim_cfg)
    sim2.reset(reader.header.seed)
    resim_fp: list[bytes] = []
    for t in range(reader.num_ticks):
        c = reader.controls_at(t)
        s2 = sim2.step(c)
        resim_fp.append(_state_bytes(s2))

    # 3) Bit-identical at EVERY tick (not just the end).
    assert reader.num_ticks == TICKS
    for t in range(TICKS):
        assert resim_fp[t] == recorded_fp[t], f"re-simulation diverged at tick {t}"

    # 4) And the re-simulated trajectory bit-matches the recorded ROWS the reader returns
    #    (the recording round-trip is itself lossless, closing the loop).
    for t in (0, TICKS // 2, TICKS - 1):
        assert _state_bytes(reader.state_at(t)) == resim_fp[t]


def test_resimulation_matches_recorded_events(tmp_path):
    """Re-simulation reproduces the same event stream (determinism extends to events)."""
    cfg = Config(
        seed=4,
        match=MatchConfig(practice_mode=False),
        fuel=FuelConfig(pool_size=120, depot_count=12, chute_count=12, preload=4),
        robots=(RobotEntry(name="a", alliance=Alliance.BLUE, control=ControlSource.SCRIPTED),),
    )
    path = tmp_path / "sess.parquet"
    sim = Sim(cfg)
    sim.reset(cfg.seed)
    rec = ParquetRecorder(cfg, path, batch_rows=64)
    for t in range(200):
        c = _scripted(t)
        state = sim.step(c)
        rec.record(t, state, c, sim.last_events)
    rec.close()

    reader = SessionReader(path)
    recorded_events = [(e.tick, e.kind, e.robot) for e in reader.events]

    sim2 = Sim(reader.rebuild_config())
    sim2.reset(reader.header.seed)
    resim_events: list[tuple] = []
    for t in range(reader.num_ticks):
        sim2.step(reader.controls_at(t))
        for ev in sim2.last_events:
            k = getattr(ev, "type", None)
            k = k.value if k is not None else getattr(ev, "kind", "?")
            tick = int(getattr(ev, "tick", t))
            robot = int(getattr(ev, "robot", -1))
            resim_events.append((tick, k, robot))

    assert sorted(resim_events) == sorted(recorded_events)


def test_practice_mode_resimulation_bit_identical(tmp_path):
    """M1: a practice-mode session with a MID-SESSION match start re-simulates bit-exactly
    via the documented recipe — reset(seed) -> feed recorded controls -> call start_match()
    at the header's ``match_start_tick``. This is the practice-mode twin of
    ``test_resimulation_bit_identical``: it proves the M-press tick is now recorded (header)
    and replayable, so a practice/free-drive session is a valid re-simulation substrate too.
    """
    cfg = Config(
        seed=7,
        # practice_mode default (True): the match idles until start_match() is called.
        fuel=FuelConfig(pool_size=140, depot_count=14, chute_count=14, preload=5),
        intake=IntakeConfig(hopper_capacity=8),
        robots=(RobotEntry(name="a", alliance=Alliance.BLUE, control=ControlSource.SCRIPTED),),
    )
    assert cfg.match.practice_mode
    start_at = 90  # M pressed mid-session (after a stretch of PRE_MATCH free-drive).

    # 1) Record a practice-mode session with a scripted mid-session match start.
    path = tmp_path / "practice.parquet"
    sim = Sim(cfg)
    sim.reset(cfg.seed)
    rec = ParquetRecorder(cfg, path, batch_rows=64)
    recorded_fp: list[bytes] = []
    for t in range(TICKS):
        if t == start_at:
            sim.start_match()
        c = _scripted(t)
        state = sim.step(c)
        rec.record(t, state, c, sim.last_events)
        recorded_fp.append(_state_bytes(state))
    rec.close()
    assert rec.match_start_tick == start_at

    # 2) Re-simulate per the documented recipe: the header carries the M-press tick.
    reader = SessionReader(path)
    assert reader.header.match_start_tick == start_at
    sim2 = Sim(reader.rebuild_config())
    sim2.reset(reader.header.seed)
    resim_fp: list[bytes] = []
    for t in range(reader.num_ticks):
        if t == reader.header.match_start_tick:
            sim2.start_match()
        s2 = sim2.step(reader.controls_at(t))
        resim_fp.append(_state_bytes(s2))

    # 3) Bit-identical at EVERY tick (pre-match free-drive AND post-start match).
    assert reader.num_ticks == TICKS
    for t in range(TICKS):
        assert resim_fp[t] == recorded_fp[t], f"practice re-simulation diverged at tick {t}"
    # The match actually started (state advanced out of PRE_MATCH after the recorded tick).
    assert reader.state_at(start_at - 1).match.match_state == 0  # PRE_MATCH before.
    assert reader.state_at(TICKS - 1).match.match_state != 0  # running after.
