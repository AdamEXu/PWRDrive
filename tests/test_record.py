"""Recording writer/reader round-trip, fixed-width invariance, header, events, throughput
(DESIGN §6). Replay-determinism + re-simulation proof live in test_record_replay.py /
test_record_resim.py."""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from pwrdrive.config.models import (
    Alliance,
    Config,
    ControlSource,
    FuelConfig,
    IntakeConfig,
    MatchConfig,
    MechanismConfig,
    RobotEntry,
)
from pwrdrive.core.sim import Controls, Sim
from pwrdrive.record.reader import SchemaVersionError, SessionReader
from pwrdrive.record.schema import RECORDING_SCHEMA_V1, TickLayout
from pwrdrive.record.writer import ParquetRecorder, build_header, default_session_path


def _gameplay_config(seed: int = 5) -> Config:
    """A small config that actually generates captures/shots/recirculation: one scripted
    blue robot, match auto-started, a small fuel pool so the throughput test is quick.

    Jams off: this robot never leaves its own zone, so the only fuel it will ever hold is its
    preload, and a jam has nothing to shove it (that is the mechanism working — see
    test_shooting.py). These tests are about the recording, so the shooting path has to run."""
    return Config(
        seed=seed,
        match=MatchConfig(practice_mode=False),
        fuel=FuelConfig(pool_size=120, depot_count=12, chute_count=12, preload=4),
        intake=IntakeConfig(hopper_capacity=8),
        mechanism=MechanismConfig(jam_intake_rate=0.0, jam_end_rate=0.0),
        robots=(RobotEntry(name="a", alliance=Alliance.BLUE, control=ControlSource.SCRIPTED),),
    )


def _record_session(cfg: Config, path: Path, ticks: int, *, shoot_period: int = 40):
    """Record `ticks` steps; return the list of recorded (State, Controls, events) copies."""
    sim = Sim(cfg)
    sim.reset(cfg.seed)
    rec = ParquetRecorder(cfg, path, batch_rows=64)
    captured = []
    for t in range(ticks):
        c = Controls.zeros(cfg.num_robots)
        c.chassis[0, 0] = 2.0 * np.sin(0.05 * t)
        c.intake_active[0] = t % 2 == 0
        c.shoot[0] = t % shoot_period == 0
        state = sim.step(c)
        evs = list(sim.last_events)
        rec.record(t, state, c, evs)
        captured.append((state.copy(), c, evs))
    rec.close()
    assert rec.dropped_ticks == 0
    return rec, captured


# --------------------------------------------------------------------------------------
# Round-trip fidelity (exact dtypes + values).
# --------------------------------------------------------------------------------------


def test_roundtrip_state_bit_exact(tmp_path):
    cfg = _gameplay_config()
    path = tmp_path / "s.parquet"
    _, captured = _record_session(cfg, path, 150)
    reader = SessionReader(path)
    assert reader.num_ticks == 150

    for t in (0, 1, 74, 149):
        got = reader.state_at(t)
        want = captured[t][0]
        assert got.tick == want.tick
        assert got.sim_time == want.sim_time
        # Exact bytes on every array field.
        assert got.fuel_pos.tobytes() == want.fuel_pos.tobytes()
        assert got.fuel_vel.tobytes() == want.fuel_vel.tobytes()
        assert got.fuel_state.tobytes() == want.fuel_state.tobytes()
        assert got.fuel_owner.tobytes() == want.fuel_owner.tobytes()
        assert got.robot_pose.tobytes() == want.robot_pose.tobytes()
        assert got.robot_quat.tobytes() == want.robot_quat.tobytes()
        assert got.robot_vel.tobytes() == want.robot_vel.tobytes()
        assert got.robot_z.tobytes() == want.robot_z.tobytes()
        assert got.robot_last_controls.tobytes() == want.robot_last_controls.tobytes()
        assert got.robot_hopper.tobytes() == want.robot_hopper.tobytes()
        # Match block.
        m1, m2 = got.match, want.match
        assert m1.match_points.tobytes() == m2.match_points.tobytes()
        assert m1.hub_status.tobytes() == m2.hub_status.tobytes()
        assert m1.hub_deactivated_at.tobytes() == m2.hub_deactivated_at.tobytes()
        assert m1.rp_flags.tobytes() == m2.rp_flags.tobytes()
        assert (m1.clock, m1.elapsed, m1.period, m1.shift) == (
            m2.clock, m2.elapsed, m2.period, m2.shift)


def test_roundtrip_dtypes_preserved(tmp_path):
    cfg = _gameplay_config()
    path = tmp_path / "s.parquet"
    _record_session(cfg, path, 30)
    s = SessionReader(path).state_at(10)
    assert s.fuel_pos.dtype == np.float32
    assert s.fuel_vel.dtype == np.float32
    assert s.fuel_state.dtype == np.uint8
    assert s.fuel_owner.dtype == np.int16
    assert s.robot_pose.dtype == np.float64
    assert s.robot_hopper.dtype == np.int16
    assert s.match.match_points.dtype == np.int32
    assert s.match.hub_status.dtype == np.int8
    assert s.match.hub_deactivated_at.dtype == np.float32
    assert s.match.rp_flags.dtype == np.bool_


def test_controls_roundtrip_exact(tmp_path):
    cfg = _gameplay_config()
    path = tmp_path / "s.parquet"
    _, captured = _record_session(cfg, path, 60)
    reader = SessionReader(path)
    for t in (0, 30, 59):
        got = reader.controls_at(t)
        want = captured[t][1]
        assert got.chassis.tobytes() == want.chassis.astype(np.float64).tobytes()
        assert np.array_equal(got.intake_active, want.intake_active)
        assert np.array_equal(got.shoot, want.shoot)
        assert np.array_equal(got.extake, want.extake)


# --------------------------------------------------------------------------------------
# Fixed-width invariance across a session with captures/shots/recirculation.
# --------------------------------------------------------------------------------------


def test_fixed_width_invariant(tmp_path):
    cfg = _gameplay_config()
    path = tmp_path / "s.parquet"
    # Long enough to see captures, shots (every 40), arrivals, and recirculations.
    _record_session(cfg, path, 300)

    pf = pq.ParquetFile(str(path))
    schema = pf.schema_arrow
    # Every list column is fixed_size_list with the config-determined length.
    import pyarrow as pa

    n, pool = cfg.num_robots, cfg.fuel.pool_size
    for field in schema:
        if pa.types.is_fixed_size_list(field.type):
            size = field.type.list_size
            # Widths must be a multiple of N (robots/controls) or POOL (fuel) or 2 (alliance).
            assert size in (n, n * 3, n * 4, n * 6, pool, pool * 3, 2, 2 * 5), (
                f"{field.name} unexpected fixed width {size}"
            )

    # Read every row group and confirm no null / ragged rows and the fuel state actually
    # varied (captures/shots happened) while the row width stayed constant.
    table = pf.read()
    assert table.num_rows == 300
    fuel_state = table.column("fuel_state").combine_chunks()
    # Fixed size list — flatten and reshape; each row is exactly `pool` wide.
    flat = fuel_state.values.to_numpy(zero_copy_only=False).reshape(300, pool)
    # At least one ball is HOPPERED at some tick and IN_FLIGHT at some tick (gameplay ran).
    assert (flat == 1).any(), "no HOPPERED ball recorded — capture/preload path not exercised"
    assert (flat == 2).any(), "no IN_FLIGHT ball recorded — shooting path not exercised"
    # Width invariant: every row has exactly `pool` fuel entries (guaranteed by reshape).
    assert flat.shape == (300, pool)


# --------------------------------------------------------------------------------------
# Header completeness.
# --------------------------------------------------------------------------------------


def test_header_completeness(tmp_path):
    cfg = _gameplay_config(seed=99)
    path = tmp_path / "s.parquet"
    _record_session(cfg, path, 20)
    reader = SessionReader(path)
    h = reader.header
    assert h.recording_schema == RECORDING_SCHEMA_V1
    assert h.state_schema == "STATE_SCHEMA_V7"
    assert h.seed == 99
    assert h.num_robots == cfg.num_robots
    assert h.pool_size == cfg.fuel.pool_size
    assert len(h.mjcf_model_hash) == 64  # sha-256 hex
    # Pinned solver settings present in the resolved config.
    solver = h.config["solver"]
    assert solver["solver"] == "Newton"
    assert solver["threads"] == 1
    assert solver["integrator"] == "implicitfast"
    # Package versions recorded.
    for pkg in ("mujoco", "numpy", "pyarrow", "pwrdrive"):
        assert pkg in h.package_versions
    assert h.package_versions["mujoco"] is not None
    assert h.created_utc  # non-empty ISO timestamp
    # git_sha may be None off a repo, but the key exists.
    assert "git_sha" in h.raw
    # Header config round-trips to an equal Config.
    assert reader.rebuild_config() == cfg


def test_build_header_is_json_serializable():
    import json

    cfg = _gameplay_config()
    header = build_header(cfg)
    # Must serialize without a custom encoder.
    dumped = json.dumps(header)
    assert '"seed"' in dumped


# --------------------------------------------------------------------------------------
# Events alignment.
# --------------------------------------------------------------------------------------


def test_events_recorded_and_aligned(tmp_path):
    cfg = _gameplay_config()
    path = tmp_path / "s.parquet"
    _, captured = _record_session(cfg, path, 300, shoot_period=30)
    reader = SessionReader(path)
    events = reader.events
    kinds = {e.kind for e in events}
    # Gameplay produced the FSM + shooting stream.
    assert "PERIOD_TRANSITION" in kinds
    assert "FIRED" in kinds
    assert "ARRIVAL" in kinds
    assert "RECIRC" in kinds

    # Alignment: every recorded event's tick was one we actually recorded, and the
    # per-tick event list from the sim matches what the reader returns for that tick.
    recorded_by_tick: dict[int, list[str]] = {}
    for t, (_, _, evs) in enumerate(captured):
        for ev in evs:
            k = getattr(ev, "type", None)
            k = k.value if k is not None else getattr(ev, "kind", "?")
            recorded_by_tick.setdefault(t, []).append(k)

    read_by_tick: dict[int, list[str]] = {}
    for e in events:
        # ARRIVAL/RECIRC carry the resolution tick; they still fall within the session.
        assert 0 <= e.tick < reader.num_ticks
        read_by_tick.setdefault(e.tick, []).append(e.kind)

    # Same multiset of kinds per tick (order within a tick is emission order, preserved).
    for t, kinds_at_t in recorded_by_tick.items():
        assert sorted(read_by_tick.get(t, [])) == sorted(kinds_at_t)

    # Payloads parse back to tuples: (ball, alliance, scored, accurate).
    fired = next(e for e in events if e.kind == "ARRIVAL")
    assert isinstance(fired.payload, tuple) and len(fired.payload) == 4


def test_capture_extake_events_synthesized(tmp_path):
    # Robot in the neutral pile, empty hopper -> CAPTURE events must appear.
    cfg = Config(
        seed=1,
        fuel=FuelConfig(pool_size=120, depot_count=12, chute_count=12, preload=0),
        robots=(
            RobotEntry(name="a", alliance=Alliance.BLUE, control=ControlSource.IDLE,
                       start_pose=(7.3, 4.03, 0.0)),
        ),
    )
    path = tmp_path / "s.parquet"
    sim = Sim(cfg)
    sim.reset(cfg.seed)
    rec = ParquetRecorder(cfg, path, batch_rows=32)
    for t in range(80):
        c = Controls.zeros(1)
        c.intake_active[0] = True
        c.chassis[0, 0] = 0.6  # drive forward into the neutral pile to capture.
        state = sim.step(c)
        rec.record(t, state, c, sim.last_events)
    rec.close()
    kinds = {e.kind for e in SessionReader(path).events}
    assert "CAPTURE" in kinds


# --------------------------------------------------------------------------------------
# Schema validation + empty session.
# --------------------------------------------------------------------------------------


def test_reader_rejects_bad_schema(tmp_path):
    cfg = _gameplay_config()
    path = tmp_path / "s.parquet"
    _record_session(cfg, path, 10)
    header_path = path.with_suffix(".header.json")
    import json

    data = json.loads(header_path.read_text())
    data["recording_schema"] = "RECORDING_SCHEMA_V999"
    header_path.write_text(json.dumps(data))
    with pytest.raises(SchemaVersionError):
        SessionReader(path)


def test_empty_session_valid(tmp_path):
    cfg = _gameplay_config()
    path = tmp_path / "empty.parquet"
    rec = ParquetRecorder(cfg, path)
    rec.close()  # never recorded a tick.
    reader = SessionReader(path)
    assert reader.num_ticks == 0
    assert reader.events == []


def test_default_session_path_naming():
    cfg = _gameplay_config(seed=42)
    p = default_session_path(cfg, sessions_dir="sessions")
    assert p.parent.name == "sessions"
    assert p.name.endswith("_42.parquet")


def test_tick_layout_schema_widths():
    layout = TickLayout(num_robots=3, pool_size=200)
    schema = layout.tick_schema()
    fields = {f.name: f.type for f in schema}
    import pyarrow as pa

    assert pa.types.is_fixed_size_list(fields["fuel_pos"])
    assert fields["fuel_pos"].list_size == 200 * 3
    assert fields["robot_pose"].list_size == 3 * 3
    assert fields["ctrl_chassis"].list_size == 3 * 3
    assert fields["match_points"].list_size == 2
    assert fields["rp_flags"].list_size == 2 * 5


# --------------------------------------------------------------------------------------
# Write-throughput smoke: 500 ticks with a full-size (504) fuel State in bounded time;
# the queue never blocks the physics tick.
# --------------------------------------------------------------------------------------


def test_write_throughput_full_pool(tmp_path):
    # Full 504-ball State, 500 ticks. The record() call must stay off the hot path.
    cfg = Config(
        seed=3,
        match=MatchConfig(practice_mode=False),
        robots=(RobotEntry(name="a", alliance=Alliance.BLUE, control=ControlSource.SCRIPTED),),
    )
    assert cfg.fuel.pool_size == 504
    sim = Sim(cfg)
    state = sim.reset(cfg.seed)
    path = tmp_path / "big.parquet"
    rec = ParquetRecorder(cfg, path)

    # Time only the record() calls (the producer side) — this is what must not block.
    total_record_s = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a full-queue drop would raise here; must not happen.
        for t in range(500):
            c = Controls.zeros(1)
            c.chassis[0, 0] = 1.5
            state = sim.step(c)
            t0 = time.perf_counter()
            rec.record(t, state, c, sim.last_events)
            total_record_s += time.perf_counter() - t0
    rec.close()

    # 500 enqueue calls must be cheap (well under a 20 ms/tick realtime budget summed).
    # Even generously, the whole producer-side cost is a small fraction of 500·20 ms = 10 s.
    assert total_record_s < 2.0, f"record() producer side too slow: {total_record_s:.3f}s"
    assert rec.dropped_ticks == 0
    assert rec.recorded_ticks == 500

    reader = SessionReader(path)
    assert reader.num_ticks == 500
    assert reader.pool_size == 504
    # Spot-check the last row reconstructs at full width.
    s = reader.state_at(499)
    assert s.fuel_pos.shape == (504, 3)


# --------------------------------------------------------------------------------------
# Ledger REC-03
# --------------------------------------------------------------------------------------


def _with_header(path: Path, **changes) -> Path:
    import json

    header = path.with_suffix(".header.json")
    header.write_text(json.dumps(json.loads(header.read_text()) | changes))
    return path


@pytest.mark.build("box")
def test_reader_rejects_a_wrong_state_schema_apart_from_the_recording_schema(tmp_path):
    path = tmp_path / "s.parquet"
    _record_session(_gameplay_config(), path, 5)
    good = {"recording_schema": "RECORDING_SCHEMA_V1", "state_schema": "STATE_SCHEMA_V7"}

    def refusal(**changes) -> str:
        _with_header(path, **good | changes)
        with pytest.raises(SchemaVersionError) as refused:
            SessionReader(path)
        return str(refused.value)

    assert SessionReader(_with_header(path, **good)).state_at(4).tick == 5

    for wrong in ("STATE_SCHEMA_V6", "STATE_SCHEMA_V8"):
        message = refusal(state_schema=wrong)
        assert f"state schema '{wrong}'" in message
        assert "STATE_SCHEMA_V7" in message and "RECORDING_SCHEMA" not in message

    for wrong in ("RECORDING_SCHEMA_V0", "RECORDING_SCHEMA_V2"):
        message = refusal(recording_schema=wrong)
        assert f"recording schema '{wrong}'" in message
        assert "RECORDING_SCHEMA_V1" in message and "STATE_SCHEMA" not in message
