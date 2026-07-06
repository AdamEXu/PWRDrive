"""Linux headless-core proof driver (DoD item: "headless core proven on plain Linux host").

Runs the exact DESIGN §3.0 cycle a bare Linux host must survive with no GL libraries and
``MUJOCO_GL=disable``:

    reset -> step (500 scripted control ticks) -> state -> record (Parquet trio)

then asserts headless purity (no pygame / GL / EGL / OSMesa module ever imported) and
re-runs the determinism contract (§3.1) in-process (two Sims, bit-exact trajectories).

This is *the* CI headless-core job's payload, run standalone so it can execute inside a
plain ``python:3.12-slim`` container (see ``scripts/linux_proof.sh``). It intentionally
imports nothing from ``pwrdrive.render`` / ``pwrdrive.app`` — only the headless core +
config + record layers — so a missing GL stack cannot break it.

Exit 0 on success (prints ``LINUX_HEADLESS_PROOF_OK``); non-zero on any failure.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

from pwrdrive.config.models import Alliance, Config, RobotEntry
from pwrdrive.core.sim import Controls, Sim
from pwrdrive.record.reader import SessionReader
from pwrdrive.record.writer import ParquetRecorder

TICKS = 500


def _scripted(t: int, n: int) -> Controls:
    """Deterministic, non-trivial control schedule (translate + rotate + intake)."""
    c = Controls.zeros(n)
    for i in range(n):
        c.chassis[i, 0] = 2.5 * np.sin(0.05 * t + i)
        c.chassis[i, 1] = 1.5 * np.cos(0.03 * t + i)
        c.chassis[i, 2] = 1.0 * np.sin(0.02 * t)
        c.intake_active[i] = (t // 20) % 2 == 0  # exercise the capture path too
    return c


def _config() -> Config:
    return Config(
        seed=7,
        robots=(
            RobotEntry(name="a", alliance=Alliance.BLUE, start_pose=(6.0, 4.0, 0.0)),
            RobotEntry(name="b", alliance=Alliance.RED, start_pose=(10.0, 4.0, 3.14159)),
        ),
    )


def _assert_headless() -> None:
    """No display/GL module may have been imported by the headless cycle (§3.0)."""
    bad = sorted(
        m
        for m in sys.modules
        if m.split(".")[0] in {"pygame", "glfw", "OpenGL"}
        or "egl" in m.lower()
        or "osmesa" in m.lower()
    )
    if bad:
        raise AssertionError(f"display/GL modules imported on a headless host: {bad}")


def _run_record_cycle(out_dir: Path) -> Path:
    """reset -> step(500) -> state -> record. Returns the tick-table path."""
    cfg = _config()
    sim = Sim(cfg)
    state = sim.reset(cfg.seed)
    assert state.tick == 0

    rec_path = out_dir / "proof.parquet"
    recorder = ParquetRecorder(cfg, rec_path)
    try:
        for t in range(TICKS):
            controls = _scripted(t, cfg.num_robots)
            state = sim.step(controls)
            recorder.record(t, state, controls, sim.last_events)
    finally:
        recorder.close()

    final = sim.state()
    assert final.tick == TICKS, f"expected tick {TICKS}, got {final.tick}"

    # The recording is readable and round-trips its header + row count.
    reader = SessionReader(rec_path)
    header = reader.header
    assert header.seed == cfg.seed
    n_rows = reader.num_ticks
    assert n_rows == TICKS, f"recorded {n_rows} rows, expected {TICKS}"
    print(f"  recorded {n_rows} ticks -> {rec_path.name} (+events +header)")
    print(f"  header: schema={header.recording_schema} seed={header.seed} "
          f"mujoco={header.package_versions.get('mujoco')}")
    return rec_path


def _run_determinism() -> None:
    """§3.1: two Sims, identical scripted controls, bit-exact qpos/qvel + public State."""
    cfg = _config()
    sims = [Sim(cfg), Sim(cfg)]
    for sim in sims:
        sim.reset(cfg.seed)

    checkpoints: list[list[bytes]] = [[], []]
    for t in range(TICKS):
        for k, sim in enumerate(sims):
            sim.step(_scripted(t, cfg.num_robots))
            if t % 100 == 99:
                checkpoints[k].append(sim._data.qpos.tobytes() + sim._data.qvel.tobytes())

    if checkpoints[0] != checkpoints[1]:
        raise AssertionError("determinism failure: qpos/qvel trajectories differ")
    s0, s1 = sims[0].state(), sims[1].state()
    if s0.robot_pose.tobytes() != s1.robot_pose.tobytes():
        raise AssertionError("determinism failure: robot_pose differs")
    print(f"  {TICKS} ticks x2 Sims: bit-exact qpos/qvel + public State")


def main() -> int:
    print("PWRDrive Linux headless-core proof (DESIGN §3.0 / §3.1)")
    print(f"python {sys.version.split()[0]}  platform {sys.platform}")

    with tempfile.TemporaryDirectory(prefix="pwrdrive_proof_") as td:
        print("[1/3] reset -> step(500 scripted) -> state -> record")
        _run_record_cycle(Path(td))

    print("[2/3] headless-purity assertion (no GL/pygame modules imported)")
    _assert_headless()
    print("  no display/GL modules imported")

    print("[3/3] determinism contract (bit-exact re-simulation)")
    _run_determinism()

    print("LINUX_HEADLESS_PROOF_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
