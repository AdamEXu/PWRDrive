"""The recorder when the disk cannot keep up (ledger REC-02)."""

from __future__ import annotations

import threading
import time
import warnings

import numpy as np
import pyarrow.parquet as pq
import pytest

from pwrdrive.config.models import Config, FuelConfig, MatchConfig, RobotEntry
from pwrdrive.core.sim import Controls, Sim
from pwrdrive.record.reader import SessionReader
from pwrdrive.record.writer import ParquetRecorder

BATCH, QUEUE = 4, 8


class Disk:
    """The real Parquet writer, with a disk that can stop answering."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.answers = threading.Event()
        self.answers.set()
        self.stuck = threading.Event()
        self.rows = 0
        self._replaced = False
        real_write = pq.ParquetWriter.write_table

        def write_table(writer, table, *args, **kwargs):
            if not self.answers.is_set():
                self.stuck.set()
                self.answers.wait()
            real_write(writer, table, *args, **kwargs)
            self.rows += table.num_rows

        monkeypatch.setattr(pq.ParquetWriter, "write_table", write_table)

    def stop(self) -> None:
        assert not self._replaced
        self.stuck.clear()
        self.answers.clear()

    def replace(self) -> None:
        """Answers from now on, so that a failed run can end."""
        self._replaced = True
        self.answers.set()


@pytest.mark.build("box")
def test_slow_disk_drops_ticks_with_one_warning_and_the_file_says_so(tmp_path, monkeypatch):
    config = Config(
        fuel=FuelConfig(pool_size=8, depot_count=0, chute_count=0, preload=0),
        match=MatchConfig(practice_mode=False),
        robots=(RobotEntry(name="a", start_pose=(7.0, 4.0, 0.0)),),
    )
    sim = Sim(config)
    sim.reset(0)
    disk = Disk(monkeypatch)
    path = tmp_path / "s.parquet"
    recorder = ParquetRecorder(config, path, queue_max=QUEUE, batch_rows=BATCH)
    states, seconds = [], []

    def drive(ticks: int) -> range:
        first = len(states)
        for t in range(first, first + ticks):
            controls = Controls.zeros(1)
            controls.chassis[0] = (1.5 * np.sin(0.1 * t), 0.0, 1.0)
            state = sim.step(controls)
            begin = time.perf_counter()
            recorder.record(t, state, controls, sim.last_events)
            seconds.append(time.perf_counter() - begin)
            states.append(state.copy())
        return range(first, first + ticks)

    kept, dropped = [], []

    def session() -> None:
        for rows_before in (0, BATCH + QUEUE):
            disk.stop()
            kept.extend(drive(BATCH))
            assert disk.stuck.wait(30.0), "the disk was never written to"
            kept.extend(drive(QUEUE))
            dropped.extend(drive(15))
            assert disk.rows == rows_before, "the disk was meant to be stuck all that time"
            disk.answers.set()
            deadline = time.perf_counter() + 30.0
            while disk.rows < rows_before + BATCH + QUEUE:
                assert time.perf_counter() < deadline, "the queue never drained"
                time.sleep(0.005)
        kept.extend(drive(QUEUE))

    failure: list[BaseException] = []

    def physics_thread() -> None:
        try:
            session()
        except BaseException as e:  # noqa: BLE001
            failure.append(e)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        physics = threading.Thread(target=physics_thread, daemon=True)
        physics.start()
        physics.join(60.0)
        blocked, reached = physics.is_alive(), len(states)
        disk.replace()
        physics.join(30.0)
        recorder.close()
    assert not blocked, f"record() blocked the physics at tick {reached} while the disk stood"
    if failure:
        raise failure[0]

    # A record() that waits for room, however briefly, does so on every one of these ticks.
    assert min(seconds[t] for t in dropped) < 0.005, "a dropped tick cost the physics time"
    told = [w for w in caught if "pwrdrive recorder" in str(w.message)]
    assert [w.category for w in told] == [RuntimeWarning]
    assert "disk cannot keep up; dropping ticks" in str(told[0].message)

    assert (len(kept), len(dropped)) == (32, 30)
    reader = SessionReader(path)
    assert reader.header.raw["dropped_ticks"] == 30
    assert reader.header.raw["recorded_ticks"] == 32
    assert reader.num_ticks == 32
    # State.tick counts from 1 after the first step, so the gaps can be read off the rows.
    assert [reader.state_at(row).tick for row in range(32)] == [t + 1 for t in kept]
    for row, tick in enumerate(kept):
        assert reader.state_at(row).robot_pose.tobytes() == states[tick].robot_pose.tobytes()
    assert abs(states[-1].robot_pose[0, 2]) > 0.5, "the robot was meant to be moving"
