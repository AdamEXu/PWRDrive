from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest

from pwrdrive import workers
from scripts import intake_film

RUNNER = """
import os, signal, sys, time
from pathlib import Path

from pwrdrive import workers

folder, kind, start = Path(sys.argv[1]), sys.argv[2], sys.argv[3]


def here(_=None):
    (folder / f"{os.getpid()}.part").touch()
    (folder / f"{os.getpid()}.part").rename(folder / f"{os.getpid()}.pid")
    time.sleep(1)


def numba(_):
    from pwrdrive.jit_cache import nb

    @nb.njit
    def spin(n):
        x = 1
        for i in range(n):
            x = (x * 48271 + i) % 2147483647
        return x

    spin(1)
    here()
    spin(10**12)


def mujoco(_):
    import mujoco

    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body><freejoint/><geom size='1'/></body></worldbody></mujoco>"
    )
    data = mujoco.MjData(model)
    here()
    mujoco.mj_step(model, data, nstep=2 * 10**9)


def slow(_):
    here()
    time.sleep(600)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.default_int_handler)  # ignored in a shell's "&" jobs
    if kind == "paused":
        workers.CHECK_S = 0.05
    with workers.WorkerPool(2, start) as pool:
        if kind in ("idle", "paused"):
            list(pool.map(here, range(4)))
            if kind == "paused":
                os.environ[workers.MAX_SWAP] = "2"
                workers.memory_gb = lambda: (64.0, 9.0)
                time.sleep(1)
                left = pool.map(here, range(4))
            (folder / "ready").touch()
            time.sleep(600)
        jobs = pool.map(globals()[kind], range(4))
        while len(list(folder.glob("*.pid"))) < 2:
            time.sleep(0.05)
        time.sleep(1)
        (folder / "ready").touch()
        list(jobs)
"""


def alive(pid: int) -> bool:
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
    return state.stdout.strip()[:1] not in ("", "Z")


def ended_after(tmp_path, kind: str, how: signal.Signals, start: str = "spawn") -> float:
    script = tmp_path / "runner.py"
    script.write_text(textwrap.dedent(RUNNER))
    runner = subprocess.Popen([sys.executable, str(script), str(tmp_path), kind, start])
    pids: list[int] = []
    try:
        until = time.monotonic() + 120
        while not (tmp_path / "ready").exists():
            assert runner.poll() is None and time.monotonic() < until
            time.sleep(0.05)
        pids = [int(p.stem) for p in tmp_path.glob("*.pid")]
        assert len(pids) == 2 and all(map(alive, pids))
        runner.send_signal(how)
        began = time.monotonic()
        while any(map(alive, pids)) and time.monotonic() < began + 10:
            time.sleep(0.02)
        took = time.monotonic() - began
        assert not any(map(alive, pids))
        assert runner.wait(timeout=10) != 0
        return took
    finally:
        runner.kill()
        runner.wait()
        for pid in filter(alive, pids):
            os.kill(pid, signal.SIGKILL)


@pytest.mark.parametrize("how", [signal.SIGKILL, signal.SIGTERM, signal.SIGINT])
@pytest.mark.parametrize("kind", ["idle", "slow", "numba", "mujoco", "paused"])
def test_no_worker_outlives_its_parent(tmp_path, kind, how):
    took = ended_after(tmp_path, kind, how)
    print(f"{kind} {how.name}: workers gone after {took:.2f} s")
    assert took < 3


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS frameworks do not survive a fork")
def test_forked_workers_end_too(tmp_path):
    assert ended_after(tmp_path, "numba", signal.SIGKILL, "fork") < 3


@pytest.fixture
def machine(monkeypatch):
    monkeypatch.delenv(workers.MAX_SWAP, raising=False)
    monkeypatch.delenv(workers.MIN_FREE, raising=False)
    monkeypatch.setattr(workers, "_first", True)
    monkeypatch.setattr(workers, "CHECK_S", 0.05)
    now = {"free": 20.0, "swap": 0.0}
    monkeypatch.setattr(workers, "memory_gb", lambda: (now["free"], now["swap"]))
    return now


@pytest.mark.parametrize("short", [{"swap": 2.1}, {"free": 3.9}])
def test_a_pool_does_not_start_without_memory(machine, short):
    machine.update(short)
    with pytest.raises(SystemExit, match="NOT STARTED"):
        workers.WorkerPool(1)


def test_the_limits_can_be_set(machine, monkeypatch):
    machine.update(swap=5.0, free=1.0)
    monkeypatch.setenv(workers.MAX_SWAP, "6")
    assert "memory free" in workers.memory_trouble()
    monkeypatch.setenv(workers.MIN_FREE, "0.5")
    assert not workers.memory_trouble()


def test_the_options_set_the_limits(monkeypatch):
    monkeypatch.setenv(workers.MAX_SWAP, "2")
    parser = workers.argparse.ArgumentParser()
    workers.add_memory_options(parser)
    assert not vars(parser.parse_args(["--max-swap-gb", "7"]))
    assert workers.limit(workers.MAX_SWAP) == 7


def test_jobs_wait_while_memory_is_short(machine, capsys):
    with workers.WorkerPool(1, "spawn") as pool:
        assert pool.submit(abs, -1).result() == 1
        machine["swap"] = 9.0
        time.sleep(0.5)
        waiting = pool.submit(abs, -2)
        time.sleep(1)
        assert not waiting.done()
        machine["swap"] = 0.0
        assert waiting.result(timeout=10) == 2
    said = capsys.readouterr().err
    assert said.count("PAUSED") == 1 and "9.0 GB of swap" in said and "going on" in said


def test_a_later_pool_waits_instead_of_ending_the_program(machine, monkeypatch):
    workers.WorkerPool(1).shutdown()
    machine["swap"] = 9.0
    monkeypatch.setattr(workers.time, "sleep", lambda _: machine.update(swap=0.0))
    workers.WorkerPool(1).shutdown()


def test_memory_is_read_from_the_machine():
    free, swap = workers.memory_gb()
    assert 0 < free < 4096 and swap >= 0


def test_the_film_keeps_no_frames_while_it_waits(tmp_path, monkeypatch):
    frames = [np.full((2, 3, 3), k, np.uint8) for k in range(4)]
    monkeypatch.setattr(intake_film.ImageFont, "truetype", lambda *_: None)
    monkeypatch.setattr(intake_film, "run", lambda job, camera: camera.frames.extend(frames))
    file = tmp_path / "clip.npy"
    job = ("title", None, 1.0, intake_film.SIDE, "old", 0, file)
    assert intake_film.clip(job) == file
    assert np.array_equal(np.load(file, mmap_mode="r"), frames)
