"""The driving training scripts: retries resume explicitly, a refusal to start is final, and the
wait for other GPU jobs sees every trainer."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from pwrdrive.learned_driving import mirror
from pwrdrive.learned_driving.field import REPO_ROOT

SCRIPTS = REPO_ROOT / "scripts" / "learned_driving"
LIB = SCRIPTS / "lib.sh"
STUB = """#!/bin/sh
echo "$*" >> "$CALLS"
n=$(wc -l < "$CALLS" | tr -d ' ')
exit $(sed -n "${n}p" "$CODES")
"""


def retries(tmp_path: Path, codes: list[int]) -> tuple[int, list[str]]:
    stub = tmp_path / "trainer"
    stub.write_text(STUB)
    stub.chmod(0o755)
    (tmp_path / "codes").write_text("".join(f"{c}\n" for c in codes))
    env = {"PATH": "/usr/bin:/bin", "RETRY_WAIT": "0"}
    env |= {"CALLS": str(tmp_path / "calls"), "CODES": str(tmp_path / "codes")}
    done = subprocess.run(
        ["/bin/sh", "-c", f'. "{LIB}"; train_with_retries "{stub}" train --run main'],
        env=env, capture_output=True, text=True, timeout=30,
    )  # fmt: skip
    calls = (tmp_path / "calls").read_text().splitlines()
    return done.returncode, calls


def test_a_crash_is_retried_with_an_explicit_resume(tmp_path):
    code, calls = retries(tmp_path, [1, 0])
    assert code == 0
    assert calls == ["train --run main", "train --run main --resume"]


def test_a_stale_checkpoint_refusal_ends_the_script_at_once(tmp_path):
    code, calls = retries(tmp_path, [mirror.STALE_EXIT])
    assert code == mirror.STALE_EXIT
    assert calls == ["train --run main"]


def test_an_unverified_laptop_copy_on_a_retry_ends_the_script(tmp_path):
    code, calls = retries(tmp_path, [1, mirror.UNVERIFIED_EXIT, 0])
    assert code == mirror.UNVERIFIED_EXIT
    assert calls == ["train --run main", "train --run main --resume"]


def test_five_crashes_in_a_row_give_up(tmp_path):
    code, calls = retries(tmp_path, [1] * 6)
    assert code == 1
    assert len(calls) == 5
    assert all(c.endswith("--resume") for c in calls[1:])


def test_the_v6_script_trains_through_the_retry_loop():
    text = (SCRIPTS / "train_v6.sh").read_text()
    assert ". scripts/learned_driving/lib.sh" in text
    assert "train_with_retries nice" in text
    assert "--resume" not in text.split("train_with_retries", 1)[1].split("\n", 1)[0]


@pytest.mark.parametrize("script", sorted(SCRIPTS.glob("train_*.sh")), ids=lambda p: p.name)
def test_every_training_script_parses_and_waits_on_every_trainer(script):
    assert subprocess.run(["/bin/sh", "-n", str(script)]).returncode == 0
    text = script.read_text()
    assert ". scripts/learned_driving/lib.sh" in text
    assert 'pgrep -f "$TRAINERS' in text


def matches(command: str) -> bool:
    done = subprocess.run(
        ["/bin/sh", "-c", f'. "{LIB}"; printf "%s\\n" "$1" | grep -Eq "$TRAINERS"', "sh", command]
    )
    return done.returncode == 0


@pytest.mark.parametrize(
    "command",
    [
        "uv run python -m pwrdrive.learned_driving.train_v6 train --run main --minutes 240",
        "python -m pwrdrive.learned_driving.train_v7 train",
        "python -m pwrdrive.learned_driving.train_v12 pick --run main",
        "python -m pwrdrive.learned_driving.train_v5 train --run main",
        "python -m pwrdrive.learned_driving.train_2026 train --run main",
        "python -m pwrdrive.learned_driving.train --run x",
        "python -m pwrdrive.learned_driving.arena_train --run x",
        "python -m pwrdrive.learned_driving.human_train train",
        "python -m pwrdrive.learned_driving.defense_train train --run main",
        "python pwrdrive/learned_driving/train_v6.py train",
        "python -m pwrdrive.learned_driving.train_v6",
        "yolo train/train.py --data x",
    ],
)
def test_the_gpu_job_pattern_sees_every_trainer(command):
    assert matches(command)


@pytest.mark.parametrize(
    "command",
    [
        "sh scripts/learned_driving/train_v6.sh 240",
        "python -m pwrdrive.learned_driving.eval_v6 --driver x",
        "python -m pwrdrive.learned_driving.trip_audit",
        "uv run pytest tests/test_learned_v6.py",
    ],
)
def test_the_gpu_job_pattern_skips_what_is_not_a_trainer(command):
    assert not matches(command)


def test_pgrep_finds_a_running_v6_trainer():
    argv = [sys.executable, "-c", "import time; time.sleep(30)"]
    dummy = subprocess.Popen([*argv, "-m", "pwrdrive.learned_driving.train_v6", "train"])
    try:
        found = subprocess.run(
            ["/bin/sh", "-c", f'. "{LIB}"; pgrep -f "$TRAINERS"'], capture_output=True, text=True
        ).stdout.split()
        assert str(dummy.pid) in found
    finally:
        dummy.kill()
        dummy.wait()
