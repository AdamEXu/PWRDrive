"""The driving training scripts: retries resume explicitly, a refusal to start is final, and the
wait for other GPU jobs sees every trainer."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from pwrdrive.learned_driving import mirror, train_v6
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


@pytest.mark.parametrize("refusal", ["STALE_EXIT", "UNVERIFIED_EXIT", "CONFLICT_EXIT"])
def test_a_refusal_ends_the_script_at_once(tmp_path, refusal):
    code, calls = retries(tmp_path, [getattr(mirror, refusal)])
    assert code == getattr(mirror, refusal)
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
        "/Library/Frameworks/Python.framework/Versions/3.12/Resources/Python.app/Contents/MacOS/Python"
        " -m pwrdrive.learned_driving.train_v6 train --run main",
        "/Library/Frameworks/Python.framework/Versions/3.12/Resources/Python.app/Contents/MacOS/Python"
        " train/train.py r23all --seed 0 --epochs 64 --project runs/train3/masked",
        ".venv/bin/python train.py both --seed 0",
        "python3.12 -u -X faulthandler -m pwrdrive.learned_driving.train_v6 train",
        "uv run -m pwrdrive.learned_driving.train_v6 train",
        "/opt/homebrew/bin/uv run --extra dev python -m pwrdrive.learned_driving.train_v6 train",
        "uv run train/train.py real",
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
        "vim pwrdrive/learned_driving/train_v6.py",
        "/usr/bin/vim /Users/x/PWRDrive/pwrdrive/learned_driving/train_v6.py",
        "cat train/train.py.bak",
        "python train/train.py.bak",
        "python train/pretrain.py",
        "python constrain/train.py",
        "less train/train.py",
        "python -m pwrdrive.learned_driving.train_v6_notes",
        "python -m pytest pwrdrive/learned_driving/train_v6.py",
        "python -m py_compile train/train.py",
        "uv run ruff check pwrdrive/learned_driving/train_v6.py",
        "ipython train/train.py",
        "sh train/queue.sh runs/train3/masked r23all 0 64",
        "pgrep -fl train/train.py",
    ],
)
def test_the_gpu_job_pattern_skips_what_is_not_a_trainer(command):
    assert not matches(command)


@pytest.mark.parametrize(
    "script", ["pwrdrive/learned_driving/train_v6.py", "train/train.py"], ids=["driver", "bumper"]
)
def test_pgrep_finds_a_running_trainer(tmp_path, script):
    (tmp_path / script).parent.mkdir(parents=True)
    (tmp_path / script).write_text("import time\nprint('up', flush=True)\ntime.sleep(30)\n")
    dummy = subprocess.Popen(
        [sys.executable, script, "train"], cwd=tmp_path, stdout=subprocess.PIPE, text=True
    )
    try:
        assert dummy.stdout.readline() == "up\n"
        found = subprocess.run(
            ["/bin/sh", "-c", f'. "{LIB}"; pgrep -f "$TRAINERS"'], capture_output=True, text=True
        ).stdout.split()
        assert str(dummy.pid) in found
    finally:
        dummy.kill()
        dummy.wait()


def sandboxed_v6_script(tmp_path: Path, *options: str) -> tuple[int, str, list[str]]:
    """train_v6.sh with its lock folder in tmp_path and every program it starts stubbed: its exit
    code, its output and the `uv` command lines."""
    root, work, stubs = tmp_path / "repo", tmp_path / "work", tmp_path / "stubs"
    scripts = root / "scripts" / "learned_driving"
    for d in (scripts, work, stubs):
        d.mkdir(parents=True)
    (scripts / "lib.sh").write_text(LIB.read_text())
    text = (SCRIPTS / "train_v6.sh").read_text().replace("/Volumes/T9/pwrdrive-work", str(work))
    assert text.count("/Volumes/T9") == 1 and 'grep -q " on /Volumes/T9 ("' in text
    (scripts / "train_v6.sh").write_text(text)
    bodies = {
        "mount": 'echo "disk on /Volumes/T9 (apfs)"', "pgrep": "exit 1", "sleep": "exit 0",
        "nice": 'shift 2; "$@"', "caffeinate": 'shift; "$@"', "uv": 'echo "$*" >> "$CALLS"',
    }  # fmt: skip
    for name, body in bodies.items():
        (stubs / name).write_text(f"#!/bin/sh\n{body}\n")
        (stubs / name).chmod(0o755)
    calls = tmp_path / "calls"
    calls.touch()
    done = subprocess.run(
        ["/bin/sh", str(scripts / "train_v6.sh"), *options], capture_output=True, text=True,
        env={"PATH": f"{stubs}:/usr/bin:/bin", "CALLS": str(calls)}, timeout=30,
    )  # fmt: skip
    locked = any(work.iterdir())
    assert locked == bool(calls.read_text())
    return done.returncode, done.stdout + done.stderr, calls.read_text().splitlines()


def test_the_v6_script_picks_from_the_run_it_trained(tmp_path):
    code, _, calls = sandboxed_v6_script(tmp_path, "5", "--resume", "--worlds", "64")
    assert code == 0
    train, pick = calls
    assert " train --run main --minutes 5 " in train and train.endswith("--resume --worlds 64")
    assert " pick --run main " in pick and "--out" not in train + pick


@pytest.mark.parametrize(
    "options",
    [["5", "--run", "other"], ["5", "--run=other"], ["5", "--resume", "--out=x"], ["--out", "x"]],
    ids=" ".join,
)  # fmt: skip
def test_the_v6_script_refuses_another_run_before_it_takes_the_lock(tmp_path, options):
    code, output, calls = sandboxed_v6_script(tmp_path, *options)
    assert code == 2 and calls == []
    assert "always trains and picks the run main" in output


def test_an_abbreviated_option_cannot_slip_another_run_past_the_script():
    for option in ("--ru", "--ou"):
        with pytest.raises(SystemExit) as e:
            train_v6.parse_args(["train", option, "other"])
        assert e.value.code == 2


def test_a_usage_error_is_not_retried(tmp_path):
    code, calls = retries(tmp_path, [2, 0])
    assert code == 2 and calls == ["train --run main"]
