"""The driving training scripts: retries resume explicitly, a refusal to start is final, and the
wait for other GPU jobs sees every trainer."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from pwrdrive.learned_driving import mirror, train_2026, train_v5, train_v6
from pwrdrive.learned_driving.field import REPO_ROOT

SCRIPTS = REPO_ROOT / "scripts" / "learned_driving"
LIB = SCRIPTS / "lib.sh"
SHELL = os.environ.get("LAUNCHER_SHELL", "/bin/sh")
TIMEOUT = 15
DRIVERS = ["train_v4.sh", "train_v5.sh", "train_v6.sh"]
LAUNCHERS = sorted(p.name for p in SCRIPTS.glob("train_*.sh"))
LABELS = {
    "train_v4.sh": ("feat/driver-2026 train_v4.sh",),
    "train_v5.sh": ("feat/driver-v5 train_v5.sh",),
    "train_v6.sh": ("feat/driver-v6 train_v6.sh",),
    "train_defense.sh": ("feat/defense-stage3 train_defense.sh", "defense"),
}
REFUSALS = [2, mirror.STALE_EXIT, mirror.UNVERIFIED_EXIT, mirror.CONFLICT_EXIT]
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
        [SHELL, "-c", f'. "{LIB}"; train_with_retries "{stub}" train --run main'],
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


@pytest.mark.parametrize("script", sorted(SCRIPTS.glob("train_*.sh")), ids=lambda p: p.name)
def test_every_training_script_parses_and_waits_on_every_trainer(script):
    assert subprocess.run([SHELL, "-n", str(script)]).returncode == 0
    text = script.read_text()
    assert ". scripts/learned_driving/lib.sh" in text
    assert 'pgrep -f "$TRAINERS' in text


def matches(command: str) -> bool:
    done = subprocess.run(
        [SHELL, "-c", f'. "{LIB}"; printf "%s\\n" "$1" | grep -Eq "$TRAINERS"', "sh", command]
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
        "python -m pwrdrive.learned_driving.some_other_train train --run main",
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
            [SHELL, "-c", f'. "{LIB}"; pgrep -f "$TRAINERS"'], capture_output=True, text=True
        ).stdout.split()
        assert str(dummy.pid) in found
    finally:
        dummy.kill()
        dummy.wait()


class Sandbox:
    """The training scripts with their lock folder in tmp_path and every program they start stubbed.
    `uv` ends with `codes` in turn and then 0, and `on_uv` and `on_sleep` are what else the stubs
    do, with the lock's path in $LOCK. `on_lock` is what `uv` does when it is to take the lock."""

    def __init__(
        self, tmp_path: Path, codes=(0,), on_uv: str = ":", on_sleep: str = ":",
        on_lock: str = 'exec "$REAL_UV" "$@"',
    ):  # fmt: skip
        self.scripts = tmp_path / "repo" / "scripts" / "learned_driving"
        self.work, stubs = tmp_path / "work", tmp_path / "stubs"
        for d in (self.scripts, self.work, stubs):
            d.mkdir(parents=True)
        self.lock = self.work / "GPU_LOCK_DRIVING"
        self.hold = self.work / "GPU_LOCK_DRIVING.hold"
        self.calls = tmp_path / "calls"
        self.calls.touch()
        (tmp_path / "codes").write_text("".join(f"{c}\n" for c in codes))
        for source in (LIB, *SCRIPTS.glob("train_*.sh")):
            text = source.read_text().replace("/Volumes/T9/pwrdrive-work", str(self.work))
            if source != LIB:
                assert text.count("/Volumes/T9") == 1 and 'grep -q " on /Volumes/T9 ("' in text
            else:
                assert "/Volumes" not in text
            (self.scripts / source.name).write_text(text)
        uv = f"""
            if [ "$1 $2 $3 $4 $5 $6" = "run --no-sync python -I -S -" ]; then
                {on_lock}
                exit
            fi
            echo "$*" >> "$CALLS"
            n=$(wc -l < "$CALLS" | tr -d " ")
            c=$(sed -n "${{n}}p" "$CODES")
        """
        bodies = {
            "mount": 'echo "disk on /Volumes/T9 (apfs)"', "pgrep": "exit 1", "sleep": on_sleep,
            "nice": 'shift 2; "$@"', "caffeinate": 'shift; "$@"',
            "uv": f"{uv}\n{on_uv}\nexit ${{c:-0}}",
        }  # fmt: skip
        for name, body in bodies.items():
            (stubs / name).write_text(f"#!/bin/sh\n{body}\n")
            (stubs / name).chmod(0o755)
        self.env = {
            "HOME": str(tmp_path), "REAL_UV": shutil.which("uv"), "UV_PYTHON": sys.executable,
            "UV_OFFLINE": "1", "TMPDIR": str(tmp_path),
            "PATH": f"{stubs}:/usr/bin:/bin", "CALLS": str(self.calls), "LOCK": str(self.lock),
            "CODES": str(tmp_path / "codes"), "SEEN": str(tmp_path / "seen"),
        }  # fmt: skip
        self.seen = tmp_path / "seen"

    def start(self, script: str, *options: str) -> subprocess.Popen:
        return subprocess.Popen(
            [SHELL, str(self.scripts / script), *options], env=self.env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )  # fmt: skip

    def run(self, script: str, *options: str) -> tuple[int, str, list[str]]:
        """Its exit code, its output and the `uv` command lines."""
        job = self.start(script, *options)
        try:
            output, _ = job.communicate(timeout=TIMEOUT)
        finally:
            job.kill()
        return job.returncode, output, self.calls.read_text().splitlines()


def sandboxed(tmp_path: Path, script: str, *options: str, codes=(0,)) -> tuple[int, str, list[str]]:
    return Sandbox(tmp_path, codes).run(script, *options)


@pytest.mark.parametrize("script", DRIVERS)
@pytest.mark.parametrize("before", [[], [1]], ids=["at once", "after a crash"])
@pytest.mark.parametrize("refusal", REFUSALS)
def test_a_refusal_ends_every_script(tmp_path, script, before, refusal):
    code, output, calls = sandboxed(tmp_path, script, "5", codes=[*before, refusal])
    assert code == refusal and len(calls) == len(before) + 1
    assert "--resume" not in calls[0] and "not retrying" in output


@pytest.mark.parametrize("script", DRIVERS)
def test_only_a_retry_after_a_crash_resumes(tmp_path, script):
    code, _, calls = sandboxed(tmp_path, script, "5", codes=[1, 138, 0])
    assert code == 0
    trains = [c for c in calls if " train --run main " in c]
    assert [c.endswith("--resume") for c in trains] == [False, True, True]


@pytest.mark.parametrize("script", DRIVERS)
def test_a_driver_script_picks_from_the_run_it_trained(tmp_path, script):
    code, _, calls = sandboxed(tmp_path, script, "5", "--resume", "--worlds", "64")
    assert code == 0
    train, pick = calls
    assert " train --run main --minutes 5 " in train and train.endswith("--resume --worlds 64")
    assert " pick --run main " in pick and "--out" not in train + pick


@pytest.mark.parametrize("script", DRIVERS)
@pytest.mark.parametrize(
    "options",
    [["5", "--run", "other"], ["5", "--run=other"], ["5", "--resume", "--out=x"], ["--out", "x"]],
    ids=" ".join,
)  # fmt: skip
def test_a_driver_script_refuses_another_run_before_it_takes_the_lock(tmp_path, script, options):
    code, output, calls = sandboxed(tmp_path, script, *options)
    assert code == 2 and calls == [] and not any((tmp_path / "work").iterdir())
    assert "always trains and picks the run main" in output


@pytest.mark.parametrize("module", [train_2026, train_v5, train_v6], ids=lambda m: m.__name__[-5:])
@pytest.mark.parametrize("option", ["--ru", "--ou"])
def test_an_abbreviated_option_cannot_slip_another_run_past_the_script(module, option):
    with pytest.raises(SystemExit) as e:
        module.parse_args(["train", option, "other"])
    assert e.value.code == 2


def test_a_usage_error_is_not_retried(tmp_path):
    code, calls = retries(tmp_path, [2, 0])
    assert code == 2 and calls == ["train --run main"]


def claim_of(script: str, pid: int) -> str:
    version = script.removeprefix("train_").removesuffix(".sh")
    branch = "feat/driver-2026" if version == "v4" else f"feat/driver-{version}"
    return f"driving: {branch} {script} pid {pid}, Mon Dec 21 12:00:00 PST 2026\n"


@pytest.fixture
def dead_pid() -> int:
    gone = subprocess.Popen(["/usr/bin/true"])
    gone.wait()
    return gone.pid


@pytest.mark.parametrize("script", DRIVERS)
@pytest.mark.parametrize("held", [False, True], ids=["", "with a hold file"])
@pytest.mark.parametrize("codes", [*([r] for r in REFUSALS), [1, 4], [1] * 5, [0, 1]], ids=str)
def test_a_script_that_fails_leaves_neither_lock_nor_hold(tmp_path, script, held, codes):
    box = Sandbox(tmp_path, codes)
    if held:
        box.hold.touch()
    code, output, _ = box.run(script, "5")
    assert code == codes[-1]
    assert not any(box.work.iterdir()) and "lock released" in output


@pytest.mark.parametrize("script", DRIVERS)
def test_the_lock_names_the_script_for_as_long_as_it_trains_and_picks(tmp_path, script):
    box = Sandbox(tmp_path, on_uv='cat "$LOCK" >> "$SEEN"; ls "$LOCK.hold" >> "$SEEN"')
    job = box.start(script, "5")
    job.communicate(timeout=TIMEOUT)
    claims = box.seen.read_text().splitlines()
    assert len(claims) == 2 and claims[0] == claims[1]
    assert claims[0].startswith(claim_of(script, job.pid).split(",")[0])


@pytest.mark.parametrize(
    ("script", "held", "kept"),
    [("train_v4.sh", False, False), ("train_v5.sh", False, False), ("train_v5.sh", True, True),
     ("train_v6.sh", False, True)],
)  # fmt: skip
def test_a_script_that_succeeds_keeps_the_lock_only_for_an_evaluation(tmp_path, script, held, kept):
    box = Sandbox(tmp_path)
    if held:
        box.hold.touch()
    assert box.run(script, "5")[0] == 0
    assert (box.lock.exists(), box.hold.exists()) == (kept, kept)


WAIT_THREE_TIMES = """
wc -l < "$CALLS" >> "$SEEN"
n=$(wc -l < "$SEEN" | tr -d " ")
[ "$n" -gt 3 ] || cat "$LOCK" > "$SEEN.$n"
[ "$n" -ne 3 ] || rm "$LOCK"
"""
FOREIGN = {
    "another job": lambda script, dead: "bumpers: queue.sh pid 1, today\n",
    "another job that names no pid": lambda script, dead: "someone\n",
    "an empty file": lambda script, dead: "",
    "another version's dead run": lambda script, dead: claim_of(
        next(s for s in DRIVERS if s != script), dead
    ),
    "a live run of the same version": lambda script, dead: claim_of(script, os.getpid()),
    "a live run that recorded no start time": lambda script, dead: claim_of(
        script, os.getpid()
    ).replace("\n", " [flock]\n"),
}


@pytest.mark.parametrize("script", DRIVERS)
@pytest.mark.parametrize("claim", FOREIGN.values(), ids=FOREIGN.keys())
def test_a_script_waits_for_a_lock_that_is_not_its_own(tmp_path, script, claim, dead_pid):
    box = Sandbox(tmp_path, on_sleep=WAIT_THREE_TIMES)
    text = claim(script, dead_pid)
    box.lock.write_text(text)
    code, output, calls = box.run(script, "5")
    assert [(tmp_path / f"seen.{k}").read_text() for k in (1, 2, 3)] == [text] * 3
    assert box.seen.read_text().split() == ["0"] * 3
    assert code == 0 and len(calls) == 2 and "waiting for the GPU lock" in output


@pytest.mark.parametrize("script", DRIVERS)
def test_a_stopped_script_leaves_a_lock_that_became_anothers_alone(tmp_path, script):
    box = Sandbox(tmp_path, [4], on_uv='echo "bumpers: queue.sh" > "$LOCK"; touch "$LOCK.hold"')
    assert box.run(script, "5")[0] == 4
    assert box.lock.read_text() == "bumpers: queue.sh\n" and box.hold.exists()


@pytest.mark.parametrize("script", DRIVERS)
def test_a_script_stopped_while_it_waits_leaves_the_lock_alone(tmp_path, script):
    box = Sandbox(tmp_path, on_sleep='echo x >> "$SEEN"; /bin/sleep 0.05')
    box.lock.write_text("bumpers: queue.sh\n")
    box.hold.touch()
    job = box.start(script, "5")
    try:
        while not box.seen.exists() and job.poll() is None:
            time.sleep(0.01)
        job.terminate()
        job.communicate(timeout=TIMEOUT)
    finally:
        job.kill()
    assert job.returncode == 1 and box.calls.read_text() == ""
    assert box.lock.read_text() == "bumpers: queue.sh\n" and box.hold.exists()


@pytest.mark.parametrize("script", DRIVERS)
def test_a_script_takes_over_the_lock_of_its_own_killed_run(tmp_path, script, dead_pid):
    box = Sandbox(tmp_path, [4], on_uv='cat "$LOCK" >> "$SEEN"', on_sleep='echo x >> "$SEEN.slept"')
    box.lock.write_text(claim_of(script, dead_pid))
    assert box.run(script, "5", "--resume")[0] == 4
    assert f"pid {dead_pid}," not in box.seen.read_text()
    assert not (tmp_path / "seen.slept").exists() and not any(box.work.iterdir())


@pytest.mark.parametrize("script", DRIVERS)
def test_a_lock_kept_for_an_evaluation_is_waited_for(tmp_path, script, dead_pid):
    asleep = 'cat "$LOCK" >> "$SEEN"; rm "$LOCK" "$LOCK.hold"'
    box = Sandbox(tmp_path, [4], on_sleep=asleep)
    box.lock.write_text(claim_of(script, dead_pid))
    box.hold.touch()
    assert box.run(script, "5", "--resume")[0] == 4
    assert box.seen.read_text() == claim_of(script, dead_pid)


@pytest.mark.parametrize("left", [False, True], ids=["free", "left by a killed run"])
def test_only_one_of_many_scripts_started_at_once_holds_the_lock(tmp_path, left, dead_pid):
    alone = 'mkdir "$SEEN.busy" || echo overlap >> "$SEEN"; /bin/sleep 0.02; rmdir "$SEEN.busy"'
    box = Sandbox(tmp_path, [4] * 24, on_uv=alone, on_sleep="/bin/sleep 0.01")
    if left:
        box.lock.write_text(claim_of("train_v5.sh", dead_pid))
    jobs = [box.start(script, "5") for script in DRIVERS * 8]
    try:
        assert [job.communicate(timeout=TIMEOUT * 2) and job.returncode for job in jobs] == [4] * 24
    finally:
        for job in jobs:
            job.kill()
    assert len(box.calls.read_text().splitlines()) == 24
    assert not box.seen.exists() and not any(box.work.iterdir())


@pytest.mark.parametrize("script", DRIVERS)
def test_taking_the_lock_fails_by_itself_without_a_look_at_it_first(tmp_path, script):
    """A link to nothing stands for a lock made just after a look: `[ -e ]` cannot see it."""
    box = Sandbox(tmp_path, [4], on_sleep='wc -l < "$CALLS" >> "$SEEN"; rm "$LOCK"')
    box.lock.symlink_to(tmp_path / "nothing")
    assert box.run(script, "5")[0] == 4
    assert box.seen.read_text().split() == ["0"] and not (tmp_path / "nothing").exists()


@pytest.mark.parametrize("script", DRIVERS)
def test_a_dead_lock_is_cleared_by_one_script_at_a_time(tmp_path, script, dead_pid):
    box = Sandbox(tmp_path, [4], on_sleep='cat "$LOCK" >> "$SEEN"; rmdir "$LOCK.clearing"')
    box.lock.write_text(claim_of(script, dead_pid))
    Path(f"{box.lock}.clearing").mkdir()
    code, output, _ = box.run(script, "5")
    assert code == 4 and f"{box.lock}.clearing" in output
    assert box.seen.read_text() == claim_of(script, dead_pid)


@contextmanager
def lock_process(box, name, label=("feat/driver-v5 train_v5.sh",)):
    commands = """
        . "$1"
        lock=$LOCK
        sed() {
            result=$(command sed "$@")
            if [ "$name" = B ]; then touch "$SEEN.paused"; read -r resume; fi
            echo "$result"
        }
        sleep() {
            if [ "$name" = B ] && [ ! -e "$SEEN.paused" ]; then
                touch "$SEEN.paused"
                read -r resume
            else
                touch "$SEEN.$name.waiting"
                exit 75
            fi
        }
        name=$2
        shift 2
        take_gpu_lock "$@"
        touch "$SEEN.$name.owner"
        read -r finish
    """
    job = subprocess.Popen(
        [SHELL, "-c", commands, "sh", box.scripts / "lib.sh", name, *label],
        env=box.env,
        cwd=box.work,
        stdin=subprocess.PIPE,
        text=True,
    )
    try:
        yield job
    finally:
        job.kill()
        job.wait()
        job.stdin.close()


def wait_for_marker(box, job, *names):
    deadline = time.monotonic() + TIMEOUT
    while not any(box.seen.with_suffix("." + name).exists() for name in names):
        assert time.monotonic() < deadline, (names, job.poll())
        time.sleep(0.01)


def test_a_stale_check_cannot_evict_a_new_owner(tmp_path):
    box = Sandbox(tmp_path)
    with lock_process(box, "A") as first:
        wait_for_marker(box, first, "A.owner")
        with lock_process(box, "B") as contender:
            wait_for_marker(box, contender, "paused")
            first.communicate("release\n", timeout=TIMEOUT)
            assert first.returncode == 0 and not box.lock.exists()
            with lock_process(box, "C") as successor:
                wait_for_marker(box, successor, "C.owner")
                claim = box.lock.read_text()
                contender.stdin.write("resume\n")
                contender.stdin.flush()
                wait_for_marker(box, contender, "B.owner", "B.waiting")
                assert successor.poll() is None and box.lock.read_text() == claim
                assert not (tmp_path / "seen.B.owner").exists()


def test_a_reused_pid_does_not_protect_a_killed_owner(tmp_path):
    box = Sandbox(tmp_path, [4], on_sleep='touch "$SEEN"; rm "$LOCK"')
    with lock_process(box, "A") as first:
        wait_for_marker(box, first, "A.owner")
    claim = box.lock.read_text().replace(f"pid {first.pid},", f"pid {os.getpid()},")
    box.lock.write_text(re.sub(r"started .+? (.+) \[", r"started 1 \1 [", claim))
    assert box.run("train_v5.sh", "5")[0] == 4
    assert not box.seen.exists()


def test_a_crash_during_lock_maintenance_does_not_block_recovery(tmp_path, dead_pid):
    box = Sandbox(tmp_path, [4], on_sleep='touch "$SEEN"; rm "$LOCK"')
    box.lock.write_text(claim_of("train_v5.sh", dead_pid))
    leftover = Path(f"{box.lock}.clearing")
    leftover.mkdir()
    os.utime(leftover, (1, 1))
    assert box.run("train_v5.sh", "5")[0] == 4
    assert not box.seen.exists() and not any(box.work.iterdir())


@pytest.mark.parametrize("script", LAUNCHERS)
def test_an_empty_lock_file_is_a_reservation_however_old_it_is(tmp_path, script):
    box = Sandbox(tmp_path, [0], on_sleep='wc -l < "$CALLS" >> "$SEEN"; rm "$LOCK"')
    box.lock.touch()
    os.utime(box.lock, (1, 1))
    code, output, _ = box.run(script, "5")
    assert code == 0 and "reserved by hand" in output
    assert box.seen.read_text().split() == ["0"]


@pytest.mark.parametrize("script", LAUNCHERS)
def test_a_live_owner_keeps_its_claim_when_the_disk_drops_out_and_comes_back(tmp_path, script):
    """A second folder at the same path stands for the new mount: its flock is free, and the owner
    still holds the flock of the old one."""
    box = Sandbox(tmp_path, on_sleep='wc -l < "$CALLS" >> "$SEEN"; kill -9 "$OWNER"')
    with lock_process(box, "A", LABELS[script]) as owner:
        wait_for_marker(box, owner, "A.owner")
        box.work.rename(tmp_path / "old mount")
        box.work.mkdir()
        shutil.copy2(tmp_path / "old mount" / box.lock.name, box.lock)
        box.env["OWNER"] = str(owner.pid)
        code, output, calls = box.run(script, "5")
    assert box.seen.exists(), "the claim of a live owner was replaced"
    assert box.seen.read_text().split() == ["0"]
    assert code == 0 and calls and f"pid {owner.pid}," in output


@pytest.mark.parametrize("script", LAUNCHERS)
@pytest.mark.parametrize("held", [False, True], ids=["", "with a hold file"])
def test_any_script_clears_a_dead_claim_that_has_no_hold(tmp_path, script, held):
    box = Sandbox(tmp_path, [0], on_sleep='cat "$LOCK" >> "$SEEN"; rm "$LOCK" "$LOCK.hold"')
    with lock_process(box, "A", ("feat/driver-v7 train_v7.sh",)) as owner:
        wait_for_marker(box, owner, "A.owner")
    claim = box.lock.read_text()
    if held:
        box.hold.touch()
    assert box.run(script, "5")[0] == 0
    assert (box.seen.read_text() if box.seen.exists() else "") == (claim if held else "")


STOP = 'kill -TERM "$(sed "s/.* pid \\([0-9]*\\),.*/\\1/" "$LOCK")"'


@pytest.mark.parametrize("script", LAUNCHERS)
def test_a_script_stopped_while_it_takes_the_lock_leaves_nothing(tmp_path, script):
    box = Sandbox(tmp_path, on_lock=f'"$REAL_UV" "$@" || exit; {STOP}')
    code, output, calls = box.run(script, "5")
    assert code == 1 and calls == [] and "lock released" in output
    assert not any(box.work.iterdir())


def test_defense_stopped_while_it_takes_the_lock_keeps_a_requested_hold(tmp_path):
    box = Sandbox(tmp_path, on_lock=f'"$REAL_UV" "$@" || exit; {STOP}')
    box.hold.touch()
    code, _, calls = box.run("train_defense.sh", "5")
    assert code == 1 and calls == []
    assert box.hold.exists() and box.lock.read_text().startswith("defense: ")


@pytest.mark.parametrize("ending", ["a refusal", "a stop"])
def test_a_script_stopped_while_it_releases_the_lock_still_releases_it(tmp_path, ending):
    stop_twice = {"on_uv": STOP} if ending == "a stop" else {}
    box = Sandbox(tmp_path, [4], **stop_twice)
    cat = tmp_path / "stubs" / "cat"
    cat.write_text(f'#!/bin/sh\n[ ! -s "$CALLS" ] || {STOP}\nexec /bin/cat "$@"\n')
    cat.chmod(0o755)
    code, _, calls = box.run("train_v5.sh", "5")
    assert code == (1 if ending == "a stop" else 4) and len(calls) == 1
    assert not any(box.work.iterdir())


@pytest.mark.parametrize("script", LAUNCHERS)
@pytest.mark.parametrize("left", ["", "bumpers: queue.sh\n"], ids=["no claim", "another's claim"])
def test_a_uv_that_does_nothing_does_not_start_training(tmp_path, script, left):
    box = Sandbox(tmp_path, on_lock="exit 0")
    if left:
        box.lock.write_text(left)
    code, output, calls = box.run(script, "5")
    assert code == 1 and calls == [] and "not training" in output
    assert (box.lock.read_text() if box.lock.exists() else "") == left


@pytest.mark.parametrize("vanishing", ["claim", "clearing"])
def test_a_lock_that_vanishes_during_the_look_at_it_is_free(tmp_path, vanishing, dead_pid):
    look, remove = ("lstat", "unlink") if vanishing == "claim" else ("is_dir", "rmdir")
    (tmp_path / "vanish.py").write_text(f"""
import os, pathlib
look = pathlib.Path.{look}
def look_then_vanish(self, **options):
    found = look(self, **options)
    os.{remove}(self)
    return found
pathlib.Path.{look} = look_then_vanish
""")
    vanish = f'"{tmp_path}/vanish.py"'
    box = Sandbox(tmp_path, [4], on_lock=f'/bin/cat {vanish} - | "$REAL_UV" "$@"')
    if vanishing == "claim":
        box.lock.write_text(claim_of("train_v5.sh", dead_pid))
    else:
        Path(f"{box.lock}.clearing").mkdir()
    code, output, calls = box.run("train_v5.sh", "5")
    assert code == 4 and len(calls) == 1, output


@pytest.mark.parametrize("killed", ["before the link", "after the link"])
def test_what_a_kill_leaves_while_a_claim_is_published_is_cleaned_up(tmp_path, killed):
    """The next script must not write through a leftover that is still linked to a claim."""
    when = "die()" if killed == "before the link" else "link(*names); die()"
    (tmp_path / "kill.py").write_text(f"""
import os
link, die = os.link, lambda: os.kill(os.getpid(), 9)
def killed_link(*names): {when}
os.link = killed_link
""")
    box = Sandbox(tmp_path, [4], on_lock=f'/bin/cat "{tmp_path}/kill.py" - | "$REAL_UV" "$@"')
    code, _, calls = box.run("train_v5.sh", "5")
    assert code == 137 and calls == [] and not box.lock.exists()
    uv = tmp_path / "stubs" / "uv"
    uv.write_text(uv.read_text().replace(f'/bin/cat "{tmp_path}/kill.py" - |', "exec"))
    assert box.run("train_v5.sh", "5")[0] == 4
    assert not any(box.work.iterdir())


def test_v6_reports_a_failed_evaluation_hold(tmp_path):
    box = Sandbox(tmp_path)
    touch = tmp_path / "stubs" / "touch"
    touch.write_text("#!/bin/sh\nexit 1\n")
    touch.chmod(0o755)
    code, output, calls = box.run("train_v6.sh", "5")
    assert len(calls) == 2
    assert code != 0 and "done" not in output and "evaluation" in output
    assert box.lock.exists() and box.hold.exists()


@pytest.mark.skipif(not (SCRIPTS / "train_defense.sh").exists(), reason="no Stage 3 launcher")
class TestDefenseLock:
    @pytest.mark.parametrize("owner", ["defense", "driver"])
    def test_defense_waits_for_a_live_owner(self, tmp_path, owner):
        box = Sandbox(tmp_path, on_sleep='cat "$LOCK" > "$SEEN"; rm "$LOCK"')
        if owner == "defense":
            claim = f"defense: feat/defense-stage3 train_defense.sh pid {os.getpid()}, now"
            box.lock.write_text(claim + "\n")
        else:
            claim = claim_of("train_v5.sh", os.getpid()).strip()
            date = tmp_path / "stubs" / "date"
            date.write_text(f'#!/bin/sh\n[ "$#" -gt 0 ] || echo "{claim}" > "$LOCK"\n')
            date.chmod(0o755)
        code, _, calls = box.run("train_defense.sh", "5", "main")
        assert code == 0 and len(calls) == 1
        assert box.seen.exists() and box.seen.read_text().strip() == claim

    def test_defense_leaves_a_replacement_claim_alone(self, tmp_path):
        box = Sandbox(tmp_path, on_uv='echo "bumpers: queue.sh" > "$LOCK"')
        assert box.run("train_defense.sh", "5", "main")[0] == 0
        assert box.lock.exists() and box.lock.read_text() == "bumpers: queue.sh\n"

    def test_defense_keeps_a_requested_hold_even_on_failure(self, tmp_path):
        box = Sandbox(tmp_path, [1] * 5)
        box.hold.touch()
        code, _, calls = box.run("train_defense.sh", "5", "main")
        assert code == 1 and len(calls) == 5
        assert box.hold.exists() and box.lock.read_text().startswith("defense: ")
