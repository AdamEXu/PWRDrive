"""The driving training scripts: retries resume explicitly, a refusal to start is final, and the
wait for other GPU jobs sees every trainer."""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from pwrdrive.learned_driving import mirror, train_2026, train_v5, train_v6
from pwrdrive.learned_driving.field import REPO_ROOT

SCRIPTS = Path(os.environ.get("LAUNCHER_SCRIPTS", REPO_ROOT / "scripts" / "learned_driving"))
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


@pytest.mark.parametrize("script", LAUNCHERS)
def test_every_training_script_parses(script):
    assert subprocess.run([SHELL, "-n", str(SCRIPTS / script)]).returncode == 0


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
    """The training scripts of `source` with their lock folders in tmp_path and every program they
    start stubbed. `uv` ends with `codes` in turn and then 0, and `on_uv`, `on_sleep` and `on_pgrep`
    are what else the stubs do, with the lock's path in $LOCK. `on_lock` is what the python that
    handles the lock does; `real "$@"` runs it, after the python code in $PRELUDE."""

    def __init__(
        self, tmp_path: Path, codes=(0,), on_uv: str = ":", on_sleep: str = ":",
        on_lock: str = 'real "$@"', on_pgrep: str = "exit 1", source: Path = SCRIPTS,
    ):  # fmt: skip
        self.scripts = tmp_path / "repo" / "scripts" / "learned_driving"
        self.work, self.gpu, stubs = tmp_path / "work", tmp_path / "gpu", tmp_path / "stubs"
        for d in (self.scripts, self.work, self.gpu, stubs):
            d.mkdir(parents=True)
        self.lock = self.work / "GPU_LOCK_DRIVING"
        self.hold = self.work / "GPU_LOCK_DRIVING.hold"
        self.calls = tmp_path / "calls"
        self.calls.touch()
        (tmp_path / "codes").write_text("".join(f"{c}\n" for c in codes))
        self.install(source)
        uv = f"""
            if [ "$1 $2 $3 $4 $5" = "run --no-sync python -I -S" ]; then
                [ "$6" != -c ] || {{ echo "{stubs}/python"; exit; }}
                shift 3
                exec "{stubs}/python" "$@"
            fi
            echo "$*" >> "$CALLS"
            n=$(wc -l < "$CALLS" | tr -d " ")
            c=$(sed -n "${{n}}p" "$CODES")
        """
        python = f"""
            real() {{
                if [ -z "$PRELUDE" ]; then
                    "$REAL_PYTHON" "$@"
                elif [ "$3" = -c ]; then
                    program=$PRELUDE$4
                    shift 4
                    "$REAL_PYTHON" -I -S -c "$program" "$@"
                else
                    shift 3
                    {{ echo "$PRELUDE"; /bin/cat; }} | "$REAL_PYTHON" -I -S - "$@"
                fi
            }}
            {on_lock}
        """
        bodies = {
            "mount": 'echo "disk on /Volumes/T9 (apfs)"', "pgrep": on_pgrep, "sleep": on_sleep,
            "nice": 'shift 2; "$@"', "caffeinate": 'shift; "$@"', "python": python,
            "uv": f"{uv}\n{on_uv}\nexit ${{c:-0}}",
        }  # fmt: skip
        for name, body in bodies.items():
            (stubs / name).write_text(f"#!/bin/sh\n{body}\n")
            (stubs / name).chmod(0o755)
        self.env = {
            "HOME": str(tmp_path), "REAL_PYTHON": sys.executable, "TMPDIR": str(tmp_path),
            "PATH": f"{stubs}:/usr/bin:/bin", "CALLS": str(self.calls), "LOCK": str(self.lock),
            "CODES": str(tmp_path / "codes"), "SEEN": str(tmp_path / "seen"),
        }  # fmt: skip
        self.seen = tmp_path / "seen"

    def install(self, source: Path) -> None:
        for file in (source / "lib.sh", *source.glob("train_*.sh")):
            text = file.read_text().replace("/Volumes/T9/pwrdrive-work", str(self.work))
            text = text.replace("\ngpu=/usr\n", f"\ngpu='{self.gpu}'\n")
            assert "\ngpu=/" not in text
            assert text.count("/Volumes/T9") == (file.name != "lib.sh")
            (self.scripts / file.name).write_text(text)

    def start(self, script: str, *options: str, shell=(SHELL,)) -> subprocess.Popen:
        return subprocess.Popen(
            [*shell, str(self.scripts / script), *options], env=self.env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )  # fmt: skip

    def run(self, script: str, *options: str, shell=(SHELL,)) -> tuple[int, str, list[str]]:
        """Its exit code, its output and the `uv` command lines."""
        job = self.start(script, *options, shell=shell)
        try:
            output, _ = job.communicate(timeout=TIMEOUT)
        finally:
            job.kill()
        return job.returncode, output, self.calls.read_text().splitlines()

    def remount(self) -> None:
        """The disk drops out and comes back: a second folder at the same path is the new mount, and
        whoever has the first one open keeps it, with any flock on it."""
        old = self.work.with_name(f"mount {time.time_ns()}")
        self.work.rename(old)
        shutil.copytree(old, self.work, symlinks=True)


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
    """As the launchers from before the flock on the GPU wrote it."""
    name, kind = (*LABELS[script], "driving")[:2]
    return f"{kind}: {name} pid {pid}, Mon Dec 21 12:00:00 PST 2026\n"


def flock_claim_of(script: str, pid: int) -> str:
    return "launcher: " + claim_of(script, pid)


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
    assert claims[0].startswith(flock_claim_of(script, job.pid).split(",")[0])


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
    "a live old launcher": lambda script, dead: claim_of(script, os.getpid()),
    "a dead old launcher": lambda script, dead: claim_of(script, dead),
    "a dead old launcher with a flock": lambda script, dead: (
        claim_of(script, dead)[:-1] + ", started Mon Dec 21 12:00:00 2026 UTC [flock]\n"
    ),
    "a reservation": lambda script, dead: "reserved: NAME\n",
    "a reservation like an old claim": lambda script, dead: (
        "reserved: user pid 9999999, offline [flock]\n"
    ),
    "a reservation like a claim": lambda script, dead: "reserved: " + flock_claim_of(script, dead),
}


@pytest.mark.parametrize("script", LAUNCHERS)
@pytest.mark.parametrize("claim", FOREIGN.values(), ids=FOREIGN.keys())
def test_a_script_waits_for_a_lock_that_no_launcher_of_its_kind_made(
    tmp_path, script, claim, dead_pid
):
    box = Sandbox(tmp_path, on_sleep=WAIT_THREE_TIMES)
    text = claim(script, dead_pid)
    box.lock.write_text(text)
    os.utime(box.lock, (1, 1))
    code, output, calls = box.run(script, "5")
    assert [(tmp_path / f"seen.{k}").read_text() for k in (1, 2, 3)] == [text] * 3
    assert box.seen.read_text().split() == ["0"] * 3
    assert code == 0 and calls
    waits = [line for line in output.splitlines() if "waiting for the GPU lock" in line]
    assert len(waits) == 3 and all(ascii(text)[1:-1] in w for w in waits)
    assert all(w.endswith(f": rm {box.lock}") for w in waits)
    assert ("reserved by hand" in waits[0]) == text.startswith("reserved: ")


@pytest.mark.parametrize("kind", ["a folder", "a FIFO", "a link to a FIFO", "a link to nothing"])
def test_a_lock_path_that_is_no_file_is_waited_for(tmp_path, kind):
    box = Sandbox(tmp_path, [4], on_sleep='wc -l < "$CALLS" >> "$SEEN"; rm -r "$LOCK"')
    os.mkfifo(tmp_path / "fifo")
    match kind:
        case "a folder":
            box.lock.mkdir()
        case "a FIFO":
            os.mkfifo(box.lock)
        case "a link to a FIFO":
            box.lock.symlink_to(tmp_path / "fifo")
        case "a link to nothing":
            box.lock.symlink_to(tmp_path / "nothing")
    code, output, _ = box.run("train_v5.sh", "5")
    assert code == 4 and f"if nothing uses the GPU: rm {box.lock}" in output
    assert box.seen.read_text().split() == ["0"] and not (tmp_path / "nothing").exists()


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


@contextmanager
def lock_process(box, name, label=("feat/driver-v5 train_v5.sh",), prelude=""):
    """A shell that takes the GPU as launcher `name`, says so in seen.NAME.owner and keeps it until
    it reads a line. Every wait of its own is in seen.NAME.waiting."""
    commands = """
        . "$1"
        lock=$LOCK name=$2
        sleep() { echo >> "$SEEN.$name.waiting"; /bin/sleep 0.05; }
        pgrep() { return 1; }
        shift 2
        take_gpu_lock "$@"
        : > "$SEEN.$name.owner"
        read -r finish
    """
    job = subprocess.Popen(
        [SHELL, "-c", commands, "sh", box.scripts / "lib.sh", name, *label],
        env=box.env | {"PRELUDE": prelude, "NAME": name},
        stdin=subprocess.PIPE,
        text=True,
    )
    try:
        yield job
    finally:
        job.kill()
        job.wait()
        job.stdin.close()


def wait_for_marker(box, *names):
    deadline = time.monotonic() + TIMEOUT
    while not any(box.seen.with_suffix("." + name).exists() for name in names):
        assert time.monotonic() < deadline, names
        time.sleep(0.01)


def seen_by(box, name) -> bool:
    return box.seen.with_suffix("." + name).exists()


PAUSE = """
import builtins, io, os, time
def pause():
    at = os.environ["SEEN"] + "." + os.environ["NAME"]
    if not os.path.exists(at + ".paused"):
        open(at + ".paused", "w").close()
        until = time.monotonic() + 9
        while not os.path.exists(at + ".resume") and time.monotonic() < until:
            time.sleep(0.01)
"""
AFTER_THE_LOOK = (
    PAUSE
    + """
lexists = os.path.lexists
def look_then_pause(path):
    found = lexists(path)
    if str(path).endswith(".hold"):
        pause()
    return found
os.path.lexists = look_then_pause
"""
)
BEFORE_THE_LINK = (
    PAUSE
    + """
link = os.link
def pause_then_link(*names):
    pause()
    link(*names)
os.link = pause_then_link
"""
)
AFTER_THE_CREATION = (
    PAUSE
    + """
def then_pause(create):
    def opened(path, mode="r", *rest, **options):
        file = create(path, mode, *rest, **options)
        if "x" in mode:
            pause()
        return file
    return opened
io.open = then_pause(io.open)
builtins.open = then_pause(builtins.open)
"""
)


def resume(box, name):
    box.seen.with_suffix(f".{name}.resume").touch()


def leftover(box, label=("feat/driver-v5 train_v5.sh",)) -> str:
    """The claim that a killed launcher left at the lock path."""
    with lock_process(box, "killed", label):
        wait_for_marker(box, "killed.owner")
    box.seen.with_suffix(".killed.owner").unlink()
    return box.lock.read_text()


def settle(box, **jobs):
    """Until each of the launchers has the GPU, has ended or has waited twice from now on."""
    counts = {name: waits(box, name) for name in jobs}
    deadline = time.monotonic() + TIMEOUT
    while not all(
        seen_by(box, f"{name}.owner")
        or job.poll() is not None
        or waits(box, name) > counts[name] + 1
        for name, job in jobs.items()
    ):
        assert time.monotonic() < deadline, counts
        time.sleep(0.01)


def waits(box, name) -> int:
    path = box.seen.with_suffix(f".{name}.waiting")
    return len(path.read_text().splitlines()) if path.exists() else 0


def test_a_remount_while_a_leftover_is_taken_over_makes_no_second_owner(tmp_path):
    box = Sandbox(tmp_path)
    leftover(box)
    with lock_process(box, "A", prelude=AFTER_THE_LOOK) as first:
        wait_for_marker(box, "A.paused")
        box.remount()
        with lock_process(box, "B") as second:
            settle(box, B=second)
            resume(box, "A")
            settle(box, A=first, B=second)
            assert [seen_by(box, "A.owner"), seen_by(box, "B.owner")].count(True) == 1
            owner, name = (first, "B") if seen_by(box, "A.owner") else (second, "A")
            assert f" pid {owner.pid}," in box.lock.read_text()
            owner.communicate("release\n", timeout=TIMEOUT)
            wait_for_marker(box, f"{name}.owner")


def test_a_remount_while_a_claim_is_made_leaves_no_empty_lock(tmp_path):
    box = Sandbox(tmp_path, [4], on_sleep='cat "$LOCK" >> "$SEEN"; touch "$SEEN"; rm "$LOCK"')
    with lock_process(box, "A", prelude=BEFORE_THE_LINK) as first:
        wait_for_marker(box, "A.paused")
        box.remount()
        with lock_process(box, "B", prelude=AFTER_THE_CREATION):
            deadline = time.monotonic() + TIMEOUT
            while not (seen_by(box, "B.paused") or waits(box, "B")):
                assert time.monotonic() < deadline
                time.sleep(0.01)
            resume(box, "A")
            settle(box, A=first)
            assert box.lock.read_text() != ""
    assert box.run("train_v5.sh", "5")[0] == 4
    assert not box.seen.exists() and not any(box.work.iterdir())


@pytest.mark.parametrize("script", LAUNCHERS)
def test_a_live_owner_keeps_the_gpu_when_the_disk_drops_out_and_comes_back(tmp_path, script):
    box = Sandbox(tmp_path, on_sleep='wc -l < "$CALLS" >> "$SEEN"; kill -9 "$OWNER"')
    with lock_process(box, "A", LABELS[script]) as owner:
        wait_for_marker(box, "A.owner")
        box.remount()
        box.env["OWNER"] = str(owner.pid)
        code, output, calls = box.run(script, "5")
    assert box.seen.exists(), "the claim of a live owner was replaced"
    assert set(box.seen.read_text().split()) == {"0"}
    assert code == 0 and calls and f"pid {owner.pid}," in output


NO_SUCH_PROCESS = """
import os
def kill(pid, signal, kill=os.kill):
    if signal:
        return kill(pid, signal)
    raise ProcessLookupError
os.kill = kill
"""


def test_an_owner_whose_process_cannot_be_seen_keeps_the_gpu(tmp_path):
    """As from another PID namespace, once the flock of the old mount no longer counts."""
    box = Sandbox(tmp_path)
    with lock_process(box, "A"):
        wait_for_marker(box, "A.owner")
        box.remount()
        with lock_process(box, "B", prelude=NO_SUCH_PROCESS) as other:
            settle(box, B=other)
            assert not seen_by(box, "B.owner")


NAMESPACE = ["unshare", "--user", "--map-root-user", "--pid", "--fork", "--mount-proc"]


@pytest.mark.skipif(
    sys.platform != "linux" or subprocess.run([*NAMESPACE, "true"]).returncode != 0,
    reason="no PID namespaces here",
)
def test_a_launcher_in_another_pid_namespace_waits(tmp_path):
    box = Sandbox(tmp_path, on_sleep='echo >> "$SEEN"; /bin/sleep 0.05')
    with lock_process(box, "A"):
        wait_for_marker(box, "A.owner")
        box.remount()
        other = box.start("train_v6.sh", "5", shell=(*NAMESPACE, "--kill-child", SHELL))
        while other.poll() is None and not (box.seen.exists() and len(box.seen.read_text()) > 2):
            time.sleep(0.01)
        waited = other.poll() is None
        other.kill()
        other.communicate(timeout=TIMEOUT)
    assert waited and box.calls.read_text() == ""


@pytest.mark.parametrize("script", LAUNCHERS)
@pytest.mark.parametrize("held", [False, True], ids=["", "with a hold file"])
def test_any_script_takes_over_a_leftover_claim_that_has_no_hold(tmp_path, script, held):
    box = Sandbox(tmp_path, [0], on_sleep='cat "$LOCK" >> "$SEEN"; rm "$LOCK" "$LOCK.hold"')
    claim = leftover(box, ("feat/driver-v7 train_v7.sh",))
    if held:
        box.hold.touch()
    code, output, _ = box.run(script, "5")
    assert code == 0
    assert (box.seen.read_text() if box.seen.exists() else "") == (claim if held else "")
    assert (f"kept for an evaluation; after it: rm {box.hold} {box.lock}" in output) == held


def test_a_shorter_claim_leaves_nothing_of_the_leftover_it_replaces(tmp_path):
    box = Sandbox(tmp_path, [4], on_uv='cat "$LOCK" >> "$SEEN"')
    leftover(box, ("feat/a-branch-with-a-very-long-name train_v7.sh" * 3,))
    assert box.run("train_v5.sh", "5")[0] == 4
    claim = r"launcher: driving: feat/driver-v5 train_v5.sh pid .+\n"
    assert re.fullmatch(claim, box.seen.read_text())


@pytest.mark.parametrize("left", [False, True], ids=["free", "left by a killed run"])
def test_only_one_of_many_scripts_started_at_once_trains(tmp_path, left):
    alone = 'mkdir "$SEEN.busy" || echo overlap >> "$SEEN"; /bin/sleep 0.02; rmdir "$SEEN.busy"'
    box = Sandbox(tmp_path, [4] * 24, on_uv=alone, on_sleep="/bin/sleep 0.01")
    if left:
        leftover(box)
    jobs = [box.start(script, "5") for script in DRIVERS * 8]
    try:
        assert [job.communicate(timeout=TIMEOUT * 4) and job.returncode for job in jobs] == [4] * 24
    finally:
        for job in jobs:
            job.kill()
    assert len(box.calls.read_text().splitlines()) == 24
    assert not box.seen.exists() and not any(box.work.iterdir())


@pytest.mark.parametrize("script", LAUNCHERS)
def test_a_claim_that_is_replaced_during_a_wait_is_noticed_before_training(tmp_path, script):
    box = Sandbox(
        tmp_path,
        on_pgrep='[ ! -e "$SEEN" ] || exit 1',
        on_sleep="""
            if [ ! -e "$SEEN" ]; then
                rm "$LOCK"
                (set -C; echo "reserved: NAME" > "$LOCK")
            elif [ "$(wc -l < "$SEEN")" -ge 2 ]; then
                rm "$LOCK"
            fi
            wc -l < "$CALLS" >> "$SEEN"
        """,
    )
    code, output, calls = box.run(script, "5")
    assert code == 0 and calls and box.seen.read_text().split() == ["0"] * 3
    assert "another trainer to finish" in output and "reserved by hand" in output


@pytest.mark.parametrize("script", LAUNCHERS)
@pytest.mark.parametrize("error", [2, 3, 127])
def test_a_failing_process_search_does_not_start_training(tmp_path, script, error):
    box = Sandbox(
        tmp_path, on_sleep='wc -l < "$CALLS" >> "$SEEN"',
        on_pgrep=f'[ "$(cat "$SEEN" 2>/dev/null | wc -l)" -ge 3 ] && exit 1; exit {error}',
    )  # fmt: skip
    code, output, calls = box.run(script, "5")
    assert code == 0 and calls and box.seen.read_text().split() == ["0"] * 3
    assert "waiting for pgrep to work" in output


@pytest.mark.parametrize("script", LAUNCHERS)
def test_a_script_waits_for_trainers_and_renders_that_have_no_lock(tmp_path, script):
    """Version 6 waits only 10 minutes for a render."""
    box = Sandbox(
        tmp_path, on_sleep='cat "$LOCK" >> "$SEEN"',
        on_pgrep="""
            n=$(cat "$SEEN" 2>/dev/null | wc -l)
            case $2 in *Blender*) [ "$n" -lt 40 ] ;; *) [ "$n" -lt 3 ] ;; esac
        """,
    )  # fmt: skip
    code, output, calls = box.run(script, "5")
    assert code == 0 and calls and output.count("another trainer to finish") == 3
    renders = 20 if script == "train_v6.sh" else 37
    assert output.count("a Blender render to finish") == renders
    claims = box.seen.read_text().splitlines()
    assert len(claims) == 3 + renders and len(set(claims)) == 1


def test_a_trainer_that_outlives_its_launcher_keeps_the_gpu(tmp_path):
    box = Sandbox(
        tmp_path, [4, 4], on_sleep="/bin/sleep 0.05",
        on_uv='echo start >> "$SEEN"; /bin/sleep 1.5; echo end >> "$SEEN"',
    )  # fmt: skip
    first = box.start("train_v5.sh", "5")
    try:
        while not box.seen.exists():
            time.sleep(0.01)
    finally:
        first.kill()
    first.wait()
    code, output, _ = box.run("train_v6.sh", "5")
    first.stdout.close()
    assert code == 4 and f"pid {first.pid}," in output
    assert box.seen.read_text().split() == ["start", "end"] * 2


@pytest.mark.parametrize("script", LAUNCHERS)
def test_a_retry_waits_for_a_trainer_that_outlives_its_uv(tmp_path, script):
    box = Sandbox(
        tmp_path, [0, 4] if script in DRIVERS else [], on_sleep=":",
        on_uv="""
            echo start >> "$SEEN"
            [ "$n" -gt 1 ] || { (/bin/sleep 1; echo end >> "$SEEN") >/dev/null 2>&1 & kill -9 $$; }
        """,
    )  # fmt: skip
    code, output, calls = box.run(script, "5")
    assert code == (4 if script in DRIVERS else 0) and len(calls) == 2, output
    assert box.seen.read_text().split() == ["start", "end", "start"]


@pytest.mark.skipif(sys.platform != "darwin", reason="caffeinate is macOS only")
def test_the_real_programs_around_a_trainer_pass_the_lock_on(tmp_path):
    box = Sandbox(tmp_path)
    (tmp_path / "trainer.py").write_text("""
import fcntl, os, sys
assert os.path.samestat(os.fstat(9), os.stat(sys.argv[1]))
other = os.open(sys.argv[1], os.O_RDONLY)
try:
    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sys.exit(42)
""")
    env = {"HOME": str(tmp_path), "LOCK": str(box.lock), "UV_OFFLINE": "1"}
    env |= {"UV_PYTHON": sys.executable, "PATH": f"{Path(shutil.which('uv')).parent}:/usr/bin:/bin"}
    commands = """
        . "$1"
        lock=$LOCK
        finds() { return 1; }
        take_gpu_lock test
        run_trainer nice -n 15 caffeinate -i uv run --no-project python "$2" "$3"
    """
    done = subprocess.run(
        [SHELL, "-c", commands, "sh", box.scripts / "lib.sh", tmp_path / "trainer.py", box.gpu],
        env=env, cwd=REPO_ROOT, capture_output=True, text=True, timeout=TIMEOUT * 2,
    )  # fmt: skip
    assert done.returncode == 42, done
    assert not any(box.work.iterdir())


def test_the_lock_is_a_folder_of_the_system_that_every_account_can_open_and_none_can_replace():
    assert (SCRIPTS / "lib.sh").read_text().count("\ngpu=/usr\n") == 1
    usr, root = os.lstat("/usr"), os.stat("/")
    assert stat.S_ISDIR(usr.st_mode) and stat.S_IMODE(usr.st_mode) == 0o755
    assert usr.st_uid == root.st_uid == 0 and not root.st_mode & stat.S_IWOTH


STOP = 'kill -TERM "$(sed "s/.* pid \\([0-9]*\\),.*/\\1/" "$LOCK")"'


@pytest.mark.parametrize("script", LAUNCHERS)
def test_a_script_stopped_while_it_takes_the_lock_leaves_nothing(tmp_path, script):
    box = Sandbox(tmp_path, on_lock=f'real "$@" || exit; [ ! -e "$LOCK" ] || {STOP}')
    code, output, calls = box.run(script, "5")
    assert code == 1 and calls == [] and "lock released" in output
    assert not any(box.work.iterdir())


def test_defense_stopped_while_it_takes_the_lock_keeps_a_requested_hold(tmp_path):
    box = Sandbox(tmp_path, on_lock=f'real "$@" || exit; {STOP}')
    box.hold.touch()
    code, _, calls = box.run("train_defense.sh", "5")
    assert code == 1 and calls == []
    assert box.hold.exists() and box.lock.read_text().startswith("launcher: defense: ")


@pytest.mark.parametrize("ending", ["a refusal", "a stop"])
def test_a_script_stopped_while_it_releases_the_lock_still_releases_it(tmp_path, ending):
    stop_twice = {"on_uv": STOP} if ending == "a stop" else {}
    on_release = f'[ ! -s "$CALLS" ] || [ ! -e "$LOCK" ] || {STOP}'
    box = Sandbox(tmp_path, [4], on_lock=f'{on_release}\nreal "$@"', **stop_twice)
    code, _, calls = box.run("train_v5.sh", "5")
    assert code == (1 if ending == "a stop" else 4) and len(calls) == 1
    assert not any(box.work.iterdir())


@pytest.mark.parametrize("script", LAUNCHERS)
def test_a_lock_that_became_a_fifo_does_not_block_the_release(tmp_path, script):
    refusal = 4 if script in DRIVERS else 1
    box = Sandbox(tmp_path, [refusal] * 5, on_uv='rm -f "$LOCK"; mkfifo "$LOCK"')
    code, output, _ = box.run(script, "5")
    assert code == refusal and box.lock.is_fifo() and "lock released" not in output


def test_a_disk_that_stops_answering_does_not_block_the_release(tmp_path):
    """The child stuck on the disk keeps the flock, so its late unlink cannot hit a successor."""
    box = Sandbox(tmp_path, [4], on_uv='touch "$SEEN.stalled"')
    box.env["PRELUDE"] = """
import os, signal, time
def stall(path, unlink=os.unlink):
    while os.path.exists(os.environ["SEEN"] + ".stalled"):
        time.sleep(0.05)
    unlink(path)
os.unlink = stall
"""
    started = time.monotonic()
    code, output, calls = box.run("train_v5.sh", "5")
    assert code == 4 and len(calls) == 1 and time.monotonic() - started < 14
    assert "does not answer" in output and box.lock.exists()
    box.env["PRELUDE"] = ""
    assert box.run("train_v5.sh", "5")[0] == 0
    assert not any(box.work.iterdir())


@pytest.mark.parametrize("script", LAUNCHERS)
def test_a_caller_with_errexit_waits_too(tmp_path, script):
    box = Sandbox(tmp_path, on_sleep=WAIT_THREE_TIMES)
    box.lock.write_text("reserved: NAME\n")
    code, _, calls = box.run(script, "5", shell=(SHELL, "-e"))
    assert code == 0 and calls and box.seen.read_text().split() == ["0"] * 3


@pytest.mark.parametrize("script", DRIVERS)
def test_a_caller_with_errexit_gets_the_exit_code_of_a_refusal(tmp_path, script):
    box = Sandbox(tmp_path, [1, 4])
    code, _, calls = box.run(script, "5", shell=(SHELL, "-e"))
    assert code == 4 and len(calls) == 2 and not any(box.work.iterdir())


@pytest.mark.parametrize("script", LAUNCHERS)
@pytest.mark.parametrize("left", ["", "bumpers: queue.sh\n"], ids=["no claim", "another's claim"])
def test_a_uv_that_does_nothing_does_not_start_training(tmp_path, script, left):
    box = Sandbox(tmp_path)
    uv = tmp_path / "stubs" / "uv"
    uv.write_text("#!/bin/sh\n[ $3 = python ] && [ $4 = -I ] || echo train >> $CALLS\n")
    if left:
        box.lock.write_text(left)
    code, output, calls = box.run(script, "5")
    assert code == 1 and calls == [] and "not training" in output
    assert (box.lock.read_text() if box.lock.exists() else "") == left


def test_a_leftover_that_vanishes_during_the_look_at_it_is_free(tmp_path):
    box = Sandbox(tmp_path, [4])
    leftover(box)
    box.env["PRELUDE"] = """
import os
def look_then_vanish(path, look=os.path.lexists):
    if os.path.exists(os.environ["LOCK"]):
        os.unlink(os.environ["LOCK"])
    return look(path)
os.path.lexists = look_then_vanish
"""
    code, output, calls = box.run("train_v5.sh", "5")
    assert code == 4 and len(calls) == 1, output


@pytest.mark.parametrize("killed", ["before the link", "after the link"])
def test_what_a_kill_leaves_while_a_claim_is_published_is_cleaned_up(tmp_path, killed):
    when = "die()" if killed == "before the link" else "link(*names); die()"
    box = Sandbox(tmp_path, [4], on_sleep='touch "$SEEN"')
    box.env["PRELUDE"] = f"""
import os
link, die = os.link, lambda: os.kill(os.getpid(), 9)
def killed_link(*names): {when}
os.link = killed_link
"""
    code, _, calls = box.run("train_v5.sh", "5")
    assert code not in (0, 4) and calls == []
    box.env["PRELUDE"] = ""
    assert box.run("train_v5.sh", "5")[0] == 4
    assert not box.seen.exists() and not any(box.work.iterdir())


def test_a_disk_that_is_gone_while_the_lock_is_taken_is_waited_for(tmp_path):
    box = Sandbox(tmp_path, [4], on_sleep='touch "$SEEN"; mkdir "${LOCK%/*}"')
    box.work.rmdir()
    code, output, _ = box.run("train_v5.sh", "5")
    assert code == 4 and box.seen.exists() and "No such file or directory" in output


def test_v6_reports_a_failed_evaluation_hold(tmp_path):
    box = Sandbox(tmp_path)
    touch = tmp_path / "stubs" / "touch"
    touch.write_text("#!/bin/sh\nexit 1\n")
    touch.chmod(0o755)
    code, output, calls = box.run("train_v6.sh", "5")
    assert len(calls) == 2
    assert code != 0 and "done" not in output and "evaluation" in output
    assert box.lock.exists() and box.hold.exists()


class TestDefenseLock:
    def test_defense_leaves_a_replacement_claim_alone(self, tmp_path):
        box = Sandbox(tmp_path, on_uv='echo "bumpers: queue.sh" > "$LOCK"')
        assert box.run("train_defense.sh", "5", "main")[0] == 0
        assert box.lock.exists() and box.lock.read_text() == "bumpers: queue.sh\n"

    def test_defense_keeps_a_requested_hold_even_on_failure(self, tmp_path):
        box = Sandbox(tmp_path, [1] * 5)
        box.hold.touch()
        code, _, calls = box.run("train_defense.sh", "5", "main")
        assert code == 1 and len(calls) == 5
        assert box.hold.exists() and box.lock.read_text().startswith("launcher: defense: ")


OLD = ["1dce62d", "5d0d8b6", "983eb53"]


def old_scripts(tmp_path: Path, commit: str) -> Path:
    found = subprocess.run(
        ["git", "archive", commit, "scripts/learned_driving"], cwd=REPO_ROOT, capture_output=True
    )
    if found.returncode:
        pytest.skip(f"this clone does not have {commit}")
    (tmp_path / "old").mkdir()
    subprocess.run(["tar", "-x", "-C", tmp_path / "old"], input=found.stdout, check=True)
    return tmp_path / "old" / "scripts" / "learned_driving"


@pytest.mark.parametrize("commit", OLD)
@pytest.mark.parametrize("script", LAUNCHERS)
class TestUpgrade:
    """The scripts of before the flock on the GPU, in another checkout, against these."""

    SLEEP = 'echo >> "$SEEN.slept"; /bin/sleep 0.05'
    TRAIN = """
        echo "start $OF" >> "$SEEN"
        until [ -e "$SEEN.go" ]; do /bin/sleep 0.02; done
    """

    def race(self, tmp_path, first: Path, second: Path, script: str):
        """Starts the script of `first`, then that of `second` until it has waited three times."""
        box = Sandbox(tmp_path, [4] * 9, on_sleep=self.SLEEP, on_uv=self.TRAIN, source=first)
        box.env["OF"] = "first"
        jobs = [box.start(script, "5")]
        try:
            while not box.seen.exists():
                time.sleep(0.01)
            claim = box.lock.read_text()
            box.install(second)
            box.env["OF"] = "second"
            jobs.append(box.start(script, "5"))
            deadline = time.monotonic() + TIMEOUT
            while len(box.seen.read_text().splitlines()) == 1 and (
                not seen_by(box, "slept")
                or len(box.seen.with_suffix(".slept").read_text().splitlines()) < 3
            ):
                assert time.monotonic() < deadline
                time.sleep(0.01)
            waited = box.seen.read_text().split() == ["start", "first"]
            same = box.lock.read_text() == claim
            box.seen.with_suffix(".go").touch()
            outputs = [job.communicate(timeout=TIMEOUT)[0] for job in jobs]
        finally:
            box.seen.with_suffix(".go").touch()
            for job in jobs:
                job.kill()
        return waited and same, outputs, box

    def test_these_wait_for_a_live_old_launcher(self, tmp_path, commit, script):
        old = old_scripts(tmp_path, commit)
        waited, outputs, box = self.race(tmp_path, old, SCRIPTS, script)
        assert waited, outputs
        assert "is no claim of these scripts" in outputs[1] and "lock released" in outputs[1]
        assert not any(box.work.iterdir())

    def test_a_live_old_launcher_waits_for_these(self, tmp_path, commit, script):
        old = old_scripts(tmp_path, commit)
        waited, outputs, box = self.race(tmp_path, SCRIPTS, old, script)
        assert waited, outputs
        assert "waiting for the GPU lock: launcher: " in outputs[1]
        assert not any(box.work.iterdir())

    def test_an_old_launcher_does_not_reclaim_a_leftover_of_these(self, tmp_path, commit, script):
        old = old_scripts(tmp_path, commit)
        box = Sandbox(tmp_path, on_sleep='cat "$LOCK" >> "$SEEN"; rm "$LOCK"')
        claim = leftover(box, LABELS[script])
        box.install(old)
        assert box.run(script, "5")[0] == 0
        assert box.seen.read_text() == claim
