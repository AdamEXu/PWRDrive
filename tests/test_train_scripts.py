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
NO_LOCK = 6
REFUSALS = [2, mirror.STALE_EXIT, mirror.UNVERIFIED_EXIT, mirror.CONFLICT_EXIT, NO_LOCK]
REQUEST = "requested: NAME\n"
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
        "python -m pwrdrive.learned_driving.train_v6",
        "/Users/x/My Projects/v6/bin/python -m pwrdrive.learned_driving.train_v6 train",
        "/Users/x/My Projects/bin/uv run python -m pwrdrive.learned_driving.train_v6 train",
        "/Library/Frameworks/Python.framework/Versions/3.12/Resources/Python.app/Contents/MacOS/Python"
        " -m pwrdrive.learned_driving.train_v6 train --run main",
        "/Library/Frameworks/Python.framework/Versions/3.12/Resources/Python.app/Contents/MacOS/Python"
        " train/train.py r23all --seed 0 --epochs 64 --project runs/train3/masked",
        ".venv/bin/python train.py both --seed 0 --epochs 32 --project runs/train3",
        "/usr/bin/python3 /Volumes/T9/some space/train/train.py real --project x --epochs 3",
        "python train/train.py real --seed=0 --epochs=3 --project=x",
        "python3.12 -u -X faulthandler -m pwrdrive.learned_driving.train_v6 train",
        "uv run -m pwrdrive.learned_driving.train_v6 train",
        "/opt/homebrew/bin/uv run --extra dev python -m pwrdrive.learned_driving.train_v6 train",
        "uv run train/train.py real --epochs 3 --project runs/x",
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
        "python train/train.py",
        "python unrelated/train/train.py --epochs 3 --project x",
        "python unrelated/train/train.py config.yaml --epochs 3",
        "python -m other.learned_driving.train_v6 train",
        "python lint.py pwrdrive/learned_driving/train_v6.py",
    ],
)
def test_the_gpu_job_pattern_skips_what_is_not_a_trainer(command):
    assert not matches(command)


@pytest.mark.parametrize(
    ("script", "command", "trainer"),
    [
        (
            "pwrdrive/learned_driving/train_v6.py",
            "-m pwrdrive.learned_driving.train_v6 train",
            True,
        ),
        (
            "some space/train/train.py",
            "TREE/some space/train/train.py:r1:--epochs:3:--project:x",
            True,
        ),
        ("train/train.py", "train/train.py somewhere/else.yaml", False),
    ],
    ids=["driver", "bumper", "unrelated"],
)
def test_pgrep_finds_a_running_trainer_and_the_wait_names_it(tmp_path, script, command, trainer):
    (tmp_path / script).parent.mkdir(parents=True)
    for folder in Path(script).parents[:-1]:
        # Without these the package on sys.path is found, and its real trainer.
        (tmp_path / folder / "__init__.py").touch()
    (tmp_path / script).write_text("import time\nprint('up', flush=True)\ntime.sleep(30)\n")
    command = command.replace("TREE", str(tmp_path)).split(":" if ":" in command else " ")
    dummy = subprocess.Popen(
        [sys.executable, *command], cwd=tmp_path, stdout=subprocess.PIPE, text=True
    )
    try:
        assert dummy.stdout.readline() == "up\n"
        found = subprocess.run(
            [SHELL, "-c", f'. "{LIB}"; pgrep -f "$TRAINERS"'], capture_output=True, text=True
        ).stdout.split()
        assert (str(dummy.pid) in found) == trainer
        look = f'. "{LIB}"; pgrep() {{ echo {dummy.pid}; }}; finds x "a job"; echo "$why"'
        named = subprocess.run([SHELL, "-c", look], capture_output=True, text=True).stdout
        assert named.startswith(f"a job to finish: pid {dummy.pid} ") and "ython" in named
    finally:
        dummy.kill()
        dummy.wait()


class Sandbox:
    """The training scripts of `source` with their lock folders in tmp_path and every program they
    start stubbed. `uv` ends with `codes` in turn and then 0, and `on_uv`, `on_sleep` and `on_pgrep`
    are what else the stubs do, with the lock's path in $LOCK. `on_lock` is what the python that
    handles the lock does; `real "$@"` runs it, after the python code in $PRELUDE."""

    timeout = TIMEOUT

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
            [ "$1 $2" != "python find" ] || {{ echo "{stubs}/python"; exit; }}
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
        self.uv = lambda on_uv: write("uv", f"{uv}\n{on_uv}\nexit ${{c:-0}}")

        def write(name: str, body: str) -> None:
            (stubs / name).write_text(f"#!/bin/sh\n{body}\n")
            (stubs / name).chmod(0o755)

        bodies = {
            "mount": 'echo "disk on /Volumes/T9 (apfs)"', "pgrep": on_pgrep, "sleep": on_sleep,
            "nice": 'shift 2; "$@"', "caffeinate": 'shift; "$@"', "python": python,
        }  # fmt: skip
        for name, body in bodies.items():
            write(name, body)
        self.uv(on_uv)
        self.env = {
            "HOME": str(tmp_path), "REAL_PYTHON": sys.executable, "TMPDIR": str(tmp_path),
            "PATH": f"{stubs}:/usr/bin:/bin", "CALLS": str(self.calls), "LOCK": str(self.lock),
            "CODES": str(tmp_path / "codes"), "SEEN": str(tmp_path / "seen"),
        }  # fmt: skip
        self.seen = tmp_path / "seen"

    def install(self, source: Path) -> None:
        for file in (source / "lib.sh", *source.glob("train_*.sh"), *source.glob("gpu_lock_*.sh")):
            text = file.read_text().replace("/Volumes/T9/pwrdrive-work", str(self.work))
            text = text.replace("\ngpu=/usr\n", f"\ngpu='{self.gpu}'\n")
            assert "\ngpu=/" not in text
            assert text.count("/Volumes/T9") == file.name.startswith("train_")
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
            output, _ = job.communicate(timeout=self.timeout)
        finally:
            job.kill()
        return job.returncode, output, self.calls.read_text().splitlines()

    def clear(self, output: str) -> subprocess.CompletedProcess:
        """Pastes the last command in `output` that deletes something at the lock."""
        command = re.findall(r"sh \S*/gpu_lock_clear\.sh(?: [0-9a-f]{16})+", output)[-1]
        return subprocess.run(
            [SHELL, "-c", command], env=self.env, cwd="/", capture_output=True, text=True
        )

    def remount(self) -> None:
        """The disk drops out and comes back: a second folder at the same path is the new mount, and
        whoever has the first one open keeps it, with any flock on it."""
        old = self.work.with_name(f"mount {time.time_ns()}")
        self.work.rename(old)
        shutil.copytree(old, self.work, symlinks=True)


def until(true, job=None) -> None:
    deadline = time.monotonic() + 60
    while not true() and (job is None or job.poll() is None):
        assert time.monotonic() < deadline
        time.sleep(0.01)


def sandboxed(tmp_path: Path, script: str, *options: str, codes=(0,)) -> tuple[int, str, list[str]]:
    return Sandbox(tmp_path, codes).run(script, *options)


@pytest.mark.parametrize("script", LAUNCHERS)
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
@pytest.mark.parametrize("held", [False, True], ids=["", "with a requested hold"])
@pytest.mark.parametrize("codes", [*([r] for r in REFUSALS), [1, 4], [1] * 5, [0, 1]], ids=str)
def test_a_script_that_fails_leaves_no_lock_and_a_requested_hold_as_it_was(
    tmp_path, script, held, codes
):
    box = Sandbox(tmp_path, codes)
    if held:
        box.hold.write_text(REQUEST)
    code, output, _ = box.run(script, "5")
    assert code == codes[-1] and "lock released" in output
    assert list(box.work.iterdir()) == ([box.hold] if held else [])
    assert not held or box.hold.read_text() == REQUEST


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
        box.hold.write_text(REQUEST)
    code, output, _ = box.run(script, "5")
    assert code == 0 and (box.lock.exists(), box.hold.exists()) == (kept, kept)
    if kept:
        assert box.clear(output).returncode == 0 and not any(box.work.iterdir())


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
    assert ("reserved by hand" in waits[0]) == text.startswith("reserved: ")
    box.lock.write_text(text)
    os.utime(box.lock, (1, 1))
    assert box.clear(waits[0]).returncode != 0 or box.lock.exists() is False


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
    assert code == 4 and f"waiting for the GPU lock: {box.lock}: " in output
    assert "gpu_lock_clear.sh" not in output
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
        until(box.seen.exists, job)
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
lexists, rename = os.path.lexists, os.rename
def look_then_pause(path):
    found = lexists(path)
    if str(path).endswith(".hold"):
        pause()
    return found
def pause_then_rename(*names, **folders):
    pause()
    rename(*names, **folders)
os.path.lexists, os.rename = look_then_pause, pause_then_rename
"""
)
BEFORE_THE_LINK = (
    PAUSE
    + """
link = os.link
def pause_then_link(*names, **folders):
    pause()
    link(*names, **folders)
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
def open_then_pause(path, flags, *rest, os_open=os.open, **options):
    fd = os_open(path, flags, *rest, **options)
    if flags & os.O_EXCL:
        pause()
    return fd
os.open = open_then_pause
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
        until(lambda: box.seen.exists() and len(box.seen.read_text()) > 2, other)
        waited = other.poll() is None
        other.kill()
        other.communicate(timeout=TIMEOUT)
    assert waited and box.calls.read_text() == ""


@pytest.mark.parametrize("script", LAUNCHERS)
@pytest.mark.parametrize("hold", [None, REQUEST, ""], ids=["no hold", "a request", "a hold"])
def test_any_script_takes_over_a_leftover_claim_that_has_no_hold(tmp_path, script, hold):
    box = Sandbox(tmp_path, [0], on_sleep='cat "$LOCK" >> "$SEEN"; rm "$LOCK" "$LOCK.hold"')
    claim = leftover(box, ("feat/driver-v7 train_v7.sh",))
    if hold is not None:
        box.hold.write_text(hold)
    code, output, calls = box.run(script, "5")
    assert code == 0 and calls
    assert (box.seen.read_text() if box.seen.exists() else "") == (claim if hold == "" else "")
    assert ("keeps it for an evaluation" in output) == (hold == "")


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
        assert [job.communicate(timeout=TIMEOUT * 8) and job.returncode for job in jobs] == [4] * 24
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
        until(box.seen.exists, first)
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
import fcntl, os, stat, sys
assert os.path.samestat(os.fstat(9), os.stat(sys.argv[1]))
assert stat.S_ISFIFO(os.fstat(7).st_mode)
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
    box.hold.write_text(REQUEST)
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
    assert "does not answer" not in output, "the look at the FIFO blocked until the watchdog"


@pytest.mark.parametrize("ending", ["a refusal", "a stop"])
def test_a_disk_that_stops_answering_does_not_block_the_release(tmp_path, ending):
    """The child stuck on the disk keeps the flock, so its late unlink cannot hit a successor."""
    stop = STOP if ending == "a stop" else ":"
    box = Sandbox(tmp_path, [4], on_uv=f'touch "$SEEN.stalled"; {stop}')
    box.env["PRELUDE"] = """
import os, signal, time
def stall(path, unlink=os.unlink, **folder):
    while os.path.exists(os.environ["SEEN"] + ".stalled"):
        time.sleep(0.05)
    unlink(path, **folder)
os.unlink = stall
"""
    started = time.monotonic()
    code, output, calls = box.run("train_v5.sh", "5")
    assert code == (4 if ending == "a refusal" else 1) and len(calls) == 1
    assert output.count("does not answer") == 1 and time.monotonic() - started < 14
    assert any(box.work.iterdir())
    box.env["PRELUDE"] = ""
    box.uv(":")
    assert box.run("train_v5.sh", "5")[0] == 0
    assert not any(box.work.iterdir())


@pytest.mark.parametrize("script", LAUNCHERS)
def test_a_stopped_script_releases_the_lock_once(tmp_path, script):
    box = Sandbox(tmp_path, on_uv=STOP, on_lock='echo "$5" >> "$SEEN"; real "$@"')
    code, output, _ = box.run(script, "5")
    assert code == 1 and output.count("lock released") == 1
    assert box.seen.read_text().split() == ["take", "release"]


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
def look_then_vanish(*names, look=os.path.lexists, **folders):
    if os.path.exists(os.environ["LOCK"]):
        os.unlink(os.environ["LOCK"])
    return look(*names, **folders)
def vanish_then_rename(*names, rename=os.rename, **folders):
    look_then_vanish("")
    rename(*names, **folders)
os.path.lexists, os.rename = look_then_vanish, vanish_then_rename
"""
    code, output, calls = box.run("train_v5.sh", "5")
    assert code == 4 and len(calls) == 1, output


@pytest.mark.parametrize("killed", ["before the link", "after the link"])
def test_what_a_kill_leaves_while_a_claim_is_published_is_cleaned_up(tmp_path, killed):
    when = "die()" if killed == "before the link" else "link(*names, **folders); die()"
    box = Sandbox(tmp_path, [4], on_sleep='touch "$SEEN"')
    box.env["PRELUDE"] = f"""
import os
link, die = os.link, lambda: os.kill(os.getpid(), 9)
def killed_link(*names, **folders): {when}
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
    box = Sandbox(tmp_path, on_uv='[ "$n" = 1 ] || mkdir "$LOCK.hold"')
    code, output, calls = box.run("train_v6.sh", "5")
    assert code == 1 and len(calls) == 2
    assert "done" not in output and "may not be kept for the evaluation" in output
    assert "\nevaluation: " in box.lock.read_text()


class TestDefenseLock:
    def test_defense_leaves_a_replacement_claim_alone(self, tmp_path):
        box = Sandbox(tmp_path, on_uv='echo "bumpers: queue.sh" > "$LOCK"')
        assert box.run("train_defense.sh", "5", "main")[0] == 0
        assert box.lock.exists() and box.lock.read_text() == "bumpers: queue.sh\n"

    def test_defense_keeps_a_requested_hold_even_on_failure(self, tmp_path):
        box = Sandbox(tmp_path, [1] * 5)
        box.hold.write_text(REQUEST)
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
            until(box.seen.exists, jobs[0])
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


FAULT = """
import errno, os
def failing(call):
    def tried(path, *rest, **options):
        fixed = os.path.exists(os.environ["SEEN"] + ".fixed")
        if str(path).endswith(os.environ["BROKEN"]) and not fixed:
            raise OSError(errno.EIO, "Input/output error", path)
        return call(path, *rest, **options)
    return tried
os.open, os.lstat = failing(os.open), failing(os.lstat)
"""


@pytest.mark.parametrize("script", LAUNCHERS)
@pytest.mark.parametrize("broken", ["GPU_LOCK_DRIVING.hold", "GPU_LOCK_DRIVING"])
def test_a_claim_or_hold_that_cannot_be_read_is_waited_for(tmp_path, script, broken):
    box = Sandbox(
        tmp_path, [4],
        on_sleep="""
            cat "$LOCK" "$LOCK.hold" >> "$SEEN.files"
            wc -l < "$CALLS" >> "$SEEN"
            [ "$(wc -l < "$SEEN")" -lt 3 ] || { rm "$LOCK.hold"; touch "$SEEN.fixed"; }
        """,
    )  # fmt: skip
    claim = leftover(box)
    box.hold.write_text("evaluation: running\n")
    box.env |= {"PRELUDE": FAULT, "BROKEN": broken}
    code, output, calls = box.run(script, "5")
    assert code == 4 and len(calls) == 1, output
    assert box.seen.read_text().split() == ["0"] * 3
    assert seen_by(box, "files")
    assert box.seen.with_suffix(".files").read_text() == (claim + "evaluation: running\n") * 3
    assert output.count("Input/output error") == 3


HOLDS = {
    "an empty one": "",
    "one of an evaluation": "evaluation: x\n",
    "half a request": "requested: N",
}


@pytest.mark.parametrize("script", LAUNCHERS)
@pytest.mark.parametrize("text", HOLDS.values(), ids=HOLDS.keys())
def test_a_hold_that_lost_its_claim_is_waited_for_and_never_deleted(tmp_path, script, text):
    box = Sandbox(tmp_path, [4], on_sleep='wc -l < "$CALLS" >> "$SEEN"; /bin/sleep 0.05')
    box.hold.write_text(text)
    job = box.start(script, "5")
    try:
        until(lambda: box.seen.exists() and len(box.seen.read_text().split()) > 2, job)
        assert box.hold.read_text() == text and not box.lock.exists()
        job.terminate()
        output, _ = job.communicate(timeout=TIMEOUT)
    finally:
        job.kill()
    assert set(box.seen.read_text().split()) == {"0"} and box.calls.read_text() == ""
    assert box.hold.read_text() == text and "keeps it for an evaluation" in output
    assert box.clear(output).returncode == 0 and not any(box.work.iterdir())
    assert box.run(script, "5")[0] == 4


@pytest.mark.parametrize("script", ["train_v5.sh", "train_v6.sh", "train_defense.sh"])
@pytest.mark.parametrize("lost", ["nothing", "the claim", "the hold"])
def test_an_evaluation_keeps_the_gpu_with_either_of_its_files(tmp_path, script, lost):
    box = Sandbox(tmp_path)
    if script != "train_v6.sh":
        box.hold.write_text(REQUEST)
    assert box.run(script, "5")[0] == 0
    if lost != "nothing":
        (box.lock if lost == "the claim" else box.hold).unlink()
    left = {p.name: p.read_text() for p in box.work.iterdir()}
    trained = len(box.calls.read_text().splitlines())
    with lock_process(box, "B") as other:
        settle(box, B=other)
        assert not seen_by(box, "B.owner")
    assert {p.name: p.read_text() for p in box.work.iterdir()} == left
    assert len(box.calls.read_text().splitlines()) == trained


@pytest.mark.parametrize("script", LAUNCHERS)
def test_a_hold_that_appears_during_a_wait_is_noticed_before_training(tmp_path, script):
    box = Sandbox(
        tmp_path, [4],
        on_pgrep='[ ! -e "$SEEN" ] || exit 1',
        on_sleep="""
            wc -l < "$CALLS" >> "$SEEN"
            [ "$(wc -l < "$SEEN")" -ge 3 ] && rm "$LOCK.hold" || touch "$LOCK.hold"
        """,
    )  # fmt: skip
    code, output, calls = box.run(script, "5")
    assert code == 4 and len(calls) == 1 and box.seen.read_text().split() == ["0"] * 3
    assert "keeps it for an evaluation" in output


def test_a_hold_made_while_a_run_trains_is_honored_or_left_alone(tmp_path):
    box = Sandbox(tmp_path, on_uv='touch "$LOCK.hold"')
    assert box.run("train_v5.sh", "5")[0] == 0
    assert "\nevaluation: " in box.lock.read_text() and "evaluation: " in box.hold.read_text()
    failed = Sandbox(tmp_path / "failed", [4], on_uv='touch "$LOCK.hold"')
    code, output, _ = failed.run("train_v5.sh", "5")
    assert code == 4 and "lock released" in output and "hold stays" in output
    assert list(failed.work.iterdir()) == [failed.hold]


# One of the real entry points on the GPU lock $GPU, without mlx and numba, stopped where it would
# start to work: its first act is to read its options.
TRAINER = """
import argparse, os, runpy, sys, time
from unittest.mock import MagicMock
for name in ("mlx", "mlx.core", "mlx.optimizers", "mlx.utils", "numba"):
    sys.modules[name] = MagicMock(__path__=[])
sys.path.insert(0, os.environ["TREE"])
try:
    from pwrdrive.learned_driving import gpu_lock
    gpu_lock.GPU = os.environ["GPU"]
except ImportError:
    pass

def work(*_):
    def say(what):
        with open(os.environ["SEEN"], "a") as file:
            file.write(what + "\\n")
    say("start")
    open(os.environ["SEEN"] + ".ready", "w").close()
    until = time.monotonic() + 60
    while "HELD" in os.environ and not os.path.exists(os.environ["SEEN"] + ".go"):
        with open(os.environ["SEEN"]) as file:
            if file.read().count("start") > 1:
                break
        assert time.monotonic() < until
        time.sleep(0.01)
    say("end")
    raise SystemExit(4)

argparse.ArgumentParser.parse_args = work
runpy.run_module(sys.argv.pop(1), run_name="__main__", alter_sys=True)
"""
ENTRY_POINTS = [
    "train", "arena_train", "human_train", "train_2026", "train_v5", "train_v6", "defense_train",
]  # fmt: skip
RUN_TRAINER = '"$REAL_PYTHON" "$TRAINER" "$MODULE" train 2>&1; c=$?'
# Starts the trainer as Python programs start their children, then dies when it is under way.
WRAPPER = """
import os, subprocess, sys, time
child = subprocess.Popen(sys.argv[2:], pass_fds=[int(fd) for fd in sys.argv[1].split()])
while child.poll() is None and not os.path.exists(os.environ["SEEN"] + ".ready"):
    time.sleep(0.01)
if child.returncode is None:
    os.kill(os.getpid(), 9)
sys.exit(child.returncode)
"""


class TrainerBox(Sandbox):
    timeout = 60

    def __init__(self, tmp_path: Path, *rest, module: str = "train_2026", **options):
        super().__init__(tmp_path, *rest, **options)
        (tmp_path / "trainer.py").write_text(TRAINER)
        (tmp_path / "wrapper.py").write_text(WRAPPER)
        self.env |= {
            "TREE": str(REPO_ROOT), "GPU": str(self.gpu), "TRAINER": str(tmp_path / "trainer.py"),
            "WRAPPER": str(tmp_path / "wrapper.py"), "MODULE": f"pwrdrive.learned_driving.{module}",
        }  # fmt: skip

    def by_hand(self, *options: str, **env: str) -> subprocess.Popen:
        return subprocess.Popen(
            [sys.executable, self.env["TRAINER"], self.env["MODULE"], *options],
            env=self.env | env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )  # fmt: skip

    def events(self) -> list[str]:
        return self.seen.read_text().split() if self.seen.exists() else []


BY_HAND = {"PWRDRIVE_GPU_BY_HAND": "1"}


@pytest.mark.parametrize("module", ENTRY_POINTS)
def test_a_trainer_works_only_with_the_gpu_lock(tmp_path, module):
    box = TrainerBox(tmp_path, module=module)
    alone = box.by_hand("train")
    output, _ = alone.communicate(timeout=60)
    assert alone.returncode == NO_LOCK and box.events() == []
    assert "not training: the GPU lock of a launcher did not reach this trainer" in output
    assert "PWRDRIVE_GPU_BY_HAND=1" in output
    asked = box.by_hand("train", **BY_HAND)
    output, _ = asked.communicate(timeout=60)
    assert asked.returncode == 4 and box.events() == ["start", "end"]
    assert "started by hand, holding the GPU lock" in output


@pytest.mark.parametrize("script", LAUNCHERS)
def test_the_trainer_of_a_launcher_has_its_lock(tmp_path, script):
    module = {"train_v4.sh": "train_2026", "train_defense.sh": "defense_train"}
    module = module.get(script, script[:-3])
    assert f"pwrdrive.learned_driving.{module}" in (SCRIPTS / script).read_text()
    box = TrainerBox(tmp_path, module=module, on_uv=RUN_TRAINER)
    code, output, calls = box.run(script, "5")
    assert code == 4 and len(calls) == 1 and box.events() == ["start", "end"], output


@pytest.mark.parametrize("script", LAUNCHERS)
@pytest.mark.parametrize("passed", ["", "9", "7"], ids=["no fd", "no pipe", "no lock"])
def test_a_trainer_that_a_wrapper_cut_off_from_the_lock_does_not_start(tmp_path, script, passed):
    """Else it would outlive the wrapper while the launcher starts a second one."""
    box = TrainerBox(
        tmp_path, on_sleep=":",
        on_uv=f'exec "$REAL_PYTHON" "$WRAPPER" "{passed}" "$REAL_PYTHON" "$TRAINER" "$MODULE" 2>&1',
    )  # fmt: skip
    box.env["HELD"] = "1"
    try:
        code, output, calls = box.run(script, "5")
    finally:
        box.seen.with_suffix(".go").touch()
    assert box.events() == []
    assert code == NO_LOCK and len(calls) == 1 and "not retrying" in output


def test_a_trainer_started_by_hand_refuses_beside_a_launcher(tmp_path):
    box = TrainerBox(tmp_path, on_uv=RUN_TRAINER)
    box.env["HELD"] = "1"
    launcher = box.start("train_v5.sh", "5")
    try:
        until(lambda: seen_by(box, "ready"), launcher)
        for hand in (box.by_hand(), box.by_hand(**BY_HAND)):
            output, _ = hand.communicate(timeout=60)
            assert hand.returncode == NO_LOCK, output
        assert "another process holds the GPU lock" in output
        box.seen.with_suffix(".go").touch()
        assert launcher.communicate(timeout=60) and launcher.returncode == 4
    finally:
        box.seen.with_suffix(".go").touch()
        launcher.kill()
    assert box.events() == ["start", "end"]


def test_a_launcher_waits_for_a_trainer_started_by_hand_and_names_it(tmp_path):
    waited = 'echo >> "$SEEN.slept"; [ "$(wc -l < "$SEEN.slept")" -lt 3 ] || touch "$SEEN.go"'
    box = TrainerBox(tmp_path, on_uv=RUN_TRAINER, on_sleep=f"{waited}; /bin/sleep 0.1")
    hand = box.by_hand(**BY_HAND, HELD="1")
    try:
        until(lambda: seen_by(box, "ready"), hand)
        code, output, _ = box.run("train_v6.sh", "5")
        hand.communicate(timeout=60)
    finally:
        hand.kill()
    assert code == 4 and box.events() == ["start", "end"] * 2
    polls = [line for line in output.splitlines() if "is held by" in line]
    assert len(polls) >= 3 and all(f"pid {hand.pid} (" in line for line in polls[:3])


INHERITED = """
import fcntl, os, sys
from pwrdrive.learned_driving import gpu_lock
gpu_lock.GPU, inherited, holder = sys.argv[1:]
mine, other = os.open(inherited, os.O_RDONLY), os.open(gpu_lock.GPU, os.O_RDONLY)
if holder != "nobody":
    fcntl.flock(mine if holder == "launcher" else other, fcntl.LOCK_EX)
_, done = os.pipe()
os.dup2(done, 7)
os.dup2(mine, 9)
gpu_lock.require()
try:
    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    print("holds it")
"""


@pytest.mark.parametrize(
    ("folder", "holder", "works"),
    [("gpu", "launcher", True), ("gpu", "a stranger", False), ("else", "launcher", False),
     ("gpu", "nobody", True)],
)  # fmt: skip
def test_a_trainer_checks_what_it_inherited(tmp_path, folder, holder, works):
    for name in ("gpu", "else"):
        (tmp_path / name).mkdir()
    done = subprocess.run(
        [sys.executable, "-c", INHERITED, tmp_path / "gpu", tmp_path / folder, holder],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )  # fmt: skip
    assert (done.returncode, done.stdout) == ((0, "holds it\n") if works else (NO_LOCK, "")), done


def test_the_options_of_a_trainer_can_be_read_without_the_lock(tmp_path):
    from pwrdrive.learned_driving import gpu_lock

    code = "from pwrdrive.learned_driving import gpu_lock; gpu_lock.require(); print('went on')"
    for option, status in (("--help", 0), ("-h", 0), ("train", gpu_lock.NO_LOCK_EXIT)):
        done = subprocess.run([sys.executable, "-c", code, option], cwd=REPO_ROOT)
        assert done.returncode == status


def test_the_trainers_and_the_launchers_mean_the_same_lock():
    from pwrdrive.learned_driving import gpu_lock

    lib = (SCRIPTS / "lib.sh").read_text()
    assert f"\ngpu={gpu_lock.GPU}\n" in lib and gpu_lock.NO_LOCK_EXIT == NO_LOCK
    assert NO_LOCK not in (0, 1, 2, mirror.STALE_EXIT, mirror.UNVERIFIED_EXIT, mirror.CONFLICT_EXIT)


HOLDER = """
import fcntl, os, sys, time
fcntl.flock(os.open(sys.argv[1], os.O_RDONLY), fcntl.LOCK_SH)
print("up", flush=True)
time.sleep(60)
"""


def test_a_launcher_names_a_stranger_that_holds_the_kernel_lock_at_each_poll(tmp_path):
    box = Sandbox(
        tmp_path,
        [4],
        on_sleep="""
            echo >> "$SEEN"
            [ "$(wc -l < "$SEEN")" -lt 3 ] || kill "$HOLDER"
            /bin/sleep 0.1
        """,
    )
    stranger = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(box.gpu), "a stranger"],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert stranger.stdout.readline() == "up\n"
        box.env["HOLDER"] = str(stranger.pid)
        code, output, _ = box.run("train_v5.sh", "5")
    finally:
        stranger.kill()
        stranger.wait()
        stranger.stdout.close()
    assert code == 4
    polls = [line for line in output.splitlines() if "kernel lock" in line]
    assert len(polls) >= 3 and all(f"pid {stranger.pid} (" in line for line in polls[:3]), output


REPLACED = """
import os, sys
def replacing(call):
    def tried(path, *rest, **options):
        done = os.environ["SEEN"] + ".replaced"
        if (
            sys.argv[1] == os.environ["DURING"]
            and os.path.basename(path).startswith("GPU_LOCK_DRIVING")
            and not os.path.exists(done)
        ):
            open(done, "w").close()
            if call is not unlink or os.path.lexists(os.environ["LOCK"]):
                unlink(os.environ["LOCK"])
            with open(os.environ["LOCK"], "x") as file:
                file.write("reserved: Alice\\n")
        return call(path, *rest, **options)
    return tried
unlink = os.unlink
os.unlink = replacing(os.unlink)
if os.environ["AT"] == "the rename":
    os.rename = replacing(os.rename)
"""


@pytest.mark.parametrize("script", LAUNCHERS)
@pytest.mark.parametrize("at", ["the rename", "the unlink"])
def test_a_reservation_made_during_the_release_is_not_deleted(tmp_path, script, at):
    box = Sandbox(tmp_path, [4])
    box.env |= {"PRELUDE": REPLACED, "DURING": "release", "AT": at}
    code, output, _ = box.run(script, "5")
    assert code == 4 and seen_by(box, "replaced"), output
    assert box.lock.read_text() == "reserved: Alice\n"
    assert list(box.work.iterdir()) == [box.lock]


def test_a_reservation_is_put_back_after_a_kill_during_the_release(tmp_path):
    box = Sandbox(tmp_path, [4], on_sleep='cat "$LOCK" >> "$SEEN"; rm "$LOCK"')
    box.env |= {"DURING": "release", "AT": "the rename"}
    box.env["PRELUDE"] = (
        REPLACED
        + """
def rename_and_die(*names, rename=os.rename, **folders):
    rename(*names, **folders)
    os.kill(os.getpid(), 9)
os.rename = rename_and_die
"""
    )
    assert box.run("train_v5.sh", "5")[0] == 4 and not box.lock.exists()
    box.env["PRELUDE"] = ""
    box.uv(":")
    assert box.run("train_v5.sh", "5")[0] == 0
    assert box.seen.read_text() == "reserved: Alice\n" and not any(box.work.iterdir())


def waiting_output(box, text: str) -> str:
    """What a launcher says about `text` at the lock."""
    box.lock.write_text(text)
    job = box.start("train_v5.sh", "5")
    try:
        until(box.seen.exists, job)
        job.terminate()
        return job.communicate(timeout=TIMEOUT)[0]
    finally:
        job.kill()


@pytest.mark.parametrize(
    "change", ["none", "another file", "the same file", "the same text", "gone"]
)
def test_the_printed_command_deletes_only_what_it_was_printed_for(tmp_path, change):
    box = Sandbox(tmp_path, on_sleep='touch "$SEEN"; /bin/sleep 0.05')
    old = "bumpers: queue.sh\n"
    output = waiting_output(box, old)
    match change:
        case "another file":
            box.lock.unlink()
            box.lock.write_text("reserved: Alice\n")
        case "the same file":
            box.lock.write_text("reserved: Alice\n")
        case "the same text":
            kept = box.lock.rename(box.work / "elsewhere")
            box.lock.write_text(old)
            kept.unlink()
        case "gone":
            box.lock.unlink()
    before = [p.read_text() for p in box.work.iterdir()]
    done = box.clear(output)
    assert (done.returncode == 0) == (change == "none"), done
    assert [p.read_text() for p in box.work.iterdir()] == ([] if change == "none" else before)


def test_the_printed_command_leaves_a_reservation_made_while_it_runs(tmp_path):
    box = Sandbox(tmp_path, on_sleep='touch "$SEEN"; /bin/sleep 0.05')
    output = waiting_output(box, "bumpers: queue.sh\n")
    box.env |= {"PRELUDE": REPLACED, "DURING": "clear", "AT": "the rename"}
    assert box.clear(output).returncode != 0
    assert box.lock.read_text() == "reserved: Alice\n" and list(box.work.iterdir()) == [box.lock]


LIMITED = """
import os, resource
if not os.path.exists(os.environ["SEEN"] + ".roomy"):
    resource.setrlimit(resource.RLIMIT_FSIZE, (40, resource.getrlimit(resource.RLIMIT_FSIZE)[1]))
"""


@pytest.mark.parametrize("left", [False, True], ids=["free", "left by a killed run"])
def test_a_claim_that_the_disk_takes_only_in_part_does_not_stay_or_start_training(tmp_path, left):
    box = Sandbox(
        tmp_path, [4],
        on_sleep="""
            cat "$LOCK" >> "$SEEN.claims" 2>/dev/null
            wc -l < "$CALLS" >> "$SEEN"
            [ "$(wc -l < "$SEEN")" -lt 3 ] || touch "$SEEN.roomy"
        """,
    )  # fmt: skip
    if left:
        leftover(box)
    box.env["PRELUDE"] = LIMITED
    code, output, calls = box.run("train_v5.sh", "5")
    assert code == 4 and len(calls) == 1 and "only part of the claim" in output
    assert box.seen.read_text().split() == ["0"] * 3
    claims = box.seen.with_suffix(".claims").read_text()
    assert claims == "" and not any(box.work.iterdir())


def test_an_evaluation_that_the_disk_takes_only_in_part_still_keeps_the_gpu(tmp_path):
    box = Sandbox(tmp_path)
    box.env["PRELUDE"] = """
import resource, sys
if sys.argv[1] == "evaluate":
    resource.setrlimit(resource.RLIMIT_FSIZE, (110, resource.getrlimit(resource.RLIMIT_FSIZE)[1]))
"""
    code, output, _ = box.run("train_v6.sh", "5")
    assert code == 1 and "may not be kept" in output and box.lock.stat().st_size == 110
    box.env["PRELUDE"] = ""
    with lock_process(box, "B") as other:
        settle(box, B=other)
        assert not seen_by(box, "B.owner")


def test_a_claim_is_on_the_disk_in_full_before_it_is_at_the_lock(tmp_path):
    box = Sandbox(tmp_path, [4])
    box.env["PRELUDE"] = """
import os
def note(*what):
    with open(os.environ["SEEN"], "a") as file:
        print(*what, file=file)
def noted_fsync(fd, fsync=os.fsync):
    note("fsync", os.fstat(fd).st_ino, os.fstat(fd).st_size)
    fsync(fd)
def noted_link(source, *rest, link=os.link, **folders):
    link(source, *rest, **folders)
    info = os.stat(os.environ["LOCK"])
    note("link", info.st_ino, info.st_size)
os.fsync, os.link = noted_fsync, noted_link
"""
    assert box.run("train_v5.sh", "5")[0] == 4
    synced, linked = (line.split() for line in box.seen.read_text().splitlines())
    assert (synced[0], linked[0]) == ("fsync", "link") and synced[1:] == linked[1:]


def doctor(box) -> tuple[int, str]:
    done = subprocess.run(
        [SHELL, str(box.scripts / "gpu_lock_doctor.sh")], env=box.env, cwd="/", text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=TIMEOUT * 2,
    )  # fmt: skip
    return done.returncode, done.stdout


@pytest.mark.parametrize(
    ("claim", "hold", "then"),
    [
        (None, None, "would start\n"),
        ("launcher: driving: a b.sh pid 1, today\n", None, "would start and replace this leftover"),
        ("launcher: driving: a b.sh pid 1, today\nevaluation: x\n", None, "kept for an evaluation"),
        ("launcher: other: a pid 4, here\nreserved: B\n", None, "is no claim of these scripts"),
        ("reserved: A\n", None, "reserved by hand"),
        ("bumpers: queue.sh\n", REQUEST, "is no claim of these scripts"),
        (None, REQUEST, "would start\n"),
        (None, "", "keeps it for an evaluation"),
    ],
)
def test_the_doctor_tells_what_a_launcher_would_do_and_changes_nothing(tmp_path, claim, hold, then):
    box = Sandbox(tmp_path, [4], on_sleep='touch "$SEEN"; rm -f "$LOCK" "$LOCK.hold"')
    for path, text in ((box.lock, claim), (box.hold, hold)):
        if text is not None:
            path.write_text(text)
    before = {p.name: (p.read_text(), p.stat().st_mtime_ns) for p in box.work.iterdir()}
    _, output = doctor(box)
    assert then in output and f"kernel lock on {box.gpu}: free" in output, output
    assert {p.name: (p.read_text(), p.stat().st_mtime_ns) for p in box.work.iterdir()} == before
    assert "trainers running: none" in output
    assert box.run("train_v5.sh", "5")[0] == 4
    assert box.seen.exists() == ("would start" not in then)


def test_the_doctor_finds_the_holder_the_trainers_and_the_old_checkouts(tmp_path):
    old = old_scripts(tmp_path, "983eb53")
    box = Sandbox(tmp_path, on_pgrep="echo $PPID")
    repo = box.scripts.parents[1]

    def git(*command: str) -> None:
        name = ("-c", "user.name=t", "-c", "user.email=t@t")
        subprocess.run(["git", *name, *command], cwd=repo, check=True, capture_output=True)

    def commit(branch: str) -> None:
        git("checkout", "-q", "-B", branch)
        git("add", "-A")
        git("commit", "-q", "-m", branch)

    git("init", "-q")
    checked = repo / "pwrdrive" / "learned_driving" / "gpu_lock.py"
    commit("unchecked")
    checked.parent.mkdir(parents=True)
    checked.write_text("GPU = 1\n")
    commit("new")
    assert doctor(box)[0] == 0
    git("worktree", "add", "-q", "-b", "older", str(tmp_path / "older checkout"))
    shutil.copytree(old, tmp_path / "older checkout/scripts/learned_driving", dirs_exist_ok=True)
    git("branch", "bumpers", "unchecked")
    git("worktree", "add", "-q", str(tmp_path / "bumpers"), "bumpers")
    (tmp_path / "bumpers/bumper_vision/train").mkdir(parents=True)
    (tmp_path / "bumpers/bumper_vision/train/queue.sh").write_text("#!/bin/sh\n")
    with lock_process(box, "A") as owner:
        wait_for_marker(box, "A.owner")
        code, output = doctor(box)
    assert code == 1
    assert re.search(rf"kernel lock on {box.gpu}: held by .*pid {owner.pid} \(", output)
    assert re.search(r"trainers running:\n    pid \d+ .*gpu_lock_doctor", output)
    checkouts, branches = output.split("checkouts and worktrees")[1].split("local branches")
    names = "train_defense.sh train_v4.sh train_v5.sh train_v6.sh"
    found = {
        re.match(r"/.*?([^/]*) \(", part)[1]: part for part in re.split(r"\n(?=/)", checkouts)[1:]
    }
    launchers = f"scripts/learned_driving: {names}"
    assert f"kernel lock, checked by its trainers: {launchers}" in found["repo"]
    assert f"NO KERNEL LOCK: {launchers}" in found["older checkout"]
    assert "NO KERNEL LOCK: bumper_vision/train/queue.sh" in found["bumpers"]
    assert f"kernel lock, but its trainers do not check it: {launchers}" in found["bumpers"]
    assert re.findall(r"^(\w+)$", branches, re.M) == ["bumpers", "new", "older", "unchecked"]
