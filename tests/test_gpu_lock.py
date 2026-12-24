"""The GPU lock (`gpu_lock`) and the guard of the trainers, with stand-in trainers on private lock
directories. Nothing here may open the real ones or start work on the GPU."""

from __future__ import annotations

import ast
import contextlib
import errno
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from pwrdrive.learned_driving import gpu_lock
from pwrdrive.learned_driving.field import REPO_ROOT

MODULE = Path(gpu_lock.__file__)
LIB = REPO_ROOT / "scripts" / "learned_driving" / "lib.sh"
PY = [sys.executable, "-S", "-B"]
MARK, STALE = "PWRDRIVE_GPU_TURN", {"PWRDRIVE_GPU_TURN": "777"}
SHELLS = ["/bin/sh", "/bin/dash"]
TRAINERS = [
    "train", "arena_train", "human_train", "defense_train", "train_2026", "train_v5", "train_v6",
]  # fmt: skip
GUARD = 'if __name__ == "__main__":\n    {}\n\n    gpu_lock.require()\n'
LONG = 120
SETUP = (
    "They are made once with: sudo install -d -o root -g wheel -m 0755 /Library/PWRDrive"
    " /Library/PWRDrive/gpu-turn /Library/PWRDrive/gpu-job"
)
macos = pytest.mark.skipif(sys.platform != "darwin", reason="lsof tells holders on macOS only")

LOOK = """
import fcntl, json, os, sys
from gpu_lock import DIRS, MARK

def exclusive(name):
    fd = os.open(f"{DIRS}/{name}", os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False

def on_25():
    try:
        there = os.path.samestat(os.fstat(25), os.stat(f"{DIRS}/gpu-turn"))
    except OSError:
        return "nothing"
    return ("turn" if there else "other") + ("+" if os.get_inheritable(25) else "-")
"""
# Holds until the file HOW exists, or for HOW seconds. The marker knows nothing of the locks.
JOB = (
    GUARD.format("import gpu_lock")
    + """
import os, subprocess, sys, time
from look import exclusive, on_25

name, how, *more = sys.argv[1:]
here = os.path.dirname(os.path.abspath(__file__))

def say(event, pid=os.getpid()):
    fd = os.open(here + "/log", os.O_WRONLY | os.O_APPEND | os.O_CREAT)
    os.write(fd, f"{event} {name} {pid} {time.monotonic():.6f} {on_25()}\\n".encode())
    os.close(fd)

def ended(pid):
    stat = subprocess.run(["/bin/ps", "-o", "stat=", "-p", pid], capture_output=True, text=True)
    return not stat.stdout.strip() or bool({"Z", "E"} & set(stat.stdout))

marker, mine = here + "/busy", f"{here}/busy.{os.getpid()}"
with open(mine, "w") as file:
    file.write(str(os.getpid()))
while True:
    try:
        os.link(mine, marker)
        break
    except FileExistsError:
        try:
            other = open(marker).read()
        except FileNotFoundError:
            continue
        if not ended(other):
            say("OVERLAP")
            break
        os.unlink(marker)
if not (exclusive("gpu-turn") and exclusive("gpu-job")):
    say("UNLOCKED")
say("start")
if "child" in more:
    child = subprocess.Popen(["/bin/sleep", "300"], close_fds=False)
    say("child", child.pid)
if "fork" in more and os.fork() == 0:
    name, how = "forked", here + "/forked"
until = time.monotonic() + 100
while time.monotonic() < until and not os.path.exists(how):
    if how[0] != "/" and time.monotonic() > until - 100 + float(how):
        break
    time.sleep(0.005)
say("end")
if name != "forked" and open(marker).read() == str(os.getpid()):
    os.unlink(marker)
os._exit("crash" in more and "--resume" not in more)
"""
)
PROBE = """
import json, look, gpu_lock
why = gpu_lock.acquire()
print(json.dumps([why, look.on_25(), look.exclusive("gpu-turn"), look.exclusive("gpu-job")]))
"""
SHOW = """
import json, os, look
mark = os.environ.get(look.MARK)
print(json.dumps([look.on_25(), look.exclusive("gpu-turn"), mark, os.getpid()]))
"""
# Arranges descriptors, limits and signals as a caller might leave them, then becomes the command.
ARRANGE = """
import fcntl, os, resource, signal, sys
at = sys.argv.index("--")
for spec in sys.argv[1:at]:
    kind, _, value = spec.partition("=")
    if kind in ("open", "locked"):
        fd = os.open(value, os.O_RDONLY)
        if kind == "locked":
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if fd != 25:
            os.dup2(fd, 25)
            os.close(fd)
        os.set_inheritable(25, True)
    elif kind == "fill":
        while (fd := os.open("/dev/null", os.O_RDONLY)) < 25:
            os.set_inheritable(fd, True)
        os.close(fd)
    elif kind == "files":
        resource.setrlimit(resource.RLIMIT_NOFILE, (int(value), int(value)))
    elif kind == "ignore":
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    else:
        sys.exit("bad spec " + spec)
os.execvp(sys.argv[at + 1], sys.argv[at + 1:])
"""
HOLDER = """
import fcntl, os, sys, time
fcntl.flock(os.open(sys.argv[1], os.O_RDONLY), fcntl.LOCK_EX | fcntl.LOCK_NB)
print("up", flush=True)
time.sleep(300)
"""
# Asks the kernel, and nothing of the module or of the stand-ins, which processes have a flock on
# the directory. They are asked in turn, so two overlap only if an earlier one still has it after.
# A holder's child is the same job: between fork and exec it shares every descriptor.
OBSERVER = """
import ctypes, json, os, struct, sys, time
folder, stop = sys.argv[1:]
proc = ctypes.CDLL("/usr/lib/libproc.dylib")
there, buffer = os.stat(folder), ctypes.create_string_buffer(1 << 20)

def read(ask, *args):
    return max(0, ask(*args, buffer, len(buffer)))

def has_it(pid):
    size = read(proc.proc_pidinfo, pid, 1, ctypes.c_uint64(0))  # PROC_PIDLISTFDS
    for fd, kind in list(struct.iter_unpack("iI", buffer.raw[:size])):
        if kind == 1 and read(proc.proc_pidfdinfo, pid, fd, 1) >= 40:  # vnodes
            flags, device, inode = struct.unpack_from("I20xI4xQ", buffer)  # vnode_fdinfo
            if flags & 0x4000 and (device, inode) == (there.st_dev, there.st_ino):  # FHASLOCK
                return True
    return False

def parent(pid):
    size = read(proc.proc_pidinfo, pid, 3, ctypes.c_uint64(0))  # PROC_PIDTBSDINFO
    return struct.unpack_from("16xI", buffer)[0] if size >= 20 else pid

def mine():
    size = read(proc.proc_listpids, 4, os.getuid())  # PROC_UID_ONLY
    return set(struct.unpack(f"{size // 4}i", buffer.raw[:size]))

bystanders = {pid for pid in mine() if not has_it(pid)}
print("up", flush=True)
sweeps, seen, overlaps = 0, set(), []
while not os.path.exists(stop):
    time.sleep(0.001)
    pids = mine()
    bystanders &= pids
    now = {pid: parent(pid) for pid in pids - bystanders if has_it(pid)}
    now = [pid for pid in now if now[pid] not in now]
    if any(has_it(pid) for pid in now[:-1]):
        overlaps.append(now)
    seen.update(now)
    sweeps += 1
print(json.dumps([sweeps, sorted(seen), overlaps]))
"""
# Records every open and every change of a file from the moment the module is loaded.
WATCHED = """
import os, sys
import gpu_lock
def hook(event, args):
    if event in ("open", "subprocess.Popen") or event.startswith(("os.", "shutil.")):
        if event not in ("os.exec", "os.putenv", "os.listdir"):
            flags = args[2] if event == "open" else 0
            os.write(2, f"{event} {args[0]} {flags & (os.O_ACCMODE | os.O_CREAT)}\\n".encode())
sys.addaudithook(hook)
gpu_lock.require() if sys.argv[1] == "require" else sys.exit(gpu_lock.main(sys.argv[1:]))
"""


def until(true, timeout: float = LONG):
    end = time.monotonic() + timeout
    while not (found := true()):
        assert time.monotonic() < end, "timed out"
        time.sleep(0.005)
    return found


class Child:
    """A process in its own group. Its output goes to files, so nobody waits for its descendants."""

    def __init__(self, command, env: dict, base: Path, **options):
        self.files = [base.with_suffix(".out"), base.with_suffix(".err")]
        before = signal.signal(signal.SIGINT, signal.default_int_handler)
        try:
            with self.files[0].open("wb") as out, self.files[1].open("wb") as err:
                options = {"stdin": subprocess.DEVNULL, "stdout": out, "stderr": err} | options
                self.process = subprocess.Popen(
                    command, env=env, close_fds=True, start_new_session=True, **options
                )
        finally:
            signal.signal(signal.SIGINT, before)
        self.pid, self.leaves = self.process.pid, True

    out = property(lambda self: self.files[0].read_text(errors="replace"))
    err = property(lambda self: self.files[1].read_text(errors="replace"))

    def running(self) -> bool:
        if self.process.poll() is not None and self.leaves:
            try:
                os.killpg(self.pid, 0)
            except OSError:
                self.leaves = False
        return self.process.returncode is None

    def wait(self) -> int:
        until(lambda: not self.running())
        assert "Traceback" not in self.err, self.err
        return self.process.returncode

    def kill(self) -> None:
        if self.running() or self.leaves:
            with contextlib.suppress(OSError):
                os.killpg(self.pid, signal.SIGKILL)
        self.process.wait()


class Box:
    """Private lock directories, a copy of the module that points at them, and stand-ins."""

    def __init__(self, path: Path, owner: int | None = None, poll: float = 0.05):
        self.path, self.children = path, []
        self.top, self.dirs = path / "top", path / "top" / "locks"
        self.turn, self.job_dir = self.dirs / "gpu-turn", self.dirs / "gpu-job"
        for folder in (self.top, self.dirs, self.turn, self.job_dir):
            folder.mkdir(parents=True)
            folder.chmod(0o755)
        self.bin = path / "bin"
        self.bin.mkdir()
        text = MODULE.read_text()
        for name, real, value in (
            ("DIRS", '"/Library/PWRDrive"', f'"{self.dirs}"'),
            ("OWNER", "0", os.getuid() if owner is None else owner),
            ("POLL", "5.0", poll),
        ):
            line = f"\n{name} = {real}\n"
            assert text.count(line) == 1, line
            text = text.replace(line, f"\n{name} = {value}\n")
        self.module = self.bin / "gpu_lock.py"
        self.module.write_text(text)
        for name, code in (
            ("look", LOOK), ("job", JOB), ("probe", PROBE), ("show", SHOW), ("arrange", ARRANGE),
            ("holder", HOLDER), ("watched", WATCHED), ("observer", OBSERVER),
        ):  # fmt: skip
            (self.bin / f"{name}.py").write_text(code)
        self.log = self.bin / "log"
        self.log.touch()
        self.env = {
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(path), "TMPDIR": str(path),
            "PYTEST_CURRENT_TEST": "a stand-in", "RETRY_WAIT": "0", "LIB": str(LIB),
            "JOB": shell(self.py("job")), "LOCK": shell(self.lock()),
        }  # fmt: skip

    def py(self, name: str, *args) -> list[str]:
        return [*PY, str(self.bin / f"{name}.py"), *map(str, args)]

    def lock(self, *args) -> list[str]:
        return [sys.executable, "-I", "-S", str(self.module), *map(str, args)]

    def start(self, command: list, pre=(), env=None, **options) -> Child:
        if pre:
            command = self.py("arrange", *pre, "--", *command)
        base = self.path / f"child{len(self.children)}"
        child = Child(command, self.env | (env or {}), base, **options)
        self.children.append(child)
        return child

    def code(self, command: list, **options) -> int:
        return self.start(command, **options).wait()

    def python(self, code: str, *args, **options) -> Child:
        return self.start([*PY, "-c", "import sys\n" + code, *map(str, args)],
                          cwd=self.bin, **options)  # fmt: skip

    def job(self, name: str, how="0", *more, **options) -> Child:
        return self.start(self.py("job", name, how, *more), **options)

    def run(self, script: str, shell: str = "/bin/sh", **options) -> Child:
        return self.start(self.lock("run", shell, "-c", script), **options)

    def outsider(self) -> int:
        return self.job("outsider").wait()

    def hold(self, name: str = "gpu-turn") -> Child:
        holder = self.start(self.py("holder", self.dirs / name))
        until(lambda: holder.out or not holder.running())
        assert holder.out == "up\n", holder.err
        return holder

    def events(self, kind: str = "", name: str = "") -> list[list[str]]:
        rows = [line.split() for line in self.log.read_text().splitlines()]
        return [r for r in rows if kind in ("", r[0]) and name in ("", r[1])]

    def order(self) -> list[str]:
        return [f"{r[0]} {r[1]}" for r in self.events()]

    def started(self, name: str) -> list[str]:
        return until(lambda: self.events("start", name))[0]

    def tree(self) -> list[Path]:
        return sorted(self.top.rglob("*"))


def shell(command: list[str]) -> str:
    return " ".join(f"'{part}'" for part in command)


@pytest.fixture(autouse=True)
def private(tmp_path, monkeypatch):
    for folder in ("mine", "mine/locks", "mine/locks/gpu-turn", "mine/locks/gpu-job"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder).chmod(0o755)
    monkeypatch.setattr(gpu_lock, "DIRS", str(tmp_path / "mine" / "locks"))
    monkeypatch.setattr(gpu_lock, "OWNER", os.getuid())
    monkeypatch.delenv(MARK, raising=False)
    yield
    for fd in gpu_lock._held:
        os.close(fd)
    gpu_lock._held.clear()


@pytest.fixture
def new_box(tmp_path):
    boxes = []

    def new(**options) -> Box:
        boxes.append(Box(tmp_path / f"box {len(boxes)}", **options))
        return boxes[-1]

    yield new
    for box in boxes:
        for child in box.children:
            child.kill()
        if box.turn.is_dir():
            box.turn.chmod(0o755)
    for box in boxes:
        assert not box.events("OVERLAP") and not box.events("UNLOCKED"), box.order()


@pytest.fixture
def box(new_box):
    return new_box()


def race(box: Box, start, codes, rounds: int = 50) -> None:
    """Two jobs meet at a gate, then ask at once. The one admitted stays until the other ended."""
    (box.bin / "gated.py").write_text(
        "import os, runpy, sys, time\n"
        "gate = sys.argv.pop(1)\n"
        "open(f'{gate}.{os.getpid()}', 'w').close()\n"
        "folder, name = os.path.split(gate)\n"
        "end = time.monotonic() + 100\n"
        "while sum(f.startswith(name + '.') for f in os.listdir(folder)) < 2:\n"
        "    assert time.monotonic() < end\n"
        "runpy.run_path(os.path.dirname(os.path.abspath(__file__)) + '/job.py', None, '__main__')\n"
    )
    gates = box.path / "gates"
    gates.mkdir()
    for n in range(rounds):
        go = box.path / f"go{n}"
        pair = [box.py("gated", gates / f"g{n}", f"r{n}{who}", go) for who in "ab"]
        running = start(pair)
        until(lambda running=running: codes(running) or box.events("OVERLAP"))
        first = codes(running)
        go.touch()
        for child in running:
            child.wait()
        assert first == [6] and sorted(codes(running)) == [0, 6], box.order()[-4:]
        assert len([r for r in box.events("start") if r[1][:-1] == f"r{n}"]) == 1


def test_two_jobs_by_hand_at_once(box):
    race(
        box,
        lambda pair: [box.start(command) for command in pair],
        lambda running: [c.process.returncode for c in running if not c.running()],
    )


def test_two_jobs_of_one_sequence_at_once(box):
    def start(pair):
        both = "".join(f"( {shell(command)}; echo $? ) & " for command in pair)
        return [box.run(both + "wait")]

    race(box, start, lambda running: [int(c) for c in running[0].out.split()])


WRAPPER = """
import os, subprocess, sys, time
here = os.path.dirname(os.path.abspath(__file__))
if sys.argv.pop(1) == "another":
    os.dup2(os.pipe()[1], 7)
command = [sys.executable, "-S", "-B", here + "/job.py", *sys.argv[1:]]
child = subprocess.Popen(command, pass_fds=(7, 25))
if "--resume" not in sys.argv:
    while "start" not in open(here + "/log").read():
        time.sleep(0.01)
    os.kill(os.getpid(), 9)
sys.exit(child.wait())
"""


@pytest.mark.parametrize("sh", SHELLS)
@pytest.mark.parametrize("pipe", ["another", "the same"])
def test_a_retry_while_the_job_of_a_dead_wrapper_lives(box, sh, pipe):
    """Review 4's N1. With the launcher's own pipe on 7 the retry waits for the first job."""
    (box.bin / "wrapper.py").write_text(WRAPPER)
    go = box.path / "go"
    trainer = shell(box.py("wrapper", pipe, "job", go))
    sequence = box.run(f'. "$LIB"; train_with_retries {trainer}', sh)
    box.started("job")
    if pipe == "another":
        assert sequence.wait() == 6
        assert box.order() == ["start job"] and "not retrying" in sequence.out
    go.touch()
    if pipe == "the same":
        assert sequence.wait() == 0
        assert box.order() == ["start job", "end job"] * 2
    until(lambda: box.outsider() == 0)


def test_the_forked_child_of_a_job_still_is_the_job(box):
    assert box.job("job", "0", "fork").wait() == 0
    assert box.outsider() == 6
    (box.bin / "forked").touch()
    until(lambda: box.outsider() == 0)


def test_threads_that_ask_at_once(box):
    code = """
import os, threading, gpu_lock, look
sys.setswitchinterval(1e-6)
others = {"another thread of this process is asking for the GPU lock",
          "another thread of this process has the GPU lock"}
for n in range(500):
    gate, said = threading.Barrier(4), []
    def ask():
        gate.wait()
        said.append((gpu_lock.acquire(), gpu_lock.acquire()))
    threads = [threading.Thread(target=ask) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    held = [look.exclusive("gpu-turn"), look.exclusive("gpu-job")]
    admitted = [each for each in said if each[0] is None]
    refused = {why for each in said if each[0] for why in each}
    if admitted != [(None, None)] or len(said) != 4 or held != [True, True]:
        sys.exit(f"round {n}: {said} {held}")
    if not refused <= others or gpu_lock.acquire() not in others:
        sys.exit(f"round {n}: {said}, or a fifth thread was admitted")
    [os.close(fd) for fd in gpu_lock._held]
    gpu_lock._held.clear()
"""
    threads = box.python(code, pre=["fill"])
    assert threads.wait() == 0, threads.err


def test_a_thread_does_not_wait_for_another_that_is_asking():
    said = []
    late = threading.Thread(target=lambda: said.append(gpu_lock.acquire()), daemon=True)
    with gpu_lock._one_at_a_time:
        late.start()
        late.join(20)
        assert said == ["another thread of this process is asking for the GPU lock"]


@pytest.mark.parametrize("sh", SHELLS)
def test_a_sequence_keeps_its_turn_between_its_jobs(box, sh):
    train, pick = shell(box.py("job", "train", "0.3", "crash")), shell(box.py("job", "pick", "0.3"))
    sequence = box.run(
        f'. "$LIB"; train_with_retries {train} && sleep 1 && {pick}', sh, env={"RETRY_WAIT": "1"}
    )
    box.started("train")
    outsider = box.python(
        "import gpu_lock, time\n"
        "tries = 0\n"
        "while gpu_lock.acquire():\n"
        "    tries += 1\n"
        "    time.sleep(0.005)\n"
        "print(tries, time.monotonic())"
    )
    assert sequence.wait() == 0 and outsider.wait() == 0
    assert box.order() == ["start train", "end train"] * 2 + ["start pick", "end pick"]
    tries, admitted = map(float, outsider.out.split())
    assert admitted > float(box.events("end", "pick")[0][3]) and tries > 20


STATES = {
    "nothing": None, "other": "open=/dev/null", "unlocked": "open={}", "locked": "locked={}",
    "elsewhere": "open={}",
}  # fmt: skip
CELLS = [
    pytest.param(state, elsewhere, mark, id=f"{state}-{elsewhere}-{'mark' if mark else 'no mark'}")
    for state in STATES
    for elsewhere in (("free", "held") if state in ("nothing", "other") else ("",))
    for mark in (None, STALE)
]


@pytest.mark.parametrize(("state", "elsewhere", "mark"), CELLS)
@pytest.mark.parametrize("program", ["acquire", "run", "held"])
def test_every_state_of_descriptor_25_and_the_mark(box, program, state, elsewhere, mark):
    """The table of the design: what a trainer, `run` and `held` do in each of its 14 cells."""
    pre = [STATES[state].format(box.turn)] if STATES[state] else []
    holder = box.hold() if "held" in elsewhere or state == "elsewhere" else None
    sequence = state in ("unlocked", "locked")
    if program == "held":
        assert box.code(box.lock("held"), pre=pre, env=mark) == (0 if sequence else 6)
        return
    outside = state in ("nothing", "other")
    refused = not sequence and bool(mark or holder)
    if program == "acquire":
        child = box.start(box.py("probe"), pre=pre, env=mark)
        assert child.wait() == 0
        why, on_25, turn, job = json.loads(child.out)
        if refused:
            lost = gpu_lock.LOST if mark else gpu_lock.ELSEWHERE
            assert why == (lost if outside else gpu_lock.NOT_OURS) and not job
        else:
            assert [why, turn, job] == [None, True, True]
        assert on_25 == ({"nothing": "nothing", "other": "other+"} | dict.fromkeys(
            ("unlocked", "locked"), "turn-") | {"elsewhere": "turn+"})[state]  # fmt: skip
        return
    child = box.start(box.lock("run", *box.py("show")), pre=pre, env=mark)
    if waits := outside and refused and not mark:
        until(lambda: "waiting for the GPU" in child.err)
        time.sleep(0.3)
        assert child.running()
        holder.kill()
    if refused and not waits:
        assert child.wait() == 6 and child.out == "" and "waiting" not in child.err
    else:
        assert child.wait() == 0 and ("waiting" in child.err) == waits
        kept = "777" if sequence and mark else str(child.pid)
        assert json.loads(child.out) == ["turn+", True, kept, child.pid]


def test_an_empty_mark_is_no_mark(box):
    assert box.job("job", env={MARK: ""}).wait() == 0
    child = box.start(box.lock("run", *box.py("show")), env={MARK: ""})
    assert child.wait() == 0 and json.loads(child.out)[2] == str(child.pid)


@pytest.mark.parametrize("inner", ["job", "held"])
def test_the_turn_taken_through_25_belongs_to_all_that_share_it(box, inner):
    command = shell(box.py("job", "job", 0) if inner == "job" else box.lock("held"))
    script = f"{command}; echo $?; until [ -e go ]; do sleep 0.05; done"
    holder = box.start(["/bin/sh", "-c", script], pre=[f"open={box.turn}"], cwd=box.path)
    until(lambda: holder.out)
    assert holder.out == "0\n" and box.outsider() == 6
    (box.path / "go").touch()
    assert holder.wait() == 0 and box.outsider() == 0


@pytest.mark.parametrize("sh", [*SHELLS, "/bin/bash", "/bin/zsh"])
def test_a_script_may_reuse_descriptors_3_to_9(box, sh):
    if not os.path.exists(sh):
        pytest.skip(f"no {sh}")
    reuse = "; ".join(f"exec {fd}>/dev/null" for fd in range(3, 10))
    jobs = [shell(box.py("job", name, 0)) for name in ("one", "two")]
    assert box.run(f"{jobs[0]}; {reuse}; {jobs[1]}", sh).wait() == 0
    assert [r[4] for r in box.events("start")] == ["turn-", "turn-"]


CALL = "import subprocess; sys.exit(subprocess.call(sys.argv[1:]{}))"


def test_a_sequence_inside_a_sequence(box):
    inner = box.lock("run", *box.py("job", "job", 0))
    assert box.code(box.lock("run", *inner)) == 0
    passing = [*PY, "-c", "import sys; " + CALL.format(", pass_fds=(25,)")]
    assert box.code(box.lock("run", *passing, *inner)) == 0
    assert [r[4] for r in box.events("start")] == ["turn-", "turn-"]


@pytest.mark.parametrize("what", ["job", "run"])
def test_a_wrapper_that_drops_the_descriptor(box, what):
    command = box.py("job", "job", 0) if what == "job" else box.lock("run", "/usr/bin/true")
    dropping = [*PY, "-c", "import sys; " + CALL.format("")]
    child = box.start(box.lock("run", *dropping, *command))
    assert child.wait() == 6 and not box.events("start") and "waiting" not in child.err
    assert all(cure in child.err for cure in (f"unset {MARK}", "pass_fds=(25,)", "tmux"))


@macos
def test_the_turn_passes_through_the_real_wrappers(box):
    uv = shutil.which("uv")
    if not uv:
        pytest.skip("no uv")
    chain = ["/usr/bin/nohup", "/usr/bin/nice", "-n", "15", "/usr/bin/caffeinate", "-i", uv]
    chain += ["run", "--no-config", "--no-project", "--offline", "--python", sys.executable]
    chain += ["python", *box.py("job", "job", 0)[1:]]
    child = box.start(box.lock("run", *chain), cwd=box.path)
    assert child.wait() == 0, child.err
    assert [r[4] for r in box.events("start")] == ["turn-"]


STATUSES = {
    "no arguments": ([], 2), "no command": (["run"], 2), "held x": (["held", "x"], 2),
    "status x": (["status", "x"], 2), "no file": (["guarded"], 2), "unknown": (["frobnicate"], 2),
    "missing": (["run", "/no/such/program"], 127), "not on PATH": (["run", "no-such-program"], 127),
    "below a file": (["run", f"{__file__}/x"], 127), "not executable": (["run", __file__], 126),
    "its own": (["run", "/bin/sh", "-c", "exit 3"], 3), "files": (["run", "/usr/bin/true"], 6),
    "no job folder": (["run", "/usr/bin/true"], 6),
}  # fmt: skip


@pytest.mark.parametrize("reader", ["there", "gone"])
@pytest.mark.parametrize("case", STATUSES)
def test_exit_statuses(box, case, reader):
    arguments, status = STATUSES[case]
    options = {"pre": ["files=20"]} if case == "files" else {}
    if case == "no job folder":
        box.hold()
        box.job_dir.rmdir()
    if reader == "gone":
        read, options["stderr"] = os.pipe()
        os.close(read)
    child = box.start(box.lock(*arguments), **options)
    if reader == "gone":
        os.close(options["stderr"])
    assert child.wait() == status and child.out == ""
    if reader == "there":
        said = {2: "usage:", 127: "not found", 126: "denied", 3: "", 6: "no GPU work: "}[status]
        assert said in child.err and "waiting" not in child.err
        assert ("descriptor 25" in child.err) == (case == "files")
    if case != "no job folder":
        assert box.outsider() == 0


def test_an_open_that_lands_on_25(box):
    child = box.start(box.lock("run", *box.py("show")), pre=["fill"])
    assert child.wait() == 0
    assert json.loads(child.out) == ["turn+", True, str(child.pid), child.pid]
    go = box.path / "go"
    job = box.job("job", go, pre=["fill"])
    assert box.started("job")[4] == "turn-" and box.outsider() == 6
    go.touch()
    assert job.wait() == 0 and box.outsider() == 0


@pytest.mark.parametrize("sent", [signal.SIGINT, signal.SIGTERM, signal.SIGKILL])
def test_a_signal_ends_a_waiting_run(box, sent):
    holder, child = box.hold(), box.start(box.lock("run", "/usr/bin/true"))
    until(lambda: "waiting for the GPU" in child.err)
    os.kill(child.pid, sent)
    assert child.wait() == -sent
    holder.kill()
    assert box.outsider() == 0


def test_a_waiting_run_whose_caller_ignores_sigint_or_whose_reader_is_gone(box):
    holder = box.hold()
    survives = 'kill -{} $$; echo "alive"'
    ignoring = box.start(
        box.lock("run", "/bin/sh", "-c", survives.format("INT")), pre=["ignore"]
    )  # fmt: skip
    read, write = os.pipe()
    unread = box.start(box.lock("run", "/usr/bin/true"), stderr=write)
    os.close(write)
    os.read(read, 1)
    os.close(read)
    until(lambda: "waiting for the GPU" in ignoring.err)
    os.kill(ignoring.pid, signal.SIGINT)
    time.sleep(1)
    assert ignoring.running() and unread.running()
    holder.kill()
    assert ignoring.wait() == 0 and ignoring.out == "alive\n"
    assert unread.wait() == 0


@pytest.mark.parametrize("sent", ["PIPE", "XFSZ"])
def test_the_command_does_not_inherit_the_signals_that_python_ignores(box, sent):
    child = box.run(f"kill -{sent} $$; echo alive")
    assert child.wait() == -getattr(signal, f"SIG{sent}") and child.out == ""


@pytest.mark.parametrize("sh", SHELLS)
@pytest.mark.parametrize("sent", [signal.SIGTERM, signal.SIGKILL])
def test_a_killed_sequence_leaves_nothing_to_clean_up(box, sh, sent):
    before, go = box.tree(), box.path / "go"
    jobs = [shell(box.py("job", *args)) for args in (("one", go), ("two", 0), ("three", go))]
    sequence = box.run("; ".join([*jobs, "true"]), sh)
    os.kill(int(box.started("one")[2]), sent)
    third = int(box.started("three")[2])
    assert box.events("end", "two") and box.outsider() == 6
    os.kill(sequence.pid, sent)
    assert sequence.wait() == -sent and box.outsider() == 6
    os.kill(third, sent)
    until(lambda: not sequence.running() and not sequence.leaves)
    assert box.outsider() == 0 and box.tree() == before

    gap = box.run(f"{jobs[1]}; /bin/sleep 300; true", sh)
    until(lambda: len(box.events("end", "two")) == 2)
    time.sleep(0.3)
    os.kill(gap.pid, sent)
    assert gap.wait() == -sent and gap.leaves and box.outsider() == 6
    gap.kill()
    until(lambda: box.outsider() == 0)


HOSTILE = {
    f"PWRDRIVE_{name}": value
    for name, value in {
        "DIRS": "/tmp", "OWNER": "1", "POLL": "x", "GPU": "/tmp", "GPU_BY_HAND": "1",
        "GPU_LOCK": "GPU_LOCK_DRIVING", "GPU_DIRS": "/tmp", "NO_LOCK_EXIT": "0",
    }.items()
} | {"GPU": "/tmp", "DIRS": "/tmp", "LOCK": "GPU_LOCK_DRIVING"}  # fmt: skip


@pytest.mark.parametrize("env", [{}, HOSTILE], ids=["plain", "hostile"])
def test_only_the_lock_directories_are_opened_and_nothing_is_made(box, env):
    """No claim file, no variable and nothing on another disk has a say."""
    if env:
        for folder in (box.top, box.dirs, box.turn, box.bin):
            (folder / "GPU_LOCK_DRIVING").write_text("reserved: Alice\n")
            (folder / "GPU_LOCK_DRIVING.hold").write_text("evaluation: 1\n")
    before = box.tree()

    def opens(name):
        return [f"open {part} 0" for part in (box.top, "locks", name)]

    turn, job = opens("gpu-turn"), opens("gpu-job")
    for arguments, pre, wanted in (
        (["require"], [], turn + job),
        (["require"], [f"locked={box.turn}"], turn + job),
        (["run", "/usr/bin/true"], [], job + turn),
        (["held"], [f"locked={box.turn}"], turn),
    ):
        child = box.start(box.py("watched", *arguments), pre=pre, env=env, cwd=box.bin)
        assert child.wait() == 0 and child.err.splitlines() == wanted
    holder = box.hold()
    assert box.job("job", env=env).wait() == 6
    holder.kill()
    assert box.job("job", env=env).wait() == 0 and box.tree() == before


def test_the_module_reads_two_variables_only():
    source = MODULE.read_text()
    read = re.findall(r"environ(?:\.get\(|\[)([^])]+)", source)
    assert sorted(set(read)) == ['"PYTEST_CURRENT_TEST"', "MARK"]
    assert source.count("environ") == len(read) and "getenv" not in source
    assert "LOCK_UN" not in source and gpu_lock.MARK == MARK and gpu_lock.TURN_FD == 25
    assert '\nDIRS = "/Library/PWRDrive"\nOWNER = 0\nPOLL = 5.0\n' in source


def as_link(folder: Path) -> None:
    folder.rename(real := folder.with_name(folder.name + ".real"))
    folder.symlink_to(real)


def as_file(folder: Path) -> None:
    folder.rmdir()
    folder.touch()


LEVELS = ["top", "dirs", "turn", "job_dir"]
BROKEN = {
    "turn missing": lambda b: b.turn.rmdir(), "job_dir missing": lambda b: b.job_dir.rmdir(),
    "dirs missing": lambda b: shutil.rmtree(b.dirs), "turn unreadable": lambda b: b.turn.chmod(0),
    "turn a file": lambda b: as_file(b.turn), "job_dir a file": lambda b: as_file(b.job_dir),
} | {
    f"{level} a link": lambda b, level=level: as_link(getattr(b, level)) for level in LEVELS
} | {
    f"{level} {mode:o}": lambda b, level=level, mode=mode: getattr(b, level).chmod(mode)
    for level in LEVELS for mode in (0o775, 0o757)
}  # fmt: skip


def assert_refused(box: Box, reason: str, job_only: bool = False, pre=()) -> None:
    before = box.tree()
    children = []
    for command in (box.py("job", "job"), *map(box.lock, ("run", "held", "status"))):
        command += ["/usr/bin/true"] * (command[-1] == "run")
        children.append(box.start(command, pre=pre))
        assert children[-1].wait() == (0 if command[-1] == "status" else 6)
    job, run, held, status = children
    said = [job.err, run.err, status.out] + ([] if job_only else [held.err])
    assert all(reason in text for text in said), said
    assert all(any(row.endswith(SETUP) for row in text.splitlines()) for text in said), said
    assert not box.events("start") and "waiting" not in run.err and box.tree() == before


@pytest.mark.parametrize("fault", BROKEN)
def test_unfit_lock_directories_are_a_refusal(box, fault):
    BROKEN[fault](box)
    mode = fault.split()[-1]
    reason = f"with mode {mode}" if mode.isdigit() else "cannot be used"
    assert_refused(box, reason, fault.startswith("job_dir"))


@pytest.mark.parametrize("owner", [0, os.getuid() + 1])
def test_lock_directories_of_another_owner_are_a_refusal(new_box, owner):
    assert_refused(new_box(owner=owner), f"belongs to uid {os.getuid()}")


def test_a_lock_on_the_target_of_a_link_is_no_turn(box):
    as_link(box.turn)
    assert_refused(box, "cannot be used", pre=[f"locked={box.turn}.real"])


def test_descriptor_25_is_never_judged_by_a_path(box):
    code = "import gpu_lock, os\nos.stat = os.lstat = None\nsys.exit(gpu_lock.acquire())"
    child = box.python(code, pre=[f"locked={box.turn}"])
    assert child.wait() == 0, child.err


def test_directories_that_vanish_end_a_waiting_run(box):
    box.hold()
    child = box.start(box.lock("run", "/usr/bin/true"))
    until(lambda: "waiting for the GPU" in child.err)
    box.dirs.rename(box.path / "gone")
    assert child.wait() == 6 and "cannot be used" in child.err


def descriptors() -> int:
    return len(os.listdir("/dev/fd"))


def test_an_error_of_flock_is_a_refusal_in_this_process(monkeypatch):
    def fail(*_):
        raise OSError(errno.ENOLCK, "no locks available")

    before = descriptors()
    monkeypatch.setattr(gpu_lock.fcntl, "flock", fail)
    assert "no locks available" in gpu_lock.acquire()
    assert gpu_lock._held == [] and descriptors() == before


def test_a_refusal_at_the_job_lets_go_of_the_turn_in_this_process():
    other = gpu_lock._lock_dir("gpu-job")
    assert gpu_lock._lock(other)
    before = descriptors()
    assert "although the turn was free" in gpu_lock.acquire()
    assert gpu_lock._held == [] and descriptors() == before
    os.close(other)
    assert gpu_lock.acquire() is None and descriptors() == before + 1
    assert gpu_lock.acquire() is None and descriptors() == before + 1


def test_a_missing_folder_after_an_admission_in_this_process():
    """The test above was admitted; what it held must not admit this one."""
    os.rmdir(f"{gpu_lock.DIRS}/gpu-job")
    assert "cannot be used" in gpu_lock.acquire()


def test_no_test_reaches_a_child_with_its_mark_or_descriptor(box):
    child = box.python("import look, os; print(look.on_25(), os.environ.get(look.MARK))")
    assert child.wait() == 0 and child.out == "nothing None\n"


FULL = """
import os, resource
resource.setrlimit(resource.RLIMIT_NOFILE, (30, 30))
taken = []
while True:
    try:
        taken.append(os.open("/dev/null", os.O_RDONLY))
    except OSError:
        break
[os.close(fd) for fd in taken[-2:]]
"""
INTERRUPTED = """
import subprocess
def interrupted(*_, **__):
    print("asked", flush=True)
    raise KeyboardInterrupt
subprocess.run = interrupted
"""


@pytest.mark.parametrize("trouble", [FULL, pytest.param(INTERRUPTED, marks=macos)])
def test_a_refusal_stands_whatever_happens_to_its_report(box, trouble):
    box.hold()
    child = box.python(f"import gpu_lock\n{trouble}\ngpu_lock.require()\nprint('went on')")
    assert child.wait() == 6 and gpu_lock.ELSEWHERE in child.err
    assert child.out == ("asked\n" if trouble is INTERRUPTED else "")


def test_help_needs_no_lock_but_only_before_a_double_dash(box):
    box.hold()
    ask = "import gpu_lock\ngpu_lock.require()\nprint('went on')"
    for arguments, status in ((["-h"], 0), (["x", "--help"], 0), (["--", "-h"], 6), ([], 6)):
        child = box.python(ask, *arguments)
        assert child.wait() == status and child.out == ("" if status else "went on\n")


@pytest.mark.parametrize("sh", SHELLS)
def test_a_refusal_for_the_lock_is_final_for_a_launcher(box, sh):
    box.hold()
    launcher = box.start(
        [sh, "-c", f'. "$LIB"; train_with_retries {shell(box.py("job", "job"))}']
    )  # fmt: skip
    assert launcher.wait() == 6 and launcher.err.count("no GPU work") == 1
    assert "not retrying" in launcher.out


def program_files() -> list[Path]:
    skip = {"runs", "tests"}
    folders = [d for d in REPO_ROOT.iterdir() if d.is_dir() and not d.is_symlink()]
    folders = [d for d in folders if d.name not in skip and not d.name.startswith(".")]
    return [f for d in folders for f in d.rglob("*.py")] + list(REPO_ROOT.glob("*.py"))


def imported_by(path: Path, tree: ast.Module, modules: dict[str, Path]) -> set[str]:
    package = path.relative_to(REPO_ROOT).parent.parts
    names = {".".join(package[:i]) for i in range(1, len(package) + 1)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else ()
            base = ".".join([*base, *([node.module] if node.module else [])])
            names |= {base} | {f"{base}.{alias.name}" for alias in node.names}
    beside = {".".join([*package, name]) for name in names}
    return {n for n in names | beside if n in modules} | {
        "mlx" for n in names if n.split(".")[0] == "mlx"
    }


def test_every_entry_point_that_reaches_mlx_is_guarded():
    modules, trees = {}, {}
    for path in program_files():
        parts = path.relative_to(REPO_ROOT).with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        modules[name], trees[name] = path, ast.parse(path.read_text())
    edges = {name: imported_by(modules[name], trees[name], modules) for name in modules}
    reach = {"mlx"}
    while more := {name for name in edges if edges[name] & reach} - reach:
        reach |= more
    entries = {
        name for name in reach & modules.keys()
        if any(isinstance(n, ast.If) and "__main__" in ast.unparse(n.test)
               for n in trees[name].body)
    }  # fmt: skip
    assert {f"pwrdrive.learned_driving.{name}" for name in TRAINERS} <= entries
    assert [name for name in sorted(entries) if not gpu_lock.guarded(str(modules[name]))] == []


ANYTHING = """
from unittest.mock import MagicMock
def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return MagicMock()
"""
SEEN = """
import os, sys
sys.path.append(os.environ["BIN"])
import look
with open(os.environ["SEEN"], "a") as file:
    file.write(f"{look.exclusive('gpu-turn')} {look.exclusive('gpu-job')}\\n")
"""


@pytest.fixture(scope="module")
def checkout(tmp_path_factory):
    """The real package beside a stand-in mlx that records its import and the locks at that time."""
    box = Box(tmp_path_factory.mktemp("checkout") / "box")
    root = box.path / "checkout"
    shutil.copytree(REPO_ROOT / "pwrdrive", root / "pwrdrive",
                    ignore=shutil.ignore_patterns("__pycache__"))  # fmt: skip
    shutil.copy(box.module, root / "pwrdrive" / "learned_driving" / "gpu_lock.py")
    for name in ("assets", "configs"):
        (root / name).symlink_to(REPO_ROOT / name)
    stubs = (("mlx", "core", "nn", "optimizers", "utils"), ("numba", "extending"),
             ("matplotlib", "pyplot"))  # fmt: skip
    for package, *parts in stubs:
        (root / package).mkdir()
        (root / package / "__init__.py").write_text((SEEN if package == "mlx" else "") + ANYTHING)
        for part in parts:
            (root / package / f"{part}.py").write_text(ANYTHING)
    box.seen = box.path / "seen"
    box.env |= {"BIN": str(box.bin), "SEEN": str(box.seen)}
    yield box
    for child in box.children:
        child.kill()


def trainer(box: Box, module: str, *arguments: str) -> tuple[int, str, str]:
    """Its exit status, its output, and what the stand-in mlx saw if it was imported."""
    box.seen.unlink(missing_ok=True)
    child = box.start([sys.executable, "-m", f"pwrdrive.learned_driving.{module}", *arguments],
                      cwd=box.path / "checkout")  # fmt: skip
    status = child.wait()
    return status, child.out + child.err, box.seen.read_text() if box.seen.exists() else ""


@pytest.mark.parametrize("module", TRAINERS)
def test_a_real_trainer_has_both_locks_before_mlx(checkout, module):
    commands = [["train"], ["pick"]] if module in ("human_train", *TRAINERS[4:]) else [[]]
    holder = checkout.hold()
    try:
        for command in [*[[*c, "--run", "main"] for c in commands], ["--", "-h"]]:
            status, output, seen = trainer(checkout, module, *command)
            assert (status, seen) == (6, "") and "no GPU work: another" in output
        for command in commands:
            status, output, _ = trainer(checkout, module, *command, "--help")
            assert status == 0 and "usage:" in output, output
    finally:
        holder.kill()
    status, output, seen = trainer(checkout, module, *commands[-1], "--no-such-option")
    assert (status, seen) == (2, "True True\n") and "usage:" in output, output


EVALUATOR = """
import runpy, types
from pwrdrive.learned_driving import env
stand_in = types.SimpleNamespace(spec=None, reset=lambda **_: None, step=None)
env.DriveEnv = lambda *_, **__: stand_in
sys.argv[0] = "evaluate"
runpy.run_module("pwrdrive.learned_driving.evaluate", run_name="__main__")
"""
CONTROLLERS = """
import sys
class Cpu:
    def __init__(self, spec): pass
    def act(self, obs, active):
        print("acted", flush=True)
        sys.exit(0)
class Late(Cpu):
    def act(self, obs, active):
        try:
            import mlx.core
        except Exception:
            pass
        super().act(obs, active)
"""


@pytest.mark.parametrize(("controller", "gpu"), [
    ("pwrdrive.learned_driving.train:LearnedPolicy", True), ("controllers:Late", True),
    ("controllers:Cpu", False),
])  # fmt: skip
def test_the_evaluator_takes_the_lock_before_a_controller_brings_mlx_in(checkout, controller, gpu):
    root = checkout.path / "checkout"
    (root / "controllers.py").write_text(CONTROLLERS)

    def evaluate() -> tuple[int, str, str]:
        checkout.seen.unlink(missing_ok=True)
        command = [sys.executable, "-c", "import sys\n" + EVALUATOR, controller]
        child = checkout.start(command, cwd=root)
        until(lambda: not child.running())  # the real LearnedPolicy ends in a traceback here
        seen = checkout.seen.read_text() if checkout.seen.exists() else ""
        return child.process.returncode, child.out + child.err, seen

    holder = checkout.hold()
    try:
        status, output, seen = evaluate()
    finally:
        holder.kill()
    if not gpu:
        assert (status, output, seen) == (0, "acted\n", "")
        return
    assert (status, seen) == (6, "") and "no GPU work: another" in output
    assert "acted" not in output
    assert evaluate()[2] == "True True\n"


PLOTS = """
import json
sys.modules["mlx"] = None
from pwrdrive.learned_driving import plot_arena_training, plot_training
root = plot_training.REPO_ROOT
names = [kind.name for kind in plot_arena_training.DRIVER_LINEUPS]
print(json.dumps([str(m.RUNS.relative_to(root)) for m in (plot_training, plot_arena_training)]))
print(json.dumps(names))
"""
SAME = """
from pwrdrive.learned_driving import arena_config, arena_train, plot_arena_training as arena
from pwrdrive.learned_driving import plot_training, train
assert train.RUNS == plot_training.RUNS and arena_train.RUNS == arena.RUNS
assert arena_train.DRIVER_LINEUPS is arena.DRIVER_LINEUPS
assert set(arena_config.Lineup) - set(arena.DRIVER_LINEUPS) == {arena_config.Lineup.UNSEEN}
"""


def test_the_plot_scripts_need_no_mlx(checkout):
    def python(code):
        child = checkout.start([sys.executable, "-c", "import sys\n" + code],
                               cwd=checkout.path / "checkout")  # fmt: skip
        assert child.wait() == 0
        return child.out.splitlines()

    folders, lineups = map(json.loads, python(PLOTS))
    assert folders == ["runs/learned_driving/train", "runs/learned_driving/v2/train"]
    assert len(lineups) > 5 and "UNSEEN" not in lineups
    python(SAME)


FUTURE = '"""Doc."""\n\nfrom __future__ import annotations\n\n'
PACKAGED, BESIDE = GUARD.format("from . import gpu_lock"), GUARD.format("import gpu_lock")
SHAPES = {
    "first": (FUTURE + PACKAGED + "\nimport argparse\n", True),
    "no future": ('"""Doc."""\n\n' + PACKAGED, True),
    "beside": ('"""Doc."""\n\n' + BESIDE + "\nimport argparse\n", True),
    "later": (FUTURE + "import argparse\n\n" + PACKAGED, False),
    "at the end": (FUTURE + "from . import gpu_lock\n\n" + GUARD.format("pass"), False),
    "unconditional": ("from . import gpu_lock\n\ngpu_lock.require()\n", False),
    "another call": (PACKAGED.replace("require", "acquire"), False),
    "another test": (PACKAGED.replace("==", "!="), False),
    "more in it": (PACKAGED.replace("\n\n", "\n    import mlx\n\n"), False),
    "empty": ("", False),
    "broken": ("def (:\n", False),
    "too deep": ("-" * 200_000 + "1\n", False),
    "too deep to compare": ("-" * 600 + "1\n", False),
    "a number": ("42\n" + PACKAGED, False),
    "bytes": ('b"""Doc."""\n' + PACKAGED, False),
    "a second docstring": ('"""Doc."""\n"""More."""\n' + PACKAGED, False),
    "a future of its own": ("from .__future__ import annotations\n" + PACKAGED, False),
}


def test_guarded_accepts_the_guard_as_the_first_statement_only(box):
    paths = [box.path / f"{name}.py" for name in SHAPES]
    for path, (text, _) in zip(paths, SHAPES.values(), strict=True):
        path.write_text(text)
    odd = [str(box.path / "missing.py"), os.fsencode(box.path) + b"/\xff.py"]
    child = box.start([*box.lock("guarded"), *map(str, paths), *odd])
    assert child.wait() == 0
    found = [line.split("  ", 1)[0] for line in child.out.splitlines()]
    wanted = [good for _, good in SHAPES.values()] + [False, False]
    assert found == ["guard present" if good else "NOT GUARDED" for good in wanted]


@pytest.mark.parametrize("module", [
    pytest.param("job", id="guarded"),
    pytest.param("bare", id="unguarded", marks=pytest.mark.xfail(
        strict=True, reason="code from before the guard takes no lock")),
])  # fmt: skip
def test_an_old_launcher_beside_a_sequence(box, module):
    old = box.start(["git", "show", "983eb53:scripts/learned_driving/lib.sh"], cwd=REPO_ROOT)
    if old.wait():
        pytest.skip("this clone does not have 983eb53")
    (box.bin / "bare.py").write_text(JOB.replace(GUARD.format("import gpu_lock"), ""))
    go = box.path / "go"
    new = box.run(shell(box.py("job", "new", go)))
    box.started("new")
    script = f'. "$OLD"; train_with_retries {shell(box.py(module, "old", 0))}'
    launcher = box.start(["/bin/sh", "-c", script], env={"OLD": str(old.files[0])})
    status = launcher.wait()
    go.touch()
    new.wait()
    overlaps = box.events("OVERLAP")
    box.log.write_text("")
    assert not overlaps
    assert status == 1 and launcher.err.count("no GPU work") == 5


def rows(report: str) -> list[list[str]]:
    return [line.split() for line in report.splitlines() if line.startswith("    ")]


def status(box: Box) -> str:
    child = box.start(box.lock("status"))
    assert child.wait() == 0 and child.err == ""
    return child.out


BESIDES = """
import fcntl, os, time
turn, how = sys.argv[1:]
if how == "cwd":
    os.chdir(turn)
else:
    fd = os.open(turn, os.O_RDONLY)
if how == "try":
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        pass
print("up", flush=True)
time.sleep(300)
"""


@macos
def test_status_names_exactly_the_holders(box):
    assert status(box).count("no process of this account has it") == 2
    job = box.job("job", box.path / "go")
    box.started("job")
    others = [box.python(BESIDES, box.turn, how) for how in ("open", "try", "cwd")]
    until(lambda: all(other.out for other in others))
    report = status(box)
    assert [r[0] for r in rows(report)] == [str(job.pid)] * 2 and "kill PID" not in report
    os.kill(job.pid, signal.SIGSTOP)
    until(lambda: status(box).count(" STOPPED\n") == 2)


@macos
def test_status_between_the_jobs_of_a_sequence(box):
    sequence = box.run(f"{shell(box.py('job', 'job', 0))}; echo gap; /bin/sleep 300; true")
    until(lambda: sequence.out)
    until(lambda: len(rows(status(box))) == 2)
    report = status(box)
    assert str(sequence.pid) in [r[0] for r in rows(report)] and "\njob: no process" in report
    assert "no job is on the GPU" in report and "ended with: kill PID" in report


@macos
def test_a_strange_command_line_is_one_row(box):
    forged = "\u2028    1 1 S 00:01 0:00 forged\x1b[2J".encode()
    command = [*PY, "holder.py", "../top/locks/gpu-turn", b"\xff", forged]
    holder = box.start(command, cwd=box.bin)
    until(lambda: holder.out)
    report = status(box)
    assert [r[0] for r in rows(report)] == [str(holder.pid)] and "forged" in report
    assert all(line.isprintable() for line in report.split("\n"))


def lsof(code: int = 0, out: str = "", err: str = "", ps: str = ""):
    def run(command, **_):
        if command[0].endswith("lsof"):
            return subprocess.CompletedProcess(command, code, out, err)
        assert command[:4] == ["/bin/ps", "-ww", "-o", "pid=,ppid=,stat=,etime=,time=,command="]
        return subprocess.CompletedProcess(command, not ps, ps, "")

    return run


@macos
@pytest.mark.parametrize(("answer", "holders"), [
    (lsof(1), []), (lsof(1, err="lsof: a problem"), None), (lsof(1, "p7\n"), None),
    (lsof(2), None), (lsof(0, "pX\n"), None), (lsof(0, "p7\nf3\nGx\n"), None),
    (lsof(0, "p7\nf3\nG0x4001;0x0\nf4\nG0x4000;0x0\np8\nf3\nG0x1;0x0\n"), [7]),
    (lsof(0, "p6\nfcwd\np7\nfcwd\nf3\nG0x4001;0x2\n"), [7]), (lsof(0, "p7\nf3\nG0x1;0x0\n"), []),
    *((lsof(0, broken), None) for broken in (
        "", "\n", "p7\n", "p7\nf3\n", "p7\nf3\nKbroken\n", "p7\nG0x4000;0x0\n", "f3\nG0x4000;0x0\n",
        "p7\nfcwd\nG0x4000;0x0\n", "p7\nf3\nG0x4000;0x0", "p7\nf3\nG0x1;0x0\np8\n",
        "p7\nf3\nG0x1;0x0\nf4\n", "p7\nf3\nG0x1;0x0\nlsof: a problem\n", "p7\nf3\nG0x1;0x0\n\n",
    )),
])  # fmt: skip
def test_what_lsof_says_is_never_read_as_free_by_mistake(monkeypatch, answer, holders):
    monkeypatch.setattr(subprocess, "run", answer)
    assert gpu_lock.holders("gpu-turn") == holders
    said = "unknown" if holders is None else "held by" if holders else "no process"
    report = gpu_lock.report()
    assert report.startswith(f"turn: {said}")
    assert ("    7 (ps says nothing about it" in report) == (holders == [7])


@macos
def test_what_ps_says_cannot_forge_a_row(monkeypatch):
    row = "7 1 S 01:00 0:00.01 job"
    forged = "\u2028    1 1 T 1 1 x\x85    2\x0c    3\r    4\x1b[2J"
    monkeypatch.setattr(subprocess, "run", lsof(0, "p7\nf3\nG0x4000\n", ps=f"  {row}{forged}\n"))
    report = gpu_lock.report().split("\n")
    assert len(report) == 4 and all(line.isprintable() for line in report)
    assert report[1].startswith(f"    {row}?    1 1 T") and "STOPPED" not in report[1]


@macos
@pytest.mark.parametrize("ps", [
    "7 1 S 01:00 0:00.01 job\n", "7 1 S 01:00 0:00.01 job\n8 1 S\n",
    "7 1 S 01:00 0:00.01 job\n9 1 S 01:00 0:00.01 not asked for\n",
    "7 1 S 01:00 0:00.01 job\n8 1 S 01:0",
    "7 1 S 01:00 0:00.01 job\n8 1 T 01:00 0:00.01 one\n8 1 S 01:00 0:00.01 two\n",
    "7 1 S 01:00 0:00.01 job\n8 1 S 01:00 0:00.01 cut sho",
])  # fmt: skip
def test_a_holder_that_ps_leaves_out_or_cuts_short_is_still_listed(monkeypatch, ps):
    listing = "p7\nf3\nG0x4000;0x0\np8\nf3\nG0x4000;0x0\n"
    monkeypatch.setattr(subprocess, "run", lsof(0, listing, ps=ps))
    first, second = gpu_lock.report().splitlines()[1:3]
    assert first == "    7 1 S 01:00 0:00.01 job"
    assert second == "    8 (ps says nothing about it: it has ended, or ps failed)"


@macos
def test_a_long_command_line_is_shown_up_to_300_characters(monkeypatch):
    row = "7 1 T 01:00 0:00.01 " + "x" * 400
    monkeypatch.setattr(subprocess, "run", lsof(0, "p7\nf3\nG0x4000;0x0\n", ps=row + "\n"))
    assert gpu_lock.report().splitlines()[1] == f"    {row[:300]} STOPPED"


def test_no_answer_and_another_platform_are_unknown(monkeypatch):
    asked = []

    def silent(command, **options):
        asked.append(options["timeout"])
        raise subprocess.TimeoutExpired(command, options["timeout"])

    monkeypatch.setattr(subprocess, "run", silent)
    assert gpu_lock.acquire() is None
    monkeypatch.setattr(sys, "platform", "darwin")
    assert gpu_lock.holders("gpu-turn") is None and asked == [20]
    monkeypatch.setattr(sys, "platform", "linux")
    assert gpu_lock.report().count("unknown, lsof could not tell") == 2 and asked == [20]


def test_a_report_takes_no_lock(box, monkeypatch):
    go = box.path / "go"
    starts = box.python(
        "import gpu_lock, os\n"
        "count = 0\n"
        "while count < 200 or not os.path.exists(sys.argv[1]):\n"
        "    if why := gpu_lock.acquire():\n"
        "        sys.exit(why)\n"
        "    [os.close(fd) for fd in gpu_lock._held]\n"
        "    gpu_lock._held.clear()\n"
        "    count += 1\n", go,
    )  # fmt: skip
    for _ in range(10):
        status(box)
    go.touch()
    assert starts.wait() == 0, starts.err

    locks = []
    monkeypatch.setattr(gpu_lock.fcntl, "flock", lambda *lock: locks.append(lock))
    gpu_lock.report()
    assert locks == []


CLOCK = """
import types, gpu_lock
now, later = 0.0, [1, 599, 600, 601, 1199, 1200, 1201]
def sleep(seconds):
    global now
    print(seconds == gpu_lock.POLL)
    if not later:
        sys.exit(0)
    now = later.pop(0)
gpu_lock.time = types.SimpleNamespace(
    monotonic=lambda: now, sleep=sleep, strftime=lambda _: f"at {now:.0f}")
gpu_lock.main(["run", "/usr/bin/true"])
"""


def test_a_waiting_run_speaks_every_ten_minutes(box):
    holder = box.hold()
    child = box.python(CLOCK)
    assert child.wait() == 0
    waits = [line for line in child.err.splitlines() if line.startswith("at ")]
    assert waits == [f"at {at} waiting for the GPU" for at in (0, 600, 1200)]
    assert child.out.split() == ["True"] * 8
    if sys.platform == "darwin":
        assert [r[0] for r in rows(child.err)] == [str(holder.pid)] * 3


APART = """/bin/sh -c 'exec 25<&-; exec "$@"' sh /bin/sleep 300 & echo $!"""


@macos
@pytest.mark.parametrize(("sh", "start", "kept"), [
    ("/bin/sh", "/bin/sleep 300 & echo $!", True), ("/bin/sh", "/bin/sleep 300 25<&- & echo $!",
    False), ("/bin/sh", APART, False), ("/bin/dash", APART, False), ("/bin/zsh", APART, False),
])  # fmt: skip
def test_a_helper_that_outlives_its_sequence(box, sh, start, kept):
    sequence = box.run(f"{start}; {shell(box.py('job', 'job', 0))}", sh)
    assert sequence.wait() == 0 and sequence.leaves
    helper = sequence.out.strip()
    if not kept:
        until(lambda: box.outsider() == 0)
        os.kill(int(helper), 0)
    else:
        refused = box.job("outsider")
        assert refused.wait() == 6
        ((pid, parent, state, *_),) = rows(refused.err)
        assert (pid, parent, state[0]) == (helper, "1", "S")
        assert "sleep 300" in refused.err and "ended with: kill PID" in refused.err
    os.kill(int(helper), signal.SIGTERM)
    until(lambda: box.outsider() == 0)


def test_what_a_job_starts_does_not_keep_the_turn(box):
    sequence = box.start(box.lock("run", *box.py("job", "job", 0, "child")))
    assert sequence.wait() == 0 and sequence.leaves and box.outsider() == 0
    os.kill(int(box.events("child")[0][2]), 0)


HOOKED = """
import os, runpy, sys
def hook(event, args):
    if event == "open" and args[0] in ("/Library", "PWRDrive", "gpu-turn", "gpu-job"):
        os._exit(99)
    if event in ("subprocess.Popen", "os.mkdir") or "/Library/PWRDrive" in map(str, args):
        os._exit(98)
sys.addaudithook(hook)
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(sys.argv[0]))
if sys.argv[1] == "trainer":
    import gpu_lock
    gpu_lock.require()
runpy.run_path(sys.argv[0], run_name="__main__")
"""


@pytest.mark.parametrize(("command", "status"), [
    (["trainer"], 6), (["run", "/usr/bin/true"], 6), (["held"], 6), (["status"], 0),
])  # fmt: skip
def test_the_real_lock_is_out_of_reach_of_a_test(box, command, status):
    """The unchanged module. The hook ends the process before it could open anything real."""
    hooked = [sys.executable, "-I", "-S", "-B", "-c", HOOKED, MODULE, *command]
    child = box.start(hooked)
    assert child.wait() == status
    assert "a test may not touch the real GPU lock" in child.out + child.err
    assert box.code(hooked, env={"PYTEST_CURRENT_TEST": ""}) == 99


def test_a_test_run_inside_a_held_sequence(box):
    """It is admitted on its own locks, and the turn it was started under stays held."""
    tests = [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", __file__]
    tests += ["-k", "in_this_process or reaches_a_child", "--basetemp", box.path / "inner"]
    held = shell(box.lock("held"))
    run = box.run(f"echo up; {shell(tests)} && {held}", cwd=REPO_ROOT)
    until(lambda: run.out)
    refused = 0
    while run.running():
        code = box.outsider()
        if run.running():
            assert code == 6
            refused += 1
    assert run.wait() == 0 and re.search(r"\b4 passed", run.out) and refused, run.out


def test_this_file_starts_children_in_one_place_and_leaves_25_alone():
    tree = ast.parse(Path(__file__).read_text())
    calls = [ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)]
    called = {c for c in calls if c.startswith("subprocess.") or c.startswith("os.")}
    assert calls.count("subprocess.Popen") == 1
    assert {c for c in called if c.startswith("subprocess.")} == {
        "subprocess.Popen", "subprocess.CompletedProcess", "subprocess.TimeoutExpired",
    }  # fmt: skip
    assert not called & {"os.system", "os.fork", "os.dup2", "os.posix_spawn", "os.execvp"}
    assert not {"gpu_lock.run", "gpu_lock.main", "gpu_lock.held", "gpu_lock._turn"} & set(calls)


def observe(box: Box):
    """Starts the observer of the job lock, before the jobs: what runs already and has no flock is
    not looked at again. What is returned ends it and gives what it saw."""
    stop = box.path / "observed"
    observer = box.start(box.py("observer", box.job_dir, stop))
    until(lambda: observer.out)

    def result() -> tuple[int, list[int], list[list[int]]]:
        stop.touch()
        assert observer.wait() == 0, observer.err
        return json.loads(observer.out.removeprefix("up\n"))

    return result


SHARED = """
import fcntl, os, time
fd = os.open(sys.argv[1], os.O_RDONLY)
if sys.argv[2] != "opens":
    fcntl.flock(fd, fcntl.LOCK_SH)
print("up", flush=True)
while sys.argv[2] == "forks":
    os.waitpid(os.fork() or os._exit(time.sleep(0.02) or 0), 0)
time.sleep(300)
"""


@macos
@pytest.mark.parametrize(("processes", "holders"), [
    (["shares", "shares"], 2), (["shares", "forks"], 2), (["shares", "opens"], 1), (["forks"], 1),
])  # fmt: skip
def test_the_observer_sees_two_jobs_and_only_jobs(box, processes, holders):
    children = [box.python(SHARED, box.job_dir, how) for how in processes]
    until(lambda: all(child.out for child in children))
    result = observe(box)
    time.sleep(0.5)
    sweeps, seen, overlaps = result()
    assert sweeps > 1 and seen == sorted(child.pid for child in children[:holders])
    assert {tuple(sorted(pair)) for pair in overlaps} == ({tuple(seen)} if holders == 2 else set())


@pytest.mark.parametrize("sh", SHELLS)
def test_many_sequences_and_jobs_by_hand_with_random_kills(box, sh):
    chance = random.Random(7)
    launched, killed = [], 0
    observed = observe(box) if sys.platform == "darwin" else None

    def asked() -> int:
        refusals = sum(child.err.count("no GPU work: ") for child in launched)
        return len(box.events("start")) + refusals

    while asked() < 400 or killed <= 10:
        n = len(launched)
        if chance.random() < 0.2:
            jobs = [shell(box.py("job", f"s{n}", "0.01"))] * chance.choice((2, 3))
            launched.append(box.run("; ".join(jobs), sh))
        else:
            launched.append(box.job(f"h{n}", "0.01"))
        running = [child for child in launched[-10:] if child.running()]
        if running and chance.random() < 0.1:
            os.kill(chance.choice(running).pid, chance.choice((signal.SIGTERM, signal.SIGKILL)))
            killed += 1
        until(lambda: sum(c.running() for c in launched[-40:]) < 12)
    until(lambda: not any(c.running() or c.leaves for c in launched))
    if observed:
        sweeps, seen, overlaps = observed()
        print(f"{sweeps} looks at the job lock, {len(seen)} holders, {asked()} attempts, {killed=}")
        assert overlaps == [] and len(seen) > len(box.events("start")) / 2
    codes = [child.wait() for child in launched]
    spans = {}
    for _, name, _, at, _ in box.events():
        spans.setdefault(name, []).append(float(at))
    spans = sorted((min(times), max(times)) for times in spans.values())
    assert all(after[0] >= before[1] for before, after in zip(spans, spans[1:], strict=False))
    assert len(box.events("start")) > 50 and codes.count(6) > 20
    assert sum("waiting for the GPU" in child.err for child in launched) > 5
    assert box.outsider() == 0
