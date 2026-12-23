"""The GPU lock: one sequence at a time has the turn, and one process at a time is the job.

Both are kernel flocks on two directories that only root can replace. Nothing here writes a file.
Standard library only, and no import from a package, so the same file runs as
`python -I -S gpu_lock.py ...`, as `from . import gpu_lock` and as `import gpu_lock` beside the
bumper trainer. Tests use a copy in which exactly the lines DIRS, OWNER and POLL are rewritten.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import signal
import sys
import threading
import time

DIRS = "/Library/PWRDrive"
OWNER = 0
POLL = 5.0
TURN, JOB = "gpu-turn", "gpu-job"
TURN_FD = 25
MARK = "PWRDRIVE_GPU_TURN"
NO_LOCK_EXIT = 6
REPEAT = 600.0
SETUP = (
    "sudo install -d -o root -g wheel -m 0755"
    " /Library/PWRDrive /Library/PWRDrive/gpu-turn /Library/PWRDrive/gpu-job"
)
LOST = (
    f"this process carries the mark of a sequence ({MARK}) but not its turn on descriptor"
    f" {TURN_FD}: a program on the way closed it, or the mark was copied (tmux, screen, a Python"
    f" subprocess call without pass_fds=({TURN_FD},)). If that sequence is over: unset {MARK}"
)
ELSEWHERE = "another sequence or job has the GPU"
NOT_OURS = (
    f"another sequence has the GPU, and descriptor {TURN_FD} here is open on the turn without it"
)
_held: list[int] = []
_admitted: threading.Thread | None = None
_one_at_a_time = threading.Lock()


def _say(fd: int, text: str) -> None:
    """Writes to the descriptor itself: a reader that is gone or a closed descriptor ends nothing
    here, and nothing stays in a buffer to fail when the process exits."""
    data = (text + "\n").encode(errors="replace")
    with contextlib.suppress(OSError):
        while data:
            data = data[os.write(fd, data) :]


def _unusable(error: OSError) -> str:
    return f"the lock directories cannot be used ({error}). They are made once with: {SETUP}"


def _lock_dir(name: str) -> int:
    """A descriptor of this process alone on DIRS/name. The parent of DIRS, DIRS and the directory
    itself are opened one from the other without following a link, and each must belong to OWNER
    with no write permission for group or others: then only root can move or replace them."""
    if DIRS.startswith("/Library/") and os.environ.get("PYTEST_CURRENT_TEST"):
        raise PermissionError("a test may not touch the real GPU lock")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = -1
    try:
        for part in (os.path.dirname(DIRS), os.path.basename(DIRS), name):
            below = os.open(part, flags, dir_fd=None if fd < 0 else fd)
            if fd >= 0:
                os.close(fd)
            fd = below
            found = os.fstat(fd)
            if found.st_uid != OWNER or found.st_mode & 0o022:
                raise PermissionError(
                    f"{part!r} on the way to {DIRS}/{name} belongs to uid {found.st_uid} with mode"
                    f" {found.st_mode & 0o7777:o}, not to uid {OWNER} with no write permission for"
                    " others"
                )
    except OSError:
        if fd >= 0:
            os.close(fd)
        raise
    return fd


def _lock(fd: int) -> bool:
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _turn() -> tuple[int, bool]:
    """The descriptor to lock the turn through, and whether it is the one handed down."""
    own = _lock_dir(TURN)
    try:
        handed = own != TURN_FD and os.path.samestat(os.fstat(TURN_FD), os.fstat(own))
    except OSError:
        handed = False
    if handed:
        os.close(own)
        return TURN_FD, True
    return own, False


def acquire() -> str | None:
    """None with both locks held until this process ends, or why not. Never raises OSError. The
    thread that was admitted is told None again; every other thread of the process is refused."""
    if not _one_at_a_time.acquire(blocking=False):
        return "another thread of this process is asking for the GPU lock"
    try:
        return _acquire()
    finally:
        _one_at_a_time.release()


def _acquire() -> str | None:
    global _admitted
    if _held:
        if _admitted is threading.current_thread():
            return None
        return "another thread of this process has the GPU lock"
    mine: list[int] = []
    why: str | None = "unfinished"
    try:
        turn, handed = _turn()
        if not handed:
            mine.append(turn)
        if not handed and os.environ.get(MARK):
            why = LOST
        elif not _lock(turn):
            why = NOT_OURS if handed else ELSEWHERE
        else:
            job = _lock_dir(JOB)
            mine.append(job)
            if _lock(job):
                why = None
            elif handed:
                why = "another job of this sequence is on the GPU"
            else:
                why = (
                    "a job is on the GPU although the turn was free: it is ending, or it took only"
                    " the job lock"
                )
        if why is None:
            if handed:
                os.set_inheritable(TURN_FD, False)
            _admitted = threading.current_thread()
            _held[:] = [turn, job]
    except OSError as error:
        why = _unusable(error)
    finally:
        if why is not None:
            for fd in mine:
                os.close(fd)
    return why


def require() -> None:
    """Returns with both locks held, or ends the process with NO_LOCK_EXIT. Help needs no lock."""
    before = sys.argv[1 : sys.argv.index("--")] if "--" in sys.argv else sys.argv[1:]
    if {"-h", "--help"} & set(before):
        return
    why = acquire()
    if why:
        _refuse(why)


def _refuse(why: str) -> None:
    _say(2, f"no GPU work: {why}")
    with contextlib.suppress(BaseException):  # the refusal stands whatever happens to the list
        _say(2, report())
    raise SystemExit(NO_LOCK_EXIT)


def _flocked(listing: str) -> list[int]:
    """The processes in an answer of lsof that have the flock. ValueError unless all of it is whole:
    each process with a descriptor, each numbered descriptor with its flags, each line ended."""
    import re

    flags = r"G(0x[0-9a-f]+)(?:;0x[0-9a-f]+)?\n"
    process = rf"p([0-9]+)\n((?:f[0-9]+\n{flags}|f[a-zA-Z]\S*\n)+)"
    if not re.fullmatch(f"(?:{process})+", listing):
        raise ValueError("not an answer of lsof")
    return [
        int(pid)
        for pid, files, _ in re.findall(process, listing)
        if any(int(flag, 16) & 0x4000 for flag in re.findall(flags, files))
    ]


def holders(name: str) -> list[int] | None:
    """The processes of this account that have DIRS/name open on a descriptor that took its flock.
    None if that cannot be told. Takes no lock. macOS only: elsewhere lsof has no such flag."""
    try:
        import subprocess

        os.close(_lock_dir(name))
        if sys.platform != "darwin":
            return None
        done = subprocess.run(
            ["/usr/sbin/lsof", "-w", "-n", "-P", "+fg", "-F", "pfG", "--", f"{DIRS}/{name}"],
            capture_output=True, text=True, errors="replace", timeout=20,
        )  # fmt: skip
        if done.returncode == 1 and not done.stdout and not done.stderr:
            return []
        return _flocked(done.stdout) if done.returncode == 0 else None
    except Exception:
        return None


def _processes(pids: list[int]) -> list[str]:
    """A row for each of them, whatever ps leaves out, cuts short or adds."""
    try:
        import subprocess

        columns = "pid=,ppid=,stat=,etime=,time=,command="
        said = subprocess.run(
            ["/bin/ps", "-ww", "-o", columns, "-p", ",".join(map(str, pids))],
            capture_output=True, text=True, errors="replace", timeout=20,
        ).stdout.split("\n")[:-1]  # fmt: skip
    except Exception:
        said = []
    rows = ["".join(c if c.isprintable() else "?" for c in row.strip()) for row in said]
    shown = []
    for pid in pids:
        of_it = [row for row in rows if row.split(" ", 1)[0] == str(pid)]
        if len(of_it) == 1 and len(columns := of_it[0].split(None, 5)) == 6:
            stopped = " STOPPED" if columns[2].startswith("T") else ""
            shown.append(f"    {of_it[0][:300]}{stopped}")
        else:
            shown.append(f"    {pid} (ps says nothing about it: it has ended, or ps failed)")
    return shown


def report() -> str:
    """Who has the turn and who is the job, for people. Predicts nothing and takes no lock."""
    lines = []
    found = {}
    for name, what in ((TURN, "turn"), (JOB, "job")):
        pids = found[name] = holders(name)
        if pids is None:
            try:
                os.close(_lock_dir(name))
                lines.append(f"{what}: unknown, lsof could not tell")
            except OSError as error:
                lines.append(f"{what}: {_unusable(error)}")
        elif not pids:
            lines.append(
                f"{what}: no process of this account has it (another account's would not show here)"
            )
        else:
            lines.append(f"{what}: held by (pid, parent, state, age, CPU time, command)")
            lines += _processes(pids)
    if found[TURN] and found[JOB] == []:
        lines.append(
            "no job is on the GPU: the turn is kept by the processes above, each for as long as its"
            " age (the first of a sequence may have waited before). A leftover is ended with:"
            " kill PID"
        )
    return "\n".join(lines)


def held() -> str | None:
    """None if descriptor 25 is the turn and has its lock, taking it if it was free."""
    try:
        turn, handed = _turn()
        if not handed:
            os.close(turn)
            return f"this process has no turn on descriptor {TURN_FD}"
        return None if _lock(turn) else NOT_OURS
    except OSError as error:
        return _unusable(error)


def run(command: list[str]) -> None:
    """Becomes `command` with the turn on descriptor 25, after waiting for it. Never returns."""
    try:
        os.close(_lock_dir(JOB))
        told = None
        while True:
            turn, handed = _turn()
            if handed and not _lock(turn):
                _refuse(NOT_OURS)
            if handed:
                break
            if os.environ.get(MARK):
                _refuse(LOST)
            if _lock(turn):
                break
            os.close(turn)
            if told is None or time.monotonic() - told >= REPEAT:
                told = time.monotonic()
                _say(2, f"{time.strftime('%H:%M:%S')} waiting for the GPU")
                with contextlib.suppress(Exception):
                    _say(2, report())
            time.sleep(POLL)
    except OSError as error:
        _refuse(_unusable(error))
    try:
        if turn != TURN_FD:
            os.dup2(turn, TURN_FD)
            os.close(turn)
        os.set_inheritable(TURN_FD, True)
    except OSError as error:
        if not handed:
            os.close(turn)  # so that this process is not a holder while it says why
        _refuse(f"the turn cannot be put on descriptor {TURN_FD}: {error}")
    if not (handed and os.environ.get(MARK)):
        os.environ[MARK] = str(os.getpid())
    ignored = [
        getattr(signal, name) for name in ("SIGPIPE", "SIGXFSZ", "SIGXFZ") if hasattr(signal, name)
    ]
    for number in ignored:  # Python ignores these, and the command must not inherit that
        signal.signal(number, signal.SIG_DFL)
    try:
        os.execvp(command[0], command)
    except (OSError, ValueError) as error:
        for number in ignored:  # still this program: its last message must not end it by SIGPIPE
            signal.signal(number, signal.SIG_IGN)
        missing = isinstance(error, FileNotFoundError | NotADirectoryError)
        _say(2, f"gpu_lock run: {command[0]}: {'not found' if missing else error}")
        raise SystemExit(127 if missing else 126) from None


GUARDS = tuple(
    f"if __name__ == '__main__':\n    {imported}\n    gpu_lock.require()"
    for imported in ("from . import gpu_lock", "import gpu_lock")
)


def guarded(path: str) -> bool:
    """Whether the first statement of the file, after its docstring and its __future__ import, is
    the guard: then nothing is imported before the locks are held."""
    import ast

    try:
        with open(path, encoding="utf-8") as file:
            tree = ast.parse(file.read())
        body = tree.body[ast.get_docstring(tree, clean=False) is not None :]
        if body and ast.unparse(body[0]).startswith("from __future__ import "):
            body = body[1:]
        return bool(body) and ast.unparse(body[0]) in GUARDS
    except Exception:  # unreadable, not Python, or too deep to parse or to compare: not guarded
        return False


USAGE = """usage: gpu_lock.py run COMMAND [ARGUMENT...]   wait for the turn, then become COMMAND
       gpu_lock.py held                          exit 0 inside a sequence that has the turn
       gpu_lock.py status                        who has the turn and who is the job
       gpu_lock.py guarded FILE...               per file: whether it starts with the guard"""


def main(argv: list[str]) -> int:
    try:
        return _main(argv)
    except KeyboardInterrupt:  # end by the signal itself, without a traceback
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGINT)
        return 130


def _main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[0] == "run":
        run(argv[1:])
    if argv == ["held"]:
        why = held()
        if why:
            _say(2, f"no GPU work: {why}")
        return NO_LOCK_EXIT if why else 0
    if argv == ["status"]:
        _say(1, report())
        return 0
    if len(argv) >= 2 and argv[0] == "guarded":
        for path in argv[1:]:
            _say(1, f"{'guard present' if guarded(path) else 'NOT GUARDED'}  {path}")
        return 0
    _say(2, USAGE)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
