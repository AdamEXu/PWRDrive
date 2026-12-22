"""The trainer's side of the GPU lock that scripts/learned_driving/lib.sh describes: before its
first GPU work a trainer makes sure that it holds the flock itself, whatever its launcher and the
programs between them did."""

from __future__ import annotations

import fcntl
import os
import stat
import sys

GPU = "/usr"
# As run_trainer in lib.sh hands them down: the flock, and the pipe that a retry waits on.
LOCK_FD, DONE_FD = 9, 7
BY_HAND = "PWRDRIVE_GPU_BY_HAND"
# lib.sh does not retry it. The other refusals are argparse's 2 and those of mirror, 3 to 5.
NO_LOCK_EXIT = 6


def _refuse(message: str) -> None:
    print(f"not training: {message}", file=sys.stderr, flush=True)
    raise SystemExit(NO_LOCK_EXIT)


def _missing() -> str | None:
    """What of the launcher's lock did not reach this process, if anything."""
    try:
        if not os.path.samestat(os.fstat(LOCK_FD), os.stat(GPU)):
            return f"file descriptor {LOCK_FD} is not {GPU}"
        # Succeeds if this descriptor holds the lock already, and fails if any other does.
        fcntl.flock(LOCK_FD, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not stat.S_ISFIFO(os.fstat(DONE_FD).st_mode):
            return f"file descriptor {DONE_FD} is not the launcher's pipe"
    except OSError as error:
        return f"no lock on file descriptor {LOCK_FD} or no pipe on {DONE_FD}: {error}"
    return None


def require() -> None:
    """Returns with the GPU lock held until this process ends, or ends it with NO_LOCK_EXIT."""
    if {"-h", "--help"} & set(sys.argv[1:]):
        return
    missing = _missing()
    if missing is None:
        return
    if os.environ.get(BY_HAND) != "1":
        _refuse(
            f"the GPU lock of a launcher did not reach this trainer ({missing}). Start it with a "
            f"script of scripts/learned_driving, or by hand with {BY_HAND}=1, which takes the lock "
            "itself"
        )
    fd = os.open(GPU, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        _refuse(
            f"{BY_HAND}=1, but another process holds the GPU lock on {GPU}; "
            "sh scripts/learned_driving/gpu_lock_doctor.sh shows which"
        )
    print(f"{BY_HAND}=1: started by hand, holding the GPU lock on {GPU} itself", flush=True)
