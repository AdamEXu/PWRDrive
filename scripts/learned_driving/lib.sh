# Sourced by the train_*.sh scripts, from the repository root.

say() { echo "$(date +%T) $*"; }

# Command lines of python or uv running the bumper detector's trainer (train/train.py) or any trainer
# in learned_driving (train, train_2026, train_v4, train_v6, ..., arena_train, human_train, ...), as
# a module or a file. An editor or pager on one of those files is not one.
_name='([a-z0-9_]+_)?train(_v[0-9]+|_2026)?'
_job="(-m pwrdrive\\.learned_driving\\.$_name|([^ ]*/)?learned_driving/$_name\\.py|(([^ ]*/)?train/)?train\\.py)"
_python='([^ ]*/)?[Pp]ython[0-9.]*( -[XW] ?[^ ]+| -[BbdEhiIOPqRsSuvx]+)*'
_uv='([^ ]*/)?uv run( -[^ ]+| (-p|--(python|extra|group|with|project|directory|package|env-file)) [^ ]+)*'
TRAINERS="^($_python|$_uv( $_python)?) $_job( |\$)"

# Bad options (argparse's 2), mirror.STALE_EXIT, mirror.UNVERIFIED_EXIT and mirror.CONFLICT_EXIT:
# the trainer refused, and starting it again would refuse again.
REFUSED='2 3 4 5'

# The scripts that train and then pick a driver always use the run main in the default folder, where
# the picker reads it.
refuse_another_run() {
    for option; do
        case $option in
            --run|--run=*|--out|--out=*)
                say "$option: this script always trains and picks the run main"
                exit 2 ;;
        esac
    done
}

# A script owns the GPU while $lock holds its claim, the line that ends in [flock]. A claim is dead,
# and any script may replace it, when nothing holds the folder's flock, the process it names is gone
# and there is no $lock.hold. A claim without [flock], from an older launcher, is replaced by the same
# script only. Every other lock file is waited for until someone deletes it, an empty one too, so a
# person reserves the GPU by making the file:
#   (set -C; echo "reserved: NAME" > /Volumes/T9/pwrdrive-work/GPU_LOCK_DRIVING)
# which fails if the GPU is already taken.
#
# The shell keeps fd 9 open through the EXIT trap. Its directory inode stays the same
# when the claim is removed, and the kernel drops the flock even after SIGKILL.
try_gpu_lock() {
    uv run --no-sync python -I -S - "$lock" "$label" "$claim" "$$" <<'PYTHON'
import fcntl
import os
import sys

try:
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit(75)

import re
import stat
import subprocess
import time
from pathlib import Path

path, label, claim, shell = sys.argv[1:]
lock = Path(path)


def start_time(pid):
    """None if the process is gone, "unknown" if it is there and its start cannot be read."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except (PermissionError, OverflowError):
        pass
    try:
        if sys.platform == "linux":
            # ps derives a start time from the wall clock here, so it moves when the clock is set.
            fields = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
            state, start = fields[0], fields[19]
            start += " in boot " + Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        else:
            shown = subprocess.run(
                ["ps", "-o", "stat=", "-o", "lstart=", "-p", str(pid)],
                env={"PATH": os.environ["PATH"], "LC_ALL": "C", "TZ": "UTC0"},
                capture_output=True, text=True, check=True,
            ).stdout
            state, start = shown.strip().split(maxsplit=1)
            start += " UTC"
    except (OSError, ValueError, IndexError, subprocess.CalledProcessError):
        return "unknown"
    return None if state[0] in "ZX" else start


def gone(pid, recorded):
    now = start_time(int(pid))
    return now is None or ("unknown" not in (now, recorded) and now != recorded)


# A free flock does not prove a [flock] claim dead: after the disk drops out and comes back, its
# owner still holds the flock of the old mount.
def dead(text):
    match = re.fullmatch(r".+ pid ([1-9][0-9]*), .+?(?:, started (.+))? \[flock\]\n", text)
    if match:
        return gone(match[1], match[2] or "unknown")
    match = re.fullmatch(re.escape(label) + r" pid ([1-9][0-9]*), .+\n", text)
    return bool(match) and gone(match[1], "unknown")


# Give a pre-flock launcher one polling interval to finish clearing.
clearing = Path(path + ".clearing")
try:
    if clearing.is_dir():
        if time.time() - clearing.stat().st_mtime < 60:
            print(f"waiting for {clearing}")
            sys.exit(75)
        clearing.rmdir()
except FileNotFoundError:
    pass

try:
    # The hold is looked at last: a script that succeeds makes it before it ends.
    if (
        not stat.S_ISREG(lock.lstat().st_mode)
        or not dead(lock.read_text("utf-8", "replace"))
        or os.path.lexists(path + ".hold")
    ):
        sys.exit(75)
    lock.unlink()
except FileNotFoundError:
    pass

# One left by a crash can be a second link to a claim, so it is unlinked and never written to.
pending = Path(path + ".pending")
pending.unlink(missing_ok=True)
try:
    with pending.open("x") as file:
        file.write(f"{claim}, started {start_time(int(shell))} [flock]\n")
        file.flush()
        os.fsync(file.fileno())
    os.link(pending, lock)
except FileExistsError:
    sys.exit(75)
finally:
    pending.unlink(missing_ok=True)
os.fsync(9)
PYTHON
}

# Set to 1 by a script whose hold is to outlive a failure too.
keep_hold=

take_gpu_lock() {
    label="${2:-driving}: $1"
    claim="$label pid $$, $(date)"
    # Before the lock is taken: a signal that arrives meanwhile is handled once the claim is there.
    trap 'release_gpu_lock $?' EXIT
    trap 'release_gpu_lock 1; exit 1' INT TERM HUP
    while :; do
        exec 9<"${lock%/*}" || exit 1
        try_gpu_lock
        status=$?
        if [ "$status" -eq 0 ]; then
            owns_gpu_lock && return
            say "taking the GPU lock reported success, but $lock is not this script's; not training"
            exit 1
        fi
        exec 9<&-
        [ "$status" -eq 75 ] || exit "$status"
        if [ -f "$lock" ] && [ ! -s "$lock" ]; then
            say "waiting for the GPU lock: $lock is empty, so reserved by hand; delete it to free the GPU"
        else
            say "waiting for the GPU lock: $(cat "$lock" 2>/dev/null)"
        fi
        sleep 60
    done
}

owns_gpu_lock() {
    case $(cat "$lock" 2>/dev/null) in
        "$claim, started "*" [flock]") return 0 ;;
    esac
    return 1
}

release_gpu_lock() {
    trap '' INT TERM HUP
    owns_gpu_lock || return
    if [ -e "$lock.hold" ] && { [ "$1" -eq 0 ] || [ -n "$keep_hold" ]; }; then
        say "lock kept for the evaluation; delete $lock and $lock.hold after it"
    else
        rm -f "$lock.hold" "$lock"
        say "lock released"
    fi
}

# Run a trainer; after a crash run it again with --resume, up to 5 runs in all.
train_with_retries() {
    "$@"
    code=$?
    tries=1
    while [ $code -ne 0 ]; do
        case " $REFUSED " in
            *" $code "*) say "trainer refused (exit $code); not retrying"; return $code ;;
        esac
        [ $tries -ge 5 ] && return 1
        say "trainer stopped (exit $code); resuming from its checkpoint in ${RETRY_WAIT:-20} s"
        sleep "${RETRY_WAIT:-20}"
        "$@" --resume
        code=$?
        tries=$((tries + 1))
    done
}
