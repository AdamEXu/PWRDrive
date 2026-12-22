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

# The shell keeps fd 9 open through the EXIT trap. Its directory inode stays the same
# when the claim is removed, and the kernel drops the flock even after SIGKILL.
try_gpu_lock() {
    uv run --no-sync python -I -S - "$lock" "$1" "$claim" <<'PYTHON'
import fcntl
import os
import sys

try:
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit(75)

import re
import stat
import tempfile
import time
from pathlib import Path

path, label, claim = sys.argv[1:]
lock = Path(path)


def reclaimable(info):
    if not stat.S_ISREG(info.st_mode) or os.path.lexists(path + ".hold"):
        return False
    if not info.st_size:
        return time.time() - info.st_mtime >= 60
    previous = lock.read_bytes()
    match = re.fullmatch(re.escape(label.encode()) + rb" pid ([1-9][0-9]*), [^\n]+\n", previous)
    if not match:
        return False
    # Only legacy claims can have a live owner without the directory flock.
    if previous.endswith(b" [flock]\n"):
        return True
    try:
        os.kill(int(match[1]), 0)
    except ProcessLookupError:
        return True
    except (PermissionError, OverflowError, ValueError):
        pass
    return False


# Give a pre-flock launcher one polling interval to finish writing or clearing.
clearing = Path(path + ".clearing")
if clearing.is_dir():
    if time.time() - clearing.stat().st_mtime < 60:
        print(f"waiting for {clearing}")
        sys.exit(75)
    clearing.rmdir()

try:
    info = lock.lstat()
except FileNotFoundError:
    pass
else:
    if not reclaimable(info):
        sys.exit(75)
    lock.unlink()

with tempfile.NamedTemporaryFile(dir=lock.parent) as pending:
    pending.write((claim + "\n").encode())
    pending.flush()
    try:
        os.link(pending.name, lock)
    except FileExistsError:
        sys.exit(75)
PYTHON
}

take_gpu_lock() {
    label="${2:-driving}: $1"
    claim="$label pid $$, $(date) [flock]"
    trap 'exit 1' INT TERM HUP
    while :; do
        exec 9<"${lock%/*}" || exit 1
        if try_gpu_lock "$label"; then
            trap 'release_gpu_lock $?' EXIT
            return
        else
            status=$?
        fi
        exec 9<&-
        [ "$status" -eq 75 ] || exit "$status"
        say "waiting for the GPU lock: $(cat "$lock" 2>/dev/null)"
        sleep 60
    done
}

release_gpu_lock() {
    [ "$(cat "$lock" 2>/dev/null)" = "$claim" ] || return
    if [ "$1" -eq 0 ] && [ -e "$lock.hold" ]; then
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
