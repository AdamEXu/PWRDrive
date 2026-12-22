# Sourced by the train_*.sh scripts, from the repository root.

say() { printf '%s %s\n' "$(date +%T)" "$*"; }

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

# One training run at a time has the GPU: the one whose launcher holds the flock on $gpu. The launcher
# takes it on fd 9 and its trainer inherits it, so the kernel frees it when the last of them is gone,
# however they end. $gpu is a folder of the machine itself, at the same path on macOS and Linux and
# for every checkout and account. Only root can replace it, nothing cleans it, and it needs no file.
#
# $lock, on the T9, does not decide which of these launchers trains. It tells people, the bumper queue
# and launchers from before the flock that the GPU is taken, and it is how they take it:
#   a claim, "launcher: ...": written while holding the flock and removed at the end. With the flock
#     free it is a leftover, which the next launcher takes over, unless $lock.hold keeps it for an
#     evaluation; delete both files after that.
#   a reservation, made by a person, which fails if the GPU is taken, and ended by deleting it:
#       (set -C; echo "reserved: NAME" > /Volumes/T9/pwrdrive-work/GPU_LOCK_DRIVING)
#   anything else, an older launcher's claim or an empty file too: waited for until it is deleted,
#     because nothing shows from here that its owner is gone.
gpu=/usr

# The disk can stall, so a child does what touches it and is given up on after 10 s. It keeps fd 9
# until its last call returns, so even a late unlink happens under the flock.
gpu_lock_py='
import fcntl
import glob
import os
import re
import select
import shlex
import signal
import stat
import sys
import time

action, lock, claim, keep = sys.argv[1:]
hold = lock + ".hold"
OK, WAIT = 0, 75


def opened(flags):
    # Neither a FIFO nor a link to one may block this.
    fd = os.open(lock, flags | os.O_NOFOLLOW | os.O_NONBLOCK)
    return os.fdopen(fd, "r+b" if flags & os.O_RDWR else "rb", buffering=0)


def text_of(file):
    if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
        return "not a regular file"
    return file.read(1000).decode("utf-8", "replace")


def take():
    try:
        file = opened(os.O_RDWR)
    except FileNotFoundError:
        return publish()
    except OSError as error:
        return foreign(error.strerror)
    with file:
        text = text_of(file)
        if text == claim:
            return None
        if text.startswith("reserved: "):
            return f"{text!a}, reserved by hand; when that is over: {clear()}"
        if not re.match(r"launcher: \w+: .+ pid \d+, .+\n", text):
            return foreign(text)
        if os.path.lexists(hold):
            return f"{text!a}, kept for an evaluation; after it: {clear()}"
        # Written over, not deleted: if the path has another file by now, that one is left alone.
        file.seek(0)
        file.write(claim.encode())
        file.truncate()
        os.fsync(file.fileno())
        if not os.path.samestat(os.fstat(file.fileno()), os.lstat(lock)):
            return f"{lock} was replaced"
    return None


def clear():
    return "rm " + " ".join(shlex.quote(path) for path in (hold, lock) if os.path.lexists(path))


def foreign(what):
    return f"{lock} is no claim of these scripts ({what!a}); if nothing uses the GPU: {clear()}"


def publish():
    for left in glob.glob(glob.escape(lock) + ".*.pending"):
        os.unlink(left)
    pending = f"{lock}.{os.getpid()}-{time.time_ns()}.pending"
    with open(pending, "x") as file:
        file.write(claim)
        file.flush()
        os.fsync(file.fileno())
    try:
        os.link(pending, lock)
    finally:
        os.unlink(pending)


def release():
    try:
        with opened(os.O_RDONLY) as file:
            if text_of(file) != claim:
                return None
    except OSError as error:
        return None if isinstance(error, FileNotFoundError) else f"{lock} is left as it is: {error}"
    if keep and os.path.lexists(hold):
        return f"lock kept for the evaluation; delete {lock} and {hold} after it"
    for path in (hold, lock):
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
    return "lock released"


def holder():
    try:
        with opened(os.O_RDONLY) as file:
            return f"another launcher or its trainer has it: {text_of(file)!a}"
    except OSError:
        return "another launcher or its trainer has it"


if action == "take":
    try:
        fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        action = "look"

answers, answer = os.pipe()
child = os.fork()
if child == 0:
    os.dup2(answer, 1)
    os.close(answer)
    os.close(answers)
    try:
        said = {"take": take, "look": holder, "release": release}[action]()
    except OSError as error:
        said = str(error)
    if said:
        print(said)
    sys.exit(WAIT if said and action != "release" else OK)

os.close(answer)
if select.select([answers], [], [], 10)[0]:
    print(os.read(answers, 8000).decode(), end="")
    sys.exit(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]))
os.kill(child, signal.SIGKILL)
print(f"the disk of {lock} does not answer")
sys.exit(WAIT)
'

gpu_lock() { "$python" -I -S -c "$gpu_lock_py" "$1" "$lock" "$claim
" "$2"; }

# What the lock cannot see: a trainer started by hand, by the bumper queue or by an older launcher that
# is gone, and a Blender render.
another_job() {
    finds "$TRAINERS" "another trainer" && return
    [ -z "$render_wait" ] || [ "$rendered" -lt "$render_wait" ] || return 1
    finds 'MacOS/Blender (-b|--background)' "a Blender render" || return 1
    rendered=$((rendered + 30))
}

finds() {
    pgrep -f "$1" >/dev/null && found=0 || found=$?
    case $found in
        0) why="$2 to finish" ;;
        1) return 1 ;;
        *) why="pgrep to work, which would show other GPU jobs" ;;
    esac
}

# Set by a script that waits only so many seconds for a render, and one whose hold is to outlive a
# failure too.
render_wait=
keep_hold=

# Returns with the GPU locked, for the script named $1 ("BRANCH SCRIPT"). Nothing waits between the
# last look at everything and the return.
take_gpu_lock() {
    claim="launcher: ${2:-driving}: $1 pid $$, $(LC_ALL=C date)"
    rendered=0
    python=$(uv run --no-sync python -I -S -c 'import sys; print(sys.executable)') || python=
    [ -x "$python" ] || { say "uv finds no python to take the GPU lock with; not training"; exit 1; }
    exec 9<"$gpu" || exit 1
    # Before the lock is taken: a signal that arrives meanwhile is handled once the claim is there.
    trap 'release_gpu_lock $?' EXIT
    trap 'release_gpu_lock 1; exit 1' INT TERM HUP
    while :; do
        why=$(gpu_lock take '') && status=0 || status=$?
        case $status in
            0) another_job || return 0 ;;
            75) why="the GPU lock: $why" ;;
            *) exit "$status" ;;
        esac
        say "waiting for $why"
        sleep 30
    done
}

release_gpu_lock() {
    trap '' INT TERM HUP
    [ "$1" -ne 0 ] || keep_hold=1
    why=$(gpu_lock release "$keep_hold") || :
    trap - INT TERM HUP
    [ -z "$why" ] || say "$why"
}

# Run a trainer to its exit code. Reading fd 7 to its end waits for every process that inherited it:
# without that a retry could join a python that outlived its uv.
run_trainer() {
    { code=$("$@" 7>&1 >&8 8>&- && echo 0 || echo $?); } 8>&1
    return "${code:-1}"
}

# Run a trainer; after a crash run it again with --resume, up to 5 runs in all.
train_with_retries() {
    tries=1 resume=
    until run_trainer "$@" $resume; do
        code=$?
        case " $REFUSED " in
            *" $code "*) say "trainer refused (exit $code); not retrying"; return $code ;;
        esac
        [ $tries -lt 5 ] || return 1
        say "trainer stopped (exit $code); resuming from its checkpoint in ${RETRY_WAIT:-20} s"
        sleep "${RETRY_WAIT:-20}"
        tries=$((tries + 1)) resume=--resume
    done
}
