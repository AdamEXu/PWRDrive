# Sourced by the train_*.sh scripts, from the repository root.

say() { printf '%s %s\n' "$(date +%T)" "$*"; }

# Command lines of this project's trainers: a module of learned_driving (train, train_2026, train_v4,
# ..., arena_train, human_train, ...) run by python or uv, and the bumper detector's train/train.py
# with the options that it requires. A folder may have spaces in its name.
_dir='(/([^ ]| [^-/ ])*/|([^ /]+/)*)'
_name='([a-z0-9_]+_)?train(_v[0-9]+|_2026)?'
_job="(-m pwrdrive\\.learned_driving\\.$_name( |\$)|(${_dir}train/)?train\\.py [^- ][^ ]*( .*)?( --epochs[ =].* --project[ =]| --project[ =].* --epochs[ =]))"
_python="${_dir}[Pp]ython[0-9.]*( -[XW] ?[^ ]+| -[BbdEhiIOPqRsSuvx]+)*"
_uv="${_dir}uv run( -[^ ]+| (-p|--(python|extra|group|with|project|directory|package|env-file)) [^ ]+)*"
TRAINERS="^($_python|$_uv( $_python)?) $_job"

# Bad options (argparse's 2), mirror.STALE_EXIT, mirror.UNVERIFIED_EXIT, mirror.CONFLICT_EXIT and
# gpu_lock.NO_LOCK_EXIT: the trainer refused, and starting it again would refuse again.
REFUSED='2 3 4 5 6'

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
# however they end. The trainer checks that it did inherit it (pwrdrive/learned_driving/gpu_lock.py),
# and one started by hand takes it itself. $gpu is a folder of the machine itself, at the same path on
# macOS and Linux and for every checkout and account. Only root can replace it, nothing cleans it, and
# it needs no file.
#
# $lock, on the T9, does not decide which of these launchers trains. It tells people, the bumper queue
# and launchers from before the flock that the GPU is taken, so no launcher trains without a complete
# claim there, and it is how they take it. A trainer started by hand neither makes nor reads one.
#   a claim, one line "launcher: ...": published while holding the flock and removed at the end. With
#     the flock free it is a leftover, which the next launcher replaces.
#   a claim with a second line "evaluation: ...": its run is over and an evaluation has the GPU.
#   a reservation, made by a person, which fails if the GPU is taken:
#       (set -C; echo "reserved: NAME" > /Volumes/T9/pwrdrive-work/GPU_LOCK_DRIVING)
#   anything else, an older launcher's claim or an empty file too: nothing shows from here that its
#     owner is gone.
# All but a leftover are waited for until gpu_lock_clear.sh, with the codes that the wait prints, or a
# person deletes them.
#
# $lock.hold keeps the lock for an evaluation. One that only says "requested: NAME" asks the next run
# that succeeds to keep it (any run of the defense script):
#       (set -C; echo "requested: NAME" > /Volumes/T9/pwrdrive-work/GPU_LOCK_DRIVING.hold)
# So does any hold made while a run trains. Every other hold, an empty one too, may be of an evaluation
# that lost its claim: no run starts beside it, and none deletes it.
gpu=/usr

# The disk can stall, so a child does what touches it and is given up on after 10 s. It keeps fd 9
# until its last call returns, so even a late unlink happens under the flock.
gpu_lock_py='
import collections
import fcntl
import glob
import hashlib
import os
import re
import select
import shlex
import signal
import stat
import subprocess
import sys
import time

action, gpu, lock, launcher, claim, *rest = sys.argv[1:]
folder, base = os.path.split(lock)
held = base + ".hold"
WAIT = 75
LEFTOVER = re.compile(r"launcher: \w+: [^\n]+ pid \d+, [^\n]+\n")
REQUEST = re.compile(r"requested: [^\n]+\n")
Seen = collections.namedtuple("Seen", "identity text")


def look(name):
    """None only if nothing is there. Whatever cannot be read in full is an OSError."""
    try:
        # Neither a FIFO nor a link to one may block this.
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=at)
    except FileNotFoundError:
        return None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise OSError(f"{name} is not a regular file; if nothing uses the GPU, remove it")
        data = os.read(fd, 8000)
        if len(data) != info.st_size:
            raise OSError(f"{name} could not be read in full")
    finally:
        os.close(fd)
    identity = info.st_ino, info.st_mtime_ns, data
    return Seen(identity, data.decode("utf-8", "replace"))


def code(name, seen):
    return hashlib.sha256(repr((name, seen.identity)).encode()).hexdigest()[:16]


def clearing(*names):
    codes = [code(name, seen) for name in names if (seen := look(name))]
    return " ".join(["sh", shlex.quote(script("gpu_lock_clear.sh")), *codes])


def script(name):
    return os.path.join(os.getcwd(), "scripts/learned_driving", name)


def write(fd, text):
    if os.write(fd, text.encode()) != len(text.encode()):
        raise OSError("the disk took only part of the claim")
    os.fsync(fd)


def publish(name, text):
    pending = f"{base}.{os.getpid()}-{time.time_ns()}.pending"
    fd = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644, dir_fd=at)
    try:
        try:
            write(fd, text)
        finally:
            os.close(fd)
        os.link(pending, name, src_dir_fd=at, dst_dir_fd=at)
    finally:
        os.unlink(pending, dir_fd=at)


def remove(name, seen):
    """Whether `name` was still what was seen and is gone. A rename takes whatever is there by now
    to a name that nobody else uses, so what is checked is what is deleted."""
    aside = f"{name}.{os.getpid()}-{time.time_ns()}.aside"
    try:
        os.rename(name, aside, src_dir_fd=at, dst_dir_fd=at)
        if look(aside) == seen:
            os.unlink(aside, dir_fd=at)
            return True
        restore(aside)
    except FileNotFoundError:
        pass
    return False


def restore(aside):
    name = aside.rsplit(".", 2)[0]
    try:
        os.link(aside, name, src_dir_fd=at, dst_dir_fd=at)
    except FileExistsError:
        if look(aside) != look(name):
            raise OSError(f"{aside} was at {name}, which is taken now") from None
    os.unlink(aside, dir_fd=at)


def refusal():
    """Why no run may start here, or None. Changes nothing."""
    hold, there = look(held), look(base)
    if hold and not REQUEST.fullmatch(hold.text):
        too = there and not there.text.startswith((claim, "reserved: "))
        return (
            f"{lock}.hold ({hold.text!a}) keeps it for an evaluation; when no evaluation uses the GPU: "
            + clearing(held, *([base] if too else []))
        )
    if there is None or there.text == claim or LEFTOVER.fullmatch(there.text):
        return None
    if there.text.startswith("reserved: "):
        return f"{there.text!a}, reserved by hand; when that is over: {clearing(base)}"
    if "\nevaluation: " in there.text:
        return f"{there.text!a}, kept for an evaluation; after it: {clearing(base)}"
    return (
        f"{lock} is no claim of these scripts ({there.text!a}); "
        f"if nothing uses the GPU: {clearing(base)}"
    )


def strays(ending):
    return sorted(n for n in os.listdir(at) if n.startswith(base + ".") and n.endswith(ending))


def take():
    for name in strays(".pending"):
        os.unlink(name, dir_fd=at)
    for name in strays(".aside"):
        restore(name)
    if why := refusal():
        return why
    hold, there = look(held), look(base)
    if there and there.text != claim:
        if not LEFTOVER.fullmatch(there.text) or not remove(base, there):
            return f"{lock} changed"
        there = None
    if there is None:
        publish(base, claim)
    if look(held) != hold or not os.path.samestat(os.fstat(at), os.stat(folder)):
        return f"{lock} changed"
    there = look(base)
    return None if there and there.text == claim else f"{lock} was replaced"


def mark(name, line, only=None):
    flags = os.O_RDWR | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(name, flags, dir_fd=at)
    try:
        if only is not None and os.read(fd, 8000).decode("utf-8", "replace") != only:
            raise OSError(f"{name} is not the claim of this script any more")
        write(fd, line)
    finally:
        os.close(fd)


def evaluate():
    line = f"evaluation: since {time.ctime()}, of {claim}"
    # Each line that lands, even in part, already keeps every launcher away.
    mark(base, line, only=claim)
    if look(held):
        mark(held, line)
    else:
        publish(held, line)
    there = look(base)
    return None if there and there.text == claim + line else f"{lock} was replaced"


def release():
    there = look(base)
    if there is None or not there.text.startswith(claim):
        return
    if there.text == claim and rest == ["keep"]:
        try:
            wanted = look(held)
        except OSError:
            wanted = True
        if wanted:
            if why := evaluate():
                return why
            there = look(base)
    if there and there.text != claim:
        print(f"lock kept for the evaluation; after it: {clearing(held, base)}")
        return
    if there and remove(base, there):
        print("lock released")
    hold = look(held)
    if hold and not REQUEST.fullmatch(hold.text):
        print(f"{lock}.hold stays, and no run starts beside it; to delete it: {clearing(held)}")


def openers():
    """The processes that hold the flock on $gpu; on macOS, where nothing tells, that could."""
    here = os.stat(gpu)
    if sys.platform != "linux":
        command = ["/usr/sbin/lsof", "-w", "-n", "-P", "-F", "pf", "--", gpu]
        found = subprocess.run(command, capture_output=True, text=True, timeout=5).stdout
        pids, pid = set(), 0
        for field in found.split():
            if field[0] == "p":
                pid = int(field[1:])
            elif field[1:].isdigit():
                pids.add(pid)
        return pids
    pids = set()
    for info in glob.glob("/proc/[0-9]*/fdinfo/*"):
        try:
            with open(info) as file:
                locked = "FLOCK" in file.read()
            if locked and os.path.samestat(os.stat(info.replace("/fdinfo/", "/fd/")), here):
                pids.add(int(info.split("/")[2]))
        except OSError:
            pass
    return pids


def holders():
    try:
        pids = openers()
        listed = subprocess.run(
            ["ps", "axww", "-o", "pid=,ppid=,command="],
            capture_output=True, encoding="utf-8", errors="replace", timeout=3,
        ).stdout
    except (OSError, subprocess.SubprocessError) as error:
        return f"by a process that could not be looked up ({error})"
    fields = (line.split(None, 2) for line in listed.splitlines())
    table = {int(pid): (int(parent), " ".join(command)) for pid, parent, *command in fields}

    def of_this_launcher(pid):
        while pid in table and pid > 1 and pid != int(launcher):
            pid = table[pid][0]
        return pid == int(launcher)

    shown = [
        f"pid {pid} ({table[pid][1][:300]})"
        for pid in sorted(pids)
        if pid in table and table[pid][0] not in pids and not of_this_launcher(pid)
    ]
    if not shown:
        return "by a process that cannot be seen from here"
    whose = "by " if sys.platform == "linux" else f"by one of those with {gpu} open: "
    return whose + ", ".join(shown)


def mounted():
    return os.open(folder, os.O_RDONLY | os.O_DIRECTORY)


def occupied():
    global at
    said = f"the kernel lock on {gpu} is held {holders()}"
    try:
        at = mounted()
        there = look(base)
    except OSError as error:
        return f"{said}; {lock}: {error}"
    return f"{said}; {lock} says {there.text!a}" if there else f"{said}, with no claim at {lock}"


def clear():
    names = [n for n in os.listdir(at) if n == base or n.startswith(base + ".")]
    found = {}
    for name in names:
        try:
            seen = look(name)
        except OSError:
            continue
        if seen:
            found[code(name, seen)] = name, seen
    if not rest or any(each not in found for each in rest):
        return (
            f"nothing deleted: {lock} or its hold is not what it was when that command was printed; "
            f"to see it now: sh {shlex.quote(script("gpu_lock_doctor.sh"))}"
        )
    for each in rest:
        name, seen = found[each]
        if not remove(name, seen):
            return f"{folder}/{name} changed just now and is left as it is"
        print(f"deleted {folder}/{name}: {seen.text!a}")


def free():
    fd = os.open(gpu, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    finally:
        os.close(fd)
    return True


def report():
    global at
    print(f"kernel lock on {gpu}: " + ("free" if free() else f"held {holders()}"))
    try:
        at = mounted()
        for name in sorted({base, held, *strays("")}):
            seen = look(name)
            print(f"{folder}/{name}: " + (f"{seen.text!a}" if seen else "nothing"))
        if left := strays(".aside"):
            print(f"the next run first puts back {left}")
        there = look(base)
        why = refusal()
    except OSError as error:
        there, why = None, f"{lock}: {error}"
    if why:
        print(f"with the kernel lock free, a new run would wait: {why}")
    else:
        taken = " and replace this leftover claim" if there else ""
        print(f"with the kernel lock free, a new run would start{taken}")


if action == "take":
    try:
        fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        action = "occupied"

answers, answer = os.pipe()
child = os.fork()
if child == 0:
    os.dup2(answer, 1)
    os.close(answer)
    os.close(answers)
    try:
        if action not in ("occupied", "report"):
            at = mounted()
        said = globals()[action]()
    except OSError as error:
        said = f"{lock}: {error}"
    if said:
        print(said)
    sys.exit(WAIT if said else 0)

os.close(answer)
said = b""
until = time.monotonic() + 10
while select.select([answers], [], [], max(0, until - time.monotonic()))[0]:
    piece = os.read(answers, 65536)
    if not piece:
        print(said.decode("utf-8", "replace"), end="")
        sys.exit(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]))
    said += piece
os.kill(child, signal.SIGKILL)
print(f"the disk of {lock} does not answer")
sys.exit(WAIT)
'

gpu_lock() {
    action=$1
    shift
    "$python" -I -S -c "$gpu_lock_py" "$action" "$gpu" "$lock" "$$" "$claim
" "$@"
}

# A courtesy, not what keeps two trainers apart: that is the flock, which this project's trainers check
# or take themselves. The search sees what cannot know the flock, if it runs already: the bumper queue,
# an older checkout's trainer whose launcher is gone, a Blender render. It misses one about to start.
another_job() {
    finds "$TRAINERS" "another trainer" && return
    [ -z "$render_wait" ] || [ "$rendered" -lt "$render_wait" ] || return 1
    finds 'MacOS/Blender (-b|--background)' "a Blender render" || return 1
    rendered=$((rendered + 30))
}

finds() {
    pids=$(pgrep -f "$1") && found=0 || found=$?
    case $found in
        0) why="$2 to finish: pid $(described $pids)" ;;
        1) return 1 ;;
        *) why="pgrep to work, which would show other GPU jobs" ;;
    esac
}

described() { ps -ww -o pid=,command= -p "$1" 2>/dev/null | sed 's/^ *//' | cut -c1-300; }

# Set by a script that waits only so many seconds for a render, and one whose hold is to outlive a
# failure too.
render_wait=
keep_hold=
released=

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
        why=$(gpu_lock take) && status=0 || status=$?
        case $status in
            0) another_job || return 0 ;;
            75) why="the GPU lock: $why" ;;
            *) exit "$status" ;;
        esac
        say "waiting for $why"
        sleep 30
    done
}

# Once, however many signals and exits ask for it.
release_gpu_lock() {
    trap '' INT TERM HUP
    [ -z "$released" ] || return 0
    released=1
    [ "$1" -ne 0 ] || keep_hold=1
    why=$(gpu_lock release ${keep_hold:+keep}) || :
    trap - INT TERM HUP
    [ -z "$why" ] || say "$why"
}

# For a run that is over: leaves the GPU to its evaluation, and fails with $why if it cannot.
keep_gpu_for_evaluation() { why=$(gpu_lock evaluate); }

# Run a trainer to its exit code. Reading fd 7 to its end waits for every process that inherited it:
# without that a retry could join a python that outlived its uv.
run_trainer() {
    { code=$("$@" 7>&1 >&8 8>&- && echo 0 || echo $?); } 8>&1
    return "${code:-1}"
}

# Run a trainer; after a crash run it again with $resume_option, up to 5 runs in all.
resume_option=--resume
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
        tries=$((tries + 1)) resume=$resume_option
    done
}
