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

# Wait for the GPU lock and take it for the script named $1 ("BRANCH SCRIPT"). It goes with this
# shell, except that a run that succeeds leaves it in place while $lock.hold exists, for an
# evaluation; delete both after that. A lock whose script was killed is taken over by the next run
# of the same script; any other is waited for.
take_gpu_lock() {
    claim="driving: $1 pid $$, $(date)"
    trap 'release_gpu_lock $?' EXIT
    trap 'exit 1' INT TERM HUP
    # noclobber creates the file with O_EXCL: of several scripts only one can.
    until (set -C; echo "$claim" > "$lock") 2>/dev/null; do
        clear_dead_lock "$1" && continue
        say "waiting for the GPU lock: $(cat "$lock" 2>/dev/null)"
        [ ! -d "$lock.clearing" ] || say "$lock.clearing is there; delete it if no script is starting"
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

# One script at a time, or a second one could delete the lock that the first took meanwhile.
clear_dead_lock() (
    trap '' INT TERM HUP
    mkdir "$lock.clearing" 2>/dev/null || exit 1
    lock_is_dead "$1" && rm "$lock"
    cleared=$?
    rmdir "$lock.clearing"
    exit $cleared
)

# The hold is looked at last: a script that succeeds makes it before it ends.
lock_is_dead() {
    pid=$(sed -n "s|^driving: $1 pid \([0-9][0-9]*\),.*|\1|p" "$lock" 2>/dev/null)
    [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null && [ ! -e "$lock.hold" ]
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
