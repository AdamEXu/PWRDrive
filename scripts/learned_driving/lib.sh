# Sourced by the train_*.sh scripts, from the repository root.

say() { echo "$(date +%T) $*"; }

# Command lines of python or uv running the bumper detector's trainer (train/train.py) or a driving
# or defense trainer (train, train_2026, train_v4, train_v6, ..., arena_train, human_train,
# defense_train), as a module or a file. An editor or pager on one of those files is not one.
_name='(arena_|defense_|human_)?train(_v[0-9]+|_2026)?'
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

# Run a trainer; after a crash run it again with --resume, up to 5 runs in all. Set RESUME_OPTION
# empty for a trainer that resumes by itself and has no such option.
RESUME_OPTION=--resume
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
        "$@" $RESUME_OPTION
        code=$?
        tries=$((tries + 1))
    done
}
