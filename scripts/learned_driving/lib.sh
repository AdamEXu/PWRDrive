# Sourced by the train_*.sh scripts, from the repository root.

say() { echo "$(date +%T) $*"; }

# The bumper detector's trainer and every driving or defense trainer (train, train_2026,
# train_v4, train_v6, ..., arena_train, human_train, defense_train) run as a module or a file.
TRAINERS='train/train\.py|learned_driving[./](arena_|defense_|human_)?train(_v[0-9]+|_2026)?(\.py)?( |$)'

# mirror.STALE_EXIT and mirror.UNVERIFIED_EXIT: the trainer refused to start, and starting it
# again would refuse again.
REFUSED='3 4'

# Run a trainer; after a crash run it again with --resume, up to 5 runs in all.
train_with_retries() {
    "$@"
    code=$?
    tries=1
    while [ $code -ne 0 ]; do
        case " $REFUSED " in
            *" $code "*) say "trainer refused to start (exit $code); not retrying"; return $code ;;
        esac
        [ $tries -ge 5 ] && return 1
        say "trainer stopped (exit $code); resuming from its checkpoint in ${RETRY_WAIT:-20} s"
        sleep "${RETRY_WAIT:-20}"
        "$@" --resume
        code=$?
        tries=$((tries + 1))
    done
}
