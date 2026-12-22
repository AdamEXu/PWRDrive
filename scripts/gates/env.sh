# Source it, from bash or zsh, at the root of a clean checkout:  source scripts/gates/env.sh G-P0
# Sets GATE, MACHINE, RUN_ID, EVID and FX, or refuses and leaves all five unset. See gates/README.

unset GATE MACHINE RUN_ID EVID FX

_gate_refuse() {
    printf 'env.sh refuses: %s\n' "$1" >&2
    return 1
}

_gate_env() {
    local script="$1" gate="$2" root sha model machine changes hidden fx evidence run_id load
    case "$gate" in
        G-P0 | G1 | G2 | G3 | G-DS | G4 | G5 | G7 | G8) ;;
        *) _gate_refuse "'$gate' is not a gate. Use G-P0, G1, G2, G3, G-DS, G4, G5, G7 or G8"
           return 1 ;;
    esac
    if [ -n "${GIT_DIR:-}${GIT_WORK_TREE:-}${GIT_INDEX_FILE:-}" ]; then
        _gate_refuse "a GIT_ variable points git somewhere else: unset it"
        return 1
    fi
    if [ -n "${PYTHONPATH:-}${PYTEST_ADDOPTS:-}${PYTEST_PLUGINS:-}" ]; then
        _gate_refuse "PYTHONPATH, PYTEST_ADDOPTS or PYTEST_PLUGINS is set: the checks would run other code or fewer tests"
        return 1
    fi

    root=$(git -C "$(dirname "$script")" rev-parse --show-toplevel) || return 1
    if [ "$(pwd -P)" != "$root" ]; then
        _gate_refuse "run it at the root of its own checkout, $root"
        return 1
    fi
    sha=$(git rev-parse --verify HEAD) || return 1
    changes=$(git status --porcelain --untracked-files=all) || return 1
    if [ -n "$changes" ]; then
        _gate_refuse "the tree is not clean:
$(printf '%s\n' "$changes" | head -20)"
        return 1
    fi
    # Lower case or S: git was told not to look at these files, so `status` cannot see a change.
    hidden=$(git ls-files -v | grep '^[a-zS]')
    if [ -n "$hidden" ]; then
        _gate_refuse "git was told to ignore changes in tracked files (git update-index):
$(printf '%s\n' "$hidden" | head -20)"
        return 1
    fi

    model=$(sysctl -n hw.model) || return 1
    case "$model" in
        Mac15,8 | Mac15,9 | Mac15,10 | Mac15,11) machine=m3max ;;
        MacBookPro18,1 | MacBookPro18,3) machine=m1pro ;;
        *) _gate_refuse "'$model' is neither the M3 Max nor the M1 Pro"
           return 1 ;;
    esac

    fx="${PWRDRIVE_FIXTURES:-/Volumes/T9/pwrdrive-work/sim-restoration/fixtures/v1}"
    fx=$(CDPATH='' cd -- "$fx" 2>/dev/null && pwd -P) || {
        _gate_refuse "there is no fixture store at ${PWRDRIVE_FIXTURES:-/Volumes/T9/pwrdrive-work/sim-restoration/fixtures/v1}"
        return 1
    }
    evidence="${PWRDRIVE_EVIDENCE:-$(dirname "$(dirname "$fx")")/evidence}"
    run_id="$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short=7 HEAD)-$machine"
    mkdir -p "$evidence/$gate" || return 1
    evidence=$(CDPATH='' cd -- "$evidence/$gate" && pwd -P) || return 1
    if ! mkdir "$evidence/$run_id"; then
        _gate_refuse "$evidence/$run_id cannot be made new, and an evidence folder is never reused"
        return 1
    fi
    load=$(sysctl -n vm.loadavg | tr -d '{}' | xargs | tr ' ' ',')
    printf '{"gate": "%s", "run_id": "%s", "commit": "%s", "machine": "%s", "model": "%s", "root": "%s", "started": "%s", "load": [%s]}\n' \
        "$gate" "$run_id" "$sha" "$machine" "$model" "$root" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
        "$load" >"$evidence/$run_id/start.json" || return 1

    export GATE="$gate" MACHINE="$machine" RUN_ID="$run_id" EVID="$evidence/$run_id" FX="$fx"
    export PWRDRIVE_FIXTURES="$fx"
    printf '%s\n' "$gate run $run_id" "evidence: $EVID"
}

if [ -n "${BASH_VERSION:-}" ] && [ "${BASH_SOURCE[0]}" = "$0" ]; then
    _gate_refuse "source it, do not run it"
    exit 1
fi
case "${ZSH_VERSION:+${ZSH_EVAL_CONTEXT:-}}" in
    "" | *:file | *:file:*) ;;
    *) _gate_refuse "source it, do not run it"
       exit 1 ;;
esac

_gate_env "${BASH_SOURCE[0]:-$0}" "${1:-}"
