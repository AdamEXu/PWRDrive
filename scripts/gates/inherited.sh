#!/usr/bin/env bash
# A-BASE-0b: scripts/gates/inherited.sh EVID
# The box golden sessions, run on the simulator of a22e8e9 with only this branch's tests/ and
# scripts/ laid over it, and run on this branch, both equal tests/golden on every tick of every
# stream. Logs and the export's hashes go to EVID/inherited/.
set -u
BASELINE=a22e8e9

fail() { echo "inherited.sh: FAIL: $*"; exit 1; }

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P) || exit 1
evid="${1:-}"
[ -d "$evid" ] || fail "no evidence folder '$evid'"
out="$(cd "$evid" && pwd -P)/inherited"
mkdir "$out" || fail "$out exists, evidence is never overwritten"
cd "$root" || exit 1
python=$(uv run python -c 'import sys; print(sys.executable)') || fail "no python"

scratch=$(mktemp -d "${TMPDIR:-/tmp}/inherited.XXXXXX") || exit 1
scratch=$(cd "$scratch" && pwd -P)
trap 'rm -rf "$scratch"' EXIT
export_="$scratch/export"
mkdir "$export_"
git archive "$BASELINE" | tar -x -C "$export_" || fail "cannot export $BASELINE"

rm -rf "$export_/tests" "$export_/scripts"
git ls-files -z --cached --others --exclude-standard -- tests scripts >"$scratch/laid"
tar --null -T "$scratch/laid" -cf "$scratch/laid.tar" || fail "cannot copy tests/ and scripts/"
tar -x -C "$export_" -f "$scratch/laid.tar" || fail "cannot copy tests/ and scripts/"

# The export's own hashes, computed by git from the files as they are now, in a throwaway index.
hashes() {
    (
        GIT_DIR=$(git rev-parse --absolute-git-dir) || exit 1
        GIT_ALTERNATE_OBJECT_DIRECTORIES="$(git rev-parse --path-format=absolute --git-path objects)"
        GIT_OBJECT_DIRECTORY="$scratch/objects" GIT_INDEX_FILE="$scratch/index" GIT_WORK_TREE="$export_"
        export GIT_DIR GIT_ALTERNATE_OBJECT_DIRECTORIES GIT_OBJECT_DIRECTORY GIT_INDEX_FILE GIT_WORK_TREE
        mkdir -p "$scratch/objects"
        cd "$export_" && git add --force --all . && git ls-tree "$(git write-tree)"
    )
}
hashes >"$scratch/after" || fail "cannot hash the export"
names='	(tests|scripts)$'
git ls-tree "$BASELINE" | grep -Ev "$names" >"$out/tree_baseline.txt"
grep -Ev "$names" "$scratch/after" >"$out/tree_export.txt"
grep -q '	pwrdrive$' "$out/tree_export.txt" || fail "the export has no pwrdrive/"
diff "$out/tree_baseline.txt" "$out/tree_export.txt" ||
    fail "the exported tree is not $BASELINE's outside tests/ and scripts/"
echo "pwrdrive/ of the export: $(grep '	pwrdrive$' "$out/tree_export.txt"), the hash of $BASELINE's"
[ ! -d "$root/assets/build" ] || ln -s "$root/assets/build" "$export_/assets/build"

sessions=$("$python" - "$root/tests" <<'PYTHON'
import sys, tomllib
from pathlib import Path

tests = Path(sys.argv[1])
scripted = {}
for path in tests.glob("scenarios/golden_*.toml"):
    scenario = tomllib.loads(path.read_text())
    scripted[scenario["id"]] = scenario["ticks"]
captured = {}
for path in tests.glob("golden/*/box/*.toml"):
    captured[path.stem] = tomllib.loads(path.read_text())["ticks"]
if not captured or scripted != captured:
    sys.exit(f"scenarios and box goldens differ: {scripted} against {captured}")
print("\n".join(f"{name} {ticks}" for name, ticks in sorted(captured.items())))
PYTHON
) || fail "tests/scenarios and tests/golden do not hold the same sessions"

only=()
while read -r name _; do only+=("$name:box"); done <<<"$sessions"

run_in() {
    local tree="$1" log="$2"
    shift 2
    (
        cd "$tree" || exit 1
        export PYTHONPATH="$tree" PYTHONDONTWRITEBYTECODE=1
        unset PYTEST_ADDOPTS PYTEST_PLUGINS PWRDRIVE_GOLDEN_FULL
        from=$("$python" -c 'import pwrdrive; print(pwrdrive.__file__)')
        [ "$from" = "$tree/pwrdrive/__init__.py" ] || { echo "pwrdrive comes from $from"; exit 1; }
        "$python" "$@"
    ) >"$log" 2>&1
}

for which in export branch; do
    tree="$root"
    [ "$which" = branch ] || tree="$export_"
    log="$out/$which.log"
    run_in "$tree" "$log" scripts/golden_capture.py check --only "${only[@]}" || {
        cat "$log"
        fail "the $which does not reproduce tests/golden"
    }
    while read -r name ticks; do
        grep -A3 -F "$name (box) at " "$log" | grep -qx "   equal on all $ticks ticks" ||
            { cat "$log"; fail "the $which did not compare $name over its $ticks ticks"; }
        echo "$which: $name: 0 of $ticks ticks differ"
    done <<<"$sessions"
done

run_in "$export_" "$out/activity.log" -m pytest -q --no-skips -p no:cacheprovider -o addopts= \
    tests/test_golden_session.py -k "test_g_ and not cad" ||
    { tail -40 "$out/activity.log"; fail "a session of the export did not do what it is for"; }
echo "activity of the export's sessions: $(tail -1 "$out/activity.log")"
echo "inherited.sh: PASS"
