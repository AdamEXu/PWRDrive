#!/usr/bin/env bash
# A-RT-0, a measurement: scripts/gates/a_rt_0.sh EVID [--ticks N]
# Times the loop of a22e8e9 for 15,000 ticks in each of four ways, one after the other, about 25
# minutes: boxes or CAD, without or with the window (dummy video driver, nothing opens on the desktop).
# scripts/rt_baseline.py, the only file laid over the export, says what is timed and checks that the
# rest is a22e8e9. Writes EVID/rt0_<machine>_<box|cad>_<nowin|win>.csv and nothing else there.
set -u
BASELINE=a22e8e9

fail() { echo "a_rt_0.sh: NOT MEASURED: $*"; exit 1; }

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P) || exit 1
evid="${1:-}" ticks=15000
[ -d "$evid" ] || fail "no evidence folder '$evid'"
evid=$(cd "$evid" && pwd -P) || exit 1
case "$#:${2:-}" in
    1:) ;;
    3:--ticks) ticks="$3" ;;
    *) fail "usage: a_rt_0.sh EVID [--ticks N]" ;;
esac
case "$(sysctl -n hw.model)" in
    Mac15,8 | Mac15,9 | Mac15,10 | Mac15,11) machine=m3max ;;
    MacBookPro18,1 | MacBookPro18,3) machine=m1pro ;;
    *) fail "this is neither the M3 Max nor the M1 Pro" ;;
esac
for old in "$evid"/rt0_*; do
    [ ! -e "$old" ] || fail "$old exists, evidence is never overwritten"
done
[ -d "$root/assets/build" ] || fail "no CAD assets in $root/assets/build: run make assets"
cd "$root" || exit 1
python=$(uv run python -c 'import sys; print(sys.executable)') || fail "no python"

scratch=$(mktemp -d "${TMPDIR:-/tmp}/a_rt_0.XXXXXX") || exit 1
scratch=$(cd "$scratch" && pwd -P)
trap 'rm -rf "$scratch"' EXIT
export_="$scratch/export"
mkdir "$export_"
git archive "$BASELINE" | tar -x -C "$export_" || fail "cannot export $BASELINE"
cp scripts/rt_baseline.py "$export_/scripts/" || fail "cannot lay the harness over the export"
ln -s "$root/assets/build" "$export_/assets/build"
cd "$export_" || exit 1
unset PYTHONPATH
export SDL_VIDEODRIVER=dummy PYTHONDONTWRITEBYTECODE=1

missing=0
for build in box cad; do
    for way in nowin win; do
        window=--window
        [ "$way" = win ] || window=--no-window
        name="rt0_${machine}_${build}_${way}"
        # -a: the timers macOS gives an application. Without it they are those of whatever started the
        # gate, and under a program in the background the wait for 50 Hz lasts up to half as long again.
        taskpolicy -a "$python" scripts/rt_baseline.py --config configs/battleroom.toml \
            --build "$build" "$window" --ticks "$ticks" --out "$evid/$name.csv" \
            --repo "$root" --source-commit "$BASELINE" 2>&1 ||
            { echo "a_rt_0.sh: NOT MEASURED: $name"; missing=1; }
    done
done
exit "$missing"
