#!/bin/bash
# Render seeds on a Mac that people are using: one Blender, low priority, few CPU threads, and a stop whenever the
# machine is on battery, short of memory or disk, or hot. It continues by itself when that clears; finished seeds are kept.
#   render/guarded.sh <Blender> <script.py> <threads> [render_set.py options]
cd "$(dirname "$0")/.." || exit 1
blender=$1 script=$2 threads=$3
shift 3

trouble() {
    pmset -g batt | grep -q "AC Power" || echo "on battery"
    sysctl -n vm.swapusage | awk '{ gsub("M", "", $6); if ($6 + 0 > 4096) print "swap " $6 "M" }'
    df -g /System/Volumes/Data | awk 'NR == 2 && $4 < 30 { print "disk " $4 "G" }'
    [ "$(notifyutil -g com.apple.system.thermalpressurelevel | awk '{ print $2 }')" = 0 ] || echo "thermal pressure"
}
others() { pgrep -f "MacOS/Blender (-b|--background)" | grep -vx "${job:-none}"; }

crashes=0
while [ $crashes -lt 5 ]; do
    until [ -z "$(trouble)" ] && [ -z "$(others)" ]; do
        echo "$(date +%T) WAIT $(trouble | tr '\n' ' ')$(others | sed 's/^/other Blender /' | tr '\n' ' ')"
        sleep 60
    done
    nice -n 15 "$blender" -b --factory-startup -t "$threads" --python-exit-code 1 -P "$script" -- "$@" &
    job=$!
    trap 'kill $job 2>/dev/null; exit 1' TERM INT
    stopped=
    while kill -0 $job 2>/dev/null; do
        sleep 10
        stopped=$(trouble | tr '\n' ' ')
        [ -n "$stopped" ] && echo "$(date +%T) PAUSE $stopped" && kill $job && break
    done
    wait $job && echo "$(date +%T) FINISHED" && exit 0
    job=
    [ -z "$stopped" ] && crashes=$((crashes + 1)) && echo "$(date +%T) RESTART $crashes"
done
