#!/bin/bash
# Render seeds on a Mac that people are using: one Blender, low priority, few CPU threads. It freezes while the machine is
# hot or on battery, quits Blender when memory or disk run short, and continues by itself. Finished seeds are kept.
# Blender's shader cache grows by about 8 MB per frame, in $(getconf DARWIN_USER_CACHE_DIR)/org.blenderfoundation.blender.
# DISK_FLOOR_GB sets the free disk it must leave (30).
#   render/guarded.sh <Blender> <script.py> <threads> [render_set.py options]
cd "$(dirname "$0")/.." || exit 1
blender=$1 script=$2 threads=$3
shift 3

full() {
    sysctl -n vm.swapusage | awk '{ gsub("M", "", $6); if ($6 + 0 > 4096) print "swap " $6 "M" }'
    df -k /System/Volumes/Data | awk -v floor="${DISK_FLOOR_GB:-30}e9" 'NR == 2 && $4 * 1024 < floor { print "disk " $4 * 1024 / 1e9 " GB" }'
}
hot() {
    pmset -g batt | grep -q "AC Power" || echo "on battery"
    [ "$(notifyutil -g com.apple.system.thermalpressurelevel | awk '{ print $2 }')" = 0 ] || echo "thermal pressure"
}
trouble() { full; hot; }
others() { pgrep -f "MacOS/Blender (-b|--background)" | grep -vx "${job:-none}"; }

crashes=0
while [ $crashes -lt 5 ]; do
    until [ -z "$(trouble)" ] && [ -z "$(others)" ]; do
        echo "$(date +%T) WAIT $(trouble | tr '\n' ' ')$(others | sed 's/^/other Blender /' | tr '\n' ' ')"
        sleep 60
    done
    nice -n 15 "$blender" -b --factory-startup -t "$threads" --python-exit-code 1 -P "$script" -- "$@" &
    job=$!
    trap 'kill $job 2>/dev/null; kill -CONT $job 2>/dev/null; exit 1' TERM INT
    stopped= frozen=
    while kill -0 $job 2>/dev/null; do
        sleep 10
        stopped=$(full | tr '\n' ' ')
        if [ -n "$stopped" ]; then
            echo "$(date +%T) QUIT $stopped"
            kill $job
            kill -CONT $job
            break
        fi
        why=$(hot | tr '\n' ' ')
        if [ -n "$why" ] && [ -z "$frozen" ]; then
            kill -STOP $job && frozen=1 && echo "$(date +%T) PAUSE $why"
        elif [ -z "$why" ] && [ -n "$frozen" ]; then
            sleep 20
            [ -z "$(hot)" ] && kill -CONT $job && frozen= && echo "$(date +%T) CONTINUE"
        fi
    done
    wait $job && echo "$(date +%T) FINISHED" && exit 0
    job=
    [ -z "$stopped" ] && crashes=$((crashes + 1)) && echo "$(date +%T) RESTART $crashes"
done
