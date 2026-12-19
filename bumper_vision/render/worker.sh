#!/bin/bash
# Render a seed range on one machine, resuming after a stop or crash. Two workers may share a range from opposite ends.
#   render/worker.sh <Blender> <first> <last> <up|down> <hours> [render_set.py options]
cd "$(dirname "$0")/.." || exit 1
blender=$1 first=$2 last=$3 way=$4 stop=$(($(date +%s) + $5 * 3600))
shift 5
if [ "$way" = down ]; then seeds=$(seq -s, "$last" -1 "$first"); else seeds=$(seq -s, "$first" "$last"); fi
for _ in 1 2 3 4 5; do
    "$blender" -b --factory-startup --python-exit-code 1 -P render/render_set.py -- --seeds "${seeds%,}" --deadline "$stop" "$@" && exit 0
    echo "RESTART after exit $?"
done
