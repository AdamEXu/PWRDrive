#!/bin/sh
# Train the learned defense skill (pwrdrive.learned_driving.defense_train), holding the GPU lock
# that the bumper queue and the driver runs wait on. Waits while another job holds the lock.
# Resumable: run it again after a stop. While the hold file exists the lock outlives this script.
#   nohup sh scripts/learned_driving/train_defense.sh 180 main [trainer options] > train.out 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
minutes=${1:-180}
run=${2:-main}
[ $# -ge 2 ] && shift 2
lock=/Volumes/T9/pwrdrive-work/GPU_LOCK_DRIVING
hold=$lock.hold
say() { echo "$(date +%T) $*"; }

until mount | grep -q " on /Volumes/T9 ("; do say "waiting for the T9"; sleep 30; done
while [ -e "$lock" ] && ! grep -q "^defense:" "$lock"; do
    say "waiting for the GPU lock: $(cat "$lock")"
    sleep 60
done
echo "defense: feat/defense-stage3 train_defense.sh pid $$, $(date)" > "$lock"
trap '[ -e "$hold" ] || { rm -f "$lock"; say "lock released"; }' EXIT
trap 'exit 1' INT TERM HUP
while pgrep -f 'train/train.py|MacOS/Blender (-b|--background)|learned_driving\.(arena_)?train |train_v[0-9]' >/dev/null; do
    say "waiting for another GPU job to finish"
    sleep 30
done
export TMPDIR=/Volumes/T9/pwrdrive-work/tmp
say "training $run for $minutes minutes"
tries=0
until nice -n 15 caffeinate -i uv run python -m pwrdrive.learned_driving.defense_train train --run "$run" --minutes "$minutes" --threads 6 "$@"; do
    tries=$((tries + 1))
    [ $tries -ge 5 ] && exit 1
    say "trainer stopped; resuming from its checkpoint in 20 s"
    sleep 20
done
say "done"
