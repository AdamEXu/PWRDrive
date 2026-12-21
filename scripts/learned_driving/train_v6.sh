#!/bin/sh
# Train version 6 (pwrdrive.learned_driving.train_v6) and pick its driver, holding the GPU lock
# that the bumper queue waits on. Resumable: run it again after a stop. While the hold file
# exists the lock outlives this script, for the evaluation that follows.
#   nohup sh scripts/learned_driving/train_v6.sh 240 > runs/learned_driving/v6/train/main.out 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
minutes=${1:-240}
lock=/Volumes/T9/pwrdrive-work/GPU_LOCK_DRIVING
hold=$lock.hold
say() { echo "$(date +%T) $*"; }

until mount | grep -q " on /Volumes/T9 ("; do say "waiting for the T9"; sleep 30; done
while [ -e "$lock" ] && ! grep -q "^driving: feat/driver-v6" "$lock"; do
    say "waiting for the GPU lock: $(cat "$lock")"
    sleep 60
done
echo "driving: feat/driver-v6 train_v6.sh pid $$, $(date)" > "$lock"
touch "$hold"
trap '[ -e "$hold" ] || { rm -f "$lock"; say "lock released"; }' EXIT
trap 'exit 1' INT TERM HUP
while pgrep -f 'train/train.py|learned_driving\.(arena_|defense_)?train ' >/dev/null; do
    say "waiting for another GPU training job to finish"
    sleep 30
done
waited=0
while pgrep -f 'MacOS/Blender (-b|--background)' >/dev/null && [ $waited -lt 600 ]; do
    say "waiting up to 10 min for a Blender render to finish"
    sleep 30
    waited=$((waited + 30))
done
export TMPDIR=/Volumes/T9/pwrdrive-work/tmp
P=pwrdrive.learned_driving.train_v6
say "training for $minutes minutes"
tries=0
until nice -n 15 caffeinate -i uv run python -m $P train --run main --minutes "$minutes" --threads 6; do
    tries=$((tries + 1))
    [ $tries -ge 5 ] && exit 1
    say "trainer stopped; resuming from its checkpoint in 20 s"
    sleep 20
done
if [ ! -e runs/learned_driving/v6/driver.npz ]; then
    say "picking"
    nice -n 15 caffeinate -i uv run python -m $P pick --run main --to runs/learned_driving/v6/driver.npz --threads 6 || exit 1
fi
say "done"
