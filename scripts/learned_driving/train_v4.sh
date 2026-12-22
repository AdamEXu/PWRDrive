#!/bin/sh
# Train version 4 (pwrdrive.learned_driving.train_2026) and pick its driver, holding the GPU lock
# that the bumper queue waits on. Options after the minutes go to the trainer: after a stop, run it
# again with --resume. A trainer that refuses to start ends the script; one that crashes is started
# again with --resume, still holding the lock.
#   nohup sh scripts/learned_driving/train_v4.sh 200 > runs/learned_driving/v4/train/main.out 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
. scripts/learned_driving/lib.sh
refuse_another_run "$@"
minutes=${1:-200}
[ $# -ge 1 ] && shift
lock=/Volumes/T9/pwrdrive-work/GPU_LOCK_DRIVING

until mount | grep -q " on /Volumes/T9 ("; do say "waiting for the T9"; sleep 30; done
echo "driving: feat/driver-2026 train_v4.sh pid $$, $(date)" > "$lock"
trap 'rm -f "$lock"; say "lock released"' EXIT
trap 'exit 1' INT TERM HUP
while pgrep -f "$TRAINERS|MacOS/Blender (-b|--background)" >/dev/null; do
    say "waiting for another GPU job to finish"
    sleep 30
done
export TMPDIR=/Volumes/T9/pwrdrive-work/tmp
P=pwrdrive.learned_driving.train_2026
say "training for $minutes minutes"
train_with_retries nice -n 15 caffeinate -i uv run python -m $P train --run main --minutes "$minutes" --threads 6 "$@" || exit $?
if [ ! -e runs/learned_driving/v4/driver.npz ]; then
    say "picking"
    nice -n 15 caffeinate -i uv run python -m $P pick --run main --to runs/learned_driving/v4/driver.npz --threads 6 || exit 1
fi
say "done"
