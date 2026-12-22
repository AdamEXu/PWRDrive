#!/bin/sh
# Train version 5 (pwrdrive.learned_driving.train_v5) and pick its driver, holding the GPU lock
# that the bumper queue waits on. While the hold file exists the lock outlives this script, for
# the evaluation that follows. Options after the minutes go to the trainer: after a stop, run it
# again with --resume. A trainer that refuses to start ends the script; one that crashes is started
# again with --resume.
#   nohup sh scripts/learned_driving/train_v5.sh 240 > runs/learned_driving/v5/train/main.out 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
. scripts/learned_driving/lib.sh
refuse_another_run "$@"
minutes=${1:-240}
[ $# -ge 1 ] && shift
lock=/Volumes/T9/pwrdrive-work/GPU_LOCK_DRIVING
hold=$lock.hold

until mount | grep -q " on /Volumes/T9 ("; do say "waiting for the T9"; sleep 30; done
echo "driving: feat/driver-v5 train_v5.sh pid $$, $(date)" > "$lock"
trap '[ -e "$hold" ] || { rm -f "$lock"; say "lock released"; }' EXIT
trap 'exit 1' INT TERM HUP
while pgrep -f "$TRAINERS|MacOS/Blender (-b|--background)" >/dev/null; do
    say "waiting for another GPU job to finish"
    sleep 30
done
export TMPDIR=/Volumes/T9/pwrdrive-work/tmp
P=pwrdrive.learned_driving.train_v5
say "training for $minutes minutes"
train_with_retries nice -n 15 caffeinate -i uv run python -m $P train --run main --minutes "$minutes" --threads 6 "$@" || exit $?
if [ ! -e runs/learned_driving/v5/driver.npz ]; then
    say "picking"
    nice -n 15 caffeinate -i uv run python -m $P pick --run main --to runs/learned_driving/v5/driver.npz --threads 6 || exit 1
fi
say "done"
