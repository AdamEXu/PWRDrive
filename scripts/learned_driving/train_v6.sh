#!/bin/sh
# Train version 6 (pwrdrive.learned_driving.train_v6) and pick its driver, holding the GPU lock
# that the bumper queue waits on. When it succeeds the lock stays, for the evaluation that follows:
# delete GPU_LOCK_DRIVING and GPU_LOCK_DRIVING.hold after that. Options after the minutes go to the
# trainer: after a stop, run it again with --resume. The run is always main in the default folder,
# because the picker reads it there: --run and --out are refused. A trainer that refuses to start
# ends the script; one that crashes is started again with --resume.
# To reserve the GPU by hand, see try_gpu_lock in lib.sh: any file at GPU_LOCK_DRIVING that no script
# wrote, an empty one too, is waited for until someone deletes it.
#   nohup sh scripts/learned_driving/train_v6.sh 240 > runs/learned_driving/v6/train/main.out 2>&1 &
#   nohup sh scripts/learned_driving/train_v6.sh 240 --resume >> runs/learned_driving/v6/train/main.out 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
. scripts/learned_driving/lib.sh
refuse_another_run "$@"
minutes=${1:-240}
[ $# -ge 1 ] && shift
lock=/Volumes/T9/pwrdrive-work/GPU_LOCK_DRIVING

until mount | grep -q " on /Volumes/T9 ("; do say "waiting for the T9"; sleep 30; done
take_gpu_lock "feat/driver-v6 train_v6.sh"
while pgrep -f "$TRAINERS" >/dev/null; do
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
train_with_retries nice -n 15 caffeinate -i uv run python -m $P train --run main --minutes "$minutes" --threads 6 "$@" || exit $?
if [ ! -e runs/learned_driving/v6/driver.npz ]; then
    say "picking"
    nice -n 15 caffeinate -i uv run python -m $P pick --run main --to runs/learned_driving/v6/driver.npz --threads 6 || exit 1
fi
if ! touch "$lock.hold" || [ ! -f "$lock.hold" ]; then
    say "could not touch the evaluation hold at $lock.hold"
    if [ ! -e "$lock.hold" ] && owns_gpu_lock; then
        ln "$lock" "$lock.hold" || say "evaluation lock could not be reserved"
    fi
    trap 'release_gpu_lock 0' EXIT
    exit 1
fi
say "done"
