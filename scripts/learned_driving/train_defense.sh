#!/bin/sh
# Train the learned defense skill (pwrdrive.learned_driving.defense_train), holding the GPU lock
# that the bumper queue and the driver runs wait on. Waits while another job holds the lock.
# Resumable: run it again after a stop. While the hold file exists the lock outlives this script.
# To reserve the GPU by hand, see try_gpu_lock in lib.sh: any file at GPU_LOCK_DRIVING that no script
# wrote, an empty one too, is waited for until someone deletes it.
#   nohup sh scripts/learned_driving/train_defense.sh 180 main [trainer options] > train.out 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
. scripts/learned_driving/lib.sh
minutes=${1:-180}
run=${2:-main}
[ $# -ge 2 ] && shift 2
lock=/Volumes/T9/pwrdrive-work/GPU_LOCK_DRIVING

until mount | grep -q " on /Volumes/T9 ("; do say "waiting for the T9"; sleep 30; done
take_gpu_lock "feat/defense-stage3 train_defense.sh" defense
trap 'release_gpu_lock 0' EXIT
while pgrep -f "$TRAINERS|MacOS/Blender (-b|--background)" >/dev/null; do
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
