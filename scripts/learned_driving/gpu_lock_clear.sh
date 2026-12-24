#!/bin/sh
# Delete a claim, reservation or hold at the GPU lock, with the command that a waiting launcher or
# gpu_lock_doctor.sh printed for it. The codes stand for what was there then: anything that changed
# since is left alone, and then nothing is deleted.
#   sh scripts/learned_driving/gpu_lock_clear.sh CODE...
cd "$(dirname "$0")/../.." || exit 1
. scripts/learned_driving/lib.sh
lock=/Volumes/T9/pwrdrive-work/GPU_LOCK_DRIVING
claim=
python=$(uv python find) || exit 1
gpu_lock clear "$@" || exit 1
