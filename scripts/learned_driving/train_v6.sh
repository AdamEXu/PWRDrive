#!/bin/sh
# Train version 6 (pwrdrive.learned_driving.train_v6) and pick its driver, holding the GPU lock
# that the bumper queue waits on. While the hold file exists the lock outlives this script, for
# the evaluation that follows. Options after the minutes go to the trainer: after a stop, run it
# again with --resume. The run is always main in the default folder, because the picker reads it
# there: --run and --out are refused. A trainer that refuses to start ends the script; one that
# crashes is started again with --resume.
#   nohup sh scripts/learned_driving/train_v6.sh 240 > runs/learned_driving/v6/train/main.out 2>&1 &
#   nohup sh scripts/learned_driving/train_v6.sh 240 --resume >> runs/learned_driving/v6/train/main.out 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
. scripts/learned_driving/lib.sh
for option; do
    case $option in
        --run|--run=*|--out|--out=*)
            say "$option: this script always trains and picks the run main"
            exit 2 ;;
    esac
done
minutes=${1:-240}
[ $# -ge 1 ] && shift
lock=/Volumes/T9/pwrdrive-work/GPU_LOCK_DRIVING
hold=$lock.hold

until mount | grep -q " on /Volumes/T9 ("; do say "waiting for the T9"; sleep 30; done
while [ -e "$lock" ] && ! grep -q "^driving: feat/driver-v6" "$lock"; do
    say "waiting for the GPU lock: $(cat "$lock")"
    sleep 60
done
echo "driving: feat/driver-v6 train_v6.sh pid $$, $(date)" > "$lock"
touch "$hold"
trap '[ -e "$hold" ] || { rm -f "$lock"; say "lock released"; }' EXIT
trap 'exit 1' INT TERM HUP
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
say "done"
