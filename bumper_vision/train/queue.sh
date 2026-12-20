#!/bin/sh
# Train a list of runs one after another, giving way to the driving training and to low memory. Safe to rerun.
#   sh train/queue.sh runs/train2/main "real 0 32" "r1 0 32 _tag --weights yolo11s.pt"
# Each run: arm, seed, epochs, then optionally a tag and more train.py arguments.
cd "$(dirname "$0")/.." || exit 1
project=$1
shift

busy() { pgrep -f 'pwrdrive\.learned_driving\.(arena_)?train|runs/.*learned_driving.*train' >/dev/null; }
swap_mb() { sysctl -n vm.swapusage | sed 's/.*used = \([0-9]*\).*/\1/'; }

for run in "$@"; do
    # shellcheck disable=SC2086
    set -- $run
    arm=$1 seed=$2 epochs=$3 tag=$4
    shift 3
    [ $# -gt 0 ] && shift
    out="$project/$arm${tag}_s$seed"
    mkdir -p "$out"
    failures=0
    while [ ! -e "$out/done" ] && [ $failures -lt 3 ]; do
        while busy || [ "$(swap_mb)" -gt 4000 ]; do sleep 30; done
        echo "$(date +%T) start $out, swap $(swap_mb) MB"
        nice -n 15 train/.venv/bin/python train/train.py "$arm" --seed "$seed" --epochs "$epochs" --project "$project" --tag "$tag" "$@" >>"$out/log.txt" 2>&1 &
        pid=$!
        paused=0
        while kill -0 $pid 2>/dev/null; do
            if busy || [ "$(swap_mb)" -gt 4000 ]; then
                echo "$(date +%T) paused $out"
                paused=1
                kill $pid
            fi
            sleep 10
        done
        wait $pid
        [ $paused = 1 ] || [ -e "$out/done" ] || failures=$((failures + 1))
    done
    echo "$(date +%T) end $out $(cat "$out/done" 2>/dev/null || echo failed)"
done
echo "queue finished"
