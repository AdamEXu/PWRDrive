#!/bin/sh
# Train a list of runs one after another on a Mac in use. Safe to rerun: skips finished runs, continues interrupted ones.
#   DRIVE=/Volumes/T9 TMPDIR=... sh train/queue.sh runs/train3 "real 0 32" "r1 0 32 _tag --weights yolo11s.pt"
# Each run: arm, seed, epochs, then optionally a tag and more train.py arguments.
# Training stops while the laptop is short of memory or disk, needed by another GPU job, or DRIVE fails a timed write,
# and continues from the last epoch, taking the copy in results/checkpoints on the laptop if DRIVE lost its own. It is frozen in place at heavy thermal pressure or worse, not at moderate. After more
# than 3 such freezes in an hour, the run restarts lighter: one data worker, then a growing rest after each batch.
# A new queue takes over a run in progress. While the file GPU_LOCK (default DRIVE/pwrdrive-work/GPU_LOCK_DRIVING) exists,
# no run starts, and a run with more than 20 minutes left stops after its next checkpoint, to continue once it is gone.
cd "$(dirname "$0")/.." || exit 1
lock=${GPU_LOCK:-${DRIVE:+$DRIVE/pwrdrive-work/GPU_LOCK_DRIVING}}
project=$1
shift

# Driving and defense trainers as scripts/learned_driving/lib.sh matches them, without this queue's own train/train.py.
_name='(arena_|defense_|human_)?train(_v[0-9]+|_2026)?'
_job="(-m pwrdrive\\.learned_driving\\.$_name|([^ ]*/)?learned_driving/$_name\\.py)"
_python='([^ ]*/)?[Pp]ython[0-9.]*( -[XW] ?[^ ]+| -[BbdEhiIOPqRsSuvx]+)*'
_uv='([^ ]*/)?uv run( -[^ ]+| (-p|--(python|extra|group|with|project|directory|package|env-file)) [^ ]+)*'
DRIVING="^($_python|$_uv( $_python)?) $_job( |\$)"
trouble() {
    { pgrep -f "$DRIVING" || pgrep -f 'MacOS/Blender (-b|--background)'; } >/dev/null && echo "another GPU job"
    sysctl -n vm.swapusage | awk '{ gsub("M", "", $6); if ($6 + 0 > 4096) print "swap " $6 "M" }'
    df -k /System/Volumes/Data | awk 'NR == 2 && $4 * 1024 < 8e9 { print "disk " $4 * 1024 / 1e9 " GB" }'
}
# A drive that stops answering can stay in the mount table, and a write to it can hang instead of failing.
drive_sick() {
    [ -n "$DRIVE" ] || return 0
    mount | grep -q " on $DRIVE (" || { echo "$DRIVE is not mounted"; return; }
    train/.venv/bin/python -c '
import fcntl, os, sys
data = os.urandom(256)
with open(sys.argv[1], "wb") as f:
    f.write(data)
    f.flush()
    fcntl.fcntl(f, fcntl.F_FULLFSYNC)
with open(sys.argv[1], "rb") as f:
    sys.exit(f.read() != data)
' "$DRIVE/.queue_health" >/dev/null 2>&1 &
    probe=$!
    n=0
    while kill -0 $probe 2>/dev/null && [ $n -lt 16 ]; do
        sleep 0.5
        n=$((n + 1))
    done
    if kill -0 $probe 2>/dev/null; then
        kill -9 $probe 2>/dev/null
        echo "$DRIVE does not answer"
    else
        wait $probe || echo "$DRIVE failed a write"
    fi
}
# 0 nominal, 1 moderate, 2 heavy, 3 trapping, 4 sleeping
hot() { [ "$(notifyutil -g com.apple.system.thermalpressurelevel | awk '{ print $2 }')" -ge 2 ]; }
light=0
lighter_args() {
    [ $light -ge 1 ] && printf -- "--workers 1"
    [ $light -ge 2 ] && printf -- " --rest %s" "$(echo "($light - 1) * 0.3" | bc)"
}
freezes=
too_hot() {
    now=$(date +%s)
    freezes=$(for t in $freezes $now; do [ $((now - t)) -lt 3600 ] && echo "$t"; done | tr '\n' ' ')
    [ "$(echo "$freezes" | wc -w)" -gt 3 ]
}
locked() { [ -n "$lock" ] && [ -e "$lock" ]; }
saved_at() { stat -f %m "$out/weights/copies" 2>/dev/null || echo 0; }
seconds_left() {
    awk -F, -v epochs="$epochs" 'NR > 1 { previous = time; time = $2; epoch = $1 }
        END { if (NR < 3) print 1000000000; else print (epochs - epoch) * (time - previous) }' "$out/results.csv" 2>/dev/null || echo 1000000000
}
say() { echo "$(date +%T) $*"; }
stop() {
    kill "$pid" 2>/dev/null
    kill -CONT "$pid" 2>/dev/null
    for _ in 1 2 3 4 5 6; do
        kill -0 "$pid" 2>/dev/null || return
        sleep 5
    done
    kill -9 "$pid" 2>/dev/null
}
wait_until_clear() {
    clear=0 told=
    while [ $clear -lt 2 ]; do
        why=$(trouble | tr '\n' ' ')$(drive_sick)
        locked && why="$why GPU lock"
        hot && why="$why hot"
        if [ -z "$why" ]; then
            clear=$((clear + 1))
        else
            clear=0
            [ "$why" = "$told" ] || say "WAIT $why"
            told=$why
        fi
        [ $clear -ge 2 ] || sleep 20
    done
}
trap 'stop; exit 1' TERM INT

for run in "$@"; do
    # shellcheck disable=SC2086
    set -- $run
    arm=$1 seed=$2 epochs=$3 tag=$4
    shift 3
    [ $# -gt 0 ] && shift
    out="$project/$arm${tag}_s$seed"
    failures=0
    while [ ! -e "$out/done" ] && [ $failures -lt 3 ]; do
        pid=$(pgrep -f "train/train.py $arm --seed $seed .*--tag $tag( |\$)" | head -1)
        [ -n "$pid" ] || wait_until_clear
        mkdir -p "$out" || { failures=$((failures + 1)); continue; }
        if [ -n "$pid" ]; then
            say "ADOPT $out, process $pid"
        else
            say "START $out, $(sysctl -n vm.swapusage | awk '{ print $6 }') swap, $(df -h /System/Volumes/Data | awk 'NR == 2 { print $4 }') free"
            # shellcheck disable=SC2046
            nice -n 15 train/.venv/bin/python train/train.py "$arm" --seed "$seed" --epochs "$epochs" --project "$project" --tag "$tag" "$@" \
                --mirror "$PWD/results/checkpoints/$arm${tag}_s$seed" $(lighter_args) >>"$out/log.txt" 2>&1 &
            pid=$!
            [ $light -gt 0 ] && say "LIGHTER $(lighter_args)"
        fi
        stopped= frozen= ticks=0 handoff=
        while kill -0 $pid 2>/dev/null; do
            sleep 10
            ticks=$((ticks + 1))
            if locked; then
                # The run in progress keeps the GPU until it ends or reaches a checkpoint, as the lock's owner expects.
                stopped=$(trouble | grep -v "another GPU job" | tr '\n' ' ')
                if [ -z "$handoff" ]; then
                    left=$(seconds_left)
                    if [ "$(echo "$left > 1200" | bc)" = 1 ]; then
                        handoff=$(saved_at)
                        say "GPU LOCK, $((${left%.*} / 60)) min left, stopping at the next checkpoint"
                    else
                        handoff=finish
                        say "GPU LOCK, $((${left%.*} / 60)) min left, finishing first"
                    fi
                elif [ "$handoff" != finish ] && [ "$(saved_at)" -gt "$handoff" ]; then
                    say "PAUSE for the GPU lock after epoch $(tail -1 "$out/results.csv" | cut -d, -f1 | tr -d ' ')"
                    stopped="GPU lock"
                fi
            else
                handoff=
                stopped=$(trouble | tr '\n' ' ')
            fi
            [ $((ticks % 3)) -eq 0 ] && stopped="$stopped$(drive_sick)"
            if [ -n "$stopped" ]; then
                say "STOP $stopped"
                stop
                break
            fi
            if [ -z "$frozen" ] && hot; then
                if too_hot && [ $light -lt 4 ]; then
                    light=$((light + 1)) freezes= stopped=lighter
                    say "RESTART lighter, more than 3 heavy freezes in an hour"
                    stop
                    break
                fi
                kill -STOP $pid && frozen=1 && say "FREEZE hot"
            elif [ -n "$frozen" ] && ! hot; then
                kill -CONT $pid && frozen= && say "CONTINUE"
            fi
        done
        wait $pid 2>/dev/null
        code=$?
        [ -n "$stopped" ] || [ -e "$out/done" ] || { failures=$((failures + 1)); say "FAILED $out, exit $code, attempt $failures"; }
    done
    say "END $out $(cat "$out/done" 2>/dev/null || echo failed)"
done
say "QUEUE FINISHED"
