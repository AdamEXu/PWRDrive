#!/bin/sh
# Report who has the GPU lock, what a launcher would do about what is at the claim path, which
# trainers run, and which checkouts and branches of this repository have launchers that do not take
# the kernel lock (see lib.sh): one of those can train beside one of these. Writes nothing. To see
# whether the kernel lock is free it takes it for an instant.
#   sh scripts/learned_driving/gpu_lock_doctor.sh    # exits with 1 if a checkout has such launchers
cd "$(dirname "$0")/../.." || exit 1
. scripts/learned_driving/lib.sh
lock=/Volumes/T9/pwrdrive-work/GPU_LOCK_DRIVING
claim=
export GIT_OPTIONAL_LOCKS=0

in_checkout() { cat "$1/$2" 2>/dev/null; }
in_branch() { git show "$1:$2" 2>/dev/null; }

# $1: in_checkout or in_branch, $2: which one, $3: its launchers
judge() {
    if [ -n "$3" ]; then
        if ! $1 "$2" scripts/learned_driving/lib.sh | grep -q '^gpu='; then
            echo "    NO KERNEL LOCK: scripts/learned_driving: $3"
        elif [ -z "$($1 "$2" pwrdrive/learned_driving/gpu_lock.py)" ]; then
            echo "    kernel lock, but its trainers do not check it: scripts/learned_driving: $3"
        else
            echo "    kernel lock, checked by its trainers: scripts/learned_driving: $3"
        fi
    fi
    queue=$($1 "$2" bumper_vision/train/queue.sh)
    case $queue in
        ''|*gpu_lock*) ;;
        *) echo "    NO KERNEL LOCK: bumper_vision/train/queue.sh" ;;
    esac
}

if python=$(uv python find); then
    gpu_lock report
else
    echo "uv finds no python to look at the lock with"
fi

echo
pids=$(pgrep -f "$TRAINERS") && found=0 || found=$?
case $found in
    0)
        echo "trainers running:"
        for pid in $pids; do echo "    pid $(described "$pid")"; done ;;
    1) echo "trainers running: none" ;;
    *) echo "trainers running: unknown, pgrep fails" ;;
esac

echo
checkouts=$(git worktree list --porcelain | sed -n 's/^worktree //p' | while IFS= read -r tree; do
    if [ ! -d "$tree" ]; then
        echo "$tree: the folder is missing"
        continue
    fi
    echo "$tree ($(git -C "$tree" rev-parse --abbrev-ref HEAD) $(git -C "$tree" rev-parse --short HEAD))"
    judge in_checkout "$tree" "$(cd "$tree/scripts/learned_driving" 2>/dev/null && ls | grep '^train_.*\.sh$' | tr '\n' ' ')"
done)
echo "checkouts and worktrees, and the launchers in each (other clones are not known here):"
echo "$checkouts"

echo
echo "local branches with launchers:"
git for-each-ref --format='%(refname:short)' refs/heads | while IFS= read -r branch; do
    judged=$(judge in_branch "$branch" "$(git ls-tree --name-only "$branch" scripts/learned_driving/ | sed -n 's/.*\/\(train_.*\.sh\)$/\1/p' | tr '\n' ' ')")
    [ -z "$judged" ] || printf '%s\n%s\n' "$branch" "$judged"
done

case $checkouts in *"NO KERNEL LOCK"*) exit 1 ;; esac
