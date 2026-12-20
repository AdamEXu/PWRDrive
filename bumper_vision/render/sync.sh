#!/bin/bash
# While two machines render: collect finished frames here and hand every finished-seed marker back, so that
# workers going through one range from opposite ends stop when they meet. Run it under caffeinate -i.
#   render/sync.sh <raw folder here> <host:folder/> <host:folder/> ...      SSH options go in RSYNC_RSH
raw=$1
shift
while true; do
    for far in "$@"; do rsync -a --exclude '*_tmp*' "$far" "$raw/"; done
    list=$(mktemp)
    (cd "$raw" && ls | grep 'json$') >"$list"
    for far in "$@"; do rsync -a --ignore-existing --files-from="$list" "$raw/" "$far"; done
    echo "$(date +%T) $(wc -l <"$list") frames"
    trash "$list"
    sleep 240
done
