#!/usr/bin/env bash
# A MEASURE check: scripts/gates/measure.sh a_col_v|a_col_2 EVID
# Writes EVID/<name>.json and says on a line "MEASURED ..." how many cases are bad. Bad cases do not
# make it fail. Not having measured does.
set -u
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P) || exit 1
name="${1:-}" evid="${2:-}"
case "$name" in
    a_col_v | a_col_2) ;;
    *) echo "measure.sh: '$name' is not a measurement. Use a_col_v or a_col_2" >&2; exit 2 ;;
esac
[ -d "$evid" ] || { echo "measure.sh: no evidence folder '$evid'" >&2; exit 2; }
out="$(cd "$evid" && pwd -P)/$name.json"
[ ! -e "$out" ] || { echo "measure.sh: $out exists, evidence is never overwritten" >&2; exit 2; }

cd "$root" || exit 1
if ! uv run python -m tests.collision_drawn "$name" "$out.unfinished"; then
    echo "NOT MEASURED $name: the measurement stopped"
    exit 1
fi
uv run python - "$name" "$out.unfinished" <<'PYTHON' || { echo "NOT MEASURED $name: no usable numbers"; exit 1; }
import json, sys
from collections import Counter

name, path = sys.argv[1:]
data = json.load(open(path))
if name == "a_col_v":
    verdicts = {case: row["verdict"] for case, row in data["cases"].items()}
    assert verdicts, "not one case"
    counts = ", ".join(f"{n} {word}" for word, n in sorted(Counter(verdicts.values()).items()))
    print(f"MEASURED a_col_v: {len(verdicts)} cases: {counts}")
    for case, word in verdicts.items():
        if word != "PASS":
            print(f"MEASURED a_col_v: {word} {case} {data['cases'][case]['drawn']['peak_mm']} mm")
else:
    worse = data["new_or_worse_than_listed"]
    print(f"MEASURED a_col_2: {len(data['violations'])} drawn parts and colliders disagree, "
          f"{len(worse)} not on the known list or worse than listed")
    for item in worse:
        print(f"MEASURED a_col_2: {item}")
PYTHON
mv "$out.unfinished" "$out"
