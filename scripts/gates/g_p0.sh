#!/usr/bin/env bash
# Gate G-P0 (SPEC v3 11.7), whole and in order:  scripts/gates/g_p0.sh
# A failed check does not stop the others. Exits 0 only if the gate passed.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1

missing=0
for script in inherited.sh measure.sh a_base_6.sh a_rt_0.sh; do
    if [ ! -x "scripts/gates/$script" ]; then
        echo "g_p0.sh: scripts/gates/$script is missing or not executable" >&2
        missing=1
    fi
done
[ "$missing" = 0 ] || { echo "g_p0.sh: G-P0 cannot run. Nothing was started." >&2; exit 1; }

source scripts/gates/env.sh G-P0 || exit 1

check() { uv run python scripts/gates/close.py check "$@"; }
close() { uv run python scripts/gates/close.py; }
trap 'trap "" INT TERM HUP; close; exit 1' INT TERM HUP

check A-FIX-1   -- uv run python scripts/fixtures.py verify --gate "$GATE"
check A-BASE-0  -- uv run python scripts/ledger_check.py base-files --baseline a22e8e9 --gate "$GATE"
check A-BASE-0b -- scripts/gates/inherited.sh "$EVID"
check A-BASE-1  -- uv run pytest tests/test_golden_session.py --no-skips
check A-BASE-3  -- uv run python scripts/ledger_check.py run --gate "$GATE" --junit "$EVID/junit.xml" --jobs 4
check A-BASE-6  -- scripts/gates/a_base_6.sh "$EVID" --capture
check A-BASE-7  -- uv run python scripts/ledger_mutate.py --tranche 1 --jobs 4
check A-COL-1   -- uv run pytest tests/test_protrusion_collision.py --no-skips -k "not visible"
check A-BUMP-1  -- uv run python scripts/ledger_check.py run --inventory tests/inventory/bump_37.txt --junit "$EVID/bump.xml"
check A-COL-V   -- scripts/gates/measure.sh a_col_v "$EVID"
check A-COL-2   -- scripts/gates/measure.sh a_col_2 "$EVID"
check A-RT-0    -- scripts/gates/a_rt_0.sh "$EVID"
close
