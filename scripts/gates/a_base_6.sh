#!/usr/bin/env bash
# A-BASE-6: scripts/gates/a_base_6.sh EVID [--capture | --exact]
# The replay of the real robot's log scores no worse than tests/golden/replay_metrics_v1.json.
#   (nothing)   every error metric within 5 percent. At G1 (GATE=G1), as --exact
#   --exact     every number within 1e-9
#   --capture   a22e8e9 and this branch give the same numbers, and those are the baseline
# Numbers and logs go to EVID/a_base_6/.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
exec uv run python scripts/gates/a_base_6.py gate "$@"
