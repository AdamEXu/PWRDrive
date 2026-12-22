#!/usr/bin/env bash
# Re-apply the load-bearing autobahn_client patch (PWRDrive patch 2026-07-06) to a
# venv's installed `autobahn_client` package. IDEMPOTENT: skips if the marker is
# already present. Wipes on any venv rebuild, so this MUST be run after every
# `uv pip install`/`pip install -e .` that (re)installs autobahn-client.
#
# The patch (autobahn_client_pwrdrive.patch) hardens PyPI autobahn-client==0.1.4:
#   1. strong ref to the reconnect task (asyncio weak-ref GC hazard), and
#   2. publish() drops-and-reconnects on ConnectionClosed instead of raising into
#      publisher loops.
# Rationale + full context: docs/perception_plan.md §7.
#
# Usage:
#   # patch a VM's B.L.I.T.Z venv (default):
#   infra/pis/autobahn/patch_client.sh <vm> [/opt/blitz/B.L.I.T.Z/.venv]
#   # patch all three VMs:
#   for vm in pi-main pi-cam1 pi-cam2; do infra/pis/autobahn/patch_client.sh "$vm"; done
#   # patch the HOST venv (local, no multipass):
#   infra/pis/autobahn/patch_client.sh --host [/path/to/.venv]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH="$HERE/autobahn_client_pwrdrive.patch"
MARKER="PWRDrive patch 2026-07-06"
[[ -f "$PATCH" ]] || { echo "!! missing $PATCH" >&2; exit 1; }

apply_in() {
  # $1 = a shell command runner that takes a bash -c string and executes it in
  #      the target (host or VM); the target must have `git` available.
  # $2 = venv path
  local run="$1" venv="$2"
  local sp
  sp="$($run "ls -d $venv/lib/python*/site-packages 2>/dev/null | head -1")"
  [[ -n "$sp" ]] || { echo "!! no site-packages under $venv" >&2; return 1; }
  local client="$sp/autobahn_client/client.py"
  if $run "grep -q '$MARKER' '$client' 2>/dev/null"; then
    echo "   already patched: $client"
    return 0
  fi
  # Stage the patch into the target and git-apply it against the installed package.
  local b64
  b64="$(base64 < "$PATCH" | tr -d '\n')"
  $run "printf '%s' '$b64' | base64 -d > /tmp/ab_client.patch && \
        cd '$sp' && git apply -p1 /tmp/ab_client.patch && rm -f /tmp/ab_client.patch"
  $run "grep -q '$MARKER' '$client'" && echo "   patched OK: $client"
}

if [[ "${1:-}" == "--host" ]]; then
  venv="${2:-$HERE/../../../.venv}"
  run() { bash -c "$1"; }
  echo ">> [host] patching autobahn_client in $venv"
  apply_in run "$venv"
else
  vm="${1:?usage: patch_client.sh <vm> [venv] | --host [venv]}"
  venv="${2:-/opt/blitz/B.L.I.T.Z/.venv}"
  run() { multipass exec "$vm" -- bash -lc "$1"; }
  echo ">> [$vm] patching autobahn_client in $venv"
  apply_in run "$venv"
fi
