#!/usr/bin/env bash
# FALLBACK deploy (pairs with infra/pis/shim). The PRIMARY path is deploy_blitz.sh
# (real B.L.I.T.Z watchdog). This script builds a standalone backend + venv that
# the pi-shim units launch directly, for when the watchdog path is unavailable.
# It writes to the same /opt/blitz/B.L.I.T.Z/backend path, so run only ONE of the
# two deploy scripts against a given VM at a time.
#
# Deploy the team's REAL backend (april-server + pos-extrapolator + shared
# common + generated proto/thrift) into every VM at the real path
# /opt/blitz/B.L.I.T.Z/backend, and build a uv-managed Python 3.12 venv from
# infra/pis/backend/requirements.txt.
#
# What lands in each VM:
#   /opt/blitz/B.L.I.T.Z/backend/{python,generated}   <- rsynced from team repo
#   /opt/blitz/B.L.I.T.Z/.venv                        <- uv venv (py3.12) + deps
#   /opt/blitz/B.L.I.T.Z/backend/config.b64           <- pushed by config Make target
#
# Run command (matches recon §2, executed by the pi-shim units):
#   cd /opt/blitz/B.L.I.T.Z && .venv/bin/python -u backend/python/<mod>/main.py \
#       --config-file-path ... --name-file-path ... --basic-system-config-file-path ...
# PYTHONPATH is /opt/blitz/B.L.I.T.Z (parent of `backend`) so `import backend.*`
# resolves.
#
# Prereq: the team repo's generated/ code must be FRESH. Regenerate on the host
# first (see README). This script rsyncs whatever is on disk.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEAM_REPO="${TEAM_REPO:-$HOME/Developer/FIR/src/2026Rebuilt}"
DEST_ROOT=/opt/blitz/B.L.I.T.Z
DEST=$DEST_ROOT/backend
VMS=(pi-main pi-cam1 pi-cam2)

SRC="$TEAM_REPO/src/backend"
[[ -d "$SRC/python" && -d "$SRC/generated" ]] || {
  echo "!! $SRC missing python/ or generated/ — run codegen first (see README)"; exit 1; }

# Stage a clean copy of just the two modules + common + generated (drop tests,
# caches, rust/cpp, and the inactive modules to keep the payload small).
STAGE="$(mktemp -d)/backend"
mkdir -p "$STAGE/python" "$STAGE/generated"
rsync -a \
  --exclude='__pycache__' --exclude='*.pyc' --exclude='__tests__' \
  --include='common/***' --include='april/***' --include='pos_extrapolator/***' \
  --include='*/' --exclude='*' \
  "$SRC/python/" "$STAGE/python/"
rsync -a --exclude='__pycache__' --exclude='*.pyc' "$SRC/generated/" "$STAGE/generated/"

# tar the stage for a single transfer per VM.
TARBALL="$(mktemp -d)/backend.tar.gz"
tar -C "$(dirname "$STAGE")" -czf "$TARBALL" backend

for vm in "${VMS[@]}"; do
  echo ">> Deploying backend to $vm"
  multipass transfer "$TARBALL" "$vm:/home/ubuntu/backend.tar.gz"
  multipass transfer "$HERE/requirements.txt" "$vm:/home/ubuntu/backend-requirements.txt"
  multipass exec "$vm" -- sudo mkdir -p "$DEST_ROOT"
  multipass exec "$vm" -- sudo chown -R ubuntu:ubuntu "$DEST_ROOT"
  multipass exec "$vm" -- bash -lc "
    set -e
    export PATH=\$HOME/.local/bin:\$PATH
    export UV_LINK_MODE=copy
    rm -rf $DEST
    tar -C $DEST_ROOT -xzf /home/ubuntu/backend.tar.gz
    # Build/refresh the shared venv (py3.12) once per VM.
    if [ ! -x $DEST_ROOT/.venv/bin/python ]; then
      uv venv --python 3.12 $DEST_ROOT/.venv
    fi
    uv pip install --python $DEST_ROOT/.venv/bin/python -r /home/ubuntu/backend-requirements.txt
    rm -f /home/ubuntu/backend.tar.gz /home/ubuntu/backend-requirements.txt
  "
  echo ">> $vm backend python: \$($DEST_ROOT/.venv/bin/python --version)"
  multipass exec "$vm" -- "$DEST_ROOT/.venv/bin/python" --version
done
echo ">> Backend deployed to: ${VMS[*]}"
