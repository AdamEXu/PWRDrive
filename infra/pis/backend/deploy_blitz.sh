#!/usr/bin/env bash
# REAL deploy path — replicates the BlitzImageModifier recipe on the Ubuntu VMs
# instead of the pi-shim. Mirrors, step for step, what a flashed Pi image does:
#
#   1. B.L.I.T.Z (github.com/PinewoodRobotics/B.L.I.T.Z) installed at
#      /opt/blitz/B.L.I.T.Z  — the watchdog+deployment FRAMEWORK. Its own
#      backend/deploy.py returns NO modules (it's a stub). We deploy from a LOCAL
#      clone (BLITZ_LOCAL) rather than curl'ing the image's install_on_system.sh,
#      so the deployed commit is pinned/reproducible (see BLITZ_PIN below).
#   2. The robot's real backend (2026Rebuilt/src/backend, which has the real
#      get_modules() = april-server + pos-extrapolator) is rsynced OVER
#      /opt/blitz/B.L.I.T.Z/backend — exactly as 2026Rebuilt's `make
#      deploy-backend` does to a real Pi. This is what makes the watchdog able to
#      launch the two processes.
#   3. B.L.I.T.Z's OWN venv (.venv at repo root, per its Makefile VENV_PATH=
#      .venv/bin/python) holds all runtime deps. Built with uv+py3.12 (the image
#      uses pyenv 3.12.6; we use uv's 3.12.13 — same series; documented).
#   4. system_data/{name.txt,basic_system_config.json} placed as the image's
#      first-boot naming service + install.sh would place them.
#   5. scripts/startup.service (the REAL unit) installed + enabled: it runs
#      `make watchdog` -> watchdog/main.py (Flask on :5000, mDNS _watchdog._udp).
#   6. LOAD-BEARING: the fresh venv install wipes the autobahn_client hardening
#      patch, so patch_client.sh re-applies it (idempotent) after the venv build.
#
# WHY THE OLD B.L.I.T.Z (278355a), NOT HEAD (2026-07-06 reconciliation): upstream
# B.L.I.T.Z HEAD (8dbcbb4) restructured the watchdog process-launch API from the
# old get_modules()->_RunnableModule + `--config-file-path/...` arg injection to a
# new RunnableModule.get_run_command(bundle_path)+flags / BlitzNetworkDeployer
# ("dependency bundler") contract. Our pinned 2026Rebuilt backend deploy.py still
# implements the OLD contract, so B.L.I.T.Z HEAD would BREAK process launch unless
# the backend is upgraded in lockstep (out of scope). The watchdog HTTP contract
# (/set/config, /set/processes) is unchanged, so HEAD buys ~zero behavioral
# fidelity here anyway. We therefore pin 278355a; see perception_plan.md §7.
#
# Config + process start happen the REAL way afterwards via HTTP POST — see
# infra/pis/config/set_config_and_start.sh (mirrors 2026Rebuilt pi_api).
#
# The pi-shim (infra/pis/shim) is the documented FALLBACK if the watchdog path
# is unavailable; it is disabled by this deploy.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRATCH="${SCRATCH:-/tmp}"
TEAM_REPO="${TEAM_REPO:-$HOME/Developer/FIR/src/2026Rebuilt}"
BLITZ_LOCAL="${BLITZ_LOCAL:-$HOME/Developer/FIR/lib/B.L.I.T.Z}"
# Pinned B.L.I.T.Z commit for reproducibility. This is the commit whose recipe the
# VMs replicate; bump it deliberately (and re-verify, incl. the backend launch
# contract — see header) when tracking a new image. 278355a = the last B.L.I.T.Z
# commit whose watchdog process_starter matches our pinned 2026Rebuilt backend's
# get_modules() contract. Set BLITZ_PIN='' to skip the check (WIP branch testing).
BLITZ_PIN="${BLITZ_PIN:-278355a38d02852ed17e8c664a7534dfc5a0e6e3}"
DEST=/opt/blitz/B.L.I.T.Z
VMS=("${@:-pi-main pi-cam1 pi-cam2}")
read -r -a VMS <<< "${VMS[*]}"

# Reproducibility guard: the deployed framework is only faithful if the local
# clone is at the pinned commit. Warn loudly (don't hard-fail) on a mismatch.
if [[ -n "$BLITZ_PIN" && -d "$BLITZ_LOCAL/.git" ]]; then
  have="$(git -C "$BLITZ_LOCAL" rev-parse HEAD 2>/dev/null || echo unknown)"
  if [[ "$have" != "$BLITZ_PIN" ]]; then
    echo "!! WARNING: $BLITZ_LOCAL is at $have, expected pinned $BLITZ_PIN"
    echo "!!          deploying whatever is checked out. Bump BLITZ_PIN if intended."
  fi
fi

# --- stage B.L.I.T.Z framework (no .git/.venv) ---
BSTAGE="$(mktemp -d)/blitz"; mkdir -p "$BSTAGE"
rsync -a --exclude='.git' --exclude='.venv' --exclude='__pycache__' --exclude='*.pyc' \
  --exclude='target' "$BLITZ_LOCAL/" "$BSTAGE/"
BTAR="$(mktemp -d)/blitz.tar.gz"; tar -C "$(dirname "$BSTAGE")" -czf "$BTAR" blitz

# --- stage the REAL backend (from 2026Rebuilt), trimmed to active modules ---
SRC="$TEAM_REPO/src/backend"
[[ -d "$SRC/python" && -d "$SRC/generated" ]] || { echo "!! run codegen first (README)"; exit 1; }
BKSTAGE="$(mktemp -d)/backend"; mkdir -p "$BKSTAGE/python" "$BKSTAGE/generated"
rsync -a --exclude='__pycache__' --exclude='*.pyc' --exclude='__tests__' \
  --include='common/***' --include='april/***' --include='pos_extrapolator/***' \
  --include='*/' --exclude='*' "$SRC/python/" "$BKSTAGE/python/"
rsync -a --exclude='__pycache__' --exclude='*.pyc' "$SRC/generated/" "$BKSTAGE/generated/"
# The REAL deploy.py (with get_modules() returning the two processes) + deployment/.
cp "$SRC/deploy.py" "$BKSTAGE/deploy.py"
rsync -a --exclude='__pycache__' --exclude='*.pyc' "$SRC/deployment/" "$BKSTAGE/deployment/"
BKTAR="$(mktemp -d)/backend.tar.gz"; tar -C "$(dirname "$BKSTAGE")" -czf "$BKTAR" backend

for vm in "${VMS[@]}"; do
  [[ -z "$vm" ]] && continue
  echo ">> [$vm] installing B.L.I.T.Z framework + real backend"
  namefile="$HERE/../config/name.$vm.txt"
  [[ -f "$namefile" ]] || { echo "!! missing $namefile"; exit 1; }

  multipass transfer "$BTAR"  "$vm:/home/ubuntu/blitz.tar.gz"
  multipass transfer "$BKTAR" "$vm:/home/ubuntu/backend.tar.gz"
  multipass transfer "$HERE/requirements.txt" "$vm:/home/ubuntu/blitz-requirements.txt"
  multipass transfer "$namefile" "$vm:/home/ubuntu/name.txt"
  multipass transfer "$HERE/../config/basic_system_config.json" "$vm:/home/ubuntu/basic_system_config.json"

  multipass exec "$vm" -- sudo mkdir -p /opt/blitz
  multipass exec "$vm" -- sudo chown -R ubuntu:ubuntu /opt/blitz
  multipass exec "$vm" -- bash -lc '
    set -e
    export PATH=$HOME/.local/bin:$PATH
    export UV_LINK_MODE=copy
    rm -rf /opt/blitz/B.L.I.T.Z /opt/blitz/blitz
    mkdir -p /opt/blitz/B.L.I.T.Z
    # Extract the staged "blitz/" tree directly into B.L.I.T.Z (strip the top dir).
    tar -C /opt/blitz/B.L.I.T.Z -xzf /home/ubuntu/blitz.tar.gz --strip-components=1
    # Overlay the REAL backend (replaces the stub backend/).
    rm -rf /opt/blitz/B.L.I.T.Z/backend
    tar -C /opt/blitz/B.L.I.T.Z -xzf /home/ubuntu/backend.tar.gz
    # system_data (name + basic system config), as install.sh / first-boot place them.
    mkdir -p /opt/blitz/B.L.I.T.Z/system_data /opt/blitz/B.L.I.T.Z/config
    install -m 0644 /home/ubuntu/name.txt /opt/blitz/B.L.I.T.Z/system_data/name.txt
    install -m 0644 /home/ubuntu/basic_system_config.json /opt/blitz/B.L.I.T.Z/system_data/basic_system_config.json
    # B.L.I.T.Z venv (its Makefile VENV_PATH=.venv/bin/python). Reuse if present.
    cd /opt/blitz/B.L.I.T.Z
    if [ ! -x .venv/bin/python ]; then uv venv --python 3.12 .venv; fi
    uv pip install --python .venv/bin/python -r /home/ubuntu/blitz-requirements.txt
    # Watchdog extra deps: flask/zeroconf (runtime) + grpcio-tools/mypy-protobuf
    # (its `make generate` codegen). Not in the backend runtime list.
    uv pip install --python .venv/bin/python flask zeroconf grpcio-tools mypy-protobuf
    # B.L.I.T.Z own watchdog proto codegen (watchdog/generated/*), as its
    # scripts/install.sh runs via `make generate`. Required by watchdog/util/logger.
    PYTHONPATH=/opt/blitz/B.L.I.T.Z make generate
    rm -f /home/ubuntu/blitz.tar.gz /home/ubuntu/backend.tar.gz /home/ubuntu/blitz-requirements.txt /home/ubuntu/name.txt /home/ubuntu/basic_system_config.json
  '
  # LOAD-BEARING: re-apply the autobahn_client hardening patch (PWRDrive patch
  # 2026-07-06) that the fresh `uv pip install` just wiped. Idempotent; see
  # infra/pis/autobahn/patch_client.sh + docs/perception_plan.md §7.
  bash "$HERE/../autobahn/patch_client.sh" "$vm"
  # Camera VMs: install the usb_cam loopback udev rule so the config blob stays
  # byte-identical (real /dev/usb_camN paths). pi-main has no cameras -> skip.
  if [[ "$vm" == pi-cam* ]]; then
    multipass transfer "$HERE/99-blitz-usbcam-loopback.rules" "$vm:/home/ubuntu/99-blitz-usbcam-loopback.rules"
    multipass exec "$vm" -- sudo bash -c '
      install -m 0644 /home/ubuntu/99-blitz-usbcam-loopback.rules /etc/udev/rules.d/99-blitz-usbcam-loopback.rules
      udevadm control --reload-rules
      udevadm trigger --subsystem-match=video4linux
      rm -f /home/ubuntu/99-blitz-usbcam-loopback.rules
    '
  fi
  # Install the REAL startup.service (watchdog launcher).
  multipass exec "$vm" -- sudo bash -c '
    cp /opt/blitz/B.L.I.T.Z/scripts/startup.service /etc/systemd/system/startup.service
    systemctl daemon-reload
    systemctl enable startup.service
  '
  echo ">> [$vm] B.L.I.T.Z installed (startup.service enabled, not yet started)"
done
echo ">> Real B.L.I.T.Z deploy complete for: ${VMS[*]}"
