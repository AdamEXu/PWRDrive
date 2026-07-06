#!/usr/bin/env bash
# Deploy the Autobahn node (binary + per-VM config + systemd unit) to all VMs.
#
# The ARM64 binary is BUILT INSIDE pi-main (rustup stable + protobuf-compiler;
# `cargo build --release` in ~/autobahn). This script pulls that binary to the
# host, then pushes it plus the per-VM config to every VM. Re-running is
# idempotent (multipass transfer overwrites, systemctl restarts).
#
# Usage:  infra/pis/autobahn/deploy.sh [build]
#   build  -> also (re)build the binary inside pi-main before deploying
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST=/opt/blitz/autobahn
BIN_STAGE="$(mktemp -d)/autobahn"

# Map VM name -> config file basename.
VMS=(pi-main pi-cam1 pi-cam2)

if [[ "${1:-}" == "build" ]]; then
  echo ">> Building autobahn release inside pi-main"
  multipass exec pi-main -- bash -lc 'source $HOME/.cargo/env && cd ~/autobahn && cargo build --release'
fi

echo ">> Pulling binary from pi-main"
multipass transfer pi-main:/home/ubuntu/autobahn/target/release/autobahn "$BIN_STAGE"

for vm in "${VMS[@]}"; do
  cfg="$HERE/config.$vm.toml"
  [[ -f "$cfg" ]] || { echo "!! missing $cfg"; exit 1; }
  echo ">> Deploying to $vm"
  multipass exec "$vm" -- sudo mkdir -p "$DEST"
  multipass transfer "$BIN_STAGE" "$vm:/home/ubuntu/autobahn.bin"
  multipass transfer "$cfg" "$vm:/home/ubuntu/config.toml"
  multipass transfer "$HERE/autobahn.service" "$vm:/home/ubuntu/autobahn.service"
  multipass exec "$vm" -- sudo bash -c "
    install -m 0755 /home/ubuntu/autobahn.bin $DEST/autobahn
    install -m 0644 /home/ubuntu/config.toml   $DEST/config.toml
    install -m 0644 /home/ubuntu/autobahn.service /etc/systemd/system/autobahn.service
    chown -R ubuntu:ubuntu $DEST
    systemctl daemon-reload
    systemctl enable autobahn.service
    systemctl restart autobahn.service
    rm -f /home/ubuntu/autobahn.bin /home/ubuntu/config.toml /home/ubuntu/autobahn.service
  "
  multipass exec "$vm" -- systemctl is-active autobahn.service || true
done
echo ">> Autobahn deployed to: ${VMS[*]}"
