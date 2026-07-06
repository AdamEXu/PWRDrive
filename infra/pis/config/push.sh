#!/usr/bin/env bash
# Regenerate the sim config blob (real Thrift + camera-path overlay) and push
# all config files to every VM at /opt/blitz/B.L.I.T.Z/backend.
#
# Files delivered per VM:
#   config.b64               -- shared sim Thrift blob (--config-file-path)
#   name.txt                 -- per-VM system name (--name-file-path):
#                                 pi-main=pi-main, pi-cam1=agatha-king, pi-cam2=tynan
#   basic_system_config.json -- autobahn host/port etc (--basic-system-config-file-path)
#
# Usage:  infra/pis/config/push.sh          # regenerate blob then push
#         infra/pis/config/push.sh nogen    # push existing out/config.b64
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST=/opt/blitz/B.L.I.T.Z/backend

if [[ "${1:-}" != "nogen" ]]; then
  echo ">> regenerating sim config blob"
  python3 "$HERE/gen_config.py"
fi
BLOB="$HERE/out/config.b64"
[[ -f "$BLOB" ]] || { echo "!! $BLOB missing — run gen_config.py"; exit 1; }

declare -A NAMEFILE=(
  [pi-main]="$HERE/name.pi-main.txt"
  [pi-cam1]="$HERE/name.pi-cam1.txt"
  [pi-cam2]="$HERE/name.pi-cam2.txt"
)

for vm in pi-main pi-cam1 pi-cam2; do
  echo ">> pushing config to $vm"
  multipass exec "$vm" -- sudo mkdir -p "$DEST"
  multipass exec "$vm" -- sudo chown -R ubuntu:ubuntu /opt/blitz
  multipass transfer "$BLOB" "$vm:$DEST/config.b64"
  multipass transfer "${NAMEFILE[$vm]}" "$vm:$DEST/name.txt"
  multipass transfer "$HERE/basic_system_config.json" "$vm:$DEST/basic_system_config.json"
done
echo ">> config pushed to pi-main pi-cam1 pi-cam2"
