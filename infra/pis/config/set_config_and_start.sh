#!/usr/bin/env bash
# Deliver config + start processes the REAL way: HTTP POST to each VM's watchdog,
# exactly as the robot's 2026Rebuilt deployment (backend/deployment/pi_api.py)
# does over the field network.
#
#   POST http://<vm>:5000/set/config     {"config": <b64>, "config_base64": <b64>}
#   POST http://<vm>:5000/set/processes  {"process_types": [<names>]}
#
# The watchdog writes the blob to config/config.b64 and spawns each process with
# --config-file-path/--name-file-path/--basic-system-config-file-path injected by
# watchdog/process_starter.py. No pi-shim involved.
#
# Process assignment mirrors backend/deploy.py pi_name_to_process_types():
#   pi-main            -> position-extrapolator
#   pi-cam1/agatha-king-> april-server
#   pi-cam2/tynan      -> april-server
#
# Usage: infra/pis/config/set_config_and_start.sh [nogen]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

[[ "${1:-}" == "nogen" ]] || python3 "$HERE/gen_config.py"
BLOB_FILE="$HERE/out/config.b64"
[[ -f "$BLOB_FILE" ]] || { echo "!! $BLOB_FILE missing"; exit 1; }
BLOB="$(tr -d '[:space:]' < "$BLOB_FILE")"

declare -A IP=( [pi-main]=192.168.252.2 [pi-cam1]=192.168.252.3 [pi-cam2]=192.168.252.4 )
declare -A PROC=(
  [pi-main]='["position-extrapolator"]'
  [pi-cam1]='["april-server"]'
  [pi-cam2]='["april-server"]'
)

post() {  # url  json
  curl -fsS -m 10 -X POST -H 'Content-Type: application/json' -d "$2" "$1"
}

for vm in pi-main pi-cam1 pi-cam2; do
  ip="${IP[$vm]}"
  echo ">> [$vm] POST /set/config"
  # Send config via a temp file to avoid arg-length limits on the 18KB blob.
  tmp="$(mktemp)"; printf '{"config":"%s","config_base64":"%s"}' "$BLOB" "$BLOB" > "$tmp"
  curl -fsS -m 15 -X POST -H 'Content-Type: application/json' --data-binary "@$tmp" \
    "http://$ip:5000/set/config" && echo
  rm -f "$tmp"
  echo ">> [$vm] POST /set/processes ${PROC[$vm]}"
  post "http://$ip:5000/set/processes" "{\"process_types\": ${PROC[$vm]}}" && echo
done
echo ">> config + processes delivered to all VMs via watchdog"
