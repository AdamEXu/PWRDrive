#!/usr/bin/env bash
#
# proof.sh -- prove the virtual camera pipeline end-to-end.
#
# For each pixel format:
#   1. start the host feeder streaming synthetic 800x600 frames into pi-cam1's
#      /dev/video10 (via the receiver daemon over TCP),
#   2. run the OpenCV verifier INSIDE pi-cam1 to read 100 frames back, decode
#      the embedded frame counter, check continuity + fps,
#   3. also capture host->VM per-frame latency.
#
# The receiver systemd service is already listening (installed by provision.sh).
#
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

VM="${PROOF_VM:-pi-cam1}"
DEVICE="${PROOF_DEVICE:-/dev/video10}"
PORT="${PROOF_PORT:-5010}"
W=800
H=600
FPS="${PROOF_FPS:-30}"
FRAMES=100
FORMATS=(YUYV GRAY8)

log() { echo -e "\033[1;35m[proof]\033[0m $*"; }

vm_ip() { multipass info "$1" --format csv 2>/dev/null | awk -F, 'NR==2{print $3}'; }
IP="$(vm_ip "$VM")"
log "target VM $VM @ $IP, device $DEVICE"

# Ensure host feeder deps are synced (standalone uv project).
log "syncing host feeder env (uv) ..."
( cd "$SCRIPT_DIR/feeder" && uv sync --quiet )

overall=0
for fmt in "${FORMATS[@]}"; do
  log "=========== format: $fmt ==========="
  latlog="/tmp/pwrdrive_lat_${fmt}.csv"

  # Restart receiver clean so its latency log is fresh for this format.
  multipass exec "$VM" -- sudo systemctl restart pwrdrive-receiver.service
  # Point the receiver at a latency log for this run.
  multipass exec "$VM" -- sudo bash -c "systemctl stop pwrdrive-receiver.service; \
    nohup python3 /opt/pwrdrive-receiver/receiver.py --device $DEVICE --port $PORT \
    --latency-log $latlog >/tmp/receiver_${fmt}.log 2>&1 & sleep 1"

  # Start the host feeder in the background; give it a moment to connect + stream.
  log "starting feeder ($fmt, ${W}x${H} @ ${FPS}fps) ..."
  ( cd "$SCRIPT_DIR/feeder" && uv run python feeder.py \
      --host "$IP" --port "$PORT" --width "$W" --height "$H" \
      --pixfmt "$fmt" --fps "$FPS" --count 300 \
      >/tmp/pwrdrive_feeder_${fmt}.log 2>&1 ) &
  feeder_pid=$!
  sleep 2  # let frames start flowing before the reader opens the device

  log "running in-VM verifier ..."
  set +e
  out="$(multipass exec "$VM" -- /opt/pwrdrive-receiver/venv/bin/python \
    /opt/pwrdrive-receiver/verify.py --device "$DEVICE" \
    --frames "$FRAMES" --width "$W" --height "$H" --min-fps 25 2>&1)"
  rc=$?
  set -e
  echo "$out"

  wait "$feeder_pid" 2>/dev/null || true
  # Restore the persistent receiver service.
  multipass exec "$VM" -- sudo pkill -f "receiver.py" 2>/dev/null || true
  multipass exec "$VM" -- sudo systemctl start pwrdrive-receiver.service

  # Latency summary from the receiver's CSV.
  lat="$(multipass exec "$VM" -- bash -c "
    if [ -f $latlog ]; then
      awk -F, 'NR>1{s+=\$2; n++; if(\$2>mx)mx=\$2} END{if(n)printf \"mean=%.2fms max=%.2fms n=%d\", s/n, mx, n}' $latlog
    fi" 2>/dev/null || true)"
  log "$fmt latency: ${lat:-n/a}"

  if [ "$rc" -ne 0 ]; then
    overall=1
    log "$fmt: FAILED"
  else
    log "$fmt: PASSED"
  fi
done

if [ "$overall" -eq 0 ]; then
  log "ALL FORMATS PASSED"
else
  log "SOME FORMATS FAILED"
fi
exit "$overall"
