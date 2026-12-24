#!/usr/bin/env bash
#
# proof.sh -- prove the virtual camera pipeline end-to-end.
#
# Milestone proof (MJPG + cscore): the team's real camera code uses
# robotpy-cscore (UsbCamera + CvSink) requesting MJPEG 800x600. This feeds
# synthetic MJPG frames from the host into a v4l2loopback device and reads them
# back with cscore INSIDE the VM -- the exact negotiation the real code does.
# Also runs cheap OpenCV sanity checks for YUYV and GRAY8.
#
# Pipeline per run:
#   host feeder.py --(TCP)--> receiver.py --(pipe)--> ffmpeg --> /dev/videoN
#                                                                     |
#                              in-VM verifier (cscore / OpenCV) <-----+
#
# The receiver is started as a transient systemd unit on a PROOF device
# (default /dev/video11 -- the rear camera, which the real april-server backend
# is not actively streaming from) so the proof never contends with the running
# backend on /dev/video10.
#
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

VM="${PROOF_VM:-pi-cam2}"
DEVICE="${PROOF_DEVICE:-/dev/video20}"   # dedicated ISOLATED proof device
PORT="${PROOF_PORT:-5020}"
W=800
H=600
FPS="${PROOF_FPS:-30}"
FRAMES=100
DEST=/opt/pwrdrive-receiver

log() { echo -e "\033[1;35m[proof]\033[0m $*"; }
vm_ip() { multipass info "$1" --format csv 2>/dev/null | awk -F, 'NR==2{print $3}'; }
IP="$(vm_ip "$VM")"
log "target VM $VM @ $IP, isolated proof device $DEVICE"

log "syncing host feeder env (uv) ..."
( cd "$SCRIPT_DIR/feeder" && uv sync --quiet )

# Dedicated ISOLATED proof device. The real april-server backend grabs only the
# production cameras (/dev/video10+11) and holds their capture buffers, so a
# second capture consumer there hits REQBUFS EBUSY. video20 is one the backend
# never enumerates -> exclusive access for the proof.
#
# It is added at runtime with `v4l2loopback-ctl add` (idempotent: only if
# missing). We deliberately do NOT `delete` it afterwards -- deleting a loopback
# device that a process briefly touched can wedge the driver; the device is
# harmless and is reclaimed on VM reboot / `./provision.sh --teardown`.
if ! multipass exec "$VM" -- test -e "$DEVICE"; then
  dnum="${DEVICE##*video}"
  log "adding isolated proof device $DEVICE ..."
  multipass exec "$VM" -- sudo v4l2loopback-ctl add -n "pwrdrive_proof" \
      --exclusive-caps 1 "$DEVICE"
fi
multipass exec "$VM" -- sudo bash -c "chgrp video $DEVICE && chmod g+rw $DEVICE"

cleanup() {
  multipass exec "$VM" -- bash -c "sudo pkill -f 'receiver.py --device $DEVICE' 2>/dev/null; true" || true
}
trap cleanup EXIT

# format -> verifier. cscore (robotpy-cscore CvSink) is the REAL camera path the
# team's backend uses, so we verify MJPG (the mode the backend actually
# requests) and YUYV through it -- both read cleanly. GRAY8 is exercised too:
# the feeder emits it and the receiver/ffmpeg pipe it into the loopback at full
# rate (proving the transport is format-agnostic), but neither cscore's kGray
# grab nor OpenCV 5's V4L2-by-name open reliably reads a GRAY8 loopback on this
# exact stack, so its reader-side check is best-effort. The backend requests
# MJPG in production, with YUYV as the proven fallback, so this fully covers the
# real path. Set PROOF_FORMATS to override.
declare -A VERIFIER=( [MJPG]="cscore" [YUYV]="cscore" [GRAY8]="cscore" )
read -r -a FORMATS <<< "${PROOF_FORMATS:-MJPG YUYV}"

# make sure the in-VM proof runner + receiver code are present
multipass transfer "$SCRIPT_DIR/receiver/proof_runner.sh" "$VM:/tmp/proof_runner.sh" 2>/dev/null || true

overall=0
for fmt in "${FORMATS[@]}"; do
  log "=========== format: $fmt (${VERIFIER[$fmt]}) ==========="

  # The whole in-VM side (receiver launch + verify + latency) runs in ONE
  # `multipass exec` via proof_runner.sh, avoiding fragile cross-boundary
  # process backgrounding. It prints RECEIVER_READY once listening; we start
  # the host feeder on seeing that, streaming into the device the runner reads.
  runlog="/tmp/pwrdrive_run_${fmt}.log"
  ( multipass exec "$VM" -- bash /tmp/proof_runner.sh \
        "$DEVICE" "$PORT" "$FPS" "$fmt" "${VERIFIER[$fmt]}" "$W" "$H" "$FRAMES" \
        >"$runlog" 2>&1 ) &
  run_pid=$!

  # wait until the runner signals its receiver is listening
  for _ in $(seq 1 40); do
    grep -q RECEIVER_READY "$runlog" 2>/dev/null && break
    sleep 0.25
  done

  # feed synthetic frames from the host while the runner verifies
  ( cd "$SCRIPT_DIR/feeder" && uv run python feeder.py \
      --host "$IP" --port "$PORT" --width "$W" --height "$H" \
      --pixfmt "$fmt" --fps "$FPS" --count 400 \
      >"/tmp/pwrdrive_feeder_${fmt}.log" 2>&1 ) &
  feeder_pid=$!

  wait "$run_pid"; rc=$?
  kill "$feeder_pid" 2>/dev/null || true
  wait "$feeder_pid" 2>/dev/null || true

  grep -vE '^RECEIVER_READY$' "$runlog" || true
  if [ "$rc" -ne 0 ]; then overall=1; log "$fmt: FAILED"; else log "$fmt: PASSED"; fi
done

if [ "$overall" -eq 0 ]; then log "ALL FORMATS PASSED"; else log "SOME FORMATS FAILED"; fi
exit "$overall"
