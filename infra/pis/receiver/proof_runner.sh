#!/usr/bin/env bash
# In-VM proof runner. Runs ENTIRELY inside a cam VM in a single invocation so
# there is no fragile process-backgrounding across the `multipass exec`
# boundary. Started by proof.sh via `multipass exec <vm> -- bash proof_runner.sh`.
#
# Starts the receiver in the background (nohup, fully detached from this shell),
# waits for the host feeder to connect + stream, runs the in-VM verifier
# (cscore for MJPG, OpenCV otherwise), prints the verifier output and a latency
# summary, then tears the receiver down. Exits non-zero on verifier failure.
#
# Args: <device> <port> <fps> <fmt> <verifier:cscore|opencv> <width> <height> <frames>
set -uo pipefail
DEV="$1"; PORT="$2"; FPS="$3"; FMT="$4"; VER="$5"; W="$6"; H="$7"; FRAMES="$8"
DEST=/opt/pwrdrive-receiver
LAT="/tmp/pwrdrive_lat_${FMT}.csv"
RECV_LOG="/tmp/pwrdrive_recv_${FMT}.log"

sudo pkill -f "receiver.py --device $DEV" 2>/dev/null || true
sleep 0.3

# Launch receiver fully detached so it survives this script's foreground work.
sudo -u ubuntu -g video nohup /usr/bin/python3 "${DEST}/receiver.py" \
    --device "$DEV" --port "$PORT" --fps "$FPS" --latency-log "$LAT" \
    </dev/null >"$RECV_LOG" 2>&1 &
disown

# wait for the receiver to listen
for _ in $(seq 1 30); do
  ss -tln | grep -q ":${PORT}\b" && break
  sleep 0.2
done

# signal readiness to the caller (host will start the feeder on seeing this)
echo "RECEIVER_READY"

# give the host feeder time to connect + prime the device, then verify
sleep 3

if [ "$VER" = "cscore" ]; then
  "${DEST}/venv/bin/python" "${DEST}/cscore_verify.py" --device "$DEV" \
      --pixfmt "$FMT" --width "$W" --height "$H" --fps "$FPS" \
      --frames "$FRAMES" --min-fps 25 2>&1 | grep -vE 'Attempting to connect|Connected to USB'
  rc=${PIPESTATUS[0]}
else
  "${DEST}/venv/bin/python" "${DEST}/verify.py" --device "$DEV" \
      --frames "$FRAMES" --width "$W" --height "$H" --min-fps 25 2>&1
  rc=$?
fi

# latency summary
if [ -s "$LAT" ]; then
  awk -F, 'NR>1{s+=$2;n++;if($2>mx)mx=$2;if(mn==""||$2<mn)mn=$2}
           END{if(n)printf "LATENCY %s mean=%.2fms min=%.2fms max=%.2fms n=%d\n",fmt,s/n,mn,mx,n}' \
      fmt="$FMT" "$LAT"
fi

sudo pkill -f "receiver.py --device $DEV" 2>/dev/null || true
exit "$rc"
