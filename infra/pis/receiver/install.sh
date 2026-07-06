#!/usr/bin/env bash
# Installs the PWRDrive camera receiver INSIDE a cam VM.
# Idempotent: safe to re-run. Called by provision.sh via `multipass transfer`
# + `multipass exec`, but can also be run standalone inside a VM.
#
# Args:
#   $1  primary v4l2 device the receiver writes to   (default /dev/video10)
#   $2  TCP port to listen on                         (default 5010)
set -euo pipefail

DEVICE="${1:-/dev/video10}"
PORT="${2:-5010}"
DEST=/opt/pwrdrive-receiver

echo "[install] receiver -> ${DEST}, device=${DEVICE}, port=${PORT}"

SRC="$(cd "$(dirname "$0")" && pwd)"
sudo mkdir -p "${DEST}"
# receiver.py + v4l2_out.py are stdlib-only (no venv needed to run the daemon).
# verify.py (OpenCV) and cscore_verify.py (robotpy-cscore, the real camera path)
# need a venv so the proof can run in-VM.
sudo cp "${SRC}/receiver.py" "${SRC}/v4l2_out.py" \
        "${SRC}/verify.py" "${SRC}/cscore_verify.py" "${DEST}/"

# Ensure the service account (ubuntu) can open the loopback device.
sudo usermod -aG video ubuntu || true

# Python venv with OpenCV + robotpy-cscore for the verifiers.
if [ ! -d "${DEST}/venv" ]; then
  sudo python3 -m venv "${DEST}/venv"
fi
sudo "${DEST}/venv/bin/pip" install --quiet --upgrade pip
sudo "${DEST}/venv/bin/pip" install --quiet \
    "numpy>=2.0" "opencv-python-headless>=4.10" "robotpy-cscore"

# systemd unit so the receiver comes up on boot and restarts on failure.
sudo tee /etc/systemd/system/pwrdrive-receiver.service >/dev/null <<UNIT
[Unit]
Description=PWRDrive camera receiver (v4l2loopback feeder sink)
After=network-online.target systemd-modules-load.service
Wants=network-online.target

[Service]
Type=simple
User=ubuntu
SupplementaryGroups=video
ExecStart=/usr/bin/python3 ${DEST}/receiver.py --device ${DEVICE} --port ${PORT}
Restart=always
RestartSec=2
WorkingDirectory=${DEST}

[Install]
WantedBy=multi-user.target
UNIT

sudo systemctl daemon-reload
sudo systemctl enable pwrdrive-receiver.service
sudo systemctl restart pwrdrive-receiver.service
echo "[install] receiver service active: $(systemctl is-active pwrdrive-receiver.service)"
