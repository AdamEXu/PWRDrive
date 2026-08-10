#!/usr/bin/env bash
# Installs the SECOND receiver instance INSIDE a cam VM: TCP :5011 -> /dev/video11
# (the rear camera). The primary install.sh unit covers :5010 -> /dev/video10 only;
# the perception frame bridge (pwrdrive/perception/bridge.py) needs both.
#
# Run inside a cam VM (or via `multipass exec pi-cam1 -- sudo bash` after transfer):
#   sudo bash install11.sh
#
# Requires the primary receiver to be installed already (/opt/pwrdrive-receiver).
set -euo pipefail

DEST=/opt/pwrdrive-receiver
[ -f "${DEST}/receiver.py" ] || { echo "primary receiver not installed (run install.sh)"; exit 1; }

sudo tee /etc/systemd/system/pwrdrive-receiver-11.service >/dev/null <<UNIT
[Unit]
Description=PWRDrive camera receiver (v4l2loopback feeder sink, /dev/video11)
After=network-online.target systemd-modules-load.service
Wants=network-online.target

[Service]
Type=simple
User=ubuntu
SupplementaryGroups=video
ExecStart=/usr/bin/python3 ${DEST}/receiver.py --device /dev/video11 --port 5011
Restart=always
RestartSec=2
WorkingDirectory=${DEST}

[Install]
WantedBy=multi-user.target
UNIT

sudo systemctl daemon-reload
sudo systemctl enable pwrdrive-receiver-11.service
sudo systemctl restart pwrdrive-receiver-11.service
echo "[install11] active: $(systemctl is-active pwrdrive-receiver-11.service)"
