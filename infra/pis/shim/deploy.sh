#!/usr/bin/env bash
# Install the pi-shim systemd units. pi-main runs pos-extrapolator; the cam VMs
# run april-server. (Watchdog replacement per perception_plan.md §3.)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

install_unit() {  # vm  unit-file  unit-name
  local vm="$1" file="$2" name="$3"
  echo ">> $vm: installing $name"
  multipass transfer "$file" "$vm:/home/ubuntu/$name"
  multipass exec "$vm" -- sudo bash -c "
    install -m 0644 /home/ubuntu/$name /etc/systemd/system/$name
    systemctl daemon-reload
    systemctl enable $name
    systemctl restart $name
    rm -f /home/ubuntu/$name
  "
  multipass exec "$vm" -- systemctl is-active "$name" || true
}

install_unit pi-main "$HERE/pos-extrapolator.service" pos-extrapolator.service
install_unit pi-cam1 "$HERE/april-server.service"     april-server.service
install_unit pi-cam2 "$HERE/april-server.service"     april-server.service
echo ">> pi-shim units installed"
