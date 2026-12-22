#!/usr/bin/env bash
# One-shot health view of the Wave-B REAL stack across all emulated Pi VMs:
# autobahn node, the B.L.I.T.Z watchdog (startup.service), and the backend
# processes the watchdog has spawned.
set -euo pipefail

for vm in pi-main pi-cam1 pi-cam2; do
  echo "--- $vm ---"
  # `</dev/null` is REQUIRED: without it multipass consumes the caller's stdin
  # (e.g. make's) and the loop re-fires endlessly.
  multipass exec "$vm" -- bash -lc '
    printf "  %-16s %-10s\n" autobahn "$(systemctl is-active autobahn.service 2>/dev/null)"
    printf "  %-16s %-10s restarts=%s\n" "startup(watchdog)" \
      "$(systemctl is-active startup.service 2>/dev/null)" \
      "$(systemctl show startup.service -p NRestarts --value 2>/dev/null)"
    for p in "backend/python/pos_extrapolator/main.py:pos-extrapolator" "backend/python/april/src/main.py:april-server"; do
      pat="${p%%:*}"; name="${p##*:}"
      # Match only the spawned "python -u backend/python/<mod>" cmdline (not the
      # watchdog, not the shell running this pgrep).
      pid="$(pgrep -f -- "-u $pat" 2>/dev/null | head -1 || true)"
      [ -n "$pid" ] && printf "  %-16s RUNNING (pid %s, spawned by watchdog)\n" "$name" "$pid"
    done
    true
  ' </dev/null || true
done
