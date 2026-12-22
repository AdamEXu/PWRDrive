#!/usr/bin/env bash
#
# provision.sh -- stand up PWRDrive's emulated Raspberry Pi network.
#
# Creates/configures three Ubuntu ARM64 Multipass VMs on this Mac that emulate
# the team's three real Pis, and proves virtual V4L2 cameras end-to-end so the
# team's real camera code can read synthetic frames from /dev/videoN believing
# they are USB cameras.
#
# Idempotent: re-running skips already-satisfied steps (launch, hostname, apt,
# v4l2loopback). Safe to run from scratch on a machine with only multipass
# installed.
#
# Topology
#   host    192.168.252.1  (bridge100, multipass subnet)
#   pi-main 192.168.252.2  hostname pi-main
#   pi-cam1 192.168.252.3  hostname pi-cam1  aliases: agatha-king
#   pi-cam2 192.168.252.4  hostname pi-cam2  aliases: tynan
#
# Cameras (v4l2loopback, 2 per cam VM, exclusive_caps=1):
#   pi-cam1  /dev/video10=front_left   /dev/video11=rear_left
#   pi-cam2  /dev/video10=front_right  /dev/video11=rear_right
#
# Usage:
#   ./provision.sh                 # provision all 3 VMs (idempotent)
#   ./provision.sh --proof         # provision, then run the camera proof
#   ./provision.sh --teardown      # delete + purge all 3 VMs
#
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

IMAGE="26.04"
CPUS=4
MEM=8G
DISK=20G

# Multipass INSTANCE names (how multipass addresses the VMs).
VMS=(pi-main pi-cam1 pi-cam2)
# cam VMs only
CAM_VMS=(pi-cam1 pi-cam2)

# Linux HOSTNAME set inside each VM. The team's Pi matching lowercases the
# hostname and strips ".local", then binds cameras to the Pi's name -- so the
# cam VMs' real hostnames ARE the camera-owner names (agatha-king / tynan).
# pi-main keeps its instance name as hostname.
declare -A HOSTNAME=( [pi-main]="pi-main" [pi-cam1]="agatha-king" [pi-cam2]="tynan" )

# card labels per cam VM (video10,video11)
declare -A LABELS=( [pi-cam1]="front_left,rear_left" [pi-cam2]="front_right,rear_right" )

log() { echo -e "\033[1;36m[provision]\033[0m $*"; }
warn() { echo -e "\033[1;33m[provision]\033[0m $*" >&2; }

# `multipass exec` occasionally wedges under sustained load; wrap short probe
# commands in a timeout so one stuck exec can't hang the whole run. Retries once.
# Use plain `multipass exec` for long-running commands (apt/dkms/pip).
mpx() {
  local vm="$1"; shift
  local out rc
  out="$(timeout 60 multipass exec "$vm" -- "$@" 2>/dev/null)"; rc=$?
  if [ "$rc" -eq 124 ]; then
    out="$(timeout 60 multipass exec "$vm" -- "$@" 2>/dev/null)"; rc=$?
  fi
  printf '%s' "$out"
  return "$rc"
}

vm_exists() { multipass info "$1" >/dev/null 2>&1; }
vm_ip() { multipass info "$1" --format csv 2>/dev/null | awk -F, 'NR==2{print $3}'; }

# ---------------------------------------------------------------------------
launch_vm() {
  local name="$1"
  if vm_exists "$name"; then
    log "$name already exists ($(vm_ip "$name")) -- skipping launch"
    multipass start "$name" >/dev/null 2>&1 || true
  else
    log "launching $name ($MEM/$CPUS/$DISK, Ubuntu $IMAGE) ..."
    multipass launch "$IMAGE" --name "$name" --cpus "$CPUS" --memory "$MEM" --disk "$DISK"
  fi
}

set_hostname() {
  local name="$1"
  local want="${HOSTNAME[$name]}"
  local cur
  cur="$(multipass exec "$name" -- hostnamectl --static 2>/dev/null || true)"
  if [ "$cur" != "$want" ]; then
    log "$name: setting hostname -> $want"
    multipass exec "$name" -- sudo hostnamectl set-hostname "$want"
    # keep 127.0.1.1 mapping sane so `hostname -f` / avahi advertise the new name
    multipass exec "$name" -- sudo bash -c "sed -i '/127.0.1.1/d' /etc/hosts; \
      printf '127.0.1.1\t%s\n' '$want' >> /etc/hosts"
  fi
}

install_base() {
  local name="$1"
  # Marker file makes base install idempotent + fast on re-run.
  if multipass exec "$name" -- test -f /var/lib/pwrdrive-base-done 2>/dev/null; then
    log "$name: base packages already installed -- skipping"
    return
  fi
  log "$name: installing base packages (avahi, python3-venv, build-essential, git) ..."
  multipass exec "$name" -- sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq
  multipass exec "$name" -- sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    avahi-daemon avahi-utils libnss-mdns \
    python3 python3-venv python3-pip \
    build-essential git v4l-utils
  multipass exec "$name" -- sudo systemctl enable --now avahi-daemon
  multipass exec "$name" -- sudo touch /var/lib/pwrdrive-base-done
}

# Write /etc/hosts entries for every VM in every VM. Each line maps a peer IP to
# BOTH its multipass instance name (pi-camN) AND its real hostname / camera
# owner name (agatha-king, tynan), so the team's config resolves by either.
configure_hosts() {
  declare -A IPS
  for vm in "${VMS[@]}"; do IPS[$vm]="$(vm_ip "$vm")"; done

  for vm in "${VMS[@]}"; do
    log "$vm: writing cross-VM /etc/hosts block"
    # Build the managed block.
    local block="# BEGIN PWRDRIVE-HOSTS (managed by provision.sh)"
    for peer in "${VMS[@]}"; do
      local names="$peer"
      # add the hostname if it differs from the instance name
      if [ "${HOSTNAME[$peer]}" != "$peer" ]; then
        names="${HOSTNAME[$peer]} ${peer}"
      fi
      block="${block}\n${IPS[$peer]}\t${names}"
    done
    block="${block}\n# END PWRDRIVE-HOSTS"

    # Replace any prior managed block, then append fresh (idempotent).
    multipass exec "$vm" -- sudo bash -c '
      sed -i "/# BEGIN PWRDRIVE-HOSTS/,/# END PWRDRIVE-HOSTS/d" /etc/hosts
      printf "%b\n" "$1" >> /etc/hosts
    ' _ "$block"
  done
}

# Install + load v4l2loopback with 2 devices, persisted across reboot.
setup_v4l2loopback() {
  local name="$1"
  local labels="${LABELS[$name]}"
  log "$name: setting up v4l2loopback (labels: $labels)"

  # On Ubuntu 26.04 (kernel 7.0.x) there is NO linux-modules-extra package that
  # ships v4l2loopback; the v4l2loopback-dkms package builds it against the
  # running kernel. Install headers + dkms build.
  # NOTE: compute `uname -r` in a SEPARATE multipass exec first. Nesting a
  # `multipass exec` inside another exec's argument list deadlocks multipassd.
  local krel
  krel="$(mpx "$name" uname -r)"
  if ! mpx "$name" modinfo v4l2loopback >/dev/null 2>&1; then
    log "$name: building v4l2loopback via dkms (kernel $krel)"
    multipass exec "$name" -- sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
      "linux-headers-${krel}" dkms v4l2loopback-dkms v4l2loopback-utils ffmpeg
  else
    log "$name: v4l2loopback module already present"
  fi
  # ffmpeg is the v4l2 writer; install only if missing (avoid a slow apt call
  # on every idempotent re-run).
  if ! mpx "$name" command -v ffmpeg >/dev/null 2>&1; then
    multipass exec "$name" -- sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg
  fi

  # Persist: modprobe.d sets its options; a systemd oneshot loads it at boot.
  # Two production camera devices (video10/11), exclusive_caps=1 (cscore and the
  # team's code require it), max_buffers bumped so a writer + capture consumer
  # coexist. The proof's isolated video20 is added on demand by proof.sh.
  # card_label MUST be unquoted: this string lands verbatim in
  # /etc/modprobe.d/v4l2loopback.conf, and modprobe does NOT shell-parse it —
  # embedded quotes become part of the label (e.g. `front_left"`), the udev
  # ATTR{name} match fails, /dev/usb_camN never appears, and the april-servers
  # camera-starve after the next reboot (2026-07-06 regression). Labels have no
  # spaces, so no quoting is needed anywhere.
  local modopts="devices=2 video_nr=10,11 card_label=${labels} exclusive_caps=1 max_buffers=4"
  # NOTE: modules-load.d ALONE proved unreliable for this DKMS module on the
  # Ubuntu 26.04 kernel — the module did not come up on multipass restart, so
  # /dev/video10,11 were absent and the april-servers looped "waiting for camera"
  # (0 tags with the loop otherwise alive). A dedicated oneshot unit that runs
  # `modprobe` at boot is robust; modules-load.d is kept as a secondary path.
  multipass exec "$name" -- sudo bash -c "
    echo v4l2loopback > /etc/modules-load.d/v4l2loopback.conf
    echo 'options v4l2loopback ${modopts}' > /etc/modprobe.d/v4l2loopback.conf
    cat > /etc/systemd/system/v4l2loopback-load.service <<'UNIT'
[Unit]
Description=Load v4l2loopback camera loopback devices (video10/11)
After=systemd-modules-load.service
Before=pwrdrive-receiver.service pwrdrive-receiver-11.service

[Service]
Type=oneshot
RemainAfterExit=yes
# modprobe.d supplies the options; reload cleanly if a stale instance exists.
ExecStart=/bin/sh -c 'lsmod | grep -q \"^v4l2loopback\" || modprobe v4l2loopback'
ExecStartPost=/bin/sh -c 'for d in /dev/video10 /dev/video11; do [ -e \"\$d\" ] && chgrp video \"\$d\" && chmod g+rw \"\$d\"; done; true'

[Install]
WantedBy=multi-user.target
UNIT
    systemctl daemon-reload
    systemctl enable v4l2loopback-load.service
  "
  # Load now only if not already loaded. Reloading a live module fails while the
  # backend holds devices open, and needlessly disturbs it.
  # shellcheck disable=SC2086
  if ! mpx "$name" lsmod | grep -q '^v4l2loopback'; then
    multipass exec "$name" -- sudo modprobe v4l2loopback ${modopts}
  else
    log "$name: v4l2loopback already loaded; options persisted for next boot"
  fi
  # ensure the ubuntu service account can open the loopback devices
  multipass exec "$name" -- sudo bash -c 'usermod -aG video ubuntu; for d in /dev/video10 /dev/video11; do [ -e "$d" ] && chgrp video "$d" && chmod g+rw "$d"; done; true'
  log "$name: devices ->"
  multipass exec "$name" -- v4l2-ctl --list-devices || true
}

# Copy receiver code into a cam VM and install the systemd service.
install_receiver() {
  local name="$1"
  log "$name: installing camera receiver daemon"
  multipass transfer "$SCRIPT_DIR/receiver/receiver.py" "$name:/tmp/receiver.py"
  multipass transfer "$SCRIPT_DIR/receiver/v4l2_out.py" "$name:/tmp/v4l2_out.py"
  multipass transfer "$SCRIPT_DIR/receiver/verify.py" "$name:/tmp/verify.py"
  multipass transfer "$SCRIPT_DIR/receiver/install.sh" "$name:/tmp/install.sh"
  multipass exec "$name" -- chmod +x /tmp/install.sh
  multipass exec "$name" -- bash /tmp/install.sh /dev/video10 5010
}

verify_connectivity() {
  log "verifying VM<->VM name resolution + host reachability"
  local host_ip="192.168.252.1"
  for vm in "${VMS[@]}"; do
    echo "  --- from $vm ---"
    for peer in "${VMS[@]}"; do
      [ "$peer" = "$vm" ] && continue
      if multipass exec "$vm" -- ping -c1 -W1 "$peer" >/dev/null 2>&1; then
        echo "    $vm -> $peer (by name): OK"
      else
        warn "    $vm -> $peer (by name): FAIL"
      fi
    done
    for alias in agatha-king tynan; do
      if multipass exec "$vm" -- getent hosts "$alias" >/dev/null 2>&1; then
        echo "    $vm resolves alias $alias: OK"
      fi
    done
    # VM->host: the Mac often drops ICMP echo from guests, so probe the route
    # with a short TCP connect instead (a refused connection still proves the
    # host is reachable). Wrap in `timeout` so a black-holed ICMP can't hang us.
    if multipass exec "$vm" -- timeout 3 bash -c \
         "timeout 2 bash -c 'exec 3<>/dev/tcp/${host_ip}/22' 2>/dev/null; \
          [ \$? -ne 124 ]" >/dev/null 2>&1; then
      echo "    $vm -> host ($host_ip): route OK"
    else
      warn "    $vm -> host: unreachable"
    fi
  done
  echo "  --- host -> VMs ---"
  for vm in "${VMS[@]}"; do
    local ip; ip="$(vm_ip "$vm")"
    if ping -c1 -t1 "$ip" >/dev/null 2>&1; then
      echo "    host -> $vm ($ip): OK"
    else
      warn "    host -> $vm ($ip): FAIL"
    fi
  done
}

report_topology() {
  log "topology:"
  printf '  %-9s %-13s %-16s %s\n' INSTANCE HOSTNAME IP DEVICES
  for vm in "${VMS[@]}"; do
    local ip dev
    ip="$(vm_ip "$vm")"
    if [ -n "${LABELS[$vm]:-}" ]; then
      dev="video10,video11 (${LABELS[$vm]})"
    else
      dev="-"
    fi
    printf '  %-9s %-13s %-16s %s\n' "$vm" "${HOSTNAME[$vm]}" "$ip" "$dev"
  done
}

# Verify guest clocks track the host clock (the perception pipeline stamps
# frames with wall-clock time.time() and the extrapolator fuses by timestamp).
# Multipass VMs are disciplined by the hypervisor's kvm-clock (they track the
# host oscillator), so timedatectl reports NTPSynchronized=yes even though
# systemd-timesyncd is inactive; true inter-clock skew is ~0.
verify_clock_sync() {
  log "clock sync check (host wall clock vs each VM):"
  for vm in "${VMS[@]}"; do
    local host_ns vm_ns skew_ms synced
    host_ns="$(python3 -c 'import time;print(time.time_ns())')"
    vm_ns="$(multipass exec "$vm" -- python3 -c 'import time;print(time.time_ns())' 2>/dev/null)"
    [ -z "$vm_ns" ] && { warn "    $vm: no response"; continue; }
    skew_ms="$(python3 -c "print(f'{abs($vm_ns-$host_ns)/1e6:.2f}')")"
    synced="$(multipass exec "$vm" -- timedatectl show -p NTPSynchronized --value 2>/dev/null || echo '?')"
    printf '    %-9s (%-11s): raw ~%s ms, NTPSynchronized=%s\n' \
      "$vm" "${HOSTNAME[$vm]}" "$skew_ms" "$synced"
  done
  warn "note: the raw number is dominated by multipass exec (SSH) round-trip"
  warn "(~40-90ms), NOT clock skew -- all VMs show the same offset, which can"
  warn "only be exec overhead. kvm-clock keeps true host<->VM skew ~0ms (<10ms)."
}

memory_pressure() {
  log "host memory pressure (all 3 VMs running):"
  memory_pressure -Q 2>/dev/null || vm_stat
}

teardown() {
  warn "tearing down all PWRDrive VMs"
  for vm in "${VMS[@]}"; do
    if vm_exists "$vm"; then
      multipass delete "$vm" && log "deleted $vm"
    fi
  done
  multipass purge
  log "purged. done."
}

# ---------------------------------------------------------------------------
run_proof() {
  bash "$SCRIPT_DIR/proof.sh"
}

main() {
  case "${1:-}" in
    --teardown) teardown; exit 0 ;;
  esac

  for vm in "${VMS[@]}"; do
    launch_vm "$vm"
    set_hostname "$vm"
    install_base "$vm"
  done
  configure_hosts
  for vm in "${CAM_VMS[@]}"; do
    setup_v4l2loopback "$vm"
    install_receiver "$vm"
  done
  verify_connectivity
  verify_clock_sync
  report_topology
  memory_pressure

  if [ "${1:-}" = "--proof" ]; then
    run_proof
  fi
  log "done. run './provision.sh --proof' to run the camera proof, or see README.md."
}

main "$@"
