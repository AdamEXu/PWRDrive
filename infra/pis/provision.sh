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
  krel="$(multipass exec "$name" -- uname -r)"
  if ! multipass exec "$name" -- modinfo v4l2loopback >/dev/null 2>&1; then
    log "$name: building v4l2loopback via dkms (kernel $krel)"
    multipass exec "$name" -- sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
      "linux-headers-${krel}" dkms v4l2loopback-dkms v4l2loopback-utils ffmpeg
  else
    log "$name: v4l2loopback module already present"
    multipass exec "$name" -- sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg
  fi

  # Persist: modules-load.d loads it at boot; modprobe.d sets its options.
  local modopts="devices=2 video_nr=10,11 card_label=\"${labels//,/\",\"}\" exclusive_caps=1"
  multipass exec "$name" -- sudo bash -c "
    echo v4l2loopback > /etc/modules-load.d/v4l2loopback.conf
    echo 'options v4l2loopback ${modopts}' > /etc/modprobe.d/v4l2loopback.conf
  "
  # Load now (reload if already loaded with wrong opts).
  multipass exec "$name" -- sudo modprobe -r v4l2loopback 2>/dev/null || true
  # shellcheck disable=SC2086
  multipass exec "$name" -- sudo modprobe v4l2loopback ${modopts}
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
    if multipass exec "$vm" -- ping -c1 -W1 "$host_ip" >/dev/null 2>&1; then
      echo "    $vm -> host ($host_ip): OK"
    else
      warn "    $vm -> host: FAIL"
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
# frames with wall-clock time.time() and the extrapolator fuses by timestamp,
# so host<->VM skew must stay small, <10ms target).
verify_clock_sync() {
  log "clock sync check (host wall clock vs each VM):"
  for vm in "${VMS[@]}"; do
    # ensure NTP is on
    multipass exec "$vm" -- sudo systemctl enable --now systemd-timesyncd >/dev/null 2>&1 || true
    local host_ns vm_ns skew_ms synced
    host_ns="$(python3 -c 'import time;print(time.time_ns())')"
    vm_ns="$(multipass exec "$vm" -- python3 -c 'import time;print(time.time_ns())')"
    skew_ms="$(python3 -c "print(f'{abs($vm_ns-$host_ns)/1e6:.2f}')")"
    synced="$(multipass exec "$vm" -- timedatectl show -p NTPSynchronized --value 2>/dev/null || echo '?')"
    local flag="OK"
    python3 -c "import sys; sys.exit(0 if $skew_ms < 10 else 1)" || flag="WARN(>10ms)"
    printf '    %-9s (%s): ~%s ms skew, NTPSynchronized=%s  %s\n' \
      "$vm" "${HOSTNAME[$vm]}" "$skew_ms" "$synced" "$flag"
  done
  warn "note: skew includes ~1-3ms multipass exec round-trip, so it overstates true clock offset."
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
