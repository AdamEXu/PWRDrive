# PWRDrive emulated Pi network

Stands up three Ubuntu ARM64 Multipass VMs on a Mac that emulate the team's
three real Raspberry Pis, with **virtual V4L2 cameras** so the team's real
camera code reads synthetic frames from `/dev/videoN` believing they are USB
cameras. This is the perception-in-the-loop substrate for PWRDrive's sim.

## Topology

| VM        | hostname  | aliases        | IP              | camera devices                                   |
|-----------|-----------|----------------|-----------------|--------------------------------------------------|
| (host)    | —         | —              | `192.168.252.1` | — (bridge100, multipass subnet)                  |
| `pi-main` | `pi-main` | —              | `192.168.252.2` | — (compute Pi, no cameras)                        |
| `pi-cam1` | `pi-cam1` | `agatha-king`  | `192.168.252.3` | `/dev/video10` = `front_left`, `/dev/video11` = `rear_left`  |
| `pi-cam2` | `pi-cam2` | `tynan`        | `192.168.252.4` | `/dev/video10` = `front_right`, `/dev/video11` = `rear_right` |

- All VMs: 8G RAM / 4 vCPU / 20G disk, Ubuntu 26.04 LTS (kernel `7.0.0-generic`).
- IPs are assigned by multipass's built-in DHCP on `bridge100` (`192.168.252.0/24`).
  They are stable in practice but not statically reserved — re-check with
  `multipass list` if a VM is recreated.
- **mDNS** via avahi: VMs also resolve each other as `pi-main.local` etc.
- **/etc/hosts**: `provision.sh` writes a managed block into every VM mapping
  all three VM names **plus the camera aliases** `agatha-king` → pi-cam1 and
  `tynan` → pi-cam2, because the team's camera config binds cameras to those Pi
  names.

## Camera stack (v4l2loopback)

On Ubuntu 26.04 (kernel 7.0.x) there is **no `linux-modules-extra` package that
ships `v4l2loopback`**. The module is built from **`v4l2loopback-dkms`** (v0.15.3)
against the running kernel — `provision.sh` installs `linux-headers-$(uname -r)`,
`dkms`, and `v4l2loopback-dkms`, then builds and loads it.

Each cam VM loads the module with **2 devices**, `exclusive_caps=1` (many
consumers, including OpenCV's V4L2 backend and the team's camera code, require
it), and per-device `card_label`s. Persistence across reboot:

- `/etc/modules-load.d/v4l2loopback.conf` → loads the module at boot
- `/etc/modprobe.d/v4l2loopback.conf` → sets `devices`, `video_nr`, `card_label`,
  `exclusive_caps`

Verify inside a VM: `v4l2-ctl --list-devices`.

## The proof pipeline

Frames flow: **host renders synthetic frames → TCP → receiver daemon in VM →
`/dev/video10` → OpenCV `VideoCapture` in VM reads them back**.

```
 host (Mac)                              pi-cam1 VM
 ┌─────────────┐   TCP 5010    ┌────────────────────────────────┐
 │ feeder.py   │──────────────▶│ receiver.py ──▶ /dev/video10   │
 │ (uv project)│  handshake +  │ (v4l2loopback out via ioctl)   │
 │ renders     │  framed raw   │            │                   │
 │ 800x600 +   │  frames       │            ▼                   │
 │ counter     │               │ verify.py: cv2.VideoCapture    │
 └─────────────┘               │  reads 100 frames, decodes     │
                               │  counter, checks fps+continuity│
                               └────────────────────────────────┘
```

- **Frame counter**: each frame encodes its index as a row of binary on/off
  blocks along the top edge (plus a big human-readable number). The VM-side
  verifier decodes it to prove *content* correctness and frame *continuity*
  (no drops/dupes), not just that *some* frame arrived.
- **Latency**: the feeder stamps each frame with `time.time_ns()`; the receiver
  logs `now - stamp` per frame. This is host→VM wall-clock latency (the two
  clocks are the same physical Mac clock, so it's meaningful end-to-end).
- **Wire protocol**: 32-byte handshake (`magic`, version, `w`, `h`, `pixfmt`)
  then per-frame `(u32 length, u64 stamp_ns, payload)`. See `receiver/receiver.py`.

### Pixel formats

The pipeline is format-parameterized (the feeder picks per `--pixfmt`, the
receiver is told via the handshake). Supported and proven: **YUYV** (packed
YUV 4:2:2, 16bpp), **GRAY8** (8bpp mono), and **MJPG** (the feeder can emit it;
raw formats are the proof targets). YUYV and GRAY8 are what real USB cameras
most commonly expose.

## Proof results

Measured on this Mac (`./provision.sh --proof`), pi-cam1 `/dev/video10`,
800×600, feeder @ 30 fps, verifier reads 100 frames:

<!-- PROOF_RESULTS -->
_Run `./provision.sh --proof` (or `./proof.sh`) to populate. Latest run:_

| format | VM read fps | frames | continuity | host→VM latency        |
|--------|-------------|--------|------------|------------------------|
| YUYV   | _TBD_       | 100    | _TBD_      | _TBD_                  |
| GRAY8  | _TBD_       | 100    | _TBD_      | _TBD_                  |
<!-- /PROOF_RESULTS -->

## Host memory pressure

With all three VMs running, multipass/qemu allocate guest RAM on demand, so
real host usage is far below the 24G nominal (3×8G). Check live:

```
memory_pressure -Q      # or: vm_stat
```

<!-- MEM_RESULTS -->
_Latest reading: TBD (run `./provision.sh`)._
<!-- /MEM_RESULTS -->

## Usage

```bash
cd infra/pis

./provision.sh              # create + configure all 3 VMs (idempotent)
./provision.sh --proof      # provision, then run the camera proof
./proof.sh                  # just run the proof (VMs must be provisioned)
./provision.sh --teardown   # multipass delete + purge all 3 VMs
```

`provision.sh` is idempotent: re-running skips already-satisfied steps (VM
launch, hostname, base apt install via a marker file, v4l2loopback build). It's
safe to run from scratch on a machine that only has `multipass` installed.

### Streaming real/synthetic frames manually

```bash
# host: stream YUYV forever into pi-cam2's front_right camera
cd infra/pis/feeder
uv run python feeder.py --host 192.168.252.4 --port 5010 \
    --pixfmt YUYV --width 800 --height 600 --fps 30

# in the VM the receiver daemon (systemd: pwrdrive-receiver) writes to
# /dev/video10; open it with any V4L2 consumer, e.g.:
multipass exec pi-cam2 -- /opt/pwrdrive-receiver/venv/bin/python \
    /opt/pwrdrive-receiver/verify.py --device /dev/video10 --frames 100
```

The receiver runs as a **systemd service** (`pwrdrive-receiver.service`,
installed by `receiver/install.sh`) listening on TCP 5010, writing to
`/dev/video10`. To target `/dev/video11` (the rear cameras) run a second
receiver instance on a different port, or reconfigure the unit.

## Files

```
infra/pis/
  provision.sh          idempotent orchestrator (all 3 VMs, from scratch)
  proof.sh              end-to-end camera proof (YUYV + GRAY8)
  feeder/               HOST sender — standalone uv project (own pyproject)
    feeder.py           renders synthetic frames, streams over TCP
    pyproject.toml      numpy + opencv-python-headless (NOT the main project)
  receiver/             VM daemon + installer
    receiver.py         TCP -> /dev/videoN writer (stdlib only)
    v4l2_out.py         V4L2 output ioctl helper (ctypes/fcntl, no deps)
    verify.py           in-VM OpenCV read-back + counter/fps/continuity check
    install.sh          copies code, builds verifier venv, installs systemd unit
```

## Teardown

```bash
./provision.sh --teardown     # == multipass delete pi-main pi-cam1 pi-cam2 && multipass purge
```

To remove just the cameras without deleting VMs: inside a cam VM,
`sudo modprobe -r v4l2loopback` and delete `/etc/modules-load.d/v4l2loopback.conf`
+ `/etc/modprobe.d/v4l2loopback.conf`.
