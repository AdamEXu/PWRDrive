# PWRDrive emulated Pi network

Stands up three Ubuntu ARM64 Multipass VMs on a Mac that emulate the team's
three real Raspberry Pis, with **virtual V4L2 cameras** so the team's real
camera code reads synthetic frames from `/dev/videoN` believing they are USB
cameras. This is the perception-in-the-loop substrate for PWRDrive's sim.

## Topology

| instance  | hostname       | also resolves as | IP              | camera devices                                   |
|-----------|----------------|------------------|-----------------|--------------------------------------------------|
| (host)    | —              | —                | `192.168.252.1` | — (bridge100, multipass subnet)                  |
| `pi-main` | `pi-main`      | —                | `192.168.252.2` | — (compute Pi, no cameras)                        |
| `pi-cam1` | `agatha-king`  | `pi-cam1`        | `192.168.252.3` | `/dev/video10` = `front_left`, `/dev/video11` = `rear_left`  |
| `pi-cam2` | `tynan`        | `pi-cam2`        | `192.168.252.4` | `/dev/video10` = `front_right`, `/dev/video11` = `rear_right` |

- **Multipass instance name vs hostname**: multipass *addresses* the VMs as
  `pi-main` / `pi-cam1` / `pi-cam2` (used in every `multipass` command). The
  Linux *hostname* inside the cam VMs is set to the **camera-owner name**
  (`agatha-king` / `tynan`) because the team's Pi matching lowercases the
  hostname, strips `.local`, and binds cameras to that name. Both names resolve
  everywhere (via `/etc/hosts` + mDNS), so either works.
- All VMs: 8G RAM / 4 vCPU / 20G disk, Ubuntu 26.04 LTS (kernel `7.0.0-generic`,
  aarch64).
- IPs are assigned by multipass's built-in DHCP on `bridge100` (`192.168.252.0/24`).
  Stable in practice but not statically reserved — re-check with `multipass list`
  if a VM is recreated.
- **mDNS** via avahi: VMs also resolve each other as `agatha-king.local` etc.
- **/etc/hosts**: `provision.sh` writes a managed block into every VM mapping
  all three VM IPs to both their hostname and instance name.

Verified connectivity (from `./provision.sh`): every VM reaches every other by
hostname AND instance name AND alias; host↔VM reachable both directions (the
Mac drops guest ICMP echo, so VM→host is checked via a TCP route probe).

## Camera stack (v4l2loopback)

On Ubuntu 26.04 (kernel 7.0.x) there is **no `linux-modules-extra` package that
ships `v4l2loopback`**. The module is built from **`v4l2loopback-dkms`** (v0.15.3)
against the running kernel — `provision.sh` installs `linux-headers-$(uname -r)`,
`dkms`, and `v4l2loopback-dkms`, then builds and loads it. (DKMS build is fast
and reliable on this kernel.)

Each cam VM loads the module with **2 devices**, `exclusive_caps=1` (cscore —
the team's camera library — and OpenCV's V4L2 backend require it),
`max_buffers=4`, and per-device `card_label`s. Persistence across reboot:

- `/etc/modules-load.d/v4l2loopback.conf` → loads the module at boot
- `/etc/modprobe.d/v4l2loopback.conf` → sets `devices`, `video_nr`, `card_label`,
  `exclusive_caps`, `max_buffers`

Verify inside a VM: `v4l2-ctl --list-devices`.

### The writer MUST be ffmpeg (project's #1 risk, resolved)

The receiver does **not** write frames into the loopback with a raw `write()`
syscall or `O_RDWR` open. Doing so makes the loopback's **capture side**
(`VIDIOC_REQBUFS` / mmap, which cscore uses) return `EBUSY` — the reader can
never grab a frame. The receiver instead pipes frames through **`ffmpeg -f v4l2`**,
whose output uses the streaming API that coexists cleanly with an mmap capture
consumer. This is what makes cscore ↔ v4l2loopback ↔ MJPG negotiation work. See
the docstring in `receiver/receiver.py`. (`receiver/v4l2_out.py` is a kept-for-
reference raw-write helper — NOT used by the working path.)

### Integration with the real backend (Wave B)

This provisioning is the substrate for the real BLITZ/april backend deployed by
the sibling tooling in `infra/pis/{backend,shim,autobahn,config}/` (see
`infra/pis/backend/README.md`). The contract between the two is the **loopback
`card_label`**:

- `infra/pis/backend/99-blitz-usbcam-loopback.rules` is a udev rule that keys on
  `ATTR{name}` (= the `card_label` this provisioning sets) and creates the
  `/dev/usb_camN` symlinks the real camera config pins:

  | VM (hostname)        | card_label   | loopback     | udev symlink   |
  |----------------------|--------------|--------------|----------------|
  | pi-cam1 `agatha-king`| `front_left` | `/dev/video10` | `/dev/usb_cam1` |
  | pi-cam1 `agatha-king`| `rear_left`  | `/dev/video11` | `/dev/usb_cam3` |
  | pi-cam2 `tynan`      | `front_right`| `/dev/video10` | `/dev/usb_cam1` |
  | pi-cam2 `tynan`      | `rear_right` | `/dev/video11` | `/dev/usb_cam4` |

  So the card_labels here are load-bearing — the real backend reads
  `/dev/usb_camN`, which resolve to these loopback devices, with **zero sim
  config overlay**. Do not rename them without updating that udev rule.

- To feed the *real* backend its cameras, point `feeder.py` at the cam VM and run
  a receiver on `/dev/video10` / `/dev/video11` (the `pwrdrive-receiver` systemd
  service already listens on `/dev/video10:5010`).

### Heads-up: the real backend grabs /dev/video10+11

If the real `april-server` backend (BLITZ/april, a `pi-shim` systemd service) is
running in a cam VM, it opens **both** `/dev/video10` and `/dev/video11` via
cscore at startup and holds their capture buffers. A second capture consumer on
those devices then hits `REQBUFS EBUSY`. That is expected — those are the
*production* cameras and the backend owns them. `proof.sh` therefore runs on a
dedicated **isolated `/dev/video20`** that the backend never enumerates (added
at runtime with `v4l2loopback-ctl add`), so the proof never contends with a
running backend. To feed the *real* backend, stream into `/dev/video10` /
`/dev/video11` and let april-server read them.

## The proof pipeline

Frames flow: **host renders synthetic frames → TCP → receiver daemon in VM →
ffmpeg → `/dev/videoN` → the team's real camera library (robotpy-cscore
`CvSink`) reads them back**.

```
 host (Mac)                              cam VM
 ┌─────────────┐   TCP 5020    ┌────────────────────────────────────┐
 │ feeder.py   │──────────────▶│ receiver.py ─(pipe)─▶ ffmpeg        │
 │ (uv project)│  handshake +  │                        │  -f v4l2   │
 │ renders     │  framed       │                        ▼           │
 │ 800x600 +   │  frames       │                   /dev/video20      │
 │ counter     │  (MJPG/YUYV/  │                        │           │
 │             │   GRAY8)      │                        ▼           │
 └─────────────┘               │ cscore_verify.py: cscore.UsbCamera  │
                               │  + CvSink (the REAL camera path)    │
                               │  reads 100 frames, decodes counter, │
                               │  checks fps + continuity + latency  │
                               └────────────────────────────────────┘
```

The verifier mirrors the team's real code exactly: `cscore.UsbCamera` +
`CvSink`, requesting `VideoMode.PixelFormat.kMJPEG` at 800x600 — a PASS means
the real backend will read our synthetic frames. `robotpy-cscore` 2026.2.2
installs from a prebuilt **aarch64 wheel** (cp314) on Ubuntu 26.04; no compile.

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
receiver is told via the handshake, ffmpeg transcodes accordingly):

- **MJPG** — Motion-JPEG. **The mode the real backend requests** (`kMJPEG`).
  Read via cscore. This is the milestone.
- **YUYV** — packed YUV 4:2:2, 16bpp. The common USB-camera fallback. Read via
  cscore.
- **GRAY8** — 8bpp mono. Transported end-to-end (feeder→receiver→ffmpeg→loopback
  at full rate), but the reader side is finicky on this exact stack: cscore's
  `kGray` grab returns 0 frames and OpenCV 5's V4L2 backend won't open a GRAY8
  loopback by name/index. The *bytes flow*; only the two readers have a quirk.
  Since the backend uses MJPG (with YUYV as fallback), this is not on the
  critical path. Run `PROOF_FORMATS="MJPG YUYV GRAY8" ./proof.sh` to include it.

## Proof results

Measured on this Mac via `./proof.sh`, pi-cam2 isolated `/dev/video20`, 800×600,
feeder @ 30 fps, **cscore** `CvSink` reads 100 frames (the real camera path):

<!-- PROOF_RESULTS -->
| format | reader | VM read fps | frames | continuity (counter) | host→VM latency (mean/min/max) |
|--------|--------|-------------|--------|----------------------|--------------------------------|
| MJPG   | cscore | **30.5**    | 100    | 0 gaps, span 99      | 7.6 / 7.0 / 20.5 ms            |
| YUYV   | cscore | **30.4**    | 100    | 0 gaps, span 99      | 13.4 / 8.7 / 37.2 ms           |
| GRAY8  | —      | transport OK @30fps | — | (reader quirk, see above)     | ~14 ms                         |

- **Continuity**: the frame counter embedded in pixels advances by exactly 1
  each frame with **zero gaps** — no dropped or duplicated frames through the
  loopback.
- **Latency** is host `time.time_ns()` at send vs VM receive time, per frame. It
  varies with host load: ~8-14ms on a quiet host, ~45-50ms when the Mac is busy.
  Either way it is well within a 30fps (33ms/frame) budget for perception.
- cscore negotiates exactly `MJPG 800x600@30` — the backend's requested mode.
<!-- /PROOF_RESULTS -->

## Clock sync (host ↔ VM)

The perception pipeline stamps frames with wall-clock `time.time()` and the
extrapolator fuses by timestamp, so host↔VM clock skew must stay small (<10ms).

Multipass VMs are disciplined by the **hypervisor's paravirtualized clock**
(kvm-clock), i.e. they track the host's hardware oscillator directly —
`systemd-timesyncd` is inactive but `timedatectl` reports `NTPSynchronized=yes`
because the hypervisor keeps time. Effective inter-clock skew is therefore
~0ms.

Note on measurement: naive `host_ns` vs `multipass exec … time_ns` shows a
~40-47ms "offset", but that is an **artifact of `multipass exec` (SSH) startup
asymmetry**, not real skew — all three VMs report the *same* ~46ms offset with
~90ms round-trip, which can only be measurement overhead (real per-VM skew would
differ). `provision.sh`'s `verify_clock_sync` reports the raw number with this
caveat.

## Host memory pressure

With all three VMs running, multipass/qemu allocate guest RAM on demand, so real
host usage is far below the 24G nominal (3×8G).

<!-- MEM_RESULTS -->
Latest reading (all 3 VMs running, host = 36 GB physical):

- `memory_pressure -Q`: **System-wide memory free: 58%**
- **qemu total RSS: 6.20 GB** across all three VMs — the allocate-on-demand bet
  holds; real usage sits at the low end of the predicted 6–9 GB.

Check live: `memory_pressure -Q` (or `vm_stat`); `ps -axo rss,comm | grep qemu`.
<!-- /MEM_RESULTS -->

## Usage

### Perception-in-the-loop (the one-command flow)

With the VMs provisioned and the real backend deployed (see `backend/README.md`),
the whole loop — sim cameras → REAL april-servers → REAL pos-extrapolator → NT
`Global/pose` — is one command from the repo root:

```bash
uv run pwrdrive run --perception        # windowed sandbox, full loop + NT4 server
# connect AdvantageScope to localhost: Global/pose is the REAL EKF's fused pose,
# against Odometry/Pose (drifting estimate) and Global/TruePose (sim truth).

uv run pwrdrive run --perception --headless --frames 1500   # 30 s scripted session
```

A status line prints every 5 s: `frames/s [fl fr rl rr] | tags/s | poses/s | odom/s |
last pose | autobahn`. Healthy steady state: ~20 fps per cam, tags/s > 0 whenever tags
are in view, poses/s ~35-50, odom/s 50. If tags/s sits at 0 while frames flow, bounce
the backend processes the real way: `make pis-config` (or
`bash infra/pis/config/set_config_and_start.sh nogen`). Measured acceptance numbers
live in `docs/perception_plan.md` §8.

Host prerequisites: the CAD build cache (`make assets`); VMs running with the backend
deployed (`make pis-deploy && make pis-config`).

**Both loopback devices need a receiver.** The provisioning unit covers `/dev/video10`
(TCP 5010); the rear cameras need a second instance on `/dev/video11` (TCP 5011) —
install it persistently with `receiver/install11.sh` inside each cam VM. The frame
bridge (`pwrdrive/perception/bridge.py`) maps front cams → :5010 and rear cams → :5011
on the owning VM.

### Provisioning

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

Two field-debugging notes (both bit us during the E2E; perception_plan.md §8):

- Every cam VM's `/opt/pwrdrive-receiver/receiver.py` must be the **ffmpeg** version
  (a stale raw-write copy makes cscore's REQBUFS fail — april-server then logs
  `Failed to initialize camera after 5 attempts` forever). `md5sum` the in-VM copy
  against `receiver/receiver.py` when in doubt.
- If v4l2loopback is ever reloaded by hand, keep the provisioning parameters —
  especially **`max_buffers=4`** (the module default of 2 makes cscore negotiate MJPG
  but grab zero frames): `sudo modprobe v4l2loopback devices=2 video_nr=10,11
  card_label=<front>,<rear> exclusive_caps=1 max_buffers=4`.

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
`/dev/video10`. The rear cameras need the second instance on `/dev/video11`
(TCP 5011): `receiver/install11.sh` installs it as
`pwrdrive-receiver-11.service`.

## Files

```
infra/pis/
  provision.sh          idempotent orchestrator (all 3 VMs, from scratch)
  proof.sh              end-to-end camera proof (MJPG + YUYV via cscore)
  feeder/               HOST sender — standalone uv project (own pyproject)
    feeder.py           renders synthetic counter frames, streams over TCP
    pyproject.toml      numpy + opencv-python-headless (NOT the main project)
  receiver/             VM daemon + verifiers + installer
    receiver.py         TCP -> ffmpeg -> /dev/videoN writer (stdlib only)
    cscore_verify.py    in-VM robotpy-cscore CvSink read-back (the REAL path)
    verify.py           in-VM OpenCV read-back (secondary sanity)
    proof_runner.sh     in-VM launcher used by proof.sh (avoids exec-boundary
                        backgrounding pitfalls)
    v4l2_out.py         raw-write V4L2 helper — kept for reference, NOT used
    install.sh          copies code, builds verifier venv (opencv + cscore),
                        installs the pwrdrive-receiver systemd unit
    install11.sh        installs the second receiver unit (video11, TCP 5011 —
                        the rear camera; needed by the perception frame bridge)
```

## Teardown

```bash
./provision.sh --teardown     # == multipass delete pi-main pi-cam1 pi-cam2 && multipass purge
```

To remove just the cameras without deleting VMs: inside a cam VM,
`sudo modprobe -r v4l2loopback` and delete `/etc/modules-load.d/v4l2loopback.conf`
+ `/etc/modprobe.d/v4l2loopback.conf`.
