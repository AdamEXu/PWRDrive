# Perception-in-the-loop — real Pi stack on emulated Pis

Goal (Adam, 2026-07-05): the sim is the robot's BODY; the team's REAL april-server and
pos-extrapolator run UNMODIFIED on emulated Pis (Ubuntu ARM64 VMs), fed by sim camera
frames. Pose comes out of the real pipeline — never from sim ground truth. A fake-robot
NT4 layer makes AdvantageScope see it all as a real robot. No roboRIO code emulation.

Ground truth: `docs/ground_truth/backend_recon.md` (how the real stack works, cited),
`robot_code.md` §3 (cameras), `teleop_shaping.md`. Fidelity rule: mirror the real
system; every divergence is documented in §7.

## 1. Topology

```
┌─ M3 Max host ──────────────────────────────────────────────┐
│  PWRDrive sim (the "robot" body)                            │
│   ├─ FrameExport: 4 cams rendered at real K + distortion    │──TCP frames──┐
│   ├─ fakerobot: odometry integrator (drifting, not truth)   │              │
│   │    └─ autobahn client → publishes robot/odometry        │              │
│   ├─ fakerobot NT4 server  ← AdvantageScope connects here   │              │
│   │    └─ Global/pose ← ExternalPoseSource ← extrapolator   │              │
│   └─ infra/pis/feeder → streams MJPEG per camera            │              │
│                                                             │              │
│  Multipass vmnet subnet (192.168.252.0/24)                  ▼              │
│  ┌─ pi-cam1 "agatha-king" ─┐  ┌─ pi-cam2 "tynan" ──┐  ┌─ pi-main ────────┐│
│  │ receiver → /dev/video10 │  │ receiver → video10  │  │ autobahn node    ││
│  │            /dev/video11 │  │            video11  │  │ pos-extrapolator ││
│  │ autobahn node           │  │ autobahn node       │  │  EKF [ODOM,TAG]  ││
│  │ april-server (REAL):    │  │ april-server (REAL) │  │  → robot-position││
│  │  cscore CvSink MJPEG →  │  │  front_right,       │  └──────────────────┘│
│  │  detect → apriltag/tag  │  │  rear_right         │        ▲             │
│  └─────────────────────────┘  └─────────────────────┘   tags + odometry    │
└─────────────────────────────────────────────────────────────────────────────┘
```

- 3 VMs = the 3 real Pis. Hostnames normalize to the names the team's config pins
  cameras to (`agatha-king`, `tynan`); pi-main runs the extrapolator.
- One Autobahn (Rust, `~/Developer/FIR/lib/autobahn`) server node per VM, meshing via
  its native mDNS discovery — same as real Pis. Host processes connect as CLIENTS to
  pi-main's node (the roboRIO's role).
- All VMs local (36 GB host; m1.local turned out to be 16 GB — insufficient). VM RAM
  configured 8 GB (Pi 5 parity), committed-on-demand.

## 2. Camera path (the fidelity linchpin)

Real: OV2311 USB → V4L2 → cscore.UsbCamera (kMJPEG 800×600@100) → CvSink → detector.
Ours: sim FrameExport → TCP → in-VM receiver → v4l2loopback `/dev/videoN` (MJPG,
exclusive_caps) → **the same cscore path, unmodified**.

- FrameExport renders each camera at the real intrinsics AND applies the real lens
  distortion (inverse-undistort remap LUT from the calibration K + dist coeffs in
  `robot_code.md` §3) — the real pipeline undistorts, so it must receive distorted
  pixels to round-trip correctly.
- Rate: config, default 30 fps per camera (the real cams run 100 fps hardware but the
  detector consumes far less; 4×800×600 MJPEG @30 ≈ trivial on vmnet). Timestamps: the
  real stack stamps wall-clock at publish; VM clocks are chrony-disciplined to true
  time — the HOST must stay NTP-true too (macOS drifts ~0.1 s after sleep/wake, which
  the EKF renders as ±0.3 m pose jitter; found 2026-07-06). Pre-flight check + remedy
  in USING_PERCEPTION §1.
- Known risk #1: cscore↔v4l2loopback MJPG negotiation. Proof + fallback ladder owned
  by the provisioning milestone (raw-YUYV fallback documented as a divergence if hit).

## 3. Process management (REAL watchdog — no longer a divergence)

**Updated (Wave B, scope upgrade):** we now run the team's REAL supervision stack,
mined from `BlitzImageModifier` (the repo that builds the actual Pi flash image).
Each VM replicates that image's userland recipe on Ubuntu 26.04:

- **B.L.I.T.Z** (`github.com/PinewoodRobotics/B.L.I.T.Z`, branch `main`) installed at
  `/opt/blitz/B.L.I.T.Z` — the watchdog + deployment framework. Its `scripts/
  startup.service` runs `make watchdog` → `watchdog/main.py`: a Flask server on
  `:5000`, mDNS-SD `_watchdog._udp` (port 9999), autobahn client on `localhost:8080`.
- The robot's REAL backend (`2026Rebuilt/src/backend`, which supplies the real
  `get_modules()` = april-server + pos-extrapolator) is rsynced OVER
  `/opt/blitz/B.L.I.T.Z/backend`, exactly as the robot's `make deploy-backend` does.
- Config + processes are delivered the REAL way: **POST `/set/config`** (the byte-
  identical blob) then **POST `/set/processes`** to each VM's watchdog. The watchdog's
  `process_starter` spawns each process with `--config-file-path/--name-file-path/
  --basic-system-config-file-path` injected — identical to a flashed Pi.
- `pi-shim` (infra/pis/shim/) is retained as a documented **fallback** launcher
  (disabled) for when the watchdog path is unavailable.

Considered but rejected: booting the actual Blitz `.img` in QEMU. All fidelity lives
in userland (same B.L.I.T.Z code, same watchdog, Python 3.12), which we replicate
exactly; raspios kernel/firmware/boot emulation adds pain for zero userland gain and
would break the Ubuntu-VM v4l2loopback + vmnet the provisioning wave already built.

## 4. Config generation (BYTE-IDENTICAL — no longer a divergence)

**Updated:** the config blob is now the real robot's blob with **zero modification**.
A Blitz-style udev rule (`infra/pis/backend/99-blitz-usbcam-loopback.rules`) symlinks
each sim v4l2loopback device to the SAME `/dev/usb_camN` path the real camera config
pins (matching on the device `ATTR{name}`/card_label set by provisioning):
`front_left→usb_cam1`, `rear_left→usb_cam3` (agatha-king); `front_right→usb_cam1`,
`rear_right→usb_cam4` (tynan). So `npm run config -- --dir src/config` output is
deployed unchanged — intrinsics, extrinsics, EKF noise, tag map, camera_path, all
byte-identical. `basic_system_config.json` is B.L.I.T.Z's own committed file verbatim
(autobahn `localhost:8080`, watchdog `:5000`). Generator + push in infra/pis/config/.
A camera-path overlay (`gen_config.py --overlay`) remains as a fallback for hosts
where the udev symlinks can't be applied.

## 5. Fake robot layer (host) — **DONE (Waves D+E, 2026-07-06)**

- `pwrdrive/fakerobot/`: NT4 server (AdvantageScope-facing) + odometry integrator
  (drifting estimate from chassis velocities — provably not ground truth, tested).
- `pwrdrive/fakerobot/autobahn_bridge.py`: autobahn client (`autobahn-client==0.1.4`)
  publishing `robot/odometry` at 50 Hz as the real OdometrySubsystem proto —
  velocity/position_change in the ROBOT frame with the EKF's own midpoint-heading
  convention (backend_recon §7 + the real `odometry_processor.py`; semantics locked by
  `tests/test_perception_loop.py`) — and subscribing `pos-extrapolator/robot-position`
  (RobotPosition; heading is a direction vector → `atan2(dir.y, dir.x)`) →
  `ExtrapolatorPoseSource` → NT `Global/pose`. The EKF fuses odometry + real tag
  detections exactly as on the field. Host-side proto bindings are byte-copies of the
  team's generated code (`pwrdrive/perception/proto/`).
- `pwrdrive/perception/bridge.py`: `FeederSink` — FrameExport frames → MJPG over the
  feeder wire protocol → the in-VM receivers → `/dev/video10`/`11` → the REAL
  april-servers. Per-camera latest-wins sender threads with reconnect; a dead VM costs
  only that camera's freshness, never the physics loop.
- `pwrdrive/perception/orchestrator.py`: `PerceptionStack` composes all of the above;
  `pwrdrive run --perception` (windowed) or `--perception --headless --frames N`
  (scripted real-time session). Status line every 5 s: frames/s per cam, tags/s,
  poses/s, odom/s, last-pose age, autobahn link.

## 6. Acceptance (E2E) — **EXECUTED 2026-07-06; measured results in §8**

1. Drive the sim (or scripted session): AdvantageScope (via codex computer-use setup,
   then human eyeball) shows Odometry/Pose drifting, Global/pose (extrapolator)
   snapping back to truth-adjacent whenever tags are visible.
2. Quantitative: over a scripted 60 s match, |extrapolator − sim truth| p50/p95
   reported; tag-visibility windows correlate with error collapse. Truth is used ONLY
   for scoring the comparison, never fed anywhere. **Measured: 6-10 cm p50 with tags
   visible; r(tags/s, error) = −0.62.**
3. Kill-switch test: mask the tags (render toggle — `FrameExport.set_tags_visible`,
   visual-only) → extrapolator degrades to pure odometry drift → unmask → recovery.
   Proves the pose really comes from vision. **Measured: 5.9 → 36 → 9.9 cm p50.**
4. Determinism: physics bit-identical with the full stack attached vs without
   (`tests/test_perception_loop.py::test_physics_bit_identical_with_perception_stack`).

## 7. Divergence ledger (kept honest)

- ~~Watchdog bypassed (shim launcher) — supervision only.~~ **DELETED (Wave B).** The
  real B.L.I.T.Z watchdog now supervises the processes (Flask `/set/config` +
  `/set/processes`, mDNS `_watchdog._udp`, arg injection) exactly as on a flashed Pi.
  The pi-shim remains only as a disabled fallback.
- ~~Config sim overlay (camera_path → /dev/video10/11).~~ **DELETED (Wave B).** A
  Blitz-style udev rule symlinks the loopback devices to the real `/dev/usb_camN`
  paths, so the deployed Thrift blob is **byte-identical** to the real robot's.
- Frame transport TCP→v4l2loopback vs USB hardware — pixels identical at the CvSink.
- Camera rate 30 fps vs 100 hardware (config; detector-bound anyway).
- (conditional) MJPG→YUYV fallback if cscore negotiation fails — flagged loudly.
- Rendered optics: correct K + distortion model, but no sensor noise/rolling shutter/
  auto-exposure — future perception-realism knobs.
- **Environment (Wave B):** VMs are Ubuntu 26.04 ARM64, not raspios Bookworm; the
  B.L.I.T.Z userland recipe is replicated (not the flashed image). Python is uv-managed
  3.12.13 (the image pins pyenv 3.12.6 — same series). `pycolmap` omitted (test-only
  dep, no aarch64/cp312 wheel; not on the april/pos-extrapolator runtime path).
- **B.L.I.T.Z framework pinned to 278355a, NOT upstream HEAD (2026-07-06 reconcile).**
  Upstream `BlitzImageModifier` re-pointed at the `godbrigero` fork (image-builder
  deltas: `ubuntu:ubuntu` user provisioning, `finalize_permissions`, a new curl'd
  `install_on_system.sh` B.L.I.T.Z install, and a separate Docker `simulation_utility/`
  emulator — none change our VM runtime), and B.L.I.T.Z itself moved `278355a → 8dbcbb4`
  (~60 commits): unit renamed `startup.service → blitz-startup.service`, launch
  `make watchdog → python -m watchdog`, venv via `python3 -m venv`, deps split into a
  backend "dependency bundler". The **watchdog HTTP contract (`/set/config`,
  `/set/processes`) is UNCHANGED**, so HEAD buys ~zero behavioral fidelity — BUT its
  process-launch API changed (`get_modules()→_RunnableModule` + `--config-file-path`
  arg injection → `RunnableModule.get_run_command(bundle_path)+flags` /
  `BlitzNetworkDeployer`), which our pinned 2026Rebuilt backend `deploy.py` does NOT
  implement. Adopting HEAD would **break process launch** without a lockstep backend
  upgrade (out of scope). Decision: pin `278355a` (matches our backend's contract),
  make the recipe reproducible (`deploy_blitz.sh` `BLITZ_PIN`), and defer the HEAD
  upgrade to a coordinated backend+B.L.I.T.Z bump. Upstream ships **no** autobahn
  deadlock/relay-loop fix (autobahn Rust HEAD is `b27367d`, the base our patch sits on;
  `autobahn-client>=0.1.4` unpinned floor) — our patches remain load-bearing.
  A fresh `pi5_flash_image.img` was regenerated from the new recipe (`make build-for
  pi5`) and builds clean end-to-end (raspios chroot → install_on_system.sh → autobahn
  cargo build → finalize_permissions); it is a *reference*, we still run the emulated
  userland, not the flashed image.
- **v4l2loopback boot-load hardened (2026-07-06).** `modules-load.d` alone did NOT
  reliably load the DKMS `v4l2loopback` module on multipass restart (kernel/boot
  ordering) — `/dev/video10,11` were absent, so the april-servers looped "waiting for
  camera" (0 tags with frames otherwise flowing). Fix: `provision.sh` now also installs
  a `v4l2loopback-load.service` oneshot (modprobe at boot, ordered before the
  receivers). This is what "self-heals on boot" now actually guarantees for cameras.
- **VM clock skew after host sleep — the dominant "pose regression" cause (2026-07-07).**
  The `docs/USING_PERCEPTION.md` §1 pre-flight sntp check covers HOST drift, but the
  bigger failure is on the VMs: macOS *pauses* the multipass VMs while it sleeps, so on
  wake the VM clocks are behind by the whole sleep interval (measured **~4206 s**), and
  chrony refuses to STEP an offset that large (past its startup window) — it slews at
  ~0.05 %/s and effectively never catches up, while `pis-status` stays green and `tags/s`
  looks healthy. Tags are then stamped ~70 min in the past; the EKF fuses odometry (host
  clock, true) against tags (VM clock, 70 min slow) and the fused pose comes out **off by
  METERS** (measured: an identical gentle-weave that scores **3.5 cm** with synced clocks
  scored **3.7 m**, 65 % of ticks off-field). Remedy: `multipass exec <vm> -- sudo chronyc
  makestep` on each VM, then re-latch the extrapolator (`set_config_and_start.sh nogen`).
  **Consequence for the divergence ledger:** the alarming late-night pose-jitter numbers
  (aggressive p50 ~1.0 m, along-track "0.4 s forward lead", per-run L≈0.4 s in
  `scratchpad/jitter/matrix.md` + `speed_summary.json`) were collected during such a skew
  window and are **confounded by clock skew** — with the clocks stepped true, the same
  aggressive command (~2 m/s) scores **p50 16.5 cm, along-signed +2.3 cm** (the along-lead
  largely vanishes). The EKF-covariance-starvation story (τ≈0.45 s) may still hold as a
  *residual* term, but the headline "v×0.4 s lead" was mostly timekeeping, not fusion —
  re-baseline any `fix/vision-fusion-timing` (PR-A) before/after on clock-stepped VMs so
  the filter fix is not credited for a clock fix.
- **Capture→publish latency, measured honestly (2026-07-07).** The real april-server
  stamps each tag with `time.time()` at PUBLISH (`detection_camera.py`), *not* the cscore
  frame-capture time, so any staleness between the pixels and the stamp maps 1:1 into the
  fused-pose vision latency L. Per-stage (burned-frame-counter probe replicating the exact
  ffmpeg + v4l2loopback + cscore path; `scratchpad/jitter/camprobe*.py`, `recv_test.py`):

  | stage | p50 | p90 | notes |
  |---|---|---|---|
  | feeder send → VM receive (vmnet) | ~1 ms | ~2 ms | TCP localhost-ish, latest-wins |
  | ffmpeg → v4l2loopback ring → cscore grab | **40–65 ms** | **120–200 ms** | the sim-only stage; the real robot has USB→cscore directly (~10 ms) |
  | cscore grab → detect → publish | ~2–3 ms | ~6–29 ms | april detect compute |

  The fat, sim-specific stage is the v4l2loopback ring: cscore's MJPEG-decode consumer
  runs slower than the feeder's ~20 fps arrival, so the FIFO ring backs up to its
  `max_buffers` depth and cscore hands the detector a frame that is ~one-plus frame
  periods stale. `max_buffers` cannot be lowered (2/1/3 all broke cscore capture — the
  documented §8 wedge). The **fix** (`infra/pis/receiver/receiver.py`, `--push-hz`,
  default 90): decouple the loopback feed rate from the render rate — a reader thread
  keeps the newest frame in a latest-wins slot and a writer re-pushes it into ffmpeg at
  ~90 fps (with a `select`-guarded skip so an overdriven writer never bursts the pipe),
  exactly as the real 100 fps OV2311 re-exposes a static scene. In the isolated probe this
  collapses the ring stage to **p50 ~6 ms / p90 ~36 ms**; through the real receiver
  (co-located test, noisier) p90 ~85–110 ms. **Status: validated in-probe, NOT yet live on
  the fleet** (a fleet deploy is a shared-infra change awaiting the owner's go-ahead). Note
  that once PR-A commit 1 (capture-time stamping) lands, that staleness is timestamp-
  compensated and this fix's *pose* benefit is marginal — its value is transport fidelity
  and honest capture→publish wall latency (toward the real robot's tens of ms).
- **Autobahn node patched (2026-07-06) — REAL BUG in the team's stack, found here.**
  The upstream Rust node (`~/Developer/FIR/lib/autobahn`) deadlocks the whole 3-node
  mesh under relay backpressure: peer sends (`Peer::send_raw`, called inline from
  client read loops via `handle_subscribe`/`handle_publish` while holding the peer
  write lock) had **no timeout**, and `Peer::ensure_connection` awaited the initial
  ServerState **unbounded** (plus a `.expect()` that could kill the reconnect loop).
  One slow subscriber (e.g. a dashboard video feed) → relay Send-Q fills → peer lock
  held forever → every client read loop wedges → the node stops serving Pongs → every
  `autobahn_client` dies metronomically at **~50 s** (websockets keepalive 20 s ping
  + 20 s pong timeout + 10 s close timeout) and re-wedges on resubscribe, while
  publishers (april-server) block forever in `send()` → **0 tags published with the
  camera loop still alive**. Observed live: MBs stuck in Send-Q/Recv-Q on all three
  nodes' peer links. Fix deployed to all VMs (built in pi-main, `autobahn/deploy.sh`):
  bounded peer sends (1 s, drop connection on timeout — never block the bus), bounded
  peer connect/handshake (2 s each), non-blocking `close_websock`, no panics on the
  peer path, no `block_on` inside the runtime. Two follow-on bugs surfaced once
  the mesh stopped deadlocking: (2) **churn spiral** — the ensure loop holds a
  peer's write lock across connect+handshake while `send_to_peers` (inline on
  every read loop) waited on those locks for `contains_topic`, so one
  reconnecting link collapsed healthy-link throughput into permanent flapping
  (~0.7 reconnects/s, ~100 relayed msgs/s dropped, half-dead inbound sockets
  accumulating toward fd exhaustion). Fixed: `send_to_peers` uses `try_write`
  and skips busy peers (relay traffic is drop-eligible), peer topics are
  **replaced not accumulated** on reconnect, and the node **re-pushes its
  ServerState on every peer (re)connect** (before, a reconnected link kept a
  stale topic view until the next local (un)subscribe — silent relay breakage).
  (3) **relay loop** — `handle_publish` relayed raw PUBLISH bytes to peers,
  which the receiving node re-relayed; any topic with subscribers on ≥2 nodes
  ping-ponged between nodes forever (measured ~4000 msgs/s from one 20 fps video
  topic), saturating the mesh — the likely original wedge trigger. Fixed: peer
  relay now wraps publishes in SERVER_FORWARD, delivered to local subscribers
  only and never re-relayed (single-hop; correct for the full-mesh fleet
  topology — chained topologies are no longer transitively forwarded, by
  design). All 62 upstream tests pass (one rewritten: transitive forwarding →
  single-hop/loop-free). The client lib (pypi `autobahn-client==0.1.4`) is
  additionally hardened in the VM venvs + host venv (marker `PWRDrive patch
  2026-07-06`): strong ref to the reconnect task (asyncio weak-ref GC hazard)
  and `publish()` drops-and-reconnects on `ConnectionClosed` instead of raising
  into publisher loops. This client patch was originally hand-applied; it is now
  **reproducible** — `infra/pis/autobahn/autobahn_client_pwrdrive.patch` +
  `infra/pis/autobahn/patch_client.sh` (idempotent, marker-guarded), wired into
  `deploy_blitz.sh` so any venv rebuild re-applies it, and runnable standalone
  (`patch_client.sh <vm>` or `--host`). **Port all of this to the real robots before
  competition** — the deadlock needs only a subscriber slower than the video
  rate for a few seconds, and the relay loop needs only two nodes with
  subscribers on the same topic (e.g. the dashboard + any local consumer);
  constant-traffic sessions masked it (E2E §8 predates the wedge trigger).
  Recommended further upstream hardening: per-connection writer task (mpsc) so
  client read loops never await relay I/O at all.
- **Topplate/nose driver-aid leaked into camera renders (2026-07-12).** An
  alliance-colored top-down "topplate" + white nose marker (a driver aid with no
  real-robot equivalent) was rendering into the perception cameras; moved to MuJoCo
  render group 4 so it is visible to the top-down renderer only. Perception feed/truth
  renderers (all depth work) are now plate-free. Inflated occluder size in the pre-fix
  E5-occlusion depth-calibration data; affected experiments re-run post-fix (see
  `docs/depth_calibration_report.md` §8).

## 8. E2E results (measured 2026-07-06, Wave E acceptance run)

60 s scripted session (`--headless` orchestrator; robot0 spawned at the EKF's
configured init pose `[14.437, 4.781, 0]`, red alliance, weave + blind traverse),
against the live emulated-Pi stack: all four cameras streamed at 20 fps each into the
REAL april-servers; the REAL pos-extrapolator fused our 50 Hz drifting odometry with
its tag detections. Sim truth was used ONLY to score. Kill switch hid the tags in the
exported frames for t ∈ [20, 40) while the robot blind-traversed ~9 m across the field.
Odometry drift knobs for the run: `drift_per_m=0.03`, `gyro_bias=0.004` (deliberately
bad dead-reckoning so the vision dependence is unambiguous).

| phase | |pos err| p50 | p95 | max | yaw err p50 / p95 |
|---|---|---|---|---|
| A 0-20 s, tags visible (settled 5-20 s) | **5.9 cm** | 12.1 cm | 16.4 cm | 1.8° / 4.0° |
| B 20-40 s, tags HIDDEN, blind traverse | 33.7 cm | 37.5 cm | 39.0 cm | 4.4° / 6.3° |
| C 40-60 s, tags back | **9.9 cm** | 16.2 cm | 39.2 cm* | 1.8° / 4.6° |

\* the C max is the single tick after unmask, before the first corrections land — the
error collapses from 36 cm to <15 cm within ~2 s of tag return.

- **Correlation(tags/s, mean |pos error|) = −0.62** over 60 one-second buckets: more
  tag detections → less error. During the blind window the extrapolator error converges
  onto the odometry-drift curve exactly (it IS dead-reckoning then); at unmask it snaps
  back — the pose provably comes from vision.
- Rates at steady state: 20 fps × 4 cameras exported (30 target, render-bound on this
  M3 Max — fine, detector-bound anyway); ~50-56 `apriltag/tag` msgs/s total across all
  four sensors; extrapolator poses ~35/s received; odometry 50/s published; last-pose
  age 2-40 ms.
- Determinism: physics trajectory bit-identical with the whole stack on vs off
  (`test_physics_bit_identical_with_perception_stack`).
- Evidence: `e2e_error_timeline.png` (error + tags/s + phase shading) and
  `e2e_april_view_4up.png` (the april-servers' OWN detection-overlay video frames)
  from the acceptance session.

### Seams debugged to get here (all OURS, as predicted — the EKF was never the problem)

1. **Rendered tag size 1.29× too big** (`pwrdrive/assets/scene.py`): the 10-module tag
   bitmap was stretched over the full 26.67 cm panel, making the black frame 21.3 cm
   while the team's detection config `tag_size` is 0.1651 m (manual.md §7: the 8.125 in
   "marker" is the full bitmap; 6.5 in is its black frame). Effect: PnP distances ~23%
   short → tag updates actively fought odometry (error was BETTER blind than with tags:
   30 cm vs 56 cm). Fixed by centering the bitmap on the panel texture; p50 dropped
   56 cm → 6 cm.
2. **Stale receiver on pi-cam1**: `/opt/pwrdrive-receiver/receiver.py` there was an old
   raw-write version (the project's documented #1 risk) — its writes EBUSY'd cscore's
   capture buffers, so agatha-king's april-server could never initialize. Redeployed the
   ffmpeg receiver (repo version).
3. **v4l2loopback `max_buffers=2` wedge on pi-cam1**: a bare module reload during
   debugging came up with the default 2 buffers; cscore negotiated MJPG but grabbed 0
   frames. Reloaded with the provisioning parameters (`max_buffers=4`, `video_nr=10,11`,
   `card_label=…`, `exclusive_caps=1`).
4. **VM wall clock ~42 s ahead of host** (absolute): benign — the pos-extrapolator
   latches a per-sensor clock offset from each sensor's first message, so only relative
   timestamp drift matters (and that is ~0 via kvm-clock).
5. If `tags/s` sits at 0 with frames flowing, bounce the backend the real way
   (`make pis-config` / `set_config_and_start.sh nogen`) — an april-server that has
   been camera-retrying for hours can wedge; a restart with frames flowing recovers.

## 9. Waves

A. VM provisioning + v4l2loopback + cscore-MJPG proof (done).
B. Autobahn node build (ARM64) + deploy real backend into VMs + pi-shim + config gen
   (done).
C. Sim FrameExport (distortion LUTs, rates, timestamps) + feeder integration (done).
D. fakerobot NT4 + autobahn odometry publisher + ExternalPoseSource wiring (done).
E. E2E: scripted match, metrics, kill-switch test (done — §8); AdvantageScope setup via
   codex computer-use + Adam eyeball (remaining).
