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
  real stack stamps wall-clock at publish; VM clocks held <10 ms of host via timesyncd
  (verified in provisioning).
- Known risk #1: cscore↔v4l2loopback MJPG negotiation. Proof + fallback ladder owned
  by the provisioning milestone (raw-YUYV fallback documented as a divergence if hit).

## 3. Process management (deliberate divergence)

The real Pis use an out-of-repo watchdog (zeroconf `_watchdog._udp`, POST /set/config,
injects --config-file-path/--name-file-path/--basic-system-config args). We bypass it:
a thin `pi-shim` (systemd units in each VM) writes the generated config files and
launches the REAL processes with the same CLI args the watchdog would pass. The
detection/extrapolation math is the fidelity target, not process supervision.

## 4. Config generation

The team's `npm run config` Thrift toolchain generates the blob from
`src/config/index.ts` with a sim overlay: camera_path → /dev/video10/11 per VM,
pi_to_run_on unchanged (hostnames match), everything else (intrinsics, extrinsics,
EKF noise, tag map rebuilt_welded) IDENTICAL to the real robot. basic_system_config
(autobahn host/port) generated per-VM. Generator lives in infra/pis/config/.

## 5. Fake robot layer (host)

- `pwrdrive/fakerobot/`: NT4 server (AdvantageScope-facing) + odometry integrator
  (drifting estimate from chassis velocities — provably not ground truth, tested).
- Autobahn client (the repo's Python `autobahn_client`) publishing `robot/odometry`
  as the real OdometrySubsystem proto (fields/units/rate from backend_recon §7) and
  subscribing `pos-extrapolator/robot-position` → ExternalPoseSource → NT
  `Global/pose`. The EKF fuses odometry + real tag detections exactly as on the field.

## 6. Acceptance (E2E)

1. Drive the sim (or scripted session): AdvantageScope (via codex computer-use setup,
   then human eyeball) shows Odometry/Pose drifting, Global/pose (extrapolator)
   snapping back to truth-adjacent whenever tags are visible.
2. Quantitative: over a scripted 60 s match, |extrapolator − sim truth| p50/p95
   reported; tag-visibility windows correlate with error collapse. Truth is used ONLY
   for scoring the comparison, never fed anywhere.
3. Kill-switch test: mask the tags (render toggle) → extrapolator degrades to pure
   odometry drift → unmask → recovery. Proves the pose really comes from vision.

## 7. Divergence ledger (kept honest)

- Watchdog bypassed (shim launcher) — supervision only.
- Frame transport TCP→v4l2loopback vs USB hardware — pixels identical at the CvSink.
- Camera rate 30 fps vs 100 hardware (config; detector-bound anyway).
- (conditional) MJPG→YUYV fallback if cscore negotiation fails — flagged loudly.
- Rendered optics: correct K + distortion model, but no sensor noise/rolling shutter/
  auto-exposure — future perception-realism knobs.

## 8. Waves

A. VM provisioning + v4l2loopback + cscore-MJPG proof (running).
B. Autobahn node build (ARM64) + deploy real backend into VMs + pi-shim + config gen.
C. Sim FrameExport (distortion LUTs, rates, timestamps) + feeder integration.
D. fakerobot NT4 (running) + autobahn odometry publisher + ExternalPoseSource wiring.
E. E2E: scripted match, metrics, kill-switch test, AdvantageScope setup via codex
   computer-use, Adam eyeball.
