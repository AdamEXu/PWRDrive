# Using PWRDrive perception-in-the-loop

Operator's guide for the closed loop: **sim cameras → the team's REAL april-servers →
the REAL pos-extrapolator → NT `Global/pose`**, all on three emulated Pis. The sim is the
robot's *body*; pose comes out of the real perception pipeline, never from sim ground truth.

Architecture + measured acceptance: `docs/perception_plan.md`. This file is only *how to run it*.

---

## 1. TL;DR quickstart

```sh
# 1. bring the fleet up (self-heals on boot — do NOT re-provision/deploy each time)
multipass start pi-main pi-cam1 pi-cam2     # ~25 s; skip if already running
bash infra/pis/status.sh                    # expect: autobahn+watchdog active, backends RUNNING

# 2. PRE-FLIGHT (30 s — skipping this is how you get "pose flying everywhere"):
sntp time.apple.com                         # host clock offset must be < ~0.02 s.
                                            #   bigger (Mac sleep drifts it!) -> fix:
                                            #   sudo sntp -sS time.apple.com
                                            #   then: bash infra/pis/config/set_config_and_start.sh nogen
# IF THE MAC HAS SLEPT since the VMs booted, the VM clocks are paused-behind by the
# whole sleep (~70 min seen) and chrony will NOT auto-step that — pose comes out off by
# METERS with everything green. Force each VM to step, then re-latch the extrapolator:
for vm in pi-main pi-cam1 pi-cam2; do multipass exec $vm -- sudo chronyc makestep; done
multipass exec pi-main -- chronyc tracking | grep 'System time'   # must read ~0
bash infra/pis/config/set_config_and_start.sh nogen              # re-latch on true clocks
multipass exec pi-cam1 -- ls /dev/usb_cam1 /dev/usb_cam3   # devices exist (see §3 caveat)
pgrep -fl 'pwrdrive run'                    # NOTHING may be running — two sims publishing
                                            # odometry at once also makes the pose thrash

# 3. the one command — full loop, windowed, NT4 server on :5810
uv run pwrdrive run --perception
```

Prereqs (first time only): `uv sync`, `make assets`, and the one-time fleet build:
`cd infra/pis && ./provision.sh && cd .. && make pis-deploy && make pis-config`.
Re-run `pis-deploy`/`pis-config` ONLY after backend/config changes — never as routine
startup, and never while a sim session is running.

**What you should see in the terminal** — a status line every 5 s:

```
frames/s [fl fr rl rr] | tags/s | poses/s | odom/s | last pose | autobahn
```

Healthy steady state: **~20 fps** per cam (render-bound on M3 Max; 30 is the target),
**tags/s > 0** whenever tags are in view, **poses/s ~35-50**, **odom/s 50**, last-pose age
a few ms to tens of ms, autobahn **linked**.

**Windows/tools to open:**

- **AdvantageScope** → *File → Connect to Robot* → address **`127.0.0.1`** (or `localhost`;
  team **4765** also resolves on a real FRC net). Speaks NT4 on **5810**.
  Drag topics (prefix `/AdvantageKit/RealOutputs`):
  - **Odometry tab / 2D Field** — drop `Odometry/Pose` (drifting estimate) **and**
    `Global/TruePose` (sim truth) **and** `Global/pose` (the REAL EKF's fused pose) together.
    You should see `Odometry/Pose` drift away from truth while `Global/pose` snaps back
    toward truth whenever tags are visible.
  - **3D Field tab** — `Global/TruePose3d`.
  - **Line graph** — `MatchStatus/ClockSeconds`, `Red/MatchPoints`, `tags`-driven pose age, etc.
- **PWRUP Admin dashboard** — reads its own `/matchhud/state/…` topics + the robot-rig joint
  topics off the same NT server, so its **minimap and 3D robot both work** against
  `--perception`. Connect it to the same `127.0.0.1:5810`.

> `Global/pose` appears **only** once the extrapolator returns a fix. Absent = "no fused pose
> yet" (honest), not a bug — but if it never appears while tags are visible, see §4.

Scripted / headless real-time session (CI, no window):

```sh
uv run pwrdrive run --perception --headless --frames 1500   # ~30 s at 50 Hz
```

---

## 2. The moving parts

```
 M3 Max host (the "robot" body)                    Multipass vmnet 192.168.252.0/24
 ┌───────────────────────────────────┐             ┌──────────────────────────────────────┐
 │ pwrdrive run --perception          │  MJPG :5010 │ pi-cam1  agatha-king  .252.3         │
 │  ├ FrameExport (4 cams, real K+dist)│──frames────▶│  receiver→/dev/video10,11            │
 │  ├ perception/bridge FeederSink     │  MJPG :5011 │  april-server (REAL): front_left,    │
 │  ├ fakerobot odometry (DRIFTING)    │             │                       rear_left      │
 │  │   └autobahn client ─robot/odometry─────┐       ├──────────────────────────────────────┤
 │  ├ fakerobot NT4 server :5810 ◀── AS / dash│      │ pi-cam2  tynan        .252.4         │
 │  │   └Global/pose ◀ ExtrapolatorPoseSource│      │  receiver→/dev/video10,11            │
 │  └ orchestrator PerceptionStack           │      │  april-server (REAL): front_right,   │
 └───────────────────────────────────────────┼──────┤                       rear_right     │
                                    robot-position   ├──────────────────────────────────────┤
                                    ◀──────────┘      │ pi-main  pi-main      .252.2         │
                                                     │  autobahn node :8080 (host connects) │
                                                     │  pos-extrapolator (REAL EKF[ODOM,TAG])│
                                                     │   → pos-extrapolator/robot-position   │
                                                     └──────────────────────────────────────┘
```

| part | where | role |
|---|---|---|
| **sim + FrameExport** | host | renders robot0's 4 cams at real intrinsics + lens distortion, 30 fps target |
| **feeder / `bridge.py` FeederSink** | host | frames → MJPG over the feeder wire protocol → in-VM receivers. front→`:5010`, rear→`:5011` |
| **fakerobot** | host | NT4 server (:5810, AdvantageScope-facing) + drifting odometry integrator + autobahn bridge |
| **autobahn** | pi-main `:8080` (node per VM) | Rust pub/sub mesh; host connects to pi-main as the roboRIO would |
| **pi-cam1** `agatha-king` | VM `.252.3` | receiver → `/dev/video10,11`; **REAL april-server** (front_left, rear_left) |
| **pi-cam2** `tynan` | VM `.252.4` | receiver → `/dev/video10,11`; **REAL april-server** (front_right, rear_right) |
| **pi-main** `pi-main` | VM `.252.2` | autobahn node; **REAL pos-extrapolator** (EKF fuses odometry + tags) |
| **NT topics** | host `:5810` | `Odometry/Pose` (drift), `Global/TruePose[3d]` (truth, scoring-only), `Global/pose` (REAL fused) |

Multipass **instance names** (`pi-main`/`pi-cam1`/`pi-cam2`) address the VMs in every
`multipass` command; the cam VMs' **hostnames** are the camera-owner names
(`agatha-king`/`tynan`) because the team's config binds cameras to the hostname. Both resolve.

Autobahn odometry proto is published from the **drifting** integrator (not truth); the EKF
fuses it with real tag detections exactly as on the field. Truth (`Global/TruePose`) is
published for eyeballing/scoring only and fed nowhere.

---

## 3. Lifecycle ops

### Status

```sh
make pis-status          # or: bash infra/pis/status.sh
```

Per VM: autobahn `active`, `startup(watchdog)` `active` (+ NRestarts), and each backend
process `RUNNING (pid …, spawned by watchdog)`. Autobahn mesh (each node should see 2 peers):

```sh
multipass exec pi-main -- journalctl -u autobahn -n 1 | grep -oE 'peers: \[.*\]'
```

### Start / stop the loop

```sh
uv run pwrdrive run --perception                     # start (windowed)
uv run pwrdrive run --perception --headless --frames 1500   # scripted 30 s
# stop: close the window / Ctrl-C. The VMs keep running (backend stays up between sessions).
```

### Shut down / bring back the VM fleet

The Pi VMs cost ~6 GB RAM while running; shut them down when not in use. On boot,
systemd brings up autobahn, the watchdogs, and the receivers, and the watchdogs
respawn the april-servers + pos-extrapolator from their persisted process lists.

> **v4l2loopback caveat (fixed 2026-07-06, twice):** `modules-load.d` alone did
> NOT reliably load the `v4l2loopback` DKMS module on `multipass restart`,
> leaving `/dev/video10,11` absent → the april-servers loop "waiting for camera"
> and **tags/s sits at 0** even though everything else looks green. `provision.sh`
> now installs a `v4l2loopback-load.service` oneshot that `modprobe`s it at boot
> (before the receivers).
>
> **Second bite (same day):** the first version of that fix wrote
> `card_label="front_left","rear_left"` (quoted) into
> `/etc/modprobe.d/v4l2loopback.conf`. modprobe does **not** shell-parse option
> values, so after the next reboot the loopback cards were literally named
> `front_left"` / `"rear_left`, the udev `ATTR{name}` match in
> `99-blitz-usbcam-loopback.rules` failed, **`/dev/usb_camN` never appeared**, and
> the april-servers camera-starved (black dashboard video, tags/s ≈ 0, EKF
> wandering off-field on odometry alone). The labels must be **unquoted** in
> modprobe.d (they contain no spaces). `provision.sh` is fixed; if a cam VM shows
> mangled names, fix `/etc/modprobe.d/v4l2loopback.conf`, then reload:
> `sudo systemctl stop pwrdrive-receiver pwrdrive-receiver-11 startup.service &&
> sudo rmmod v4l2loopback && sudo modprobe v4l2loopback && sudo systemctl start
> pwrdrive-receiver pwrdrive-receiver-11 startup.service`, then
> `bash infra/pis/config/set_config_and_start.sh nogen`.
>
> **Post-reboot check (do this after every `multipass start/restart`, BEFORE
> trusting a green `pis-status`):**
>
> ```sh
> multipass exec pi-cam1 -- bash -lc 'cat /sys/class/video4linux/video1{0,1}/name; ls -l /dev/usb_cam*'
> multipass exec pi-cam2 -- bash -lc 'cat /sys/class/video4linux/video1{0,1}/name; ls -l /dev/usb_cam*'
> ```
>
> Expect the bare camera names (no stray quotes) and both `usb_cam` symlinks per
> VM (cam1: `usb_cam1→video10`, `usb_cam3→video11`; cam2: `usb_cam1→video10`,
> `usb_cam4→video11`). The deployed byte-identical config pins
> `camera_path=/dev/usb_camN`, so **missing symlinks = zero cameras** even though
> every service reports active/RUNNING.

```sh
multipass stop pi-main pi-cam1 pi-cam2      # shut down (state preserved)
multipass start pi-main pi-cam1 pi-cam2     # bring back (~25 s to fully green)
bash infra/pis/status.sh                    # verify: expect 3x autobahn/watchdog
                                            # active + extrapolator/april RUNNING
multipass exec pi-cam1 -- ls /dev/video10 /dev/video11   # cameras present?
# then start the sim as usual. If tags/s stays 0 once the sim is up: make pis-config
# (and check /dev/video10,11 exist per the v4l2loopback caveat above).
```

IPs are DHCP-assigned by multipass and have been stable across restarts
(192.168.252.2/.3/.4), but if they ever change, re-check with `multipass list` —
the autobahn peer lists (infra/pis/autobahn/config.pi-*.toml) and the feeder's VM
mapping pin those IPs and would need a regen + `infra/pis/autobahn/deploy.sh`.

### Restart a wedged Pi

```sh
# restart one VM's whole backend (watchdog + its spawned processes):
multipass exec pi-main -- sudo systemctl restart startup.service     # or pi-cam1 / pi-cam2

# restart just the backend processes on all VMs (re-POST config, no regen):
bash infra/pis/config/set_config_and_start.sh nogen

# restart the autobahn node on a VM:
multipass exec pi-main -- sudo systemctl restart autobahn.service

# stop all processes on a VM the real way (watchdog route):
curl -X POST http://192.168.252.2:5000/stop/all/processes
```

Tail logs (backend stdout rides the watchdog's journal):

```sh
multipass exec pi-main -- journalctl -u startup.service -f    # watchdog + pos-extrapolator
multipass exec pi-cam1 -- journalctl -u startup.service -f    # watchdog + april-server
multipass exec pi-main -- journalctl -u autobahn -f
```

### Config regen + push

```sh
make pis-config                                        # regen byte-identical blob + POST /set/config + /set/processes (restarts processes)
bash infra/pis/config/set_config_and_start.sh nogen    # re-POST + restart WITHOUT regenerating
```

The blob is **byte-identical** to the real robot's (`gen_config.py`; `--overlay` rewrites
`camera_path → /dev/videoN` only as a fallback when the udev symlinks can't be applied).

### Full teardown / rebuild

```sh
cd infra/pis
./provision.sh              # create + configure all 3 VMs (idempotent)
./provision.sh --proof      # provision, then run the cscore↔loopback camera proof
./proof.sh                  # just the proof (VMs must already be provisioned)
./provision.sh --teardown   # multipass delete + purge all 3 VMs

cd ..
make pis-deploy             # = pis-autobahn + pis-blitz (autobahn node + B.L.I.T.Z + real backend + udev)
make pis-config             # start the processes via the watchdog
```

After provisioning, both loopback devices need a receiver: the provisioning unit covers
`/dev/video10` (TCP 5010); install the rear-camera one (`/dev/video11`, TCP 5011) inside each
cam VM with `infra/pis/receiver/install11.sh`.

---

## 4. Troubleshooting

| symptom | likely cause | remedy |
|---|---|---|
| **Pose "flying everywhere" — `Global/pose` jitters/teleports ±0.2-1 m at good `tags/s`** (seen 2026-07-06) | **host↔VM clock skew.** Tags are stamped on VM clocks (chrony, near-true), odometry on the host clock — macOS drifts ~0.1 s after sleep/wake, and the EKF renders the disagreement as violent jitter. A second sim session publishing odometry simultaneously produces the same thrash. | `sntp time.apple.com` — if offset > ~0.02 s: `sudo sntp -sS time.apple.com`, then bounce the extrapolator (`bash infra/pis/config/set_config_and_start.sh nogen`). Also `pgrep -fl 'pwrdrive run'` and kill extra sessions. Pre-flight in §1 catches both. |
| **Pose off by METERS (p50 ~1-4 m, `fused pose inside field` < 100%) after the Mac has slept** (seen 2026-07-07: an *identical* gentle-weave that scores 3.5 cm scored 3.7 m) | **BIG host↔VM clock skew — a worse case of the row above.** When the Mac sleeps it *pauses* the multipass VMs, so on wake the VM clocks are behind by the whole sleep duration (measured **~4206 s / 70 min**). chrony will NOT step an offset that large (it is past its startup step window) — it just reports `System time N seconds slow of NTP time` and slews at ~0.05 %/s (i.e. never catches up), so `pis-status` is green, `tags/s` is healthy, but every tag is timestamped 70 min in the past and the EKF is garbage. Host `sntp` does **not** fix this — the VMs are the ones skewed. | **Force each VM's chrony to step, then re-latch the extrapolator:** `for vm in pi-main pi-cam1 pi-cam2; do multipass exec $vm -- sudo chronyc makestep; done`, verify `multipass exec pi-main -- chronyc tracking \| grep 'System time'` reads ~0, then `bash infra/pis/config/set_config_and_start.sh nogen`. Add this to the §1 pre-flight after any sleep/wake. Confirm with `date +%s` on host vs `multipass exec pi-main -- date +%s` (should agree within ~1 s). |
| **`Global/pose` frozen / robot pose stuck, `Odometry/Pose` still moves** | extrapolator got no fresh fix → NT falls back to odometry-only; extrapolator dead/wedged, or no tags reaching it | `make pis-status`; if pos-extrapolator not RUNNING or wedged: `multipass exec pi-main -- sudo systemctl restart startup.service`. Check `tags/s > 0` (below). |
| **`tags/s` sits at 0 with frames flowing** | **KNOWN autobahn 50 s-cycle bug** (under investigation — see §5) *or* an april-server that has been camera-retrying for hours has wedged | **interim remedy: restart the startup units** — `for vm in pi-main pi-cam1 pi-cam2; do multipass exec $vm -- sudo systemctl restart startup.service; done`, or `make pis-config` / `bash infra/pis/config/set_config_and_start.sh nogen`. Recovers with frames flowing. |
| **Dashboard video panels "Live" but black + tags/s ≈ 0 + april-server journal loops `Waiting for camera to connect`** (all services green) | `/dev/usb_camN` udev symlinks missing on the cam VMs — most likely the loopback card labels got mangled by the quoted-`card_label` modprobe.d bug (fixed 2026-07-06, see the v4l2loopback caveat in §3) after a VM reboot | check `cat /sys/class/video4linux/video1{0,1}/name` + `ls /dev/usb_cam*` on pi-cam1/2; if names carry stray `"` or symlinks are absent, apply the reload sequence in the §3 caveat. `pis-status` **cannot** catch this — verify devices, not services. |
| **EKF `Global/pose` drifts off-field (outside 17.548 × 8.069 m)** | not an EKF/config change — the EKF is coasting on the drifting odometry because (near) zero tag detections are reaching it; find out why the tags stopped (usually the row above, or receivers down) | fix the tag source; pose snaps back once detections resume. Verify with the status line: `tags/s` healthy is ~30-80 while driving tag-visible areas (dips to ~25 when the weave faces away are normal). |
| **Black / dead video-feed panel** (in-app or dashboard) | camera meshes not built, or the feed panel is toggled off, or `--perception` was skipped (needs meshes) | `make assets` (once); press **C** in-app to toggle the feed panel. Confirm the app didn't print "`--perception` needs camera meshes". |
| **"No data available" in AdvantageScope** | AS not connected, wrong address/port, or the sim isn't running | Connect to **`127.0.0.1`** on **NT4 :5810** (match `--nt-port` if changed). Confirm `uv run pwrdrive run --perception` is up and the status line is printing. |
| **`frames/s` low or a single cam at 0** | a cam VM's receiver is down, or only one of the two loopback receivers is installed | `make pis-status`; ensure `pwrdrive-receiver` (video10) **and** `pwrdrive-receiver-11` (video11) run in each cam VM (`install11.sh`). A dead VM only costs that camera's freshness, not the loop. |
| **april-server logs `Failed to initialize camera after N attempts`** | stale **raw-write** `receiver.py` in the VM (EBUSY's cscore's capture buffers) — project's #1 documented risk | redeploy the ffmpeg receiver: `md5sum` the in-VM `/opt/pwrdrive-receiver/receiver.py` vs `infra/pis/receiver/receiver.py`; reinstall via `receiver/install.sh` if they differ. |
| **cscore negotiates MJPG but grabs 0 frames after a manual module reload** | v4l2loopback came up with default `max_buffers=2` | reload with provisioning params: `sudo modprobe v4l2loopback devices=2 video_nr=10,11 card_label=<front>,<rear> exclusive_caps=1 max_buffers=4`. |
| **`multipass exec` hangs / VM exec wedging** | multipass SSH exec transient wedge | **retry with `mpx`** (the retry-wrapped exec); if a single VM stays wedged, `multipass restart <vm>`. |
| **autobahn shows < 2 peers on a node** | mesh not formed (vmnet multicast flaky) | static peers should cover it; `multipass exec <vm> -- sudo systemctl restart autobahn.service`, re-check the `peers: [...]` line. |
| **status line shows autobahn not linked** | host can't reach pi-main's node | confirm pi-main up + autobahn active; `curl`/ping `192.168.252.2`; restart `autobahn.service` on pi-main. |

Surface import/env errors fast with a foreground smoke run (bypasses the watchdog) —
see `infra/pis/backend/README.md` → *Manual (foreground) smoke*.

---

## 5. Known limitations + the divergence ledger

- **KNOWN autobahn 50 s-cycle bug (under investigation).** One subscriber slower than the
  video rate for a few seconds → relay backpressure → every `autobahn_client` can wedge on a
  ~50 s metronome (websockets keepalive) while april-server blocks in `send()` → **0 tags
  published with the camera loop still alive**. A bounded-send fix is deployed to the VMs +
  host venvs (marker `PWRDrive patch 2026-07-06`); the root-cause investigation is ongoing.
  **Interim remedy: restart the startup units** (§4). **Both fixes must be ported to the real
  robots before competition.** Full write-up: `docs/perception_plan.md` §7.
- **Emulated env, not a flashed image.** Ubuntu 26.04 ARM64 VMs replicate the B.L.I.T.Z
  userland recipe (not a QEMU-booted raspios `.img`). Python is uv-managed 3.12.13 (image pins
  pyenv 3.12.6 — same series). `pycolmap` omitted (test-only, no aarch64/cp312 wheel).
- **Optics:** correct K + Brown-Conrady distortion, but no sensor noise / rolling shutter /
  auto-exposure. Camera rate 30 fps (config) vs 100 hardware (detector-bound anyway).
- **Determinism:** physics is bit-identical with the stack on or off
  (`tests/test_perception_loop.py`), and identical whether `--nt` is on or off.

**The full divergence ledger** — every deviation from the real robot, kept honest, plus the
measured E2E acceptance numbers (p50 ~6 cm with tags, kill-switch results, correlation) —
lives in **`docs/perception_plan.md` §7 (ledger) and §8 (results)**. Read it before trusting
any pose number.
