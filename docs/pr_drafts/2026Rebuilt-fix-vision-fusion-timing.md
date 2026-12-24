# PR: fix/vision-fusion-timing — capture-time stamping, Mahalanobis gate, honest EKF covariances

**Repo:** `2026Rebuilt` &nbsp; **Branch:** `fix/vision-fusion-timing` (3 commits on top of `68d1e28 comp working`, branch `comp-sfde`)

## Problem

During fast teleop the fused pose runs **ahead of the robot along its direction of
travel by roughly `v × 0.4 s`**, then snaps back — invisible without ground truth,
because every consumer (auto-align, pathing, driver dashboard) sees a smooth,
confident, *wrong* pose. Measured against sim ground truth in the PWRDrive
perception emulation (the real april-server + pos-extrapolator binaries on emulated
Pis, real cscore/v4l2 camera path, byte-identical Thrift config):

| condition | pose err p50 | p90 | max | character |
|---|---|---|---|---|
| stationary | **4 cm** | 7 cm | 11 cm | fine |
| aggressive teleop (~1.9 m/s) | **~1.0 m** | ~1.9 m | ~2.8 m | worse than the raw drifting odometry it fuses (17 cm p50) |

- The error is **along-track and leads the motion**: signed along-velocity mean
  +62…+85 cm, along/cross p90 ratio ≈ 1.6.
- A commanded-speed sweep shows the along-track error is **linear in speed**;
  the regression slope is an effective forward latency of **L ≈ 390–470 ms**
  (per-run slope 392 ms, through-origin 473 ms).
- It is **not transport**: tag message transport p50 ≈ 1 ms, april-server detect
  time p50 2 ms / p90 6–29 ms. Loading the stack (dashboard video subscribers,
  AdvantageScope) does not change the error. The ~0.4 s is created inside the
  fusion, by the three defects below.
- Single-tick pose jumps of **60–90 cm** from individual bad tag updates
  (glitched PnP solves) ride on top.

Evidence: PWRDrive `docs/perception_plan.md` §8 (E2E acceptance, correlation of
tag rate vs error), and the pose-jitter workflow synthesis in the session
scratchpad `jitter/` — `matrix.md` (condition matrix), `speed_summary.json`
(latency fit), `plots/1_timeseries.png`, `plots/3_dose_response.png`,
`plots/5_error_vs_speed.png`, `plots/6_speed_dose.png`.

## Fix (three logically separate commits)

### 1. `april: stamp sensor messages with camera capture time, not publish time`

`detection_camera.py` stamped `GeneralSensorData.timestamp` with
`int(time.time()*1000)` **at publish time**, discarding the capture timestamp
cscore already returns from `grabFrame()`. Every measurement therefore carried
detect (2–50 ms measured) + publish latency as timestamp error, and the
extrapolator — which predicts the state forward to each tag's timestamp before
fusing — extrapolated past the frame's true capture instant by ~v × latency.

Now the cscore frame time is threaded through
`AbstractCaptureDevice.get_last_frame_time_ms()` into `_publish()` and stamped on
both the tag and image messages. Timebase: cscore frame times share `wpi::Now()`'s
timebase — microseconds since the Unix epoch (system clock latched at process
start, advanced monotonically) — so the conversion is µs→ms, guarded by a sanity
window (5 s past / 100 ms future) that falls back to the old publish-time stamp if
the timebase and wall clock have diverged (e.g. NTP step after startup). `ts == 0`
(cscore's grab-error signal) keeps its existing re-init path.

### 2. `pos_extrapolator: wire the configured Mahalanobis gate for tag updates`

`apriltag_mahalanobis_gate_threshold` has been in the Thrift config (set to 5.0)
but **was never read**. Every glitched PnP solve went straight into the EKF —
the measured 60–90 cm single-tick jumps. The processor now gates each tag
measurement on the Mahalanobis distance of the innovation `z − h(x)` under
`S = H P Hᵀ + R` before `solver.update()`; the threshold is in units of standard
deviations (5.0 ⇒ 5σ gate). The θ-component of the innovation is angle-wrapped.
Unset/non-positive threshold disables the gate (previous behavior). Rejections
are counted and logged at debug level.

### 3. `config: honest EKF covariances` — **tuning; suggested starting point, tune on-robot**

`uncertainty_matrix` was exactly 0 (initial pose declared perfect) and process
noise was 1 mm / (π/640) rad **per predict step** — near-perfect dead reckoning
asserted. The resulting Kalman gains give vision an effective correction time
constant of ~0.45 s at match tag rates (√(Q/R) ≈ 0.05 per update × ~45 tag/s),
which **matches the fitted L ≈ 0.4 s** — this starvation is the dominant term of
the lead. New starting points, derived from ~1%/m swerve odometry drift
(derivation in the file comments):

- `P0 = diag(0.5² m², 0.5² m², (10°)²)` — auto-placement uncertainty; also keeps
  the new gate wide open at startup so a wrong hardcoded initial pose cannot
  reject every tag forever.
- `Q = diag(0.005² m², 0.005² m², (π/128 rad)²)` per predict step → vision
  correction time constant ~0.1 s at ~45 tags/s (~0.3 s for heading).

Config schema shape unchanged (diagonal matrices). **These are emulation-derived
starting values — verify on carpet before competition and tune from there.**

## Test evidence

- `PYTHONPATH=src .venv/bin/python -m pytest`: **125 passed** (baseline before
  branch: 110), 15 new tests across
  `common/__tests__/test_camera_timestamps.py` (timebase conversion + fallback),
  `april/src/__tests__/test_detection_camera_extra.py` (capture-time threading
  end-to-end through `_run_loop`, fallback stamping),
  `pos_extrapolator/__tests__/test_mahalanobis_gate.py` (accept/reject, counter,
  angle-wrap at ±π seam, S-dependence, disabled-gate compatibility).
- **Pre-existing failures, untouched by this branch (identical before/after): 6**
  in `test_data_prep.py` / `test_ekf.py` / `test_ekf_extra.py`. Note: these are
  not noise — they encode intended odometry/dt semantics that current
  `odometry_processor.py` diverges from (it applies `position_change`
  unconditionally while `get_dt_s` also advances on tag events, double-counting
  the interval between the last odometry event and a late-stamped tag event).
  That residual mechanism is *reduced* by commit 1 (smaller tag-stamp error) but
  not eliminated; it deserves its own follow-up PR.
- TS config compiles and serializes (`npm run config` generates the blob with the
  new values).

## Before/after evidence — *pending stack availability*

The sim/VM stack is currently owned by a concurrent latency-bisect session; no
sessions were run for this PR. To produce the before/after numbers once free
(from the PWRDrive repo, deploy the patched backend to the VMs first via
`infra/pis/backend/deploy_blitz.sh` / `make pis-config`):

```bash
SD=/private/tmp/claude-501/-Users-adam-Developer-FIR-src-PWRDrive/1e0bc66b-decb-4d6b-9d5d-a93e3b8dee68/scratchpad
# acceptance bar (tags/s ≥ 30, p50 ≤ 0.15 m, 70 s honest-drift session):
uv run python "$SD/accept.py"
# motion condition matrix (aggressive vs still, load doses):
bash "$SD/jitter/run_matrix.sh" && uv run python "$SD/jitter/analyze.py" "$SD/jitter"
# speed sweep (re-fit the effective latency L; expect the ~400 ms slope to collapse):
bash "$SD/jitter/run_speed_sweep.sh" && uv run python "$SD/jitter/analyze_speed.py" "$SD/jitter"
```

Acceptance criteria for the after-run: aggressive-motion pose err p50 well under
0.3 m (from ~1.0 m), speed-sweep slope ≪ 400 ms, no regression in the still /
§8 acceptance numbers.

## Rollout notes

- Deploy backend to both Pis (`make deploy-backend`) **and** regenerate/push the
  Thrift config blob (commit 3 lives in the config, `npm run config`).
- Commit 1 changes the *meaning* of `GeneralSensorData.timestamp` for april
  messages (capture time instead of publish time). The pos-extrapolator latches
  per-sensor clock offsets from the first message, so mixed old/new senders are
  tolerated, but deploy april-server and pos-extrapolator together anyway.
- Watch the new debug log line for gate rejections during shakedown: a sustained
  100% rejection rate would mean the filter diverged (bad initial pose + gate);
  commit 3's nonzero P0 and larger Q are what bound that risk — do not ship
  commit 2 without commit 3.
- The image (`camera/*/video`) message timestamp also becomes capture time;
  dashboard latency displays will show slightly larger (more honest) ages.
