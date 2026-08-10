# Perception readiness — what the stack delivers, and what the simulator must model

## What this means for the policy, in three sentences

Of the things the policy is meant to observe, only its own pose is real — fuel detection
needs a colour camera nobody has bought, opponents have no working detector at all, and the
front of the robot is **permanently blind**, so the ball being intaked is never seen and the
observation vector as it stands has no way to say *"I cannot see there"* rather than
*"nothing is there"* (§3.2, §6.4, §7.3). The corruption model in `belief/sensor.py` is roughly
honest about error *magnitudes* and wrong about error *shape*: every miss is an independent
per-frame coin flip and every false positive is resampled each frame, so the sim cannot
produce either of the two failures the real stack actually has — a 0.3–1.0 s burst blackout,
and a fixed ego-relative phantom that the tracker turns into a confidence-0.955 opponent
glued 1.2 m off the front bumper for a whole match (§7.2 rows 12a, 23, 24). Train against
burst absence, an explicit *unobserved* channel, and an opponent channel that is sometimes
entirely gone — and never let an observation or a reward term read a ball position out of
`Sim.state()`.

Then read §12 (reconciliation with `policy_interface.md`) and §2.3 (the belief layer is
~148× too slow for the training substrate that actually exists) before writing any code.

---

**Purpose.** The policy is meant to observe "other robots' positions and velocities" and
"game pieces seen". Those do not arrive by magic. This document is the factual inventory of
where each number can come from, at what rate, with what error, and with what holes — and
then the *specification* of how the simulator must corrupt ground truth so a policy trained
against it transfers. `docs/policy_interface.md` should size the observation space against
§3 and §4 of this file, not against `Sim.state()`.

**Date:** 2026-08-09. Every number is either (a) reproduced by a command quoted inline,
(b) cited to a repo doc with its own provenance, or (c) explicitly flagged as unmeasured.
Numbers are tagged **[M]** measured here or in a cited measurement session, **[E]**
estimated/derived, **[U]** unknown. Where a claim already in the repo could not be
reproduced, this file says so and says which version to believe.

---

## 1. TL;DR

| observation the policy wants | can perception supply it? | evidence |
|---|---|---|
| ego pose (x, y, yaw) | **Yes** — real EKF, ~35 Hz, 5.9 cm p50 with tags [M]; 33.7 cm during a 20 s tag-starved traverse **[E]** (see the box below) | [M]/[E] `perception_plan.md` §8, 2026-07-06 |
| fuel positions | **Yes in sim; NO on today's hardware.** The detector is colour-based; the fitted OV2311s are monochrome | [M] `fuel_detect.py:19`, §4.2 |
| other robots' positions | **No.** The only real robot detector localises 0 of 17 placements within 0.5 m | [M] §4.3 |
| other robots' velocities | **No.** Velocity is a Kalman extrapolation of positions nobody measures; even in the synthetic model it is 39% relative error and points the wrong way 7.1% of the time | [M] §5.2 |
| which opponent is which / ally vs opponent | **No.** Not produced by any detector, never populated in sim, and `is_ally` is hardcoded 0 in every slot | [M] §5.5 |
| metric depth | **No.** Monocular depth abandoned 2026-07-29 | `belief/config.py:12` |
| live alliance score | **No.** FMS does not publish score to the robot; `MatchObs.own_points` is sim-only fiction | `docs/ground_truth/manual.md`; [U] needs a robot-code confirmation |

> **The 33.7 cm blind-traverse figure is [E], not [M], everywhere it appears in this
> document (§1, §3, §4.1, §8, §10.4).** It is a readout of a knob, not a measurement of a
> robot. `perception_plan.md:297-298` states the run used `drift_per_m=0.03`,
> `gyro_bias=0.004` — *"deliberately bad dead-reckoning so the vision dependence is
> unambiguous"* — against `fakerobot/odometry.py:51,59` defaults of `drift_per_m=0.01`,
> `gyro_bias=0.0015`. **3× and 2.7× the default synthetic drift, and the defaults themselves
> have no real-robot provenance.** `perception_plan.md:310` says the extrapolator error
> during the blind window "converges onto the odometry-drift curve exactly (it IS
> dead-reckoning then)" — i.e. the number *is* the synthetic drift model, read back.
> Calibrating the simulator's ego-error model against it (as §8 and §10.4 do) is circular,
> and it currently sets the upper end of the most transfer-critical randomisation range.
> **Fix: measure real blind-traverse drift from a 4765 revlog, or widen the bound and say it
> is a guess** (§10.11, §13 Q1).
>
> The tags-visible **5.9 cm also needs a use-site caveat**: rendered tags on an emulated Pi
> — no motion blur, no rolling shutter, no auto-exposure, opaque walls, and after a tag-size
> bug fix. It is a floor on real error, not an estimate of it.

Six structural facts dominate everything below.

1. **There are two disconnected perception stacks** (§2). The mature one delivers ego pose
   only. The one a policy would observe (`pwrdrive/belief/`) is a *parameterised model* of
   perception connected to no detector and to no simulator — nothing in `pwrdrive/`
   constructs a `BeliefPipeline`.
2. **The intake capture volume is 0.00% visible** to the four-camera ring, under real
   intrinsics, under the sim's intrinsics, and at every plate pitch from 0° to 30° (§6.4). A
   ball the robot is driving straight at is invisible from 6 m all the way to contact. Every
   intake decision is made on a coasting track.
3. **And the observation cannot say so** (§7.3). `_encode_grid` emits one confidence-sum
   channel, so a cell swept clean and a cell no camera can ever see are both `0.0`; ball slots
   have no validity bit at all (§3.2). The permanently-blind front-centre reads as
   *confidently empty* on every tick — while the sim's physics keeps feeding balls from
   exactly there. **This is the same leak §7.4 names through `core.sim` convenience features,
   running through the encoder this document recommends.**
4. **The corruption model has the wrong *shape*, not just the wrong values** (§7.2 row 23).
   Every miss is an independent Bernoulli draw and every false positive is resampled per
   frame, so the sim cannot produce a 0.3–1.0 s burst blackout (which means the tracker's
   coast path is barely trained) and cannot produce a *persistent* ghost (which is the only
   failure the shipped robot detector actually has — measured: conf 0.955, pinned 1.145 m off
   the front bumper for a whole run, §4.3).
5. **The observation must be an entity list, not pixels** (§7.1). On the robot, pixels never
   reach the policy; the deployed stack publishes detections over Autobahn. Rendering also
   costs 68.6 ms/tick against 10.5 ms/tick for the abstracted path — 6.5× before accounting
   for a CNN's larger sample complexity. `DetectionBatch` is already the declared sim/real
   seam (`belief/types.py:3-6`).
6. **But the abstracted path is still ~148× too slow for the training substrate that
   exists** (§2.3). `pwrdrive/sim2d/` targets ≥ 200 k robot-steps/s; the scalar per-agent
   `BeliefPipeline` runs at 1 355. Somebody must decide how perception reaches training
   before anyone wires it in.

---

## 2. The two stacks

### Stack A — perception-in-the-loop (real Pi code, ego pose only)

Mature, real, and **only about the robot's own pose**. It sees no fuel and no other robots.

```
sim (host, M3 Max)                            multipass VMs = the 3 real Pis
┌───────────────────────────────────────┐     ┌────────────────────────────────────────┐
│ FrameExport  4x OV2311 @ real K+dist  │     │ pi-cam1 "agatha-king" 192.168.252.3    │
│   frame_export.py                     │     │   receiver.py --ffmpeg-> /dev/video10,11│
│        │ FrameSink                    │MJPG │   udev -> /dev/usb_cam1, usb_cam3      │
│        v                              ├────>│   REAL april-server (cscore CvSink,    │
│ FeederSink  bridge.py  TCP :5010/:5011│ TCP │     cv2.undistort, pyapriltags CPU)    │
│                                       │     │     -> autobahn topic `apriltag/tag`   │
│ fakerobot OdometryIntegrator (DRIFT)  │     ├────────────────────────────────────────┤
│   -> autobahn `robot/odometry` 50 Hz  ├────>│ pi-cam2 "tynan" .4 (front_right,       │
│                                       │     │   rear_right) — same path              │
│ ExtrapolatorPoseSource                │     ├────────────────────────────────────────┤
│   <- `pos-extrapolator/robot-position`│<────┤ pi-main .2: autobahn node :8080 +      │
│   -> NT4 `Global/pose` :5810          │     │   REAL pos-extrapolator EKF[ODOM,TAG]  │
└───────────────────────────────────────┘     └────────────────────────────────────────┘
```

- transport + camera→VM mapping: `pwrdrive/perception/bridge.py:51` (`DEFAULT_CAMERA_ENDPOINTS`)
- topics: `pwrdrive/fakerobot/autobahn_bridge.py:61-63` — `robot/odometry` (out),
  `pos-extrapolator/robot-position` (in), `apriltag/tag` (counted only)
- orchestration: `pwrdrive/perception/orchestrator.py`; CLI `pwrdrive/app/cli.py:722, :878`

**Not Jetsons.** The team's config pins `front_left`/`rear_left` to the Pi `agatha-king` and
`front_right`/`rear_right` to `tynan`, with `pos-extrapolator` on the third
(`docs/ground_truth/backend_recon.md:63-66, :103`). CUDA tag detection is configured only for
a host named `jetson1`, which is not one of the camera hosts, so **both april-servers run the
CPU detector** (`backend_recon.md:286`). The only Jetson references in this repo are a
*projected* TensorRT depth port and a comment in `belief/sensor.py:220`.

**Fleet state:** `multipass list` → `pi-main`, `pi-cam1`, `pi-cam2` all **Stopped**. Stack A's
numbers are from the 2026-07-06/07 acceptance sessions.

Stack A is also a *fidelity harness, not a training path*: `run_perception_headless(...,
realtime=True)` paces to wall clock because the VM detectors run on wall time
(`orchestrator.py:317, 386-389`).

### Stack B — belief layer (what a policy would actually observe)

`pwrdrive/belief/`: `sensor.py` (synthetic detections) → `tracker.py` (multi-target Kalman +
existence probability) → `encode.py` (flat observation vector).

**It is connected to nothing.** `BeliefPipeline` is imported only by `tests/test_belief.py`
and `scripts/belief_diag/*` — no importer under `pwrdrive/`. `Sim` never constructs one;
`cli.py` never mentions it. `CameraSensorModel` synthesises detections from sim ground truth
with an OU-drifting ego error; it does **not** consume `Global/pose` from the real EKF.
`fuel_detect.detections_to_batch` and `robot_detect.robot_detections_to_batch` are called
only from tests. `pipeline.notify_intake()` — the hook that stops a swallowed ball becoming a
permanent phantom under the robot's own bumper — has **zero callers outside tests**.

Observation vector (`uv run python -c "from pwrdrive.belief.encode import ObservationEncoder;
e=ObservationEncoder(16.54,8.02); print(e.size, e.layout)"`):

```
266 dims = ego 8 | match 21 | levers 1 | robots 5x8=40 | balls_topk 12x5=60 | ball_grid 17x8=136
```

### What a policy reads today, if it reads anything

The only live agent interface is `ControlSource` (`pwrdrive/control/source.py:25`), polled
once per 50 Hz tick (`app/cli.py:321`). Its one consumer, `control/scripted.py:153-164`,
reads **raw ground truth**: exact `state.robot_pose[i]`, and *every in-play ball on the
16.5 m field, exact, instantaneous, unlimited range, no occlusion*. `Sim.state()`
(`core/sim.py:1117`) additionally exposes `robot_vel` (6-DOF), `fuel_vel`, `fuel_owner`
(which robot holds which ball), and a full `MatchStateBlock` with live per-alliance score.
**None of that is observable on the robot.**

### 2.3 The training substrate that actually exists — `pwrdrive/sim2d/`

An earlier draft of this document claimed "there is no RL environment yet". **That was
wrong and is retracted.** `pwrdrive/sim2d/` (untracked, but present: `world.py`,
`dynamics.py`, `obs.py`, `envs.py`) is a batched planar simulator whose stated purpose is
policy pretraining (`docs/sim2d.md:3`), and `Sim2DVecEnv` (`sim2d/envs.py:22`) is a
vector-env surface with `reset`/`step` over `(W, R)` worlds × robots. There is no
`gymnasium` dependency by design (`envs.py:3-5`), but the interface is there.

This changes the shape of §10.1 completely, and the change is expensive:

| path | measured throughput | source |
|---|---|---|
| 3D MuJoCo, 6 robots + 504 fuel | 4.7 k robot-steps/s | `docs/sim2d.md:684` |
| `sim2d`, same configuration | **903 k robot-steps/s** | `docs/sim2d.md:684-686` |
| `sim2d` stated target / infeasibility floor | ≥ 200 k/s target, < 20 k/s "not feasible" | `docs/sim2d.md:448-451` |
| `BeliefPipeline.step + encode`, **one agent** | 0.738 ms p50 ⇒ **1 355 robot-steps/s** [M] | §7.1 point 4 |

**The belief layer as written is ~148× below `sim2d`'s target and ~15× below its own
declared infeasibility floor.** It is a scalar, per-agent, Python-loop-over-cameras pipeline
with a greedy nearest-neighbour association step (`pipeline.py:1-6`: *"what an RL env
instantiates per agent"*). §7.1's cost comparison — belief is "20–100× cheaper than
rendering" — measures the wrong alternative. The alternative is not the renderer; it is
`sim2d` with no perception at all.

Even on the 3D path the accounting in §7.1 is per-agent and therefore optimistic: 6 agents ×
0.738 ms = **4.4 ms of belief against an 8.96 ms physics tick — a ~50% tax**, not the
"9.7 ms/step abstracted" quoted there (that figure is 1 agent).

**Consequence, stated plainly:** `belief/sensor.py` (596 lines) and `belief/tracker.py`
(447 lines) must be rewritten to carry a leading `(W, R)` batch shape — including a
vectorised association step, batched frustum tests and batched track allocation — before
§10.1 is implementable at training scale. **This is the largest single piece of unbuilt work
implied by anything in this document, and it is currently in nobody's plan.** Options, in
increasing order of cost:

1. **Pretrain in `sim2d` on a perception-free observation, fine-tune in 3D with belief on.**
   Cheapest, and it matches `sim2d`'s stated role — but the policy learns its core
   competence against ground truth, which is exactly the failure §7.3 warns about.
2. **A cheap batched perception *surrogate* in `sim2d`** — vectorised frustum mask + burst
   Markov visibility + per-target lag, no tracker, feeding the same observation layout with
   the coverage channel of §7.3. Loses association/ID-swap behaviour; keeps the geometry and
   the correlated absence, which §5.2 says are what dominate.
3. **A full batched rewrite of `belief/`.** Correct, and the only version that lets the same
   code run on the robot (`TrackerConfig`'s "PURE" claim, §7.1 point 3). Estimate it before
   committing to it.

### 2.1 Option 3 was built, and it does not close the gap — measured

`pwrdrive/belief/batched.py` is the batched rewrite: `(W, R)` leading shape through the
frustum tests, a vectorised mutual-best association, fixed-capacity batched track
allocation, and no Python loop over agents anywhere (only over the four cameras and the six
occluding robots). It passes
the layer's three headline behaviours (`tests/test_belief.py`) and reproduces the scalar
layer's recall and jitter (`scripts/belief_diag/batched_ab.py`).

**It buys 2.4x over its own first cut and ~5.7x over the scalar path — not the ~600x this
section assumed.** `uv run python scripts/belief_diag/throughput.py`, M3 Max, 504 fuel, 6
robots in the scene, 60 timed ticks after a warm-up. "N" is agents advanced per call:

| N | W x R | first batched cut | after this pass | vs scalar |
|---|---|---|---|---|
| 1 | 1 x 1 | 457/s | 529/s | 0.47x |
| 64 | 64 x 1 | 2 680/s | **6 112/s** | 5.4x |
| 512 | 512 x 1 | 2 596/s | **6 427/s** | 5.7x |
| 4096 | 4096 x 1 | 2 346/s | 4 949/s | 4.4x |
| 510 | 85 x 6 | 2 389/s | **5 971/s** | 5.3x |

Scalar reference on the same scene: 1 135 robot-steps/s. Throughput is flat from N ~ 64 and
falls off past N ~ 1 000 — the 228-slot filter state alone is 9.3 MB at N = 512 and 75 MB at
N = 4 096, which stops fitting in cache, so **N ~ 512 is the operating point**, not "as large
as possible".

**What the first cut was actually spending its time on was numpy layout, not arithmetic.**
Three measurements, each a two-line numpy timing at the shapes this layer actually runs
(W*R = 510, K = 228, O = 6):

* `P[..., 0, :]` on a (W, R, K, 4, 4) covariance is a stride-16 read. numpy evaluates it at
  **0.52 G element/s against 9.2 G/s** for the identical data stored component-major as
  (4, 4, W, R, K) — 18x, and `_predict` is nothing but such references. The filter state is
  now component-major throughout.
* `np.take_along_axis` on the slot axis costs **96 us against 15 us** for the same gather
  written as a flat 1-D fancy index, and 1 973 us against 367 us when all twenty filter
  planes are gathered at once. Gather/scatter was 28% of the profile and is now 4%.
* A (W, R, T, O) broadcast outer product with **O = 6** runs at ~1 G element/s — six
  elements is too short a run to vectorise across. Six passes of the contiguous (W, R, T)
  form are **2.9x faster** and allocate nothing of the wide shape. Occlusion now loops over
  the six occluders.

Two structural savings on top of the layout work: a camera no agent is due for is skipped
entirely rather than rendered and discarded (at 30 Hz per camera against a 50 Hz tick, 40%
of camera-ticks are idle), and `snapshot` walks eight planes of the covariance instead of
sixteen because only the position block is ever read.

**The conclusion of this section still stands, with a smaller number.** The gap to `sim2d`'s
~830 k robot-steps/s is now ~130x rather than ~285x, and numpy will not close what is left.
The profile is genuinely flat — association 19%, the 504-ball frustum scan 8%, occlusion 7%,
detection-axis gathers 6%, predict 6%, the sorts and partitions 14% between them — so
**deleting the single largest item outright would buy 1.23x.** The next tranche that is
actually available (splitting association by kind, which is exact because cross-kind pairs
are already gated out, ~1.5x on that 19%; flat indexing the detection axis; replacing the
full-capacity argsorts in `_spawn` with partitions) is worth perhaps 1.3-1.5x in aggregate —
call it 8-9 k/s. Nothing in that list is worth 3x, and 20 k/s single-process is not
reachable from here without a compiled backend.

One thing that is NOT available: trimming the 228 fixed track slots. Mean live ball tracks
per agent is 45.5 against a 220-slot pool, which looks like a 5x saving — but the *maximum*
over a 510-agent batch is 220, the pool saturates for somebody almost every tick, and a
rectangular batch pays for its worst agent. That is the rectangular tax in its purest form
and it is the strongest argument for a backend that can run ragged.

**What does close it, and it is not exotic: worlds are independent and numpy is
single-threaded.** Sharding the batch over worker processes, aggregate rate on 14 cores:

| workers | N total | first batched cut | after this pass |
|---|---|---|---|
| 1 | 510 | 2 630/s | 6 074/s |
| 4 | 2 040 | 9 090/s | 19 907/s |
| 8 | 4 080 | — | **33 673/s** |
| 12 | 6 120 | 19 223/s | **39 986/s** |

This is the honest comparison only if it is labelled as one: `sim2d`'s ~830 k is a
single-process figure, so 12 workers is not a like-for-like 130x → 20x. What it does settle
is the feasibility question. `sim2d`'s own stated floor is "< 20 k/s is not feasible". Four
workers land at 19.9 k/s — **at** that floor, not past it — and eight (33.7 k/s) are the
first to clear it properly; before this pass, twelve workers did not reach it at all. A 50 M
robot-step run costs ~2.2 hours of
perception single-process and ~21 minutes on twelve workers, against ~5.3 hours and ~43
minutes before. **A policy can now be trained against belief-derived observations at a
useful rate.** What has not changed is that perception is ~99% of the step budget: every
hour of that run is perception, and `sim2d` underneath it is free. Option 2 (a tracker-free
surrogate) is still the only route to training at `sim2d`'s own rate, and a compiled or GPU
backend is still the only route to doing it with this code.

Three departures from the scalar model, all stated in the module docstring and bounded in
`tests/test_belief.py`: detections per frame are capped at 12 balls (nearest first) + one
slot per other robot + 4 false positives; ball-pile self-occlusion is tested over the 48
nearest in-frustum balls rather than all pairs; association is mutual-best over two rounds
rather than a sequential greedy sweep. Measured cost against the scalar layer on
`jitter_report`'s own statistics (3 000 ticks, 6 robots, 504 fuel):

| metric | scalar | batched |
|---|---|---|
| ball seen% within 3 m | 68.4 | 68.3 |
| ball position error | 0.178 m | 0.190 m |
| ball track age | 0.87 s | 1.11 s |
| ball ghost rate | 2.6% | 2.6% |
| robot seen% within 3 m | 53.8 | 65.2 |
| robot position error | 0.350 m | 0.368 m |
| robot ghost rate | 29.4% | 33.9% |

Balls match. Robots sit at a different operating point: the batched tracker holds more
robot tracks (2.2 vs 1.7), which buys 11 points of recall and costs 4.5 points of ghost
rate — and since §7.2 row 12 establishes that this "ghost" rate is track *splitting* near
real opponents rather than phantom opponents, more tracks mechanically means more of it.
Whether that trade is the right one is a policy question, not a correctness one, and it is
the one thing here worth re-examining before this layer trains anything.

`sim2d/obs.py` is also the interface the perception model must land in, and it already sets
the right discipline: `DIMS_3D_ONLY` dimensions are filled with **NaN, never zero**
(`obs.py:3-6`) — *"a policy or reward that reads one fails loudly on the first step instead
of quietly learning from a constant."* **That is exactly the rule §3.2 and §7.3 ask for and
that the belief encoder currently violates.** Today `sim2d/obs.py` is 22 dims, none of them
perception (`DIMS`, `obs.py:14-32`); every perception dimension is new work there.

---

## 3. What perception can deliver — the capability table

Positional errors are 2-D field-frame position error. "rate" is the rate at which a *new
measurement* of that entity arrives, not the tick rate.

| entity / channel | rate | latency | position error | velocity error | range | dominant failure modes | status |
|---|---|---|---|---|---|---|---|
| **own pose** (x, y, yaw) — real EKF | ~35 msg/s [M]; odometry 50 Hz [M] | last-pose age 2–40 ms [M]; capture→pose **[U]** | p50 **5.9 cm** / p95 12.1 cm with tags [M, rendered tags only]; p50 **33.7 cm** / max 39 cm over a 20 s blind traverse **[E] = 3× default synthetic odometry drift**; 9.9 cm on recovery [M] | not measured; odometry-derived, expected good | whole field | tag starvation (corr(tags/s, err) = **−0.62** [M]); VM/host clock skew turns 3.5 cm into **3.7 m** with every service green [M]; autobahn relay deadlock takes tags/s to 0 with the camera loop alive [M] | **works** |
| **own yaw** | as above | as above | 1.8° p50 / 4.0° p95 with tags; 4.4° / 6.3° blind [M] | — | — | as above | **works** |
| **AprilTag raw detections** | 50–56 msg/s total across 4 cameras [M] | detect→publish p50 2–3 ms, p90 6–29 ms [M]; stamped at **publish, not capture** [M] | per-tag accuracy **[U]** — only the fused pose was ever measured | — | tag-size limited, **[U]** | CPU detector; publish-time stamping (the `fix/vision-fusion-timing` problem) | **works** |
| **fuel position** (sim detector) | 12.9 ms/frame p50 → ~78 Hz/cam on one M3 Max core [M]; **[U]** on a Pi 5 | 40 ms modelled [E]; real **[U]** | p50 0.070 m @0–1.5 m, 0.207 @1.5–3, **0.963 @3–4.5** [M] | n/a (detector is per-frame) | hard cutoff **6.0 m** (`DetectorConfig.max_range`) | ghost rate 13.6% of detections >1 m from any true ball [M]; ranging error grows as r²/(h·f) so the rear pair at h=0.25 m is ~2× worse | **sim only** |
| **fuel position** (real hardware) | **zero** | — | — | — | — | `fuel_detect.py:19` — *"the real OV2311s are MONOCHROME, so this finds nothing on today's hardware"* | **does not exist** |
| **fuel, as the tracker delivers it** | see rate above | age p50 0.06–0.14 s, p90 0.24–0.80 s by range [M] | p50 0.21 m / p90 0.43 m @<2 m; 0.30–0.33 m @3–6 m [M] | modelled, unvalidated | 6 m | recall 74–78% <2 m, 57% @2–3 m, **34.5% @3–4.5 m, 17.7% @4.5–6 m** [M]; 2.3% ghosts | **sim only** |
| **other robots — position** (real detector, 4× OV2311 mono 800×600) | 30.6 ms/frame p50 [M] | — | best-of-4-cameras p50 **1.48 m** / p90 2.74 m; **0 of 17 placements within 0.5 m** [M] | — | — | superseded — the detector below replaces this one; on this rig the sim's 0.066 m band is 10 px at 3 m and only 11 of 68 pairs have the opponent in any frustum | **superseded** |
| **other robots — position** (bumper-band detector, **5× AR0234 colour 1920×1200**) | p50 **4.4 ms** per camera-frame empty, **7.3 ms** in a 5-robot scrum → 36.7 ms per 5-camera frame; 0.55 core at 15 Hz on an M3 Max; **Pi 5 [U]** | detect only; 40 ms end-to-end modelled [E] | **UNCONDITIONAL P(nearest detection <0.5 m) = 22.9%** over 6018 in-frustum (frame, target) pairs, dominated by the 60% that are fully occluded. By stratum: **79.0%** fully visible, **83.7% @1.5–3 m and 81.1% @3–5 m when PARTIALLY occluded**, 39.2% inside 1.5 m, 1.0% beyond 8 m. Given a match: p50 **0.203 m** / p90 0.582 m. Track p50 **0.369 m** [M] | — | 0.8–8.0 m hard | phantoms **5.6% of detections, 0.14 per 5-camera frame**; **~16° blind wedge dead ahead** from the front-camera aim seam (fixable, `forward_seam.py`); near field (<1.5 m) the band falls below the frame; **every number is against a defective sim band** (`docs/robot_detection.md` §30.1) | **sim only, conditional on the AR0234 purchase** |
| **other robots — position** (belief model) | ~3.1 detections/s per opponent, ~320 ms mean revisit [M] | age p50 **0.54 s** / p90 1.16 s inside 1.5 m; p50 0.12 s @1.5–3 m [M] | p50 0.309 m / p90 0.648 m overall; **recall 42.4% inside 1.5 m**, 81.1% @3–4.5 m [M] | — | 6 m; 8.4% recall beyond | **20.5% ghost rate** [M] (track *splitting* near real opponents — **not** a phantom-opponent rate, see §7.2 row 12); **9.3% of ticks have zero robot tracks anywhere** [M] | **synthetic** |
| **other robots — velocity** (synthetic detections) | derived from the above | — | — | p50 **0.63 m/s** (39% of a 1.81 m/s true speed); p90 1.74 m/s; heading p50 12.6°, p90 69.6°; **7.1% point into the opposite half-plane**; only 69.3% "useful" [M] | — | degrades sharply for any revisit gap >200 ms [M] | **synthetic, and weak** |
| **other robots — velocity** (real detections, bumper band + CV tracker) | as the detector above | — | — | p50 **1.595 m/s** / p90 3.686 m/s against robots reaching 4.4 m/s [M]. **Not comparable to the 0.63 m/s row** — that was measured against `belief/sensor.py`'s *synthetic* detections, never against a detector reading imagery | — | **the filter is not the lever**: a sweep over `accel_sigma` ∈ {1.5, 2.5, 4, 6} × two gate widths on the recorded detection stream is flat at **1.278–1.432 m/s** [M]. Reaching 0.4 m/s needs detection `sigma_p` ≈ 0.08 m against the measured 0.21 m — a 2.6× detector improvement, not a better filter | **sim only, and the weakest channel** |
| **robot identity** (which of 6) | — | — | — | — | — | `DetectionBatch.ident` is never populated by `belief/sensor.py` (verified by instrumenting a 6000-tick run: `ident ever populated = False`); no real detector emits identity | **does not exist** |
| **ally vs opponent** | — | — | — | — | — | `BeliefPipeline.encode` never passes `ally_mask`, so `encode.py:216` writes `is_ally = 0.0` in every slot on every tick | **does not exist** |
| **ball ownership** (who holds what) | — | — | — | — | — | sim has `fuel_owner`; there is no sensing channel for it at all | **unobservable** |
| **metric depth** | ~1.75–2.1 Hz/cam [M] | 142.8 ms/frame [M] | AbsRel floor ~0.18 even with an oracle anchor [M] | — | — | abandoned 2026-07-29 | **abandoned** |
| **live alliance score** | — | — | — | — | — | FMS publishes clock, alliance and the game-specific message; **not score**. Hub active/inactive *is* derivable onboard from the shift schedule + AUTO result | **[U] — confirm against robot code, then delete `own_points`/`opp_points`** |

### 3.1 The observation blocks, and who supplies each

§3's capability table is by *entity*; the 266-dim vector is by *block*, and the two do not
line up. Every block, with its producer:

| block | dims | producer | status |
|---|---|---|---|
| `ego` | 8 | `EgoState` — pose (3), vel (3), `path_count/path_capacity` (2) | pose/vel from the real EKF **[M]**; `path_count` has **no sensor** — `robot_code.md:347` records NOT FOUND for beam-break/possession/indexer sensors, so it must be an estimator output (`policy_interface.md` §1.5), never truth |
| `ego` — `intake_down` | **0** | carried in the `EgoState` dataclass (`encode.py:51`) and **never encoded** | **defect.** The policy cannot observe whether its own intake is deployed. Free and legitimate self-knowledge (it is a commanded state); decide whether it belongs in the ego block |
| `match` | 21 | FMS clock/state/shift + derived hub status; `own_points`/`opp_points` | points are **[U] sim-only fiction** — see §7.3 |
| `levers` | 1 | **nothing.** `_build_layout` takes `n_levers=1` (`encode.py:57, 91`) and `BeliefPipeline.encode` forwards a caller-supplied array | **[U] — a dimension nobody can name.** `grep -rni lever DESIGN.md docs/ground_truth/ README.md` returns only drivetrain `module_lever_arm`. `policy_interface.md:233` carries it as "Behaviour levers — 1 dim (unchanged)" with no definition either. Either define it and name its producer, or delete it: a dimension nobody can name is a dimension nobody can supply on the robot |
| `robots` | 5×8 = 40 | `MultiTargetTracker` | **synthetic end to end** (§4.3, §5.2) |
| `balls_topk` | 12×5 = 60 | `MultiTargetTracker` | sim only until a colour camera exists |
| `ball_grid` | 17×8 = 136 | `MultiTargetTracker` | sim only; **and see §7.3 — it cannot express "unobserved"** |

### 3.2 Absence semantics — what a zero means in each block

`policy_interface.md` must reproduce this exactly, and today it is inconsistent between the
two entity blocks. Verified on an empty world (`ObservationEncoder.encode` with all-empty
`BeliefSnapshot`, field 16.54 × 8.02):

```
ego 8 nonzero 3 | match 21 nonzero 5 | levers 1 nonzero 0
robots 40 nonzero 0 | balls_topk 60 nonzero 0 | ball_grid 136 nonzero 0
```

| block | absence encoding today | problem |
|---|---|---|
| `robots` slot | all 8 features 0, including `valid = 0` (`encode.py:37`) | **OK.** One unambiguous bit |
| `balls_topk` slot | all 5 features 0 (`_BALL_FEATS = 5`: dx, dy, dist, conf, age — **no `valid`**, `encode.py:38`) | **defect.** An unfilled slot decodes as *"a ball at the ego's exact centre, distance 0, confidence 0, **age 0**"* — and `age = 0` after `tanh` is the **freshest possible value**, bit-identical to a ball detected this instant. The only disambiguator is `conf = 0`: one feature out of five, against three geometry features a network will weight early |
| `ball_grid` cell | `tanh(Σconf / 3)`, so 0.0 (`encode.py:244-254`) | **defect, and the worst one.** "Swept clean" and "no camera can ever see this" are the same number. See §7.3 |

**Required fixes, in the order they matter:**

1. Add a coverage channel to the grid (§7.3). Grid becomes two-channel: `(belief, coverage)`,
   136 → 272 dims, or 136 + a coarser coverage grid.
2. Add `valid` to `_BALL_FEATS` (5 → 6; `balls_topk` 60 → 72; obs 266 → 278) **and set
   `age = 1.0`** (saturated `tanh`, i.e. maximally stale) rather than 0 in unfilled slots, so
   that even a model that ignores `valid` reads absence as *old*, not *fresh*.
3. Adopt `sim2d/obs.py`'s NaN discipline (`obs.py:3-6`) for any dimension a host cannot fill,
   so a reward or observation that reads an unfillable dim fails loudly.

### 3.3 Latency, stage by stage

Measured, 2026-07-06/07 acceptance session (`perception_plan.md` §7–8):

| stage | measured | note |
|---|---|---|
| FrameExport render, 4 cams | 20 fps/cam achieved (30 fps target) [M] | render-bound on the M3 Max |
| feeder → VM (vmnet TCP) | p50 ~1 ms, p90 ~2 ms [M] | latest-wins |
| ffmpeg → v4l2loopback ring → cscore grab | **p50 40–65 ms, p90 120–200 ms** [M] | sim-only stage; real robot USB→cscore ≈10 ms [E] |
| cscore grab → detect → publish | p50 2–3 ms, p90 6–29 ms [M] | pyapriltags CPU |
| `pos-extrapolator/robot-position` | ~35 /s, last-pose age 2–40 ms [M] | |

The v4l2loopback stage has a fix (`receiver.py --push-hz`, default 90) measured in an isolated
probe at p50 ~6 ms / p90 ~36 ms, **validated in-probe and NOT deployed to the fleet**.

**End-to-end pixel→pose latency has never been measured.** The per-stage table stops at
"publish"; the EKF's own fusion latency and the age of `Global/pose` relative to the *pixels*
are unknown, and the stack stamps at publish rather than capture (`backend_recon.md:70`), so
that staleness is unaccounted for at the fuser. The experiment that would settle it is in
§10.3.

**Best estimate for the real robot, end to end:** 70–110 ms p50, 150–250 ms p90 **[E]** —
USB→cscore ~10 ms + detect 2–3 ms (p90 29) + Autobahn hop + EKF + NT publish + the policy's
own 20 ms tick quantisation at 50 Hz. That is ~2× the modelled 40 ms. It is second-order next
to the 120–540 ms *revisit* staleness, which the sim already models.

#### Latency magnitude is not the problem. Timestamp *error* is.

The sim models lag and models it honestly: `sensor.py:252` sets `t_capture = t − latency_s`
and `tracker.py:140` calls `_predict_to(batch.t_capture)`, so **the sim tracker is always
handed the true capture time**. It therefore never experiences the failure the real stack
guarantees:

- The stamp is wall-clock `time.time()*1000` taken at **publish**
  (`backend_recon.md:70,72`), not at capture.
- The cscore hardware capture timestamp **is discarded** — `backend_recon.md:53`: *"The
  returned CSCore timestamp is only checked for zero; it is not propagated into published
  messages."*
- The stamps come from **three independently chrony-disciplined Pi clocks**, and this
  document already measures the consequence when they disagree: a VM/host skew turns 3.5 cm
  of pose error into **3.7 m with every service green** (§4.1), and `USING_PERCEPTION.md` §1
  carries the operator pre-flight built specifically to catch it — a procedure that exists
  only for the VMs and **has not been ported to the real robots**.

This is exactly the `fix/vision-fusion-timing` bug class. A Kalman consumer sees two distinct
symptoms from a stamp error `δt`, and neither is modelled anywhere in `belief/`:

1. **Velocity bias ∝ δt.** Retrodicting to the wrong time turns ego motion into apparent
   target motion. At 3 m/s of ego speed a 50 ms stamp error is 0.15 m of injected position
   error *correlated with ego velocity* — the tracker cannot average it out because it is not
   noise.
2. **Mahalanobis gate rejections ∝ ω·δt.** The gate is 3.5σ (`TrackerConfig.gate_mahalanobis`);
   a fast yaw rate times a stamp error rotates the whole detection set out of the gate, so
   **the channel dies precisely when the robot is moving fast, which is when it matters.**
   The commanded envelope reaches `max_omega = 7.6 rad/s`; at 50 ms that is 0.38 rad = 22°.

**Required model** (all MISSING, §7.2 rows 25–26): split `latency_true` from
`latency_believed` in `SensorConfig` and randomise the *difference*; give each camera a clock
offset = constant bias + slow random walk + occasional NTP step; add a catastrophic ego-jump
mode (metres, all services green, persisting until re-latch).

**Render-rate contradiction, resolved.** One audit measured MuJoCo offscreen render at
28.3 ms/cam; `perception/README.md` claims ~13 ms. Re-run on a quiet machine just now:

```
$ uv run python scripts/perception/render_rate.py --ticks 60
resolution (800, 600), cameras 4, robots 6, fuel 504
physics tick     median    8.955 ms  (  2.23x realtime)
render per cam   median   14.919 ms  (   67.0 renders/s serial)
tick + 4 cams   median   68.633 ms  ( 0.291x realtime)
```

**Believe 14.9 ms/cam.** The 28.3 ms figure was measured with two other workflows saturating
the machine. The documented 13 ms is close enough to be the same measurement.

---

## 4. The detectors, in detail

### 4.1 AprilTags — the only thing feeding a real estimator

Real, unmodified `april-server` on the emulated Pis; 800×600 OV2311 configured at 100 fps,
`tag_size` 0.1651 m, CPU detector (`docs/ground_truth/robot_code.md:142`). Accuracy is
measured only *through the fused pose*:

| phase (60 s scripted session, `perception_plan.md` §8) | \|pos err\| p50 | p95 | yaw p50/p95 |
|---|---|---|---|
| tags visible | **5.9 cm** | 12.1 cm | 1.8° / 4.0° |
| tags hidden, 20 s blind traverse ~9 m **[E]** | 33.7 cm | 37.5 cm | 4.4° / 6.3° |
| tags back | 9.9 cm | 16.2 cm | 1.8° / 4.6° |

corr(tags/s, mean |pos err|) = **−0.62**. Per-tag reprojection error and range-dependent bias
are **[U]**.

Two caveats already in the ledger: (1) VM-vs-host clock skew after a Mac sleep turns 3.5 cm
into 3.7 m with every service green — and it retroactively confounds the earlier "0.4 s
along-track lead" jitter results; (2) an autobahn relay deadlock takes `tags/s` to 0 with the
camera loop still alive. Both fixes are deployed to the VMs and **must be ported to the real
robots**. The only written-down defence is the operator pre-flight in
`docs/USING_PERCEPTION.md` §1 — `sntp` the host, `chronyc makestep` each VM, re-latch the
extrapolator — which is a **multipass-specific procedure with no real-robot equivalent**.
§10.10 owns porting it; until then, treat "every service green" as no evidence at all that
the pose is right.

### 4.2 Fuel — works in sim, does not exist on the real camera

`pwrdrive/perception/fuel_detect.py`: numpy chroma mask → run-length components →
**bottom-edge** ground-plane ranging + apparent-size cross-check → field XY. Emits
`FuelDetection`, converted to `belief.DetectionBatch` by `detections_to_batch`
(`fuel_detect.py:295`).

`uv run python scripts/perception/measure_detectors.py` (4 sim poses × 4 cameras, 16 rendered
800×600 frames, 66 detections; error = distance to the nearest true in-play ball, which is a
*favourable* metric — it cannot see a mis-association):

```
detect cost       p50 12.9 ms   p90 14.8 ms       (one M3 Max core)
pos err (m)       p50 0.091     p90 1.234
ghost rate (>1 m) 13.6%
recall <3 m       59.1%    (per-pose mean over 3 poses)
  range 0.0-1.5 m  n=40  p50 0.070  p90 0.495
  range 1.5-3.0 m  n=19  p50 0.207  p90 0.903
  range 3.0-4.5 m  n= 7  p50 0.963  p90 1.566
```

The range dependence is structural: ground-plane ranging error grows as r²/(h·f), and the
rear cameras at h = 0.2527 m are ~2× worse than the front pair at 0.47–0.49 m. The detector
refuses to report past 6 m rather than emit garbage.

> **These numbers are weak evidence and must not be used as the basis of a quantitative law.
> Four independent problems, all in the direction of flattering the detector:**
>
> 1. **The range buckets are self-confounding.** `measure_detectors.py:75` buckets by
>    `d.range_m` — the *detector's own reported range*, not the true range. A detection whose
>    range is over-estimated by 1 m is filed in the far bucket **and** carries a 1 m error, so
>    error-versus-range is inflated at the far end and deflated at the near end **by
>    construction**. The far bucket driving the "~6× optimistic" claim in §7.2 row 5 is
>    **n = 7**.
> 2. **The error metric is distance to the *nearest* true in-play ball**
>    (`measure_detectors.py:75`), which in a depot pile is generally not the ball that was
>    detected. It is a lower bound on error, not an estimate of it.
> 3. **The recall is structurally inflated.** `measure_detectors.py:79-82` asks whether ANY
>    detection lies within **0.5 m** of each true ball. Fuel is 0.15 m in diameter and sits in
>    dense piles, so **one detection "recalls" every ball in a 0.5 m disc** — a dozen balls per
>    detection in a depot. And the headline is a per-pose mean over **3 poses** (only 3 of the
>    4 sampled poses had any ball within 3 m), which the script prints and an earlier draft of
>    this document dropped.
> 4. **It was measured through the sim's frustum, not the real one.** `FeedRenderer` uses
>    MuJoCo's symmetric `fovy`, which §6.1 shows gives **3.3–3.6° more downward view** than the
>    hardware (~0.09 m of extra near-field floor per front camera). Every accuracy and recall
>    number in §4.2 and §4.3 therefore inherits that optimism and is an **upper bound**.
>
> **The fix (§10.11):** associate each detection to a *single* true ball (Hungarian on the
> image plane, or nearest-true-in-frustum, one-to-one), bucket on that ball's **true** range,
> use a match radius no larger than ball diameter + measured p50 error, and sweep ≥ 50 poses
> for ~2 000 detections. Until that runs, the "2.3× / ~6× optimistic" claims in §7.2 row 5 are
> **[E]**, and `p_detect_ball = 0.82` has **no empirical support** — §7.2 row 4 says the
> config's provenance is unstated and then offers this recall as post-hoc support, which it
> cannot bear.

**The blocker:** `fuel_detect.py:19` — *"the real OV2311s are MONOCHROME, so this finds
nothing on today's hardware."* Confirmed by `scripts/export_camera_dataset.py:5-12` (current
= Arducam B0322/OV2311, 1600×1200 **grayscale**; proposed = B0495/AR0234 colour). A
`score_mono_fallback` is referenced in the docstring; **no evidence it has been evaluated.**
The entire fuel channel is contingent on a camera swap that has not happened.

### 4.3 Other robots — measured, and it does not work

`pwrdrive/perception/robot_detect.py`, self-labelled *"EXPERIMENTAL — DOES NOT WORK YET"*
(line 1). Floor-interruption segmentation → width-primary ranging (a robot footprint is
rule-constrained near 0.9144 m). Docstring claim (2026-07-29): median 1.17 m, 1/8 within
0.5 m. Reproduced independently (ego fixed at (8, 4, 0°), one opponent at 3 ranges × 6
bearings, 17 legal placements, best detection across all 4 cameras):

```
robot_detect over 68 rendered frames, 17 opponent placements
  detect cost   p50 30.6 ms   p90 36.5 ms
  raw detections 98
  BEST-of-4-cam err to the true opponent: p50 1.48 m   p90 2.74 m
  placements with a detection within 0.5 m: 0/17
```

(Same caveat as §4.2 item 4: rendered through MuJoCo's symmetric `fovy`, so this is an
*upper bound* on the real detector's performance.)

**Zero out of 17.** The docstring's own diagnosis (a fixed near-field feature, probably the
ego's own superstructure — emptying the fuel pool changed nothing, 1.17 vs 1.24 m) matches
what I see. Its conclusion stands: *"a learned detector is probably required after all."*
It has **no test file**, so the 1.17 m figure has no guard.

**Note the *shape* of this failure, because it is the one the corruption model cannot
produce.** The failure is not "misses an opponent" and not "reports an opponent in a random
place each frame". It is a **fixed feature at a fixed ego-relative bearing and range that
never goes away**. Fed through the shipped tracker (`/tmp/ghost_probe.py`: 30 s, ego driving
at 1.5 m/s, one ROBOT detection pinned 1.2 m dead ahead at 10 Hz with 5 cm jitter, no other
targets):

```
robot tracks: 1
  conf 0.955   age 0.080 s   vel [1.434, -0.019]   offset_from_ego [1.145, -0.030]
  ego [47, 4]  ego vel [1.5, 0]
```

**A permanent, highest-confidence-in-the-vector opponent glued to the front bumper for the
whole match, reporting the ego's own velocity as its own.** Nothing in `belief/sensor.py` can
generate this (§7.2 row 12).

Note the sim renders one robot mesh in two colours against untextured carpet with no arena
lighting; the field has five opponents of arbitrary appearance. `robot_detect.py:23-26` makes
this argument itself and concludes the sim is not useful for training an *appearance* model.

### 4.4 Depth — abandoned, but the code and the report are still here

**Abandoned 2026-07-29**, recorded in exactly one place, `pwrdrive/belief/config.py:12`.
Nothing else in the repo records the decision: `perception/depth/__init__.py:1` still calls
itself live research; `docs/depth_calibration_report.md` still ends with a confident 5-item
"recommended next steps"; `scripts/depth_exp/` (12 scripts) still runs;
`assets/models/depth/model.onnx` (99 MB) + `model_fp16.onnx` (50 MB) are still on disk.
**A reader landing on the depth report gets shipping advice for a dropped path.**

What the campaign established before it was dropped (sim only): geometry anchoring beat
AprilTag anchoring on availability (22/25 vs 10/25 static frames) and matched it on accuracy;
the accuracy floor was the network (~0.18 AbsRel oracle); throughput was the killer — 142.8 ms
→ **1.75 Hz/cam** for 4 cameras round-robin on one estimator, and a second estimator was a
*net slowdown* (0.94× — CPU-EP sessions do not parallelise). The Jetson/TensorRT ~3× is a
citation, not a measurement.

None of the report's §7 recommendations were applied: `depth/gating.py:81` still
`max_residual=0.05` (report: raise to 0.10–0.12), `depth/model.py:39` still prefers
`CoreMLExecutionProvider` (report: 2.2–2.8× slower than CPU), `model.py:64` still
`input_hw=(392,518)` (report: dominated by 266×350), and `disagree_frac` — the one occlusion
detector that worked — exists only in `scripts/depth_exp/`. Test output confirms the live
default: `[info] depth provider=CoreMLExecutionProvider latency=936.8 ms`.

**For the policy interface: assume no metric depth.**

---

## 5. What the belief layer delivers

This matters because it is the only thing that would feed a policy.

### 5.1 Shape

`DetectionBatch` (field-frame XY + 2×2 anisotropic covariance + kind, stamped at **exposure**
time) → `MultiTargetTracker` → `BeliefSnapshot` → `ObservationEncoder`.

- **State:** 4-D `[x, y, vx, vy]` per track (`tracker.py:21`), position-only measurement
  `H = [I 0]` (`tracker.py:203-235`). No orientation, no size, no acceleration.
- **Motion:** one damped-CV formula for both kinds (`tracker.py:84-122`). BALL = `vel_tau
  0.9 s` + bounded position random walk `ball_pos_rw 0.14 m/√s`, so an unobserved ball settles
  to a fixed point. ROBOT = `vel_tau 1e6` (undamped CV) with piecewise-white accel
  `sigma 4.0 m/s²`.
- **Association:** greedy nearest-neighbour, Mahalanobis gate 3.5, kind-compatible only.
  Ambiguity flag if >1 gated candidate within 0.35 m; that discounts `p_exist` by 0.8 but does
  not defer the assignment.
- **Birth:** every unmatched detection spawns a TENTATIVE track at `p_exist 0.45`, velocity 0
  with 3 m/s (robot) / 1 m/s (ball) sigma. Capacity 220 ball + 8 robot, lowest-confidence
  evicted at capacity.
- **Death:** `age > max_coast` (12 s ball / 3 s robot) OR confidence < 0.04 OR (`hits < 2` and
  `age > 5 s`).
- **Negative information:** a track inside a serviced frustum that produced no detection gets
  `p_exist *= (1 - p_detect)` (`tracker.py:356-372`). This is what makes "looking at empty
  carpet" kill a track fast — **in sim. It does not exist on the real wire.** See below.

> **Seam defect: negative information cannot cross the declared sim/real boundary.**
> `belief/types.py:3-6` declares *"`DetectionBatch` is the only thing crossing the sim/real
> boundary"*, and `sensor.py:430` emits `DetectionBatch.empty(t_capture, cam_idx)` on a
> serviced-but-empty frame, plus a `FrustumReport` describing what was looked at. **The real
> stack sends neither.** `backend_recon.md:333`: *"April-server only publishes tag messages
> when at least one tag is found; empty detections produce no `apriltag/tag` message."* The
> fuel/robot detectors, when they exist, would be built the same way, and the patched
> Autobahn client **drops publishes on a closed transport by design**
> (`infra/pis/autobahn/autobahn_client_pwrdrive.patch`).
>
> So on the robot the consumer cannot distinguish **"camera looked and saw nothing"** from
> **"camera dead / Pi hung / publish silently dropped"** — and the sim gives it the former for
> free on every serviced tick. This is not a small discrepancy: §5.1 calls negative
> information *"what makes looking at empty carpet kill a track fast"*, and §7.2 row 17 spends
> a row debugging its implementation. **The ghost rates (2.3% fuel / 20.5% robot) describe a
> system that does not exist.**
>
> Two ways out, and somebody must pick one: (a) the real detector publishes empty batches with
> a serviced-frustum descriptor — a robot-code change nobody has scoped and which costs wire
> bandwidth (§9.11); or (b) the tracker runs **without** negative information, in which case
> the ghost rates must be re-measured with it disabled and *that* is the number to design
> against. Either way, add a randomisation mode where a fraction of empty frames are simply
> **absent** rather than empty (§7.2 row 27).
- **Confidence** is derived, `p_exist × 1/(1 + var/0.5²)` — not a tuned half-life.

### 5.2 Measured output

`uv run python scripts/belief_diag/jitter_report.py` (6000 ticks, 6 robots, 504 fuel, 3.0 m
recall radius, 0.5 m match gate):

```
live tracks        fuel  40.2      robots 1.85
seen%              fuel  67.4%     robots  56.8%
ghost%             fuel   2.3%     robots  20.5%
fuel  pos err (m)  p50 0.165  p90 0.310      fuel  age (s) p50 0.080  p90 4.780
robot pos err (m)  p50 0.309  p90 0.648      robot age (s) p50 0.200  p90 1.940
robot vel err (m/s)p50 0.628  p90 1.677
confidence         real 0.481   ghost 0.278   separation +0.203
```

Broken out by true range (`uv run python scripts/perception/belief_quality.py`), which is
where the shape of the problem shows:

```
opponent robots     recall   perr p50/p90   verr p50/p90   age p50/p90   conf
  0.0-1.5 m          42.4%    0.34/0.74      0.78/1.54      0.54/1.16    0.63
  1.5-3.0 m          57.2%    0.27/0.66      0.66/1.60      0.12/0.96    0.69
  3.0-4.5 m          81.1%    0.25/0.49      0.48/1.53      0.06/0.30    0.70
  4.5-6.0 m          61.7%    0.33/0.64      0.76/2.20      0.10/0.36    0.52
  >6.0 m              8.4%    (coasting remnants only)

fuel                recall   perr p50/p90   age p50/p90
  0-1 m              73.8%    0.21/0.43      0.06/0.38
  1-2 m              77.7%    0.21/0.42      0.06/0.24
  2-3 m              56.9%    0.26/0.45      0.06/0.34
  3-4.5 m            34.5%    0.30/0.46      0.06/0.48
  4.5-6 m            17.7%    0.33/0.47      0.14/0.80
```

(Re-run on a quiet machine: recall 41.7% / 81.0%, velocity p50 0.63 m/s, heading p50 12.6°,
7.0% sign flips, `ticks with >=1 robot track anywhere: 90.7%`. Everything reproduces within
seed noise; the coast and ID-swap tables are identical.)

**What the 20.5% "ghost rate" is and is not.** It is measured as tracks with no true
opponent within the 0.5 m match gate, and inside 1.2 m the tracker **splits** real opponents
— §5.3 measures 2.4 tracks for 2 robots. So 20.5% is overwhelmingly *track splitting near a
real robot*, which is benign: the extra track is roughly where a robot actually is. **It is
not a rate of phantom opponents in empty space, and it must not be used as one** (§7.2
row 12 previously did).

**Recall is worst where it matters most.** An opponent inside 1.5 m — collision range — is
tracked 42% of the time, half as often as one at 3–4.5 m. That is geometry (§6), not tuning.
**Unweighted, this is unactionable:** nothing here says what fraction of a match is spent
with an opponent inside 1.5 m, so the reader cannot tell whether 42% is a footnote or the
headline (§13 Q3).

**Velocity is the weakest thing in the vector.** Over 2 seeds × 6000 ticks against ground
truth, true opponent speed p50 1.81 m/s:

```
|v_est - v_true|     p50 = 0.63 m/s   p90 = 1.74 m/s
err / true speed     p50 = 0.39
heading error        p50 = 12.6 deg   p90 = 69.6 deg
points >90 deg wrong 7.1% of samples
speed ratio est/true p10 = 0.49  p50 = 0.95  p90 = 1.45
"useful" (|angle|<30 deg AND 0.5<ratio<2):  69.3% of matched samples
```

Unbiased in magnitude, ~40% relative error, and **one sample in fourteen points the opponent
into the opposite half-plane**. Usable as a coarse "is it coming toward me" cue; not usable as
a lead-time predictor.

**A large share of those vectors are birth artifacts, and the policy has no way to tell.**
`tracker.py:322-326` spawns a track at `x = [px, py, 0, 0]` with `P[2,2] = P[3,3] = 3.0²` —
velocity is a *placeholder*. But `_confidence_of` (`tracker.py:401-407`) reads only the
**position** block of `P`, so a newborn track with a tight position covariance reports
`conf ≈ p_exist_init × loc ≈ 0.4` while its reported velocity is exactly zero. With ~320 ms
per-opponent revisit against a ~1.1 s effective track lifetime (§5.3), tracks are constantly
being born; that is consistent with the reproduced `speed ratio est/true p10 = 0.49` — the
low tail is newborns reporting near-zero speed at usable confidence. **The observation has no
feature that separates a converged velocity from a placeholder.** Fix: expose velocity quality
as a ninth robot feature, e.g. `1/(1 + trace(P[2:,2:])/σ_v_ref²)`, or spawn with a separate
`vel_valid` bit (§7.2 row 28). It is cheap, and it is the difference between a policy that
ignores a bad velocity and one that plans against it.

The driver is **revisit rate**, not measurement noise. Measured throughput: 15.6 robot
detections/s across 5 opponents = **~3.1/s per opponent, ~320 ms mean revisit**, versus 539
ball detections/s. Controlled sweep (constant-velocity robot, 0.31 m position sigma = the
measured tracker error):

```
revisit    naive 2-pt sigma    KF verr p50   KF verr p90
  33 ms         13.29 m/s          0.29         0.49
  50 ms          8.77 m/s          0.30         0.60
 100 ms          4.38 m/s          0.50         0.87
 200 ms          2.19 m/s          0.65         1.20
 400 ms          1.10 m/s          0.98         1.59
 800 ms          0.55 m/s          1.10         1.99
```

The Kalman smoothing is doing a lot of work, but the curve is steep exactly where the real
system sits. Halving opponent revisit from 320 ms to 160 ms is worth ~0.2 m/s. **More cameras
that do not raise per-target revisit buy nothing here.**

### 5.3 Degradation modes the sim must reproduce

**Coasting a confirmed robot track** (detections stop at t0):

```
 gap    perr p50   perr p90   conf     alive%
 0.1s     0.23       0.44     0.795    100%
 0.2s     0.26       0.51     0.701    100%
 0.5s     0.38       0.75     0.322    100%
 1.0s     0.58       1.14     0.050    100%
 2.0s      —          —         —        0%
```

Position error roughly doubles by 500 ms, confidence falls 0.80 → 0.32. **Effective robot
track lifetime with no detections is ~1.1 s** — `prune_confidence = 0.04` fires long before
`max_coast_robot_s = 3.0`, so that config value is dead. A ball track by contrast holds
position and bleeds confidence slowly over ~12 s.

**Two robots close together** (both detected at 10 Hz for 3 s; identity read only in the first
3 frames):

```
 sep    n_tracks   ID-swap%   ID entropy (bits, max 2.58)   ID top-1 correct
 0.3 m    2.18       45.7%             2.57                    48.0%
 0.5 m    2.28       41.0%             2.56                    48.7%
 0.8 m    2.45       44.0%             2.53                    37.7%
 1.2 m    2.44       26.0%             2.46                    55.3%
 2.0 m    2.06        1.0%             2.36                    96.3%
 3.0 m    2.04        0.3%             2.35                    97.3%
```

Inside ~1.2 m the tracker spawns spurious extra tracks (2.4 tracks for 2 robots) and loses
identity almost entirely. Beyond 2 m both recover. This is designed behaviour
(`identity_swap_radius = 1.2`) and it is the right thing to model: **a scrum destroys
who-is-who.**

**Error as a function of track age** (matched opponent tracks):

```
 age 0.0-0.1 s   perr p50 0.24  p90 0.47   verr p50 0.54
 age 0.1-0.3 s        0.30       0.60           0.65
 age 0.3-0.6 s        0.36       0.69           0.68
 age 0.6-1.2 s        0.52       0.81           0.81
 age 1.2-3.1 s        0.66       0.86           0.89
```

### 5.4 Slot permutation — the interface bug

`BeliefSnapshot` carries **no track ID** (`types.py:88-107`), and the encoder fills robot
slots by descending confidence (`encode.py:206`). Measured: **encoder robot slot 0 refers to a
different real opponent every 0.31 s (6.4% of ticks), and is a ghost or empty 21% of the
time.** A recurrent policy cannot integrate a specific opponent across ticks through this
interface. Ball slots are sorted by distance, so they are permutation-*invariant* but equally
non-persistent. **Whether this is a defect or a non-issue depends entirely on whether the
policy is recurrent, which no document states** (§13 Q5).

### 5.5 Identity and alliance are dead end to end

- `belief/sensor.py:422-437` constructs `DetectionBatch` without `ident`; instrumenting a
  6000-tick run gives `batch.ident ever populated by sim sensor: False`. So `robot_identity`
  stays a flat 1/6 prior forever, and `snapshot.robot_identity` came back empty-shaped.
- The tracker's whole Bayesian re-ID path (`tracker.py:239-307`) is exercised only by
  `tests/test_belief.py`.
- `BeliefPipeline.encode` (`pipeline.py:134-148`) never passes `ally_mask`, so
  `encode.py:216` writes `is_ally = 0.0` in **every slot on every tick**. A policy trained on
  this cannot distinguish a teammate from an opponent.

---

## 6. Blind spots — geometry, not tuning

Reproduced by:

```sh
uv run python scripts/perception/coverage_geometry.py            # frusta, arcs, approach timeline
PYTHONPATH=. uv run python scripts/perception/self_occlusion.py  # ray-cast vs own CAD
uv run python scripts/perception/robot_visibility_map.py         # P(detect a robot) vs range
```

### 6.1 The actual hardware

Four `OV2311`, 800×600, 100 fps, `do_detection: true` (`docs/ground_truth/robot_code.md:142`),
**`exposure_time: 30` with `exposure_dynamic_framerate = 0`, `image_stabilization = 0`, and
fixed focus** (`backend_recon.md:37, 61`). Read that again: **there is no adaptation to venue
lighting at all.** Two consequences the rest of this document must carry (§7.2 row 11, §8):
`fuel_detect` is a fixed-threshold chroma mask tuned on unlit CAD renders, so **illumination
is a first-order term in the one detector that works**; and at a pinned 30-unit exposure a
fast yaw smears tags and balls into streaks, so **tag yield — and therefore ego-pose error —
is a function of `|v|` and `|ω|`, not only of tags/s.** The commanded envelope reaches
`max_omega = 7.6 rad/s`; the blur-limited ω at this exposure is **[U]** and is a one-afternoon
bench measurement (§10.11).
Intrinsics verbatim in `pwrdrive/perception/calibration.py:63`; mounts reconciled from config
extrinsics + CAD plate heights in `pwrdrive/render/cameras.py:80-110`.

| camera | x (m) | y (m) | z above carpet (m) | yaw | HFOV | VFOV (up / down) |
|---|---|---|---|---|---|---|
| front_left | +0.0813 | +0.324 | 0.4747 | +45.000° | 82.60° | 66.10° (36.21 / **29.90**) |
| front_right | +0.1360 | −0.324 | 0.4937 | −52.904° | 82.68° | 66.13° (36.27 / **29.85**) |
| rear_left | −0.0813 | +0.324 | 0.2527 | +135.000° | 82.33° | 65.80° (36.46 / **29.33**) |
| rear_right | −0.2970 | −0.297 | 0.2527 | +225.000° | 82.41° | 66.03° (34.88 / **31.14**) |

Half-angles come from undistorting the image border through `K` + Brown–Conrady, so they
include the **asymmetric principal point** (`cy` = 321–340 px on a 600 px sensor). The real
camera sees **~30° down and ~36° up**, not the symmetric ±33.4° that `fovy` implies. Mount `z`
is carpet-relative, verified against the built model (`d.cam_xpos[front_right][2] == 0.4937`,
robot body at `z = 0.25 = box_hz`).

**The sim renders a different frustum from the real camera.** MuJoCo `fovy` is symmetric, so
the sim gives every camera **3.3–3.6° more downward view** than the hardware — ~0.09 m of
near-field floor per front camera (0.606 m vs 0.695 m for `front_left`). `belief/sensor.py:145-149`
inherits the same symmetric assumption. **Fix this: it is a free optimism the policy will learn.**

### 6.2 Azimuth coverage of the ring (fuel at z = 0.075)

4 × 82.5° = 330° of raw budget against a 360° ring, so the ring cannot close. Mount parallax
spends more of it the closer the target is.

| range | covered | forward blind arc | right | left | rear |
|---|---|---|---|---|---|
| 0.50 m | **0.0%** | — nothing is visible at all, in any direction — | | | |
| 0.75 m | 25.5% | −115.2 … +98.6 (one 213.8° hole) | | | +151.4 … −154.3 |
| 1.00 m | **42.0%** | −27.9 … +22.1 (50.0°) | −109.6 … −34.5 | +56.1 … +97.5 | +157.9 … −159.9 |
| 1.50 m | 72.9% | −22.2 … +15.7 (37.9°) | −104.1 … −87.7 | +83.8 … +96.4 | +164.2 … −165.3 |
| 3.00 m | 82.3% | −16.6 … +9.6 (26.1°) | −98.7 … −90.7 | +85.0 … +95.3 | +170.4 … −170.6 |
| 6.00 m | 87.0% | −13.8 … +6.5 (20.3°) | −96.1 … −92.1 | +85.5 … +94.7 | +173.4 … −173.2 |
| ∞ | 91.1% | −11.3 … +3.9 (15.1°) | 0.25° | 8.2° | 8.5° |

> **Do not use the 48.3% / 63.4% / 73.0% table** that appears in earlier notes. It comes from
> `scripts/belief_diag/azimuth_coverage.py:21-23`, which hardcodes `EGO_Z = 0.10` /
> `BODY_HZ = 0.25` and places every camera **0.15 m too low**. Near-field coverage there is
> roughly double the truth (0.75 m: 48.3% reported vs 25.5% actual). See §6.7.

For a *robot*-height target (0.35 m) the picture is the same wedge with slightly better
elevation reach — per-frame P(detect a robot) with all four cameras serviced
(`robot_visibility_map.py`):

```
as-built 4x OV2311, pitch 0        proposed 5x B0610 (98 deg H)
  range   mean p  blind ring  wedge     range  mean p  blind ring  wedge
  0.75 m   0.385    57.2%      64 deg   0.75 m  0.845    6.1%       0 deg
  1.00 m   0.570    36.7%      52 deg
  1.50 m   0.655    27.2%      38 deg   1.50 m  0.901    1.7%       0 deg
  3.00 m   0.745    17.2%      26 deg   3.00 m  0.919    0.6%       0 deg
  6.00 m   0.079    19.4%      32 deg
```

The **azimuth** wedge widths agree with the fuel table to within a degree (52 vs 50.0 at 1 m;
38 vs 37.9 at 1.5 m; 26 vs 26.1 at 3 m), which is the expected result: **the wedge is
azimuthal, so target height barely moves it.** The 6 m row collapses because of the 6.0 m
`max_range` cutoff, not geometry.

> **The two tables use different opponent heights, and the elevation constraint does NOT
> agree.** An earlier draft quoted them side by side and concluded only that "the wedge widths
> agree" — true for azimuth, and silently false for minimum range.
>
> | source | opponent target z | front-pair minimum range |
> |---|---|---|
> | `belief/sensor.py:366` — `rob_z + 0.25` | **0.50 m** | **0.000 m** (verified: 0 m for all four cameras — the target is at or above every camera) |
> | `scripts/perception/robot_visibility_map.py:3` | **0.35 m** | 0.217 / 0.250 m (real half-angles); 0.189 / 0.218 m (symmetric `fovy`) |
> | what the real detector keys on | **~0 m** — `robot_detect.py` segments the *floor interruption* and ranges by footprint width | **0.826 / 0.860 m** front pair, 0.450 / 0.418 m rear pair |
>
> So `belief/sensor.py` gives opponents **literally zero elevation-driven minimum range**,
> which is the most optimistic of the three by a wide margin. This matters because §6.2's
> `P(detect robot)` table (0.385 → 0.845 at 0.75 m) is the stated justification for the ~$700
> camera purchase in §10.2, while §5.2's opponent recall comes from the *other* assumption —
> and the honest assumption (base at z ≈ 0) makes the front pair blind to opponents inside
> ~0.83 m regardless of azimuth, which is exactly collision range.
>
> **Fix (§10.5(f)):** unify on one documented target height with a stated rationale — the
> recommendation is **z = 0 with the footprint-width ranging model**, because that is what the
> shipped detector keys on — then re-run `robot_visibility_map.py` and the `belief/sensor.py`
> frustum test, and re-derive §5.2 and §10.2's purchase case. Until then treat the
> `P(detect robot)` row and §5.2's opponent recall as **not mutually consistent**.

### 6.3 The forward blind wedge — confirmed, but the "±16° at all ranges" claim is refuted

Bounded by `front_left`'s right image edge at `45.0 − 41.56 = +3.44°` and `front_right`'s left
image edge at `−52.904 + 41.94 = −10.96°`.

- Asymptotic wedge: **−11.3° … +3.9°, 15.1° wide**, centred **−3.7°** — asymmetric, biased
  right, **not** ±16°/32°.
- Azimuths with **no visible range at all** out to 6 m: **−13.7° … +6.4° (20.1° wide)**.
  Under 3 m: −16.5° … +9.5°. Under 1.5 m: −22.2° … +15.7°.
- What *is* true near ±16° is the near-field cone: at −16° nothing closer than 3.33 m is
  visible; at +16°, nothing closer than 1.47 m. That is probably the origin of the prior claim.
- The wedge is **azimuthal, not elevational**: pitching all four plates nose-down does not
  close it at any angle from 0° to 30°. 5° of downtilt does recover near-field elevation (1 m
  coverage 42.0% → 63.3%) and 20° pulls the closest-possible sighting from 0.858 m to 0.542 m,
  but azimuth 0 stays blind at every range and every pitch.
- **Fuel pitch and robot pitch are in direct conflict.** Pitching 20° down helps near fuel but
  makes robots *worse* — the near-field blind ring goes 57% → 73% at 0.75 m, because a 0.35 m
  target leaves the top of a 66.8° vertical FOV.

### 6.4 Minimum range, and the intake — the key result

Nearest floor ball each camera can see, `(z − 0.075)/tan(down half-angle)`: front_left
**0.695 m**, front_right 0.730 m, rear_left 0.316 m, rear_right 0.294 m (from the camera).

Combining azimuth and elevation: **the closest a floor ball can ever be seen anywhere in the
forward hemisphere is 0.858 m, at azimuth +25.3°** (0.777 m at +27.9° under the sim's
symmetric frustum).

The intake capture volume is `x ∈ [0.45, 0.71] m`, `|y| ≤ 0.32 m` (`config/models.py:333-334`).
Its farthest corner is 0.779 m from robot centre — **inside** the 0.858 m minimum-sighting
radius.

> **The capture volume is 0.00% visible. Under real intrinsics, under the sim's symmetric
> intrinsics, and at every plate pitch from 0° to 30°. The robot cannot see a game piece at
> the moment it intakes it, and no aiming or tilting of the existing four cameras changes
> that.**

Verified independently of the analytic model by segmentation-rendering the real MJCF with a
fuel sphere teleported onto the +x axis (all four `mujoco.Renderer` passes, 800×600):

```
ball dead ahead at x = 0.60 / 0.72 / 0.90 / 1.20 / 1.60 / 2.00 / 3.00 / 4.00 / 5.00 / 6.00 m
  -> INVISIBLE to all 4 cameras at every one
ball at x = 0.71 m (mouth entry), y = 0.00 / 0.10 / 0.20 / 0.30  -> INVISIBLE
ball at x = 0.71 m,               y = 0.40 / 0.50 / 0.60         -> front_left, 949 / 4403 / 6900 px
```

Both halves are already pinned by tests: `tests/test_belief.py:181` (`test_forward_blind_wedge`
— a ball 3 m dead ahead is never seen in 600 ticks) and `tests/test_belief.py:281`
(`test_vertical_fov_blinds_the_robot_up_close`). The latter's docstring quotes ~0.61 m, which
is the symmetric-`fovy` value; the real 29.9° down half-angle makes it 0.695 m.

### 6.5 How long is a piece invisible before contact?

Robot drives along +x; ball at lateral offset `e`. Visible spans in ball-`x`:

| lateral offset `e` | visible x-spans | blind distance to the mouth | at 1 / 1.5 / 2 / 3 m·s⁻¹ |
|---|---|---|---|
| 0.00–0.32 m | **none between 0.71 m and 6 m** | ≥ 5.3 m | the **entire approach** |
| 0.45 m | [0.77, 2.18] | 0.056 m | 56 / 37 / 28 / 19 ms |
| 0.60 m | [0.72, 4.68] | 0.010 m | 10 / 7 / 5 / 3 ms |
| ≥ 0.80 m | [0.71, 6.00] | 0 | — |

`e ≤ 0.32 m` is exactly the set of balls that end up in the mouth. **A ball the robot is
driving straight at is invisible for the whole approach, from 6 m in** — the wedge widens with
proximity at the same rate the ball's azimuth grows, so the ball never crosses out of it.

Best case a swerve can engineer: crab in with the ball near +25°, last sighting at 0.858 m,
then yaw to put the mouth on it. The last **0.148 m to mouth entry / 0.326 m to bumper
contact** is blind regardless: 148/99/74/49 ms and 326/217/163/109 ms at 1/1.5/2/3 m/s. Add
40 ms modelled pipeline latency and up to 33 ms revisit gap: **total dead-reckoning window at
2 m/s ≈ 200–240 ms** (and ≈ 280–320 ms at the estimated real 70–110 ms latency).

### 6.6 Self-occlusion and other occluders

Ray-cast from each real mount to every floor-ball position inside that camera's nominal
frustum (visual groups 0–2), swept over the full turret range and both intake-wrist extremes,
robot at field centre:

| camera | in-frustum cells | occluded by **own** CAD | occluded by field geometry |
|---|---|---|---|
| front_left | 3846 | **0.00%** | 20.2% |
| front_right | 3675 | **0.00%** | 19.5% |
| rear_left | 4060 | **0.00%** | 20.1% |
| rear_right | 3779 | **0.00%** | 21.0% |

Identical at turret 0/90/180° and at wrist `qpos = 0.0` (**deployed** — note the joint
convention is inverted from its name; the wrist geom lands at `x = +0.51 m, z = 0.08 m`,
inside the capture volume) and `−2.22 rad` (stowed, `z = 0.50`).

**There is no superstructure self-occlusion, and that is not good news.** The deployed intake
sits squarely in the forward blind wedge and still occludes nothing, because no camera was
ever looking there. The wedge exists *because* the intake owns the front-centre of the bumper,
which is why the two front plates had to go on the side faces squinting outward.

The ~20% occlusion by **field geometry** (bumps, trench, hub, tower, perimeter) out to 5 m is
a different matter: `belief/sensor.py:354` sets `occ_xy = rob_xy`, so only other robots'
bumper circles occlude and the belief layer gives the policy **x-ray vision through the hub,
tower, outpost and trench walls**. `perception/robot_detect.py:59` already carries a
`StaticBox` type for exactly these. Unmeasured [U]: what fraction of that 20% is at
fuel-relevant ranges and azimuths.

### 6.7 Three mutually inconsistent camera-height conventions

`mount.z` is carpet-relative — `core/model.py:564-568` emits the camera root at `0 0 -box_hz`
and `belief/sensor.py:318` adds `(robot_z − body_hz) = 0`. Verified:
`cam_xpos[front_right].z == 0.4937 == mount.z`. But four call sites disagree:

| source | front_left z | convention |
|---|---|---|
| `render/cameras.reconciled_mounts()` (authoritative, matches MJCF) | 0.4747 | carpet-relative |
| `belief/sensor.default_mounts()` | 0.4747 | carpet-relative — **correct**, it calls `reconciled_mounts()` |
| `belief/sensor.PROPOSED_MOUNTS` / `OPTIMAL4_MOUNTS` | 0.640 | comment: "height above carpet **+ 0.15**" |
| `scripts/belief_diag/layout_ab.py:35-38` | 0.583 **+ 0.15** = 0.733 | +0.15 *and* different plate heights |
| `scripts/belief_diag/azimuth_coverage.py:21-23` | effective 0.3247 | subtracts 0.15 |

`proposed_mounts()`/`optimal4_mounts()` feed straight into `CameraSensorModel`
(`layout_ab.py:76`), which treats `z` as carpet-relative — so **every current-vs-proposed A/B
ran the proposed cameras 0.15 m too high**, at a height `sensor.py`'s own comment says "would
have stared into the stowed intake full time". The headline numbers happen to survive (the
proposal is pitched 10–15° down, so azimuth binds first: 0.579 m first dead-ahead sighting,
96.9% at 1 m, worst gap 6.25° at 1.5 m under *either* convention), but nothing downstream
should be trusted until the convention is unified. **Not fixed here** — `belief/` is a later
pass.

**Worse than that: the aim angles themselves were optimised at the wrong heights.** The
A/B was checked for a *fixed* layout; the *choice* of yaws was not.
`scripts/belief_diag/propose_layout.py:15` and `optimize_4cam.py:18` both
`from azimuth_coverage import covered, gaps` — the module this document brands DO NOT TRUST,
whose `covered()` uses `cam_h = EGO_Z − BODY_HZ = −0.15` (`azimuth_coverage.py:21-23`).
`propose_layout.py:27-32` then passes carpet-relative plate heights
(0.475 / 0.494 / 0.253 / 0.253) with `NEW_Z = 0.475`, so **all five aims were optimised for
cameras at 0.325 / 0.344 / 0.103 / 0.103 m** — and the resulting yaws were stored in
`sensor.PROPOSED_MOUNTS` under the *+0.15* convention (z = 0.64), i.e. **evaluated 0.315 m
above where they were optimised.** Two further slips in the same constant: its own comment
says *"Nothing here exceeds 0.49 m"* while the list contains 0.64 and 0.625; and under the
carpet-relative reading this document adopts, `rear_left` moves **0.253 → 0.625 m**, which is
a **new bracket**, not "the four existing plates re-aimed" as §6.8 and §10.2 describe it.

**Therefore: the 96.9% coverage, the 0.845 `P(detect robot)` and the 0° forward wedge are
PROVISIONAL** until `propose_layout.py` and `optimize_4cam.py` are re-run against (a) a single
carpet-relative convention, (b) the asymmetric per-camera vertical half-angles from §6.1, and
(c) one agreed opponent target height (§6.2), with `PROPOSED_MOUNTS` regenerated from the
result. §10.7 covers this. State explicitly in the purchase case which plates are
**mechanically moved** versus **re-aimed** — on current numbers it is at least one new
bracket, not zero.

### 6.8 Layouts

- **5 cameras at the current 83° lens does not fix it:** 85.3% at 1.5 m, still a 66–118° hole.
- **5 cameras at 98–120° HFOV closes the ring.** `PROPOSED_MOUNTS` (four existing plates
  re-aimed + one new rear-left, Arducam B0610/AR0234, 98°H/70°V, ~$140) → 96.9% at 1 m, 99% at
  4 m, worst gap 6°; forward wedge **0°**; per-frame P(detect robot) at 0.75 m **0.385 → 0.845**.
- **The best possible *four*-camera ring** with plates free to move (`OPTIMAL4_MOUNTS`, joint
  search, same 98° lens) still reaches only **81.6% at 1.5 m**. Four cameras cannot close the
  ring at any aim.

**Wider lenses beat more cameras** is supported. The prior finding *"revisit rate beats FOV
coverage — more cameras measured worse"* is **superseded for the colour-detector regime**: it
was a consequence of one shared depth estimator round-robined across cameras
(`belief/sensor.py:185-190` documents exactly this — the old model serviced one camera per
tick, capping the whole array). With a per-camera detector, count no longer divides the rate
budget. The *other* half of that finding survives and is now better supported: §5.2 shows
**per-target revisit rate is what sets velocity quality**, so a 5th camera is worth buying
because it raises revisit *on targets that were previously invisible*, not because coverage is
an end in itself.

---

## 7. The perception-realism model the simulator needs

### 7.1 The interface: entity lists, not pixels

**Train the policy on `ObservationEncoder`'s vector, downstream of `MultiTargetTracker`. Never
on pixels.** Four reasons, in order of weight:

1. **On the real robot, pixels never reach the policy.** The deployed stack runs detectors on
   the Pis and publishes over Autobahn/protobuf into the EKF and NT. There is no path and no
   bandwidth budget that delivers four 800×600 streams to a policy at 50 Hz.
2. **The visual gap is uncrossable as the hardware stands** (§4.2, §4.3): monochrome sensors
   vs coloured CAD renders, one robot mesh vs five arbitrary opponents, no carpet texture, no
   arena lighting, no rolling shutter, no auto-exposure.
3. **The abstracted boundary is already a verified sim/real seam exactly one type wide.**
   `belief/types.py:3-6`: *"`DetectionBatch` is the only thing crossing the sim/real
   boundary."* `TrackerConfig` is annotated *"PURE — this config and the code it drives run
   unchanged on the real robot."*
4. **Against *rendering*, training cost differs by 20–100× — but rendering is the wrong
   comparison; see §2.3.** Measured today: physics 8.96 ms/tick; `BeliefPipeline.step`
   + `encode` **0.738 ms p50 / 0.993 ms p90** per tick (6 robots, 504 balls, 1300 timed ticks,
   obs dim 266 — 1355 belief-ticks/s); render 14.9 ms/cam and **essentially
   resolution-independent** (14.1 ms at 128×96 vs 15.1 ms at 800×600 — it is draw-call bound,
   so shrinking the image to CNN size does not help). Parallel GL contexts scale sublinearly
   (1→4 contexts = 1.68×), so the ceiling is ~110 renders/s ≈ 27 image-steps/s ≈ 0.55×
   realtime per machine. Per 1 M env-steps in one process: **2.7 h abstracted (9.7 ms/step) vs
   19.1 h with 4 rendered cameras (68.6 ms/step)**, before a CNN's larger sample complexity.
   **Two corrections to that arithmetic.** The 9.7 ms/step is *one* agent's belief; six agents
   is 4.4 ms of belief on an 8.96 ms physics tick, a ~50% tax. And the real alternative is
   `sim2d` at 903 k robot-steps/s, against which the scalar belief pipeline is ~148× too slow
   (§2.3). Entity-lists-not-pixels is still right; **"the shipped `BeliefPipeline` is fast
   enough" is not.**

The counter-argument — that images let the policy recover information the hand-written tracker
throws away — is real but unreachable: it needs a *learned detector on the robot* with a
matched renderer, and `robot_detect.py:27` concludes a learned detector is needed for the
*detector*, not the policy. If that detector is ever built, train it as a separate supervised
module on rendered frames and keep the policy on its output.

### 7.2 Corruption model — functional forms and values

Everything below is implemented in `belief/sensor.py` unless marked **MISSING**. "Provenance"
says what each number rests on.

> **Read row 23 first. It is the principle the other rows are instances of.**
> Every failure in the shipped model is an **independent draw**: `sensor.py:402`
> `keep = rng.random(idx.size) < p_det` is i.i.d. per target per frame; `sensor.py:385`
> `frame_gate_pass_rate` is i.i.d. per frame per camera; `sensor.py:555` `catastrophic_rate`
> is i.i.d. per detection; false positives are resampled every frame (`sensor.py:412-419`);
> `latency_s` is a per-episode constant *identical across all four cameras*
> (`sensor.py:252`). **The only temporally correlated corruption in the whole 596-line file
> is the OU ego error (`sensor.py:268-276`) and the geometric occlusion tests.** A policy
> trained against white noise learns to average it away — which is precisely what it cannot
> do against an 800 ms occlusion.

| # | effect | functional form (as implemented) | value | provenance | verdict |
|---|---|---|---|---|---|
| 1 | **FOV mask** | per-camera frustum from `reconciled_mounts()`; target in-frustum if `\|bearing\| < hfov/2` and `\|elev\| < vfov/2` | table §6.1 | [M] config extrinsics + CAD | **correct except vfov is symmetric** — replace with up 36.2° / down 29.9° per camera (§6.1) |
| 2 | **Rate** | one frame per camera every `1/per_camera_hz`, independent per camera | 30 Hz/cam | [E] from 12.9 ms/frame ⇒ ~78 Hz/cam compute headroom | **the headroom figure measures the wrong thing.** A Pi 5 must run the AprilTag detector **and** the fuel detector **and** (someday) a robot detector on **two** cameras concurrently, and §3's 50–56 AprilTag msg/s is *already-spent* budget. "Plausible on one idle M3 Max core" says nothing about that. **[U] on a Pi 5 under concurrent load** — §10.8 |
| 3 | **Latency** | `t_capture = t − latency_s`; the batch is generated from a history ring at `t_capture`; `snapshot(t_now)` extrapolates forward, so the lag shows as covariance growth, not bias | 0.04 s constant | **asserted, not measured** | make it a per-frame draw, not a per-episode constant: lognormal with median 0.09 s and p90 0.20 s **[E]** until §10.3 measures it. **Coupled to `history_ticks` — see the §8 box; raising latency without raising the ring silently kills the sensor** |
| 4 | **Detection probability** | `p = p_plateau · clip((max_range − r)/(max_range − full_range), 0, 1)` — flat inside 3 m, linear ramp to 0 at 6 m | `p_detect_ball 0.82`, `p_detect_robot 0.90`, `full_range 3.0`, `max_range 6.0` | ball: **provenance not stated, and no defensible post-hoc support either** — the 59.1% recall offered previously is a per-pose mean over **3 poses** with a 0.5 m match radius against 0.15 m balls in piles, rendered through the sim's more generous frustum (§4.2). **[U]**; robot: **unsupported — the real detector localises 0/17** | re-measure `p_detect_ball` against true range with one-to-one association (§10.11); **robot must be re-based (§8)**. Note also that this is the row §7.2 row 23 replaces: a *probability* is the wrong object — what matters is the **burst structure** of misses, not their marginal rate |
| 5 | **Range noise** | `σ_r = depth_absrel · r`, Gaussian, applied along the ray | 0.06 | [M] "7 cm median at 1–2 m" | **under-models the measured detector, but the size of the gap is [E], not [M].** Measured p50 → σ = p50/0.674: 0.104 m @0.75 m, 0.307 @2.25 m, 1.43 @3.75 m, vs the model's 0.045 / 0.135 / 0.225 — nominally "2.3× optimistic inside 3 m and ~6× beyond". **Both multipliers are [E]:** §4.2 shows the buckets are keyed on the *detector's own* reported range (self-confounding: over-ranged detections land in the far bucket carrying their own error), the far bucket is **n = 7**, and the error metric is nearest-true-ball (a lower bound). The **direction** is solid; the magnitude is not. Treat `σ_r = max(0.06 r, r²·σ_px_eff/(h·f))` with `σ_px_eff ≈ 13–22 px` as a **hypothesis to fit**, not a law — re-fit against **true** range with ~2 000 detections (§10.11) |
| 6 | **Bearing noise** | `σ_b = pixel_sigma / focal_px`, range-independent | 1.5 px / 455.3 px = 3.3 mrad | [M] `robot_code.md` §3 for `fx` | keep |
| 7 | **Anisotropic covariance** | reported `R` = ellipse with `var_along = σ_r²`, `var_cross = (r σ_b)²`, rotated to field frame | >10× eigenvalue ratio | [M] pinned by `test_detection_covariance_is_anisotropic_along_the_ray` | **keep — this is the single most important shape.** The Kalman gain must distrust range and trust bearing |
| 8 | **Catastrophic range errors** | with prob. `catastrophic_rate`, `σ_r ×= catastrophic_scale` | 1% at 6× | provenance not stated | keep; randomise (§8) |
| 9 | **Ego pose error, common mode** | exact OU discretisation, `a = exp(−dt/τ)`; error added to the *back-projection* pose, not to visibility | `ego_pos_sigma 0.12 m`, `ego_yaw_sigma 0.035 rad`, `τ = 4 s` | plausible against the EKF's 5.9 cm p50 / 1.8° [M] but **not derived from it** — nothing reads `Global/pose` | **keep common-mode** (per-target noise would let the policy average away error it cannot average away). But **condition it on tag visibility**: real error is a strong function of tags/s, ρ = −0.62 [M]; a stationary OU never teaches "facing the hub buys localisation" |
| 10 | **Ego pose reported to the policy** | — | **exact truth** — `EgoState` is documented as "not routed through the belief layer" (`encode.py:41-43`) and every caller passes ground truth | — | **MISSING and backwards.** Today detections wobble while the ego reads perfectly; on the robot a pose error moves *both together*. Feed `EgoState` the same drifted, delayed pose used for back-projection |
| 11 | **Frame gate / motion blur** | whole frame dropped with prob. `1 − frame_gate_pass_rate` | 0.95 | [M]-ish: the depth report's residual gate over-rejected ~half of accurate frames | crude. **Motion blur is not a function of chassis speed anywhere** — it should be: `p_drop = f(\|v\|, ω)`, since a spinning swerve is where detection actually dies |
| 12 | **False positives** | `Poisson(false_positive_per_frame)` uniform in range `[0.8, max_range]` and bearing across the HFOV, **resampled every frame**, and `sensor.py:419` hardcodes `kind_list.extend([int(TargetKind.BALL)] * n_fp)` | 0.2/frame | provenance not stated | **covers neither robot false positives nor persistent ones.** There is *no robot FP channel at all* — `sensor.py:419` can only emit BALL. And an i.i.d.-per-frame FP is the one thing a tracker kills instantly. The 20.5% figure quoted here previously is **track *splitting* near real opponents** (2.4 tracks per 2 robots, §5.3), a different and far more benign mechanism. Keep this row, randomise wide, and add row 12a |
| 12a | **Persistent (stationary) false positive** — **the only robot-detection failure the shipped detector actually has** | — | **MISSING** | [M] §4.3: the real failure is a *fixed near-field feature* (the ego's own superstructure) that survives emptying the fuel pool; fed to the shipped tracker it yields **one ROBOT track, conf 0.955, pinned 1.145 m dead ahead, reporting the ego's own velocity, for the whole run** | **Add a `stationary_fp` mode to `SensorConfig`:** with per-episode probability **≈ 0.3**, one `kind = ROBOT` detection per camera at a **fixed ego-relative (bearing, range) drawn once per episode** and emitted on every serviced frame. Randomise presence, bearing (uniform over the camera HFOV) and range (`U[0.8, 2.5] m`). Then re-run §5.2 and check encoder slot-0 occupancy. **A policy trained where high-confidence opponent tracks only ever coincide with real opponents will, on the robot, refuse to drive forward.** |
| 13 | **Occlusion by other robots** | hard binary block by bumper circle, `robot_occluder_radius 0.6466 m` | — | geometric | **too hard-edged.** `robot_detect.py` says the real failure is *partial/truncated* detection with inflated range, not a clean miss. Model truncation: with the target partially blocked, emit a detection with inflated `r` and inflated `σ_r` |
| 14 | **Global frame corruption** | frame dropped entirely if >35% of in-frustum balls are blocked (and >6 in frustum) | 0.35 | provenance not stated | keep |
| 15 | **Ball-on-ball pile self-occlusion** | angular-extent cull: a farther ball whose bearing is within `arcsin(0.075/r)` of a nearer one is hidden | — | geometric | keep |
| 16 | **Static field occlusion** | — | **none: `occ_xy = rob_xy`** | — | **MISSING and material.** ~20% of in-frustum floor cells out to 5 m are occluded by field geometry [M] (§6.6). Add hub/tower/outpost/trench/bumps as occluders |
| 17 | **Negative information** | unmatched track inside a serviced frustum gets `p_exist ×= (1 − p_detect)` | — | correct design | **BUG:** `tracker.py:364` applies it to *all* unmatched tracks, but the closure `sensor.py:581-596` is hardcoded to a **ball** — target height 0.075 m, `p_detect_ball`, ball occluder radius. Robot tracks receive negative evidence computed from ball visibility. Plausible contributor to the 20.5% robot ghost rate |
| 18 | **Association errors** | greedy NN, gate 3.5σ, ambiguity radius 0.35 m; identity swap gain 0.35/s inside 1.2 m | — | [M] behaviour §5.3 | keep — measured 41–46% ID swap inside 0.8 m is the correct qualitative model of a scrum |
| 19 | **Track birth/death** | birth on any unmatched detection at `p_exist 0.45`; death on `conf < 0.04` or `age > max_coast` | ball 12 s, robot 3 s | — | **`max_coast_robot_s = 3.0` is unreachable** — confidence prunes at ~1.1 s [M]. Either the constant or the threshold is wrong |
| 20 | **Intake self-knowledge** | `pipeline.notify_intake(mouth_center, 0.35)` suppresses ball tracks at the mouth | — | `pipeline.py:125-131` justifies it as *"Legitimate self-knowledge: the robot's own path occupancy is sensed onboard."* **That claim is false** — `robot_code.md:347`: *"NOT FOUND: beam-break, note/coral/algae possession sensor, indexer sensor, shooter note sensor, or explicit capture detection logic"*, and `policy_interface.md` §1.5 proves it three independent ways over 1420 s of roller-on time | **MISSING in practice (zero callers outside tests) AND specified wrong.** Without it every swallowed ball becomes a permanent phantom under the bumper, and §6.4 guarantees no camera can ever look there to clear it. But wiring it to the **sim capture event** is a sim-only oracle — exactly what §7.3 forbids. **Drive it from the dead-reckoned capture-likelihood estimator `policy_interface.md` §1.5 specifies, and model both error directions:** *false suppression* (a real ball erased) and *missed suppression* (a permanent phantom under the bumper). Both are permanent for the episode. Also correct the `pipeline.py` docstring |
| 21 | **Camera dropout** | — | none | — | **MISSING, and the failure unit is the Pi, not the camera.** §2's topology puts `front_left` + `rear_left` on `agatha-king` and `front_right` + `rear_right` on `tynan` (`backend_recon.md:63-66`), so a host failure, USB bus reset, or the documented autobahn relay deadlock takes out a **correlated pair**. Losing `agatha-king` does not narrow coverage by 25% — the left pair's right image edge *defines* the +3.44° boundary of the forward wedge (§6.3), so **it opens the front hemisphere.** Model at host level: 2 groups of 2, per-episode host death p ≈ 0.05, plus transient multi-second host outages at ~0.02/s |
| 22 | **Slot stability** | robot slots filled by descending confidence | — | [M] slot 0 changes identity every 0.31 s | **MISSING: no `track_id` in `BeliefSnapshot`.** If the policy is recurrent, add IDs and slot by identity. **Neither this document nor `policy_interface.md` states whether the policy is recurrent** — §13 Q5 |
| **23** | **Correlated absence — the principle** | **MISSING.** Today: `sensor.py:402` i.i.d. per target per frame; `sensor.py:385` i.i.d. per frame per camera; `sensor.py:555` i.i.d. per detection | — | [M] the stack's own tails are **queues, not distributions**: §3.3 measures p50 40–65 ms / p90 120–200 ms on the v4l2 stage, a 3–5× tail | **The single most important missing corruption.** With i.i.d. misses at `p_detect = 0.9` over 4 cameras at 30 Hz, P(a 500 ms blackout on an in-frustum target) ≈ `0.1^60` — effectively zero. **So the tracker's coast path (§5.3), which is the entire reason the belief layer exists, is barely exercised during training.** Real perception fails in bursts: a robot behind another for a second, a v4l2 ring stall, an exposure transient across consecutive frames, a Pi dropping. **Fix:** replace the per-target Bernoulli with a **two-state Markov chain per (camera, target)** — visible / blacked-out, mean blackout **0.3–1.0 s**, entry rate randomised per episode; and make `frame_gate_pass_rate` a Markov chain on the **camera**, not an independent coin. §8's proposed fixes stay i.i.d. and do not address this. Size the policy's coast path against **burst absence**, not against `1 − p_detect` |
| **24** | **Latency ≠ timestamp error** | `t_capture = t − latency_s` exactly; `tracker.py:140` `_predict_to(batch.t_capture)` | — | [M] real stamps are wall-clock `time.time()*1000` at **publish** (`backend_recon.md:70,72`); the cscore capture timestamp is **discarded** (`backend_recon.md:53`); three independently-chronyd Pi clocks | **MISSING.** Split `latency_true` from `latency_believed` and randomise the **difference** (`U[−60, +60] ms`, plus a per-camera constant bias). Consequences a Kalman consumer sees: velocity bias ∝ δt, and gate rejections ∝ ω·δt — **the channel fails when the robot is moving fast** (§3.3) |
| **25** | **Per-camera clock offset** | `latency_s` is a single per-episode scalar shared by all cameras (`sensor.py:252`) | — | three Pis, three chrony instances | **MISSING.** Per-camera offset = constant bias (`N(0, 20 ms)`) + slow random walk (τ ≈ 60 s) + occasional NTP step (0.005/s, ±50–500 ms). Different cameras must **disagree** about *now* |
| **26** | **Catastrophic ego jump** | — | **MISSING** | [M] §4.1: VM/host clock skew turns 3.5 cm into **3.7 m with every service green** | Add an episode mode: with p ≈ 0.02/episode the ego estimate jumps by **metres** and stays wrong until a re-latch event (`U[2, 10] s`). No service reports an error. This is a real, observed, silent failure |
| **27** | **Missing vs empty frames** | serviced-but-empty emits `DetectionBatch.empty(...)` + a `FrustumReport` (`sensor.py:430`) | — | [M] `backend_recon.md:333` — the real detector publishes **nothing** on an empty frame; the patched Autobahn client drops publishes silently on a closed transport | **MISSING.** Add a mode where a fraction (`U[0, 1]` per episode) of empty frames are simply **absent** — no batch, no frustum — so negative information disappears and the consumer cannot tell "looked and saw nothing" from "dead". See the §5.1 box |
| **28** | **Velocity quality** | robot slots carry 8 features; velocity has no uncertainty channel | — | [M] `tracker.py:322-326` spawns `vel = [0,0]`, `P[2,2]=P[3,3]=3.0²`; `_confidence_of` (`tracker.py:401-407`) reads **only** the position block, so a newborn reports `conf ≈ 0.4` with a placeholder velocity | **MISSING.** Add a ninth robot feature `1/(1 + trace(P[2:,2:])/σ_v_ref²)`, or a `vel_valid` bit. §5.2 measures the badness (7.0% sign flips, p10 speed ratio 0.49); nothing gives the policy a way to know *when* it is bad |
| **29** | **Illumination / exposure** | — | **MISSING** | [M] `backend_recon.md:37,61`: `exposure_time: 30`, `exposure_dynamic_framerate = 0`, `image_stabilization = 0`, fixed focus — **no adaptation to venue lighting at all**, and `fuel_detect` is a fixed-threshold chroma mask tuned on unlit CAD renders | **MISSING, and it is first-order for the one detector that works.** Add gain, black level, per-episode colour temperature, and a low-light mode that raises the chroma-mask miss rate. Also make tag yield (hence `ego_pos_sigma`) a function of `\|v\|` and `\|ω\|`, not only tags/s — at a pinned exposure **a fast spin costs localisation, and today the sim says spinning is free** |
| **30** | **Grid/slot observability** | `_encode_grid` emits `tanh(Σconf/3)` only (`encode.py:244-254`); `_encode_topk` emits present tracks only, no `valid` (`encode.py:220-242`) | — | [M] §3.2 | **MISSING, and it is the fatal one — see §7.3.** Add a per-cell coverage channel and a per-slot `valid` + `p_detect_now` |

### 7.3 The observation cannot say "I have not looked there" — and that is fatal

This section exists because §6.4/§6.5 and §7.1 were, until now, disconnected. The document
proves three independent ways that the front of the robot is permanently blind, and then
recommends training the policy on an encoder that has **no way to represent that**.

**The mechanism, in code.** `_encode_grid` (`encode.py:244-254`) emits exactly one number per
cell: `tanh(Σ conf / 3)`. `_encode_topk` (`encode.py:220-242`) emits only present tracks, with
no validity bit (§3.2). Therefore:

| world state | grid cell value |
|---|---|
| a cell the robot just swept clean | **0.0** |
| a cell no camera on this robot can *ever* see | **0.0** |

**The front-centre cells are in the second category permanently, on every tick of every
episode.** From §6.4: 0.00% of the intake capture volume is visible under real intrinsics,
under the sim's intrinsics, and at every plate pitch from 0° to 30°. From §6.5: a ball on the
centreline is invisible for the **entire 6 m approach**.

**What the policy actually learns.** In sim, the physics still puts a ball in the mouth and
the intake still eats it. So reward appears from a region the observation reports as
confidently empty. The correlation the network can fit is therefore **not** "belief → reward";
it is "**my own heading and velocity** → reward", which holds in sim only because the scripted
scenario generator put the ball where the driver's-seat prior expects it. On the robot that
learned prior is all that is left, and it is wrong the moment a ball is not where the prior
says. **This is the same leak §7.3 names through `core.sim` convenience features — and it runs
straight through the recommended encoder.**

**Fix: add an observability channel, not more accuracy.** Accuracy cannot help; the
information is not there.

1. **Per grid cell: seconds since any frustum covered this cell**, squashed
   (`tanh(t_uncovered / 3 s)`), saturating at 1.0 for never-covered. The machinery already
   exists and is thrown away: `FrustumReport.p_detect_fn` (`sensor.py:571-596`) computes
   exactly this coverage predicate and is discarded after
   `tracker._apply_negative_information`. Keep a per-cell last-covered timestamp there.
   The grid becomes a **two-channel (belief, coverage) tensor**.
2. **Per top-K ball slot: `p_detect_now`** — the probability the tracker's own frustum model
   assigns to detecting that ball on this tick from the current pose. A coasted track in the
   blind wedge reads `p_detect_now = 0`, which is the signal "this is memory, not sight".
3. **Per top-K ball slot: `valid`, and `age = 1.0` in unfilled slots** (§3.2).

**Until that exists, §7.3's warning list must carry this line** — and it now does:

> *That a zero in `ball_grid` means empty. For the front-centre cells it means
> **unobservable, forever**.*

`policy_interface.md` must state the grid as two-channel, or state in terms the reader cannot
miss that a single-channel grid conflates swept-clean with never-seen. Cost: +136 dims for a
full-resolution coverage channel (266 → 402 with the other §3.2 fixes), or ~+35 for a coarse
6×6 coverage grid if dimension count matters.

### 7.4 What the sim must stop pretending

- That opponent positions/velocities arrive at all. **Nothing detects a robot.** If the policy
  observes opponents, that channel is entirely synthetic and must be randomised to the point
  where the policy is robust to it being absent.
- That fuel detection exists on the current hardware. It needs a colour camera.
- That metric depth is available.
- That `p_detect_robot = 0.90` means anything.
- That the robot can see the piece it is intaking (§6.4). **Any observation built from
  `core.sim` ground truth instead of the belief layer — a `nearest_fuel_relative` convenience
  feature, an "in capture volume" flag, a distance-to-ball shaping term — hands the policy
  exactly the signal the robot will not have. This is the single most likely cause of a policy
  that intakes perfectly in sim and misses on the field.**
- **That a zero in `ball_grid` means empty. For the front-centre cells it means
  *unobservable, forever*** (§7.3). The same leak, through the recommended encoder rather than
  through `core.sim`.
- That an unfilled `balls_topk` slot is distinguishable from a ball at the ego's centre
  detected this instant (§3.2). It is not — on four features out of five it is identical.
- That `pipeline.notify_intake()` is legitimate self-knowledge. **There is no possession
  sensor of any kind** (`robot_code.md:347`); driving it from the sim capture event is a
  sim-only oracle (§7.2 row 20).
- That perception fails independently from tick to tick (§7.2 row 23), or that the tracker
  ever hands the policy a *true* capture timestamp (§7.2 row 24).
- That the score is observable. Drop `MatchObs.own_points`/`opp_points` unless someone confirms
  FMS publishes it. Clock, alliance, game-specific message and derived hub state are legitimate.

---

## 8. What must be randomised, and over what range

`SensorConfig.sample()` (`config.py:52`) already randomises nine parameters per episode. The
existing ranges are sound where they exist; the gaps matter more than the widths.

| parameter | current range | recommended | why |
|---|---|---|---|
| `per_camera_hz` | ×[0.6, 1.4] log-U | **×[0.25, 1.4]** = 7.5–42 Hz/cam | the floor is set by the §10.8 experiment, not by taste. §10.8 names 8 Hz/cam as the risk case; a ×0.4 floor is 12 Hz/cam and **excludes it**. It matters more than the arithmetic suggests: at 8 Hz/cam per-opponent revisit goes from the measured ~320 ms to roughly **1.2 s**, which exceeds the ~1.1 s effective robot track lifetime (§5.3) — **the opponent channel does not degrade, it disappears** |
| `latency_s` | ×[0.7, 1.8] log-U, per episode | ×[1.0, 4.0] log-U **and per-frame jitter** with p90/p50 ≈ 2.5 — **and raise `history_ticks`, see the box below** | measured stage p90/p50 ratios are 3–5× (§3.3); real p50 is probably 2× the modelled 40 ms |
| **`latency_true` − `latency_believed`** | **not modelled** (they are the same number) | `U[−60, +60] ms` per episode + per-camera bias `N(0, 20 ms)` | §7.2 row 24; the real stack stamps at publish and discards the capture timestamp |
| **per-camera clock offset** | **not modelled** | bias `N(0, 20 ms)` + random walk τ ≈ 60 s + NTP step 0.005/s of ±50–500 ms | three Pis, three chrony instances (§7.2 row 25) |
| **burst blackout** (per camera × target) | **not modelled — every miss is i.i.d.** | two-state Markov: mean blackout `U[0.3, 1.0] s`, entry rate `U[0.02, 0.5] /s` per episode | §7.2 row 23. **The highest-value single addition in this table** |
| **camera-level Markov gate** | `frame_gate_pass_rate` i.i.d. per frame | same rate, but as a 2-state chain with mean outage 0.1–0.5 s | §7.2 row 23; a queue stall drops *runs* of frames |
| **stationary false positive** | **not modelled; `sensor.py:419` cannot even emit a ROBOT FP** | per-episode p ≈ 0.3; one ROBOT detection per camera at fixed bearing `U(−hfov/2, +hfov/2)`, range `U[0.8, 2.5] m` | §7.2 row 12a — the measured failure of the shipped detector |
| **catastrophic ego jump** | **not modelled** | p ≈ 0.02/episode, magnitude `U[1, 4] m`, persisting `U[2, 10] s` | §7.2 row 26; observed at 3.7 m with every service green |
| **missing vs empty frames** | always emits an empty batch + frustum | fraction `U[0, 1]` per episode of empty frames emitted as *nothing* | §7.2 row 27; the real detector publishes nothing on an empty frame |
| **illumination** | **not modelled** | gain `×U[0.5, 2.0]`, black level `U[0, 12]`, colour temp `U[2700, 6500] K`, plus a ~15% low-light episode mode that multiplies the chroma-mask miss rate by 2–5× | §7.2 row 29; exposure is **pinned** at 30 with no adaptation |
| **blur coupling** | **not modelled** | `p_drop` and `ego_pos_sigma` both functions of `\|v\|` and `\|ω\|` | §7.2 rows 11, 29. Today the sim says a 7.6 rad/s spin is free of localisation cost |
| `depth_absrel` | ×[0.6, 1.9] log-U | ×[0.8, 3.0] after re-basing the law (§7.2 row 5) | current base is 2.3–6× optimistic against the measured detector |
| `p_detect_ball` | ×U[0.75, 1.1] | ×U[0.4, 1.1] | must cover the **monochrome** case; if the camera swap does not happen the true value is ~0 |
| `p_detect_robot` | ×U[0.85, 1.08] | **U[0.0, 0.9] absolute**, plus a ~20% episode mode with the robot channel entirely absent | Unchanged, and now for a measured reason rather than a broken one. On the 5×AR0234 rig the bumper-band detector's recall against a target with a band sample in some frustum is **27.2% overall** — 79.0% fully visible, 39.5% at 5–30% visible, 4.6% fully occluded, 1.1% beyond 8 m. A flat probability is the wrong object for a spread that wide, and the ~20% absent-channel mode remains the honest floor because the channel does not exist at all on today's mono cameras |
| `frame_gate_pass_rate` | ×U[0.8, 1.7] | keep, and add speed dependence (§7.2 row 11) | |
| `ego_pos_sigma` | ×[0.5, 2.5] log-U | **×[0.5, 4.0] log-U** (6–48 cm) | the old justification — "spans 6 cm (tags) to 30 cm (blind), matching [M]" — is circular: the 33.7 cm upper anchor is **[E]**, a readout of a deliberately-3×-inflated synthetic odometry knob (see the box in §1). Widen until §10.11 measures real blind-traverse drift from a 4765 revlog. **This is the most transfer-critical range in the table and its upper bound is currently a guess** |
| `ego_yaw_sigma` | **not randomised** | ×[0.5, 2.5] log-U | inconsistent with `ego_pos_sigma`, and yaw is what hurts during the blind intake coast: 0.035 rad over 0.86 m = 3 cm lateral |
| `ego_drift_tau` | **not randomised** | ×[0.5, 3.0] → 2–12 s | EKF correlation time depends on tag geometry, which changes constantly |
| `catastrophic_rate` | ×U[0.4, 2.5] | keep | |
| `false_positive_per_frame` | ×[0.3, 2.5] log-U | keep | |
| `max_range` | **not randomised** | ×U[0.7, 1.15] | the 6 m cutoff is a detector tuning choice, not physics |
| **camera extrinsics** | **not randomised** | per camera per episode: yaw ±2°, pitch ±2°, z ±0.01 m, x/y ±0.01 m | mounts are CAD + hand measurement; §6.3 shows the wedge boundary is set by a *single* camera's image edge, so a 2° plate error moves it by 2° |
| **camera intrinsics** | **not randomised** | HFOV ×U[0.95, 1.02] | lens-hood/housing vignetting is not modelled anywhere, so the true FOV may be narrower than the calibration implies [U] |
| **host-level dropout** | **not randomised** | **two groups of two**: `{front_left, rear_left}` on `agatha-king`, `{front_right, rear_right}` on `tynan` (`backend_recon.md:63-66`). Per-episode host death p = 0.05; plus 1–3 s host outages at ~0.02/s. Optional per-camera USB death p = 0.02 on top | the physical failure unit is the **Pi**, not the camera. Losing `agatha-king` does not narrow coverage by 25% — the left pair's right image edge defines the +3.44° boundary of the forward wedge (§6.3), so **it opens the front hemisphere** |
| **field occluders** | n/a | once implemented (§7.2 row 16), randomise occluder inflation ×U[0.9, 1.3] | as-built field ≠ CAD |
| **tag-visibility coupling** | n/a | randomise the coupling strength of ego error to tags/s | the correlation is [M] ρ = −0.62 but the functional form is a modelling choice |

> **Trap: raising `latency_s` without raising `history_ticks` silently disables the entire
> sensor — permanently, with no error and no diagnostic.**
> `sensor.py:252-257`: `t_capture = t − latency_s`; `frame = self._history_at(t_capture)`;
> `if frame is None: return []` — and that `return` kills **every camera due on that tick**,
> not one. The ring is `history_ticks = 24` (`sensor.py:174`, capped at
> `sensor.py:194, 291-292`) = **0.48 s at 50 Hz**. The recommendation above is
> `latency_s × [1.0, 4.0]` log-U **plus** per-frame jitter at p90/p50 ≈ 2.5, i.e.
> `0.04 × 4.0 × 2.5 = 0.40 s` at p90 with a tail **beyond 0.48 s**. Once `t_capture` predates
> the oldest entry the model returns zero detections for the rest of the episode, and a
> training run silently produces episodes where the belief layer is simply **dead** — which
> the policy learns from as though perception had failed for a physical reason.
>
> **Required before touching latency:** raise `history_ticks` to at least
> `ceil(4 × max_latency / dt)` (≥ 100 for a 0.5 s tail at 50 Hz), and **assert at
> construction** that `history_ticks * dt > latency_s`. Better: raise on the condition rather
> than returning `[]`, so the failure is loud.

Two randomisations are worth calling out as *mode* switches rather than continuous ranges,
because they represent decisions that have not been made yet:

- **Fuel channel mode:** colour (as modelled) vs monochrome (`p_detect_ball ≈ 0.1–0.3`, larger
  σ). Until the camera purchase is decided, sample the mode.
- **Robot channel mode:** present-but-bad vs absent. A policy that still functions with the
  opponent channel zeroed is the only version of this that is safe to deploy this season.

---

## 9. What does not exist yet, bluntly

The intended observation space assumes several things that no code in this repo can produce.

1. **"Other robots' positions" has no producer.** `robot_detect.py` is EXPERIMENTAL and
   localises 0 of 17 placements within 0.5 m (§4.3). Every opponent number in §5 comes from
   `belief.sensor` synthesising detections from ground truth, calibrated against a detector
   that does not work. **To fix:** a learned detector (the file's own conclusion), trained on
   real field footage — which does not exist either — or on rendered frames with a domain gap
   the same file argues is too large. Realistically: **this is a season-scale project, and the
   policy should be designed to work without the channel.**
2. **"Other robots' velocities" is worse than that.** Even granting a perfect position
   detector at the modelled rates, the tracker delivers 39% relative velocity error with a
   7.1% sign flip (§5.2), because per-opponent revisit is ~320 ms and velocity error is
   dominated by revisit, not noise. **To fix:** more per-target revisit — the 5-camera 98°
   layout takes P(detect at 0.75 m) from 0.385 to 0.845, which is the only lever that moves
   this. Do not specify a policy that plans against opponent velocity vectors.
3. **Identity and alliance do not exist at any layer** (§5.5). The tracker has a full Bayesian
   closed-set re-ID path; nothing feeds it. **To fix:** either populate `DetectionBatch.ident`
   from something real (bumper colour needs a colour camera; bumper *number* needs OCR at
   range, which nobody has attempted) or delete the `is_ally` bit and the identity machinery
   from the observation and train an alliance-agnostic policy.
4. **Fuel detection does not exist on the fitted cameras** (§4.2). Monochrome sensors, colour
   detector. **To fix:** buy colour cameras (~$140 each, and the same purchase closes the blind
   wedge if they are the 98° B0610s), or evaluate `score_mono_fallback`, which has never been
   run.
5. **No static-occlusion model** (§6.6, §7.2 row 16). The policy currently sees through the hub.
6. **No ego-pose error in the observation** (§7.2 row 10). The policy reads its own position
   perfectly while its detections wobble — the opposite pairing to the real robot.
7. **`BeliefPipeline` is not wired into anything.** There is no environment. `notify_intake`
   is never called. Until this is done there is no interface to specify *against*.
8. **Nothing has been validated on real hardware.** Every number in this document is sim or
   emulated-Pi: no sensor noise, no rolling shutter, no motion blur, no auto-exposure, opaque
   walls instead of polycarbonate, field CAD assumed equal to the as-built field, and detector
   cost measured on an M3 Max core rather than a Pi 5.
9. **No batched belief layer.** `belief/` is scalar and per-agent at 1 355 robot-steps/s
   against `sim2d`'s 903 k (§2.3). Nothing in the repo bridges the two, and the bridge is a
   rewrite of ~1 043 lines including a vectorised association step.
10. **No observability channel in the observation** (§7.3). The permanently-blind front-centre
    is encoded identically to swept-clean carpet, and there is no `valid` bit on ball slots.
11. **No wire budget, and no message-loss model.** Measured detection rates are **539 ball +
    15.6 robot detections/s** (§5.2). All four cameras *also* publish JPEG video on
    `camera/<name>/video` continuously — compression is force-enabled by a bug,
    `do_compression = camera.video_options.do_compression or True`
    (`backend_recon.md:144, 331`) — on the same Autobahn WebSocket mesh that would carry
    detections and pose. §7.1 point 1 asserts "no bandwidth budget delivers four 800×600
    streams to a policy" without noticing that **the real stack already streams four
    compressed feeds all the time**. Nobody has budgeted bytes/s for detections + four JPEG
    feeds against the Pi NIC and the mesh, and the patched Autobahn client **drops publishes
    silently on a closed transport**, so saturation presents as a rate drop with everything
    green. Add a bursty-loss/backpressure randomisation mode, not just camera death.
12. **Nobody has decided where the tracker and the policy RUN, or measured them there.**
    §7.1 point 3 leans on `TrackerConfig` being *"PURE — this config and the code it drives run
    unchanged on the real robot"*, and §10.8 rightly demands detector cost on a Pi 5 — but
    stops at the detector. The 0.738 ms/tick for `BeliefPipeline.step + encode` (220 ball-track
    capacity, 504 balls) is an **M3 Max** number, and the observation must be assembled inside
    a 20 ms tick on whatever board the policy runs on. `policy_interface.md` §6.1 budgets
    "Inference 10–40 ms, Jetson budget, unmeasured" — while §2 of this document establishes
    that **the Jetsons are not in the camera path at all**, and only `jetson1` appears anywhere
    in the team's config (and only as a CUDA tag-detection host that is not a camera host).
    Name the box that runs the tracker, the box that runs the policy, and what crosses Autobahn
    between them. **If nobody has decided, that is the answer and it should be written down.**
13. **Perception noise is not in the recording, so replay does not reproduce the observation.**
    `docs/recording_schema.md` re-simulates from header seed + `Config` + recorded per-tick
    controls (`recording_schema.md:5, 177, 193-195`) and versions the sim's RNG stream
    (`rng_stream_doc_version`). It contains **no belief RNG stream and no observation
    channel** — `grep -n "belief\|observation\|obs" docs/recording_schema.md` returns nothing.
    So a replayed session reproduces the *physics* a policy saw and **not the perception**.
    That decides whether behaviour cloning and replay debugging see the same observations as
    the original run; today they do not. Either seed the belief RNG from the session header
    and version it alongside `rng_stream_doc_version`, or record the observation vector.

---

## 10. Prioritised next steps

Ordered by how much each unblocks, not by effort.

**0. Decide how perception reaches the training substrate, and cost it.** *(blocks
everything below; see §2.3)* `pwrdrive/sim2d/` exists and targets ≥ 200 k robot-steps/s;
`BeliefPipeline` runs at 1 355. Pick one of the three options in §2.3 (pretrain-then-
fine-tune / batched surrogate / full batched rewrite of `belief/`), estimate it, and put it
in the plan. **Doing §1 below without doing this produces a training loop that is ~148×
slower than the one the project already built, and the discovery cost is one aborted PPO
run.** Whatever is chosen, the perception dims must land in `sim2d/obs.py`'s `DIMS` under its
**NaN-not-zero** discipline (`obs.py:3-6`).

**1. Wire `BeliefPipeline` into an environment and make it the observation.** *(unblocks:
everything)* Construct one per episode, feed it `Sim.state()`, and expose `encode(...)` as the
observation. Until this exists there is no training interface and `policy_interface.md` is
specifying a type that nothing produces. Pass `ally_mask` — the roster is known from FMS, so
ally/opponent is legitimate self-knowledge even though *identity* is not. **Three corrections
to the earlier version of this recommendation:**

- **Do NOT call `notify_intake()` from the sim capture event.** `pipeline.py:125-131` calls it
  "legitimate self-knowledge"; it is not — there is no possession sensor anywhere
  (`robot_code.md:347`), and `policy_interface.md` §1.5 proves it three ways over 1420 s of
  roller-on time. Drive it from the **dead-reckoned capture-likelihood estimator** that file
  specifies, and model **both** error directions (a real ball erased; a permanent phantom left
  under the bumper). §6.4 guarantees no camera can ever look at the mouth to correct either.
- **Add the observability channel at the same time** (§7.3). Retrofitting it after a policy is
  trained means retraining.
- **Fix `history_ticks` before randomising latency** (the §8 box).

**2. Decide the camera hardware question.** *(unblocks: the fuel channel, the blind wedge, the
velocity channel)* Five Arducam B0610 (AR0234, colour, 98° H) at ~$140 each ≈ $700 buys, on
measured numbers: fuel detection existing at all; forward blind wedge 64° → **0°** at 0.75 m;
P(detect robot) at 0.75 m 0.385 → 0.845; ring coverage 96.9% at 1 m. No amount of software
recovers any of that on four 83° monochrome cameras. **This one purchase decision determines
what half of the observation space can contain.**

**3. Measure end-to-end pixel→pose latency of Stack A.** *(unblocks: the latency model, §7.2
row 3)* **Experiment:** start the VMs; inject a synthetic step into the rendered scene at a
host timestamp `t0` (e.g. teleport the ego 0.5 m between two exported frames, or strobe a tag
in/out of view); log the host-clock arrival time of the first `pos-extrapolator/robot-position`
message whose pose reflects the step; repeat 200×. Report p50/p90/p99. Guard the run with an
explicit host↔VM clock-skew check before and after (the 3.7 m failure mode). Do it once with
publish-time stamping and once with the `fix/vision-fusion-timing` capture-time stamping to
quantify what that branch buys.

**4. Route ego pose through an error model conditioned on tag visibility *and chassis
motion*.** *(unblocks: transfer of any pose-relative behaviour)* Feed `EgoState` the same
drifted pose used for back-projection, and make the OU sigma a function of (a) the number of
tags in view from the true pose and (b) `|v|`, `|ω|` — exposure is **pinned** at 30 with no
adaptation (§6.1), so a fast spin smears tags out entirely and today the sim says spinning is
free of localisation cost. **Two prerequisites nobody has:** there is **no tag-visibility map
for the 2026 field** anywhere in this analysis, and it is a prerequisite for conditioning on
tag count at all (cheap from the existing MJCF — §13 Q1); and the target distribution is *not*
"already measured" — 5.9 cm p50 is [M] but rendered-tags-only, and **33.7 cm blind is [E]**, a
3×-inflated synthetic odometry knob (see the box in §1). ρ = −0.62 with tags/s is the one solid
anchor. Widen `ego_pos_sigma` accordingly (§8) until §10.11 lands.

**4b. Add correlated failure to the corruption model.** *(unblocks: a coast path that is
actually trained)* §7.2 row 23. Two-state Markov visibility per (camera, target) with mean
blackout 0.3–1.0 s; a Markov camera gate; host-level rather than per-camera dropout;
persistent stationary ROBOT false positives (row 12a, and `sensor.py:419` must be able to
emit a ROBOT FP at all). **This is cheap — a few dozen lines — and it is the difference
between a policy that has seen an 800 ms occlusion and one that has only seen white noise.**
Do it before any long training run, because it changes what the policy learns rather than
how accurate the numbers are.

**5. Fix the modelling defects in `belief/sensor.py` / `tracker.py`.** *(unblocks:
trustworthy numbers)* In order: (a) static field occluders (row 16); (b) asymmetric vertical
FOV (row 1); (c) the ball-hardcoded negative-information closure applied to robot tracks (row
17); (d) the range-error law (row 5); (e) `max_coast_robot_s` vs `prune_confidence` (row 19);
(f) **one documented opponent target height** — `sensor.py:366`'s `rob_z + 0.25 = 0.50 m`
gives opponents zero elevation-driven minimum range, which is the most optimistic of the three
conventions in play (§6.2); (g) `history_ticks` vs `latency_s` (the §8 box). Each is small and
each currently biases a headline number.

**6. Re-base the robot channel to shipped capability, or design it out.** *(unblocks: honest
opponent-aware behaviour)* Set `p_detect_robot` and the range-error to something defensible
(§8), add the "channel absent" episode mode, and check that the policy still scores. If it
does not, the season plan needs either a learned detector or a policy that does not depend on
opponents.

**7. Unify the mount-height convention and re-run the *optimisers*, not just the A/B**
(§6.7). Every layout conclusion in the repo rests on a 0.15 m offset applied inconsistently in
four places — **and `propose_layout.py` / `optimize_4cam.py` both import `covered()` from
`azimuth_coverage.py`, the module this document brands DO NOT TRUST**, so the chosen *aim
angles* were optimised for cameras 0.315 m below where they are evaluated. Re-run both against
(a) a single carpet-relative convention, (b) the asymmetric per-camera half-angles from §6.1,
(c) the agreed opponent target height from item 5f; regenerate `PROPOSED_MOUNTS`; and state
which plates move mechanically versus which are re-aimed (`rear_left` moves 0.253 → 0.625 m,
which is a new bracket). **This gates item 2's purchase case.** Also fix
`PROPOSED_MOUNTS`'s comment, which claims "Nothing here exceeds 0.49 m" while listing 0.64.

**8. Measure detector cost on the actual target compute, under the real concurrent load.**
*(unblocks: `per_camera_hz`)* **Experiment:** on a Pi 5, run the AprilTag detector **and**
`fuel_detect.detect_fuel` on **both** cameras that Pi owns, **simultaneously**, over 500
recorded 800×600 frames; report frames/s per camera per detector and total CPU. A
single-detector-in-isolation number is not the binding constraint: §3's 50–56 AprilTag msg/s
is already-spent budget, and the fuel and (future) robot detectors must share the same two
cores' worth of headroom. The 30 Hz/cam assumption rests on a 12.9 ms M3 Max measurement and
has never been checked on the deployment target. **If the Pi delivers 8 Hz/cam, per-opponent
revisit goes to ~1.2 s against a ~1.1 s track lifetime and the opponent channel disappears
entirely** — which is why §8's `per_camera_hz` floor is now ×0.25 (7.5 Hz), so that case is
inside the training distribution. Extend the same run to `MultiTargetTracker.update/snapshot`
+ `ObservationEncoder.encode` at full track capacity (220 ball + 8 robot) on whichever board
will run them (§9.12).

**9. Add `track_id` to `BeliefSnapshot` and slot robots by identity** (§5.4) — only if the
policy is recurrent. Otherwise state explicitly in `policy_interface.md` that slots are not
persistent and the policy must be memoryless with respect to entity identity.

**10. Model timestamp error, not just latency.** *(unblocks: the failure mode that only
appears at speed)* §7.2 rows 24–26 and §3.3. Split `latency_true` from `latency_believed`;
give each camera an independent clock offset (bias + random walk + occasional NTP step); add
the catastrophic ego-jump mode. **Then port `USING_PERCEPTION.md` §1's clock-skew pre-flight
to the real robots** — it currently exists only for the multipass VMs, and it is the only
written-down defence against the 3.7 m-with-everything-green failure. This is the
`fix/vision-fusion-timing` bug class; the sim cannot currently produce it at all.

**11. Re-measure the detector accuracy numbers properly.** *(unblocks: §7.2 rows 4 and 5,
i.e. `p_detect_ball` and the whole range-noise law — which currently have no defensible
empirical basis; this experiment previously had no owner because §7.2 row 5 pointed at a
"§9.5" that does not exist)* **Experiment, one script under `scripts/perception/`:**

1. Sweep ≥ 50 ego poses over the field (grid + random yaw), not 4 hand-picked ones. Target
   ~2 000 detections against the current 66.
2. **Associate one-to-one**: Hungarian on the image plane, or nearest-true-ball-in-frustum
   with each true ball claimable at most once. Match radius ≤ ball diameter (0.15 m) + the
   measured p50 error — **not** 0.5 m, which in a depot lets one detection "recall" a dozen
   balls.
3. **Bucket on TRUE range**, never on `d.range_m`.
4. Report recall and error per true-range bucket, per camera height, and refit
   `σ_r = max(a·r, r²·σ_px_eff/(h·f))` on that.

Two adjacent measurements to fold into the same session, because they share the harness:

- **Real blind-traverse odometry drift** from a 4765 revlog, to replace the [E] 33.7 cm anchor
  (§1 box, §8 `ego_pos_sigma`). Note the constraint already recorded in project memory: only
  revlogs exist for 2026 and swerve/pose were never persisted — so this may only be obtainable
  as wheel-odometry integration against a known start/end pose, or not at all. **If it is not
  obtainable, say so and keep the widened bound.**
- **Blur-limited ω at `exposure_time = 30`**: bench a camera, spin it, find the yaw rate at
  which tag detection and the chroma mask fail. One afternoon; it sets the coupling in item 4.

**12. Budget the wire.** *(unblocks: knowing whether the detection channel fits at all)*
Bytes/s for 539 ball + 15.6 robot detections/s in protobuf, **plus the four JPEG video feeds
the stack already publishes continuously** (compression force-enabled by a bug,
`backend_recon.md:144, 331`), against the Pi NIC and the Autobahn mesh. Then add a bursty
message-loss / backpressure randomisation mode — the patched client drops publishes silently
on a closed transport, so saturation looks like a rate drop with every service green.

**13. Documentation hygiene.** Mark `docs/depth_calibration_report.md` and
`perception/depth/__init__.py` as ABANDONED at the top; fix `belief/__init__.py:9`,
`belief/pipeline.py:39-41` and `tracker.py`'s `tentative_max_age_s` comment, all of which still
argue from the retired 1.8 Hz depth pipeline against a 30 Hz sensor. Measured with current
defaults: **104.3 frames/s delivered, 99.3% of ticks carry at least one frame** — the exact
opposite of the "six ticks in seven carry no new information" the docstrings claim.

---

## 11. Where the audits disagreed, and what to believe

| claim | competing values | believe | why |
|---|---|---|---|
| forward blind wedge width | ±16° (prior context) / ±22° at 1 m / 15.1° asymptotic, 50° at 1 m | **15.1° asymptotic, −11.3°…+3.9°, widening to 50° at 1 m** | derived from real `K` + Brown–Conrady half-angles, verified against MJCF `cam_xpos`, and cross-checked by segmentation-rendering an actual ball. The ±22° figure came from `azimuth_coverage.py`, which has a 0.15 m camera-height bug; ±16° is the *near-field cone* half-angle, not the wedge |
| azimuth coverage at 0.75/1.0 m | 48.3% / 63.4% vs 25.5% / 42.0% | **25.5% / 42.0%** | same height bug (§6.2, §6.7) |
| offscreen render cost | 28.3 ms/cam vs 13–15 ms/cam | **14.9 ms/cam** | re-measured on a quiet machine just now with `scripts/perception/render_rate.py --ticks 60`; the 28.3 ms run had two other workflows saturating the box |
| "more cameras measured worse" | prior finding vs "5 beats 4" | **superseded for the colour regime, retained as "revisit rate is what matters"** | the old result was one shared depth estimator round-robined across cameras (`sensor.py:185-190`). The underlying insight — velocity quality is set by per-target revisit (§5.2) — is now *better* supported, and it is also the reason the 5th wide camera wins |
| wedge width for robot vs fuel targets | ±32° at 0.75 m (robots) vs 64° full-width (fuel) | **the same arc, quoted as half-width vs full-width — for AZIMUTH ONLY** | 52° vs 50.0° at 1 m, 38° vs 37.9° at 1.5 m, 26° vs 26.1° at 3 m. The wedge is azimuthal; target height barely moves it. **But the two tables use different opponent heights (0.50 m vs 0.35 m) and the elevation constraint does NOT agree** — 0.000 m vs 0.217 m front-pair minimum range, and 0.826 m under the honest z ≈ 0 assumption (§6.2) |
| pipeline latency | 40 ms modelled vs 70–110 ms estimated | **model 40 ms as the *floor*, randomise up to 4×, and measure it (§10.3)** | the 40 ms constant has no measurement behind it; the estimate has no measurement behind it either. Only §10.3 settles it |
| "there is no RL environment" | this document, earlier draft, vs `pwrdrive/sim2d/` | **`sim2d` exists** (`sim2d/envs.py:22 Sim2DVecEnv`, `docs/sim2d.md:3`) | the earlier claim was wrong and is retracted; §2.3 |
| ticks with zero robot tracks | 11.8% (earlier draft) vs 9.3% | **9.3%** | `uv run python scripts/perception/belief_quality.py` → `ticks with >=1 robot track anywhere: 90.7%` |
| 33.7 cm blind-traverse pose error | [M] (earlier draft) vs [E] | **[E]** | it is 3× the default synthetic odometry drift knob, deliberately inflated for a demo (`perception_plan.md:297-298`); the extrapolator error during the blind window *is* the drift model (`perception_plan.md:310`) |
| robot "ghost rate" 20.5% | phantom opponents vs track splitting | **track splitting** | §5.3 measures 2.4 tracks per 2 real robots inside 1.2 m. It is not a phantom-in-empty-space rate and must not be used as one (§7.2 row 12) |
| fuel recall <3 m = 59.1% | headline vs caveat | **treat as an upper bound with n ≈ 3 poses** | the script prints `(per-pose mean over 3 poses)`; the 0.5 m match radius lets one detection recall a whole pile; and it was rendered through the sim's more generous symmetric `fovy` (§4.2) |
| detector cost | 12.9 / 30.6 ms (this doc) vs 10.8 / 25.0 ms (re-run) | **either; machine-load dependent** | the difference is a quieter box, and both are M3 Max numbers that say nothing about a Pi 5 (§10.8) |

### 11.1 Where this document disagrees with `docs/policy_interface.md`

Four numeric conflicts that will otherwise be resolved silently by whoever writes code first.

| # | `policy_interface.md` says | this document measures | believe |
|---|---|---|---|
| a | §2.2 (line 310) justifies the **0.60 s action horizon** with "the belief feeding it is stale (roughly **1.8 Hz** per camera, **`max_coast_robot_s = 3.0`**)" | **1.8 Hz is dead** — a leftover from the abandoned depth pipeline, surviving in `pipeline.py:38-40`, which is where that file got it; §10.13 measures **104.3 frames/s delivered, 99.3% of ticks carrying a frame**. And **`max_coast_robot_s = 3.0` is unreachable** — confidence prunes at ~1.1 s (§5.3) | **Both numbers are wrong.** The 0.60 s horizon may still be right, but its stated justification is not; re-derive it from the steer time constant argument alone, or from the **~1.1 s effective robot track lifetime** and the **~320 ms per-opponent revisit** |
| b | §6.1 keeps `latency_s × [0.7, 1.8]` (28–72 ms) and marks it "already implemented" | §8 here requires `×[1.0, 4.0]` **plus per-frame jitter**, because the measured stage tails are 3–5× (§3.3) — **and raising it requires raising `history_ticks` first** or the sensor silently dies | **this document**, with the `history_ticks` fix as a hard prerequisite |
| c | §6.1 forces the belief snapshot `N ~ U{1,4}` ticks stale (20–80 ms) | robot track **age p50 0.20 s / p90 1.94 s** (10–97 ticks) — an order of magnitude at p90 (§5.2) | **this document.** `U{1,4}` models tick quantisation, not belief staleness; belief staleness is already in the track ages and must not be replaced by a 4-tick uniform |
| d | §1.11 keeps confidence-ordered robot slots "unchanged", with no mention of permutation | **encoder slot 0 refers to a different real opponent every 0.31 s**, and is a ghost or empty 21% of the time (§5.4) | **this document.** Either add `track_id` and slot by identity, or state in `policy_interface.md` that the policy must be memoryless w.r.t. entity identity — which depends on Q5 below |

---

## 12. Reconciliation with `docs/policy_interface.md` — per observation block

`policy_interface.md` (312 dims) is the observation/action spec; this document is the supply
side. Where the two disagree about whether a channel *exists*, this is the arbitration.

| block | `policy_interface.md` rating | what perception can actually supply | required change to that document |
|---|---|---|---|
| **fuel — 196 of 312 dims (63% of the vector)** | **Tier B**, "modest work… engineering and on-robot validation, not research" (§4) | **Tier C.** The detector produces **nothing** on today's hardware: the fitted Arducam B0322/OV2311 are **monochrome** and `fuel_detect` is a chroma mask (`fuel_detect.py:19`). That file never mentions monochrome, OV2311, colour, or a camera swap — zero hits. | Re-rate **fuel = Tier C unconditionally, or Tier B *conditional on the ~$700 colour-camera purchase* (§10.2)**, and say which. 63% of the observation vector currently rests on a purchase decision nobody has made. |
| **fuel top-K (60 dims)** | carried "unchanged" (§1.12) | carries a **structural hole**: nothing in the forward hemisphere is visible closer than **0.858 m**, **0.00%** of the intake capture volume is visible, and the nearest ball is *systematically the invisible one* — which is exactly the slot the top-K block puts first, and exactly what §1.4's intake command must be timed on | Add the blind wedge to §1.12 and §1.4. `grep -i "blind\|wedge"` over that file returns **zero hits** today. |
| **fuel grid (136 dims)** | carried "unchanged" (§1.12) | single-channel; **cannot express "unobservable"** (§7.3) | Spec it as **two-channel (belief, coverage)**, or state the conflation explicitly. |
| **other robots (40 dims)** | carried "unchanged" (§1.11) | **Tier C unconditionally; Tier B-minus *conditional on the 5× AR0234 colour purchase*, and only for POSITION.** A detector now exists and is measured (§4 table, `docs/robot_detection.md` Part III): unconditional P(<0.5 m) **22.9%** over all in-frustum targets, **79.0%** fully visible, **81–84% partially occluded at 1.5–5 m**, track p50 0.369 m. It does **not** exist on the mono OV2311 rig the robot wears today. **Velocity remains Tier C**: p50 1.595 m/s against a 4.4 m/s envelope, and measured *not* to be fixable by filter tuning. `is_ally` is still hardcoded 0, but alliance identity is now available from the detector at **97.1%** and `docs/robot_detection.md` §32.2 specifies how it reaches the tracker. | State that POSITION becomes usable only with the colour cameras, that **velocity may be entirely absent**, and that the policy must still score with the whole robot channel zeroed (§8, robot channel mode). |
| **ego `path_count` (§1.5)** | already correctly specified as an **estimator output, not truth** | agreed, and it is also the correct source for `notify_intake()` — **not** the sim capture event (§7.2 row 20) | Cross-reference: the same estimator must drive belief suppression at the mouth. |
| **`levers` (1 dim)** | "Behaviour levers — 1 dim (unchanged)" (§1.10) | **[U] — no producer, no definition anywhere in the repo** (§3.1) | Define it and name its producer, or delete it. |
| **`intake_down`** | not in the vector | carried in `EgoState` and never encoded (`encode.py:51`) — free, legitimate self-knowledge | Decide whether it belongs in the ego block. |

**The single non-negotiable consequence, for both documents:** *no observation dimension and
no reward term may be a function of `Sim.state()` ball positions near the mouth.* §6.4/§6.5
make that region permanently unobservable; §7.3 explains why a policy trained against it
learns the wrong correlation.

---

## 13. What we still cannot answer

Each names the measurement that would settle it. **These are the honest [U]s, not a wish
list.**

**Q1 — What fraction of a real match is tag-starved, and where?** §10.4 conditions the ego
error model on "number of tags in view from the true pose", and **there is no tag-visibility
map for the 2026 field anywhere in this analysis**. The whole EKF characterisation rests on
**one** 60 s scripted session with **one** 20 s blind traverse, and the blind number is [E]
(§1 box). *Settled by:* a tag-visibility map over a field grid × yaw, computed from the
existing MJCF — cheap, and a **prerequisite for §10.4 being implementable at all**.

**Q2 — Does the 5.9 cm figure apply to the regime the policy will drive in?** All EKF numbers
come from one scripted trajectory with no stationary-vs-moving and no slow-vs-fast breakdown.
Exposure is pinned (§6.1), so fast motion is exactly where it should degrade. *Settled by:*
re-running the acceptance session with a speed/ω-stratified trajectory and bucketing error by
`|v|`, `|ω|`.

**Q3 — Is 42% opponent recall inside 1.5 m a footnote or the headline?** §5.2 shows recall is
worst at collision range, and nothing weights it by **how much of a match is spent there**.
*Settled by:* an occupancy histogram of inter-robot distance over recorded or scripted match
play; one plot from data that already exists.

**Q4 — Is the 5-camera proposal legal and buildable?** It has been checked against azimuth
coverage and nothing else — not against FRC bumper-zone / robot-perimeter rules, not against
the intake's swept volume in CAD, and (per §6.7) not even against a consistent mount height.
*Settled by:* a CAD interference check plus a rules read, **before** the ~$700 is spent.

**Q5 — Is the policy recurrent?** Neither this document nor `policy_interface.md` says.
It decides §10.9 (whether `track_id` and identity-stable slots are needed at all), it decides
whether §5.4's 0.31 s slot permutation is a defect or a non-issue, and it decides whether the
"seconds since covered" channel of §7.3 is redundant with memory. *Settled by:* somebody
deciding. **This is the cheapest open question and the one blocking the most design.**

**Q6 — Where do the tracker and the policy run, and does the observation assemble in 20 ms
there?** §9.12. *Settled by:* the extended §10.8 experiment plus one architecture decision.

**Not reviewed for this document, and deliberately so:** `perception/depth/{anchors,
geometry_anchors,harness,metrics}.py` and `scripts/depth_exp/*` (the path is abandoned, §4.4 —
reading them cannot change a recommendation), `scripts/belief_diag/export_replay.py` +
`viewer.html` (diagnostics, not a supply-side claim), and `docs/ground_truth/teleop_shaping.md`
(reward shaping, owned by `policy_interface.md`). If any conclusion here turns out to rest on
one of them, that is a gap and should be raised.

**Q7 — Is a replayed session's observation the same as the original's?** §9.13 — the belief
RNG is not in the recording. *Settled by:* seeding the belief RNG from the session header and
versioning it alongside `rng_stream_doc_version`, then asserting replay equality in a test.

---

## 14. Test coverage

`uv run pytest <file>` (pytest 9.1.1; `addopts = "-q"` in `pyproject.toml`, so a second `-q`
suppresses the summary):

| suite | result | | suite | result |
|---|---|---|---|---|
| `test_perception_loop.py` | 16 passed | | `test_depth_align.py` | 16 passed |
| `test_cameras.py` | 8 passed | | `test_depth_geometry.py` | 4 passed |
| `test_fuel_detect.py` | 13 passed | | `test_depth_model.py` | 8 passed |
| `test_belief.py` | 31 passed | | `test_depth_truth.py` | 5 passed |
| `test_perception_export.py` | 10 passed | | `test_apriltags.py` | 5 passed |

**116 passed, 0 failed, 0 skipped.** The CAD mesh cache is present
(`assets/build/robot/manifest.json`), so the MuJoCo-render end-to-end tests really ran.

What that green does **not** cover:
- **No test exercises Stack A against the live VMs.** `test_perception_loop.py` tests proto
  round-trips, the bridge wire protocol against a *fake* receiver, dead-endpoint survival and
  physics determinism. The three VMs are Stopped and no test needs them.
- **No test asserts a rate or a latency.** `test_belief.py` asserts sensor cadence against its
  own config, not against any measured pipeline.
- **`robot_detect.py` has no test file** — consistent with it being known-broken, but the
  1.17 m docstring figure has no guard.
- The depth suites test the maths and that the ONNX session loads, not end-to-end accuracy.
- **No test guards the `history_ticks` × `latency_s` invariant** (the §8 box). A latency
  randomisation that exceeds the ring silently returns zero detections forever and every test
  still passes. Add `assert history_ticks * dt > latency_s` at construction and a test for it.
- **No test asserts absence semantics.** Nothing pins that an unfilled `balls_topk` slot is
  distinguishable from a real detection, or that a never-observed grid cell differs from an
  observed-empty one (§3.2, §7.3) — because today neither is true.
- **No test asserts replay determinism of the *observation*** (§9.13); `recording_schema.md`
  covers physics re-simulation only.

---

## Reproducing

```sh
uv run pytest tests/test_perception_loop.py tests/test_cameras.py tests/test_fuel_detect.py \
              tests/test_belief.py tests/test_perception_export.py tests/test_depth_align.py \
              tests/test_depth_geometry.py tests/test_depth_model.py tests/test_depth_truth.py \
              tests/test_apriltags.py                       # 116 passed

uv run python scripts/perception/measure_detectors.py       # §4: fuel + robot detector accuracy
uv run python scripts/perception/belief_quality.py          # §5: range buckets, velocity, coast, ID
uv run python scripts/perception/robot_visibility_map.py    # §6.2: P(detect robot) vs range/layout
uv run python scripts/perception/coverage_geometry.py       # §6: frusta, blind arcs, intake timeline
uv run python scripts/perception/render_rate.py --ticks 60  # §7.1: physics + 4 camera renders
uv run python scripts/perception/belief_rate.py             # §7.1: abstracted path cost
PYTHONPATH=. uv run python scripts/perception/self_occlusion.py  # §6.6: ray-cast vs own CAD
uv run python scripts/belief_diag/jitter_report.py          # §5.2: what the policy would observe
uv run python scripts/belief_diag/azimuth_coverage.py       # DO NOT TRUST — see §6.2 caveat
uv run python scripts/belief_diag/propose_layout.py         # DO NOT TRUST — imports the above (§6.7)
uv run python scripts/belief_diag/optimize_4cam.py          # DO NOT TRUST — imports the above (§6.7)
multipass list                                              # Stack A fleet state
```

Two one-off probes quoted above, kept as scratch rather than committed scripts:

```python
# §4.3 persistent-ghost probe: one ROBOT detection pinned 1.2 m dead ahead at 10 Hz for 30 s
# against an ego moving at 1.5 m/s, fed straight to a default MultiTargetTracker.
# -> 1 robot track, conf 0.955, offset [1.145, -0.030] from ego, vel [1.434, -0.019].

# §3.2 absence-semantics probe: ObservationEncoder.encode with an all-empty BeliefSnapshot.
# -> ego 8 nonzero 3 | match 21 nonzero 5 | levers 1 nonzero 0
#    robots 40 nonzero 0 | balls_topk 60 nonzero 0 | ball_grid 136 nonzero 0
```
