# Policy interface — observation and action space

Status: specification, ready to implement. Nothing here has been written into
`pwrdrive/core/` or `pwrdrive/config/` (owned by a concurrent workflow). The natural home
for the implementation is `pwrdrive/sim2d/obs.py`, which `docs/sim2d.md` §8 already
reserves for "shared `ObsSpec`; `DIMS_3D_ONLY` -> NaN in 2D", plus an extension of the
existing `pwrdrive/belief/encode.py`.

The governing rule for every decision below:

> **A dimension may enter the observation only if the real robot can produce it to within
> the accuracy the sim produces it.** Everything else is a trapdoor: the policy learns to
> lean on it in sim and finds nothing there on the field.

Three blocks in the current encoder fail that test today and are called out in §5.

**A corollary that this document previously failed to apply to itself:** "the code computes
it" is not evidence that the robot *logs* it, and "it is logged" is not evidence that the
channel is *alive*. The record-count audit that correctly killed
`PowerDistribution/TotalCurrent` (1 record) must be applied to every claimed source. Doing
that found four more dead or absent sources, corrected below: `Global/Position/IsValid`
(1 record, §1.1), score/points (**no topic of any kind**, §1.9), the second hub one-hot
(§1.9), and every mechanism current channel except the climber's
(`docs/collection_protocol_v2.md` §0.2b).

---

## 0. What already exists

| Piece | Where | State |
|---|---|---|
| Observation encoder (266 dims) | `pwrdrive/belief/encode.py` | working; extended here to **307** (§1.13) |
| Belief tracker + camera sensor model | `pwrdrive/belief/{tracker,sensor,pipeline}.py` | working |
| Per-module swerve dynamics (azimuth, wheel speed, slip, azimuth error) | `pwrdrive/sim2d/dynamics.py` | working, **not yet consumed by the 3D sim** |
| Wrist dynamics model | `scripts/mechanism/wrist_model.py` | fitted and validated against 10 transits; **`pwrdrive/sim2d/params.py` `IntakeParams` carries a different, coarser parameterisation and must be reseeded from it** |
| Domain randomiser incl. battery | `pwrdrive/sim2d/params.py` `DomainRandomizer` | working; **no yaw-gain field**, see §6.3 |
| Sim control input | `pwrdrive/core/sim.py:136` `Controls` | field-relative `(N,3)` + 3 bools |
| Robot drivetrain entry point | `SwerveSubsystem.drive(ChassisSpeeds, DriveType)` | `SwerveSubsystem.java:170` |

### 0.1 Which simulator trains the policy — **blocking prerequisite**

This document previously did not say, and the omission is load-bearing: §1.2's 16 module
dims and §2.5's entire "let the projection pass unachievable trajectories, the module
dynamics decide" argument both rest on `sim2d/dynamics.py`, and
`grep -rn "ModuleBank\|azimuth_error\|sim2d" pwrdrive/core/` returns **nothing**. If training
runs against the MuJoCo 3D sim, `module_azimuth` and `module_cos_error` — the block §4 calls
the single most important addition — have **no sim source at all**, and §2.5's safety
argument is vacuous.

**Decision for v1: the policy trains in `sim2d` only; the 3D sim is evaluation-only.** That
is the choice the one-week budget supports. It makes three things mandatory before any of
§1.2 is fed:

- **Add `cos_error` to `pwrdrive/sim2d/obs.py` `DIMS`.** The existing 2D observation is 22
  dims (`pos_x, pos_y, yaw_cos, yaw_sin, vel_body_{x,y}, omega, az0-3, ws0-3, wrist,
  tip_margin, contact, body_z, pitch, roll, tipped`) and has no cos-error channel, so it does
  not supply §1.2 either.
- **Fix the contradiction in `pwrdrive/sim2d/envs.py`'s docstring**, which says the action is
  "field-relative (vx, vy, omega)". §2 mandates the body frame. One of the two is wrong;
  §2.2's argument says it is the docstring.
- If the 3D sim is later wanted for training, `ModuleBank` must be wired into
  `pwrdrive/core/` first. Until then, do not claim §1.2 is available there.

Current encoder layout, reproduced with
`uv run python -c "from pwrdrive.belief.encode import ObservationEncoder; e=ObservationEncoder(16.54,8.069); print(e.layout, e.size)"`:

```
[('ego', 8), ('match', 21), ('levers', 1), ('robots', 40), ('balls_topk', 60), ('ball_grid', 136)]  ->  266
```

---

## 1. Observation vector

Total **307 float32** (§1.13). Everything is either bounded to roughly unit scale or a flag in
{0,1}. Angles are always `cos`/`sin` pairs.

**Frames — stated precisely, because the blanket claim in the previous draft was false for
44% of the vector.** Entity positions are ego-**translated** in canonical field axes and are
*not* rotated into the body frame (`_encode_robots` and `_encode_topk` compute
`rel = pos - ego_xy` and stop there). The 136-dim occupancy grid takes no `ego_xy` at all and
is **field-absolute**. Only `ego_vel`, `module_azimuth`, `turret_azimuth` and the action are
body-frame. That mix is deliberate — a grid in body axes would have to be re-rasterised every
tick — but it means the policy must rotate 100 entity dims by a heading it also has to
estimate, which is exactly the operation §2.2 argues is worth avoiding on the action side. If
that trade is ever revisited, revisit it here, not silently.

**Alliance canonicalisation** mirrors the field for a red ego so the policy only ever learns
one side. The mirror is a **reflection**, and a reflection is not "negate x" for every
quantity — the full per-block rule is tabulated in §5.2 and it applies to the **action** as
well as the observation. Getting this wrong is invisible until the first red-alliance match.

Blocks are listed in packing order. "Cost" is defined in §4: **A** = available today,
**B** = needs modest work, **C** = does not exist.

### 1.1 Ego proprioception — 10 dims

| # | Field | Dim | Units / normalisation | Real source | Sim source | Cost |
|---|---|---|---|---|---|---|
| 1 | `ego_xy` | 2 | `x/L`, `y/W`, L=16.54 W=8.069 | `GlobalPosition.Get()` (`GlobalPosition.java:89`), Autobahn `RobotPosition` proto | `State.robot_pose[:, :2]` **corrupted**, see §5.1 | A |
| 2 | `ego_yaw` | 2 | `cos`, `sin` | same, `Pose2d.getRotation()` | same | A |
| 3 | `ego_vel_body` | 3 | `vx/4`, `vy/4` (m/s), `omega/7.6045` (rad/s) | `GlobalPosition.Velocity(GMFrame.kRobotRelative)` (`GlobalPosition.java:114-122`) | `State.robot_vel` rotated by the **believed** yaw | A |
| 4 | `ego_pose_quality` | 3 | `is_valid` flag; `tanh(sqrt(tr(P))/0.3)`; `tanh(age_s/0.5)` | `Global/Position/IsValid`, `getPositionCovariance()`, `getLastUpdateTimeMs()` (`GlobalPosition.java:36,97,93`) | synthesised by the pose-error model, §6.2 | **B** |

Velocity is in the **body** frame, not the field frame. The field-frame variant forces the
network to relearn a rotation it already has the ingredients for, and body frame is what
the action is expressed in (§2), so the two match. **Note this changes the mirror rule for
these three dims** — see §5.2.

`ego_pose_quality` is not optional, but it is **Tier B, not Tier A, and this document
previously graded it wrong.** `Global/Position/IsValid` has **exactly one record** in both
August logs (t = 0.7 s) — the identical dead-channel signature that condemned
`PowerDistribution/TotalCurrent`. `MatchStatus/robotPoseValid` and `Autobahn/Connected` are
also single-record. `getPositionCovariance()` and `getLastUpdateTimeMs()` are never shown to
be logged at all. The governing rule at the top of this document is violated by the block it
argues hardest for.

The fix is in `docs/collection_protocol_v2.md` §0.2d: log all three at 50 Hz in the same
deploy as `kLogMotorTelemetry`, zero robot time, and gate **G-10** requires > 1 record and
observed change on each. Until G-10 passes, this block is Tier B.

The *argument* for the block still stands. `GlobalPosition` is not WPILib odometry — it is a
pose pushed over Autobahn from an off-board localiser, with a 1000 ms validity timeout and an
automatic *resubscribe* path that fires whenever the update rate drops below 10 Hz
(`GlobalPosition.java:37,184-206`). A policy that cannot see its own localisation going stale
will keep driving on a frozen pose. But see §6.2: the measured feed is far healthier than
this section previously implied, and the failure mode that *is* measured is **jumps**, not
dropouts.

### 1.2 Swerve module state — 16 dims

| # | Field | Dim | Units / normalisation | Real source | Sim source | Cost |
|---|---|---|---|---|---|---|
| 5 | `module_azimuth` | 8 | `cos`, `sin` per module, body frame, CCW+, 0 = body +x | `Wheels/{7,9,11,13}/currentAngle` (deg), `WheelMoverTalonFX.java:235` | `ModuleBankState.azimuth` | A |
| 6 | `module_wheel_speed` | 4 | signed m/s / 5.66 (module free speed) | `Wheels/*/currentSpeed`, `WheelMoverTalonFX.java:236` | `ModuleBankState.wheel_speed` | A |
| 7 | `module_cos_error` | 4 | `cos(wrap(requested - actual))` in [-1, 1] | `requestedAngle - currentAngle`, both logged (`WheelMoverTalonFX.java:233,235`) | `cos(ModuleBankOutput.azimuth_error)` | A |

This is the block that makes the system fully observed, and it is the cheapest 16 dims in
the vector — all six channels are **already being logged today** on the real robot.

Justification, from the established identification: delivered tractive force scales as
`cos(azimuth error)` (measured 0.999 at 0-5 deg, 0.707 at 30-60 deg, 0.259 at 60-90 deg),
the steer loop is first-order with `tau = 0.25 s` and a 20 ms transport delay, and angle
optimisation caps a reversal at 90 deg. So after a hard direction change the chassis
*cannot* accelerate for 0.34-1.45 s, and nothing in the pose/velocity signal says why.
Without module state the policy must infer wheel orientation from velocity history — an
inference that works in a clean sim and breaks on hardware the moment a module is
disturbed, mis-zeroed, or slipping.

Encoding note: `module_cos_error` is fed rather than the raw error because it *is* the
physical quantity (the force-scaling factor), and because it is naturally in [-1, 1] and
sign-symmetric — the policy does not need to know which way the module is rotating to
know how much force it is losing.

`ModuleBankOutput.slip` is deliberately **excluded**. It is available in sim and there is
no way to produce it on the robot: no drivetrain stator current, supply current, motor
voltage or IMU acceleration is logged anywhere (`WheelMoverTalonFX.java:224-241` logs six
kinematic channels and nothing else; `PowerDistribution/TotalCurrent` has exactly one
record). Adding it would be the single most seductive trapdoor in the vector. It becomes
admissible only after the G1 logging change lands, and even then only if the on-robot slip
estimator is written first and its false-positive rate measured.

### 1.3 Electrical — 2 dims

| # | Field | Dim | Units / normalisation | Real source | Sim source | Cost |
|---|---|---|---|---|---|---|
| 8 | `battery` | 2 | `(V - 7.0)/6.0` clipped to [0,1]; `browned_out` flag | `SystemStats/BatteryVoltage`, `SystemStats/BrownedOut` | derived from the `battery` DR scalar + a sag model, §6.5 | A / B |

The robot browned out **39 times** in the 349 s log `2026-08-08_17-17-19`, reaching 6.79 V,
and sat below 12.0 V for 99.7% of samples. Available torque is not a constant. A policy
that has never seen the pack sag will plan accelerations it cannot execute at the end of a
match, which is exactly when it matters.

Real side is free (both channels already logged). Sim side is **B**: `DomainRandomizer`
already draws `battery ∈ [0.85, 1.0]` and scales `accel_a0` and `drive_gain` by it
(`params.py:70,85-89`), but it is a hidden parameter, not an observation. It needs to be
surfaced as a voltage and given a load-dependent sag term so the observed value moves
during a hard acceleration rather than sitting constant for the episode.

### 1.4 Intake — 5 dims

| # | Field | Dim | Units / normalisation | Real source | Sim source | Cost |
|---|---|---|---|---|---|---|
| 9 | `wrist_u` | 1 | unwrapped rotations / **0.353** | `IntakeSubsystem/WristPosition`, unwrap `u = v-1 if v>0.5 else v` | wrist model state | A |
| 10 | `wrist_rate` | 1 | rot/s / **0.80** | finite-difference of the above | same | A |
| 11 | `wrist_at_setpoint` | 1 | flag | `IntakeSubsystem.wristAtSetpoint()` (`IntakeSubsystem.java:102`, 5 deg tolerance) | same predicate | A |
| 12 | `wrist_trench_safe` | 1 | flag, `u <= 0.175` | derived | derived | A |
| 13 | `t_up_now` | 1 | `T_up(u)` / 1.5 s, from the wrist model | derived | same | A |

**Five dims, not seven — and three normalisation corrections.**

- **Dropped: `intake_cmd`.** It was three dims of "the policy's last emitted intake action",
  which is bit-for-bit the same quantity as `prev_intake` (§1.8). One of the two is pure
  duplication.
- **`wrist_u` normalises by 0.353** (the rig hard stop), not 0.338. The state range is
  `[0, 0.353]` (`wrist_u_hard_stop` in `intake_damage_and_trench.md` §7), so dividing by
  0.338 lets the observation exceed 1.0 at the hard stop while §1 claims everything is
  bounded to unit scale. Related: **DEPLOY should be pinned to the measured resting position
  `u = 0.005`, not 0.000** — the arm rests at the hard stop, so any `u == 0` test never fires.
- **`wrist_rate` normalises by 0.80 rot/s, not 0.845.** Not a large change, and it is worth
  saying why it is not larger. 0.845 is `w_down_cap`, an *internal saturation limit of the
  rate loop*: routine moves live far below it — the fastest measured segment rates are
  `(0.100 − 0.005)/0.48 = 0.198 rot/s` low and `(0.338 − 0.100)/0.66 = 0.361 rot/s` high, so a
  0.845 normaliser would leave the dimension inside roughly `[−0.43, +0.43]` for everything a
  policy does deliberately. But the **FORCED-LOWER supervisor commands TOP→BOTTOM** (§2.3),
  and that full fall is measured at a peak of **−0.793 rot/s**. Normalising by 0.40 — which an
  earlier reading of this dimension suggested — would put the one case that matters most at
  −1.98, off scale. 0.80 keeps the forced fall just inside unit scale and still uses roughly
  half the range on routine moves, which is the correct trade when the tail is the safety
  event.
- **Added: `t_up_now`.** `T_up` is **not a constant** — it is 0.30 s from MIDDLE = 0.15 and
  0.73 s from MIDDLE = 0.10 (`intake_damage_and_trench.md` §1.3b), and §6.4 deliberately
  randomises MIDDLE over `{0.100, 0.150}`. A policy handed a scalar `T_up` is handed a number
  that is wrong by 2.4× in half its training episodes. Compute it from the same wrist model
  the sim integrates and the robot will run.

One-hot command **plus** continuous position, exactly as argued in the brief. A bare
integer implies an ordering and a metric between three poses that have neither. And the
pair is genuinely necessary rather than redundant: the measured full transits are 0.71 s
(MID->BOTTOM), 0.98 s (TOP->MID), 1.07 s (BOTTOM->MID) and 2.13 s (MID->TOP), i.e. **35 to
107 control ticks at 50 Hz** during which the mechanism is in neither the old state nor
the new one, and the commanded one-hot alone is a lie for the whole of it.

`wrist_trench_safe` uses `u_safe = 0.175 rot`, derived in `docs/intake_damage_and_trench.md`
by sweeping all 474 033 `index_wrist.obj` vertices through the rig joint against the
0.5652 m trench ceiling. Note that interference is **non-monotonic**: the worst pose of the
sweep is `u = 0.282` at 0.614 m, which is 20 mm worse than the fully-retracted `u = 0.338`
at 0.594 m. An aborted raise is more dangerous than a completed one, which is precisely why
this must be a threshold flag on the continuous position and not a function of the command.

### 1.5 Flow-through path — 4 dims

| # | Field | Dim | Units / normalisation | Real source | Sim source | Cost |
|---|---|---|---|---|---|---|
| 14 | `path_count_est` | 1 | estimate / capacity | **dead reckoning only** — see below | corrupted `State.robot_hopper` | **C** |
| 15 | `path_count_sigma` | 1 | `tanh(sigma / 1.0)` | estimator's own variance | same | C |
| 16 | `feed_dry` | 1 | `tanh(s / 2.0)` | wrist encoder × own roller command × flywheel dip | `State.robot_feed_dry · TICK_DT` | **A** |
| 17 | `shot_exit` | 1 | bool | flywheel velocity dip | `State.robot_shot_exit` | **A** |

**This is the most likely single cause of a transfer failure in the whole vector, and it
must not be fed as ground truth.** The intake-dynamics analysis tested for a per-ball
signature three independent ways over 1420 s of roller-on time and got three negatives: a
rolling-median detrend gives 1767 excursions with a smooth unimodal amplitude distribution
and no separable population; roller-vs-index cross-correlation over +/-1 s has no peak; and
roller current with the index feeding (18.2 A) versus idle (20.8 A) does not discriminate.
There is no ball sensor, no roller encoder, and no limit switch anywhere in the flow-through
path. **The real robot does not know how many balls it is holding.**

The sim knows exactly (`State.robot_hopper`, `IntakeSystem.path_occupancy`). If that is
handed over unmodified, the policy will learn a clean "drive to the hub when I have three"
rule and the robot will execute it on noise.

Specification: the observation carries an **estimator output, not the truth**. The
estimator is a counter that increments on a capture-likelihood model driven by
(intake deployed) × (dwell time over fuel) and decrements on each fire command.

**The estimator consumes the belief snapshot on both sides — post-sensor-model,
post-tracker — never `State.robot_hopper` and never `IntakeSystem.path_occupancy`.** The
previous wording said "sim must run the same estimator against sim ground truth", which
reintroduces the exact trapdoor this section exists to close: "dwell time over fuel" can only
come from `perception.fuel_detect` on the robot, so if sim drives the same estimator from
ground-truth ball positions, the two have completely different error distributions and
"identical estimator" buys nothing. Same code, same *inputs*.

`path_count_sigma` is the estimator's own dispersion and grows with time since the last
known-empty state.

**Default for v1: drop dims 14–15 and feed only `feed_dry` + `shot_exit`.** Given one week,
the estimator is opt-in, not baseline. A policy with no count beats a policy with a fictional
one, and it also beats a policy with a count whose sim and real error distributions were
never shown to match.

`shot_exit` and `feed_dry` are **grade A** because they are not estimates of anything. A ball
leaving the turret dips the flywheel, and the flywheel *is* logged
(`ShooterSubsystem.periodic` logs velocity/position/appliedOutput); dips are what the 395
inter-shot gaps in `docs/mechanism_parameters.md` §3 were segmented from. `feed_dry` is then
just an integrator over that dip train, gated on the wrist absolute encoder and the roller
command the robot issued itself. Nothing about ball *count* is being inferred.

That pair is also the whole jam channel, and it is enough. A jam in the sim clears only when
a newly intaked ball is driven up against it, or on Unclog (`pwrdrive/core/intake.py`), so a
policy has to learn a recovery behaviour, and `feed_dry` climbing past any plausible feed gap
is the observation that has to trigger it. `State.robot_path_jammed` is the sim's ground
truth for it and belongs in the same PRIVILEGED bucket as `robot_hopper`: reward shaping and
an asymmetric critic, never the actor.

### 1.6 Shooter and turret — 6 dims

| # | Field | Dim | Units / normalisation | Real source | Sim source | Cost |
|---|---|---|---|---|---|---|
| 17 | `flywheel_speed` | 1 | RPM / 3000 | `Shooter/VelocityRPM` | shooting model | A |
| 18 | `is_spun_up` | 1 | flag | `Shooter/IsSpunUp` (`ShooterSubsystem.java:200`) | derived | A |
| 19 | `turret_azimuth` | 2 | `cos`, `sin`, robot-relative | `Turret/PositionRot` (`TurretSubsystem.java:142`) | turret model | A |
| 20 | `aim_gate_open` | 1 | flag, `|wrapped err| <= 4.584 deg` | derived from `Turret/DesiredWrappedOutputRot` | derived | A |
| 21 | `can_fire` | 1 | `is_spun_up AND aim_gate_open AND path_count_est > 0` | derived | derived | A |

The brief says the policy probably should not see raw sensor data, and shooting is not in
the action space (§2.4). I am including this block anyway, and the reason is a hard measured
coupling between the **drive** action and scoring:

> Turret tracking lag is 1.66 deg per rad/s of chassis yaw. The firing gate is 4.584 deg
> (`ContinuousShooter.java:118`: `getAimTimeLeftMs() <= kTurretOffByMs = 20 ms`, and
> `20 ms x 0.63662 rot/s = 0.012732 rot`). So the gate closes at about **2.8 rad/s of
> chassis yaw**. Measured model-free: P(gate open) is 0.93 at 0-0.5 rad/s, 0.27-0.29 at
> 3.1-5.2 rad/s, and **0.08 at 7.3-9.1 rad/s** — at the chassis's own peak yaw of
> 8.87 rad/s the robot can fire on 8% of loops.

The policy's yaw command therefore directly gates scoring. If it cannot observe the gate it
cannot learn the tradeoff, and it will spin while trying to shoot. Six dims is a cheap price
and every one is already logged.

### 1.7 Field-geometry hazard — 8 dims

| # | Field | Dim | Units / normalisation | Real source | Sim source | Cost |
|---|---|---|---|---|---|---|
| 22 | `trench_slab` | 4 | for each of the **two binding slabs**: `tanh(d_k / 4.0)` and `v_k / 4.41` | pose + field TOML | same | A |
| 23 | `trench_ttc` | 1 | `tanh(min_k(d_k / max(v_k, 0.1)) / 2.0)` | derived | same | A |
| 24 | `in_trench` | 1 | flag | derived | same | A |
| 25 | `retract_masked` | 1 | flag = the §2.3 shield's output | derived | same | A |
| 26 | `pose_ok` | 1 | flag = the pose-quality gate of §2.3 | derived | same | B |

**Per-slab, not one scalar — this replaces `trench_dist`.** The shield's condition is
`∃k` over four slabs (`docs/intake_damage_and_trench.md` §4.2). A policy handed only
`min_k d_k` cannot anticipate its own mask, because the binding slab can change while
`min_k d_k` barely moves. Two slabs (the two with the smallest `d_k − R_k`) is enough: no
position on the field is close to three at once.

`d_k` is the **bumper-inflated** AABB distance to slab `k`'s footprint and `v_k` is the
**closing speed toward slab k**, both exactly as §4.2 of the trench document defines them —
not "distance to the nearest trench mouth along the velocity direction", which is what the
previous version of this table said and which is undefined at rest.

`pose_ok` is here because the mask depends on it: §2.3 additionally masks RETRACT whenever
the localiser is stale, uncertain, or has just jumped. A mask input the policy cannot see
produces a value function fitted against an action set it does not know about.

All of these are pure functions of the (already-observed, already-corrupted) pose and static
field geometry, so a sufficiently large network could derive them. They are in anyway for two
reasons. First, sample efficiency: with roughly one week of wall-clock, spending capacity on
rediscovering `assets/field/rebuilt_2026.toml` is waste. Second, and non-negotiably,
`retract_masked` is the action mask itself.

**All of these consume the corrupted pose estimate of §5.1, in sim exactly as on the robot —
never `State.robot_pose`.** This is the single most important sentence in the section. A sim
that evaluates the hazard dims and the mask on ground truth trains a policy that has learned
the shield is infallible, and deploys it onto a robot whose localiser steps by up to 1.16 m
(§6.2).

### 1.8 Previous action — 6 dims

| # | Field | Dim | Units / normalisation | Real source | Sim source | Cost |
|---|---|---|---|---|---|---|
| 26 | `prev_twist` | 3 | last **executed** `(vx, vy, omega)`, same normalisation as the action | policy memory + the trajectory sampler | same | A |
| 27 | `prev_intake` | 3 | one-hot | policy memory | same | A |

Required because of latency: by the time an action is applied, the command in flight is not
the one the policy last chose. `prev_twist` is also the anchor knot of the trajectory
(§2.2), so the policy must see it to emit a continuous plan.

### 1.9 Match state — 15 dims (**was 21; the previous "unchanged" was wrong**)

The existing `match` block of `encode.py:157-168` is clock (1), score differential (1),
match-state one-hot (4), shift one-hot (5), own hub status one-hot (5), opponent hub status
one-hot (5) = 21. The previous version of this document asserted that
`MatchStatusCalculator` "already computes every one of these on the robot and publishes
them". **It does not, and 11 of the 21 have no source on the real robot.** Verified two ways:

1. `grep -n "hubStatus\|points\|score\|Score"
   src/main/java/frc/robot/subsystem/MatchStatusCalculator.java` returns hub hits only —
   **there is no score field anywhere in the calculator.**
2. Enumerating every NT topic in `2026-08-08_16-55-54.wpilog` shows **no score or points
   topic of any kind.**

Corrections:

| dim | was | now | why |
|---|---|---|---|
| score differential | `np.tanh((own_points − opp_points)/30.0)` (`encode.py:157`), exact ground truth in sim | **Removed. Tier C.** | Exact in sim, nonexistent on the robot. This is the definitive trapdoor and the governing rule forbids it. If a score signal is wanted later, it must be a policy-side estimator of *own* score only (shots the policy believes it made), with the identical estimator running in sim |
| own hub one-hot (5) | separate | **kept, from `MatchStatus/hubStatus`** | The robot publishes exactly one 5-way `hubStatus` (12 records in 1886 s) |
| opponent hub one-hot (5) | separate | **Removed** | Fabricated. There is only one published hub status |
| clock (1), match-state (4), shift (5) | kept | kept | Real |

That is **15 dims**. Note also that `resolveHubStatus` (`MatchStatusCalculator.java:385-399`)
is a deterministic function of match phase, elapsed time and the game-specific message, so
the surviving hub one-hot is substantially redundant with the clock and shift one-hots
already in the block. Keeping it is cheap; do not treat it as independent information.

### 1.10 Behaviour levers — 1 dim (unchanged)

### 1.11 Other robots — 40 dims (**slot assignment changed**)

5 slots × 8 features: `dx, dy, dvx, dvy, conf, age, valid, is_ally`, ego-translated in
canonical field axes (`encode.py:189-218`).

**Slots must be identity-stable, not confidence-ranked.** `_encode_robots` sorts by
`-robot_conf` every tick (`encode.py:203`). Two tracks with near-equal confidence swap slots
on noise, and 8 of the 40 robot dims flip instantaneously with no physical event behind them.
With `false_positive_per_frame = 0.2`, a false positive can also evict a real robot from the
five slots purely on rank. With a 0.60 s plan anchored on `prev_twist`, that churn feeds
straight into trajectory jitter.

Specification: **a track holds its slot from birth until death; a new track fills the lowest
free slot; eviction happens on track death, not on rank.** Identical rule in sim and on the
robot. The alternative — a permutation-invariant head (mean/max-pool or attention over
tracks), which makes slot order irrelevant — is also acceptable, but then say so explicitly
and drop the ordering claim; what is not acceptable is an order-sensitive head fed an
order-unstable encoding.

### 1.12 Fuel — 196 dims (**same shape, same slot-stability requirement**)

Top-12 nearest × 5 features (60) + a 17×8 confidence-weighted occupancy grid (136).
Rationale is already argued well in `encode.py`'s module docstring and I do not disagree
with any of it.

The grid is fine — it is a field-absolute raster and has no ordering. **The top-12 block has
the same churn problem as §1.11, and worse**: `_encode_topk` ranks by "distance discounted by
confidence", so 12 near-equal candidates reshuffle constantly across 60 dims, which is 19% of
the whole vector. Apply the same identity-stable slot rule, or pool.

### 1.13 Totals

| Block | Dims | Cumulative | change |
|---|---|---|---|
| ego pose / yaw / velocity / quality | 10 | 10 | |
| swerve modules | 16 | 26 | |
| battery | 2 | 28 | |
| intake | 5 | 33 | was 7: dropped `intake_cmd` (dup of `prev_intake`), added `t_up_now` |
| flow-through path | 2 | 35 | was 3: dims 14–15 opt-in, off by default; `feed_dry` + `shot_exit` are the jam channel (§1.5) |
| shooter + turret | 6 | 41 | |
| trench hazard | 8 | 49 | was 4: per-slab `(d_k, v_k)` ×2 (4 dims), plus `pose_ok` |
| previous action | 6 | 55 | |
| match | 15 | 70 | was 21: score differential and the fabricated opponent hub one-hot removed |
| levers | 1 | 71 | |
| other robots | 40 | 111 | |
| fuel top-K | 60 | 171 | |
| fuel grid | 136 | **307** | |

**307 float32** with the default (path-count estimator off); **309** if §1.5's estimator is
turned on. Use **307** wherever a single number is needed. The figures of 306 and 312 that
appear in earlier drafts predate the corrections above and should not be quoted.

Of these, 39 are new relative to the shipping encoder and 33 of the 39 come from channels the
robot already logs. Six (`ego_pose_quality` ×3, `pose_ok`, and the two `t_up_now`/wrist
additions that depend on the reseeded wrist model) need the §0.2d logging change first.

---

## 2. Action space

### 2.1 Shape

```
a_traj   : 9 continuous, tanh-squashed to [-1, 1]   (3 knots x 3 twist components)
a_intake : 3 categorical logits                      {DEPLOY, IDLE, RETRACT}
```

Twelve numbers. The policy runs at **25 Hz** (every 2nd 50 Hz control tick).

### 2.2 What the 9 numbers mean

A **velocity trajectory in the robot body frame**, sampled at three knots:

```
tau = {0.10, 0.30, 0.60} s   after the action's apply time
knot_k = (vx_k, vy_k, omega_k)     body frame: +x out the intake, +y left, omega CCW+
```

plus an **implicit anchor knot at tau = 0** equal to the twist actually being executed at
apply time (`prev_twist`, observation dim 26). The executed command is piecewise-linear
interpolation between the four knots, resampled at 50 Hz. Beyond `tau = 0.60 s` the last
knot is held, which is what makes the watchdog (§3.4) a graceful degradation rather than a
cliff.

Why a **velocity** trajectory rather than a pose path, given that Adam asked for something
"kinda like Tesla FSD": FSD emits geometry because it feeds a well-tuned tracker. This
robot's only pose tracker is `PPHolonomicDriveController` with
`PIDConstants(3.0, 0.0, 0.1)` translational and `PIDConstants(0.5, 0.0, 0.3)` rotational
(`PathPlannerConstants.java:109-111`). Those gains have never been validated — the
rotational P of 0.5 is very low, `resetOdom` is deliberately a no-op
(`PathPlannerSubsystem.java:71-73`), and the whole path is exercised only in autonomous.
Emitting poses would insert a second, unidentified control loop between the policy and the
wheels, and that loop would have to be modelled in the sim to the same fidelity as the
drivetrain or it becomes the dominant sim-to-real gap. Velocity knots go straight into the
call the robot already makes 50 times a second.

Why **0.60 s**: it must exceed the steer time constant or the trajectory cannot express
"I am about to reverse the modules" — steer is first-order with `tau = 0.25 s`, and a 90 deg
reversal takes 0.34-1.45 s. 0.60 s is 2.4 steer time constants and covers 1.5-2.6 m of
travel. It should not be much longer: the belief feeding it is stale (roughly 1.8 Hz per
camera, `max_coast_robot_s = 3.0`), so a 2 s plan would be conditioned on information that
has already expired.

Why **3 knots**: two cannot represent a reversal (accelerate then brake needs an interior
point); four adds three parameters that the 0.60 s horizon and the 78 ms drive time
constant cannot resolve.

Why **body frame**: the robot has two disagreeing heading sources — the Pigeon
(`SwerveSubsystem.java:208-210`, used by `driveFieldRelative`) and the Autobahn localiser
(`GlobalPosition`, used for everything else). A field-relative command would be rotated by
the gyro while the policy planned it against the localiser, so any disagreement between the
two silently rotates the command. Body frame removes the second application entirely: the
policy does its own rotation once, using the one heading it can also see the covariance of.

### 2.3 The intake action, and why RETRACT is masked

Three states, matching the hardware exactly:

| Action | Wrist | Roller |
|---|---|---|
| DEPLOY | `WristRaiseLocation.BOTTOM` (u = 0.000) | `+intakeMotorSpeed` |
| IDLE | `WristRaiseLocation.MIDDLE` (u = 0.100) | 0 |
| RETRACT | `WristRaiseLocation.TOP` (u = 0.338) | 0 |

The roller is **not** an independent action. `IntakeCommand.execute()` sets
`setWristPosition(BOTTOM)` and `runIntakeMotor(intakeMotorSpeed)` in the same branch and
`setWristPosition(alternateRaiseLocation)` + `stopIntakeMotor()` in the other
(`IntakeCommand.java:68-84`), and 1338 s of the 1420 s of roller-on time in the March logs
has the wrist below u = 0.02. The real robot **cannot intake with the wrist raised**. An
action space that allows it lets the policy learn a capture behaviour the hardware cannot
perform.

EXTAKE is excluded from v1. It ran for 5.9 s out of 1420 s, it exists to clear jams, and
the jam model is an uncalibrated hand-set prior (`STALL_WARNING` and every `FAULT/*` bit
are false in all 35 logs for CAN 33 and 34 — ball-path jams are invisible to those
controllers). Adding an action whose only purpose is to resolve an event the sim cannot
generate faithfully is not worth the exploration cost.

**The trench shield.** The authoritative definition is
`docs/intake_damage_and_trench.md` §4.2 and this section must not restate it in a weakened
form — an earlier draft of this document collapsed the per-slab condition into a single
scalar "distance to the nearest trench mouth along the velocity direction", which is
**undefined at rest and not control-invariant**. Concretely: a robot standing 0.5 m
*laterally* from a trench mouth has `|v| ≈ 0`, so the scalar `d` along the velocity
direction is large or undefined, RETRACT is unmasked, and the 2.13 s raise begins. 0.5 m of
lateral acceleration at 6.2 m/s² takes 0.40 s, by which point `u ≈ 0.28` — the **worst
fouling pose in the whole sweep**, 0.614 m against a 0.5652 m ceiling, −49 mm. Intake
destroyed, and because the sim's shield never fired either, training never saw it.

The condition is therefore **per slab, over all four**, with bumper inflation:

```
d_k = max(0, dist_AABB(pose_est_xy, slab_k) - INFLATE)      INFLATE = 0.462 m
v_k = max(0, v_est . u_hat_k)                               closing speed toward slab k
travel(v, T) = v*T - 0.5*b*T**2   if T <= v/b   else   v**2/(2*b)      b = 4.0 m/s^2
R_k = travel(v_k, T_eff) + margin       T_eff = 0.81 s, margin = 0.65 m

RETRACT masked  <=>  (exists k : d_k <= R_k)  OR  NOT pose_ok
```

Four things in that block changed and every one of them matters:

- **`T_down = 0.75 s`, not 0.513 s.** The old figure came from n = 6 in one August log and is
  **not a maximum**; 29 descents in the March revlogs reach 0.66 s from command
  (`intake_damage_and_trench.md` §1.3b). The barrier proof consumes `T_down` as a hard upper
  bound, so an under-estimate breaks the invariant outright. `T_eff = T_down + 0.06 s` of
  mask-to-actuation latency.
- **`margin = 0.65 m`, not 0.30 m.** 0.30 base plus a **measured** 0.35 m localiser-jump
  allowance (p99.9 of single-update pose steps; see §6.2). The old 0.30 m was smaller than the
  jump this feed demonstrably produces.
- **`pose_ok` gates the raise.** The 1.16–2.62 m jump tail cannot be absorbed by any sane
  margin, so RETRACT is additionally masked whenever the pose is invalid, `sqrt(tr(P)) >
  0.30 m`, age > 0.25 s, or a > 0.35 m step occurred in the last 0.5 s.
- **The `+ ½·a·T²` term is gone, replaced by a braking supervisor.** At the corrected
  `T_down` that term alone is 2.41 m and masks **93% of the field at rest**, which is not a
  trainable action space. Instead the on-robot supervisor brakes toward the slab at `b` while
  it lowers, which is strictly more authority and makes the bound tighter *and* sound.

**A FORCED-LOWER supervisor runs at 50 Hz on the robot and is NOT part of the policy's
action.** A logit mask alone cannot reverse a raise already in flight when the policy ticks
at 25 Hz. The supervisor commands the wrist to **BOTTOM** (not MIDDLE — descent decelerates
into its target, so aiming at MIDDLE makes the safety constant depend on a setpoint that has
moved three times this season) and simultaneously clamps the drive command's closing
component. Safety rests on the supervisor; the mask exists so the policy is not silently
overruled.

**Cost of the shield, recomputed:** TOP is masked over **23.9% of the field at rest and 42%
median at 4.41 m/s** (`uv run python scripts/mechanism/trench_shield_v2.py --inflate 0.462`).
That is *less* than the 44.7/62.4% the old numbers implied, despite a 46% larger `T_down` and
a 2.2× larger margin — the braking supervisor is what buys it back. The 44.7/62.4% figures
should not be quoted anywhere.

The alternative to masking is to learn the constraint from a penalty, and the timing forbids
it: MID→TOP takes 2.13 s to settle, which at 4.12 m/s is **8.2 m of committed travel** — over
half the field length. A policy that learns "retract only when far from a trench" from reward
alone would need to credit-assign across 100+ ticks, and every failure to do so destroys the
most delicate mechanism on the robot.

**Wrist dynamics in the sim must come from `scripts/mechanism/wrist_model.py`.** There were
three mutually inconsistent wrist models in circulation — `wrist_model.py` (rate-limited up
with `ω_up = 0.2214 − 0.0797·cos(2πθ)`, acceleration-limited down, dead time 0.05 s, validated
against 10 transits), a first-order hand-tune in `intake_damage_and_trench.md` §4.1
(`rate_up = 0.16`, `rate_down = 0.40`, dead time 0.09 s), and `IntakeParams` in
`pwrdrive/sim2d/params.py:119-122` (10–90% rise times, `t_mid_to_top: Range(1.12, 1.44)`).
The two down-rates differed by 2.1× and the dead times by 1.8×, and whichever shipped would
have set `T_down`. **`wrist_model.py` wins** — it is the one with a validation table and it
reproduces the March `u_safe` crossings within 15%. The §4.1 hand-tune is withdrawn, and
`IntakeParams` must be reseeded from `wrist_model.py`'s parameters (tabulated in
`docs/mechanism_parameters.md`) rather than from settle times. Do not train any trench
behaviour before that reseed.

### 2.4 What is *not* in the action space

- **Shooting.** `ContinuousShooter` fires autonomously on (spun-up AND aim gate AND ball).
  Keeping that autonomy means the policy inherits a behaviour that already works on the
  field. The policy still controls *whether* a shot is possible, through yaw (§1.6) and
  position. If shot timing is wanted later it is one more categorical, {HOLD, FIRE}.
- **Turret.** Auto-aimed by `ContinuousAimCommand`, which already runs a chassis-yaw
  feedforward (`kFFCommand = -0.5 V per rad/s`, verified exactly in the logs).
- **Climber.** Endgame, fully 3D, out of scope — `docs/sim2d.md` §4 already rules it out,
  and an absent action is a stronger guard than a fake one.

### 2.5 Feasibility: the projection is part of the action space

**An infeasible trajectory cannot be emitted, because feasibility is enforced by a
deterministic projection that is part of the action definition rather than a downstream
safety net.** The projection runs on the raw tanh output, in the same code, in sim and on
the robot, *before* the sim consumes the action:

1. **Scale.** `vx, vy <- a * max_vel` with `max_vel = 3.5` applied **per axis** — the
   reachable set is a square with a 4.950 m/s diagonal, not a disc, because
   `fromPercentToVelocity` clamps x and y independently (`SwerveSubsystem.java:266-267`).
   `omega <- a * max_omega` with `max_omega = 7.6045 rad/s` (see §3.2). This is exactly
   `clamp_envelope` in `sim2d/dynamics.py`.

   **`max_omega = 7.6045` is a deliberate teleop-parity cap, not a physical envelope**, and
   this should be stated rather than left to look like a measurement. It is `pi / L` — an
   artifact of `kRobotMaxTurnSpeed = pi` flowing through the library bug §3.2 documents. The
   *measured* achieved gain at full stick is **−7.975 rad/s** (§3.2, n = 335, corr −0.999),
   4.9% higher, and the established identification puts peak yaw at **8.87 rad/s**. So the
   action space caps yaw 4.9% below what teleop already reaches and 17% below the measured
   peak. That is an acceptable v1 choice — it guarantees the policy never asks for something a
   driver could not — but it is a choice, and if §3.2 option (b) is ever taken the trained
   normalisation goes stale. The 4.9% gap is randomised over by the new `yaw_gain` DR field
   (§6.3), not assumed away.
2. **Rate-limit, sequentially, starting from the anchor, on a COUPLED per-module bound.**
   For each knot `k` against knot `k-1` over `dt_k = tau_k - tau_{k-1}`, form the demanded
   translational acceleration `a_trans = dv/dt_k` and yaw acceleration `alpha = domega/dt_k`,
   then require **at every module** `i`:

   ```
   || a_trans + alpha x r_i ||  <=  min(a0 - droop*|v|, mu*g)      (approx: ||a_trans|| + |alpha|*L)
   ```

   with `L = 0.41309 m`, `a0 = 7.34 m/s^2`, `droop = 1.36 /s`, `mu*g = 11.8 m/s^2`. If it
   binds, scale the whole `(dv, domega)` pair down **uniformly** — never one axis alone.

   **The previous version treated translation and yaw as an independent box product, and the
   drivetrain cannot deliver that.** A single module's tangential demand from yaw at the
   quoted `max_alpha = 13.8` is `13.8 x 0.41309 = 5.70 m/s^2`; added to `max_accel = 6.2`
   that is **11.90 m/s^2 at the module**, above the 11.8 grip ceiling and **1.62x** the
   motor-limited `a0` at zero speed. The box projection accepted it, so §2.5's emphasised
   claim that "an infeasible trajectory cannot be emitted" was **false for the entire
   diagonal corner of the envelope** — precisely the aggressive edge where its own
   train-against-the-projection argument says the distribution shift bites. The independent
   p95 figures 13.8 and 26.4 were also measured on logs where translation was happening
   simultaneously, so they were never admissible as simultaneous maxima.

   **Required test:** sweep the `(a_trans, alpha)` plane and assert nothing survives the
   projection that exceeds 11.8 m/s^2 at any module.

3. **Braking and yaw-braking bounds are UNIDENTIFIED — treat them as such.**
   `max_decel = 8.1` and `max_alpha_decel = 26.4` (`pwrdrive/config/models.py:202-203`) are
   commented "measured p95", and they are p95s of a **contaminated** distribution: 0.1 s
   smoothed `dv/dt` reaches −26.6 m/s² and per-event mean deceleration 35.08 m/s² against an
   11.8 m/s² grip ceiling, and those extremes cannot be separated from odometry artefacts
   without stator current or an IMU acceleration channel — **neither of which is logged**. A
   p95 of a contaminated distribution is not a measurement, and here it becomes the boundary
   the policy is trained to plan against. Until `docs/collection_protocol_v2.md` §0.2c lands
   and M1's braking half is analysed, cap braking at the same coupled bound as acceleration
   (`min(a0 − droop·|v|, mu·g)`) rather than at 8.1, and say in the config comment that the
   value is unidentified.
4. **Interpolate** to 50 Hz.

Because knot 0 is rate-limited against the *anchor* (the twist actually executing), the
plan is continuous across policy ticks by construction, and there is no discontinuity to
"handle".

The critical discipline: **the policy must be trained against the projected action.** If
the projection lives only on the robot, the sim's transition function is defined on a
different action set than the deployment one, and the policy's learned distribution is
shifted at exactly the aggressive edge of the envelope where it matters. Any clamp that
exists on only one side of the boundary is a sim-to-real bug.

What the projection does *not* guarantee is that the trajectory is *achievable* — the
envelope is a command-side approximation and the drivetrain can still fall behind it
(traction, azimuth error, pack sag). That is correct and intended: the module dynamics in
`sim2d/dynamics.py` are what decide, and the observation (§1.2, §1.3) gives the policy
what it needs to anticipate the shortfall. **This argument is only valid because §0.1 pins
training to `sim2d`.** If training were moved to the 3D sim as it stands today, there would
be no module dynamics behind the projection and this paragraph would be empty.

---

## 3. Interfaces

### 3.1 Sim side

```python
@dataclass(frozen=True)
class PolicyAction:
    knots: np.ndarray      # (N, 3, 3) body-frame (vx, vy, omega), post-projection
    intake: np.ndarray     # (N,) int8 in {0: DEPLOY, 1: IDLE, 2: RETRACT}
    apply_tick: int
```

A `TrajectoryExecutor` holds the active `PolicyAction` per robot, samples it each 50 Hz
tick, and produces the existing `Controls`:

```python
twist_body = executor.sample(tick)                    # (N, 3)
chassis    = rotate_body_to_field(twist_body, yaw_believed)   # NOT the true yaw
controls   = Controls(chassis=chassis,
                      intake_active=(intake == DEPLOY),
                      extake=np.zeros(N, bool),
                      shoot=auto_shoot_gate(state))
```

Two details that are easy to get wrong:

- `Controls.chassis` is **field-relative** (`sim.py:145`). The rotation from the policy's
  body frame must use the **believed** yaw — the same corrupted estimate the policy saw —
  not `State.robot_pose[:, 2]`. Rotating by the true yaw silently repairs the policy's
  localisation error and removes an entire real failure mode from training.
- `intake_active` in the sim currently means "deployed and running", which matches DEPLOY.
  Wrist position must be driven by the `IntakeParams` kinematic model from the commanded
  state, not snapped — `sim.py:1092-1097` presently position-sets the visual wrist joint to
  a binary `WRIST_DEPLOYED`/`WRIST_STOWED`, which is a rendering shortcut and is not a
  usable source for observation dims 10-13.

Also note `pwrdrive/core/model.py:100-101` has `WRIST_DEPLOYED = -2.0` and
`WRIST_STOWED = -0.05` **swapped** relative to the actual geometry (documented in
`docs/intake_damage_and_trench.md`); anything reading those constants for observation
purposes will get the intake state backwards.

### 3.2 Robot side — what the drivetrain actually accepts

The only entry point is

```java
SwerveSubsystem.drive(ChassisSpeeds speeds, DriveType driveType)   // SwerveSubsystem.java:170
```

with `DriveType.RAW -> driveNonRelative -> SwerveDrive.drive0` (`SwerveSubsystem.java:196-198`).
PathPlanner uses the same call (`PathPlannerSubsystem.java:64`). There is nothing else.

Since the policy emits body-frame twists, `DriveType.RAW` is the correct mode and no gyro is
involved.

**The omega conversion is mandatory.** `drive0` builds each wheel vector as
`wheel.getNormal().scaleToModulo(omegaRadPerSec)` (`SwerveDrive.java:76-78`), and
`Wheel.normal = (position.y, -position.x)` (`Wheel.java:16`), which is `-(z_hat x r)`. So the
value placed in `ChassisSpeeds.omegaRadiansPerSecond` is consumed as a **module tangential
speed in m/s with an inverted sign**. With every module at `L = frame/2*sqrt(2) = 0.41309 m`:

```
executed_yaw_rate = -omega_code / L        =>       omega_code = -omega_physical * L
```

This was derived independently by the drivetrain workflow (`config/models.py:152-162`). I
confirmed it end-to-end against the logs, which is a stronger test than reading the source,
because it also settles the sign:

```
uv run python scripts/mechanism/yaw_command_map.py \
    /Users/adam/Downloads/2026-08-08_16-55-54.wpilog /Users/adam/Downloads/2026-08-08_17-17-19.wpilog
```

Regressing measured chassis yaw against the raw left-stick rotation axis (port 2, axis 2,
through `LocalMath.deadband(v, 0.05, 0)`), over samples where the stick has been held for
>= 0.4 s:

| Log | n | slope (rad/s per unit stick) | corr | sign agreement |
|---|---|---|---|---|
| 16-55-54 (settled) | 335 | **-7.975** | **-0.999** | **0.000** |
| 16-55-54 (all deflected) | 767 | -7.463 | -0.978 | 0.001 |
| 17-17-19 (all deflected) | 373 | -4.339 | -0.853 | 0.038 |

Full stick deflection commands `omega = +pi` and the chassis yaws at **-7.98 rad/s**. Sign
agreement of 0.000 over 335 samples: the measured yaw is *never* the sign of the command.
Predicted `-pi/L = -7.605`; measured is 4.9% larger, consistent with the drive loop slightly
over-delivering against the 0.089 m nominal wheel diameter. Both the module-forward-kinematics
channel and the odometry channel agree to 0.003 rad/s, so this is not a kinematics artefact.
17-17-19 gives a weaker slope only because it contains almost no sustained driving (0.00 s
above 3 m/s), so nearly all its deflected samples are still in the transient.

Two ways to live with this:

- **(a) Compensate at the bridge, ship this week.** `omega_code = -omega_physical * 0.41309`.
  Zero risk to teleop, zero changes to a vendored library. The sim keeps physical rad/s,
  which is what `docs/sim2d.md` §2.1 already pins.
- **(b) Fix `org.pwrup`.** `Wheel.normal = (-y, x)` and `scaleToModulo(omega * r_i)`. This is
  the correct fix, but it changes teleop yaw by a factor of -2.42, so it needs
  `kRobotMaxTurnSpeed` retuned to about 7.6 rad/s and a driver session to re-acclimatise, and
  it would silently change every existing PathPlanner auto.

Recommend (a) now, (b) in the offseason. Whichever is chosen, **the simulator never learns
about it** — it stays in physical rad/s and the conversion lives in one function at the
boundary.

### 3.3 Robot side — the command

A new `PolicyDriveCommand` requiring `SwerveSubsystem` and `IntakeSubsystem`, replacing
`SwerveMoveTeleop` and `IntakeCommand` as their default commands while the policy is in
control:

```java
// 50 Hz
Twist t = activeTrajectory.sample(Timer.getFPGATimestamp() - activeTrajectory.applyTime);

// DE-CANONICALISE FIRST. The policy emits a BLUE-canonical body-frame twist; a reflection
// negates vy and omega. Skipping this inverts lateral and yaw for every red match.
double vy = (BotConstants.alliance == Alliance.Red) ? -t.vy : t.vy;
double om = (BotConstants.alliance == Alliance.Red) ? -t.omega : t.omega;

// Then the omega convention conversion (see 3.2).
swerve.drive(new ChassisSpeeds(t.vx, vy, -om * 0.41309), DriveType.RAW);

// The trench supervisor runs HERE, at 50 Hz, and outranks the policy's intake command.
IntakeCmd cmd = trenchSupervisor.apply(activeTrajectory.intake, poseEst, velEst, wristU);

switch (cmd) {
  case DEPLOY  -> { intake.setWristPosition(BOTTOM); intake.runIntakeMotor(IntakeConstants.intakeMotorSpeed); }
  case IDLE    -> { intake.setWristPosition(MIDDLE); intake.stopIntakeMotor(); }
  case RETRACT -> { intake.setWristPosition(TOP);    intake.stopIntakeMotor(); }
}
```

Every intake call already exists (`IntakeSubsystem.java:90,94,98`), so the intake half of the
action space needs no new robot code beyond the supervisor.

**The de-canonicalisation is mandatory and was missing.** §1 mirrors the *observation* to
blue; §2 emits a body-frame action; nothing previously mapped it back. Shipping the
blue-canonical twist straight to a red robot inverts lateral translation and yaw for every
red-alliance match, and no amount of sim reward surfaces it because sim only ever sees the
canonical side. See §5.2 for the full mirror table and the property test that catches this.

### 3.3b Preemption, autonomous, and where the policy runs

Three holes that were not addressed at all.

**(a) Command-scheduler preemption is invisible today.** `PolicyDriveCommand` requires
`SwerveSubsystem` **and** `IntakeSubsystem` and replaces their default commands — but
`IntakeCommand` is button-bound, and `ContinuousShooter` / `ContinuousAimCommand` also run.
Any button press requiring `IntakeSubsystem` silently interrupts the policy command
mid-trajectory, and the §3.4 watchdog only fires on **missing** trajectories, never on
preemption, so the robot goes off-policy with no indication. **Fix:** implement
`interrupted(boolean)` on `PolicyDriveCommand` to raise a sticky fault and log it, and have
the policy bridge check `isScheduled()` each tick. A driver taking manual control is fine;
doing it without anybody knowing is not.

**(b) Autonomous is out of scope for v1 — say it out loud.** The observation carries a 4-way
match-state one-hot including the auto phase, but nothing specifies whether the policy drives
during the 15 s auto or how it hands off to and from PathPlanner. **v1 is teleop-only.** The
auto phase one-hot stays in the observation (the policy needs to know it is not in control
yet), the policy command is not scheduled during auto, and the handoff is a single scheduling
transition at the auto/teleop boundary with the trajectory buffer cleared. This is also the
prudent choice given §8: every existing auto has been running with rotation inverted and
scaled 2.42×, neither August log contains autonomous, and nobody has looked at what that
actually does.

**(c) Where the policy process runs is unstated, and its latency is in the §6.1 budget.**
Decide and record: Jetson (has the compute, adds an Autobahn hop), Pi 5 (already in the
loop), or roboRIO (no). Then **measure the round-trip** — §6.1 calls it "the cheapest
measurement on the whole list" and then never schedules it. It needs no field, no balls and
no driver: run the bridge on the bench, timestamp an observation out and the resulting
trajectory in, and replace the estimated 10–40 ms inference and 5–30 ms transport rows with
numbers.

### 3.4 Transport and watchdog

Use Autobahn — the same client `GlobalPosition` and `CameraSubsystem` already subscribe on
(`Robot.getCommunicationClient()`, `CommunicationConstants`). No new infrastructure, and the
pose feed's existing behaviour tells you what to expect from it.

Watchdog: if no trajectory arrives for **150 ms** (3 missed policy ticks at 25 Hz plus
margin), ramp the command to zero on the `max_decel` envelope and return control to teleop.
`SwerveSubsystem.setShouldWork(false)` (`SwerveSubsystem.java:54-55,171-174`) is the existing
hard kill and should be wired to a driver button regardless.

The trajectory's own hold-last-knot behaviour past `tau = 0.60 s` means a single dropped
packet degrades to "keep doing what you were doing" rather than to a stop, which is the
right failure mode at 25 Hz.

---

## 4. Cost of each observation

### Tier A — free today (**64** of 307 dims)

Already logged on the robot, or pure functions of things that are. Blocks 1.2, 1.3, most of
1.4, 1.6, the geometric part of 1.7, 1.8, the surviving parts of 1.9, and 1.10. No perception
work, no new hardware, no practice time. This includes every one of the 16 module-state dims,
which is worth emphasising: the single most important addition to the observation vector
costs nothing.

**The previous figure of 73 was wrong, and the sentence that followed it — "everything the
policy knows about itself, the match and the field is already available" — was wrong too.**
Eleven dims graded Tier A have no source on the robot: score differential (no topic of any
kind), the fabricated opponent hub one-hot (5), and `ego_pose_quality` (3, single-record
channels). Six of those are deleted outright (§1.9) and three are reclassified Tier B pending
gate G-10. Deleting the claim matters more than the arithmetic: it is the sentence that would
have let someone skip the §0.2d logging change.

### Tier B — modest work (196 dims, fuel)

Fuel detection exists in prototype (`pwrdrive/perception/fuel_detect.py`), the belief layer
is written and the sensor model is calibrated against rendered frames
(`depth_absrel = 0.06`, "measured 7 cm median at 1-2 m"). The remaining work is integration
and on-robot validation, not research. Sim-side battery observation (2 dims) is also here.

### Tier C — does not exist (43 dims)

- **Other robots, 40 dims (§1.11).** `pwrdrive/perception/robot_detect.py` exists but is
  untracked and unvalidated. `SensorConfig.p_detect_robot = 0.90` sits in a class whose
  docstring says "Calibrated for `perception.fuel_detect`" — the ball numbers are measured,
  the robot number is a guess. There is no measured ROC, no range curve, and no bumper-colour
  classifier. **12.8% of the observation vector rests on a detector with no measured
  performance.**
- **Flow-through path count, 3 dims (§1.5).** Proven unobservable; needs an estimator built
  and its error characterised.

Guidance: build the vector so that zeroing the robot block is a single config flag, and
train at least one ablation without it. If the robot detector turns out to be weak, a policy
that never depended on it is a policy that still works.

---

## 5. Corrections to the existing encoder

### 5.1 Ego pose must be the corrupted estimate

`ObservationEncoder.encode` takes `EgoState.pose` from its caller and uses it both for the
ego block and as the origin for every ego-relative quantity. `CameraSensorModel` separately
maintains an OU-correlated ego pose error (`ego_pos_sigma = 0.12 m`, `ego_yaw_sigma =
0.035 rad`, `ego_drift_tau = 4.0 s`) and applies it when back-projecting detections. If the
caller passes ground truth into `EgoState`, the policy gets a perfect pose alongside
detections that are offset by a common-mode error — a combination that cannot occur on the
robot, and one that teaches the policy to distrust its detections rather than its pose.
**`EgoState.pose` must be the same corrupted estimate the sensor model back-projects
through.** There is no caller in the repo yet, so this is a specification point, not a bug
report.

### 5.2 The alliance mirror — the complete rule, for every block and for the action

`encode.py:133-153` mirrors `x -> L - x`, `yaw -> pi - yaw`, and *field-frame* linear
velocity via `_mirror_vec` (negate x). Line 150 then packs `float(ego.vel[2]) / np.pi`
straight from the **unmirrored** `ego.vel`: a reflection reverses handedness, so a CCW yaw
rate becomes CW and `omega` must be negated for a red ego. As written, a red-alliance episode
trains the policy that positive omega turns the opposite way from a blue one, which defeats
canonicalisation entirely — turning behaviour is learned antisymmetrically and averages
toward not turning. Same line, second issue: `omega` is normalised by `pi` but the envelope
is `max_omega`, so the dimension reaches 2.42 while every neighbour is bounded by 1.

**That is only part of the problem.** The mirror was specified for the six legacy blocks and
is undefined for the 46 new dims and for the entire action space — and `_mirror_vec` is
actively *wrong* for anything expressed in the body frame, which §1.1 now makes `ego_vel`.
A reflection in body coordinates maps `(vx, vy, omega) -> (vx, -vy, -omega)`, **not**
`(-vx, vy, omega)`. Implemented in the natural order (rotate to body, then `_mirror_vec`) the
sign comes out wrong on *both* `vx` and `vy`.

The complete rule. Under the red-ego mirror:

| quantity | rule |
|---|---|
| `ego_x` | `L - x` |
| `ego_y`, all field-frame `dy` | unchanged |
| `ego_yaw` | `pi - yaw` (i.e. `cos -> -cos`, `sin -> sin`) |
| **field-frame** linear velocity, entity `dvx/dvy` | negate the **x** component |
| **body-frame** linear velocity (`ego_vel_body`) | negate **`vy`**; `vx` unchanged |
| `omega`, and all yaw rates | **negate** |
| body-frame angles: `module_azimuth`, `turret_azimuth` | negate the **`sin`** component, keep `cos` |
| module slot order | **permute**: FL <-> FR, RL <-> RR (7 <-> 13, 9 <-> 11) |
| `module_wheel_speed`, `module_cos_error` | **invariant** (scalars, sign-symmetric by construction) |
| entity `dx` (ego-translated, field axes) | negate |
| occupancy grid | mirror the **x** axis of the raster |
| all flags, scalars, clocks, one-hots, battery, wrist, trench distances | **invariant** |
| **the action** `(vx, vy, omega)` body-frame | **negate `vy` and `omega`** before it leaves the bridge |

The action row is the one that bites hardest, because it is not in the encoder at all:
`swerve.drive(new ChassisSpeeds(t.vx, t.vy, -t.omega * 0.41309), DriveType.RAW)` in §3.3
shipped the blue-canonical twist straight to a red robot. §3.3 now de-canonicalises first.

**State it as a testable property and write the unit tests.** Two invariants:

```
encode(mirror(state))  ==  mirror(encode(state))
act(mirror(state))     ==  mirror(act(state))
```

Both must hold to floating-point tolerance for randomised states. This is not optional
belt-and-braces: **no amount of sim reward will surface a mirror bug**, because sim only ever
observes the canonical side. The first evidence would be the first red-alliance run on the
real field.

### 5.3 `is_ally` is five dimensions of constant zero

`encode.py:120-126` documents that `ally_mask=None` — "the honest default until a
bumper-colour classifier exists" — fills the feature with zeros. Honest, but it means five
of the 307 dims are a constant. Either fill it from an alliance-side positional prior (cheap,
imperfect, and better than nothing) or drop the feature to `_ROBOT_FEATS = 7` until the
classifier exists.

### 5.4 Robot-code traps for whoever writes the bridge

- `GlobalPosition.ToRobotRelative(Translation2d)` (`GlobalPosition.java:143-145`) neither
  subtracts the robot position nor negates the rotation — it is field-to-robot done twice
  wrong. It currently has **zero callers**, which is the only reason it has not caused a
  problem. It is also the function someone writing a policy bridge will reach for first. Use
  the `Pose2d` overload (`relativeTo`, line 140), which is correct.
- `IntakeSubsystem.java:68-69` calls `positionWrappingMinInput(0)` then
  `positionWrappingMinInput(1)` — the second should be `MaxInput`. `TurretSubsystem.java:78-79`
  and `WheelMoverSpark.java:134-135` do it correctly, so this is a typo, and it leaves wrist
  position wrapping misconfigured.
- `Turret/AppliedOutputWant` logs `getOutputCurrent()` (amps), not a duty
  (`TurretSubsystem.java:150`). `Turret/PositionDeg` is `[0, 360)`, not `+/-180`.
- `IntakeConstants.intakeMotorSpeed` is now **0.15**, but the March logs measured a strictly
  binary +0.200/0.000 applied output over 1420 s. The constant has moved twice this season
  (0.7 -> 0.2 -> 0.15). Any capture-rate calibration inherited from the March logs is for a
  33% faster roller than the code currently commands.

---

## 6. Observation-side domain randomisation

The principle: randomise anything whose real value is uncertain **and** whose variation the
policy could otherwise silently exploit. Do not randomise things that are known exactly —
field geometry, trench positions, match rules. Randomising known quantities only adds
variance.

Every parameter is drawn **per episode**, and the ones marked *(+tick)* additionally jitter
per tick, because an episode-constant nuisance is learnable as a constant and therefore not
a nuisance at all.

### 6.1 Latency — the highest-value axis

| Stage | Range | Basis |
|---|---|---|
| Perception (detect + back-project) | 28-72 ms | `SensorConfig.latency_s = 0.04` x [0.7, 1.8], already implemented |
| Belief update to observation | 0-20 ms *(+tick)* | one control tick |
| Inference | 10-40 ms *(+tick)* | Jetson budget, unmeasured |
| Autobahn transport, both directions | 5-30 ms *(+tick)* | unmeasured |
| Command to modules | 1 tick fixed | `command_latency_ticks = 1` |

Total observation-to-actuation **70-150 ms**. Additionally, force the belief snapshot to be
`N ~ U{1, 4}` ticks stale per episode. Inference and transport latency have never been
measured on this robot; the ranges above are engineering estimates and should be replaced
with measurements the first time the bridge runs end to end. This is the cheapest
measurement on the whole list — it needs no field, no balls and no driver.

### 6.2 Pose feed error — **recut from the measurement, and reordered**

The previous version of this section was presented as evidence-based and contradicted the
only data available. It cited the resubscribe code as proof that "the feed drops in
practice"; it does not. Measured over both August logs:

| quantity | measurement |
|---|---|
| `Global/positionUpdateHz` | n = 9 821 / 6 005; p1 **40.0**, p5 43.5, p50 **47.6**, p95 52.6–55.6, p99 58.8–62.5, min 27.0, max 83.3 |
| samples below 10 Hz (the resubscribe threshold) | **0 of 15 826.** It never fired |
| `Global/Position/IsValid` | **1 record** in each log. AdvantageKit logs on change, so it never went false in 31 minutes |
| `Global/pose` inter-record gap | p50 0.020 s, p95 0.040–0.060 s; only 1 and 3 gaps above 0.5 s in 1886 s and 348 s, and the maxima are disabled periods, not dropouts |
| single-update position step | p99 0.080–0.085 m, **p99.9 0.220–0.353 m**, **max 1.162 m and 2.621 m** |
| updates implying > 6 m/s (above module free speed) | **0.291 % and 0.533 %** — roughly one every 5–7 s |

So the ranking is inverted from what was written: **jumps are the measured failure mode;
rate collapse and invalidation were never observed at all.** Randomising a nuisance that
never occurred, at ~10× the measured spread, buys a sluggish, conservative policy and no
transfer benefit — and with one week of compute that is a real cost.

Revised model, jumps first:

- **Pose jumps.** Steps drawn to match the measurement: ~0.3 % of updates imply > 6 m/s, step
  magnitude tail out to **1.2 m** with rare excursions to 2.6 m. This is the case that makes a
  naive trajectory policy command a large correction into whatever is next to it, and it is
  what §2.3's 0.35 m margin term and `pose_ok` gate are sized against.
- **Update rate: bimodal.** Nominal `U(40, 55)` Hz, matching p1–p95, plus a low-probability
  degraded mode. Not `U(5, 50)`, which put most of its mass below anything ever observed.
- **Position error.** OU, sigma 0.06–0.30 m, tau 4 s. Unchanged.
- **Yaw error.** sigma 0.02–0.09 rad. **`SensorConfig.sample()` (`belief/config.py:52-71`)
  does not jitter `ego_yaw_sigma` at all** — it jitters `ego_pos_sigma` and eight other
  fields. Add it to the update dict; without it this line is aspirational.
- **Dropouts and full invalidation.** Retained, but at low rates and explicitly labelled: *not
  observed in 31 minutes of practice logging; these ranges are priors, justified only by the
  difference between a practice-field Pi network and a competition-field radio.* If a longer
  `positionUpdateHz` history becomes available, measure them or delete them.

**Velocity error is missing entirely and it is the most action-relevant observation in the
vector.** §5.1 corrects `EgoState.pose` to the corrupted estimate and this section randomises
position and yaw error, but **nothing corrupts velocity** — `State.robot_vel` is exact in sim.
On the robot, `GlobalPosition.Velocity(kRobotRelative)` is derived from the same jumpy feed
measured above, so a single 1.16 m step produces a velocity spike of tens of m/s.
`ego_vel_body` is also the quantity §2.3's closing speed `v_k` is computed from and the anchor
for §2.5's rate limiter, so the error propagates straight into the safety condition.

**Fix, and do not do it with additive noise on ground truth:** derive the sim's observed
velocity from the *corrupted* pose using the same finite-difference / filter the robot uses,
so a jump produces the same spike with the same correlation to the position error. Independent
noise on the true velocity reproduces neither the magnitude nor the correlation.

### 6.3 Module state

- Azimuth encoder quantum: already `2*pi/4096` in `SwerveParams.steer_quantum`.
- CANcoder magnet-offset error: **+/- 0.5 deg per module, constant per episode.** This is the
  realistic recurring fault — it appears after any module service and nobody re-zeroes
  perfectly.
- Wheel-speed noise: 1% + 0.02 m/s.
- Wheel diameter: 0.088-0.090 m per episode. The measured 4.9% yaw-gain excess in §3.2
  suggests the nominal 0.089 is not exactly right, and this is a global scale error on every
  distance the robot thinks it has travelled. `docs/collection_protocol_v2.md` §3 adds a
  two-minute rolling-radius calibration that replaces this guess with a measurement.
- **Yaw gain: add `yaw_gain: Range(1.00, 1.10)` to `DR_ORDER` and apply it at the omega
  conversion.** `DomainRandomizer` (`params.py:59-71`) has no yaw-gain field, and
  `drive_gain ∈ [0.98, 1.06]` scales linear drive only — so the 4.9% discrepancy §8 admits it
  cannot explain is currently assumed away rather than randomised over.

### 6.4 Intake

The measured position jitter is 0.0006 rot 1-sigma over 407 hold plateaus — negligible, and
not worth randomising. The variation that matters is elsewhere:

- **Randomise the `wrist_model.py` rate parameters ±15%**, not the four settle times. The
  model is what the sim integrates (§2.3), so randomising derived transit times instead of the
  parameters that produce them is randomising the wrong thing. `w_down_cap` still rests on a
  *single* trace and is the weakest parameter in the set.
- **The MIDDLE setpoint: sample from {0.100, 0.150}.** It moved twice in-season
  (0.17 -> 0.15 on Mar 15 -> 0.10 on Mar 28). At 0.100 the wrist clears the trench ceiling by
  111 mm; at the March value of 0.12-0.16 the clearance falls to as little as **17 mm**. A
  policy that treats "MID is safe under a trench" as a fact is one constant change away from
  breaking the intake, so it must experience both. **And because `T_down` and `T_up` are both
  functions of this setpoint** (`intake_damage_and_trench.md` §1.3b), the sim must recompute
  them per episode from the wrist model rather than carrying constants.
- Command dead time 20-100 ms (measured 50 ms).

### 6.5 Battery

`DomainRandomizer.battery ∈ [0.85, 1.0]` scales `accel_a0` and `drive_gain`
(`params.py:70,85-89`). Extend to the observation:

- Resting voltage 11.5-13.0 V per episode.
- Load-dependent sag so the *observed* voltage tracks commanded acceleration rather than
  sitting at a constant.
- Brownout events. 39 in a single 349 s log, to a minimum of 6.79 V. If they never appear in
  sim, the policy will not learn that its own aggression causes them.
- Voltage measurement noise +/- 0.15 V.
- **Pack internal resistance ~12.5 mΩ, open-circuit ~12.57 V.** Measured for free from the 35
  extracted March competition logs by regressing per-SPARK bus voltage against summed
  mechanism current (n = 235 563, resampled to a common 20 Hz grid; bus voltage seen down to
  6.71 V, mechanism current to 327 A). Confounded — the drivetrain is TalonFX and contributes
  nothing to that sum — so treat it as a bound on `R_int` rather than a point estimate, but it
  is a far better seed than a hand-picked sag curve and it comes from genuinely depleted
  competition packs.
- **Include the climber in the load.** It draws p50 15.6 A / p95 39.7 A on the **14.1%** of
  samples where it is active across those same 35 logs — the third-most-active mechanism in
  the dataset. Excluding it from the *action* space is correct; excluding it from the *power*
  model, as all three documents did, is not.

### 6.6 Belief layer

`SensorConfig.sample()` (`config.py:46-71`) already randomises detection rate, range,
false-positive rate and catastrophic-outlier rate, all on measured ranges. Two changes:

- **Widen `p_detect_robot` far beyond the ball's range** — to `[0.5, 0.95]` rather than the
  current `0.90 x [0.85, 1.08]`. The ball figure is calibrated; the robot figure is not, and
  the randomisation width should reflect the difference in what is actually known.
- Add per-track dropout: force `valid = 0` on a random robot slot for 0.5-3 s, so the policy
  learns to act on partial rosters instead of assuming five slots are always populated.

**The camera array's angular coverage is not modelled at all, and that is the largest
unmodelled perception assumption in the document.** 232 of the 305 dims (196 fuel + 40 robots,
less the block corrections) come from the array. This section randomises `p_detect`, range,
latency, false-positive rate and outlier rate — every one of them a *scalar* — and does not
touch geometry. The established camera work on this project found a **±16° blind wedge dead
ahead at all ranges** (4 × 83° cannot close the ring) and that **revisit rate, not FOV, is the
binding constraint**. A belief layer that is azimuthally uniform in sim and blind straight
ahead on the robot is exactly the trapdoor the governing rule forbids — and it is blind in the
direction the robot drives and intakes.

Two things to do, in order of cost:

- **Cheap and mandatory: say so.** Add to §1.11/§1.12 that coverage is modelled as
  azimuthally uniform, that the real array has a ±16° forward blind wedge, and that this is
  the largest known sim-real perception gap. An acknowledged gap can be ablated against; an
  unacknowledged one cannot.
- **Better: model the geometry.** Per-camera FOV and mounting yaw, so the blind wedge and the
  per-azimuth revisit interval fall out. Add **revisit interval** (not just `latency_s`) to
  the §6.1 latency table — a track refreshed every 550 ms behaves nothing like one refreshed
  every 40 ms with the same latency.

**And say what the other five robots DO.** Nothing in any of the three documents specifies the
opponent or ally model. Forty dims are ally/opponent tracks; the damage model is explicitly
extended from robot-on-robot to everything; "the retracted position exists to survive defence"
is the stated rationale for the TOP pose; and §2.3's shield never considers a robot occupying
the trench. **Static or replayed opponents produce a policy that drives through them and never
learns the defence case the intake-damage term exists for**, and this is the one gap that no
amount of log mining or practice time closes — it is discovered on the field.

**Decision for v1: scripted heuristic opponents** (drive toward the nearest fuel, or toward
the ego robot when within 3 m, with a randomised aggression scalar), one scripted ally on the
same policy, and a **self-play ablation** if time allows. If that is too much and they end up
static, say so loudly in §4 and treat the 40 robot dims as **untrained**, not merely untrusted
— an untrained block should be ablated out, not carried.

---

## 7. Where I disagree with the stated direction

1. **"Probably not raw sensor data" is the wrong cut.** Module azimuth, module wheel speed
   and battery voltage are raw sensor data and all three belong in the observation. The
   useful distinction is not raw-versus-processed but *does the real robot know this as
   accurately as the sim does*. By that test, raw module azimuth (Tier A, already logged) is
   safer than the processed opponent-robot tracks (Tier C, uncalibrated detector).

2. **Emit a velocity trajectory, not a pose path.** The FSD framing is right about horizon
   and replanning and wrong about the output type for this robot, because the only pose
   tracker available (`PPHolonomicDriveController`, gains at `PathPlannerConstants.java:109-111`)
   is unvalidated and would become an unmodelled loop between the policy and the wheels.

3. **The intake action must include the roller implicitly, never as a separate control.**
   The hardware couples them in a single code branch. An independent roller action lets the
   policy learn to intake with the wrist up, which the robot cannot do.

4. **The trench timing in the brief is optimistic by roughly 2x and the constraint is
   harder than stated.** MID->TOP settles in ~2.13 s, not 1.12-1.44 s (those are 10-90% rise
   times) — 8.2 m of committed travel at 4.12 m/s, not 4.6-5.9 m. Worse, interference is
   non-monotonic, so an aborted raise (`u = 0.282`, 0.614 m) fouls *harder* than a completed
   one (`u = 0.338`, 0.594 m). This has to be a hard action mask. It cannot be a penalty
   term. **And the recovery direction was also optimistic**: `T_down` is 0.75 s, not the
   0.513 s that circulated (§2.3).

5. **Ball count must not be observed as ground truth.** It is provably unobservable on the
   robot — three independent negative tests over 1420 s — and it is the most natural thing
   in the world for the sim to hand over for free. If only one recommendation in this
   document survives, it should be this one.

6. **Opponent tracking is the largest risk in the observation, not the largest win.** Forty
   dims, 12.8% of the vector, resting on `p_detect_robot = 0.90` — a guess in a config
   calibrated for a different detector. Train an ablation without it.

7. **Run the policy at 25 Hz, not 50 Hz.** The trajectory formulation makes the control rate
   and the decision rate independent, which buys inference headroom on the Jetson and forces
   latency to be explicit rather than hidden in a one-tick assumption.

8. **Two encoder bugs will corrupt training silently if not fixed first** (§5.2): the
   alliance mirror does not negate yaw rate, and yaw rate is normalised by `pi` instead of
   `max_omega`. Both are one-line fixes and both are the sort of thing that shows up as
   "the policy just does not like turning" three weeks later. The mirror problem is broader
   than those two lines — the full per-block rule, including the **action**, is in §5.2, and
   it must be enforced by the two property tests stated there.

9. **Grade sources by record count, not by whether the code computes them.** Applying that
   test found score/points (no topic at all), the opponent hub one-hot (fabricated),
   `ego_pose_quality` (single-record channels) and every mechanism current channel. All four
   were previously graded as available. This is a process point, not a defect list: the same
   audit needs re-running against whatever the next practice session actually produces.

---

## 8. What I could not verify

- **Inference, transport and end-to-end bridge latency are unmeasured.** The §6.1 ranges are
  estimates. Measuring them requires no field time and should happen before any training run
  that claims transfer.
- **The robot detector has no measured ROC**, at any range, in any lighting. Everything in
  §1.11 inherits that.
- The 4.9% excess of measured yaw gain (-7.975) over the derived `-pi/L` (-7.605) is
  attributed above to drive-loop over-delivery against the nominal 0.089 m wheel diameter.
  That is the most plausible explanation, not a demonstrated one — separating it from a
  wheel-diameter error needs the distance-versus-ground-truth check that no log supports.
- **The sign inversion's effect on autonomous is untested.** `PathPlanner` feeds
  `ChassisSpeeds` straight into the same inverted path (`PathPlannerSubsystem.java:64`), so
  every existing auto has been running with rotation inverted and scaled 2.42x. The
  holonomic controller's heading loop would have to be fighting this continuously. Neither
  August log contains autonomous, so I could not check what that actually looks like — but
  it is worth a look before anyone "fixes" the library and wonders why the autos change.
- Whether the real robot crosses BUMPs with the intake at BOTTOM. Geometry says it
  interferes (crest 0.165 m against intake z from -0.020 m). This decides a real behavioural
  difference and is question 2 of the six consolidated in
  `docs/intake_damage_and_trench.md` §8.1.
- **The robot has never been weighed.** `RobotParams.mass = 57.0`
  (`pwrdrive/config/models.py:130`) is a guess. Every force, traction, push-force and impact
  threshold in this project scales with it linearly, and §2.5's coupled projection bound is
  expressed in acceleration precisely so it does not — but the *traction* half of that bound
  (`mu*g`) does. `docs/collection_protocol_v2.md` §3 adds a 60-second pre-flight weigh.
- **`max_decel = 8.1` and `max_alpha_decel = 26.4` are unidentified**, despite their
  "measured p95" comments, and §2.5 uses them as hard action-space bounds. Closing this needs
  the IMU acceleration channel (`collection_protocol_v2.md` §0.2c) plus M1's braking half.
- **Opponent behaviour in sim** is specified in §6.6 as a decision, not as something measured.
  It is the one gap no log and no practice session closes.
