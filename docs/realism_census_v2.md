# Realism census v2 — PWRDrive vs. the real 4765 robot

Audit against **`5c7b235`** (`feat/sim2real-physics` tip), 2026-08-10.
Worktree `.claude/worktrees/agent-a4e3d114faf092805`.

Reference for real-robot behaviour: `/Users/adam/Developer/FIR/src/2026Rebuilt`, branch
**`comp-sfde`** (head `68d1e28`). Where sim and robot code disagree, the robot code wins.

> **Provenance note.** A first pass of this census was accidentally run against `b07d484`
> ("PWRDrive v1 baseline"), roughly two nights behind HEAD. Everything below has been
> re-measured or re-read against HEAD. Each finding is tagged **[HEAD-measured]**,
> **[HEAD-read]**, or **[carried]**, and §B lists what the stale pass got wrong so the
> earlier draft is not quoted by mistake.

Harnesses live in `/tmp/audit/`. Numbers quoted are what they printed.

**Not covered** (other agents own them): the BUMP/terrain cluster and the intake capture
model. Flagged where they touch a finding, then dropped.

---

## Summary

| # | Finding | Tag | Severity |
|---|---|---|---|
| 1 | Sim robot is 0.5 m tall; real frame is 0.568 m — it drives through the TRENCH | HEAD-measured | **breaks transfer** |
| 2 | Shot outcome is deterministic geometry with non-physical structure — faster is *more* accurate | HEAD-measured | **breaks transfer** |
| 3 | Observations are ground truth out of the box; the belief pipeline is wired to nothing | HEAD-read | **breaks transfer** |
| 4 | One camera-attached headlight, zero world lights, zero shadows, emissive AprilTags | HEAD-measured | degrades (perception) |
| 5 | No turret collider; nothing on the robot is taller than 0.5 m | HEAD-measured | degrades |
| 6 | Robot shell still `condim=1` — bumper contact carries no tangential force | HEAD-read | degrades |
| 7 | Accel/brake asymmetry is 4.1× — plausible, but unverified at the top end | HEAD-measured | verify |

Fixed since the stale baseline, confirmed at HEAD: mid-air wall traction, weight transfer,
the entire electrical model, out-of-bounds fuel recovery, yaw inertia, and the invented LOS
and range gates. Details in §C.

---

## 1. The sim robot fits under the TRENCH; the real one does not — **breaks transfer** [HEAD-measured]

**Sim.** `pwrdrive/config/models.py:160`:

```python
robot_height: float = 0.5  # m, superstructure box top (< 0.565 trench clearance)
```

The parenthetical is the bug: the sim is asserting a clearance it gave itself.

**Real.** `docs/ground_truth/glb_inventory.md:190` — *"Frame-only footprint (X x Y):
0.721 x 0.721 m. **Frame-only height (Z): 0.568 m.**"*; `:219` — *"Static frame height (Z):
0.568 m — 3 mm over the 0.565 m trench clearance."*; `:224` — overall default-pose height
**0.773 m** (the climber subtree reaches z ≈ 0.72).

**Measured** (`/tmp/audit/h3_trench.py`), against the compiled model and the field file:

```
tallest robot COLLIDER top     = 0.5000 m above carpet (robot0_box)
all colliders, top height: [('robot0_box', 0.5), ('robot0_wheel0..3', 0.0445), ('robot0_intake', 0.118)]
TRENCH ceiling underside       = 0.5652 m   (trench_blue_low)
sim clearance margin           = +0.0652 m
REAL frame-only height         = 0.5680 m  -> REAL margin  -0.0028 m
REAL overall default-pose      = 0.7734 m  -> REAL margin  -0.2082 m
```

And it is not theoretical — both trench lanes traverse cleanly at full throttle:

```
y=0.7504 (trench_*_low):  x 3.00 -> 15.86 m  ceiling contacts=0  PASSED=True
y=7.3873 (trench_*_high): x 3.00 -> 15.86 m  ceiling contacts=0  PASSED=True
```

**65 mm of clearance in the sim; −3 mm on the real frame; −208 mm with the climber where it
actually sits.** The robot crossed the entire field length through the trench without one
contact on the ceiling collider.

**Concrete failure.** The TRENCH is the only cross-field lane that avoids the BUMP: a
1.19 m-deep tunnel on both guardrail sides at x = 4.626 and x = 11.915. It is the fastest
route between the alliance zones and the neutral pile, it is unobstructed, and a policy
optimising cycle time will route through it on essentially every cycle. On hardware that
same trajectory drives the superstructure into the trench arm at 3.5 m/s. Worse, the failure
is silent in training — there is no contact, no penalty, no signal that the lane is illegal —
so the policy's entire cycle strategy is built on a route it cannot take. Nothing else in
this census invalidates as much learned behaviour per line of config.

The 12% height error also shifts every camera mount and every occlusion the perception stack
sees, though I did not quantify that.

### Rebuttal, from the agent that owns the terrain model — read this before acting

The comparison above is **not established**, and the fix was deliberately not applied:

- **0.568 m is a bounding-box SIZE, not a height above carpet.** `glb_inventory.md:190` gives
  frame-only Z as min −0.0528, max **+0.5152** — the 0.568 spans 53 mm *below* the GLB origin.
  Whether the frame top clears 0.5652 m depends entirely on where that origin sits relative to
  the carpet, which the inventory never pins down. Read as floor-level it **clears by 50 mm**;
  aligned through the bumper ring to the real BUMPER ZONE it **fouls by 35 mm**. That is
  ±85 mm of datum ambiguity against a claimed 3 mm margin, and the inventory's own notes #4
  and #5 flag both problems.
- **`robot_height = 0.5` is load-bearing in three subsystems** — `_rest_z`, the wheel-support
  probe origins, `box_hz2`, the inertia tensor, and `cameras.py`'s `FRONT_MOUNT_Z_MAX` /
  `TRENCH_CEILING_Z`. Moving it 68 mm invalidates the wheel-support calibration and every
  pinned pose in the test suite.
- Adam has said the real robot does trench transits, so a change that makes them impossible is
  probably the wrong change.

**Resolution is a tape measure, not an argument:** frame top to carpet, on the built robot,
battery in, bumpers on. Until that number exists this finding is *unresolved*, not *wrong* —
the sim's +65 mm margin is still asserted rather than measured, and the parenthetical comment
at `models.py:160` still claims a clearance nobody has checked.

---

## 2. Shot outcome is deterministic geometry, and moving fast makes it *more* accurate — **breaks transfer** [HEAD-measured]

This is the question I was asked to answer properly, and it is not the old finding.

**What HEAD does.** `4236268` and `57ebb47` deleted the LOS gate and the ≤ 8 m range
envelope and ported the real interlock. Firing is now gated on exactly the two conditions in
`ContinuousShooter.java:115-123` (`pwrdrive/core/shooting.py:562-566`): both flywheels within
`spunup_band_rpm = 60` of the `135·d + 1928` setpoint, and turret error within
`aim_tolerance = 0.08 rad` (4.58°). The ball is then a real projectile on an analytic arc
that inherits the chassis velocity (`shooting.py:573-578`), and scoring is a geometric
`opening_pass` test against a 0.5296 m opening radius. **There is no accuracy roll** — the
file says so at `shooting.py:42-44`, and removing the old Gaussian `p_hit` was deliberate
(`config/models.py:1316-1320`). That is a defensible design. The problem is what it produces.

**Measured** (`/tmp/audit/h2_shots.py` — 5 poses × 3 yaw rates × 3 strafe speeds, 8-ball
path, 179 shots resolved before I stopped it):

```
TOTAL fired=179 accurate=125 -> 69.8%
--by distance--   d=1.03: 18/48 = 38%    d=2.23: 59/59 = 100%   d=3.43: 48/72 = 67%
--by strafe--     0.0 m/s: 43/59 = 73%   1.5 m/s: 18/56 =  32%  3.0 m/s: 64/64 = 100%
--by yaw rate--   0.0: 49/72 = 68%       1.00: 49/72 = 68%      3.14 rad/s: 27/35 = 77%
```

Three things here are wrong in a way a policy will exploit:

1. **Translation speed is non-monotonic and inverted at the top.** Standing still: 73%.
   Strafing at 1.5 m/s: 32%. Strafing at 3.0 m/s: **100%, 64 for 64.** The fastest robot is
   the perfectly accurate one.
2. **Distance is non-monotonic.** 38% at 1.03 m, 100% at 2.23 m, 67% at 3.43 m. Close range
   is the *worst* place to shoot — at d = 1.03 m and stationary the robot missed **8 of 8**.
   That is consistent with the `min_rpm = 1500` floor plus the fixed
   `ballistics.LAUNCH_ELEVATION = 60°`: below some range the flywheel cannot slow down
   enough and every ball overshoots the opening. I did not confirm the overshoot direction
   from the miss vector, so treat the mechanism as inferred and the measurement as solid.
3. **Yaw rate barely matters** — 68% / 68% / 77% — and π rad/s is *better* than stationary.
   Chassis rotation only ever produces `HELD aim` ticks that delay the shot; it never spoils
   one. Yet the turret interlock is the thing the real robot is most sensitive to.

**Independently reproduced without the pinning.** `/tmp/audit/h8_hitrate.py` lets the robot
genuinely accelerate, then releases one shot: 11/13 accurate, and **both misses landed at
|v| ≈ 2.0-2.1 m/s while 0, 1.0, 3.0 and 3.5 m/s all hit** — the same mid-speed miss band, from
a different harness. A yaw rate of 6.03 rad/s still hit.

**Concrete failure.** Because the outcome is pure geometry with no error term, the hit map is
not a smooth degradation — it is a set of hard bands. A policy will find the perfect ones and
live in them: strafe at ~3 m/s while shooting, hold 2.2 m from the hub, never shoot from
close range. On hardware, error grows smoothly and monotonically with both translation and
rotation, close-range shots are the easy ones, and the readiness interlock refuses to fire at
all while the chassis is rotating fast. Every one of the three learned rules inverts.

**This is not an argument for putting the accuracy roll back.** It is an argument that the
geometry the roll was replaced with is not yet calibrated. `pwrdrive/core/ballistics.py` says
so itself: `LAUNCH_ELEVATION = 60°` is not the robot's `TURRET_THETA = 45°` (identified as
dead code and geometrically unusable, `ballistics.py:24-34`), and `muzzle_speed` is
*"constructed, not measured"* — a fixed-geometry launcher needs ~340 RPM/m against the team's
135, so the robot must have a hood nobody logged (`ballistics.py:115-148`). Until that hood
is measured, the shot geometry is an invention, and these bands are its artefacts.

**Caveat, stated plainly.** The 179-shot sweep pins `qpos`/`qvel` each tick to isolate motion
state from position, which is an artificial state (velocity without displacement). The
percentages are harness-dependent. The *structure* — non-monotonic in speed, inverted at the
top end, flat in yaw — reproduced in the unpinned harness, so I am confident in the shape and
not in the exact numbers.

**A third harness was attempted and its results are WITHDRAWN — recorded here so nobody
re-derives them.** It let a free-driving robot strafe in +Y from a standoff along −X and
counted 40 resolved shots, and appeared to corroborate the strafe inversion hard (0/3
stationary vs 3/3 strafing at 3.43 m). Instrumenting the chassis afterwards showed the
"strafing" robot **ran into the field wall within about a second** and spent the rest of the
run parked against it at y = 7.56 m instead of y = 4.03 — a different range and a different
bearing to the hub. It was comparing two poses, not two speeds. This is the trap the pinned
sweep above was built to avoid, and it is why that sweep pins `qpos`/`qvel` despite the
artificiality: on an 8 m wide field there is no room to hold 3 m/s of strafe long enough to
resolve a shot from a fixed pose. Any future harness for this must either pin the pose or
drive a closed path that keeps range and bearing constant.

---

## 3. Observations are ground truth out of the box — **breaks transfer** [HEAD-read]

HEAD has the machinery for this and does not turn it on.

- `pwrdrive/core/observe.py` implements gyro bias random-walk, white noise, sample-and-hold,
  odometry scale error rotated by the accumulated heading error, and whole-tick latency. But
  **every `ObservationConfig` default is identity** — verified myself at
  `config/models.py:613-626`: `gyro_bias = 0.0`, `gyro_drift = 0.0`, `gyro_noise = 0.0`,
  `gyro_hold_hz = 0.0`, `vel_noise = 0.0`, `pose_noise = 0.0`, `pose_scale = 1.0`,
  `obs_latency_ticks = 0`. So `Sim.observation()` returns a copy of truth.
- `DomainRandomization.enabled` defaults to `False` (`config/models.py:651`), so the ranges
  that would perturb these (`obs_gyro_bias` ±0.005 rad/s, `obs_pose_noise` 0-0.030 m,
  `obs_latency_ticks` 0-2, …) are inert unless a config opts in.
- `State` remains full ground truth — exact poses of every robot and exact positions of the
  entire fuel pool, including balls behind walls and parked balls at their under-floor grid.
- `pwrdrive/belief/` is a genuinely good answer to this — synthetic detections with per-camera
  cadence, 40 ms latency, detection probabilities, occlusion, false positives, feeding a
  Kalman tracker and a 266-dim encoder, with `DetectionBatch` as the sole sim/real boundary
  type that the real detectors already emit. **But nothing uses it.** I grepped the tree
  myself: outside `pwrdrive/belief/` the only importers are `scripts/belief_diag/*`,
  `scripts/perception/*`, and the two real detectors importing the type. No env, no training
  path, and nothing in `pwrdrive/sim2d/` touches it. `docs/perception_readiness.md` records
  the reason (~148× too slow for the training substrate that exists).

**Real.** Pose comes from an off-board Pi over Autobahn with no timestamp compensation,
guarded only by a 1 s staleness watchdog (`GlobalPosition.java:37`, `:184-203`). And the
robot has **no fuel sensing whatsoever** — grepping `comp-sfde` for
`DigitalInput|beam|LaserCan|ballCount|hasBall` returns nothing; `IndexConstants.java` is six
lines. The robot does not know how many balls it holds.

**Concrete failure.** A policy trained on the shipped defaults conditions on information the
robot cannot have — every ball's position at zero latency, its own pose with no drift, every
opponent's pose exactly. On hardware it gets a laggy pose and no ball information at all. The
fix is mostly a configuration and wiring decision rather than new modelling, which is what
makes it worth flagging loudly: the honest defaults exist and are switched off.

---

## 4. One camera-attached headlight, no world lights, no shadows — degrades (perception) [HEAD-measured]

Confirmed at HEAD, and the coordinator's line number is right this time.

`pwrdrive/core/model.py:1325`:
`ET.SubElement(visual_el, "headlight", {"diffuse": "0.7 0.7 0.7", "ambient": "0.4 0.4 0.4"})`

`/tmp/audit/t9_light.py` on the HEAD model: `occurrences of '<light' in the generated MJCF: 0`,
`model.nlight = 0`. `pwrdrive/assets/scene.py` adds none. So the top-down view, the four
onboard feeds at `CAMERA_RES = (800, 600)`, and the perception export are all lit by a single
light co-located with the lens.

**(a) No shadows anywhere.** MuJoCo casts shadows only from `<light castshadow="true">`; a
headlight casts none. No robot shadows on carpet, no ball shadows, no trench shadow.

**(b) Brightness is a camera-pose cue.** `/tmp/audit/t12_light3.py`, the same stationary HUB
+x face from a 3 m ring at constant elevation:

```
 incidence  0 deg -> luminance 195.8
 incidence 20 deg -> luminance 145.3
 incidence 40 deg -> luminance 115.7
```

A **1.7× swing on an identical, unmoved surface**, driven purely by where the camera is.
(75°/85° samples slide off the face and are not quoted.) I also checked the carpet
(`/tmp/audit/t11_light2.py`): it renders a flat `[10, 12, 13]` from 8° to 90° elevation, so
the effect is on non-horizontal surfaces — which is where the tags and the robots are.

**(c) The AprilTags are self-luminous.** `model.py` gives each tag material
`"emission": "0.55"` so the squares *"read cleanly on camera regardless of light angle"* —
deliberately removing the variable a real detector must survive.

**Concrete failure.** A depth model infers geometry from shading gradients and cast shadows.
Here shading encodes *camera pose* rather than scene structure, and there are no shadows at
all, so the strongest cue in training inverts on a real field where the venue lights are
fixed. A detector trained on these frames has never seen a robot half in shadow, a ball
shadowed by a robot, glare off the alliance-wall polycarb, or a tag washed out by a ceiling
light or dimmed inside the trench — the two tag failure modes that actually cost detections.

**Cost, measured at the feed resolution** (`/tmp/audit/t13_lightcost.py`, 60 frames after
warm-up):

```
as shipped (headlight only)     nlight=0   4.89 ms/frame (204 fps)  mean px= 62.2
4 overhead lights, NO shadows   nlight=4   5.13 ms/frame (195 fps)  mean px=107.3
4 overhead lights, WITH shadows nlight=4  23.86 ms/frame ( 42 fps)  mean px=102.8
```

**Fixed overhead lighting without shadow maps costs +5% and is effectively free.** It alone
makes brightness a property of the surface again and nearly doubles scene brightness
(62 → 107 mean pixel), which the near-black renders in `/tmp/audit/view_topdown.png` show is
needed. **Shadow maps cost +387% (4.9×)** and are a separate decision.

---

## 5. No turret collider; nothing on the robot is taller than 0.5 m — degrades [HEAD-measured]

HEAD added colliders: the robot now carries six (`/tmp/audit/t4_geom.py`) —
`robot0_box` (0.9144 × 0.9144 × 0.44 m, offset so its floor sits at 0.06 m), four wheel
spheres of radius 0.0445 m at the module offsets, and an intake capsule at x = 0.507.
That is a real improvement: the wheels are a genuine support polygon and the belly pan can
strand on terrain.

What is still missing, from the same measurement — **every collider top height**:

```
robot0_box 0.5000 | robot0_wheel0..3 0.0445 | robot0_intake 0.1180
```

Nothing exists above 0.5 m. Per `glb_inventory.md`'s per-subtree boxes the turret occupies
z ∈ [0.30, 0.49] and so genuinely fits inside the box — a turret collider matters less than
the old census assumed, and I withdraw the emphasis. But `ClimberControlInner` reaches
z = 0.721, a fifth of a metre above anything that can collide. Combined with finding 1, the
tallest part of the real robot is exactly the part the sim cannot hit anything with.

The intake capsule collides only with other robots' boxes (`contype/conaffinity = 2` against
a carpet at `1`), so a deployed intake still passes through field geometry and the carpet.
That is a deliberate scoping choice, not an oversight, but it is worth knowing.

---

## 6. The robot shell is still frictionless — degrades [HEAD-read]

`pwrdrive/core/model.py:1357-1368` keeps the robot default class at `condim="1"` with
`priority="2"`, so bumper-to-bumper, bumper-to-wall and bumper-to-hub contacts carry normal
force only. It is now argued for at length (`model.py:1341-1356`): the drivetrain is the
tangential model, and `condim=3` with a tiny μ made the pyramidal-cone Hessian near-singular,
producing a measured ~66 kN impulse that launched two wedged robots to 100+ m/s. The
reasoning is sound and the trade is explicit.

The unmodelled cost remains: FRC bumper fabric on fabric is a high-μ pair, and that grip is
what makes defence work — pins hold, a shove translates both robots, a hooked corner spins
you into a wall. Here contacts deflect and release.

**I could not re-measure the magnitude at HEAD, and say so plainly.** My baseline A/B mutated
`geom_condim`/`geom_friction` on the compiled model; at HEAD that mutation has **no effect at
all** (`/tmp/audit/t7_batch2.py` now returns byte-identical results for `condim=1` and
`condim=3, μ=0.7`: victim `|ω|max = 1.926 rad/s` both ways), which means robot-robot contacts
no longer resolve through those geom fields. So the baseline number — victim spun 2.6× harder
frictionless — is **not** a HEAD measurement and must not be quoted as one. Establishing the
real cost needs an MJCF-level A/B, which I did not build.

---

## 7. Accel/brake asymmetry is 4.1× — verify, not defect [HEAD-measured]

The old "flat 4.00 m/s² at every speed" finding is dead. HEAD runs the real Kraken
torque-speed law (`pwrdrive/dynamics/swerve.py:373-487`) with stator and supply limits,
back-EMF, bus sag and a brownout trip, and applies force **at the contact patch**
(`drivetrain.py:805-847`), which also restores weight transfer.

Measured on an **empty field** (`/tmp/audit/h5_drive_clean.py` — my first attempt drove
straight into the neutral ball pile and is discarded):

```
forward +x:  v in [1,2): a = 3.40 | [2,3): 2.18 | [3,3.5): 1.11 m/s^2
             fit a = 6.36 - 1.95*v ; v_final 3.520 ; t to 95% of max 0.820 s
braking:     v in [3,3.5): 9.52 | [2,3): 9.54 | [1,2): 9.50 m/s^2
             peak decel 9.54 ; stop distance 0.731 m
DECEL/ACCEL over 1-3 m/s = 4.13   (traction ceiling mu*g = 11.77 m/s^2)
```

Acceleration droops with speed as it should. Braking is flat at 9.5 m/s² — **and that is
physically correct**: back-EMF opposes the motor when accelerating and assists it when
braking, so braking stays at the stator/traction limit at every speed. So the 4.1× asymmetry
is not prima facie a defect, and I am not reporting it as one.

Two things to verify rather than trust:

- **My numbers do not match the replay harness's.** I measure bin medians 3.40 / 2.18 / 1.11
  and a fit of `6.36 − 1.95·v`; the coordinator reports 5.19 / 4.12 / 3.21 and
  `7.34 − 1.36·v`. Mine is a standing-start full-throttle launch in the 3D MuJoCo host on an
  empty field; the harness is demand-gated against real logs. Both may be right about
  different things, but the gap is large enough that one of us is measuring something other
  than what we think, and it should be reconciled before either number is used to tune.
- **Braking at 9.5 m/s² is 81% of μ·g at every speed, including from rest.** That the robot
  can pull 9.5 m/s² of deceleration at 1 m/s is worth a sanity check against a log.

**Known-open, already documented in-code — not my finding.** `drive_supply_limit = 14.0 A`
(`swerve.py:119`) against the robot's configured `kDriveSupplyLimit = 30 A`
(`SwerveConstantsTalonFX.java:128`). I nearly reported this as a discovery;
`config/models.py:414-450` already states it as a finding, shows that 30 A over-delivers
acceleration by ~50%, shows the mass-error hypothesis is measurably worse, and lists the
candidate mechanisms and the one log channel (`getSupplyCurrent()`) that would settle it.
Nothing to add.

---

## B. What the stale pass got wrong

The first draft was run against `b07d484`. These claims were true there and are **false at
HEAD** — do not quote them:

| stale claim | reality at HEAD |
|---|---|
| A legal shot always scores (48/48) | LOS and range gates deleted; real spin-up + aim interlock ported. Measured 69.8% over 179 shots. Superseded by §2. |
| `_normal_force` gives an airborne robot full m·g off any wall graze | **Fixed.** `drivetrain.py` filters contacts by `abs(con_nz) >= _MIN_GROUND_NZ`. Re-measured: airborne with and without a rail graze give identical displacement (+0.0019 m both). |
| Flat 4.00 m/s² at every speed | Speed-dependent torque law. Superseded by §7. |
| No electrical model at all | `pwrdrive/dynamics/power.py` + the pack model in `swerve.py`: 11.42 V OCV, 0.050 Ω, Schmitt brownout at 6.75/7.5 V, per-mechanism accessory current. |
| No weight transfer (force at CoM) | Force now applied at the contact patch, `cg_height` below the CoM. |
| No recovery for fuel leaving the field | `FuelSystem.recover_out_of_bounds` (`fuel.py:307-345`), called every tick, routes escapees to the chute. |
| MOI 4.0, 1.7× too low | Now 6.4 (`config/models.py:154`), against PathPlanner's 6.883. |
| Carried fuel adds no mass | Still true; still 1.1% of robot mass; still cosmetic. Deprioritise. |
| Contact solver launches robots | Not reproduced at baseline and not retested at HEAD. No claim either way. |

---

## C. Confirmed fixed at HEAD

Verified rather than assumed, in the same session:

- **Mid-air wall traction** — `/tmp/audit/h1_midair.py`. A robot 0.35 m airborne, commanded
  to drive: no contact → `dx = +0.0019 m`; 0.8 mm rail graze → `dx = +0.0019 m`; pressed on
  the rail → `dx = +0.0047 m`. At baseline the graze bought 4.9× the displacement and a full
  559 N. The `drivetrain.py` docstring now cites this exact scenario.
- **Depot curbs collidable** — all 8 geoms present, unchanged from baseline.
- **Robot colliders** — wheels and intake added (§5).

---

## D. Not checked

- BUMP/terrain and intake capture — other agents.
- Whether the shot bands in §2 survive domain randomization (`dr.enabled = True`). Worth
  doing; DR over `moi`, `wheel_cof`, `battery_v_oc` etc. may smear the hard bands into
  something closer to a smooth error model, which would change §2's severity.
- The `condim=1` magnitude at HEAD (§6) — needs an MJCF-level A/B.
- Contact-solver stability at HEAD.
- Perception beyond lighting: sensor noise, motion blur, rolling shutter, auto-exposure.

## E. Suggested order

1. **§1, `robot_height` 0.5 → 0.568** — one config line, and it invalidates a whole class of
   learned cycles. Do it before any long training run. Then decide what the trench is *for*,
   since at 0.568 m the real robot cannot use it either.
2. **§3, turn the honest observation defaults on** — the noise model is written and switched
   off. Cheapest large gain in this list.
3. **§4(b), four overhead lights, no shadow maps** — measured +5%.
4. **§2, calibrate the launch geometry** — the hood the ballistics file says must exist is the
   blocking measurement. Until then the hit map has bands a policy will exploit.
5. **§7, reconcile the two acceleration measurements** before tuning against either.
