# Intake damage and trench clearance — simulator design

Every number below is either read out of the CAD/field/log data with the two scripts added
alongside this doc, or explicitly flagged as a guess with a way to measure it.

**Implementation status (2026-08-09).** §2 (geometry), §3 (damage) and the §7 config keys
are now built; §4 (the trench shield) and §5/§6 (observations, reward) are still design
only. Two deliberate deviations from §2, both measured:

* **§2.1a's single OBB is a capsule instead.** The full CAD-bbox box wedges: two
  frictionless boxes meeting corner-first pick a tilted separating axis, and a 671 N duel
  through a 30-degree normal put a 57 kg robot on its side (`up_z` -0.002) in the step-7
  single-ball wedge scenario. A capsule on the hinge axis at the roller has no corners, so
  the normal against a wall or another robot's box is horizontal; same scenario, `up_z`
  0.998. It also reproduces the measured mesh envelope (x 0.634 m, z −0.020…0.238 m at
  BOTTOM) instead of over-reaching it by the 76 mm a bbox corner adds at MIDDLE.
* **§3.2's severity is accrued per tick, not emitted at episode close.** `severity(J)` is
  monotone in `J`, so crediting the delta each tick totals to the same number while keeping
  the signal live for a consumer that never sees the robot back off. The `INTAKE_IMPACT`
  event still fires once per episode, at onset.

The trench (§2.1b) is analytic as specified, and additionally ARRESTS the robot at its
pre-tick pose — a strike is an intake catching on a steel arm, and a robot that sails
through with the intake up would not be modelling the constraint at all.

New analysis scripts (mine, safe to re-run):

```
uv run python scripts/mechanism/wrist_envelope.py --n 449     # CAD wrist swept AABB vs joint angle
uv run python scripts/mechanism/wrist_transit.py /Users/adam/Downloads/2026-08-08_16-55-54.wpilog
uv run python scripts/mechanism/trench_shield_v2.py           # keep-out geometry / masked-area
uv run python scripts/mechanism/wrist_model.py                # the one wrist dynamics model
```

`trench_shield.py` (the original) is superseded by `trench_shield_v2.py` and kept only so
the §4.3 comparison table can be regenerated. Do not read its numbers as current.

**Revision note (2026-08-09).** This document previously carried `T_down = 0.513 s` as the
safety-critical constant, taken from n = 6 MID↔TOP round trips in one August wpilog. That
number is **not a maximum** and the control-barrier argument in §4.2 consumed it as one.
The 35 already-extracted March revlogs give 29 further descents at 100 Hz; the worst is
0.57 s from motion onset, ~0.66 s from command, 29% above the old figure. §1.3, §4.2, §4.3
and §7 are rewritten around the corrected value and a materially different shield design.
Sections not listed as revised are unchanged.

---

## 0. Current state — verified, plus two drifts worth fixing

Confirmed as described in the task:

* The robot collider is one box, `robot{i}_box`, spanning the full superstructure
  (`pwrdrive/core/model.py:485` `box_hz = rp.robot_height / 2.0`, geom emitted at
  `model.py:515`). It always clears the trench.
* The intake wrist is a massless, non-colliding visual mesh —
  `_add_robot_visual_meshes` emits every rig geom with `contype="0" conaffinity="0"
  mass="0"` (`pwrdrive/core/model.py:876-893`), and the joint body carries a 1e-6 kg
  inertial (`model.py:920-924`).
* The trench ceiling collider exists and is honest: `_build_trenches`
  (`pwrdrive/core/model.py:333-371`) puts the slab underside at exactly `ceiling_z`.
* So neither constraint is representable today.

**Drift 1 — DESIGN.md §3.4 does not match the code.** `DESIGN.md:183-185` says the
collision height is "capped at 0.56 m (`robot.collision_height` in config)". There is no
`collision_height` key anywhere in the repo (`grep -rn collision_height` returns only that
DESIGN line); the actual key is `RobotParams.robot_height = 0.5`
(`pwrdrive/config/models.py:130`). The box top is therefore 0.500 m, clearing the 0.5652 m
ceiling by 65 mm, not 5 mm. Worth correcting in DESIGN.md whether or not any of this is
built.

**Drift 2 — the sim's wrist deployed/stowed angles are swapped.**
`pwrdrive/core/model.py:100-101` sets `WRIST_DEPLOYED = -2.0`, `WRIST_STOWED = -0.05`, and
`sim.py:1097` writes those into `qpos`. Sweeping the actual CAD mesh through the rig joint
shows the opposite:

| rig joint `q` | wrist AABB in the sim robot frame | reading |
|---|---|---|
| `q = 0.00` (`WRIST_STOWED` end) | x `[+0.198, +0.634]`, z `[-0.020, +0.240]` | on the floor, 0.27 m past the frame — **deployed** |
| `q = -2.22` (`WRIST_DEPLOYED` end) | x `[-0.022, +0.287]`, z `[+0.169, +0.581]` | tucked inside the frame, 0.58 m high — **retracted** |

Cross-check: `docs/ground_truth/glb_inventory.md:227-230` records the GLB default pose as
"the intake extending ~0.27 m in front of the frame", and the CAD default pose is `q = 0`.
So `q = 0` is down/out. The two constants (and `tests/test_visual_scene.py:280-283`, which
asserts the current wiring) need to swap. Everything below assumes the corrected sense.

---

## 1. Wrist kinematics ground truth (needed by everything else)

### 1.1 Encoder ↔ rig-joint mapping — 1:1, validated three ways

`NT:.../IntakeSubsystem/WristPosition` is the SPARK duty-cycle absolute encoder in
rotations, `u ∈ [0,1)`, unwrapped as `u = v - 1 if v > 0.5 else v`. The rig joint is
`index_wrist`, revolute about local X, limits `[-2.22, +0.02]` rad
(`assets/build/robot/manifest.json`, group `index_wrist`).

**`q = -2π·u`.** Evidence:

1. Range: the encoder's commanded span BOTTOM→TOP is 0.338 rot = 121.7°; the rig limit span
   is 2.24 rad = 128.3°. Under `q = -2π·u` the commanded TOP (0.338) lands 5.5° inside the
   upper hard stop and BOTTOM (0.000) lands 1.1° inside the lower one — a believable
   mechanical fit, and the only scaling that produces one.
2. Direction: `q = 0` is down/out and `q = -2.22` is up/in (table above), matching
   `u = 0` = BOTTOM, `u = 0.338` = TOP.
3. Competition data: over all 35 extracted March revlogs the wrist duty encoder
   (SPARK CAN 34) occupies exactly three plateaus — 0.00–0.02 (18.9% of samples),
   0.12–0.16 (54.0%), 0.32–0.36 (19.1%) — i.e. the three `WristRaiseLocation` values in
   `2026Rebuilt/.../IntakeConstants.java:28-31`. Nothing between them.

Direct-drive absolute encoder on the wrist axis; `intakeWristGearingRatio = 1/80`
(`IntakeConstants.java:22`) is the motor-side reduction and does not enter this mapping.

### 1.2 Swept envelope vs the 0.5652 m trench ceiling

`uv run python scripts/mechanism/wrist_envelope.py --n 449`, AABB of all 474 033
`index_wrist.obj` vertices, transformed through the rig attachment and the `MESH_YAW`
(+90° about Z, `model.py:97`) into the sim robot frame (x forward, z above carpet):

| pose | `u` (rot) | `q` (rad) | x range (m) | z range (m) | margin under 0.5652 |
|---|---|---|---|---|---|
| BOTTOM | 0.000 | 0.000 | +0.198 … +0.634 | −0.020 … **+0.240** | **+325 mm** |
| MIDDLE (Aug setpoint) | 0.100 | −0.628 | +0.198 … +0.613 | +0.145 … **+0.454** | **+111 mm** |
| MIDDLE (March actual) | 0.145 | −0.911 | +0.198 … +0.567 | +0.169 … **+0.528** | **+37 mm** |
| **trench-safe limit** | **0.175** | **−1.100** | +0.198 … +0.548 | +0.169 … **+0.565** | **0** |
| worst fouling pose | 0.282 | −1.772 | +0.126 … +0.411 | +0.169 … **+0.614** | **−49 mm** |
| TOP | 0.338 | −2.124 | +0.007 … +0.315 | +0.169 … **+0.594** | **−29 mm** |
| hard stop | 0.353 | −2.220 | −0.022 … +0.287 | +0.169 … **+0.581** | −15 mm |

Four things fall out of this table, and they are the load-bearing facts for the whole
design:

* **The trench conflict is real and it is the intake, not the frame.** TOP fouls the
  ceiling by 29 mm; the worst point of the sweep fouls by 49 mm. The frame's own
  0.568 m vs 0.5652 m is 2.8 mm — an order of magnitude smaller and inside build
  tolerance. We should model the 29 mm and deliberately *not* model the 2.8 mm (§2.1).
* **The trench-safe wrist threshold is `u_safe = 0.175 rot` (`q = −1.100`).** Anything at
  or below this clears; anything above fouls.
* **Interference is not monotonic in `u`.** It peaks at `u = 0.282`, *before* TOP, because
  the arm swings through the vertical and then tucks back. An aborted raise can be worse
  than a completed one. A model that only checks the TOP pose is wrong.
* **The March MIDDLE setpoint left only 37 mm.** The August logs command MIDDLE at
  0.100 rot (111 mm clear), but at Central Valley the wrist actually sat at 0.12–0.16 rot,
  i.e. 76 mm down to 17 mm clear. "MID is safe under the trench" is a *setpoint-dependent* claim, not
  a structural one, and it was ~2 cm true in March. Worth telling Adam: if MIDDLE ever
  drifts above 0.175 rot the constraint silently applies to the idle pose too.

### 1.3 Measured transit timing — against the safety threshold, not against arrival

`uv run python scripts/mechanism/wrist_transit.py /Users/adam/Downloads/2026-08-08_16-55-54.wpilog`

Zero-order hold on `WristPosition`, moves segmented by `WristSetpoint` edges, timed from
the setpoint edge. "cross" = time to cross `u_safe = 0.175`; "arrive" uses the robot code's
own `kTolerance = 5°` = 0.0139 rot (`IntakeConstants.java:42`).

| move | n | cross `u_safe` (s) min/med/max | arrive ±5° (s) min/med/max |
|---|---|---|---|
| MID → TOP | 6 | **0.543** / 0.628 / 0.703 | 1.28 / 1.46 / 1.74 |
| TOP → MID | 6 | 0.489 / 0.501 / **0.513** | 0.84 / 0.86 / 0.90 |
| MID → BOTTOM | 2 | n/a | 0.68 / 0.70 / 0.70 |
| BOTTOM → MID | 2 | n/a | 0.84 / 0.86 / 0.86 |

Arrival times reconcile with the established 1.12–1.44 s / 0.66–0.72 s figures once the
tolerance is loosened (at 0.03 rot I get 1.18–1.42 s and 0.74–0.76 s); the ±5° numbers here
are stricter because they use the robot's own tolerance. No contradiction.

These six-sample August figures were the basis of the original `T_up = 0.543 s` /
`T_down = 0.513 s`. **They are superseded by §1.3b.** Both include the ~0.09 s of
command-to-motion dead time visible in the raw traces, so they are end-to-end latencies,
not mechanism-only.

### 1.3b Transit timing from the March revlogs — T_down is NOT 0.513 s

The August figures rest on n = 6 from one log. The 35 already-extracted March revlogs carry
the same duty-cycle encoder at 100 Hz and were never used for this. Segmenting on
`|du/dt| > 0.02 rot/s` over `Logs/extracted/*/intake_wrist.parquet` and timing the
`u_safe = 0.175` crossing from **motion onset** (add ~0.09 s for command dead time):

| move | n | min | median | max | max + dead time |
|---|---|---|---|---|---|
| TOP → BOTTOM (target < 0.05) | 3 | 0.07 | 0.11 | 0.46 | 0.55 |
| TOP → MIDDLE ≈ 0.11 | 4 | 0.45 | 0.46 | **0.48** | 0.57 |
| TOP → MIDDLE ≈ 0.15 | 9 | 0.44 | 0.52 | **0.55** | 0.64 |
| TOP → MIDDLE ≈ 0.16 | 12 | 0.45 | 0.53 | **0.57** | **0.66** |
| BOTTOM → TOP, time to *exceed* u_safe | 2 | 0.99 | 1.00 | 1.00 | 1.08 |
| MIDDLE 0.10 → TOP, time to exceed | 2 | 0.64 | 0.67 | 0.70 | 0.73 |
| MIDDLE 0.15 → TOP, time to exceed | 20 | **0.21** | 0.29 | 0.32 | **0.30** |

Reproduce: the segmentation above, or equivalently
`uv run python scripts/mechanism/wrist_model.py` and integrate `step()` to the crossing —
the fitted model agrees within 15% on every row (0.603 s vs 0.64 measured for
TOP→MID 0.15; 0.269 s vs 0.26 measured for MID 0.15→TOP).

Two consequences, and both change the design:

* **`T_down` depends on the MIDDLE setpoint, and the old value was 29% optimistic.** The
  descent decelerates into its target, so the closer MIDDLE sits to `u_safe = 0.175`, the
  later the crossing happens. At the March MIDDLE (0.15–0.16) the worst observed crossing
  is 0.66 s from command against a declared maximum of 0.513 s. **Design constant:
  `T_down = 0.75 s`**, which covers the worst measurement with 14% margin and the fitted
  model's worst case (0.690 s at MIDDLE = 0.16) with 9%.
* **A FORCED-LOWER must command BOTTOM, not MIDDLE.** Lowering to BOTTOM removes the
  setpoint dependence entirely and is the fastest descent available (0.55 s from command
  worst-case, model 0.49 s). We still size `T_down` at 0.75 s because the BOTTOM sample is
  only n = 3, but the supervisor should not be aiming at a target whose distance from
  `u_safe` is a tuning constant someone can change.
* **`T_up` is not a scalar and the old 0.543 s "minimum" is wrong by 1.8×.** From
  MIDDLE = 0.15 the intake exceeds the ceiling **0.30 s** after the command. Since
  `docs/policy_interface.md` §6.4 deliberately randomises MIDDLE over {0.100, 0.150},
  reporting a single `T_up` is wrong in half of all training episodes. Report it as
  `T_up(u_now)` computed from the same wrist model the sim integrates, or drop it from the
  observation. It does **not** enter the safety condition (§4.2), so this is an
  informational defect, not a safety one.

---

## 2. Geometry

### 2.1 What to build

**One new collider per robot, and one analytic test. Not two colliders.**

**(a) Intake collider — `robot{i}_intake`, an oriented box that rotates with the wrist.**

Take the `index_wrist` joint-local bbox straight from the manifest
(`assets/build/robot/manifest.json`, group `index_wrist`): local min
`(-0.0762, -0.0356, -0.4001)`, max `(+0.5981, +0.2229, +0.0355)`. That is a box with

```
half-extents  (0.3372, 0.1292, 0.2178)   m
local centre  (0.2609, 0.0937, -0.1823)  m   (joint-local, axis = local X)
```

Place it by `T_meshyaw · T_attach · R_x(q)`, exactly as `wrist_envelope.py` does. Because it
is an **OBB that turns with the joint**, not a per-angle AABB, it does not balloon at
intermediate angles.

Attach it as a geom on the **robot base body**, `mass="0"`, and rewrite its `geom_pos` /
`geom_quat` in `mjModel` once per control tick from the wrist state, before `mj_step`.
Do **not** give the wrist a real hinge with real mass:

* mass on the wrist changes the robot's inertia tensor and invalidates the drivetrain
  calibration (τ = 78 ms, a = 7.34 − 1.36|v|) that is being fitted right now in
  `pwrdrive/core/drivetrain.py`;
* a stiff position servo on a 1e-6 kg body fighting a contact is the classic MuJoCo
  blow-up. Contacts on a massless geom welded to the base route straight into the base's
  inertia, which is the physically correct destination anyway — the thing that stops when
  your intake hits a wall is the whole 57 kg robot.

The wrist rotates at ≤ ~1.5 rad/s (0.23 rot/s peak in the traces), so the tip moves
≤ 2.2 mm per 4 ms substep. No tunneling; no need for a swept collider.

**Collision mask — this part matters more than the shape.** `robot{i}_intake` must collide
with: other robots' boxes, guardrails and alliance walls, hub, tower, outpost, depot
curbs (subject to the same exclude the robot box gets, `model.py:394-407`), and trench
**legs**. It must be excluded from:

* **FUEL.** Non-negotiable. `intake.py` capture is a kinematic point-to-capsule test against
  *this very collider* at its live wrist angle, plus a calibrated per-tick roll. Letting the
  solver see the same geometry would have it physically bat balls away before capture could
  fire, and every capture-rate, jam-rate and bounce number in `IntakeConfig` would be
  invalidated. Keeping fuel on a separate collision layer is what lets the roller *reach*
  without *hitting*.
* **The carpet plane.** At BOTTOM the CAD wrist bbox bottoms at z = −0.020 m, i.e. 20 mm
  *below* the floor. Left colliding it would jack the robot up on its intake. (Alternative:
  clamp the box's lower face to z ≥ +0.005. Excluding the plane is cleaner and keeps the
  CAD dimensions honest.)
* **The four `*_ceiling` slabs.** See (b) — this is deliberate, not an oversight.
* ~~**BUMP ramps/crests, at least initially.**~~ **ANSWERED, and the exclusion is gone**
  (2026-08). The open question here was whether the real robot crosses bumps at BOTTOM.
  Adam: they cross at MIDDLE or TOP, and BOTTOM "probably damages the intake, especially
  the landing impact" — the intake is destroyed about once a competition and they cannot
  afford more. So "the robot cannot cross with the arm down" was the correct behaviour all
  along, not the objection to it. The BUMP is on the intake layer; a BOTTOM crossing takes
  26-81 contacts at up to 436 N and costs a calibrated share of the arm's life, and MIDDLE
  and TOP take zero because the front wheels are up the ramp and the pitch has lifted the
  arm by the time it is over the crest. See `docs/bump_terrain.md` §4.6.

**(b) Trench clearance — analytic, not a contact.**

Do **not** let the raised intake collide with the ceiling slab. The reason is specific and
not squeamishness: the robot is a free body resting on the carpet plane, and a 29–49 mm
interference with a rigid slab above puts it into a genuinely over-constrained squeeze
between two nearly-rigid unilateral constraints. MuJoCo's soft-constraint solver resolves
that by squirting the body sideways, chattering, or launching it. That is the "catch or
jitter" failure the task anticipates, and it is *not* worth fighting, because the physical
outcome we want to represent is not a dynamics problem. There is no interesting trajectory
after a raised intake meets the trench: the intake is destroyed.

So, each control tick, per robot:

```
z_top(u)   = wrist AABB top from the sweep table (monotone-safe: use max over [u_cmd, u_meas])
footprint  = robot bumper box, plan view
strike     = z_top(u) > ceiling_z            (0.5652, from the field TOML, not duplicated)
             AND footprint overlaps any trench ceiling slab footprint
```

On `strike`: emit `TRENCH_STRIKE(robot, slab, z_top - ceiling_z)`, latch
`robot_intake_destroyed[i] = True`, and in training terminate the episode (§6). Exact,
O(4N), deterministic, zero solver risk.

Deliberately **not modelled**: the frame's own 2.8 mm interference (0.568 m GLB vs
0.5652 m). It is inside build tolerance, Adam has confirmed the real robot passes, and a
2.8 mm rigid interference is precisely the regime where a contact solver produces garbage.
`robot_height` stays 0.5 m. Document it in DESIGN.md §3.4 as an explicit modelling
decision rather than leaving the 0.56/0.5 discrepancy sitting there.

### 2.2 Ceiling slab geometry (`scripts/mechanism/trench_shield.py`)

Read from `assets/field/rebuilt_2026.toml:157-199`. The clear opening under each ceiling:

| slab | x (m) | y (m) | size (m) |
|---|---|---|---|
| `trench_blue_low` | 4.0287 … 5.2225 | 0.1173 … 1.3835 | 1.1938 × 1.2662 |
| `trench_blue_high` | 4.0287 … 5.2225 | 6.7020 … 8.0726 | 1.1938 × 1.3706 |
| `trench_red_low` | 11.3185 … 12.5123 | 0.1173 … 1.3835 | 1.1938 × 1.2662 |
| `trench_red_high` | 11.3185 … 12.5123 | 6.7020 … 8.0726 | 1.1938 × 1.3706 |

The legs are full-height (1.0224 m) and already solid, so the only way under a ceiling is
through the clear opening.

Two consequences:

* Lateral clearance for a yaw-aligned 0.9144 m bumper is **0.352 m** total (176 mm a side)
  in the low arms, 0.456 m in the high arms. Tight but real.
* The bumper **diagonal** is 1.2932 m against a 1.2662 m low opening. **A robot yawed off
  the trench axis physically cannot fit through the low trenches**, at any intake state.
  Today that is invisible (the legs are the only colliders in play and the robot just wedges
  between them); it is worth an explicit note in DESIGN.md §3.3 because a policy that
  learns "drive through the trench" must also learn "square up first".

### 2.3 What could go wrong

| risk | mitigation |
|---|---|
| Squeeze/jitter between carpet and ceiling | Trench handled analytically; ceiling excluded from the intake collider entirely (§2.1b) |
| Calibrated capture/jam/bounce model broken by a solid intake | Exclude intake ↔ fuel (§2.1a). Add a regression test that the 24-ball settle and the capture-rate fixtures are byte-identical before/after |
| Robot jacked up on its own intake | Exclude intake ↔ carpet plane; the CAD wrist genuinely dips 20 mm below z = 0 |
| Robot can no longer cross a BUMP | Exclude intake ↔ bump initially; instrument with `BUMP_SCRAPE` and ask Adam |
| Drivetrain calibration invalidated | Intake collider is `mass="0"` on the base body; the robot's mass/MOI are untouched |
| `mjModel` mutation surprises | `geom_pos`/`geom_quat` writes must happen before `mj_step`; a dumped XML no longer reflects the live model. Note it where the mutation happens and keep the XML dump path honest by writing the BOTTOM pose |
| The 5.5°-past-TOP hard stop | The rig limit (`u = 0.353`) is *outside* the commanded TOP (0.338); do not clamp commands to the rig limit or a TOP command will read as 4% short |
| Fixed OBB is fatter than the real intake | It is the CAD bbox, conservative by construction. If it proves too fat (spurious wall contacts), split into two boxes — roller bar + side arms — from the same mesh |

---

## 3. Damage model

### 3.1 What exists and why it cannot work as written

`MechanismConfig.impact_min_force = 200.0` N (`pwrdrive/config/models.py:426`) and
`impact_front_band = 0.25` m (`models.py:431`), consumed by
`Sim._detect_intake_impacts` (`pwrdrive/core/sim.py:864-922`) and
`_in_intake_region` (`sim.py:925-939`). Per tick it walks `data.contact`, keeps pairs where
**both geoms are robot boxes**, takes `|mj_contactForce()[0]|`, and if it exceeds 200 N and
the point sits in the victim's front band, bumps `robot_intake_impacts[i]` and emits
`INTAKE_IMPACT`.

The shape is right. Three things make it unusable for Adam's requirement.

**(i) The threshold is below the free-contact regime, by 3.4×.** A robot pressing into a
wall generates a *sustained* contact force equal to the drivetrain's traction cap:
`wheel_cof · m · g = 1.2 × 57 × 9.81 = 671 N` (`models.py:211`, `drivetrain.py:310`), rising
to 2684 N under the transient normal ceiling (`traction_normal_ceiling = 4.0`,
`models.py:229`). So *leaning on a wall at walking pace* reads 671 N and would emit
`INTAKE_IMPACT` every tick, forever. Adam's requirement — "contact with walls while
intaking must remain FREE" — is violated at the current threshold by a factor of 3.4.

**(ii) Force is the wrong quantity.** `mj_contactForce` returns the solver's constraint
force, which depends on `solref`/`solimp` and on the substep size. Peak force is not a
stable physical observable across a timestep change. Impulse (`∫F dt`) and closing speed
are.

**(iii) It is robot-on-robot only.** `np.isin(g1, box_set) & np.isin(g2, box_set)`
(`sim.py:888-891`) discards every wall, hub, tower and trench-leg contact. Adam's stated
hazard is "smashing the intake into anything".

### 3.2 Proposed form

Severity should be a function of **closing speed at contact onset** (the honest impact
discriminator, solver-independent) **gated by accumulated normal impulse** (which separates
a glancing tap from a full-body slam). Both, not either.

Per contact *episode* — a run of consecutive ticks in which the same geom pair is in
contact, on the `robot{i}_intake` geom, in the intake region:

```
v_n   = closing speed along the contact normal on the FIRST tick of the episode  [m/s]
J     = Σ_ticks |mj_contactForce()[0]| · dt_substep    over the episode          [N·s]
J_min = m_eff · v_free            (m_eff = 57 kg vs field, 28.5 kg robot-on-robot)

severity = 0                                        if v_n <= v_free  or  J <= J_min
severity = ((v_n - v_free) / (v_ref - v_free))^2 · min(1, J / J_ref)   otherwise, clipped to [0,1]
```

Squared in speed because energy, not momentum, breaks aluminium. `severity` is a unitless
[0,1] number; the episode emits one `INTAKE_IMPACT(victim, other_geom, v_n, J, severity)`
event on close, plus `robot_intake_damage[i] += severity` as a float accumulator alongside
the existing int counter (keep the counter for schema stability; add the float in a new
state schema version).

Emit at episode **close**, not per tick. That alone removes the "leaning on a wall emits
forever" pathology, independent of thresholds.

### 3.3 Constants

| symbol | value | provenance |
|---|---|---|
| `v_free` | **1.2 m/s** | Grounded. `IntakeConfig.capture_v_good = 1.1 m/s` is the top of the full-rate capture band and `jam_slow_v = 0.45 m/s` the bottom (`models.py:349,354`), both fitted to Adam's description of intaking feel. Setting `v_free` just above `capture_v_good` makes the *entire useful intaking approach band free by construction*. This is the number I am most confident in, because it is derived from an already-calibrated model rather than invented. |
| `J_min` | **68 N·s** vs field, 34 N·s robot-on-robot | `m_eff · v_free`. Derived — and it inherits an **unmeasured mass**: `RobotParams.mass = 57.0` (`pwrdrive/config/models.py:130`) is a guess, never weighed. Every impulse threshold here, and the 671 N traction figure in §3.1, scales linearly with it. Weighing the competition-configured robot on a bathroom scale is a 60-second, zero-robot-time pre-flight item (`collection_protocol_v2.md` §3) and it is the cheapest correction in this document. |
| `v_ref` | **3.0 m/s** — **GUESS** | Saturation speed: 68% of the measured 4.41 m/s top speed. Nothing in any log measures where the intake breaks. See §3.4 for how to replace it. |
| `J_ref` | **171 N·s** — **GUESS** | `m · v_ref`. Derived from the guess above, so it inherits its uncertainty. |
| `front_band` | **keep 0.25 m** | The deployed intake reaches x = 0.634 m against a 0.4572 m bumper half-length, i.e. 0.177 m proud of the bumper (`wrist_envelope.py`). 0.25 m covers it with margin. Once `robot{i}_intake` exists as a real geom, `_in_intake_region` should be *replaced* by "is one of the two geoms the intake geom", which is exact and cheaper than the band test. |

### 3.4 The one number I cannot ground, and how to get it

`v_ref` is a guess. The team has never instrumented an intake failure and no log contains
one. Three routes, cheapest first:

1. **Ask Adam directly.** "At what approach speed does hitting the wall with the intake
   down start doing damage — is 2 m/s fine? 3? has it ever broken?" One sentence replaces
   the guess. Given ~1 week and scarce robot access this is by far the best value.
2. **Back-drive current, from data we already have.** Filtering the 35 extracted March
   revlogs for the intake wrist (SPARK CAN 34) while it is *commanded stationary*
   (`|duty_vel| < 0.02`) gives median hold currents of 0.26 A (TOP), 0.70 A (MID),
   0.37 A (BOTTOM) — but peaks of **74 A at TOP and 80 A at MID**, against a 20 A smart
   limit (`intakeWristCurrentLimit`, `IntakeConstants.java:21`); the overall wrist peak is
   125 A. A stationary wrist drawing 4–6× its command limit is being back-driven by an
   external load. Reflected through the 80:1 reduction over the ~0.40 m arm, 80 A is
   **≈155 N of tip load with a NEO 550 (kt ≈ 0.0097 N·m/A) or ≈290 N with a NEO
   (kt ≈ 0.0181)**. These are loads the mechanism **survived** — an upper bound on "free",
   not a lower bound on "breaks", and only valid if the 80:1 stage is back-drivable at all.
   *I do not know which motor is on CAN 34*; the revlog metadata does not record it
   (`Logs/extracted/*/meta.json`). Ask Adam, and the bracket collapses to one number.
   Command: see §7.
3. **Measure it.** One practice-session drill: intake down, drive squarely into the
   alliance wall at 1, 2, 3 m/s, record `WristPosition`, wrist current and chassis speed.
   Three runs, under two minutes of robot time. Look for the speed at which
   `WristPosition` moves without a setpoint change (the arm deflecting).

Until one of those lands (3.6 has what is in use now), ship `v_ref = 3.0` and put it in config with a comment saying it
is unmeasured. Do not bury the guess in code.

### 3.5 Also fix, while in there

* Drop the both-geoms-are-robots pre-filter (`sim.py:888-891`); replace with "one geom is an
  intake geom". Same vectorised shape, now covers walls/hub/tower/legs.
* Gate on the actual wrist position, not the derived `intake_active` flag. Today
  `deployed` is inferred as "intaking or holding fuel" (`sim.py:1096`); once the wrist is a
  commanded state (§4.1) the gate is `u < u_safe`, and a *retracted* intake should be
  correspondingly harder to damage — which is the entire point of having a TOP position.

### 3.6 As built: what a hit does, how often it breaks, and what a break does

This replaces the constants of 3.3. `match.rules = "old"` keeps those, with the impulse read from the
last physics step of a tick, and an intake that works on when destroyed, for recordings from then.

**One hit.** The impulse is summed over every physics step of its first three ticks. By then a hit is
over, and what still pushes is the robot leaning. `v_n` is the speed of the point that hits, pitching
and turning included, and is the same at every heading (#56). Damage is

    ((v_n - 1.2) / (v_break - 1.2))^2 * min(1, J / (57 kg * v_break)),   0 below 1.2 m/s

Square hits, 12 moments within a tick, both fields and both simulators, least to most damage. The
two simulators and the two fields agree to 0.002 at every speed.

| hit at | wall, old reading | wall, now | robot, old reading | robot, now |
|--:|--:|--:|--:|--:|
| 1.0 m/s | 0 | 0 | 0 | 0 |
| 1.5 m/s | 0.00 to 0.03 | 0.02 | 0.01 to 0.02 | 0.01 |
| 2.0 m/s | 0.00 to 0.20 | 0.18 to 0.19 | 0.06 to 0.17 | 0.11 to 0.12 |
| 2.5 m/s | 0.00 to 0.52 | 0.57 to 0.62 | 0.17 to 0.52 | 0.33 to 0.36 |
| 3.0 m/s | 0.00 to 1 | 1 | 0.24 to 1 | 0.63 to 0.68 |
| 3.5 m/s | 0.00 to 1 | 1 | 0.26 to 1 | 0.72 to 0.76 |
| 4.3 m/s | 0.47 to 1 | 1 | 0.30 to 1 | 0.86 to 0.93 |
| 4.8 m/s | 0.51 to 1 | 1 | 0.32 to 1 | 0.94 to 1 |

The old columns have the old `v_ref` of 3.0. A hit on a robot brings about 0.6 of the impulse.

**`v_break` = 2.85 m/s is a GUESS**, set to a rate. The only evidence is the report that the arm
breaks about once a competition. ASSUMED: a competition is 12 matches, and our drivers bump into
things as the scripted ones do at strength 0.5. In 240 matches of the 2D sim with six of them, in
which every hit was written down and nothing broke:

| `v_break`, m/s | robots whose intake would break in a match |
|--:|--:|
| 2.6 | 18.7% [16.7, 20.8] |
| 2.8 | 10.0% [8.4, 11.7] |
| **2.85, in use** | **8.1% [6.7, 9.5]** |
| 2.9 | 6.8% [5.5, 8.1] |
| 3.0 | 4.7% [3.6, 5.8] |
| 3.5 | 0.5% [0.1, 0.9] |

All of these were measured before #56, when the speed of a pitching robot was counted wrong at most
headings. With that corrected, 240 matches of the 2D sim as it is (seeds 5000 to 5239) give **8.2%
[6.8, 9.7]**, and 8.4% [7.0, 9.9] without the correction on the same seeds: 2.85 stays. One in 12 is
8.3%. Before #56, 46 matches in MuJoCo, hits written down in the same way, gave 8.0% [4.7, 12.0],
and 6.2% [3.6, 9.1] in 2D on the same seeds. Intervals are 95%, over matches.
How hard they drive matters most: in 48 matches each, 0.7% [0, 1.7] at strength 0.2 and 19%
[15, 24] at 1.0.

**Hits add up.** A break takes 3 to 6 hits that count, the hardest one of 2.3 to 3.5 m/s. Hits that
do less than 0.1 each make up 5% of it: ordinary bumps do not break an arm, a few hard ones do. A
hit under 1.2 m/s does nothing, however often. Without adding up, the same rate needs an arm that
one hit of about 2.3 m/s destroys and one of 2.2 leaves as new, which is harder to believe.

**After a break** the intake takes in, lets out and stirs no ball until the reset. The arm still
moves, and balls inside still go to the shooter. Self-driving shoots them, then parks in the corner
of its own zone. Standing in an opponent's way was tried: no measurable effect, and fouls.

---

## 4. The trench safety shield

### 4.1 Prerequisite: the wrist must become a first-class state, not a display artefact

Today the wrist pose is *derived* for rendering: `deployed = intake_active or hopper > 0`
(`pwrdrive/core/sim.py:1093-1097`), and it snaps instantly between two constants. For any
of this to work it needs:

* `Controls.wrist_cmd: (N,) int8` ∈ {0 = BOTTOM, 1 = MIDDLE, 2 = TOP}, alongside
  `intake_active` / `extake` (`sim.py:137-163`). This is Adam's requested
  deploy/idle/retract action.
* Real wrist state `u_i ∈ [0.005, 0.353]` advanced each tick toward the commanded setpoint
  by integrating the model below, *not* teleported. The timing **is** the constraint; a
  teleporting wrist makes the whole problem vanish and guarantees a policy that does not
  transfer.
* **The wrist dynamics model is `scripts/mechanism/wrist_model.py`, and only that.**
  Earlier drafts of this section specified a second, independently hand-tuned model
  (first-order tracking, `wrist_rate_up = 0.16`, `wrist_rate_down = 0.40`, dead time
  0.09 s). That was a mistake: two parameterisations of the same mechanism, differing by
  2.1× in down-rate, both feeding a safety constant. `wrist_model.py` is the one with a
  validation table (10 measured transits, `scripts/mechanism/wrist_dynamics.py`), it
  reproduces the March `u_safe` crossings in §1.3b within 15%, and it captures the two
  effects the simple model cannot: the `cos(2πθ)` gravity term on the up-rate and the
  deceleration into a near target that makes `T_down` setpoint-dependent. Its parameters
  are tabulated in `docs/mechanism_parameters.md` and reproduced in the §7 config diff.
  The hand-tuned rates are **withdrawn**; do not seed a sim from them.

### 4.2 The mask

The condition is **per ceiling slab**, evaluated over all four, and it is quantified on the
closing speed *toward each slab* — not on a single scalar distance measured along the
velocity direction. That distinction is not cosmetic: a scalar "distance to the nearest
trench along `v`" is undefined at rest and unbounded when the robot is stationary beside a
mouth, so a robot sitting 0.5 m laterally from a trench would see RETRACT unmasked, start
the raise, and be under the ceiling 0.4 s of lateral acceleration later — at `u ≈ 0.28`,
the worst fouling pose in the entire sweep. Any consumer of this section that reduces it to
one scalar has reintroduced that hole.

Let, per robot and per ceiling slab `k`:

```
d_k   = max(0, dist_AABB(pose_est_xy, slab_k) - INFLATE)   plan view, INFLATE = 0.462 m
                                                           (the intake's circumradius at TOP)
v_k   = max(0, v_est · û_k)                                closing speed toward slab k
travel(v, T) = v·T - ½·b·T²      if T <= v/b               b = 4.0 m/s², the braking the
             = v²/(2b)           otherwise                 supervisor is guaranteed to apply
R_k   = travel(v_k, T_eff) + margin
```

with

| symbol | value | where it comes from |
|---|---|---|
| `T_down` | **0.75 s** | §1.3b. Worst measured command→`u_safe` crossing 0.66 s (n = 29, March revlogs), fitted-model worst 0.690 s, +9–14% margin |
| `T_lat` | **0.06 s** | one 25 Hz policy tick (0.04) + one 50 Hz supervisor tick (0.02) |
| `T_eff` | **0.81 s** | `T_down + T_lat` |
| `b` | **4.0 m/s²** | guaranteed braking authority; 49% of the measured `a0 = 7.34`, 34% of the 11.8 m/s² grip ceiling. Deliberately **not** the unidentified `max_decel = 8.1` |
| `margin` | **0.65 m** | 0.30 m base + **0.35 m** localiser-jump allowance, below |
| `INFLATE` | **0.462 m** | The intake's own circumradius at TOP. At TOP the intake sits entirely inside the bumper (`x ≤ 0.315`), and the intake is the thing being protected, so inflating by the *bumper* half-diagonal 0.6466 m is conservative by 0.185 m everywhere. Both are sound; 0.462 is the shipping value and buys ~4 points of masked area (§4.3) |

**The 0.35 m jump term is measured, not a prior.** The pose the shield consumes is the
Autobahn localiser feed, and it steps. Over `Global/pose` in both August logs (24-byte
`Pose2d` struct, consecutive pairs with `dt < 0.2 s`):

| log | pairs | p99 step | p99.9 step | max step | % of updates implying > 6 m/s |
|---|---|---|---|---|---|
| `16-55-54` | 9 625 | 0.085 m | 0.220 m | **1.162 m** | 0.291 % |
| `17-17-19` | 6 566 | 0.080 m | 0.353 m | **2.621 m** | 0.533 % |

6 m/s exceeds the 5.66 m/s module free speed, so those are localiser jumps, not motion. At
~47 Hz a > 6 m/s jump happens roughly every 5–7 s. `margin` covers the p99.9 (0.35 m); it
does **not** cover the 1.2–2.6 m tail, and nothing reasonable does. The tail is handled by
**gating the raise on pose quality** instead: RETRACT is additionally masked whenever
`is_valid` is false, `sqrt(tr(P)) > 0.30 m`, pose age > 0.25 s, or a jump exceeding 0.35 m
occurred within the last 0.5 s. That is four cheap predicates on channels §5 already needs.

Three rules, evaluated every control tick:

* **RAISE-MASK** (policy-side, 25 Hz, logit mask). If `∃k : d_k ≤ R_k`, or any pose-quality
  predicate above is tripped, TOP is removed from the policy's action set.
* **FORCED-LOWER** (on-robot supervisor, 50 Hz, **outside the policy**). If
  `∃k : d_k ≤ R_k` **and** `u_i > u_safe` (or a raise is in flight past `u_safe`), override
  `wrist_cmd` to **BOTTOM** regardless of what the policy asked for. BOTTOM, not MIDDLE:
  §1.3b shows the descent decelerates into its target, so aiming at MIDDLE makes the
  safety constant depend on a setpoint that has moved three times this season.
* **FORCED-BRAKE** (same supervisor, same tick). While FORCED-LOWER is active, clamp the
  drive command's component toward slab `k` so the closing speed decreases at ≥ `b`. This
  is what licenses dropping the `½·a·T²` term, and it is why the mask is affordable at all
  (§4.3).

**Why this is sound.** At the instant `d_k` first touches `R_k`, FORCED-LOWER and
FORCED-BRAKE both fire. Over the next `T_eff` seconds the closing travel is at most
`travel(v_k, T_eff)` because the supervisor owns the drive command, not the policy — which
is `R_k − margin < d_k`. The wrist crosses `u_safe` at or before `T_down`, and `T_lat`
covers the one-tick gap between the mask being computed and the command reaching the
actuators. The invariant is re-established every 20 ms. The `margin` absorbs the p99.9
localiser step.

**This differs from the previous version in exactly one substantive way, and it is a
strengthening, not a weakening.** The old form assumed the robot keeps *accelerating* at
`a(v)` for the whole of `T_down` — sound only if the supervisor has no authority over the
drivetrain. Giving the supervisor braking authority is strictly more capability, and it
replaces a 2.41 m "policy floors it from rest" allowance with zero. Without it, `T_down =
0.75 s` masks **93% of the field at rest** (`trench_shield.py --t-down 0.81 --margin 0.65`),
which is not an action space anyone can train against.

**Safety rests on FORCED-LOWER, not on RAISE-MASK.** The mask exists so the policy is not
constantly overruled — a value function fitted to actions that never execute is the failure
mode §5 warns about — but the barrier that actually protects the hardware is the 50 Hz
supervisor, and it must run on the robot whether or not a policy is driving. The two use
the identical `R_k`; if they ever diverge, the mask must be the *tighter* of the pair.

**Everything here consumes the estimated pose, never ground truth.** In sim the shield must
be evaluated on the same corrupted pose the observation encoder receives
(`docs/policy_interface.md` §5.1), including the jump model. Evaluating it on
`State.robot_pose` produces a policy that has learned the shield is infallible and a robot
where it fires late by more than a metre.

**`T_up` does not appear.** Because FORCED-LOWER can always save a raise that has not yet
crossed `u_safe`, raising is safe at any distance; `T_up` only determines whether raising is
*worth* it. Report it to the policy as an observation (§5) — but as `T_up(u_now)` from the
wrist model, not as a constant: §1.3b measures 0.30 s from MIDDLE = 0.15 against 0.73 s
from MIDDLE = 0.10.

### 4.3 How much of the field this costs

`uv run python scripts/mechanism/trench_shield_v2.py` (20 mm grid, 72 headings, per-slab
directional closing speed, `T_eff = 0.81 s`, `b = 4.0`, `margin = 0.65 m`):

| speed (m/s) | `R` head-on (m) | field area where TOP is masked (min / median / max over heading) |
|---|---|---|
| 0.00 | 0.650 | 28.1 / 28.1 / 28.1 % |
| 1.00 | 0.775 | 28.7 / 28.9 / 29.1 % |
| 2.00 | 1.150 | 30.8 / 31.4 / 31.9 % |
| 3.00 | 1.775 | 34.7 / 36.0 / 37.3 % |
| 4.00 | 2.578 | 40.9 / 43.4 / 45.5 % |
| 4.41 | 2.910 | 44.1 / 47.3 / 49.4 % |

With `--inflate 0.462` (the intake's own circumradius at TOP — the retracted intake sits
entirely inside the bumper footprint, `x ≤ 0.315`, so this is still conservative for the
*intake*, which is the thing being protected): **23.9 % at rest, 42.0 % median at
4.41 m/s.** Take this variant; it is free and sound.

The design comparison, all at the corrected `T_eff = 0.81 s` and `margin = 0.65 m`:

| supervisor authority | masked at rest | masked at 4.41 m/s | sound? |
|---|---|---|---|
| lower only, assume `a(v)` acceleration (the old §4.2) | **92.9 %** | 96.7 % | yes, and unusable |
| lower only, no acceleration assumption (`--brake 0`) | 28.1 % | 69.4 % | **no** — the policy can accelerate |
| **lower + brake at 4.0 m/s² (shipping)** | **28.1 %** | **47.3 %** | yes |
| lower + brake, intake circumradius inflation | 23.9 % | 42.0 % | yes |

The old table's 44.7 % / 62.4 % was computed with `T_down = 0.513 s`, which §1.3b shows is
not a maximum. It is not comparable to any row above and should not be quoted.

Geometric relief on top of this: the trenches hug the guardrails, so
**y ∈ [1.384, 6.702] — 5.32 m of the 8.07 m width, 66 % — contains no ceiling slab at any x**.
A policy that plays the middle third is never constrained. The masked-**area** figure and
that corridor are two framings of the same geometry and neither is the number that matters
for reward; the number that matters is the fraction of *match-like trajectory time* spent
inside the mask, which is measurable at zero cost from the existing `Odometry/Position`
traces and is listed in §8 as still open.

One further tightening is available and is deliberately **not** taken: capping the raise
below TOP (descent time scales with travel; stopping at `u = 0.25` roughly halves
`T_down`). It costs fidelity — the real robot only commands three positions
(`IntakeConstants.java:28-31`) — so it stays off.

### 4.4 Why masking, not a reward penalty

* **A penalty is a statement about expected value; this constraint is about a tail event.**
  Any finite penalty is worth paying if the reward for the risky behaviour is large enough,
  and RL is very good at finding exactly that trade. A destroyed intake ends the match, and
  with ~1 week and limited practice access, ends the project's hardware.
* **Penalties only work in the limit.** During training the policy *will* break the intake
  thousands of times learning not to. That is fine in sim and catastrophic on the transfer
  run, where the policy is out of distribution and the penalty is not there to catch it.
* **The shield must exist at deployment anyway.** It is not a training trick — it has to run
  on the robot, in Java, next to `SwerveSubsystem`. Once it is going to exist in robot code,
  training *with* it is strictly better: the policy learns the true reachable action set
  instead of learning against a set it will not have. Training without it and adding it at
  deployment guarantees a distribution shift on exactly the constraint you care about.
* **Masking is cheap and exact.** Four AABB distances and a dot product per robot per tick.
  No credit assignment across 0.5 s of latency — which is the part a penalty is worst at,
  because the damaging action happened 25 ticks before the damage.

**Sim-to-real obligation.** Write the shield once as a pure function
`(pose, velocity, wrist_u, slabs) -> allowed_wrist_commands`, with a fixture file of
input/output cases checked into the repo, and have both the Python sim and the Java robot
code run it against that fixture. If the two implementations disagree the policy is
unshielded on the real robot, which is the one place it must not be. Same class of
deployment obligation as the `-L = -0.41309` omega scaling already flagged in
`models.py:174-177`.

---

## 5. Observations the shield requires

A mask the policy cannot see is a policy that keeps proposing illegal actions and gets
silently overruled — it produces a value function fitted to actions that never execute.
Add to the observation vector, per robot:

* `wrist_u` — continuous [0, 0.353], the actual wrist position, normalised by **0.353**
  (the hard stop), not by 0.338, so the observation cannot exceed 1.0. Not a 3-way one-hot;
  the in-transit state is the whole problem.
* `wrist_safe` — bool, `u <= u_safe`.
* `mask_top` — bool, whether TOP is currently legal. The mask itself, as an observation.
* **Per-slab hazard, for at least the two binding slabs**, not one scalar: `(d_k, v_k)` for
  the two slabs with the smallest `d_k − R_k`, `d_k` clipped at 6 m and `v_k` normalised by
  4.41 m/s. §4.2's condition is `∃k`, so a policy handed only `min_k d_k` cannot anticipate
  its own mask — the binding slab can change without `min_k d_k` moving.
* `t_trench` — `min_k(d_k / max(v_k, ε))`, seconds, clipped at 4 s.
* `t_up_now` — `T_up(u_current)` from the wrist model, seconds, clipped at 1.5 s. This is
  what the policy compares `t_trench` against to decide whether raising is worth it. It is
  **not** a constant: 0.30 s from MIDDLE = 0.15 versus 0.73 s from MIDDLE = 0.10 (§1.3b).
* `pose_ok` — bool, the pose-quality gate of §4.2 (valid, `sqrt(tr(P)) ≤ 0.30 m`,
  age ≤ 0.25 s, no jump > 0.35 m in the last 0.5 s). The mask depends on it, so the policy
  must see it.

All of these are computable on the real robot from the pose estimator, the wrist encoder
and the field constants, so nothing here is sim-only. All of them consume the **estimated**
pose, in sim as on the robot (§4.2).

---

## 6. Reward and penalty terms

### 6.1 What to add

| term | form | why |
|---|---|---|
| Intake damage | `-w_dmg · severity` at each `INTAKE_IMPACT` episode close, `w_dmg` sized so a full-throttle slam (`severity = 1`) costs roughly one scored fuel | Graded, sparse, fires at most once per collision, and is exactly zero in the free regime — which is what makes "intake against the wall" free rather than merely cheap |
| Trench strike | Terminal. Large negative, episode ends | Not a shaping term. The shield should make it unreachable, so it should fire ~never; its job is to be a **loud test oracle** — if it ever fires in training, the shield has a hole. Treat a non-zero `TRENCH_STRIKE` count as a failing test, not as a training signal |
| Deploy incentive | Small positive for `wrist_u ≈ BOTTOM` while fuel is within the capture region | Without it the trivially optimal policy is "never leave MIDDLE", and every one of the intake dynamics we calibrated goes unexercised. Keep it small — it competes with the damage term by design |

### 6.2 What these terms must not try to do

* **Do not penalise contact.** Adam's requirement is that contact while intaking is *free*.
  A per-tick contact penalty, or a damage term whose free band is narrower than the
  intaking approach band, teaches the policy to stop short of walls — the exact opposite of
  the behaviour that scores. `v_free = 1.2 m/s > capture_v_good = 1.1 m/s` is what makes
  this true by construction; if either is retuned, retune both.
* **Do not penalise the shield.** No cost for entering the keep-out region, no cost for
  "wanting" TOP while masked. With logit masking the illegal action has zero probability,
  so there is nothing to penalise; adding one just teaches the policy to avoid a large
  region of the field for no reason. Log shield activations as a **diagnostic**, never as
  reward.
* **Do not try to teach the trench constraint through reward at all.** §4.4.
* **Do not reward "intake retracted"** as a proxy for safety. The retracted position exists
  to survive defence; it also costs ~2.13 s of unavailability going up plus ~0.97 s to come
  back down (§1.4), i.e. over three seconds during which the robot cannot intake. Let
  the damage term and the game reward find that trade themselves. A direct retraction bonus
  produces a robot that drives around with its intake up doing nothing, which is a policy we
  can already write for free.
* **Do not make damage severity depend on which object was hit.** A wall, a hub and an
  opposing bumper all break the intake the same way. Keeping severity purely kinematic
  (`v_n`, `J`) is what lets us extend from robot-on-robot to everything without adding a
  second set of constants.

---

## 7. Proposed config, as a diff spec (I may not edit `config/models.py`)

**`docs/mechanism_parameters.md` §7 is the authority** and carries the same keys in
line-by-line diff form alongside the shooter, turret and chassis changes. What follows is the
trench/intake subset with its rationale attached; the two must not drift apart. Where a key
appears in both, the name and value here are the ones used there.

New fields on `MechanismConfig` unless noted. Values marked **GUESS** must ship with that
word in the comment.

```
# --- wrist state (new; the wrist becomes a commanded first-class state) ---
wrist_u_bottom:        float = 0.005    # rot, mechanical rest at the BOTTOM hard stop
                                        # (the commanded WristRaiseLocation.BOTTOM is 0.000
                                        #  but the arm rests at 0.005; use the measured value
                                        #  for wrist_at_setpoint and any u==0 test)
wrist_u_mid:           float = 0.100    # rot, MIDDLE (Aug 2026 setpoint; March ran 0.12-0.16)
wrist_u_top:           float = 0.338    # rot, TOP
wrist_u_hard_stop:     float = 0.3533   # rot, rig joint limit (-2.22 rad); do NOT clamp commands here
wrist_u_trench_safe:   float = 0.175    # rot, CAD: wrist AABB top == 0.5652 m

# --- wrist dynamics: THE model is scripts/mechanism/wrist_model.py (doc 4.1). ---
# These are its parameters, not a second parameterisation. Validated against 10 measured
# transits; DR band +/-15% on each rate, per docs/mechanism_parameters.md.
wrist_deadband_rot:    float = 0.0064   # rot
wrist_k_up:            float = 1.99     # 1/s, proportional term, up
wrist_k_down:          float = 3.91     # 1/s, proportional term, down
wrist_w_up0:           float = 0.2214   # rot/s, up-rate cap constant term
wrist_w_up1:           float = 0.0797   # rot/s, up-rate cos(2*pi*theta) gravity term
wrist_w_down_cap:      float = 0.845    # rot/s, down-rate cap (WEAKEST number: n=1 trace)
wrist_a_down0:         float = 2.91     # rot/s^2
wrist_a_down1:         float = 0.27     # rot/s^2, cos(2*pi*theta) term
wrist_a_up:            float = 1.20     # rot/s^2
wrist_a_brake:         float = 2.40     # rot/s^2
wrist_tau_s:           float = 0.043    # s, rate-loop time constant
wrist_deadtime_s:      float = 0.05     # s, measured command-to-motion latency (0.02-0.10)

# --- safety-critical timings (scripts/mechanism/wrist_model.py + March revlogs, doc 1.3b) ---
# T_down is a DESIGN MAXIMUM, not an observation. Worst measured 0.66 s (n=29, March),
# worst model 0.690 s. Do NOT lower it without re-running the 1.3b measurement.
wrist_t_lower_to_safe:   float = 0.75   # s, SAFETY CONSTANT (was 0.513 -- that was n=6 and
                                        #    NOT a maximum; see doc 1.3b)
# T_up is a FUNCTION of the current position, not a scalar. Compute it from the wrist model:
#   from MIDDLE=0.150 -> 0.30 s ; from MIDDLE=0.100 -> 0.73 s ; from BOTTOM -> 1.08 s
# The old scalar wrist_t_raise_to_unsafe = 0.543 is WITHDRAWN.

# --- trench shield (doc 4.2) ---
trench_shield_enabled:      bool  = True
trench_shield_t_lat:        float = 0.06   # s, policy tick + supervisor tick
trench_shield_margin:       float = 0.65   # m = 0.30 base + 0.35 localiser-jump p99.9
trench_shield_brake:        float = 4.0    # m/s^2 the FORCED-BRAKE supervisor guarantees.
                                           # 0.0 recovers the (unsound) velocity-only bound.
trench_shield_inflate:      float = 0.462  # m, intake circumradius at TOP (0.6466 = bumper
                                           # half-diagonal is the more conservative option)
trench_shield_forced_target: str  = "BOTTOM"   # NOT "MIDDLE" -- see doc 1.3b
trench_shield_pose_max_cov:  float = 0.30  # m, sqrt(tr(P)) gate on the raise
trench_shield_pose_max_age:  float = 0.25  # s
trench_shield_jump_thresh:   float = 0.35  # m, single-update pose step that trips the gate
trench_shield_jump_hold:     float = 0.50  # s the gate stays tripped after a jump
# WITHDRAWN: trench_shield_assume_accel. The +1/2 a T^2 form masks 93% of the field at the
# corrected T_down and is superseded by the braking supervisor.

# --- intake damage (replaces impact_min_force; keep that key deprecated for schema) ---
impact_v_free:  float = 1.2    # m/s, free below this. Tied to IntakeConfig.capture_v_good=1.1
impact_v_ref:   float = 3.0    # m/s, severity saturates here.  GUESS - see doc 3.4
impact_j_ref:   float = 171.0  # N.s, = mass * impact_v_ref.    GUESS - inherits the above
                               #      AND inherits the UNMEASURED RobotParams.mass = 57.0
impact_front_band: float = 0.25  # unchanged; superseded once robot{i}_intake exists
```

`RobotParams.robot_height` stays 0.5 m. DESIGN.md §3.4 should be corrected: the key is
`robot_params.robot_height`, the value is 0.5, and the 2.8 mm frame interference is a
deliberate non-model.

---

## 8. What I could not verify

* **Motor on SPARK CAN 34.** Not recorded in the revlog metadata or in
  `IntakeConstants.java`. It brackets the §3.4 back-drive tip-force estimate between 155 N
  (NEO 550) and 290 N (NEO). One question to Adam closes it.
* **Whether the 80:1 wrist stage is back-drivable.** If it is not, the 74–125 A transients
  are the motor being commanded against a stalled arm rather than an external load, and the
  tip-force inference in §3.4 route 2 is void. The measured currents are real either way.
* **`v_ref` (the speed at which the intake actually breaks).** Nothing in any log measures
  it. §3.4 gives three ways to get it, the cheapest being one sentence from Adam.
* **Transit-timing sample size — partially closed.** §1.3b now uses 29 descents and 24
  ascents from the 35 extracted March revlogs at 100 Hz, which is what corrected `T_down`.
  Still open: the other 808 revlogs are unconverted, and they must be converted **by
  cohort**, not pooled — see `collection_protocol_v2.md` §0.4. `w_down_cap = 0.845 rot/s`
  still rests on a single trace.
* **Robot mass.** Never weighed. Everything in §3 scales with it linearly.
* **The fraction of match-like time inside the shield mask.** §4.3 reports masked *area*,
  which over-states the cost for a policy that plays the middle third and under-states it
  for one that lives near the trenches. Computable at zero cost from the existing
  `Odometry/Position` traces in both August logs; not yet done.
* ~~**Whether the real robot crosses BUMPs with the intake at BOTTOM.**~~ **ANSWERED**
  (2026-08): it does not — they raise to MIDDLE or TOP first, and BOTTOM damages the arm.
  The policy must raise before every bump, and the simulator now charges it if it does not
  (`docs/bump_terrain.md`). What is still open is the RATE: how often the arm really gets
  dragged over a bump in a competition, which is the ASSUMED denominator in
  `MechanismConfig.bump_strikes_to_destroy`.
* **Whether MIDDLE is the intended trench pose.** With the August setpoint it clears by
  111 mm; with the March one, 17–76 mm. If the team intends to run MIDDLE under trenches,
  0.100 rot should be pinned as a safety-relevant constant, not a tuning knob.

### 8.1 The consolidated question list for Adam

Six questions, spread across three documents, all on the critical path and all cheaper to
answer than to measure. Send them **before** the session, not at it.

1. **At what impact speed does the intake actually break?** (`v_ref`, §3.4.) "Is 2 m/s fine?
   3? Has it ever broken?" One sentence replaces the guess and everything derived from it.
2. **Does the robot cross BUMPs with the intake at BOTTOM?** Crest 0.165 m vs intake
   underside z = −0.020 m.
3. **At BOTTOM, does the intake touch the carpet, and is it safe to brake hard from 5 m/s
   with it down?** The CAD envelope bottoms 20 mm below the carpet plane (§1.2); under
   forward load transfer during 25 hard stops it would be ploughed, not protected. This
   decides whether `collection_protocol_v2.md` M1 and M4c run at BOTTOM or MIDDLE.
4. **Which motor is on SPARK CAN 34 (the wrist)?** NEO 550 or NEO. It brackets the §3.4
   back-drive tip-force estimate between 155 N and 290 N.
5. **Is the 80:1 wrist stage back-drivable at all?** If not, the 74–125 A transients are a
   commanded stall, and the §3.4 route-2 inference is void.
6. **Does the practice site have a physical trench structure?** If not, M7 is cancelled and
   the trench constraint stays modelled-only.
