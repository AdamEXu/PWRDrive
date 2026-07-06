# Rung 4 — Wheel-level swerve module model (design)

Status: DESIGN — no code yet. Target: `docs/fidelity_plan.md` rung 4.
Replaces the chassis-blob force model of `pwrdrive/core/drivetrain.py` with a
4-module force model so that drive feel — accel envelope, stops, wall behavior,
scrub, pushing matches — becomes **emergent from measured robot parameters**
(`docs/ground_truth/robot_code.md` §1) instead of hand-tuned surrogates. The
current tuned numbers (0.6–0.8 m stops, 671 N wall shove, stalemate bounds)
become **validation targets, not code**.

---

## 1. Scope: what changes, what is frozen

**Changes** (all inside `pwrdrive/core/drivetrain.py` + config + tests):

- Force generation: chassis-level velocity-PD + μ·N cap + lever-arm torque cap
  → per-module (4×) steer/wheel model with per-wheel traction ellipses; net
  planar force + yaw torque still applied to the floating base each 4 ms
  substep via `xfrc_applied`.
- The sim-invented drive-feel band-aids (`max_decel`, `max_alpha_decel`,
  `envelope_windup_band[_omega]`, `kp_linear/kp_angular` chassis gains,
  `module_lever_arm` torque cap, `traction_cap_scale`) are **not used** in the
  new model — braking, wall-release, and torque limits emerge from motor +
  traction physics. They remain live in the legacy chassis model for A/B.

**Frozen** (explicit non-goals, per fidelity plan):

- No MuJoCo joints/actuators for wheels. Pure applied-force model; the robot
  stays one floating-base body with the condim=1 frictionless shell. Contact
  fidelity keeps coming from the rigid body; *traction* fidelity from us.
- Pinned solver settings unchanged (Newton/20, implicitfast, 4 ms, 1 thread).
- Determinism contract unchanged (bit-exact re-sim; no RNG in this model).
- The uprightness/tipped-robot safety rails (authority taper, tipped drag,
  normal floor/ceiling, `_normal_force` contact scan) are kept verbatim — they
  are contact-stability protections orthogonal to how tractive force is shaped.
- Perf gate: full battleroom scene must re-verify ≥ 1.5× realtime (§8).
- Sim API, `State`/recording schemas, control tick structure: unchanged.
  Module state is internal drivetrain state exactly like `_cmd_vel` today.

Architecture seam: `SwerveDrivetrain` keeps its exact interface
(`begin_tick(controls) -> effective`, `apply_substep(data, effective, dt)`,
`reset()`); `Sim` doesn't change. A `drivetrain.model` config key selects the
implementation (§9).

---

## 2. Ground-truth parameters and what they predict

From `robot_code.md` §1 (ABOT / TalonFX active constants) + Kraken X60 spec:

| Param | Value | Source |
|---|---|---|
| Module positions r_i | (±0.2921, ±0.2921) m; order **RL, RR, FR, FL** | SwerveConstantsTalonFX |
| Wheel radius r | 0.0445 m (0.089 ⌀) | SwerveConstantsTalonFX:17 |
| Drive gear ratio G | 4.94 | SwerveConstantsTalonFX:153 |
| Steer conversion | 25.9 motor-rot / azimuth-rot | SwerveConstantsTalonFX:149 |
| Drive motor | Kraken X60: τ_stall 7.09 N·m @ 366 A, free 6000 rpm | PathPlanner `krakenX60` + spec |
| Derived kT | 7.09/366 = **0.01937 N·m/A** | spec |
| Derived R | 12/366 = **0.0328 Ω** | spec |
| Derived kE | 12/628.3 = **0.0191 V·s/rad** | spec |
| Drive limits | stator **70 A** / supply **30 A** (also a "30 A" at :43 — see OQ-1) | SwerveConstantsTalonFX:127–128 |
| Steer limits | 30 A stator/supply | SwerveConstantsTalonFX:138–139 |
| Wheel COF μ | 1.2 | PathPlanner settings |
| Command envelope | 3.5 m/s, 4.0 m/s², π rad/s, π rad/s² | SwerveConstants (robot software — stays) |
| Mass / MOI | 57 kg / 4.0 kg·m² (sim defaults, DESIGN §3.4) | config |

Force per amp at the carpet, per module: `kT·G/r = 0.01937·4.94/0.0445 =`
**2.151 N/A**. Free wheel speed `628.3/4.94·0.0445 =` **5.66 m/s** (PathPlanner's
loaded 5.45 m/s is consistent). Key predictions on 57 kg:

| Quantity | @30 A stator | @70 A stator | Traction limit |
|---|---|---|---|
| Force/module (low speed) | 64.5 N | 150.5 N | μ·mg/4 = 167.8 N |
| Chassis accel capability | **4.5 m/s²** | 10.6 m/s² (≈8.2 with weight transfer, §5) | 11.8 m/s² |
| Full-speed stop distance | ~1.35 m | **~0.75–0.85 m** | 0.52 m |

This is the emergence the rung is after, and it also resolves *why* the robot
code's numbers look the way they do: **30 A stator ⇒ ~4.5 m/s² capability**,
which is why the team's software slew is 4.0 m/s² (just inside hardware); but
only **70 A stator explains the hard braking** behind the approved 0.6–0.8 m
stop feel. Default: stator 70 / supply 30 (the actual TalonFX `CurrentLimits`
config at :127–128; the ":43 30 A" is presumed a legacy constant). The 30-vs-70
ambiguity is the single most consequential open question (OQ-1) and is directly
readable from an AdvantageScope stator-current plateau during a hard launch.

Supply limit matters too: at 70 A stator, supply (30 A ⇒ ~360 W in/module)
binds above wheel speed ≈ **1.34 m/s**, so available force falls off roughly as
power/speed at higher speeds — e.g. a full-command shove with wheels slipping
at 3.5 m/s sustains only ≈ **354 N** total (I ≈ 41 A/module self-consistent),
not 671 N. That changes pushing-match pins (§6, §10).

---

## 3. Model structure

Per-robot pipeline each control tick / substep (order matters; all numpy,
vectorized across robots × modules as `(N, 4)` arrays, §8):

```
controls (vx, vy, ω field-relative)
  └─ latency queue (unchanged, per tick)
  └─ command envelope: 3.5 m/s / π rad/s clamp + 4.0 m/s² / π rad/s² slew
     (robot-software layer — rung-1 ported semantics; sim decel band-aids
      REMOVED in modules mode, see §3.6)                 [per substep]
  └─ inverse kinematics (WPILib conventions, §3.1) → per-module
     (steer setpoint θ*_i, wheel speed setpoint v*_i), desaturated
  └─ steer dynamics (§3.2): slew+lag θ_i toward θ*_i (with optimize/flip)
  └─ per-wheel normal loads N_i (§3.3): total-N scan × weight transfer
  └─ drive force (§3.4): motor-curve-limited wheel velocity loop → F∥_i
     scrub force (§3.4): regularized Coulomb on lateral slip     → F⊥_i
  └─ traction ellipse |F_i| ≤ μ N_i; rolling vs slipping regime (§3.5)
  └─ wrench: F = Σ F_i,  τ_z = Σ (r_i × F_i)_z  → xfrc_applied
```

### 3.1 Per-module state and kinematics (WPILib conventions)

Persistent state per module (reset by `reset()`, evolves deterministically):
steer angle `θ_i` (body frame, rad), wheel surface speed `ω_w_i·r` (m/s), plus
per-robot: filtered chassis accel (EMA, §3.3), envelope integrator, latency
queue (both existing). 8 + 2·2 floats/robot — internal, not in `State`.

Inverse kinematics, module order **rearLeft, rearRight, frontRight, frontLeft**
(the ground-truth constructor order), WPILib frame (x forward, y left, CCW+):

```
u_i = (vx_b, vy_b) + ω × r_i          # body-frame chassis cmd rotated from field
v*_i = |u_i| ;  θ*_i = atan2(u_iy, u_ix)
```

then WPILib `desaturateWheelSpeeds` at the robot max (3.5 m/s — confirm the
real `drive()` desaturation constant during rung-1 port), then per-module
`optimize`: if |wrap(θ*_i − θ_i)| > π/2, flip θ* by π and negate v*. Cosine
compensation (`v* ·= cos(θ*_i − θ_i)`, clamped ≥ 0) is on by default — it is
what keeps a mid-steer module from fighting itself; flag `cosine_comp` in
config since we should mirror whatever the real code does (rung-1 check).
When `|u_i| < ε` (no meaningful command) modules **hold their last angle**
(WPILib behavior) — this makes idle-robot push resistance direction-dependent,
which is real (§6).

### 3.2 Steer dynamics

Not a full motor sim. The steer stack (Kraken @ 25.9:1 ⇒ free azimuth speed
24.3 rad/s; 30 A ⇒ ~15 N·m at the azimuth vs tiny inertia) is rate-limited,
not torque-limited, at module scale. Model: first-order lag toward θ* with a
hard rate clamp:

```
dθ = clip( wrap(θ*_i − θ_i) · dt/τ_steer , ± steer_rate·dt )
```

Defaults `steer_rate = 20 rad/s`, `τ_steer = 0.03 s` ⇒ 90° reorientation in
~90–110 ms — the standard FRC ballpark; both directly fittable from CANcoder
step responses in AdvantageScope logs (§7). Scrub during the transient is what
produces the real "wheels argue with the carpet" decel on direction flips.

### 3.3 Per-wheel normal load: weight transfer

Total normal `N_tot` comes from the **existing** `_normal_force` scan
unchanged (measured non-fuel contact normals, m·g floor while near-level,
`traction_normal_ceiling` clamp, grounded check, uprightness gating semantics
— §3.7). Distribution over modules:

```
a_b   = EMA_τf( finite-diff of qvel planar, rotated to body ) − g_planar_body
ΔN_x  = m·(a_b·x̂)·h_cg / (2L)     # pitch transfer, L = 0.5842
ΔN_y  = m·(a_b·ŷ)·h_cg / (2W)     # roll transfer
N_i   = N_tot/4 − sign(r_ix)·ΔN_x − sign(r_iy)·ΔN_y
N_i   = max(N_i, 0);  renormalize so Σ N_i = N_tot
```

- `g_planar_body` (gravity projected on the tilted body plane) gives static
  downhill transfer on the 15° BUMP ramps for free.
- The accel EMA (`accel_filter_tau` ≈ 50 ms ⇒ α = 0.08 at 4 ms) keeps contact
  impulse spikes out of the loads; finite-diff of `qvel` across substeps is
  deterministic (previous `qvel` snapshot is model state).
- Known approximation: on a crest with 2 wheels airborne the analytic split is
  wrong in detail; the tilt term + N_tot from measured contacts keeps it sane.
  Accepted at this rung.

### 3.4 Drive force, scrub force

Decompose the module's **contact-point velocity** (not chassis velocity):
`v_i = v_chassis + ω × r_i`, into wheel-aligned `ê_i = (cos(ψ+θ_i), sin(ψ+θ_i))`
and perpendicular `n̂_i`:

- **Longitudinal (drive)** — the TalonFX wheel velocity closed loop, torque
  limited by the motor curve at the *wheel's own* surface speed `s_i` (§3.5):

  ```
  F∥_demand = clip( k_drive · (v*_i − v∥_i) , ± F_avail(s_i) )
  F_avail(s) = 2.151 · I_avail(s)   per module, where
  I_avail(s) = min( I_stator ,  solve I·(I·R + kE·ω_m(s))·/V_bus = I_supply , (V_bus − kE·ω_m)/R )
  ```

  `k_drive = 400 N/(m/s)` per module (= today's 1600 total, preserving
  small-signal tracking lag for parity). The supply-limit solve is a closed
  form quadratic — no iteration. Braking (regen) is limited by stator only
  (Phoenix supply limits govern draw, not regen) — assumption noted in config.

- **Lateral (scrub)** — regularized Coulomb resistance to sideways sliding:

  ```
  F⊥_demand = − μ·N_i · clip( v⊥_i / v_reg , −1, 1 )      v_reg ≈ 0.03 m/s
  ```

  Piecewise-linear (not tanh — cheaper, deterministic, no transcendental in
  the hot loop). This produces: scrub braking when module directions disagree
  with travel, the sideways-hold of an idle robot, and the tangential wall-
  slide damping currently supplied by the chassis PD.

### 3.5 Traction ellipse and rolling vs slipping regimes

Per module, with `F_d = (F∥_demand, F⊥_demand)`:

- **Rolling (static) regime**: if `|F_d| ≤ μ_s·N_i` → apply `F_d` as-is; the
  wheel is kinematically rolling: set `s_i := v∥_i` (no ODE — this is what
  keeps the model non-stiff at 4 ms).
- **Slipping (kinetic) regime**: else scale the vector to the circle
  `μ_k·N_i` (μ_k = `mu_kinetic_ratio`·μ_s, default ratio **1.0** to preserve
  current behavior; hook for later calibration). The wheel now spins against
  the load: integrate surface speed explicitly,

  ```
  ds_i/dt = ( τ_motor(s_i)·G/r − F∥_i·r ) · r / J_eff      J_eff ≈ 3.2e-3 kg·m²
  ```

  (rotor J·G² + wheel; bounded torques ⇒ explicit Euler at 4 ms is stable,
  max Δs per substep ≈ 0.4 m/s). This yields burnouts (launch wheelspin under
  weight transfer), lockups, and the wall-grind wheel state that the motor
  curve then power-limits (§6).

Circle, not a true anisotropic ellipse: the wheel COF is a single scalar in
ground truth; an ellipse ratio (`ellipse_lat_ratio`, default 1.0) is kept as a
calibration-only hook.

### 3.6 Command envelope in modules mode: band-aids removed

The envelope keeps only what the real robot software has: **3.5 m/s / π rad/s
clamp + 4.0 m/s² / π rad/s² slew on command increase** (rung-1 ports the exact
`SwerveMoveTeleop`/`fromPercentToVelocity` semantics; this model consumes its
output). Removed in modules mode, with their jobs reassigned:

| Band-aid (chassis mode) | Replaced by |
|---|---|
| `max_decel = 10` decel slew | Motor braking capability (~8 m/s² eff.) on wheel setpoints → 0 |
| `max_alpha_decel` | Σ r×F torque from 4 braking modules |
| `envelope_windup_band[_omega]` | No chassis-velocity integrator to wind up: wheel loops track **wheel** speed; at a wall the wheels simply slip, and on release the setpoints are 0 |
| `kp_linear/kp_angular` + μN cap + lever-arm cap | per-module motor curve + traction ellipses + Σ r_i×F_i |

Release semantics: on stick release the commanded chassis velocity → 0
without a decel ramp (setpoints drop immediately; braking rate then comes from
physics). This matches the Adam-approved stop feel and makes wall-release go
dead without an anti-windup clamp. **Dependency**: if the rung-1 port reveals
the real code runs a *symmetric* SlewRateLimiter (release ramps down at
4 m/s²), real stops would be ~1.5 m and the real robot would grind walls ~0.9 s
after release — contradicting the approved feel. Resolve via OQ-2 before
cutover; the sim keeps instant-release until then.

### 3.7 Safety rails kept (unchanged semantics)

- Uprightness authority `authority(up_z)` multiplies **N_tot** before
  distribution (wheels off carpet ⇒ no wheel force) and scales module command
  execution, exactly as today.
- Tipped drag surrogate: `(1 − authority)·tipped_drag_mu·m·g` added as a
  chassis-level brake-only force cap, as today.
- `traction_normal_ceiling`, m·g floor level gating, fuel-contact exclusion,
  airborne ⇒ zero force: all unchanged inside `_normal_force`.
- Forces remain planar and applied at the body origin. The equivalent wrench
  (ΣF, Σr×F) at the COM is exact for planar forces; we deliberately do NOT
  apply the pitch moment −h_cg×F (nose-dive on braking) — it feeds the tipping
  instabilities step 7 fought. Revisit only if Adam wants visual brake-dive.

---

## 4. Determinism

- Pure function of (module state, qpos/qvel snapshot, params). No RNG, no
  wall-clock, no iteration-count-dependent branches (the supply solve is
  closed-form; the ellipse projection is algebraic).
- All state (θ_i, s_i, accel EMA, prev qvel, envelope, latency queue) is
  `reset()`-initialized and evolves in fixed numpy op order → bit-exact re-sim
  holds. `test_determinism`, `test_record_resim` must pass in modules mode
  unmodified (they run whatever config selects).
- Module state stays out of `State`/recording (fixed-width schema untouched).
  A debug accessor (`drivetrain.module_debug() -> (N,4,3)` steer/speed/slip)
  is exposed for the parity harness and HUD overlays only — not schema.

---

## 5. Emergent-behavior predictions (validation targets)

Numbers the parity harness (§10) must reproduce — derived, not tuned:

- **Accel envelope**: capability at launch ≈ 8.2 m/s² (70 A modules, front
  wheels slip under weight transfer at h_cg = 0.18: converges at
  2×150.5 + 2×μ·N_front(a) ⇒ a ≈ 8.1–8.5) ≫ the 4.0 m/s² software slew ⇒ the
  robot tracks the envelope; 0→3.4 m/s in ~0.9–1.0 s. `test_accel_envelope_unchanged`
  keeps passing. At 30 A the capability (4.5) barely clears the slew — another
  OQ-1 discriminator.
- **Stops**: wheel setpoints → 0, braking ≈ 8 m/s² effective (rear wheels slip
  under forward transfer) ⇒ 3.5 m/s stop in **0.75 m + 0.07 m latency ≈ 0.8 m,
  ~0.45 s**. Inside the pinned 0.5–0.9 m / ≤0.55 s band. h_cg sweep 0.12–0.22
  ⇒ 0.72–0.88 m: the pin stays green across plausible CG heights.
- **Traction test**: max accel never exceeds μg·1.05 by construction
  (Σ|F_i| ≤ μ·N_tot). Keeps passing.
- **Wall, held**: wheels slip at commanded speed; sustained force =
  min(μ_k·N, 4·F_avail(s)) — at full stick (s = 3.5 m/s, supply-limited)
  ≈ **354 N**, at low stick (s ≤ 1.3 m/s) ≈ 602 N, vs the current constant
  671 N. Full-stick shove being *weaker* than part-throttle shove is real
  swerve physics (power-limited). Pin moves (§10).
- **Wall, release**: setpoints 0 ⇒ slipping wheels brake the (zero) chassis
  motion immediately; residual force ~0 within one filter constant. The 0.3 s
  dead pin keeps (given §3.6 release semantics).
- **Angled wall slide**: tangential velocity is lateral to the (forward-
  pointing, slipping) wheels ⇒ scrub μN component brakes it; the wheels also
  re-steer toward the commanded direction. Dead ≪ 0.35 s. Keeps.
- **Rotation**: torque capability 4×150.5×0.413 ≈ 249 N·m ⇒ 62 rad/s² on
  MOI 4.0 ≫ π envelope; spin-stop crispness follows from wheel braking, no
  `max_alpha_decel` needed.

---

## 6. Pushing matches: graceful degeneration

Two saturated module sets degenerate to the current cap math: each robot's
planar force is bounded by Σ μ N_i = μ·m·g (identical to today's cap), and by
Σ F_avail(s_i) (new, tighter when wheels spin fast). Head-on full-command duel:
both sides ≈ 354 N (symmetric, supply-limited) ⇒ **stalemate preserved**,
midpoint drift bounded — `test_head_on_full_command_stalls_near_static` keeps.
No configuration produces net energy injection: forces are bounded above by
μ·N with N itself measured/ceilinged, exactly the invariant the step-7
stability work relies on.

New structure the blob couldn't express:

- **Idle victim, head-on**: victim wheels hold θ from its last motion; pushed
  *along* its wheels, resistance = min(stator force 602, μ_s·671) ≈ 602 N of
  motor holding; pushed *across* its wheels, scrub gives the full μ_s·N. A
  full-stick pusher (≈354 N sustained) therefore **cannot creep a braked
  victim head-on** — the current pin "displacement 0.3–4.0 m in 3 s" will
  fail its lower bound. This is more physical (a brake-mode swerve is nearly
  immovable by a power-limited pusher), but it is a *feel decision*: re-pin
  (victim ≤ 0.3 m, gap never interpenetrates) at the rung-4 Adam checkpoint
  (OQ-3). The pusher *can* still move a victim via torque (spinning it) or by
  shoving at part throttle with weight transfer — richer defense meta, as the
  fidelity plan intends.
- Weight transfer during a push (reaction at bumper height) loads the
  pusher's rear wheels — captured by §3.3 since the measured accel and tilt
  feed N_i.

---

## 7. Calibration hooks (AdvantageScope-fittable)

| Param | Log signal | Method |
|---|---|---|
| `stator_limit` (30 vs 70) | drive stator current | plateau during hard launch (OQ-1) |
| `supply_limit` effect | supply current + velocity | force falloff vs speed above ~1.3 m/s |
| `steer_rate`, `steer_tau` | CANcoder azimuth | step-response fit on direction flips |
| effective μ | odom decel during max braking | max sustained decel / g |
| `k_drive` (loop stiffness) | wheel velocity vs setpoint | small-signal tracking lag |
| `command_latency_ticks` | cmd timestamp vs odom response | cross-correlation (existing) |
| `h_cg` | not log-fittable | measure/estimate (OQ-4); stop-distance sensitivity is mild |
| `mu_kinetic_ratio`, `scrub v_reg`, ellipse ratio | not log-fittable | observation-tuned (pushing/skid feel) — same honesty note as DESIGN §3.5 |

The parity harness (§10) doubles as the calibration comparator: it prints the
same metrics (stop distance, accel time, shove force, steer settle) that the
logs measure on the real robot.

---

## 8. Performance budget

Context: full battleroom scene runs ≈1.52× realtime; gate 1.5× — **total
headroom ≈ 1.3%**, so this must be ~net-zero vs the chassis model it replaces.

- Cost model: everything vectorizes as `(N_robots, 4)` float64 arrays — steer
  update, kinematics, motor curve, ellipse, wrench sum ≈ **50–70 numpy ops per
  substep for all robots together** (no per-robot Python loop at all). At
  ~1–2 µs/op on tiny arrays: **≈ 80–140 µs/substep**, i.e. 20–35 ms per sim-
  second (250 substeps) ≈ 2–3.5% of a realtime budget in isolation.
- It **replaces** the current per-robot Python loop (6 iterations of ~25 numpy
  micro-ops + Python overhead ≈ 100–200 µs/substep). Net Δ target: **≤ +30 µs
  /substep** (≤ ~1% of the 2.63 ms/substep compute at 1.52×). The
  `mj_contactForce` scan (the actual expensive C-call part) is shared and
  unchanged.
- Discipline to hit it: preallocated work buffers + `out=` in-place ops; store
  steer as (cos, sin) pairs to avoid re-trig; one `arctan2` and zero
  transcendentals otherwise (clip-linear scrub, closed-form supply solve);
  fixed op order (determinism + cache).
- Measurement is the deliverable: `scripts/perf_check.py` before/after on the
  full scene, both models, in the cutover PR. Fallbacks if the gate busts,
  in order: (1) shave numpy call count (fuse via preallocated scratch),
  (2) skip module math for robots that are airborne or at-rest-with-zero-
  command (pure-function early-out, deterministic), (3) move the module inner
  math to a single `numpy.einsum`/stacked-buffer formulation. Solver settings
  are not a lever (pinned).

Purity: mujoco + numpy only, same as today — no numba/cython (would break the
headless-purity + determinism story and the build).

---

## 9. Config

New `DrivetrainConfig` block on the root `Config` (recorded in session headers
automatically, satisfying the determinism contract):

```toml
[drivetrain]
model = "chassis"            # "chassis" | "modules"; flipped to "modules" at cutover

[drivetrain.modules]
# motor (Kraken X60 derived; overridable for calibration)
motor_kt = 0.01937           # N·m/A
motor_r = 0.0328             # ohm
motor_free_speed = 628.3     # rad/s
bus_voltage = 12.0
stator_limit = 70.0          # A  (OQ-1; 30.0 is the alternative reading)
supply_limit = 30.0          # A  (accel only; regen braking stator-limited)
gear_ratio = 4.94
wheel_radius = 0.0445
wheel_inertia = 0.0032       # kg·m² at the wheel (rotor·G² + wheel)
# steer
steer_rate = 20.0            # rad/s azimuth clamp
steer_tau = 0.03             # s first-order lag
cosine_comp = true
# traction / loads
mu_kinetic_ratio = 1.0
ellipse_lat_ratio = 1.0
scrub_vreg = 0.03            # m/s Coulomb regularization
cg_height = 0.18             # m (OQ-4)
accel_filter_tau = 0.05      # s weight-transfer EMA
drive_kp = 400.0             # N/(m/s) per-module wheel velocity loop
desaturate_at = 3.5          # m/s (confirm vs real drive() in rung-1 port)
```

`RobotParams` keeps everything shared (mass, moi, frame, wheel_cof, envelope,
uprightness/tipped rails, latency). The chassis-only band-aid params stay in
`RobotParams`, documented as chassis-model-only, ignored under `"modules"`.
Module positions derive from `frame` (±frame/2) — no new geometry keys.

---

## 10. Test impact

**Keep passing unchanged** (predictions in §5): `test_traction`;
`test_drive_feel::test_release_stop_bites` (~0.8 m), `test_accel_envelope_unchanged`,
`test_wall_release_goes_dead`, `test_angled_wall_release_slide_is_damped`,
`test_transitions_no_overshoot_or_rubber_banding` (steer transient ~0.1 s is
inside the 1.1 s strafe budget); all of `test_contact_stability` (rails kept,
forces bounded by the same μN invariant); `test_pushing::test_head_on_...`,
`::test_idle_drivetrain_actually_applies_force`; `test_determinism`,
`test_purity`, `test_record_resim`, `test_perf`.

**Pins that must move** (re-pinned at the Adam checkpoint, chassis numbers kept
as the A/B reference):

| Test | Old pin | New expectation |
|---|---|---|
| `test_wall_push_held_stays_firm` | force > 0.85·671 N at full stick | ≈354 N at full stick (supply-limited); add a part-throttle case pinning ≈600 N — the "defense stays firm" intent moves to that case |
| `test_pushing::test_idle_robot_resists_shove...` | victim creeps 0.3–4.0 m | victim ≈ immovable head-on (< 0.3 m); keep interpenetration + "pusher force bounded" assertions; add a torque/angled-shove case that DOES displace |

**Mechanical updates**: white-box probes touching `_cmd_vel` /
`apply_substep` internals (`test_drive_feel._probe_planar_force`,
`test_pushing` white-box block) get a model-agnostic probe helper on the
drivetrain interface.

**New tests**: module kinematics unit vectors vs WPILib conventions (order,
optimize/flip, desaturation, cosine comp); motor curve values at
s ∈ {0, 1.34, 3.5, 5.45} m/s for both limit configs; steer-scrub transient
(90° command flip at speed produces bounded decel pulse); slipping-regime
wheel-speed integration bounds; A/B parity smoke (both models pass the shared
feel scenarios).

---

## 11. Staged implementation plan

1. **Seam** — extract `DrivetrainBase` protocol (begin_tick/apply_substep/
   reset + debug probe), move the envelope into a shared component, add
   `drivetrain.model` flag with `"chassis"` default. Pure refactor; full suite
   green; zero behavior change (bit-exact vs main on the determinism test).
2. **Pure functions** — module kinematics + motor curve + ellipse as
   standalone vectorized functions with the §10 unit tests. No sim wiring.
3. **Integration** — `ModuleDrivetrain` behind the flag; determinism, purity,
   and perf smoke green in modules mode; perf_check A/B numbers recorded.
4. **Parity harness** — extend `scripts/feel_check.py` into
   `scripts/drivetrain_parity.py`: runs both models through the drive-feel +
   pushing + contact-stability scenario set, prints a metric table (stop
   distance/time, accel time, wall force held/released, shove displacement,
   stalemate drift, max BADQACC, steps/s) against the §5 target bands. Tune
   the few free params (`steer_tau`, `scrub_vreg`, `cg_height`, `drive_kp`)
   only to land the KEEP rows; MOVE rows are reported, not tuned away.
5. **Re-pin + checkpoint** — apply the §10 pin moves; Adam drives the A/B
   (config flag flip in the app) — this is the fidelity plan's post-rung-4
   checkpoint. His verdict settles OQ-2/OQ-3 residue.
6. **Cutover** — default `drivetrain.model = "modules"`; chassis model kept
   selectable (A/B, regression triage); DESIGN §3.5 updated to point here;
   perf gate re-verified on the full battleroom scene in the same PR.

Dependency: stage 3+ should land after the rung-1 input-chain port so the
envelope semantics feeding this model are the real ones (OQ-2).

---

## 12. Open questions for Adam

- **OQ-1 (drives everything)**: Which drive current limit is actually applied
  on ABOT — stator 70 A / supply 30 A (TalonFX `CurrentLimits`, :127–128) or
  the 30 A at :43? 70/30 predicts your 0.6–0.8 m stops and ~8 m/s² launch
  capability; 30 predicts 1.35 m stops. A single AdvantageScope stator-current
  trace from a hard launch settles it.
- **OQ-2**: On stick release, does the real robot brake immediately (command
  →0, wheels bite) or ramp down through the 4 m/s² slew (≈1.5 m coast + ~0.9 s
  wall grind after release)? The approved sim feel implies the former; rung-1
  will read the code, but if the code says "symmetric slew" we need your call
  on which behavior the sim should match (code vs observed robot).
- **OQ-3**: Pushing re-pins (§6): full-stick sustained shove drops ~671→354 N
  and a braked idle robot becomes near-immovable head-on. Physically right for
  a power-limited swerve — but it changes the defense meta you approved.
  Verdict at the rung-4 drive checkpoint.
- **OQ-4**: CG height — is ~0.18 m a fair estimate for the real robot
  (battery low, superstructure light)? ±5 cm swings stop distance ~±0.05 m
  and launch wheelspin onset; a tape-measure guess is plenty.
