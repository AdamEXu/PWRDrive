# PWRDrive v1 — Design

FRC team 4765 robot simulator for the 2026 REBUILT game. v1 is a local 3D physics
sandbox: up to 6 human/scripted-driven robots on one M3 Max, believable fuel physics,
abstracted shooting, real 3D camera feeds, top-down driving view, session recording.
No training, no networking, no perception — but architected so those slot in later.

Ground truth lives in `docs/ground_truth/` (manual facts, robot code constants,
dashboard asset conventions, engine benchmark); requirements in `docs/REQUIREMENTS.md`.
When this doc disagrees with ground_truth, ground_truth wins and this doc is stale.
Reviewed 2026-07-04 (opus + gpt-5.5 independent passes); review fixes folded in.

## 1. Engine decision: MuJoCo

**Pick: MuJoCo 3.x** — one engine for physics *and* all rendering (perspective robot
cameras + orthographic top-down, same scene).

Why it beats the alternatives against the two deployment modes:

| Requirement | MuJoCo | Isaac Sim/Lab | Genesis | PyBullet | Rapier |
|---|---|---|---|---|---|
| Native Apple Silicon realtime | ✅ official arm64 wheels | ❌ Linux/CUDA only | ⚠️ immature on Mac | ✅ but aging | ✅ |
| GPU-massively-parallel later | ✅ MJX / MuJoCo Warp on CUDA, same MJCF | ✅ | ⚠️ | ❌ | ❌ |
| Headless offscreen render | ✅ EGL/GLFW/OSMesa | ✅ | ⚠️ | ⚠️ | ❌ none |
| Ortho + perspective cams in one scene | ✅ (`projection="orthographic"`) | ✅ | ✅ | ⚠️ | ❌ |
| Deterministic seeded runs, single machine | ✅ (settings pinned, §3.1) | ⚠️ | ⚠️ | ⚠️ | ✅ |
| Python-native, pip-installable | ✅ | ❌ | ✅ | ✅ | ✅ |

Benchmark on the actual target machine (`docs/ground_truth/engine_benchmark.md`):
504-fuel worst case + 6 robots plowing through piles = **3–4× realtime single-threaded**,
top-down 1080p ortho renders at 56 fps, robot cams 90–106 fps. Comfortable margin; no
split-engine 2D toolkit needed.

Future-training caveat, stated honestly: MJX today handles hundreds of free bodies
poorly; a 504-ball scene will not vectorize to thousands of envs as-is. That is a
*training-time* problem with training-time answers (MuJoCo Warp, reduced-fuel
curricula, fuel-as-particles approximations) and does not affect the core API contract
— the Gymnasium wrapper wraps `Sim` regardless of backend. v1's job is to not preclude:
physics core stays display-free, deterministically re-simulatable, and MJCF-defined,
which is exactly what MJX/Warp consume. Game logic (fuel state machine, scoring, FSM)
is written array-oriented over `State` (numpy, no per-ball Python objects, MuJoCo
handles isolated behind `model.py`/`sim.py`) so a future vectorized backend ports the
logic instead of rewriting it.

GLTF path: MuJoCo does not load GLTF. The asset pipeline (`pwrdrive.assets`) converts
GLB → OBJ meshes (trimesh) at build time, cached under `assets/build/`. Tradeoff
accepted: one-time conversion + loss of GLTF scene graph (we re-express joints in
MJCF from `robot-rig.json`, which is richer anyway). Visual parity conventions
(bumper colors red `0xdd1111` / blue `0x1111dd`, camera framing) are reimplemented in
MuJoCo materials/cameras — we do not wrap Three.js.

## 2. Package layout

```
pwrdrive/
  config/       # pydantic models + TOML loader; the single config root
  assets/       # GLB→OBJ conversion, MJCF generation for field/robot/fuel; build cache
  core/         # HEADLESS sim. See §3.0 purity contract.
    model.py    #   MJCF scene assembly from config (field + N robots + fuel pool)
    sim.py      #   Sim: the stable API (§3.2)
    drivetrain.py # swerve motion model: chassis-speed cmd → traction-capped forces
    intake.py   #   physical capture region + tunable capture model
    shooting.py #   abstracted shot validity + flight scheduling
    shooter.py  #   flywheel + turret dynamics and the shot-accuracy terms (§3.6)
    match.py    #   match FSM, hub schedule, assessment windows, game-data synthesis
    scoring.py  #   two-part scoring (§3.7): phase/hub parity port + sim-native points
    fuel.py     #   fixed fuel pool state machine (§3.6)
  control/      # control sources: HumanController | Idle | Scripted; hot-plug HID
  render/       # offscreen renderers over core state: top-down ortho, robot cameras
  record/       # session recording/replay (documented schema, §6)
  app/          # the local sandbox: window, HUD, live/replay modes, wiring
```

Dependency rule: `core` imports only mujoco/numpy/config. `render`, `control`, `app`
import `core`, never the reverse. A future Gymnasium wrapper is `wrap(Sim)` — zero
physics changes.

## 3. Simulation core

### 3.0 Headless-purity contract (enforced, not asserted)

- `core` may call only the physics API: `mujoco.MjModel/MjData/mj_*` functions. It
  must NEVER touch `mujoco.Renderer`, `mujoco.gl*`, or any GL context — that boundary
  is *inside* the mujoco package, so an import-graph lint is insufficient.
- Enforcement is run by hand: `make headless-test` runs the purity and determinism tests
  with **`MUJOCO_GL=disable`**, including a grep-lint banning
  `Renderer|GLContext|glfw|egl|osmesa` tokens in `core/`. `make linux-proof` runs the full
  reset → step → state → record cycle and the same tests in a bare Linux container with
  **no GL libraries available**: that is the "headless core proven on plain Linux host"
  DoD item, not a vague smoke run.
- `control/` initializes only SDL's joystick subsystem (no video); the app owns all
  display/video init. Headless hosts never touch SDL video.

### 3.1 Time base & determinism contract

- **Physics: fixed 4 ms** timestep. **Control: 50 Hz** — one control tick = exactly
  **5 physics substeps**; controls are held constant across the 5 substeps. Realtime
  pacing lives in `app`; headless callers step as fast as they want.
- **Pinned solver settings** (first-class config keys, written into every session
  header): `solver=Newton, iterations=20, integrator=implicitfast, cone=pyramidal,
  jacobian=sparse, warmstart=on, threads=1`. Single-threaded MuJoCo is mandatory —
  contact-island threading is a nondeterminism source. (CG/50 benchmarked faster but
  Newton is committed for accuracy; revisit only via a config change that shows up in
  session headers.)
- **Guarantee**: bit-exact re-simulation given (seed, config, binary versions) on the
  same machine — not tolerance-bounded, and not cross-platform. All model RNG (staging
  jitter, hub-exit selection, capture rolls, FMS tiebreak) draws from one seeded
  `numpy.Generator` in a documented call order.
- **Determinism test**: run the same seeded session twice (scripted controls),
  diff full state trajectories for bit-equality; runs in `make headless-test`.
- Recorded *replay* is state playback (supports scrubbing), but recordings are also
  re-simulatable: the session header carries seed + full resolved config + package
  versions, and the per-tick control inputs are recorded — so BC/training can re-run,
  not just re-watch.

### 3.2 The Sim API (the contract everything future hangs on)

```python
sim = Sim(config)                      # compiles MJCF once; fixed body pool
sim.reset(seed: int) -> State         # deterministic staging
sim.step(controls: Controls) -> State  # advances EXACTLY one 50 Hz control tick
sim.state() -> State                   # current state, no advance
```

- `Controls` (versioned schema, current `CONTROL_SCHEMA_V3`): per-robot dataclass — chassis
  command (vx, vy, omega — field-relative m/s, rad/s), intake_active: bool, extake: bool
  (added in V2), shoot: bool. No free-form dt anywhere in the API — the tick is fixed by
  config. (History: `CONTROL_SCHEMA_V1` was chassis + reserved flags; V2 adds `extake`;
  V3 adds `wrist_cmd`.)
- `State` (versioned schema, current `STATE_SCHEMA_V7`): numpy-backed, fixed shapes for a
  given config: match (clock, period, shift index, hub states + deactivation
  timestamps, scores, RP progress, synthesized game data); robots[N] (pose2d + z,
  quat, vel, hopper count, control source id, last controls echo); fuel[504]
  (pos, vel, state enum — see §3.6 — owner robot id, stable ball id). This is also
  the recording row (recording schema `RECORDING_SCHEMA_V1`, §6) and the future
  observation-extraction surface: a Gym wrapper selects/transforms from State; it does not
  reach into MuJoCo. (History: `STATE_SCHEMA_V1` was robots-only; V2 added the fuel block;
  V3 the fixed-width match block; V4 the intake-impact/deployed fields; V5 intake damage;
  V6 the flywheel/turret block; V7 the flow-through path block. See `core/sim.py` for the
  full per-version field list.)
- Mid-episode mutation: control *sources* are an app concern (hot-plug remapping never
  touches core — core just receives `Controls` each tick). Config is immutable for a
  Sim instance's lifetime; tunable-param sweeps = new Sim.

### 3.3 Field

**The field CAD and the official drawings are the geometric source of truth** (official sizes with
their sources: `pwrdrive/official_field.py`) (Adam's call, 2026-07-05,
after tag misalignment exposed a manual-vs-CAD position conflict — the CAD and the
WPILib tag map agree with each other; the manual's prose positions were ~0.6 m off
and even disagreed with our own robot code's AimPoint constants). Colliders are
GENERATED from the converted CAD group geometry (`scripts/gen_field_from_cad.py` →
`assets/field/rebuilt_2026_v2.toml`, provenance-stamped, staleness-guarded by test; the default is
still the older `rebuilt_2026.toml`, and the table below describes the v2 file);
visual meshes render at native converted positions (no anchoring); AprilTag quads at
WPILib `2026-rebuilt-welded.json` poses sit flush on CAD faces **by construction**
(asserted ≤2 cm per tag in tests). Manual dims are demoted to sanity assertions that
warn loudly if a future CAD swap deviates (field 16.541 × 8.069, trench clearance
≈0.565, bump height ≈0.165, hub ≈1.19²). Zone boundaries come from the CAD's painted
gaffer-tape lines (the ALLIANCE ZONE line is NOT the hub line — hub sits 0.62 m
inboard of it). Frame: WPILib blue-origin. Per-element metadata carries a cost weight
(future pathfinding), not binary blocked/free. One deliberate physics-over-CAD
override: alliance walls at 2.0 m (containment).

Collision primitive SHAPES per element (positions/sizes from CAD; the manual column
documents the original dimension intent, now assertion-only):

| Element | Collider | Interaction it must support |
|---|---|---|
| Carpet | plane | everything |
| Guardrails | boxes, 0.508 m tall | fuel/robot containment |
| Alliance walls | boxes, ~2.0 m tall (0.935 m base + 1.07 m polycarb, manual p29) | containment defense-in-depth: nothing physical leaves over an alliance wall |
| BUMP ×4 | two 15° ramp boxes ending in the CAD's 15 mm toe lip + 8 mm flat crest | robots drive over without face-planting; fuel rolls over/settles against |
| TRENCH ×4 | base plates and leg boxes + **a roof arm at 0.565 m** (22.25 in clearance), 0.15 m deep on the fixed arm (low y, scoring table side) and 0.10 m on the hinged one (high y, audience side), with the tag plate on top | robots pass under iff actually short enough; fuel passes under, and over the arm |
| HUB ×2 | 1.19 m square body to 1.83 m around a hexagonal opening 1.06 m across flats, net on the NEUTRAL ZONE side; shots are caught at the opening | robots/fuel collide with the outside; four exit lanes give balls back 0.765 m up, onto a robot parked there |
| DEPOT ×2 | three bars 76 mm wide and 28.6 mm tall, open to the wall | staged fuel stays put, robots feel the bars; a lowered intake passes over them (the real rollers ride 58 mm up) |
| TOWER ×2 | two uprights 0.82 m apart, 1.016 m from the wall, three rungs and a low base plate | robots and fuel get between and behind the uprights; no climb interaction |
| OUTPOST ×2 | openings in the alliance wall: the chute 0.714 m up, the corral opening at 48 mm | a robot catches from the chute; fuel pushed through the floor opening goes to the human player (§3.6) |

Whether OUR robot fits under the trench is decided by the robot GLB's real height at
asset-build time and then *enforced by the ceiling collider* — the sim doesn't need a
policy either way.

### 3.4 Robots ×6

Floating-base bodies. Collision: bumper box at BUMPER ZONE height (63.5–146 mm) +
coarse superstructure boxes from the robot GLB bounding volumes (underside clearance
modeled so BUMP crests interact honestly). **Trench passage: Adam confirms the real
robot fits under the trench** (GLB frame measures 0.568 m vs 0.565 m clearance —
within build tolerance), so the robot's collision height is capped at 0.56 m
(`robot.collision_height` in config) to guarantee passage under the exact-height
ceiling collider; visual mesh unaffected. Visual: converted robot GLB, joints
(turret, intake wrist) driven kinematically for cameras/replay — the turret joint takes
the simulated slew angle (§3.6), so the rig shows the real tracking lag. Alliance bumper color
material per robot (red 0xdd1111 / blue 0x1111dd).

**Mass: 57 kg default** (competition robot + battery + bumpers class). PathPlanner's
100.089 kg is physically improbable (FRC-class ≈ ≤68 kg) and mass drives every contact
behavior the DoD cares about — the wrong-but-official value is available as an
explicit config override, not the default. MOI default 4.0 kg·m² (box-consistent with
57 kg × 0.5842 m frame + bumpers), tunable. **Flagged for Adam.**

### 3.5 Swerve motion model

Commanded chassis speeds (vx, vy, ω) → velocity-tracking PD forces/torque on the
floating base, with two hard physical caps:

1. **Traction cap**: total commanded planar force clamped to μ·N (μ = wheelCOF 1.2
   from PathPlanner, N = current normal force — so slope/weight-transfer reduce
   authority); yaw torque clamped analogously via module lever arm (0.413 m). This is
   what makes pushing matches honest — without it a velocity tracker has infinite
   shove authority. A pushed robot's tracker saturates at the same cap.
   N is kept *physical* (step-7 contact-stability fixes, tunables in `RobotParams`):
   measured collision-normal spikes are clamped to `traction_normal_ceiling`×m·g;
   only non-fuel contacts ground the robot (weight on balls ≠ wheels on carpet); the
   m·g floor applies only near-level; and authority + command execution taper to
   zero as the robot tips (past ~18° fading, gone by ~32°), with a frame-on-carpet
   drag surrogate (brake-only) replacing wheel grip — a tipped robot can neither
   power over a ball pile nor drive on its bumper edge, and it doesn't glide.
   Contact conditioning under the pinned Newton/20 solver: the robot shell is a
   frictionless condim=1 collider (a μ≈0 pyramidal cone is numerically degenerate
   and caused non-converged multi-kN solver impulses in grinds), and robot-ball
   contacts are softened via explicit MJCF pairs so a trapped foam ball compresses
   and squirts instead of rigidly coupling two 57 kg boxes (`fuel.robot_ball_*`).
   The condim=1 shell costs nothing in tangential fidelity *because* the drivetrain
   applies the tractive force itself — including on the four wheel colliders below.

1a. **The robot stands on its module track, and the tractive force acts at the
   contact patch.** Four massless wheel colliders sit at ±`module_offset` (0.2921 m)
   with their bottoms on the carpet datum; the bumper box is lifted
   `model.BUMPER_CLEARANCE` = 20 mm (below the 63.5 mm BUMPER ZONE floor, so nothing
   a real bumper strikes stops being struck). Each module's ground force is written
   into `xfrc_applied` at its own patch — `cg_height` below the CoM — instead of at
   the CoM with the pitch and roll channels zeroed, so a manoeuvre generates its real
   overturning moment (168 N·m at full traction, against 163 N·m of restoring moment
   at the static load) and MuJoCo resolves it against the wheel contacts. Pitch, roll,
   load transfer and tip-over are then **one** mechanism: the moment tilts the robot,
   the tilt shifts the measured per-wheel normals (front/rear 197/82 N about a 140 N
   static share under a 9.5 m/s² stop), and `drivetrain.wheel_normals()` reads them
   back. `cg_height` is read by the 3D sim for the first time here — as the `<inertial>`
   offset and as that lever arm — so the tip threshold `g·module_offset/cg_height`
   = 11.46 m/s² is a property of the model rather than a number in a docstring.
   Attitude stays small and should: a suspension-free robot on solid tread pitches
   0.22° under maximum braking, and the wheel contact carries the only compliance
   there is (`model.WHEEL_SOLREF`, 1.77 mm of static sag ≈ an 11.9 Hz bounce).
   **Whether the friction circle reads the transfer is `RobotParams.load_transfer_grip`,
   and it is OFF** for docs/sim2d.md §2.3's reason: `cg_height` is an estimate and the
   identified torque law was already fitted through the real robot's load transfer, so
   applying it twice cost pooled vx RMSE 0.173 → 0.230 m/s on `2026-08-08_16-55-54`.
   Turn it on once `cg_height` is measured. `tests/test_load_transfer.py`.
2. **Command envelope** from robot code, applied to the commanded velocity profile.
   Neither velocity term is the `SwerveConstants` number read literally:
   * **Translation is a per-axis square**, 3.5 m/s on each of vx and vy independently
     (`fromPercentToVelocity`, `SwerveSubsystem.java:266-267`), so the reachable set has a
     4.950 m/s diagonal. It is *not* a 3.5 m/s speed disc.
   * **Yaw is 7.6045 rad/s**, not π. `kRobotMaxTurnSpeed = π` clamps a module SURFACE
     SPEED, not a yaw rate: `SwerveDrive.java:76-78` scales `Wheel.normal` to modulo omega
     and `Wheel.java:16` defines `normal = (pos.y, -pos.x) = -(ẑ×r)`. On the square ABot
     base every module sits at L = 0.41309 m, so the executed yaw rate is
     `-omega_code / L` and the clamp lands at `π / L = 7.6045 rad/s`. The Pigeon rate gyro
     peaks at 7.751 / 7.824 rad/s across the 2026-08-08 logs and `actuallog`.
   * Acceleration terms are **chassis-path only**. Under `drive_model = "module"` the
     command is clamped and handed straight to the drive torque law (item 4) with no slew
     and no anti-windup — which is what 2026Rebuilt does, since it has no `SlewRateLimiter`
     anywhere. `max_accel` / `max_decel` / `max_alpha` / `max_alpha_decel` and the two
     `envelope_windup_band` terms are measured OUTCOME statistics of the real robot, so
     applying them on top of a torque model that produces the same outcomes counts the
     plant twice. See `docs/swerve_envelope_calibration.md` for their provenance.

   > **Deployment obligation.** `omega` everywhere in this sim (`Controls.chassis[:, 2]`,
   > `RobotParams.max_omega`, `State.robot_vel[:, 5]`) is a **CCW-positive physical yaw
   > rate in rad/s**. A controller trained here must multiply its omega by **−L = −0.41309**
   > before handing it to `SwerveDrive.driveWithGyro`. Skipping the conversion spins the
   > robot the wrong way at 2.42× the intended rate. `PathPlannerSubsystem.java:60-64`
   > reaches `drive0` via `DriveType.RAW`, which applies **no** clamp at all, so a policy
   > on that path must also enforce the envelope itself.

Seeded params, all calibratable: accel/decel shaping, command latency (default 1 tick),
force cap scale. **Calibration scope honestly stated**: AdvantageScope logs fit the
free-driving envelope (accel curves, latency) only; pushing/defense fidelity comes
from mass + μ + cap and gets tuned by observation — open risk, not log-solvable.

3. **Module azimuth is real state** (`RobotParams.drive_model = "module"`, the default).
   The envelope's chassis command is decomposed into four module velocity vectors exactly
   as `SwerveDrive.drive0` does, angle-optimized, held for the 20 ms control tick, and each
   azimuth then chases its setpoint through a first-order loop
   `θ̇ = clamp(steer_k·wrap(θ_cmd − θ), ±steer_rate_max)` integrated at the 4 ms substep.
   Each module's force lies along **its own heading**, so cos(azimuth error) scaling and
   the sin(error) side force are emergent rather than fitted. Without this the sim grants
   free instantaneous direction changes — the single most exploitable non-physicality left
   in the drivetrain, and one a policy finds immediately.

   * `steer_k = 4.0 1/s`, identified by open-loop rollout against `Wheels/*/currentAngle`
     (per-module best 3.90–4.20 over 8 module-log fits; pooled RMSE 1.581° against a signal
     quantized at 0.088°). First-order beats the best pure rate limiter 7.7× and an instant
     azimuth 66× on the same objective.
   * **Angle optimization is ON.** The claim that it is not comes from reading
     `WheelMoverTalonFX.java:144-147` — `drive(Angle, LinearVelocity)`, the unoptimized
     overload, which is not the entry point. `SwerveDrive.java:79` calls
     `wheel.getMover().drive(Vec2, double)` (`WheelMover.java:52-57`), which runs
     `optimizeVector` (`:6-30`) first. Telemetry settles it: max
     `|wrap180(requestedAngle − currentAngle)|` = 89.87/89.74/89.47/89.07° over the four
     modules of `2026-08-08_16-55-54`, zero samples above 90°. So a 180° command reversal
     costs **no** azimuth travel (it flips the drive sign); a 90° direction change costs a
     full 90° slew.
   * Comparison is against the **simulated** azimuth, mirroring `optimizeVector`'s use of
     `getCurrentAngle()`, so a flip can land mid-slew and reverse the drive sign partway
     through a turn — observed 1–3 times per module per log.
   * Independent validation: rebuilding the module setpoint from the logged joystick axes
     with this exact kinematics reproduces `Wheels/*/requestedAngle` to **0.34° RMSE /
     0.000° median** (127° without the optimizer) and `Wheels/*/requestedMps` to
     **1.9e-16 m/s**, which also pins the axis-to-setpoint transport delay at **zero** ticks.

4. **Drive force is one torque law**, built forward from the motor rather than fitted to
   an acceleration statistic (`drivetrain._drive_force`). Per module, per 4 ms substep: the
   robot's own Phoenix Slot0 `VelocityVoltage` loop sets an applied voltage against the
   module's rolling speed `v_roll = v_ground·û`; the Kraken's torque-speed line turns that
   into stator current against back-EMF; `drive_stator_limit` and a battery-side power
   limit bound it; and the pack's internal resistance sets the bus. Launch acceleration,
   its droop with speed, terminal velocity, braking authority and stall push are all
   **outcomes** — there is no acceleration constant anywhere in the module path.

   * **Force authority is symmetric in wheel direction** by construction (the only bounds
     act on |I|), so a module reversed by `optimizeVector` is neither stronger nor weaker.
   * **Terminal velocity is real**: at `v_roll = V_bus/kE_w` the loop can no longer push
     current, so there is nothing to clamp and no minimum-acceleration floor.
   * **Braking is asymmetric on purpose.** Phoenix's supply limit caps battery *draw*, not
     regen, so braking sees only the stator limit while motoring is power-limited. The log
     agrees: same estimator, `2026-08-08_16-55-54`, 1–2 m/s bin — 4.12 m/s² accelerating,
     9.28 braking.
   * **The battery is not a second authority law**, it is the supply the one law draws
     from, and it is the only thing in the model that takes authority away when a policy
     asks for everything at once: `V_bus` relaxes toward `V_oc − R_pack·ΣI_supply` with a
     40 ms time constant. The sag is large and it is the dominant droop mechanism — on
     `2026-08-08_16-55-54` the measured bus median at 1.5–2.5 m/s of module speed is
     11.61 V idle, 11.35 V cruising, 11.87 V braking and **8.48 V accelerating** — and it
     rises under regen, measured to a max 14.57 V.
   * **`R_pack` and `drive_supply_limit` are jointly identified**, against two independent
     observables, and neither is identifiable alone: acceleration pins the supply *power*
     `I_supply·V_bus` (the motoring branch is a power limit), while the logged bus pins the
     *sag depth* `R_pack·4·I_supply`. Scoring only the first is how the drivetrain shipped a
     pack that sagged 1.25 V where the log sags 2.8; correcting the resistance to 0.050 Ω
     then forces the supply limit to 14 A to hold the calibrated power fixed. Replay bus
     RMSE 0.934 → 0.671 V and 1.120 → 0.844 V with every drivetrain metric unchanged.
   * **The pack is a relaxation, not an instantaneous solve, and that is load-bearing.**
     Wherever the velocity loop rails at the bus and the supply limit is not binding, a
     substep's bus error returns with gain `−4·R_pack/motor_resistance` = −6.1, so an
     instantaneous update limit-cycles: the bus alternated 8.62 ↔ 14.60 V and the stator
     current +20.6 ↔ −19.9 A at 250 Hz, capping top speed at an artifact. `battery_tau` is
     a stability requirement, not a measurement — see `RobotParams`.
   * **Open finding, stated rather than tuned away**: the 30 A supply limit the robot
     configures cannot reproduce this robot; ~14 A does. See the `drive_supply_limit`
     comment in `RobotParams` for the evidence, the rejected mass hypothesis, and the
     one-session experiment (`Logger.recordOutput(getSupplyCurrent())` per module) that
     settles it. The same experiment splits `battery_v_oc` — currently the pack's *enabled,
     drivetrain-idle* bus, so it absorbs a standing mechanism load that is neither small nor
     constant (`Shooter/VelocityRPM` never reaches zero while enabled and its median differs
     by 850 RPM between the two logs) — into a true open-circuit voltage and an accessory
     current.
   * **The accessory load and the brownout it causes** (`pwrdrive/dynamics/power.py`).
     Wrist, roller, index, shooter flywheel and climber sum into one `accessory_current`
     argument to `step_modules`, which joins the drivetrain's supply current in the same
     pack. It is referred to `PowerParams.standing_a` — the wrist on its bottom stop plus
     the shooter holding setpoint, the state the *drivetrain-idle* samples above are
     dominated by — so the identified bus is reproduced exactly at that pose and only
     *departures* move it: raising the intake to its DEFAULT MIDDLE idle costs ~9 A
     continuously, the roller 18.5 A (61 A for the first 0.15 s), a ball out the turret the
     measured 12.7% of flywheel speed and a current-limited recovery, the climber its
     duty-weighted 2.2 A over ENDGAME. Below `battery_v_floor` the roboRIO trips: outputs
     are disabled, the Talons coast, every mechanism stops drawing, and the unloaded pack
     recovers through a 7.5 V release with a 0.10 s dwell. A/B on identical seed and chassis
     command, full throttle from rest: 0.84 s to 3 m/s and a 7.544 V floor with the
     drivetrain alone, 1.20 s and 6.698 V with the intake and shooter held, three brownouts
     against none. Both the current sum and the 12.5 mΩ pack resistance it was regressed
     against are output-side numbers; see the units note at the top of `power.py`.
   * **Known limitation, unchanged**: there is no wheel-speed state, so a module whose
     force is traction-clipped does not spin up and the loop never sees the slip it caused.
     Forward drive is torque-limited (motor ceiling ~9.5 m/s² against μg = 11.8), so the
     regime is narrow but not empty — one module of the `16-55-54` launch reads 2.77 m/s
     while the chassis is at 1.55. Do not use this sim to study wheel slip. That same
     missing state is why the per-module integral term is off (`drive_ki = 0`): four
     integral controllers fed the same rigid chassis projection are over-determined and
     fight each other.

5. **Domain randomization + a sensor model** (`core/randomize.py`, `core/observe.py`), both
   off by default. A policy trained against one plant and against ground truth learns a
   robot that does not exist; these two make the sim a *family* of robots seen through a
   *fallible* estimator.

   * **Sampled once per `Sim.reset`** from an RNG child spawned **last**, so children 0–2
     (match / shooting / chute) keep their bytes and `dr.enabled = False` reproduces the
     pre-DR trajectory exactly — verified: the whole `replay.py` report on both logs is
     byte-identical with the feature in place. Same seed → same draw → same trajectory,
     including with the sensor model live.
   * **Randomized:** mass, yaw MOI, μ, drive efficiency (per module), pack `V_oc` and
     `R_pack`, steer gain, per-module azimuth zero error, command latency, control-loop
     overruns, and the sensor model. **Deliberately not randomized**, each for a stated
     reason: the two current limits (only the product `efficiency·current/mass` is
     identifiable, so randomizing three factors of one product is three parallel claims
     about one quantity), `module_lat_kp` (its rotational pole is the model's tightest and
     the MOI floor would put a raised gain over the oscillation bound), and `battery_tau`
     (unidentified, and it is what keeps the pack update stable). Every range's provenance
     — the measurement and the script, or an explicit "construction bracket, not a
     measurement" — is on the matching `DomainRandomization` field.
   * **Latency is randomized as a delay AND as dropped ticks.** The measured loop clock has
     essentially no sub-tick jitter (median 20.00 ms, p90 20.18, p99 21.16), so modelling
     jitter below a tick would be invention; all of the real variance is in the tail, where
     the loop misses its deadline entirely on 0.12% of ticks for a mean of ~3 ticks. A
     missed deadline is **not** extra latency: no DriverStation sample is taken, `drive0`
     never runs, and the Talons hold the setpoint they already have — so the sim freezes
     the latency queue and suppresses the setpoint recompute rather than delaying a command
     that, on hardware, was never read.
   * **`Sim.observation()` is the policy's surface; `State` stays ground truth.** Yaw comes
     from a gyro whose bias random-walks and whose rate arrives on a 10 Hz sample-and-hold
     (the measured Phoenix status-signal period), and the reported *heading* integrates
     that biased rate, so a long match differs from a short one. Position is odometry: the
     travelled path is scaled (wheel scrub, measured at 0.92 / 1.03 / 0.99 across three
     logs — it straddles 1.0, so there is no correction to apply, only a spread to be
     robust to) and the reported point is noisy. Everything is delayed by whole ticks. The
     model is provably inert on dynamics: an aggressive sensor config produces byte-identical
     physics.
   * **Recordings do not yet carry the draw**, so a session recorded with `dr.enabled` is
     not re-simulable from its header alone — read `Sim.domain` and store it alongside.

Individual steer/drive **motors** are still not simulated as MuJoCo joints: the measured
steer system is first-order at 0.25 s while its mechanical pole is ~9 ms, so a kinematic
integrator is both the honest and the cheap choice, and the drive side is a lumped
torque-speed line rather than four MuJoCo wheel joints. BUMP-climb validation is a
step-2 acceptance test: robot mounts a BUMP at speed without high-centering or
teleport-like glide.

### 3.6 Fuel: fixed pool state machine

**The MJCF body pool is fixed at compile time** (504 default, config up to 600).
Fuel never gets created/destroyed at runtime — balls transition through states:

`IN_PLAY` (free body on field) → `HOPPERED` (captured: contacts disabled, and kinematically
carried along the intestine polyline INSIDE the robot at its place in the feed queue, so the
ball stays a visible object the whole way through, owner = robot) → `IN_FLIGHT`
(abstracted shot: parked, arrival timer running) → `IN_PLAY` again (recirculated out
a HUB exit) — plus `CHUTE_QUEUED` (outpost chute reservoir, fed onto the field by a
scripted human-player policy with tunable rate) and `DEPOT_STAGED`/preload initial
placements per the manual staging table (24/depot, 24/chute, ≤8 preload/robot,
360–408 neutral zone with seeded jitter in the 5.23 × 1.83 m staging box).

A ball that leaves the field goes `IN_PLAY → CHUTE_QUEUED` at the end it left from
(`fuel.out_of_bounds_margin`) and re-enters through the same human-player chute policy.
Balls do leave — a pile squeeze lobs one clean over the 0.508 m guardrail — and without
this the pool of playable fuel shrank monotonically over a match, which is not the game.

Every ball has a stable id for the whole session → fixed-width recording (§6).

- **Intake state machine**: wrist deployed/stowed (deployed required to capture;
  visual joint mirrors it), intake/extake/off. Capture is a distance test against the
  intake collider capsule at its LIVE wrist angle, so the reach follows the arm; a ball
  in contact while deployed+running passes a seeded capture roll after a tunable dwell,
  scaled by approach speed and by a cosine lobe on approach angle → `HOPPERED`. The path
  is a SERIAL queue along a polyline through the robot, not a counter: balls hold one
  diameter apart, cannot pass each other, and a jammed ball is a wall. A jam clears only
  when the newest intaked ball is driven into it (Adam's ground truth) or on extake — the
  real `Unclog`. Failures get shoved physically — driving through a pile scatters it.
- **Shooting (abstracted)**: shot valid iff (a) bumpers at least partially in own
  ALLIANCE ZONE (G407), (b) LOS raycast from turret to own HUB opening not blocked by
  a robot, (c) tunable range/pose envelope. LOS is a *sim gameplay abstraction* (the
  real robot code has no LOS check — `robot_code.md` §9), so it's tunable/disableable.
  Valid → ball `HOPPERED→IN_FLIGHT`, arrival after `t = 0.295·d + 0.433 s` (our
  shooter's empirical model). Invalid → configurable (refuse | miss-and-eject).
- **Shooter mechanism** (`core/shooter.py`, seeded from `mechanism_parameters.md` §3-§4):
  position validity is necessary, not sufficient. Two flywheels track
  `rpm = 135·d + 1928` through a 5 813 RPM/s current-limited ramp into a `τ = 0.099 s`
  tail, lose 12.7% per ball (follower 18% deeper) and coast down at 0.197/s; the turret
  slews at ≤ 4.0 rad/s with the measured 1.66 deg-per-rad/s tracking lag, so a yawing
  chassis presents it with a target it can fall behind or lose entirely. The indexer feeds
  only when BOTH wheels are inside the 60 RPM band and the aim error is inside 4.584 deg
  (`ContinuousShooter.java:115-123`); a shot that clears both gates still resolves its
  outcome against residual aim error, residual wheel speed, chassis yaw at release, and
  range beyond the 4.436 m the shot model was regressed over.
- **Recirculation**: on scoring assessment, ball waits a tunable processing delay,
  then re-enters `IN_PLAY` ejected from one of the 4 HUB base exits (seeded uniform
  pick) with a small seeded exit velocity into the NEUTRAL ZONE.
- Physics seed defaults (manual doesn't specify; empirical, tunable): mass 215 g
  (midpoint of 0.203–0.227), restitution ≈ 0.3, sliding friction ≈ 0.6.

### 3.7 Match FSM & scoring (two parts, different parity targets)

**Part 1 — phase/hub parity port** (target: `MatchStatusCalculator`, mirrored + tested
against the Java semantics): period boundaries AUTO 20 s → TELEOP 140 s (TRANSITION
<10, SHIFT1 <35, SHIFT2 <60, SHIFT3 <85, SHIFT4 <110, ENDGAME <140); hub
active/inactive schedule (shift1/3 vs shift2/4 alternation, both-active in
AUTO/TRANSITION/ENDGAME); game-data `"R"/"B"` semantics (`"R"` deactivates red in
shift 1, default deactivates blue); HUD-only `HUB_WARNING` = the 3 s before the hub goes off
(manual Table 5-3). Between AUTO and TELEOP the robots are disabled for 3 s (manual 6.4).
`match.rules = "old"` keeps the clock of recordings from before: no pause, warning after.

**Part 2 — sim-native point scoring** (target: manual Tables 6-4/6-5; this logic does
NOT exist in the robot repo). The `ScoreState` data model is complete even where
mechanics are stubbed: per-alliance fuel-by-phase counts; tower level entries per
robot (AUTO L1 15 pts with the max-2-robots cap enforced, TELEOP 10/20/30, one level
per robot) — enterable via scripted/manual hook only, no climb mechanics; foul
credits (MINOR 5 / MAJOR 15); card/DISABLED/DQ/RP-ineligible flags (recorded fields,
manual injection in v1); RP computation (ENERGIZED/SUPERCHARGED/TRAVERSAL) with an
**event-tier enum** selecting the Table 6-5 threshold row; win/tie RP.

**The seam (synthesized game data)**: there is no FMS, so the sim originates what FMS
provides on the real field. `scoring.py` accumulates `auto_fuel[RED/BLUE]`; the
counters latch at AUTO-end **+ 3 s assessment window** (in-flight balls arriving ≤3 s
after 0:00 count as AUTO); the FSM then synthesizes game data — leader's hub inactive
in SHIFT 1, seeded-RNG pick on tie — and the Part-1 schedule consumes exactly that
value, mirroring `doesGameDataDeactivateUsInShift1`.

**Scoring grace windows** (distinct from the HUD warning state): a ball scores iff
its own hub was active at arrival, OR the hub deactivated ≤3 s before arrival
(manual: "assessment continues 3 s after the HUB deactivates"). Same 3 s windows
apply after AUTO 0:00 and match-end 0:00. With flight times of 1.0–2.8 s these
windows are gameplay-relevant, not corner cases.

**Fouls**: `core/fouls.py`, one definition for this simulator and `sim2d.match`: G403, G405,
G407, G408, G210 and G415 to G420, with what each means here at its head. On by default,
`match.fouls = false` turns them off.

## 4. Control

- Control sources per robot (config): `human:<controller-id>` | `idle` |
  `scripted:<name>`, plus a separate per-robot `auton` source that runs during AUTO
  (human input is FMS-blocked; any non-human source is legal). Future:
  `policy:<checkpoint>`, `sitl` — same interface, for BOTH slots. The endgame is
  explicitly `auton = "policy:<checkpoint>"`: the trained policy IS the competition
  auton (that's the point of the sim → training pipeline); `scripted:auton_shoot` is
  the v1 placeholder holding its seat.
- SDL game controllers via pygame-ce **joystick subsystem only** (no video init in
  `control/`): Xbox/Switch/generic HID, hot-plug add/remove events, up to 5
  simultaneous + keyboard fallback for a 6th. Field-relative swerve mapping (left
  stick translate, right stick X rotate), triggers/bumpers intake/shoot.
  Direct-to-physics; no Java, no Autobahn.
- **Phase gating**: governed by `match.strict_auto_lockout` (default **false**). The
  real field's only AUTO requirement is that no *human* input drives a robot — and in
  this sandbox the human driver is the point, so by default a human-teleop robot keeps
  driving through AUTO (its input simply replaces its auton; robots with
  `scripted`/`idle` teleop still run their configured auton source, and a pad-bound
  robot whose pad is unplugged falls back to its auton). With
  `strict_auto_lockout = true` (FMS parity — the battleroom config): human controller
  inputs are ignored during AUTO (FMS blocks driver control — manual p64); during AUTO
  every robot runs its configured auton source (`scripted` or `idle`) and human control
  enables at TELEOP start. In both modes robots disable at match end.
- Scripted placeholder for idle opponents: drive-to-AimPoint-zone loops using the
  AimPoint targets from robot code (`robot_code.md` §5) — placeholder quality only.

## 5. Rendering & app

- All views render the ONE MuJoCo scene. Top-down: orthographic camera, full field +
  HUD (score, timer, period/shift, hub-active indicator with warning state, per-robot
  fuel counts) — the primary battleroom driving view at 60 fps.
- Robot cameras: perspective cameras parented to robot bodies at the real mounts
  (4× OV2311, extrinsics + intrinsics `robot_code.md` §3; intrinsics K stored
  directly in config, MuJoCo fovy derived from K + resolution at asset-gen time,
  ≈ 66.8° vertical, rendered 800×600). **Mount heights/pitch are unknown** (z=0 in
  the 2D pose config) — v1 fallback: heights estimated from robot GLB, pitch 0
  (level). Getting real values from Adam/CAD is a **pre-camera-feed milestone gate**
  (build step 5), not a background open item: camera-feed acceptance requires
  measured or CAD-derived mounts.
  Lens distortion not applied in v1 (raw pinhole; future perception concern).
  Feeds render offscreen at 20–30 fps into side panels.
- App window: pygame-ce blitting rendered frames. LIVE mode (controllers) and REPLAY
  mode (scrub a recording; all views **re-rendered from recorded state**, so camera
  panels work in replay too).
- Future multi-window alliance-station POVs = more cameras over the same scene in
  separate windows; renderer API takes (camera, size, rate) so this is additive.

## 6. Recording

- One row per control tick (50 Hz), fixed width for the whole session: the full
  `State` schema (§3.2) — match/hub/score block, robots[N] block incl. the control
  inputs actually applied that tick, fuel[POOL] block (pose float32 + state enum +
  owner; a carried ball reports where it is inside the robot, a parked one its parking
  pose — width never varies). Plus event
  stream (captures, shots, arrivals, recirculations, fouls, period transitions) as a
  second sparse table.
- Session header: schema version, full resolved config (incl. pinned solver settings),
  seed, RNG stream call-order documentation version, MJCF model hash, package versions
  (mujoco/numpy/pwrdrive), git sha, date. Everything needed to re-simulate, not just
  re-watch.
- Format: Parquet (pyarrow), documented in `docs/recording_schema.md`, versioned
  `RECORDING_SCHEMA_V1`. Replay = state playback (scrub-friendly); re-simulation =
  header seed/config + recorded controls (determinism contract §3.1).

## 7. Config

Single TOML (+ pydantic validation, defaults in code): seed; solver settings (§3.1);
field file; robot def (rig json path, mass 57 kg default, swerve/traction params);
per-robot control source & alliance; fuel params (mass/friction/restitution, pool
size, staging); intake/shot/recirculation tunables; match timing table; RP event-tier
enum; session/recording settings; render settings. `pwrdrive run --config battleroom.toml`.

## 8. Build order (de-risk fastest → drivable ASAP)

_Status (2026-07-04): steps 1–6 done; step 7 in progress._

1. **[done]** **Walking skeleton**: config + field collision MJCF + 1 box-robot with
   traction-capped drive + keyboard control + top-down view. *Drivable end-to-end in days.*
2. **[done]** Fuel pool + staging + intake capture + shove physics tuning. Acceptance: BUMP
   climb test; pile-scatter eyeball test; determinism test green.
3. **[done]** Match FSM + two-part scoring + abstracted shooting + HUD. *Playable 1-robot game.*
4. **[done]** 6 robots, HID hot-plug, scripted placeholder. *Battleroom-ready.*
5. **[done]** Real meshes: GLB→OBJ pipeline, robot visual + joints, field visuals, bumper
   colors, camera feeds from real mounts.
6. **[done]** Recording + replay (schema lands with step 2's State work; files + replay UI here).
7. **[in progress]** Polish: Linux headless proof (§3.0), determinism test (§3.1), docs.

Steps 1–4 use primitive visuals so gameplay tuning never waits on the asset pipeline.

## 9. Resolved during ground-truth extraction

- **Cameras**: 4× OV2311 800×600@100fps; extrinsics (x, y, yaw) + full intrinsics in
  `robot_code.md` §3. `camera-poses.json` in the dashboard is orbit-viewer presets,
  NOT mounts — not used for feeds.
- **Field + AprilTag coordinates**: WPILib `2026-rebuilt-welded.json` (deployed in the
  robot repo, copied to `assets/field/`) — 32 tag poses, blue-origin frame; tags are
  rendered visuals in v1 (must appear on camera feeds for future perception work).
- **AimPoint zones** (`robot_code.md` §5): used for scripted-opponent placeholder and
  HUD, not for shot legality (that's G407).

## 10. Open items for Adam (proceeding with noted defaults)

- **Robot mass**: using 57 kg default; PathPlanner's 100.089 kg available as override
  but believed wrong. Confirm real weight (with battery + bumpers).
- **Camera mount heights + pitch**: config has z=0/no pitch (2D pose stack). Using
  GLB-estimated heights, pitch 0. Real values would make the feeds faithful.
- **Field CAD**: using `PWRUP-vibecoded-admin-panel/apps/comp/cad-assets/field-2026.glb`.
- ~~Trench~~ **Resolved (Adam, 2026-07-04)**: the real robot DOES pass under the
  trench → collision height capped at 0.56 m (§3.4). Robot GLB kept as-is (Draco
  decode path proven; a raw Onshape export would orphan the robot-rig.json node
  names for no gain).
