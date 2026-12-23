# sim2d — a planar coarsening of the MuJoCo simulator

This is the older `Sim2D`. The one measured against MuJoCo and used by the trainers' arena is in
[sim2d_from_mujoco.md](sim2d_from_mujoco.md).

`pwrdrive/sim2d/` is a planar, massively-batched swerve simulator for **policy
pretraining**. Its purpose is throughput; its constraint is that it must be a *coarsening*
of the MuJoCo sim, not a second physics.

Everything below is measured on this machine (M3 Max, `uv run python`, repo `b07d484-dirty`,
2026-08-09). Every command that produced a number is printed next to it.

---

## 1. What it is for, and what must NOT be trained in it

**For:** drivetrain skills. Getting somewhere, at speed, without hitting things — approach
and stop, direction changes under a steer-rate constraint, shoving and being shoved,
choosing whether the intake is stowed before a trench, pathing around static field
geometry and other robots.

**Not for — a policy that learns any of these in 2D has learned something false and will
have to unlearn it on the real robot:**

| Excluded | Why 2D cannot carry it |
|---|---|
| Trench clearance | A z constraint (ceiling 0.5652 m). 2D models the trench as a **discrete boolean**: the clear span is transparent to a stowed robot and solid to an unstowed one. There is no partial clearance, no scraping, no height. |
| Tipping | No pitch or roll state. `Sim2D.tip_margin()` exists precisely because 2D **cannot** tip and therefore over-rewards ramming and braking-in-turn; it is a reward hook, not a simulation. |
| Ball flight | No z, no arcs, no shots. `Sim2DParams.fuel` is off and the disc layer is stage 2. |
| Climbing | Not represented at all. |
| Any 3D contact subtlety | Bumper-on-bumper is a square OBB impulse in the plane. Wedging, riding up, corner-on-corner contact out of plane: none of it exists. |
| Bump traversal | The BUMP is a plan-view AABB obstacle. A robot that could drive over it in 3D is blocked in 2D. |

`obs.py` fills `body_z`, `pitch`, `roll`, `tipped` with **NaN**, never zero, so a reward
or policy that reads one fails on the first step instead of quietly learning from a
constant.

---

## 2. The dynamics

One file, `pwrdrive/dynamics/swerve.py`, holds the identified physics, and BOTH simulators
call it (§9). It imports numpy and
nothing else — no mujoco, no `pwrdrive.core`, no `pwrdrive.config`, no I/O, no RNG, no
2D-or-3D assumption (asserted by `test_dynamics_module_imports_nothing_heavy`). Every
array carries an arbitrary leading batch shape.

```
policy action (field-relative vx, vy, omega)
        |
        v
[ dynamics.step_modules ]                        once per 50 Hz tick + N substeps
  command-latency ring -> field->body -> inverse kinematics
  -> azimuth optimization (90 deg max) -> steer transport-delay ring, holding the
     (angle, speed) PAIR across substeps exactly as SwerveDrive.drive0 does
  -> exact-ZOH first-order steer
  -> per-module velocity tracker f = k*(wheel surface velocity - ground velocity)
  -> longitudinal cap = min(motor torque at the ACTUAL ground speed, mu*N)
  -> lateral cap = friction circle remainder
        |
        v
  per-module force vectors in the BODY frame + application points
        |
        +--> 2D host: sum to (F, tau), semi-implicit Euler, own contact solver
        +--> intended 3D host: xfrc_applied, MuJoCo solves contact + integrates
```

The **only** fidelity seam is the `normal_force` argument, which the host owns.

### 2.1 The force law, and why it is not a constraint projection

Per module, with `k = (m/4)/drive_tau` (182.7 N per m/s of slip at nominal):

```
d_i    = drive_gain * s_cmd_i * u_i  -  (v_body + omega x r_i)      slip velocity
f_i    = k * d_i                                                     tracker demand
f_long = clip(f_i . u_i,  ±min( (m/4)*max(a0 - c*sign(f_long)*v_roll, 0),  mu*N_i ))
f_lat  = clip(f_i . n_i,  ±sqrt((mu*N_i)^2 - f_long^2))
```

This is the same *form* as `pwrdrive/core/drivetrain.py:534-535`
(`f_long = k_mod*(s_cmd - v_roll)`, `f_lat = -k_mod*v_lat`). Four modules aligned give
`dv/dt = (K*u - v)/drive_tau` exactly, which is the identified first-order response, gain
`K = 1.034`, `tau = 0.078 s`, capped by the identified `a_max(v) = a0 - c|v|`. There is no
separate wheel-speed integrator and no separate drive lag: `drive_tau` is both.

An earlier version instead solved `dv_body = (twist_des - vel_body)/dt` — the force that
nulls the slip within one step — and clipped the result. That is a standard stick-slip
projection and it failed in three specific, measured ways, all of which are now regression
tests in `tests/test_sim2d_parity.py`:

1. **Free direction changes.** Because the wheel-speed state was an open-loop command
   follower, its magnitude never dropped while the azimuth rotated, so the implied twist
   just *rotated at constant magnitude* and the chassis followed at the friction limit. A
   90 deg strafe at full speed retained 3.62 m/s of 3.62, and the transition took 0.42 s at
   the identified `steer_k = 4` against 0.46 s with a near-instant steer — the azimuth model
   was decorative. That is the holonomic-point-mass lesson the architecture forbids.
   Now the scrubbing wheel spends its friction budget laterally, and the transition time is
   set by the steer loop: **0.38 s at `steer_k=4`, 0.50 s at `steer_k=400`, 0.76 s at
   `steer_k=1.5`**, losing 4 / 24 / 1% of speed respectively.
2. **`O(1/dt)` stiffness.** The projection's force scales as `1/dt`, so the same call gave
   147 N of blocked push at `dt=0.020` and 414 N at `dt=0.004`. A 3D host substepping at
   4 ms could not have called it and got the 2D answer. The slip law's force depends only
   on state.
3. **Inverted push.** The motor cap drooped on the internal wheel speed, which spun up to
   the commanded speed while the robot stood still. Full stick pushed at 138 N and easing
   off pushed at 402 N — the defense game modelled backwards. The cap now droops on the
   module's actual ground speed (zero when blocked).

### 2.2 dt-invariance

`_zoh_gain` scales the translational and yaw components of the tracker demand by
`tau/dt*(1-exp(-dt/tau))`, so `v += F/m*dt` reproduces the **exact** zero-order-hold
solution of `dv/dt = (u-v)/tau` at any `dt`. Measured
(`uv run pytest tests/test_sim2d_parity.py -q`):

| probe | dt=0.020 x1 | dt=0.004 x5 | dt=0.001 x20 |
|---|---|---|---|
| blocked push, full stick | 418.4 N | 418.4 N | 418.4 N |
| step accel terminal vx | 3.6190 | 3.6190 | 3.6190 |
| 90 deg strafe terminal | 3.6188 | 3.6188 | 3.6188 |
| pure yaw terminal | 2.0680 | 2.0680 | 2.0680 |
| turning + saturated transient, \|v\| error vs dt=0.001 | 0.146 m/s (4.1%) | 0.052 m/s | — |

Steady states are exact. The transient residual is ordinary first-order discretization
error and it *shrinks* with dt — the property the projection did not have.

One honest exception: for a chassis **pinned** by an external constraint at a command
small enough to stay unsaturated, the ZOH gain has nothing to correct and leaves a
dt-dependent force (33.3 N at 20 ms against 37.5 N at 1 ms, `uv run python /tmp/adv/e6.py`).
At any command that reaches the cap — which is every command that matters for shoving —
the force is exactly dt-invariant.

### 2.3 The normal-force seam and load transfer

`quasi_static_normals` computes the per-module normal from the lagged body acceleration and
`cg_height`. It is a **diagnostic only** by default. Feeding it into the per-module friction
cap makes the front pair saturate at a different force from the rear pair, and the residual
torque produced **1.94 rad/s of peak yaw and 20.9 deg of heading drift on a single clean
90 deg strafe with `omega_cmd` identically zero** — a policy would learn to rotate by
chattering the translate axis, which the real robot cannot do, and all of it came from
`cg_height`, which is an estimate (`Range(0.18, 0.32)`) and not identified.

The host now passes `static_normals` (uniform `m*g/4`), matching the 3D sim's chassis-level
cap. `Sim2DParams.load_transfer_grip = True` restores the old behaviour for whoever
identifies `cg_height` first. `tip_margin()` still reads the quasi-static normals, which is
the one thing they are identified enough for.

After: `uv run python /tmp/adv/e10.py` → peak `|omega| = 0.000` rad/s and 0.00 deg drift at
`cg_height` 0.0, 0.25 and 0.32, and 0.000 rad/s mean yaw under 24 s of chattered
translation (was −0.218 mean / 3.94 peak).

### 2.4 Steer

Exact-ZOH first order, `theta_dot = K*wrap(err)`, `K = 4.0 /s`, rate cap 350 deg/s (rarely
binds), angle optimization ON so the excursion never exceeds 90 deg. Measured step response
(`uv run python /tmp/adv/e8.py`), amplitude-independent across 30/60/89/90/120/179 deg:
t63 **0.280 s**, t90 **0.600 s**, t95 **0.780 s**, against the identified 0.260 / 0.560 /
0.720 measured setpoint-to-azimuth. The 20 ms offset is the one tick of
`command_latency_ticks` sitting upstream, which is precisely the identified 0.02 s steer
transport delay — so the *total* path is right and the two are not double-counted.
`steer_delay_ticks` therefore defaults to **0** (DR draws 0 or 1, total 1-2 ticks), which
is also what `RobotParams.steer_delay_ticks` does and for the same stated reason.

`out.azimuth_error` is reported against the setpoint the module is actually chasing,
captured **before** the step's integration. Reporting a fresh setpoint against an
already-integrated azimuth let it reach 96.7 deg, a state the real robot never showed in
57k samples (max 89.87). It is now bounded by exactly 90.00 deg
(`uv run python /tmp/adv/e13.py`).

The cosine law is emergent, not a parameter: force is applied along the actual azimuth, so
its projection on the intended direction is `cos(err)` by geometry. Verified at 2.5 / 10 /
22.5 / 45 / 75 deg against the measured 0.999 / 0.985 / 0.924 / 0.707 / 0.259.

---

## 3. Contact, the field, and the trench

Square 0.9144 m OBB robots against world AABBs and each other; sequential impulses with
split-impulse position correction; perimeter as an analytic clamp. Field geometry is baked
from `assets/field/rebuilt_2026_v2.toml` by `field2d.py` with `tomllib` directly, so sim2d
never pulls MuJoCo or `pwrdrive.config` into its import graph.

**Trench gates.** The clear span is a rect that is transparent to a stowed robot and solid
to an unstowed one. Two rules make that non-exploitable:

* the positional correction is clamped to `max_position_correction = 0.02 m` per solver
  iteration. Without it, a gate flipping from transparent to solid under a robot already
  1.05 m inside it moved the robot **0.515 m in one 20 ms tick with velocity exactly zero**
  — free displacement at ~25 m/s equivalent;
* a gate whose span already contains the robot's centre stays transparent. Deploying the
  intake inside a trench does not eject the robot, it sets `state.intake_damage`, which is
  the real consequence and is exposed as an observation dim.

Measured after (`uv run python /tmp/adv/e14.py`): deploying inside the gate moves the robot
**0.000 m** and sets `intake_damage = True`. A deployed robot approaching from outside is
still stopped at the gate face (x = 3.575 against a face at 4.029) with max per-tick motion
0.058 m, which is just its cruise speed.

---

## 4. Throughput, and what it means for training

`uv run python scripts/sim2d_bench.py` and `--3d`, same machine, same process:

| configuration | robot-steps/s | ms/tick | x realtime | s per 1e6 steps |
|---|---|---|---|---|
| **3D** MuJoCo, 1 robot, 0 fuel | 2,160 | 0.46 | 43 | 463 |
| **3D** MuJoCo, 6 robots, 0 fuel | 4,753 | 1.26 | 16 | 210 |
| **3D** MuJoCo, 6 robots, 504 fuel | 701 | 8.56 | 2 | 1,427 |
| 2D, W=1, R=1, collisions on | 2,084 | 0.48 | 42 | 480 |
| 2D, W=64, R=1 | 101,820 | 0.63 | 2,036 | 9.8 |
| 2D, W=512, R=1 | 454,378 | 1.13 | 9,088 | 2.2 |
| 2D, W=4096, R=1 | 826,986 | 4.95 | 16,540 | 1.2 |
| 2D, W=4096, R=6 | 344,224 | 71.4 | 6,884 | 2.9 |
| 2D, W=4096, R=1, collisions off | 1,797,640 | 2.28 | 35,953 | 0.6 |
| `dynamics.step_modules` alone, W=4096 | 3,167,547 | 1.29 | — | 0.3 |

**Read this honestly: at W=1 the 2D sim is 0.96x the 3D sim per robot-step.** All of the
speed is batching. The useful comparison is 826,986 against 4,753 = **174x** at the most
favourable realistic 3D configuration, or 383x against the 1-robot 3D case, and 1,179x
against the 6-robot-with-fuel case that a full game actually needs.

What that buys: a 50 M-step run is **9.3 days** on the 6-robot 3D sim with fuel, **2.9
hours** on the 3D sim's best case, and **60 seconds** of 2D at W=4096. A 5 B-step
pretraining run is 1.7 hours of 2D and is simply not reachable in 3D. Collisions cost 2.2x;
turning them off for a pure drivetrain curriculum is worth it.

Caveat: none of the accuracy numbers in §5 exercise batching — the replay harness runs
W=1, R=1. A batched replay (all 33 segments as 33 worlds) would close that gap and does not
exist yet.

---

## 5. Accuracy, against the real logs and against the 3D sim

`scripts/sim2d_replay.py` is a twin of `scripts/sim/replay.py`: it imports that file's
`build_grid`, `select_segments`, `score`, `accel_p95`, `_place_window`, `SAFE_BOX`,
`merge_displacement` and `_err_stats` verbatim and replaces only the simulator driven.
`replay.py` is not modified (it is another workflow's). `scripts/sim2d_vs_3d.py` runs both
per segment and truncates each pair to `min(n_2d, n_3d)` before pooling, because the faster
2D leaves `SAFE_BOX` earlier on some segments.

```
uv run python scripts/sim2d_vs_3d.py  /Users/adam/Downloads/2026-08-08_16-55-54.wpilog
uv run python scripts/sim2d_vs_3d.py  /Users/adam/Downloads/2026-08-08_17-17-19.wpilog
uv run python scripts/sim2d_replay.py /Users/adam/Downloads/2026-08-08_16-55-54.wpilog
```

Both sims nominal, no domain randomization, collisions on, **0 contact ticks** in every
scored span, 0.0% envelope clipping either way.

### 16-55-54 — 3917 common ticks (78.3 s), 33 segments, fast driving, no brownouts

| | real | 2D (now) | 2D (before) | 3D |
|---|---|---|---|---|
| rmse vx m/s | — | **0.205** | 0.263 | 0.398 |
| rmse vy m/s | — | **0.182** | 0.203 | 0.264 |
| rmse \|v\| m/s | — | **0.224** | 0.267 | 0.389 |
| rmse omega rad/s (wheel kinematics) | — | **0.338** | 0.432 | 0.427 |
| rmse omega rad/s (Pigeon gyro) | floor 0.487 | 0.515 | 0.464 | **0.385** |
| top \|v\| m/s (cmd 4.178) | 4.124 | **4.125** | 4.169 | 3.720 |
| top \|omega\| rad/s (gyro 7.751) | 8.868 | 7.864 | 7.864 | 7.603 |
| accel p95 100/200 ms | 5.86 / 5.42 | 6.48 / 5.90 | 6.06 / 5.54 | 6.19 / 6.14 |
| decel p95 100/200 ms | 9.17 / 7.92 | **9.34 / 8.99** | 7.44 / 7.07 | 8.06 / 7.97 |
| xcorr lag vx / vy / omega ms | 140 / 120 / 80 | 200 / 160 / **80** | 240 / 160 / 160 | 300 / 180 / 160 |
| max err vx / vy / \|v\| / omega | — | **1.62 / 1.46 / 1.60 / 2.86** | 1.88 / 1.20 / 1.88 / 3.36 | 3.24 / 1.86 / 2.76 / 3.58 |
| bias vx / vy / omega | — | +0.001 / +0.012 / +0.046 | −0.017 / +0.005 / +0.068 | +0.010 / −0.002 / +0.060 |
| azimuth rmse mod 90 deg | — | 20.90 | 21.09 | **14.24** |

### 17-17-19 — 1235 common ticks (24.7 s), 19 segments, shooting, brownouts excluded

| | real | 2D (now) | 2D (before) | 3D |
|---|---|---|---|---|
| rmse vx / vy / \|v\| m/s | — | **0.115 / 0.153 / 0.157** | 0.119 / 0.155 / 0.163 | 0.157 / 0.196 / 0.225 |
| rmse omega (wheel / gyro) | floor 0.277 | **0.255** / 0.382 | 0.195 / 0.279 | 0.264 / **0.248** |
| top \|v\| m/s (cmd 2.717) | 2.530 | **2.527** | 2.527 | 2.514 |
| decel p95 100/200 ms | 7.79 / 7.00 | 7.58 / 6.55 | 6.78 / 6.43 | **7.55 / 6.88** |
| azimuth rmse mod 90 deg | — | **16.59** | 20.5 | 19.66 |

### What this does and does not establish

**Establishes.** The rewrite improved every translation channel on both logs while removing
the four exploits above. Top speed now lands on the real value to 0.001 m/s. The
under-braking the previous version was called out for is fixed and is now the closest of
the three on the fast log (9.34 against the log's 9.17; the 3D gets 8.06). The 2D beats the
3D on translation by 1.6-1.9x in rmse and has a smaller worst-case error on every channel
on the fast log.

**Does not establish — read before trusting it.**

* **In-sample.** The parameters in `pwrdrive/sim2d/params.py` were fitted on these two
  logs. There is no held-out labelled log in `Logs/labeled/`. The 3D sim's own in-flight
  rewrite draws on the same identification, so it is not an independent control either.
* **Yaw is a wash, not a win.** The 2D wins against wheel kinematics (0.338 vs 0.427) and
  *loses* against the Pigeon rate gyro (0.515 vs 0.385). The two references disagree with
  each other by 0.487 rad/s, and both simulators sit at that floor. The metric cannot
  resolve them. Do not claim a yaw win.
* **Azimuth tracking is still worse on the fast log** (20.90 vs 14.24 mod 90). Chassis
  velocity is better, so the least-squares twist is averaging individual steer error out.
  Do not trust anything azimuth-conditioned yet. Note the `replay.score` mod-180 number
  (115 deg for *both* sims) is the drive-direction branch and is uninformative.
* **Acceleration runs hot**, 6.48 against 5.86 on the fast log and 6.14 against 4.67 on the
  slow one. The identified `a0` is a ceiling the model reaches more readily than the driver
  did.
* **Segment 8 of 16-55-54** (t=1703.76, 5.46 s) is an irreducible error source for both:
  real top \|v\| 1.847 while the sims reach 3.1-3.5. The robot was physically prevented
  from executing its command. It is not a model defect and it inflates both pooled numbers.
* **Domain randomization is now exercised but not validated.**
  `uv run python scripts/sim2d_replay.py <log> --randomize` on one drawn world gives
  vx 0.256 / vy 0.231 / \|v\| 0.281 / omega 0.312 against the nominal 0.205 / 0.182 / 0.224
  / 0.338 — worse on translation, better on yaw, still better than the 3D nominal. One
  world is not a validation of the ranges.

---

## 6. How to use it

```python
from pwrdrive.sim2d import Sim2D, SingleSim2D
from pwrdrive.sim2d.params import DomainRandomizer, Sim2DParams, default_params
import numpy as np

# N worlds x R robots, stepped as ONE batch. Vectorization is the API, not a wrapper.
sim = Sim2D(worlds=4096, robots=1, seed=0)            # DR on by default
cmd = np.zeros((4096, 1, 3), np.float32)              # FIELD-relative (vx, vy, omega)
cmd[..., 0] = 3.5
for _ in range(1000):
    state = sim.step(cmd)                             # optional 2nd arg: intake command

sim.reset(seed=7)                                     # redraw parameters, reset all worlds
sim.reset_worlds(mask)                                # (W,) bool, in place, no realloc
```

* **Action space** is the 3D sim's: field-relative `(vx, vy, omega)` in physical units,
  `omega` a physical CCW rad/s. The robot-code quirk (executed yaw = `omega/0.41309`) stays
  out of the simulator — `max_omega = pi/L` already encodes it — so the action space
  matches and a policy transfers without a rescale.
* **Determinism.** One `SeedSequence` per instance, spawned into one child stream per
  randomized parameter, each always drawn as a full `(W, 1)` batch. World 0 therefore sees
  the same dynamics at `W=1` and `W=1000`, and same-seed runs are bit-identical
  (`test_world_zero_is_independent_of_batch_width`).
* **Randomization.** `randomizer=None` for nominal; `DomainRandomizer(...)` to override any
  range. Every field's draw support is exactly its declared interval — nothing is
  post-multiplied (§9).
* **Collisions off** for a pure drivetrain curriculum: `sim_params=Sim2DParams(collisions=False)`,
  worth 2.2x throughput.
* **Observations.** `pwrdrive.sim2d.obs.observe(sim)` gives `(W, R, DIM)` float32.
  `az0..az3` / `ws0..ws3` index FL, FR, RL, RR — `drivetrain.py`'s `_r_m` order, so the
  same index names the same physical module in both simulators. CAN ids for that order are
  `dynamics.MODULE_CAN_IDS == (7, 13, 9, 11)`.
* **Vector env.** `Sim2DVecEnv(worlds, robots, horizon=...)` takes actions normalized to
  [-1, 1] and scales by the envelope. `step` returns the **terminal** observation on a
  `done` tick; the post-reset observation is parked in `env.reset_obs` (the Gymnasium
  `final_observation` contract). Returning the post-reset observation instead silently
  trains the critic on a discontinuity.
* `SingleSim2D` is a scalar convenience shim for interactive poking. `Sim2D` is the real
  interface.

---

## 7. Tests

```
uv run pytest tests/test_sim2d.py tests/test_sim2d_parity.py -q      # 47 passed
uv run python scripts/sim2d_bench.py
uv run python scripts/sim2d_replay.py <log.wpilog> [--randomize]
uv run python scripts/sim2d_vs_3d.py <log.wpilog>
```

`test_sim2d.py` asserts the identified dynamics: terminal velocity `a0/droop`, the droop
slope and intercept, symmetry under `(v, cmd) -> (-v, -cmd)`, the traction ceiling, the
steer step response, angle optimization, the cosine law, intake transit times, field
geometry against the TOML, and determinism.

`test_sim2d_parity.py` is the gate the previous round was told to build and did not.
It asserts the coarsening properties (dt-invariance, direction changes costing speed, the
azimuth model being on the critical path, no uncommanded yaw, the 90 deg azimuth bound),
the field-by-field agreement with `RobotParams` in §9, and a loose bound on 2D-vs-3D
disagreement over shared command windows.
`test_the_shared_contract_is_not_yet_shared` fails the day `drivetrain.py` starts calling
`step_modules` — which is the signal to delete it and strike the §9 rows it covers.

---

## 8. Files

| file | lines | what |
|---|---|---|
| `pwrdrive/dynamics/swerve.py` | 703 | the identified physics, shared by both sims. numpy only. |
| `pwrdrive/dynamics/params.py` | 77 | `RobotParams` -> `SwerveParams`, the only constructor |
| `pwrdrive/sim2d/dynamics.py` | 12 | re-export shim for the old module path |
| `pwrdrive/sim2d/params.py` | 180 | parameters + domain randomization |
| `pwrdrive/sim2d/world.py` | 285 | `Sim2D`: batched host, integration, reset |
| `pwrdrive/sim2d/collide.py` | 243 | OBB/AABB SAT + sequential impulses |
| `pwrdrive/sim2d/field2d.py` | 107 | field TOML -> plan-view geometry |
| `pwrdrive/sim2d/mechanism2d.py` | 90 | intake wrist |
| `pwrdrive/sim2d/obs.py` | 66 | observation spec |
| `pwrdrive/sim2d/envs.py` | 58 | vector-env surface |

---

## 9. RESOLVED: one drivetrain model

`pwrdrive/core/drivetrain.py` calls `pwrdrive.dynamics.step_modules`. The shared core moved
out of this package to `pwrdrive/dynamics/swerve.py` the day that landed — a module the 3D
simulator depends on cannot sit inside the 2D simulator's package — and
`pwrdrive/sim2d/dynamics.py` is now a re-export shim so the old name still resolves.

```
                RobotParams / DomainRandomization        (pwrdrive/config/models.py)
                                |
                    pwrdrive.dynamics.from_robot_params   (the ONLY SwerveParams constructor)
                                |
                    pwrdrive.dynamics.swerve.step_modules
                       envelope clamp -> latency ring -> field->body -> IK ->
                       azimuth optimization -> steer delay ring -> first-order steer ->
                       drive force -> lateral scrub -> per-module friction circle
                          /                                              \
        drive_law="torque"                                        drive_law="tracker"
        core/drivetrain.py                                        sim2d/world.py
        normal_force from MuJoCo contacts                         normal_force = m*g/4
        mj_applyFT at module_xy, 5 x 4 ms per tick                one 20 ms tick, (W,R) batch
```

### 9.1 What each side owns now

| | shared core | 3D host | 2D host |
|---|---|---|---|
| envelope, IK, azimuth optimization, steer loop, friction circle | yes | — | — |
| drive force | both laws | selects `"torque"` | selects `"tracker"` |
| normal force | argument | measured contacts, uprightness taper, tipped drag | `static_normals` |
| command latency + loop overrun | ring + `hold` mask | its own deque (see §9.3) | not modelled |
| integration / contact | — | MuJoCo | `collide.py` |

### 9.2 Enforcement

Four gates, in `tests/test_shared_dynamics.py` unless noted:

1. `test_the_core_defaults_match_robot_params` — `swerve.py` may not import
   `pwrdrive.config`, so its dataclass defaults are literals. They are legal only while
   equal to `RobotParams`, field by field, through the `FROM_ROBOT_PARAMS` map.
2. `test_no_host_redeclares_an_identified_constant` — an AST scan of both hosts for a
   literal equal to drive tau / gain / a0 / droop / steer k / the rate cap / mu /
   `module_lat_kp` bound to a name. Zero hits allowed.
3. `test_the_two_dimensional_randomizer_draws_the_configured_ranges` — the 2D randomizer's
   nine ranges are `DomainRandomization`'s. Before unification `steer_k` was (3.5, 4.5)
   here against (2.9, 4.3) there, `wheel_cof` (1.0, 1.4) against (0.85, 1.35) and `mass`
   (50, 65) against (50, 68); all three were live drift.
4. `test_golden_trace_is_reproduced_at_both_hosts_step_sizes` plus
   `test_new_tick_fires_once_per_control_tick_in_the_three_d_host` — a checked-in trace of
   the core alone (`tests/data/swerve_golden_trace.json`), recorded at both cadences, and
   an assertion at the call site that the 3D host fires `new_tick` on substep 0 of 5. Also
   `tests/test_sim2d_parity.py::test_the_three_d_sim_has_no_swerve_model_of_its_own`, which
   fails if a force law starts growing back beside the adapter.

### 9.3 What the contract could NOT express

**The 3D command-latency queue stays host-side.** The core's latency ring advances at a
fixed stride for the whole batch. The 3D loop-overrun model needs the opposite: a held tick
is a tick that never happened, so that robot's queue must not shift at all while its
neighbours' do. Expressing it would need a per-element ring head and `take_along_axis` on
every read, which costs the 2D host the vectorization the ring exists for. The 3D therefore
passes `command_latency_ticks=0` and keeps its deque; only the setpoint freeze crosses the
seam, as the `hold` mask. Latency is command transport, not swerve dynamics, so this is a
seam in the right place — but it is a second implementation of a ring buffer and it is the
one thing in this section that is still duplicated.

**`yaw` had to become optional.** A host that already holds the field->body rotation as a
(cos, sin) pair — the 3D reads it off MuJoCo's body frame — must pass it as `yaw_cs` rather
than as an angle. The round trip through `arctan2` and back perturbs the rotation in the
last bits, and under a saturated friction circle that grew into 0.18 m/s of difference
between two runs of the replay harness's window placement that the square envelope's
symmetry group says are exactly equal (`scripts/sim/replay.py --self-check`, "window
rotation is lossless", 0.000e+00 -> 1.794e-01 -> 0.000e+00).

### 9.4 The one remaining divergence: two drive laws

`"torque"` is forward from the motor; `"tracker"` is the identified closed-loop response.
They are not two models of the same thing by accident — the tracker is eleven fewer
`(*B, 4)` array ops per call, and that is what buys the 2D host 826k robot-steps/s. But
they disagree, and the disagreement is measured rather than assumed
(`test_the_tracker_surrogate_tracks_the_torque_law`):

| full-envelope launch from rest | `"torque"` | `"tracker"` |
|---|---|---|
| a at v = 0 | 9.48 m/s^2 | 7.34 m/s^2 (= `accel_a0`) |
| steady state under a 3.5 m/s command | 3.52 m/s | 3.62 m/s |
| time to 90% of command | 0.86 s | 0.66 s |

The endpoints agree; the launch does not. This is the identification's `a0` disagreeing
with the forward motor model about the first half-second, and no held-out log exists to say
which is right. The test bounds the gap at today's value, so it cannot widen unnoticed;
whoever settles it should tighten those bounds rather than relax them.

Two smaller model differences remain, both recorded here and neither now able to drift:
the 3D applies a chassis-level force cap and a separate yaw-torque cap OUTSIDE the core
(redundant by construction once the per-module circle is inside it, but they are what
define the airborne and tipped cases); and the 3D still has `max_accel` / `max_decel` /
`max_alpha` / `max_alpha_decel` / the two windup bands, which have no reader under
`drive_model="module"` and belong to the `"chassis"` A/B path alone.

---

## 10. Open, in priority order

1. **Get a held-out log.** Every accuracy number in §5 is in-sample on the two logs the
   parameters were fitted to. `2026-08-08_17-00-30.wpilog` and `16-44-39` exist but have no
   labels. This is also what would settle §9.4.
2. **Identify `cg_height`,** or leave `load_transfer_grip` off forever.
3. **A purpose-built spin-stop log** (>= 3 full-stick spin-stops, Pigeon at >= 50 Hz) plus a
   bifilar swing for `moi`. Spin-down is still 1.3-1.5x over the gyro.
4. **A batched replay** — all 33 segments as 33 worlds — so the accuracy harness exercises
   the only thing that makes the 2D sim worth having.
5. **Fold the 3D latency deque into the core** if a per-element ring head can be made free
   for the 2D batch (§9.3).
