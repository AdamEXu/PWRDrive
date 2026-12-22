# Swerve envelope calibration (2026-08-03)

Provenance for the four acceleration terms in `RobotParams` (`pwrdrive/config/models.py`).
Before this, all four were seeded from robot-code constants; they are now measured.

## Source data

`actuallog.wpilog` — posted to #software 2026-08-03, 38 MB, 561 channels, 1.44 M records.

**It is an AdvantageScope client-side NT recording, not a RIO `WPILOGWriter` file.** The
wpilog extra-header string is literally `AdvantageScope` and every channel is `NT:`-prefixed.
Check any future log the same way before trusting it:

```bash
uv run python scripts/logs/probe.py <file.wpilog> --list
```

Consequence — 300 of the 561 channels were announced but carry **zero** values:

| Present (usable) | Absent (announced, no data) |
|---|---|
| `Odometry/Position`, `Odometry/Velocity` | every `DriverStation/Joystick*` axis + button |
| `Global/pose`, `Global/velocity` | all `SystemStats/*` (battery V, `BrownedOut`, CAN) |
| `PigeonGyro/velocity` (omega, ~10 Hz) | `SwerveSubsystem/swerve/states` (per-module) |
| `Timestamp` (50.00 Hz, clean) | all `Wheels/*` (requested vs actual, per module) |

So this log supports **chassis-level** calibration only. Per-module kV/kA, azimuth offsets,
`wheel_cof`, `mass`/`moi`, and the tracker gains `kp_linear`/`kp_angular` are **not**
fittable from it and remain seeded. It also cannot answer any brownout or driver-input
question. That needs the RIO-side `/U/logs` file, which does not currently exist.

Window used: the single enabled stretch, 130.9 s → 289.3 s (158 s).

## Method

Raw 50 Hz differentiation of `Odometry/Velocity` is unusable — it returns p99 decel of
22 m/s² and a max of 46 m/s², well past the 11.8 m/s² `mu*g` ceiling. That is
differentiation noise on an encoder-derived signal, not robot behavior.

Instead: least-squares slope over sliding 100 ms and 200 ms windows, reported at p95.
The two window sizes agree at p90/p95 and diverge at p99 — so p95 is signal and p99 is not.

| term | 100 ms p95 | 200 ms p95 | adopted |
|---|---|---|---|
| `max_accel` | 6.38 | 6.15 | **6.2 m/s²** |
| `max_decel` | 8.16 | 8.08 | **8.1 m/s²** |
| `max_alpha` | 8.02 | 7.67 | **7.8 rad/s²** |
| `max_alpha_decel` | 9.78 | 8.89 | **9.3 rad/s²** |

Sanity: `max_decel` = 8.1 = 0.69·`mu*g`, and braking > acceleration is the expected
asymmetry (wheels bite harder than they push). 57 kg × 8.1 = 462 N against the 671 N
`mu*m*g` traction cap leaves 31% headroom, so the velocity tracker never chatters the cap.

## What these replaced, and why

`max_accel` was 4.0 and `max_alpha` was π, copied from `SwerveConstants.kRobotMaxLinearAcceleration`
and `kRobotMaxTurnAcceleration` in the 2026Rebuilt robot code. **Those constants have zero
readers.** There is no `SlewRateLimiter` anywhere in the robot code, and `SwerveMoveTeleop`
passes the joystick velocity straight to the drivetrain. The real robot has no software
acceleration limit in teleop at all — it is traction/torque limited, and it accelerates
~1.5× harder and rotates ~2.5× harder than those dead constants implied.

`max_decel` (10.0) and `max_alpha_decel` (15.7 = 5π) were hand-tuned against a 0.6–0.8 m
stop-distance feel target rather than data. The real robot brakes slightly softer than that.

## Not adopted: `max_omega` — SUPERSEDED 2026-08-09, see below

Left at π rad/s (the robot-code clamp) despite the log showing sustained rotation far above
it — the Pigeon, independent of the wheel encoders and genuinely in rad/s, recorded 2.4
continuous seconds above 4 rad/s peaking at **7.8 rad/s (450°/s)**, plus four shorter
episodes. Teleop hard-clamps commanded omega to π, so this is either a spin-out/collision,
deliberate donuts, or a module fighting the others. Without the driver trace these cannot be
distinguished, and raising `max_omega` could bake a real defect into the sim. Revisit if a
log with joystick data ever exists.

**That log now exists** (`2026-08-08_16-55-54`, with `DriverStation/Joystick*` axes), and it
resolves the question the other way: the 7.8 rad/s is not a defect, it is the clamp. The
clamped quantity was never a yaw rate. See "envelope constants v2".

## Effect on drive feel (`scripts/feel_check.py`)

| metric | before | after |
|---|---|---|
| release stop distance | 0.785 m | 0.929 m |
| release stop time | 0.440 s | 0.520 s |
| sprint +x settle | 0.840 s | 0.560 s |
| 90° strafe settle | 0.960 s | 1.160 s |
| held wall push | 671 N | 671 N (unchanged) |

Net: launches noticeably harder, stops and reverses a little softer. Direction-reversal legs
pay the weaker brake; straight-line acceleration gains more than that back.

## Unrelated bug found while validating

A **stationary** robot at `x = 10.80, y = 2.51` is ejected to `z = 2.76 m` by the contact
solver, with no command applied. It reproduces with the pre-calibration parameters too, and
is stable at x = 10.70 and x = 10.90 — so it is a pre-existing geometry/contact defect, not a
calibration side effect. The calibration only surfaced it by changing where a coasting robot
comes to rest. `test_bump_crossing_full_speed_center` keeps its window under ~550 ticks to
stay clear of it. Not fixed here.


---

# envelope constants v2 (2026-08-09)

Re-derivation of the two velocity caps and the two angular acceleration caps, using the
2026-08-08 logs (which, unlike `actuallog`, carry the joystick axes and the per-module
channels) and `PigeonGyro/velocity` as an encoder-independent reference.

## `max_omega`: π → 7.6045 rad/s

`kRobotMaxTurnSpeed = π` is **not a yaw rate**. `SwerveDrive.drive0`
(`lib/vendor/SwerveDrive/.../SwerveDrive.java:76-78`) builds each module's rotation
contribution as `wheel.getNormal().scaleToModulo(omega)` — a vector whose MAGNITUDE is
`|omega|`, in m/s of wheel surface speed — and `Wheel.java:16` defines
`normal = (pos.y, -pos.x) = -(ẑ×r)`. There is no `×r` and no desaturation. On the square
ABot base (`kDriveBaseWidth == kDriveBaseLength == 0.5842`) every module sits at
`L = 0.5842/2·√2 = 0.41309 m`, so

```
omega_executed = -omega_code / L        |omega|_max = π / 0.41309 = 7.6045 rad/s
```

Cross-checks, all against `PigeonGyro/velocity` (= `pigeon.getAngularVelocityZWorld()`,
`PigeonGyro.java:48-50`), which is the only yaw source in these logs that is not the drive
encoders:

| log | peak \|omega\| (gyro) | p99 | frac of enabled ticks > 7.6045 |
|---|---|---|---|
| 2026-08-08_16-55-54 | **7.751** | 7.009 | 0.12% |
| 2026-08-08_17-17-19 | 5.582 | 3.167 | 0% |
| actuallog | **7.824** | — | — |

The residual above the clamp is transient impact spin — there is no command path above it
(`kHeadingP/I/D`, `SwerveConstantsTalonFX.java:141-143`, have zero readers; `grep -rn
kHeading src lib` returns only the declarations). The **derived** value ships rather than
the measured peak.

Do not use the wheel-kinematics channel for this: `Odometry/Velocity` omega peaks at 8.868
on 16-55-54 because scrub inflates it (regression slope of kinematics on gyro at
|omega| > 2 rad/s is **1.121** on 16-55-54 but **0.985** on 17-17-19 — maneuver-dependent,
so it is not a constant scale that could be corrected).

## `max_vel`: 3.5 m/s disc → 3.5 m/s per axis (a square)

`fromPercentToVelocity` (`SwerveSubsystem.java:266-267`) clamps the x and y percent
**independently**, so the envelope is a square with a 4.950 m/s diagonal. The sim enforced a
3.5 m/s disc, which truncated the command on 6.1% of the scored ticks of 16-55-54 (peak
reconstructed command 4.309 m/s, peak measured speed 4.412 m/s).

The square is FIELD-aligned (the percent vector is field-relative; `driveWithGyro` rotates
by `-gyro` afterwards). That costs the replay harness its isotropy assumption — see
`scripts/sim/replay.py:PLACEMENT_ROTATIONS`.

## `max_alpha` / `max_alpha_decel`: 7.8 / 9.3 → 13.8 / 26.4 rad/s²

The 2026-08-03 numbers are a p95 over **every enabled tick** of `actuallog`, and most of
those ticks are not rotating — the statistic was diluted by idle time rather than measured
on the envelope. Re-measured by differencing consecutive raw `PigeonGyro/velocity` records
(100 ms apart, so no resampling artifact), restricted to ticks with |omega| > 1 rad/s and
split by whether |omega| is growing:

| log | spin-up p90 / p95 / max | spin-down p90 / p95 / max |
|---|---|---|
| 2026-08-08_16-55-54 | 11.28 / 12.03 / 16.98 | 14.07 / 22.60 / 44.42 |
| 2026-08-08_17-17-19 | 12.24 / 13.41 / 15.26 | 25.16 / 28.26 / 34.98 |
| actuallog | 13.27 / 15.92 / 60.36 | 23.39 / 28.28 / 55.22 |

Adopted: the three-log means of the p95 column, **13.8** and **26.4** rad/s². Both are
LOWER bounds on the instantaneous ceiling (100 ms differencing averages over the window),
which is the transfer-safe direction. Spin-down exceeds spin-up for the same reason
`max_decel` exceeds `max_accel`: a release saturates the loop instantly while acceleration
stays demand-limited. The `max` column's tail is impacts and is not used.

## Replay effect (`scripts/sim/replay.py`, both logs)

Pooled yaw RMSE against the Pigeon gyro (sim held through the gyro's own 10 Hz sampler so
the model is not charged for the reference's staleness), combined over both logs:
**1.079 → 0.377 rad/s**. Envelope clipping of the yaw command: **13.0% → 0%** on 16-55-54.
Translation is essentially unmoved (pooled |v| RMSE 0.358 → 0.357 on 16-55-54): raising the
cap lets the sim reach 3.819 m/s instead of 3.500 where the real robot reached 4.379, but the
residual there is drive DYNAMICS (accel droop, module lag), not the envelope.

# free-energy fixes (2026-08-09)

The stage-2 audit found two paths where the sim could produce force or yaw acceleration the
robot cannot. Both are closed here; the reproductions are `tests/test_traction.py::
test_no_module_transmits_more_than_its_share_of_the_friction_budget` and the `yaw alpha p95`
row `scripts/sim/replay.py` now prints.

## (A) `moi`: 4.0 → 6.4 kg·m²

4.0 was labelled "box-consistent with 57 kg × 0.5842 m frame" but sat **below the four
modules on their own** (4.10 kg·m² at r = 0.41309 m), so no real build could have it, and a
too-small inertia is over-powered rotation — the direction that does not transfer. Replaced
by a component construction (`RobotParams.moi`): modules 4.10 + bumper ring 0.95 + frame
rails 0.46 + battery 0.13 + superstructure 0.74 = **6.38**, shipped as 6.4. The DR bracket
moves 4.0–8.0 → **5.2–8.8**; the ceiling now exceeds the 7.94 of a uniform 0.9144 m plate
because this robot's mass is at its corners and a uniform plate bounds only a uniform robot.
`pwrdrive/sim2d` carried an even lower 4.0 default and a 3.0–6.0 range; both now match.

Still not a measurement. A bifilar swing settles it in ten minutes and should replace it.

## (B) per-module friction circle

`drivetrain._apply_module` computed each module's side force as `-module_lat_kp * v_lat`
with **no bound at all** — not the motor, not grip — and capped only the chassis resultant.
Worse, the chassis force cap and the yaw-torque cap were applied **independently**, so one
maneuver could draw μ·m·g of force *and* μ·m·g·L of torque in the same substep: twice the
friction the robot owns. `f_long` and `f_lat` are now clipped together on a circle of radius
cap/4 — longitudinal first, lateral takes the remainder, the same allocation order
`sim2d.dynamics.step_modules` already used (the 2D twin had this; the 3D sim was the one out
of contract). Quartering the chassis cap rather than μ·N keeps the tipped-drag surrogate,
which rides inside that cap, reachable.

Randomized-command search, ~20k contact-free ticks (`--rp module_lat_kp=0` in the third
column isolates the spring's contribution):

| | before | after | motors alone |
|---|---|---|---|
| max per-module \|f\| / (μN/4) | **2.697** | **1.000** | 0.808 |
| max chassis \|F\| | 671.0 N = μmg | 627.7 N | 541.5 N |
| max yaw \|T_z\| | 273.7 N·m | 252.2 N·m | 215.3 N·m |
| joint (\|F\| + \|T\|/L) / μN | 1.278 | 1.173 | 1.048 |

The residual 627.7 N above the four-motor 541.5 N is lateral **skid** — friction, not motor
work — and is dissipative by construction (`f_lat` always opposes `v_lat`).

## Harness: `yaw alpha p95`

`replay.py` now prints spin-up and spin-down |α| p95 for the sim and for the Pigeon,
differenced between consecutive **raw gyro records** and gated at \|ω\| > 1 rad/s — the same
estimator and the same gate this document's 13.8 / 26.4 came from. A sliding-LS slope over
the 50 Hz grid cannot be used: the Pigeon is a 10 Hz zero-order hold, and the staircase
attenuates the statistic ~5× on both sides, which hid a 2× model error.

| | before | after |
|---|---|---|
| 16-55-54 spin-up sim / gyro | 14.91 / 15.12 | 12.26 / 15.12 |
| 16-55-54 spin-down sim / gyro | 30.75 / 19.87 | **29.20 / 19.87** |
| 17-17-19 spin-up sim / gyro | 13.56 / 12.01 | 11.93 / 12.01 |
| 17-17-19 spin-down sim / gyro | 35.78 / 24.05 | **31.16 / 24.05** |
| 16-55-54 ω* RMSE vs gyro (floor 0.479) | 0.425 | **0.369** |
| 17-17-19 ω* RMSE vs gyro (floor 0.277) | 0.310 | **0.277** |

Spin-UP is now *under* the robot (0.81× / 0.99×), which is transfer-safe. Spin-DOWN is still
**1.3–1.5× over** and this is NOT closed. It is no longer free energy — after the circle
every newton comes out of one friction budget — but the budget itself is set by
`wheel_cof = 1.2`, which is an unedited PathPlanner GUI default and never a measurement, and
by `moi`, which is a construction. Sweeping μ down to 0.95 moves spin-down only 29.2 → 27.4
while costing translation (\|v\| RMSE 0.222 → 0.249), so μ is not the binding term; raising
`moi` to 9.4 would close it and is outside the constructible bracket. What settles it is the
purpose-built log: ≥3 full-stick spin-**stops** with the Pigeon at ≥50 Hz, plus a bifilar
swing for the inertia.
