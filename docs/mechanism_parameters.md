# Mechanism parameters — the consolidated table

This is the document an implementer wires mechanism dynamics into the simulator from. It
consolidates every mechanism parameter identified in this workflow — intake wrist, intake
roller / flow-through path, shooter, turret, and the climber that everything else dismissed
— with value, units, domain-randomisation range, provenance and the specific evidence.

**Provenance is a three-way grading and it is not negotiable:**

| tag | meaning |
|---|---|
| **MEASURED** | Read directly off logged data or CAD. The evidence column names the file and the statistic |
| **DERIVED** | Computed from MEASURED quantities by a stated relation. Inherits their uncertainty |
| **ASSUMED** | A guess, a prior, or a value copied from robot code that has never been checked against behaviour. **Every one of these must ship with the word GUESS in its config comment** |

Where a parameter is used as a *safety* bound, the table says whether the value is a
**maximum/minimum** or a **typical**, because a control-barrier argument that consumes a
median as a maximum is not a control-barrier argument. That mistake has already been made
once in this project (`T_down`, §1) and it is the reason this column exists.

Reproduce anything here with the command in its section header. Everything runs offline.

---

## 1. Intake wrist — position, dynamics, safety timings

The wrist is the best-characterised mechanism on the robot: 407 hold plateaus over 2 006 s,
138 segmented moves, 100 Hz absolute-encoder coverage in 35 March competition logs, plus 20
transitions in the two August wpilogs.

### 1.1 Geometry and setpoints

`uv run python scripts/mechanism/wrist_envelope.py --n 449`

| parameter | value | units | DR range | provenance | evidence |
|---|---|---|---|---|---|
| `u` convention | `u = v − 1 if v > 0.5 else v` | rot | — | **MEASURED** | The `[0,1)` wrap boundary sits *inside* the bottom plateau, so raw values near 1.000 are slightly past fully-down. Unwrap before anything else |
| encoder `zero_offset` | 0.113 | rot | fixed | **MEASURED** | SPARK duty-cycle absolute encoder config; confirmed by the three plateaus landing on the three `WristRaiseLocation` values |
| encoder ↔ rig joint | `q = −2π·u` | rad | fixed | **MEASURED** | Validated three ways: span fit (0.338 rot = 121.7° vs a 128.3° rig limit), direction (CAD `q = 0` is down/out), and the three March plateaus |
| `u_bottom` commanded | 0.000 | rot | fixed | robot code | `IntakeConstants.WristRaiseLocation` |
| **`u_bottom` actual rest** | **0.005** | rot | 0.000 – 0.008 | **MEASURED** | The arm rests on the hard stop, not at the commanded 0.000. **Any `u == 0` test never fires; use 0.005.** |
| `u_mid` | 0.100 | rot | **sample {0.100, 0.150}** | robot code + history | Moved twice this season: 0.17 → 0.15 (Mar 15) → 0.10 (Mar 28). Not a tuning knob — see §1.4 |
| `u_top` | 0.338 | rot | fixed | robot code | |
| `u_hard_stop` | 0.3533 | rot | 0.335 – 0.340 | **MEASURED** | Rig joint limit −2.22 rad. **Do not clamp commands here** — a TOP command would read 4% short |
| **`u_safe`** (trench) | **0.175** | rot | fixed (geometry) | **MEASURED (CAD)** | Sweep of all 474 033 `index_wrist.obj` vertices; wrist AABB top = 0.5652 m exactly at `u = 0.175` |
| `kTolerance` | 5 | deg | fixed | robot code | `IntakeConstants.java:42`; = 0.0139 rot |
| encoder jitter | 0.0006 | rot 1σ | 0.0003 – 0.0010 | **MEASURED** | Over 407 hold plateaus. Negligible; not worth randomising |

**Clearance under the 0.5652 m trench ceiling, and it is NOT monotonic in `u`:**

| pose | `u` | z_top (m) | margin | note |
|---|---|---|---|---|
| BOTTOM | 0.000 | 0.240 | +325 mm | x span `[+0.198, +0.634]`; **bottoms at z = −0.020 m, 20 mm below carpet** |
| MIDDLE (Aug) | 0.100 | 0.454 | +111 mm | |
| MIDDLE (March actual) | 0.145 | 0.528 | **+37 mm** | |
| trench-safe limit | **0.175** | 0.565 | **0** | |
| **worst fouling pose** | **0.282** | **0.614** | **−49 mm** | An *aborted* raise fouls harder than a completed one |
| TOP | 0.338 | 0.594 | −29 mm | x span `[+0.007, +0.315]` — entirely inside the bumper |
| hard stop | 0.353 | 0.581 | −15 mm | |

Deployed, the intake reaches **177 mm proud of the 0.4572 m bumper half-length**. That is
why M6 (wall push) must not run at BOTTOM, and why the intake is what hits things first.

### 1.2 Dynamics model — `scripts/mechanism/wrist_model.py`

`uv run python scripts/mechanism/wrist_model.py`

**There is exactly one wrist model and this is it.** Three mutually inconsistent
parameterisations were in circulation (this one; a first-order hand-tune with
`rate_up = 0.16` / `rate_down = 0.40` / dead time 0.09 s; and `IntakeParams`' 10–90% rise
times). The down-rates differed by 2.1× and the dead times by 1.8×, and whichever shipped
would have set the trench safety constant. This one wins because it is the only one with a
validation table and because it reproduces the March `u_safe` crossings within 15%. The other
two are **withdrawn**.

Structure: second-order, direction-asymmetric, in encoder rotations, `θ = 0` horizontal.
Up-travel is 20 A current-limited against gravity; down-travel is a braked gravity fall.

| parameter | value | units | DR range | provenance | evidence |
|---|---|---|---|---|---|
| `K_up` | 1.99 | 1/s | 1.6 – 2.5 | **DERIVED** (Nelder-Mead fit) | Fitted to 10 transits |
| `K_dn` | 3.91 | 1/s | 3.2 – 4.8 | **DERIVED** (fit) | Matches 4.0 read directly off the ω-vs-error table |
| `w_up0` | 0.2214 | rot/s | 0.19 – 0.25 | **MEASURED** | `ω_up(θ) = 0.207 − 0.078·cos(2πθ)`, R² fit over 6 angle bins |
| `w_up1` | 0.0797 | rot/s | 0.06 – 0.10 | **MEASURED** | Same fit. Gravity term: 0.129 rot/s at BOTTOM rising to 0.222 at θ = 0.28 |
| `w_dn_cap` | 0.845 | rot/s | 0.72 – 0.95 | **MEASURED — n = 1** | **Weakest number in the whole document.** One trace, `REV_20260328_231856` t = 46.73 s. Back-EMF ceiling of the 80:1 drive. Only TOP→BOT is long enough to approach it |
| `a_dn0` | 2.91 | rot/s² | 2.4 – 3.4 | **DERIVED** (fit) | Direct differentiation gave 1.55; the fit prefers stiffer because `tau` absorbs the ramp |
| `a_dn1` | 0.27 | rot/s² | 0.1 – 1.0 | **DERIVED** (fit, poorly constrained) | |
| `a_up` | 1.20 | rot/s² | 1.0 – 1.5 | **DERIVED** (fit) | |
| `a_brake` | 2.40 | rot/s² | 2.0 – 3.0 | **MEASURED** | TOP→BOT braking phase measured at 2.96 rot/s² |
| `tau` (rate-loop lag) | 0.043 | s | 0.03 – 0.07 | **DERIVED** (fit) | |
| `DEADBAND` | 0.0064 | rot | 0.004 – 0.008 | **MEASURED** | Motion ceases at \|e\| ≈ 0.006; sag lands at 0.003 |
| command dead time | 0.050 | s | 0.02 – 0.10 | **MEASURED** | Applied output steps ~0.06 s before motion |
| `I_limit` | 20 | A | fixed | robot code, **confirmed active** | 48–54% of BOT→MID samples sit at 20–22 A with commanded duty only 0.12–0.13 |
| `KP_spark` | 3.0 | duty/rot | fixed | **MEASURED** (recovered exactly) | Firmware |
| `K_ff` | 0.2 | V | fixed | **MEASURED** | |

**Randomise these parameters, not the derived transit times.** The model is what the sim
integrates; randomising its outputs instead of its inputs randomises the wrong thing. Use the
per-parameter DR ranges in the table above (they encode how well each one is actually
constrained — `a_dn1` deserves ±270%, `w_up0` deserves ±13%); the blanket "±15%" quoted
elsewhere is a summary of their typical width, not a substitute for them.

**Observation normalisers that depend on these values**, so that
`docs/policy_interface.md` §1.4 and this table cannot drift apart:

| observation dim | normaliser | why that value |
|---|---|---|
| `wrist_u` | **0.353** rot | The hard stop. Normalising by `u_top = 0.338` lets the observation exceed 1.0 |
| `wrist_rate` | **0.80** rot/s | Routine moves peak at 0.20–0.36 rot/s, but the FORCED-LOWER supervisor commands TOP→BOTTOM, whose measured peak is **−0.793 rot/s**. 0.40 would put the safety-critical case at −1.98; 0.845 (`w_dn_cap`) would confine everything routine to ±0.43 |
| `t_up_now` | **1.5** s | Covers the BOTTOM→unsafe case (1.08 s) with margin |

Validation (measured / model duration, measured / model peak rate). Eight of ten durations
within 6%, worst 13%:

```
0.005->0.100   1.07 / 1.17 s   +0.134 / +0.141 rot/s
0.097->0.005   0.71 / 0.72     -0.275 / -0.277
0.005->0.150   1.43 / 1.52     +0.145 / +0.149
0.147->0.005   0.82 / 0.83     -0.378 / -0.408
0.147->0.338   1.91 / 1.65     +0.230 / +0.208     <- worst case
0.338->0.150   0.91 / 0.92     -0.542 / -0.510
0.097->0.338   2.13 / 1.95     +0.215 / +0.208
0.338->0.100   0.97 / 1.00     -0.637 / -0.619
0.005->0.338   2.61 / 2.58     +0.223 / +0.208
0.338->0.005   1.13 / 1.11     -0.793 / -0.798
```

### 1.3 Safety timings — `T_down` and `T_up`

Segment `Logs/extracted/*/intake_wrist.parquet` on `|du/dt| > 0.02 rot/s` and time the
`u = 0.175` crossing from motion onset; add ~0.09 s for command dead time in the August
traces (`wrist_model.py` uses the 0.05 s figure and agrees within 15%).

| quantity | value | units | provenance | is it a bound? | evidence |
|---|---|---|---|---|---|
| **`T_down` (design)** | **0.75** | s | **DERIVED from MEASURED max** | **MAXIMUM — safety-critical** | Worst measured 0.66 s from command (`n = 29`), worst model 0.690 s at MIDDLE = 0.16. 9–14% design margin |
| `T_down` measured, → MIDDLE ≈ 0.16 | 0.57 (onset) / 0.66 (command) | s | **MEASURED**, n = 12 | max | The binding case |
| `T_down` measured, → MIDDLE ≈ 0.15 | 0.55 / 0.64 | s | **MEASURED**, n = 9 | max | |
| `T_down` measured, → MIDDLE ≈ 0.11 | 0.48 / 0.57 | s | **MEASURED**, n = 4 | max | |
| `T_down` measured, → BOTTOM | 0.46 / 0.55 | s | **MEASURED**, n = 3 | max, thin | Why FORCED-LOWER targets BOTTOM |
| `T_up(u)` from MIDDLE = 0.15 | 0.21 / 0.30 | s | **MEASURED**, n = 20 | **MINIMUM** | |
| `T_up(u)` from MIDDLE = 0.10 | 0.64 / 0.73 | s | **MEASURED**, n = 2 | minimum | |
| `T_up(u)` from BOTTOM | 0.99 / 1.08 | s | **MEASURED**, n = 2 | minimum | |

**Two withdrawn values that appear in older text and must not be used:**
`T_down = 0.513 s` (n = 6, one August log, **not a maximum** — 29% optimistic) and
`T_up = 0.543 s` (a scalar for a quantity that varies 3.6× with the MIDDLE setpoint).

**`T_down` and `T_up` are both functions of the MIDDLE setpoint**, because the descent
decelerates into its target: the closer MIDDLE sits to `u_safe`, the later the crossing. Since
the domain randomiser deliberately samples MIDDLE over `{0.100, 0.150}`, the sim must
recompute both per episode from the model rather than carrying constants.

### 1.4 Full-transit settle times (for reference only)

Do **not** seed a sim from these — seed from §1.2 and let these fall out.

| move | settle (±5° tolerance) | 10–90% rise | provenance |
|---|---|---|---|
| MID → BOTTOM | 0.68 – 0.70 s | 0.48 – 0.54 s | **MEASURED**, n = 2 |
| BOTTOM → MID | 0.84 – 0.86 s | 0.60 – 0.68 s | **MEASURED**, n = 2 |
| TOP → MID | 0.84 – 0.90 s | 0.66 – 0.72 s | **MEASURED**, n = 6 |
| MID → TOP | 1.28 – 1.74 s | 1.12 – 1.44 s | **MEASURED**, n = 6 |

Motion-duration (first movement to last movement, `scripts/mechanism/wrist_dynamics.py`) is
longer again: **2.13 s** for MID(0.10)→TOP and 1.91 s for MID(0.15)→TOP. The 1.12–1.44 s
figure that circulates as "the MID→TOP transit" is a **10–90% rise time**; settle is 1.5–2×
longer. At 4.12 m/s the settle figure is **8.2 m of committed travel**, not
4.6–5.9 m.

### 1.5 Hold currents — **and a warning about where they came from**

| pose | median hold current | peak observed | provenance |
|---|---|---|---|
| BOTTOM | 0.26 – 0.3 A | — | **MEASURED** (March revlogs, CAN 34, commanded stationary) |
| MIDDLE | 0.70 A median, 9–11 A typical hold | **80 A** | **MEASURED** |
| TOP | 0.26 – 2.6 A | **74 A** | **MEASURED** |
| overall wrist peak | — | **125 A** | **MEASURED** |

> **These come from the March `.revlog` stream and the current robot code does NOT log them.**
> `grep -rn "SignalLogger\|DataLogManager\|enableDataLogging" src/main/java` in 2026Rebuilt
> returns nothing, and `IntakeSubsystem.periodic()` logs only `WristPosition`, `WristSetpoint`
> and `FeedForward` (`IntakeSubsystem.java:117-119`). Any protocol step that checks wrist
> current is unexecutable until `docs/collection_protocol_v2.md` §0.2b lands.

A stationary wrist drawing 74–80 A against a 20 A smart limit is being back-driven by an
external load. Reflected through the 80:1 reduction over the ~0.40 m arm, 80 A is
**≈155 N of tip load with a NEO 550** (`kt ≈ 0.0097 N·m/A`) or **≈290 N with a NEO**
(`kt ≈ 0.0181`). Which motor is on CAN 34 is **not recorded anywhere** — it is question 4 of
the six in `docs/intake_damage_and_trench.md` §8.1. These are loads the mechanism *survived*:
an upper bound on "free", not a lower bound on "breaks", and valid only if the 80:1 stage
back-drives at all (question 5).

Thermal is a non-issue: wrist motor temperature 25 → 33 °C max across every log, median rise
2 °C. `OVERCURRENT_STICKY_WARNING` is set on CAN 34 in 27 of 35 logs; `STALL_WARNING` never
is.

---

## 2. Intake roller and the flow-through path

| parameter | value | units | DR range | provenance | evidence |
|---|---|---|---|---|---|
| roller command duty | **0.15** | — | 0.15 / 0.20 (era-dependent) | robot code | `IntakeConstants.intakeMotorSpeed`. Moved 0.7 → 0.2 → 0.15 this season. **The March logs measured a strictly binary +0.200/0.000 over 1 420 s**, so any capture calibration inherited from March is for a **33% faster roller** than the code now commands |
| roller spin-up time | 0.15 | s | 0.05 – 0.30 | **ASSUMED — GUESS** | There is **no roller encoder anywhere**. Roller speed is unobservable in principle from current logging |
| roller current, index feeding | 18.2 | A | — | **MEASURED** | vs 20.8 A idle — does **not** discriminate ball presence |
| roller-on time in dataset | 1 420 | s | — | **MEASURED** | 1 338 s of it with the wrist below θ = 0.02 |
| `capture_v_good` | 1.1 | m/s | **calibrate at M4c** | **ASSUMED — prior** | Top of the full-rate capture band. Fitted to Adam's description of intaking feel, not to data. `models.py:421` |
| `capture_rate` | 0.35 | /tick | — | **ASSUMED — prior** | `models.py:412` |
| `capture_rate_min` | 0.04 | /tick | — | **ASSUMED — prior** | Floor at very high approach speed |
| `jam_slow_v` | 0.45 | m/s | — | **ASSUMED — prior** | Bottom of the band |
| `jam_intake_rate` | 0.08 | P(stuck) | **calibrate at M4c** | **ASSUMED — prior** | `models.py:468` |
| `capture_center` | (0.58, 0, −0.175) | m | fixed | **DERIVED** (CAD) | Mouth reference point only — it anchors the extake spawn and the mouth end of `mechanism.path_points`. `capture_half` is **withdrawn**: capture is now a point-to-capsule distance against the live intake collider (`INTAKE_RADIUS + ball radius + capture_reach`, `intake.py`), so the reach follows the wrist and nothing is ingested through clear air. Fuel stays masked off the collider (MASK_INTAKE vs MASK_WORLD) so the roller cannot bat balls away |
| `capture_reach` | 0.0 | m | 0 – 0.02 | **ASSUMED** | Slack beyond roller contact. 0 = contact required. At the MID idle setpoint the roller clears a carpet ball by only **19 mm**, so a few cm here would restore "intakes with the wrist up" |
| `capture_angle_power` | 1.5 | — | **calibrate at M4c** | **ASSUMED — prior** | Cosine-lobe exponent on the angle between chassis velocity and intake +x. A 45° crab captures at 0.59×, a pure strafe at 0 |
| `path_points` arc length | 0.624 | m | fixed | **DERIVED** (end points) / **ASSUMED** (route) | The intestine as a polyline, mouth (`capture_center`) to muzzle (`shooting.turret_offset`). Balls occupy it serially at one ball diameter of pitch — this is what makes the path a queue with real length instead of parallel per-ball timers |
| index (CAN 35) dynamics | — | — | — | **NOT IDENTIFIABLE** | The extracted parquet carries current/voltage/applied_output only — **no velocity, no position column** |
| fire-rate ceiling | 2.15 | balls/s | — | **MEASURED** (empirical, index-limited) | p05 inter-shot gap 0.44 s over 395 gaps. Dip fraction is flat against previous gap (0.126 at 0.3–0.5 s vs 0.131 at > 3 s), so the flywheel fully recovers even at the fastest observed cadence — the limit is the **index/feed**, not the flywheel |

**Implied feed ceiling — now the calibration.** With the path a serial queue, `transit_time`
and the fire-rate ceiling are not independent knobs: a ball cannot leave the muzzle until the
one behind it has covered a ball diameter, so the queue's own throughput is `diameter /
(path_length / transit_time)`. The old `transit_time = 0.6 s` fed **6.9 balls/s**, three times
the **2.15 balls/s measured**, and `shooting.fire_rate` was the only thing holding the
cadence down — a config number, not the robot.

`transit_time` is therefore now **set from that gap**: 0.15 m of pitch at the p05 gap of
0.44 s is a feed of **0.341 m/s**, and the 0.749 m route is **2.20 s** end to end. The gap is
attributed to the FEED rather than to the flywheel because the per-ball velocity dip is the
same fraction at a 0.3–0.5 s cadence as at > 3 s: the wheels are fully recovered even at the
fastest cadence ever observed, so they cannot be what spaced the shots. What remains open for
M4c is the split between transit and index re-engage *within* that 0.44 s; a shorter route
with a slower feed would satisfy the same measurement.

**Ball count is provably unobservable on the real robot.** Three independent tests over
1 420 s of roller-on time, all negative: a rolling-median detrend gives 1 767 excursions with
a smooth unimodal amplitude distribution and no separable population; roller-vs-index
cross-correlation over ±1 s has no peak; roller current with the index feeding (18.2 A) vs
idle (20.8 A) does not discriminate. There is no ball sensor, no roller encoder and no limit
switch anywhere in the flow-through path. `MatchStatus/isShooting` is a per-loop feed flag,
not a per-ball event (230 rising edges, median gap 0.34 s, no separating distribution).

**The hardware cannot intake with the wrist raised.** `IntakeCommand.execute()` sets
`setWristPosition(BOTTOM)` and `runIntakeMotor(...)` in the same branch
(`IntakeCommand.java:68-84`). Any sim whose action space decouples roller from wrist lets the
policy learn a capture behaviour the robot cannot perform.

---

## 3. Shooter

| parameter | value | units | DR range | provenance | evidence |
|---|---|---|---|---|---|
| spin-up ramp rate | 5 813 | RPM/s | 5 619 – 6 406 (p10–p90) | **MEASURED** (75 spin-ups) | Current-limited ramp |
| first-order tail `τ` | 0.099 | s | 0.08 – 0.12 | **MEASURED** | |
| `t95` / `t99` to setpoint | 0.44 / 0.60 | s | — | **DERIVED** from the above | |
| free-coast decay | 0.197 | /s | 0.15 – 0.25 | **MEASURED** | Viscous; free-coast `τ` = 5.1 s |
| per-ball speed loss | **12.7** | % | 10 – 16 | **MEASURED** | Scale-free and measured **identically at 1 500 and 2 500 RPM** — prefer this over the inertia figure |
| flywheel inertia | 0.0033 | kg·m² | order-of-magnitude only | **DERIVED — unreliable** | Inherits the unknown ball exit velocity and contact radius. Treat as O(1) correct, not as a number |
| `IsSpunUp` band | 60 | RPM | fixed | robot code | `ShooterSubsystem.java:200`. Requires **both** wheels inside the band |
| leader/follower divergence | up to 435 | RPM | — | **MEASURED** | In transients. Follower dips ~18% deeper on a shot (318 vs 270 RPM) |
| stator current limit | ~60 | A | — | **MEASURED (March revlogs only)** | **Not logged in any wpilog** — `ShooterSubsystem.periodic()` logs velocity/position/appliedOutput and no current (`ShooterSubsystem.java:195-204`) |
| transport delay | ≤ 1 robot loop (≤ 20 ms) | s | — | **DERIVED / bounded** | The apparent 175 ms and 97 ms dead times are NT logger stalls at the exact command instants — a logging artefact. REV data bounds it below 50 ms. Do not model separately |
| shot model RPM | `135·d + 1928` | RPM | — | **MEASURED — empirical, narrow** | Regression over a **1.047–4.436 m** band with **zero shots beyond 5 m** |
| shot flight time | `0.295·d + 0.433` | s | — | **MEASURED — empirical, narrow** | Same band |
| ball exit velocity | **unknown** | m/s | — | **NOT DERIVABLE** | The robot's own shot model is **not ballistically self-consistent** with `kTurretTheta = 45°`: at d = 3 m it implies a 3.2 m/s launch over a 1.32 s flight, which does not close. **Do not invert it to obtain exit velocity** |

**A single-flywheel sim model will under-predict gate-closed time**, because `IsSpunUp`
requires both wheels inside 60 RPM and they diverge by up to 435 RPM.
`Shooter/VelocityRPM` is their *mean* and hides this — do not fit to it alone.

---

## 4. Turret

| parameter | value | units | DR range | provenance | evidence |
|---|---|---|---|---|---|
| aim gate | **4.584** | deg | fixed | **DERIVED** | `ContinuousShooter.java:118`: `getAimTimeLeftMs() <= kTurretOffByMs = 20 ms`, and 20 ms × 0.63662 rot/s = 0.012732 rot |
| yaw feedforward `kFFCommand` | −0.5 | V per rad/s | fixed | robot code, **verified exactly in logs** | `TurretConstants.java:23`. `FF + 0.5 × YawRateRadPerSec` is 0 to machine precision in both logs |
| tracking lag | **1.66 or 0.97** | deg per rad/s of chassis yaw | — | **MEASURED — CONTESTED 1.7×** | 1.66 in `16-55-54`, 0.97 in `17-17-19`. Propagates to a max firing yaw of **2.8 vs 4.7 rad/s**. The disagreement exists because only `16-55-54` has substantial data above 5 rad/s. **This is the one genuinely contested number in the mechanism set**; M5c resolves it in 4 minutes |
| P(aim gate open) vs chassis yaw | 0.93 at 0–0.5; 0.27–0.29 at 3.1–5.2; **0.08 at 7.3–9.1** rad/s | — | — | **MEASURED, model-free**, n = 367 | At the measured chassis peak of 8.87 rad/s the gate is open on 8% of loops. **Chassis yaw does not outrun turret *rate* — it outruns turret *accuracy*** |
| backlash | ≤ 2.5 | deg (upper bound) | — | **NOT SEPARABLE** | Motor-vs-output discrepancy is 5° at rest but 29° at 200–600 °/s, i.e. it scales with rate and is dominated by CAN frame-time skew, not lash. Not separable from encoder quantisation. Needs a bench test with the robot disabled |
| motor : turret gearing | 3 : 1 | — | fixed | robot code | `Turret/Velocity` is **motor** RPM: divide by 3 and by 60 for turret rot/s |
| `kTurretTheta` | 45 | deg | fixed | robot code | `TurretConstants.java:16`. Not ballistically consistent with the shot model — see §3 |

**Two logging traps.** `Turret/AppliedOutputWant` is **mislabelled in the robot code**: it
logs `getOutputCurrent()`, i.e. amps, not a duty command (`TurretSubsystem.java:150`).
`Turret/PositionDeg` is `[0, 360)`, **not** ±180.

---

## 5. Climber (SPARK CAN 46) — not an action, but a real power-budget term

All three documents dismissed the climber in one line as "endgame, fully 3D, out of scope"
and nobody opened the data. Excluding it from the *action* space is right. Excluding it from
the *power* model is not.

`uv run python -c "..."` over `Logs/extracted/*/climber.parquet` (35 logs, 1 177 850 samples):

| parameter | value | units | provenance | evidence |
|---|---|---|---|---|
| active fraction (`\|applied_output\| > 0.02`) | **14.1** | % | **MEASURED** | 165 841 of 1 177 850 samples — more active time than the intake roller's 1 420 s |
| current on active samples | p50 **15.6**, p95 **39.7**, max 84.2 | A | **MEASURED** | |
| applied output span | ±1.0 | — | **MEASURED** | Full range, both directions |
| `primary_pos` travel | 0.28 – 0.32 | rot | **MEASURED** | It *does* move — this is a working mechanism, not a stalled or mislabelled one |

A motor drawing 15–40 A for a seventh of every match belongs in the battery-sag and brownout
model (`docs/policy_interface.md` §6.5) and in the state-of-charge ladder
(`docs/collection_protocol_v2.md` §6). It is currently in neither.

---

## 6. Chassis constants the mechanism model depends on

Listed because every impulse, force and traction number above is scaled by them.

| parameter | value | units | provenance | note |
|---|---|---|---|---|
| **robot mass** | 57.0 | kg | **ASSUMED — GUESS, never weighed** | `pwrdrive/config/models.py:130`. **Everything in the damage model scales linearly with this.** A bathroom scale closes it in 60 s |
| yaw MOI | 4.0 | kg·m² | **DERIVED from the guess** | "Box-consistent with 57 kg × 0.5842 m frame" — i.e. derived from an unmeasured mass. M0b measures it |
| wheel diameter | 0.089 | m | **ASSUMED** (unloaded CAD) | A compressed tread on carpet is typically 2–4% smaller. Multiplicative bias on every velocity, acceleration and distance. Pre-flight calibration in `collection_protocol_v2.md` §3 |
| module radius `L` | 0.41309 | m | **DERIVED** | `frame/2·√2` with `frame = 0.5842` |
| drive gear ratio | 4.94 | — | robot code | |
| `wheel_cof` (μ) | 1.2 | — | **ASSUMED** | Sim carpet is 1.0. M6 returns only a one-sided bound: at the 70 A stator limit the drivetrain delivers ~606 N against a ~559 N robot weight, so it can only break traction if μ < 1.08 |
| drive stator / supply limit | 70 / 30 | A | robot code, **both annotated `// TEMP`** | Never measured. M1 and M6 measure them |
| Kraken `kT` | 0.0195 | N·m/A | vendor | 7.09 N·m stall / 364 A stall |
| `max_accel` / `a0` / `droop` | 6.2 / 7.34 / 1.36 | m/s², m/s², 1/s | **MEASURED** | `a = 7.34 − 1.36·\|v\|`, zero near 5.4–5.66 m/s |
| **`max_decel`** | 8.1 | m/s² | **ASSUMED — labelled "measured p95" but contaminated** | The distribution it is a p95 of reaches −26.6 to −35 m/s² against an 11.8 m/s² grip ceiling. Not identifiable without the IMU channel |
| **`max_alpha_decel`** | 26.4 | rad/s² | **ASSUMED — same problem** | |
| `max_alpha` | 13.8 | rad/s² | **MEASURED p95, not a simultaneous maximum** | Measured on logs where translation was happening at the same time. `13.8 × 0.41309 = 5.70 m/s²` of module tangential demand — do not add it to `max_accel` as an independent box |
| pack `R_int` | ~12.5 | mΩ | **MEASURED (confounded)** | Regression of per-SPARK bus voltage on summed mechanism current, 35 March logs, n = 235 563. Confounded because the TalonFX drivetrain contributes no current to the sum — treat as a bound |
| pack open-circuit `V` | ~12.57 | V | **MEASURED (confounded)** | Same regression. Bus voltage seen down to 6.71 V |

---

## 7. Changes to `pwrdrive/config/models.py` — APPLIED

**Status: applied.** Everything in this section is in `pwrdrive/config/models.py` as of the
mechanism-wiring pass, and the wrist is now a simulated mechanism in both hosts
(`pwrdrive/dynamics/wrist.py`, one model, both simulators) rather than a set of unread
constants. Four things landed differently from the diff below and the diff text is left
intact so the difference is visible:

* **`moi` is 6.4, not 4.0.** §6 still tabulates 4.0; that predates the spin-down work,
  which showed 4.0 sits below the four swerve modules alone (4.10 kg·m² at r = 0.41309) and
  so is not reachable by any real build. It carries the GUESS label §0 requires, but do not
  reinstate the value.
* **§7.5's trench-shield block landed as configuration only.** `wrist_t_lower_to_safe` has a
  consumer (`dynamics.wrist.time_to_cross` recomputes it per MIDDLE setpoint, and a test
  pins the 0.690 s worst case under the 0.75 s design maximum); the eight
  `trench_shield_*` fields do not yet — the FORCED-BRAKE supervisor of
  `intake_damage_and_trench.md` §4 is not built.
* **§7.6 replaced the force gate rather than deprecating it in place.** `impact_min_force`
  is now dead config; `pwrdrive/core/sim.py::_detect_intake_impacts` gates on closing speed
  against `impact_v_free` and records `mass * v_close` in newton-seconds.
* **§7.9's interim four-time form was not used at all.** `IntakeParams` is deleted;
  `pwrdrive/sim2d/params.py::wrist_params` reads `MechanismConfig` through
  `pwrdrive.dynamics.from_mechanism_config`, which is the only legal constructor.

Two errors this section contains, found by checking it against its own evidence:

* §1.2's validation table is described as "eight of ten durations within 6%". Recounting
  the table it prints: **seven** are within 6.1% (six within 3%), the eighth is 8.4%, and
  the worst is 13.5%. `tests/test_wrist.py` pins the recounted figures.
* §1.1's `q = -2*pi*u` mapping is right and the simulator's was backwards. `core/model.py`
  had `WRIST_DEPLOYED = -2.0` and `WRIST_STOWED = -0.05`; sweeping the compiled rig puts
  the wrist geom at z = 0.080 m at q = 0 and z = 0.508 m at q = -2.0, so the articulation
  had been raising the wrist to intake and dropping it to stow. Both constants are now
  derived from `u` (`wrist_qpos`). Corroborates `intake_damage_and_trench.md` Drift 2.

The original text follows. Every **ASSUMED** value below carries `GUESS` in its comment, as required
by §0's grading rule.

### 7.1 `RobotParams`

```diff
-    mass: float = 57.0  # kg (competition robot + battery + bumpers)
-    moi: float = 4.0  # kg·m² about z (box-consistent with 57 kg × 0.5842 m frame)
+    # GUESS: the robot has never been weighed. Every force, traction, push-force and
+    # impact threshold in the project scales linearly with this. Replace with the
+    # pre-flight scale reading (collection_protocol_v2.md §3) before trusting any of them.
+    mass: float = 57.0  # kg, GUESS (competition robot + battery + bumpers)
+    # GUESS: derived from the guessed mass. M0b (collection_protocol_v2.md §7) measures it.
+    moi: float = 4.0  # kg·m² about z, GUESS
```

### 7.2 `RobotParams` — braking bounds are not measurements

```diff
-    max_decel: float = 8.1  # m/s², measured p95
-    max_alpha_decel: float = 26.4  # rad/s², gyro spin-down p95 (was 9.3; see max_alpha)
+    # GUESS, not a measurement. These are p95s of a contaminated distribution: 0.1 s-smoothed
+    # dv/dt in the source logs reaches -26.6 m/s^2 and per-event mean decel -35.08 m/s^2
+    # against an 11.8 m/s^2 grip ceiling, and those extremes cannot be separated from odometry
+    # artefacts without stator current or an IMU accel channel (neither is logged).
+    # policy_interface.md §2.5 consumes these as HARD action-space bounds; until
+    # collection_protocol_v2.md §0.2c lands, prefer the coupled bound
+    # min(a0 - droop*|v|, mu*g) for braking as well as acceleration.
+    max_decel: float = 8.1  # m/s², GUESS (unidentified)
+    max_alpha_decel: float = 26.4  # rad/s², GUESS (unidentified)
```

### 7.3 `MechanismConfig` — new wrist state block

```diff
+    # --- wrist state (the wrist becomes a commanded first-class state) -------------------
+    # Geometry: docs/mechanism_parameters.md §1.1; CAD sweep scripts/mechanism/wrist_envelope.py
+    wrist_u_bottom: float = 0.005       # rot, MEASURED rest position at the hard stop.
+                                        # The COMMANDED WristRaiseLocation.BOTTOM is 0.000;
+                                        # the arm rests at 0.005, so no u == 0 test ever fires.
+    wrist_u_mid: float = 0.100          # rot, Aug 2026 setpoint. March ran 0.12-0.16.
+    wrist_u_top: float = 0.338          # rot
+    wrist_u_hard_stop: float = 0.3533   # rot, rig limit. Do NOT clamp commands to this.
+    wrist_u_trench_safe: float = 0.175  # rot, CAD: wrist AABB top == ceiling_z 0.5652 m
```

### 7.4 `MechanismConfig` — wrist dynamics, seeded from `wrist_model.py`

```diff
+    # --- wrist dynamics -----------------------------------------------------------------
+    # THE model is scripts/mechanism/wrist_model.py (validated against 10 transits, 8 of 10
+    # durations within 6%). Two earlier parameterisations -- a first-order hand-tune
+    # (rate_up 0.16 / rate_down 0.40 / deadtime 0.09) and IntakeParams' 10-90% rise times --
+    # are WITHDRAWN. They disagreed by 2.1x on down-rate and both fed the trench safety
+    # constant. Randomize THESE parameters +/-15%, not the derived transit times.
+    wrist_deadband_rot: float = 0.0064  # rot,      MEASURED
+    wrist_k_up: float = 1.99            # 1/s,      fitted
+    wrist_k_down: float = 3.91          # 1/s,      fitted
+    wrist_w_up0: float = 0.2214         # rot/s,    MEASURED (gravity-unloaded up-rate)
+    wrist_w_up1: float = 0.0797         # rot/s,    MEASURED (cos(2*pi*theta) gravity term)
+    wrist_w_down_cap: float = 0.845     # rot/s,    MEASURED from a SINGLE trace -- weakest
+                                        #           number in the mechanism set
+    wrist_a_down0: float = 2.91         # rot/s^2,  fitted
+    wrist_a_down1: float = 0.27         # rot/s^2,  fitted, poorly constrained
+    wrist_a_up: float = 1.20            # rot/s^2,  fitted
+    wrist_a_brake: float = 2.40         # rot/s^2,  MEASURED (2.96 in the braking phase)
+    wrist_tau_s: float = 0.043          # s,        fitted rate-loop lag
+    wrist_deadtime_s: float = 0.05      # s,        MEASURED (0.02-0.10)
+    wrist_current_limit_a: float = 20.0 # A,        robot code, confirmed active in logs
```

### 7.5 `MechanismConfig` — trench shield

```diff
+    # --- trench shield (docs/intake_damage_and_trench.md §4.2) --------------------------
+    trench_shield_enabled: bool = True
+    # SAFETY CONSTANT and a DESIGN MAXIMUM, not an observation. Worst measured command->
+    # u_safe crossing is 0.66 s (n=29, March revlogs at 100 Hz); worst model 0.690 s.
+    # An earlier value of 0.513 s came from n=6 in one August log and was NOT a maximum.
+    # T_down is a FUNCTION of wrist_u_mid -- recompute per episode when that is randomized.
+    wrist_t_lower_to_safe: float = 0.75     # s  (same key as intake_damage_and_trench.md §7)
+    trench_shield_t_lat: float = 0.06       # s, 25 Hz policy tick + 50 Hz supervisor tick
+    trench_shield_margin: float = 0.65      # m = 0.30 base + 0.35 localiser-jump p99.9
+    trench_shield_brake: float = 4.0        # m/s^2 the FORCED-BRAKE supervisor guarantees.
+                                            # 0.0 recovers the velocity-only bound (NOT sound).
+    trench_shield_inflate: float = 0.462    # m, intake circumradius at TOP. 0.6466 (bumper
+                                            # half-diagonal) is the conservative alternative.
+    trench_shield_forced_target: str = "BOTTOM"  # NOT MIDDLE: descent decelerates into its
+                                            # target, so a MIDDLE target makes the safety
+                                            # constant depend on a setpoint that has moved
+                                            # three times this season.
+    trench_shield_pose_max_cov: float = 0.30   # m, sqrt(tr(P)) gate on the raise
+    trench_shield_pose_max_age: float = 0.25   # s
+    trench_shield_jump_thresh: float = 0.35    # m, single-update pose step that trips the gate
+    trench_shield_jump_hold: float = 0.50      # s the gate stays tripped after a jump
```

### 7.6 `MechanismConfig` — intake damage, replacing `impact_min_force`

```diff
-    impact_min_force: float = 200.0
+    # DEPRECATED, kept for schema stability. 200 N cannot separate free contact from damage:
+    # a robot merely leaning on a wall sustains mu*m*g = 1.2*57*9.81 = 671 N, 3.4x the
+    # threshold, so the detector fires continuously on exactly the contact that must be free.
+    impact_min_force: float = 200.0  # DEPRECATED -- see impact_v_free / impact_j_ref
+    impact_v_free: float = 1.2   # m/s. DERIVED: set just above IntakeConfig.capture_v_good
+                                 # = 1.1 so the entire useful intaking approach band is free
+                                 # by construction. If either is retuned, retune both.
+    impact_v_ref: float = 3.0    # m/s, severity saturates here. GUESS -- nothing in any log
+                                 # measures where the intake breaks. One sentence from Adam
+                                 # replaces it (intake_damage_and_trench.md §8.1 q1).
+    impact_j_ref: float = 171.0  # N.s = mass * impact_v_ref. GUESS twice over: inherits
+                                 # impact_v_ref AND the unmeasured RobotParams.mass.
```

### 7.7 `IntakeConfig` — flag the uncalibrated priors

```diff
-    capture_v_good: float = 1.1  # m/s, top of the band where capture is at full rate
+    # GUESS: fitted to Adam's description of intaking feel, never to data. M4c
+    # (collection_protocol_v2.md §7) is the only way to calibrate it.
+    capture_v_good: float = 1.1  # m/s, GUESS
-    jam_intake_rate: float = 0.08  # P(stuck in the intake mouth) at capture.
+    # GUESS: hand-set prior. STALL_WARNING and every FAULT/* bit are false in all 35 March
+    # logs for CAN 33 and 34 -- ball-path jams are invisible to those controllers, so this
+    # cannot be calibrated from any existing data. M4c is the only route.
+    jam_intake_rate: float = 0.08  # P(stuck in the intake mouth) at capture. GUESS
```

### 7.8 `DomainRandomizer` (`pwrdrive/sim2d/params.py`) — one missing field

```diff
     drive_gain: Range = Range(0.98, 1.06)
+    # The measured yaw gain at full stick is -7.975 rad/s against a derived -pi/L = -7.605,
+    # a 4.9% excess that policy_interface.md §8 admits it cannot explain. drive_gain scales
+    # LINEAR drive only, so without this field that discrepancy is assumed away rather than
+    # randomized over.
+    yaw_gain: Range = Range(1.00, 1.10)
```

### 7.9 `IntakeParams` (`pwrdrive/sim2d/params.py`) — reseed, do not patch

`IntakeParams` currently carries **10–90% rise times** as if they were transit times
(`t_mid_to_top: Range(1.12, 1.44)`). Settle is 1.5–2× longer, so a sim seeded from these
raises the intake roughly twice as fast as the hardware.

**Do not simply widen the ranges to the settle times.** Replace the four-time
parameterisation with the §7.4 model, and let transit times fall out of integrating it. If
the four-time form must be kept for schema reasons in the interim, the settle values are
`t_mid_to_bottom (0.68, 0.70)`, `t_bottom_to_mid (0.84, 0.86)`, `t_top_to_mid (0.84, 0.90)`,
`t_mid_to_top (1.57, 2.28)` — and that interim form **cannot** reproduce the setpoint
dependence of `T_down`, so it must not be used for anything trench-related.

Also: `middle: float = 0.100` should be sampled from `{0.100, 0.150}` per episode
(`policy_interface.md` §6.4), and `bottom: float = 0.000` should become `0.005`.

---

## 8. What is still not known

Ranked by how much damage the gap does.

1. **`v_ref` — the speed at which the intake actually breaks.** ASSUMED at 3.0 m/s. No log
   measures it, no safe maneuver produces it, and the entire impact-severity curve is anchored
   on it. **One sentence from Adam replaces it.**
2. **Robot mass.** ASSUMED at 57.0 kg, never weighed. Everything in §6 and every impulse in
   §7.6 scales linearly with it. A bathroom scale closes it in 60 seconds.
3. **Turret tracking lag: 1.66 or 0.97 deg per rad/s.** A 1.7× disagreement between two logs
   that propagates to a factor-of-two error in the maximum chassis yaw that still permits
   firing, and therefore in achievable score. M5c resolves it in four minutes.
4. **`w_down_cap = 0.845 rot/s` rests on a single trace.** It is the down-rate saturation and
   it feeds `T_down`. The 808 unconverted revlogs would fix it — converted **by cohort**
   (`collection_protocol_v2.md` §0.4), never pooled.
5. **Which motor is on SPARK CAN 34, and whether the 80:1 stage back-drives.** Together they
   collapse the §1.5 tip-force bracket from 155–290 N to one number, or void it entirely.
6. **Roller spin-up time.** ASSUMED at 0.15 s. There is no roller encoder, so it is
   unobservable in principle from the current logging — this one needs a bench test or a
   sensor, not more log mining.
7. **Ball exit velocity and flywheel contact radius.** Not in any log and not derivable from
   the robot's own shot model, which is not ballistically self-consistent. Prefer the
   dimensionless 12.7% per-ball speed loss, which is scale-free and measured identically at
   1 500 and 2 500 RPM.
8. **Whether the two shooter wheels stay coupled.** They are independently controlled and
   diverge by up to 435 RPM in transients.
9. **Index (CAN 35) dynamics.** The parquet carries no velocity or position column, so the
   2.15 balls/s ceiling stays empirical.
10. **Turret backlash.** Bounded at ≤ 2.5° but not separable from encoder quantisation and
    CAN frame-time skew. Needs a bench test with the robot disabled, not a driving maneuver.
