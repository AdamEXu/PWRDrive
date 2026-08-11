# Practice-Session Data Collection Protocol v2

Supersedes the maneuver list in `swerve_log_collection.md` for any session run after
2026-08-09. That document is still the authority on **how** to capture and retrieve logs
(USB stick, dashboard Record app, `label.py`, where files go) — read §"Two ways to
capture", §"Retrieving the logs afterward" and §"Labelling a session" there and do not
duplicate that work here. Everything below replaces its §"Pre-flight" and §"Maneuvers".

The session this plan is written for is the last one before the policy has to train, so
the ordering rule throughout is: **anything that cannot be recovered from a later session
goes first, and anything that degrades the battery or risks the intake goes last.**

---

## 1. What changed since `swerve_log_collection.md`

| Then | Now |
|---|---|
| No real telemetry existed; the doc was written to get a first log at all | Two 2026-08-08 logs exist and have been mined to exhaustion. The gaps are now known precisely, not guessed |
| "Calibrates kV / kA / mass / MOI" | kV/kA are **not** identifiable without current. The 2026-08-08 logs contain **zero** drivetrain current, voltage or IMU-acceleration samples |
| "Do 2-3 reps of each" for 10 maneuvers | Reps are specified per maneuver, and the maneuver set is ordered so a cut-short session still lands the top items |
| "Fresh, full battery. Swap if sag below 12.0 V" | Battery state is now a **measured variable**, not a hygiene rule. 96–100% of all existing samples are below 12.0 V, so "just use a fresh pack" would leave the sag model uncalibrated in the regime the robot actually operates in |
| "Drive-into-wall stall (brief!)" | Same maneuver, but it produces **nothing** unless the new current telemetry is on. Sequenced last, on a spendable pack |
| Drivetrain only | Intake, shooter, turret and ball-capture maneuvers added. Wrist mechanism dynamics are already well characterised statically; what is missing is everything *at chassis speed* |

Two corrections to numbers quoted elsewhere:

- **Brownouts in `2026-08-08_17-17-19` are 39, not 15.** `SystemStats/BrownedOut` has 79
  change records, 39 of them `true`. Minimum `SystemStats/BatteryVoltage` = 6.794 V.
- **Intake transit times in circulation are 10–90% rise times, not full moves.**
  MIDDLE→TOP settles at **2.13 s** (measured n=3, plus 1.98–2.14 s in the August logs), not
  1.12–1.44 s. At 4.12 m/s that is **~8.2 m of commit distance**, not 4.6–5.9 m. The
  recovery direction, TOP→MIDDLE, is **0.98 s ≈ 4.0 m**; crossing back below the
  trench-safe threshold `u = 0.175 rot` takes up to **0.66 s** (n = 29, March revlogs at
  100 Hz), for which the design constant is **0.75 s**. An earlier figure of 0.513 s was an
  n = 6 August sample and is **not a maximum** — see `docs/intake_damage_and_trench.md`
  §1.3b, which also shows this quantity is a *function* of the MIDDLE setpoint.

---

## 1.1 Two venues, not one — the practice field has no terrain

The practice field has **no BUMP and no trench**. Neither does any log: the robot has never
driven over either, so every terrain number in the simulator today is derived from the game
manual and from Adam's recollection, and **none of it is measured**. That is the single
largest unvalidated surface in the model, and no amount of practice-field time closes it.

So this protocol covers two sessions at two venues:

| | Practice field (§7) | Community field (§13) |
|---|---|---|
| When | The session this doc was written for | **≥ 1 week out**, contingent on access |
| Covers | M0–M6, M8, M9 — drivetrain, intake, shooter, turret, power | T0–T4 — bump, trench, and everything about losing wheel contact |
| Terrain | None exists | The only place it exists |

**Nothing in §7 should be deferred waiting on §13**, and nothing in §13 can be faked at the
practice site. Run §7 as written; run §13 when the field becomes available. If the two ever
compete for the same afternoon, §7 wins — it feeds every part of the model, whereas §13
feeds one part that is currently a placeholder either way.

Until §13 runs, treat every terrain quantity in the sim — crossing time cost, high-centring
threshold, landing impact, pitch/roll excursion, intake fouling on the crest — as
**provisional and labelled as such at the point of use**, not as calibration.

---

## 2. Section 0 — desk work, before anyone touches the robot

None of this costs practice time. All of it changes what the practice time is worth. **If
item 0.1 is not done, most of the session produces data that still cannot identify
traction or current limits — the same failure mode as 2026-08-08.**

### 0.1 Turn the motor telemetry flag ON — and budget for the CAN bus

`SwerveConstants.kLogMotorTelemetry` (added by PinewoodRobotics/2026Rebuilt#8, branch
`claude/log-swerve-motor-telemetry`, commit `76491bc`) defaults to `false`.

**It is not on any mainline branch.** `grep -rn kLogMotorTelemetry src/main/java` on the
currently checked-out tree returns nothing — the working copy is on
`fix/vision-fusion-timing`. "Flip the flag" is not the instruction. The instruction is:
**merge or cherry-pick `76491bc` onto the deploy branch, then set the flag `true`, then
deploy, then write the resulting commit SHA into `notes.md` and check it against the
DriverStation console.** Getting this wrong costs the entire session.

It adds, per module (`Wheels/<port>/`):
`driveAppliedVolts`, `driveStatorAmps`, `driveSupplyAmps`, `driveVoltsTimestamp`,
`driveAmpsTimestamp`, and the four `turn*` equivalents.

**Add two more lines while you are in that file.** `76491bc` raises the TalonFX
`SupplyAndTemp` status frame to 50 Hz. `getDeviceTemp()` already rides that frame, so
logging it costs **zero** additional bus bandwidth:

```java
Logger.recordOutput(base + "driveDeviceTempC", driveTempSignal.getValueAsDouble());
Logger.recordOutput(base + "turnDeviceTempC",  turnTempSignal.getValueAsDouble());
```

Without it, every slot after M6 in the battery ladder carries an unmeasured torque-derating
covariate that moves in the same direction as pack depletion, and the two are not separable
after the fact.

**Why the timestamps matter, and what you must not do with the data:** motor voltage rides
the `MotorOutput` status frame (100 Hz) and both currents ride `SupplyAndTemp` (4 Hz stock,
raised to `kMotorTelemetryHz = 50` by the patch). They are refreshed together via
`BaseStatusSignal.refreshAll` but they are *not sampled* together — within one 50 Hz robot
loop the pair can be up to a frame apart. Against the 78 ms drive time constant that is a
material skew. Offline fits must align on `driveVoltsTimestamp` / `driveAmpsTimestamp`,
never on the log record time. Anyone who ZOHs volts and amps onto a common grid and
regresses one against the other will get a wrong resistance and a wrong kT.

**The risk this creates:** CAN utilization in the existing logs is already p50 **0.696**,
p90 **0.780**, max **1.000** (`SystemStats/CANBus/Utilization`, both logs). Raising
`SupplyAndTemp` from 4 Hz to 50 Hz on eight TalonFX is a large addition to a bus that
already touches saturation. This is the single most likely way the session silently
produces garbage. Mitigations, in order:

1. Verify utilization live in the first two minutes (§4, gate G-4). This is non-negotiable.
2. If utilization sits above 0.90, drop `kMotorTelemetryHz` to **20.0** and redeploy. 20 Hz
   current is still enough for the traction and current-limit questions, which are about
   plateaus, not transients.
3. If it is still above 0.90 at 20 Hz, cut the four **turn** motors from the patch and keep
   drive only. Turn current is a nice-to-have; drive current is the whole point.
4. Turn the flag **off** again before any competition deploy.

### 0.2 Fix PowerDistribution logging — pack current is currently dead

`PowerDistribution/TotalCurrent`, `TotalPower`, `TotalEnergy`, `Temperature` and
`ChannelCurrent` each have **exactly one record** in both logs (t = 0.7 s, value 0.0);
only `PowerDistribution/Voltage` is live (10 863 records). `grep -rn PowerDistribution
src/main/java` returns nothing — the PDH is never registered with AdvantageKit, so the
default instance is logging a module that is not there.

Register it explicitly (`LoggedPowerDistribution.getInstance(<PDH CAN id>,
ModuleType.kRev)` in `Robot.java` before `Logger.start()`). Pack current is the cleanest
possible input to the battery-sag model and it makes the whole of §6 (battery ladder)
regressable rather than merely descriptive. It is a five-line change.

### 0.2b Log mechanism current — **the robot logs none of it, at all**

This is the single largest hole in the previous version of this plan, and four of its
in-session verification steps depended on channels that do not exist.

```sh
uv run python scripts/logs/probe.py /Users/adam/Downloads/2026-08-08_16-55-54.wpilog --list \
  | grep -iE "amp|current"
```

returns exactly **one** mechanism current channel on the whole robot:
`Climber/OutputCurrent` (4 316 records). `IntakeSubsystem.periodic()` logs only
`WristPosition`, `WristSetpoint` and `FeedForward`
(`2026Rebuilt/src/main/java/frc/robot/subsystem/IntakeSubsystem.java:117-119`);
`ShooterSubsystem.periodic()` logs velocity, position, applied output and `IsSpunUp` and
**no current** (`ShooterSubsystem.java:195-204`). Worse,
`grep -rn "SignalLogger\|DataLogManager\|enableDataLogging" src/main/java` returns nothing,
so REVLib SPARK `.revlog` auto-logging is **not enabled in the code either** — the March
revlogs came from a configuration that is not the one that will run this week. Without this
change Adam comes home with wrist *position* and flywheel *RPM* and nothing else.

The fix is five `Logger.recordOutput` lines, identical in pattern to
`Climber/OutputCurrentAmps` which already works:

```java
Logger.recordOutput("IntakeSubsystem/WristCurrentAmps",   wristMotor.getOutputCurrent());
Logger.recordOutput("IntakeSubsystem/RollerCurrentAmps",  rollerMotor.getOutputCurrent());
Logger.recordOutput("IndexSubsystem/CurrentAmps",         indexMotor.getOutputCurrent());   // CAN 35
Logger.recordOutput("Shooter/LeaderCurrentAmps",          leaderMotor.getOutputCurrent());
Logger.recordOutput("Shooter/FollowerCurrentAmps",        followerMotor.getOutputCurrent());
```

Separately, confirm whether REVLib writes `.revlog` to `/U` during the session — and add
`.revlog` to the §11 copy list either way, because it was missing from it.

### 0.2c IMU acceleration — **mandatory, not "if it is cheap"**

`Pigeon2.getAccelerationX/Y` at 50 Hz or better. `PigeonGyro/acceleration` is logged
**once** in both files, so there is no independent acceleration channel — every deceleration
figure currently comes from differentiating odometry, which is why the existing data
contains impossible values (−26.6 m/s² smoothed, −35.08 m/s² per-event mean, against an
11.8 m/s² grip ceiling).

The previous version of this document filed this under "also worth adding if it is cheap"
while simultaneously stating that **M1's braking half cannot be separated from odometry
glitching without it** — and M1 is the maneuver that survives every cut-short tier. Those
two positions are not compatible. It is mandatory. Gate G-3c blocks on it.

If it genuinely cannot be made to work, say so in §12 and **delete the deceleration limit
and brake/coast behaviour from M1's identifies list**, rather than leaving them implied.
`max_decel = 8.1` and `max_alpha_decel = 26.4` in `pwrdrive/config/models.py:202-203` are
commented "measured p95" and are p95s of a contaminated distribution; without this channel
they stay unidentified and `docs/policy_interface.md` §2.5 must keep saying so.

### 0.2d Log the pose-feed health channels, and the commanded twist

Four one-line additions, zero robot time, each of which removes an entire reconstruction
step from the offline analysis:

- `Global/Position/IsValid` has **exactly one record** in both logs — the same dead-channel
  signature that condemned `PowerDistribution/TotalCurrent`. Log it on change *and* at
  50 Hz, plus `getPositionCovariance()` trace and `getLastUpdateTimeMs()`. Three dims of
  `docs/policy_interface.md` §1.1 (`ego_pose_quality`) depend on these and are currently
  graded Tier A on no evidence.
- `Logger.recordOutput("SwerveSubsystem/commandedSpeeds", velocity)` in
  `SwerveSubsystem.drive`. Today every fit's input is reconstructed from
  `Wheels/*/requestedMps` + `requestedAngle`, which is exactly the ambiguity that produced
  the contradictory sign-agreement figures (0.652 vs 0.192) that M0 exists to resolve.

### 0.3 The yaw command scale is wrong by 2.42×, and the sign is unverified — decide before driving

**Closed at the desk this session.** `SwerveDrive.drive0` computes the per-wheel rotation
contribution as

```java
Vec2 rotationVector = wheel.getNormal().scaleToModulo(omegaRadPerSec);
```

`Wheel.normal` is `new Vec2(position.getY(), -position.getX())` — magnitude equal to the
module radius **r = 0.41309 m**, not unity. `Vec2.scaleToModulo(m)` rescales a vector to
magnitude `m`. So the rotation term is given magnitude **ω numerically, in m/s**, and the
radius is discarded. The physically correct scale is `ω · r`.

Consequences:

- True chassis yaw = ω_cmd / r = **2.421 × ω_cmd**.
- `SwerveConstants.kRobotMaxTurnSpeed = π rad/s` therefore delivers **π / 0.41309 =
  7.605 rad/s (436 °/s)**. This matches the reconstructed command ceiling of 7.605 rad/s
  found in *both* logs exactly, and is consistent with the measured 8.87 rad/s peak.
- There is **no `desaturateWheelSpeeds` anywhere in the repo**, so at large ω the module
  speed demand simply exceeds what the module can do and the realised motion is distorted
  rather than scaled down. A policy commanding aggressive trajectories lives here.

**A sim that implements the documented π rad/s cap will be 2.42× too slow in yaw and the
policy's action space will be miscalibrated.**

**Unverified: the sign.** `(y, −x)` is a −90° rotation of the position vector; the WPILib
CCW-positive convention requires `(−y, +x)`. Taken literally, a positive commanded ω
produces *clockwise* chassis rotation. Something upstream is presumably compensating (the
drivers would have noticed otherwise), but I could not confirm it from the logs: sign
agreement between the joystick rotation axis and FK chassis ω is **0.652** in
`16-55-54` and **0.192** in `17-17-19` — contradictory, and the second log's rotation is
dominated by auto-aim rather than the stick. **Maneuver M0 settles this in 60 seconds and
must be run first.**

Decide before the session which way you are going to fix it, because it changes the
maneuver targets: either (a) leave the robot as-is and set the sim's yaw cap to
7.605 rad/s, or (b) correct the vendor call to `scaleToModulo(ω * r)` and re-cap. **Do not
change it on the day of the session** — a mid-session convention change invalidates every
take either side of it.

### 0.4 Convert the remaining revlogs — **by cohort, never pooled**

35 of 843 `REV_*.revlog` files are converted. The other 808 cost zero robot time. But they
are **not one dataset**, and bulk-converting them into a single pool would silently mix a
different robot and three different intake configurations into the distributions the intake
model is built from.

```sh
ls Logs/REV_*.revlog | sed 's/.*REV_\([0-9]\{6\}\).*/\1/' | sort | uniq -c
```

| cohort | files | what it is | usable for the 2026 intake model? |
|---|---|---|---|
| `202412` | 38 | **previous season, previous robot** | **No. Exclude outright.** |
| `202602` | 239 | Feb 20–22 practice | Only with the MIDDLE setpoint and roller duty of that date attached |
| `202603` | 559 | Mar 8–15 (San Francisco, MIDDLE 0.17→0.15) and Mar 18–29 (Central Valley, MIDDLE 0.10) | Yes, tagged. The 35 already extracted are the Mar 27–29 subset |
| `202604` | 7 | Apr 16–23 | **Extract these first.** Smallest, most current, and the only cohort that tests whether anything drifted between March and the August code |

Tag every converted log with its **MIDDLE setpoint** and **roller duty** era from the code
history already reconstructed in `docs/intake_dynamics.md` (roller duty went 0.7 → 0.2 in
March → 0.15 in the current code), and condition every pooled statistic — transit times,
capture rate, hold current — on that tag. §1.3b of `docs/intake_damage_and_trench.md` is a
worked example of why: `T_down` is a *function* of the MIDDLE setpoint, and pooling across
eras would have hidden that.

What the conversion buys, once tagged: `omega_down_cap = 0.845 rot/s` currently rests on a
single trace (`REV_20260328_231856`, t = 46.73 s) and is the weakest number in the intake
model.

### 0.5 The consolidated question list for Adam

Six questions, all on the critical path, all cheaper to answer than to measure. **Send them
before the session, not at it.** The canonical copy is
`docs/intake_damage_and_trench.md` §8.1; it is reproduced here so the operator has one
sheet. Three are now answered — verbally, by Adam, on 2026-08-09; there is no telemetry
behind any of the three, so anything built on them is provisional and must say so.

1. **At what impact speed does the intake actually break?** (`v_ref` in the damage model.)
   Everything about the impact penalty is currently a guess anchored on
   `capture_v_good = 1.1 m/s`. **Partially answered:** not a speed, but a rate — the intake
   is destroyed **about once per competition**, they carry one spare, and it is hard to
   rebuild in the pit. Calibrate the damage model to that rate rather than to a threshold.
2. **Does the robot cross BUMPs with the intake at BOTTOM?** — **ANSWERED: no.** They cross
   at MIDDLE or TOP. BOTTOM probably damages the intake, specifically on the landing impact,
   because the robot "kinda jumps" coming off the crest. Consistent with the geometry that
   prompted the question (crest 0.165 m; intake underside z = −0.020 m).
3. **At BOTTOM, does the intake touch the carpet, and is it safe to brake hard from 5 m/s
   with it down?** The CAD envelope bottoms at z = −0.020 m, i.e. 20 mm *below* the carpet
   plane, and reaches 177 mm past the bumper. Under forward load transfer during 25 hard
   stops from up to 5.1 m/s, a ground-contacting intake is being ploughed, not protected.
   **M1 and M4c default to MIDDLE until Adam confirms BOTTOM is ground-safe.**
4. **Which motor is on SPARK CAN 34 (the wrist), NEO 550 or NEO?**
5. **Is the 80:1 wrist stage back-drivable at all?**
6. **Does the practice site have a physical trench structure?** — **ANSWERED: no, and no
   bump either.** M7 is cancelled at the practice site and moves to §13, a separate
   community-field session. See §1.1.

Plus one logistics item that is not a question for Adam but must be written down before the
session: **how many balls are available, and is there a hopper to reload from.** M4c and
M5b both need a known count.

### 0.6 Prepare the ball counting — a person first, video second

`isShooting` is a per-loop feed flag, not a per-ball event, and there is **no roller
encoder, no index encoder and no ball sensor anywhere on the robot**. Three independent
attempts to find a per-ball current signature came back negative. Ball counts and capture
success are therefore only recoverable from **video**.

**The primary instrument is a person, not the camera.** After each M4c pass, someone walks
the line and counts the balls still on the floor; `captures = laid − remaining`, and jams
are observed directly. Ten seconds, robust to total video failure, and it does not depend
on a single fixed camera resolving a ball entering a moving intake mouth across a 14–18 m
line at up to 3 m/s. Two of the three parameters this whole session exists to calibrate
(`capture_v_good`, `jam_intake_rate`) hang on this count; it must not have a single point
of failure.

Video is the **backup and the timeline**, and it is still worth setting up. The dashboard
Record app can record a field-facing webcam alongside the log, and its offset is stamped
into the log so it aligns with zero fiddling. Set that up, aim it at the robot's intake
mouth and shooter exit, and confirm the `.webm` appears. An external phone camera works too
but has to be synced by eye afterwards — budget an extra half hour of desk time if you go
that way.

**Geometry-check the framing before the session, not during it.** Record 5 s at the exact
framing you will actually use, play it back, and confirm (a) the intake mouth is legible at
the far end of the ball line, not just near the camera, and (b) **audio is recording** — the
whole plan uses called-out maneuver names as its timeline. If one camera cannot cover a
14–18 m line, shorten the line to what it can cover and add passes; a short line you can
count beats a long line you cannot.

### 0.7 A module-angle test mode (needed by M3b)

M3's part (b) — the only thing in this plan that identifies the lateral/scrub friction
coefficient — requires commanding module azimuth directly, bypassing the optimizer. The
previous version of this document referred to "a code change, §0" that did not exist
anywhere in §0, so the code would not have been written and M3 would have collapsed to part
(a) with a pre-written excuse. Concrete spec:

```java
// TestModeCommand, gated behind a boolean, never scheduled outside Test mode.
// Writes a fixed azimuth to all four modules and a fixed drive velocity, no optimizer.
public TestModeCommand(SwerveSubsystem s, double azimuthDeg, double mps)
```

It needs `WheelMoverTalonFX`'s angle setter called without the optimize step, and a
`Logger.recordOutput("TestMode/commandedAzimuthDeg", ...)` so the offline fit knows what was
asked for. Roughly 30 lines. **If it is not written by the day of the session, delete the
claim that this session pins lateral friction** and move it to §12 — do not leave M3b in the
plan as a maneuver that will silently not happen.

---

## 3. Pre-flight checklist (off the clock, robot on the cart)

Three of these are **measurements**, not checks, and they are the highest value-per-minute
items in the entire plan because they cost zero robot-enabled time and every downstream
number is multiplied by them.

- [ ] **WEIGH THE ROBOT.** Competition configuration: bumpers on, battery in, everything it
      will carry. A bathroom scale is enough; four scales under the four corners is better
      because it also gives the CoG in plan view. Write it in `notes.md`.
      **`RobotParams.mass = 57.0` (`pwrdrive/config/models.py:130`) has never been
      measured.** From current plus odometry acceleration you get `a = kT·I·G/(r·m)`, which
      identifies only the *ratio* `kT/m` — so without a mass, M1 identifies a ratio and
      every force, traction, push-force and impact threshold in this project stays scaled by
      a guess. Sixty seconds converts M1 from `kT/m` to `kT`.
- [ ] **CALIBRATE THE ROLLING RADIUS.** Tape a 10.00 m mark on the floor. Push or drive the
      robot slowly and straight along it, then compare the change in
      `Wheels/*/currentDistance` against 10.00 m. The nominal 0.089 m
      (`SwerveConstantsTalonFX.java:17`) is an unloaded CAD diameter; a compressed tread on
      carpet is typically 2–4% smaller, which is a 2–4% multiplicative bias on every
      velocity, acceleration, top-speed and slip number the session produces, and a
      candidate explanation for the 4.9% yaw-gain excess in `docs/policy_interface.md` §3.2.
      Two minutes, no battery cost.
- [ ] **RECORD FREE SPACE ON THE USB STICK — require ≥ 4 GB.** `Robot.java:44` calls
      `Logger.addDataReceiver(new WPILOGWriter())` with no path, so it falls back off `/U`
      silently if the stick is missing or full, and the new telemetry roughly **triples** log
      growth (8 modules × ~10 channels at 50 Hz). A stick that was fine last session may not
      be.
- [ ] Deployed build is the one with `76491bc` merged/cherry-picked **and**
      `kLogMotorTelemetry = true` (§0.1). It is not on any mainline branch. Confirm by
      commit SHA in the DriverStation console and write the SHA in `notes.md`.
- [ ] `WPILOGWriter` present and a **FAT32 USB stick** in the roboRIO. Confirm a file
      appears under `/U/logs` after a 5 s enable/disable.
- [ ] Dashboard **Record** app armed with Auto Record on, output path set, webcam attached,
      previewing, **framing geometry-checked and audio confirmed** (§0.6).
- [ ] PDH registered (§0.2) — you will verify it live in gate G-3.
- [ ] Mechanism current logging added (§0.2b) and IMU acceleration logging added (§0.2c) —
      verified live in G-3b and G-3c.
- [ ] **At least three batteries**, each individually labelled, each with a measured
      resting open-circuit voltage written on tape. You need one **≥ 12.6 V**, and you want
      to *keep* the others so that late-session runs are on genuinely depleted packs.
      Bring a voltmeter; the robot's own reading is loaded, not resting.
- [ ] Battery log sheet: `pack ID | swap wall-clock time | resting OCV before | resting OCV
      after`. This is what makes §6 regressable.
- [ ] A clear straight lane of **≥ 25 m** with ≥ 5 m of runoff at each end, and an
      **8 × 8 m** open box for the curved work. If you cannot get 25 m, say so now — M1's
      steady-state half is not achievable and the plan changes.
- [ ] Surface identified and noted (competition carpet vs. anything else). Tread condition
      photographed. Friction is the whole point of M6 and it is surface-specific.
- [ ] A **solid, immovable, bumper-height barrier** for M6. A wall with a stud behind it,
      not a folding table.
- [ ] Intake at **MIDDLE** whenever the robot moves during the session, except where a
      maneuver explicitly says otherwise. BOTTOM only after Adam has answered §0.5 q3.
      See §8.
- [ ] A person assigned to the **ball count** for M4c and M5b (§0.6). Not the driver.
- [ ] Spotter with a hand on the disable, standing at the far end of the lane for M1.
- [ ] Known ball count loaded, written down.
- [ ] Phone stopwatch running and a notes surface open. Call out every maneuver name
      **out loud** as you start it — the webcam audio is a free timeline.

---

## 4. The two-minute gate — verify logging before you collect anything

Do this **first, every session, without exception.** It is designed so a broken logging
setup is caught while it is still fixable rather than discovered on the drive home. Enable
teleop, drive a slow 3 m forward, a slow in-place spin, one intake deploy/retract cycle,
one 2 s shooter spin-up. Disable. Total elapsed: about 45 s. Then check, live in
AdvantageScope connected to the robot, or by pulling that first short log:

| Gate | Channel | Pass | If it fails |
|---|---|---|---|
| **G-1** | `Wheels/7/driveStatorAmps` (and 9, 11, 13) | Non-zero and *changing* during the 3 m drive | Flag is off or the build is stale. **Stop. Redeploy.** Everything below depends on this |
| **G-2** | `Wheels/7/driveVoltsTimestamp` vs `driveAmpsTimestamp` | Both advancing; difference stable and < 0.05 s | Signals not refreshing. Redeploy; if it persists, drop to drive-only |
| **G-3** | `PowerDistribution/TotalCurrent` | More than one record, non-zero under load | §0.2 not applied or wrong CAN id / module type. **Not fatal, but §6 degrades** — see the fallback below, and decide which one you are relying on *now*, not afterwards |
| **G-3b** | `IntakeSubsystem/WristCurrentAmps`, `RollerCurrentAmps`, `IndexSubsystem/CurrentAmps`, `Shooter/{Leader,Follower}CurrentAmps` | All five have > 1 record **and go non-zero** during the gate's intake cycle and shooter spin-up | §0.2b not applied. **Not fatal for the drivetrain half, fatal for M4b and M5a's good-take tests** — if it fails, run M4/M5 anyway but strike every amps-based criterion and record that you did |
| **G-3c** | `PigeonGyro/acceleration` (or the new `AccelX`/`AccelY`) | **Thousands** of records, and a clear negative excursion during the 3 m drive's stop | §0.2c not applied. **Stop and fix if at all possible.** If it cannot be fixed, note it in `notes.md` and delete the deceleration claims from M1 |
| **G-4** | `SystemStats/CANBus/Utilization` | **p50 < 0.85 and no sustained excursion to 1.00** | Bus overloaded by the new frames. Drop `kMotorTelemetryHz` to 20, redeploy, re-run the gate. See §0.1. **The gate's slow 3 m drive loads the bus far less than M2 or M6 — see the mid-session checkpoints below** |
| **G-5** | `SystemStats/CANBus/OffCount`, `ReceiveErrorCount`, `TransmitErrorCount` | All still **0** and still single-record | Frames are being lost and every timestamp becomes untrustworthy. Recovery ladder, in order: (1) drop `kMotorTelemetryHz` to 20 and re-gate; (2) cut the four turn motors, drive current only; (3) turn `kLogMotorTelemetry` off and run the session as a kinematics-only session, which is still worth doing. **Stop** only if errors persist at step 3 |
| **G-6** | `IntakeSubsystem/WristPosition` | Sweeps through the three plateaus ≈ 0.005 / 0.100 / 0.3385, **and the three values are written down in `notes.md`** | Wrist encoder or zeroOffset changed. Note the new values; do not proceed with M4 until you know the mapping. Writing them down is the requirement — eyeballing them is what let MIDDLE move twice this season unnoticed |
| **G-7** | `Shooter/VelocityRPM`, `Turret/PositionRot` | Both live and changing | Mechanism logging regressed |
| **G-8** | `Odometry/Velocity` and `SwerveSubsystem/swerve/velocity` | Both present and agreeing in sign | Pose source broken |
| **G-9** | Recorder sidecar `<id>.json` | `hadConnectionLoss: false`; `.webm` exists and is non-trivial in size; **playback shows a legible intake mouth and audio is present** | Dashboard capture is not usable. Not fatal for ball counts — §0.6's human counter is the primary — but the timeline gets harder |
| **G-10** | `Global/Position/IsValid`, covariance trace, `ageMs` | All three have > 1 record and **change** | §0.2d not applied. Not fatal for this session, but `docs/policy_interface.md` §1.1's `ego_pose_quality` stays Tier B until it passes |
| **G-11** | `PigeonGyro/Rotation/rotation2d` | Robot **stationary and enabled for 30 s**, total drift < ~0.5° | The drive is `FIELD_RELATIVE` (`SwerveMoveTeleop.java:89`), so every commanded direction and all pose-derived analysis depends on the gyro. Runs concurrently with everything else in the gate and costs nothing |

**G-3's fallback, stated in advance.** If G-3 fails, §6's battery ladder is *not* regressable
from `SystemStats/BatteryCurrent` — that is the roboRIO's own input current, not pack
current, despite its 10 779 records. The fallback is: once §0.1 lands, approximate pack
current as `Σ driveSupplyAmps + Σ turnSupplyAmps + a constant housekeeping term`, which is
enough to coulomb-count *within* a slot. That is weaker than a PDH reading but it keeps §6
regressable. Decide before the session which of the two you are relying on.

**Mid-session checkpoints (not part of the 45 s gate).** Two, each ~15 s:

- **After M2 and after M4:** confirm the current log file is still growing (DS console, or
  re-list `/U/logs` and compare sizes). A full stick fails silently.
- **During M2's ramp sweeps and during M6:** watch `CANBus/Utilization` **live**. The
  universal "discard if ≥ 0.95 for > 0.5 s" is an *offline* criterion, so without this the
  highest-value maneuvers get discovered as garbage at home. Existing p90 is already 0.780
  with max 1.000 before the new frames.

Run the gate again after **every code change and every battery swap**. It costs 45 s.

Fast offline version of the gate, on the pulled file:

```sh
uv run python scripts/logs/probe.py <gatefile.wpilog> --list | grep -E "Wheels/7/(drive|turn)|PowerDistribution/TotalCurrent|CANBus"
```

Every `Wheels/*/drive{AppliedVolts,StatorAmps,SupplyAmps}` channel should show a record
count in the thousands, not `1`.

---

## 5. Reading the maneuver blocks

Each block gives: **what to do / reps / what it identifies / good-take test (in the moment)
/ unusable if**. The "good-take test" is something the driver or spotter can check
immediately, before moving on; if it fails, redo the rep on the spot. The "unusable if"
criteria are the ones that get applied offline, and they are the reason for the rep counts
— assume ~30% attrition on the fast maneuvers.

Universal "unusable if", applied to every take:

- `SystemStats/BrownedOut` is `true` anywhere inside the take → **discard for any
  motor-model fit.** (Keep it and tag it; brownout episodes are their own dataset.)
- `SystemStats/CANBus/Utilization` sustained ≥ 0.95 for > 0.5 s inside the take → discard.
- Recorder sidecar `hadConnectionLoss: true` → discard the NT-side copy; use the RIO copy.
- The take runs into another maneuver without the robot coming to rest between → discard
  both. A clean 4 s of one thing beats 30 s of mixed motion.

---

## 6. Battery discipline — treat state of charge as a variable, not hygiene

Existing acceleration estimates are irrecoverably confounded with pack sag: 96.1% and
99.7% of samples sit below 12.0 V, the resting voltage during the enabled+moving window is
10.19–11.46 V, and `corr(V_at_launch, launch accel)` is **−0.319** (n = 25) and **−0.137**
(n = 20) — the wrong sign for physics, i.e. the confound cannot be separated inside that
data. The fix is not to eliminate sag; it is to **span** it.

**Part of this is already free, from data on disk.** Regressing per-SPARK bus voltage
against summed mechanism current over the 35 extracted March competition logs
(`Logs/extracted/*/{turret,shooter_leader,shooter_follower,intake_roller,intake_wrist,index,climber}.parquet`,
resampled to a common 20 Hz grid, n = 235 563) gives an internal resistance of
**12.5 mΩ** and an open-circuit intercept of **12.57 V**, with bus voltage seen down to
**6.71 V** and summed mechanism current up to 327 A. It is confounded — the drivetrain is
TalonFX and contributes nothing to that sum — but it constrains OCV and the sag envelope on
genuinely depleted *competition* packs, which is exactly what §6 said the August data could
not give. **Run that regression properly (per-log, conditioned on enabled-and-moving)
before the session** and use it to *shorten* the ladder.

**The rule: run the M1 launch set at the start of every battery and again immediately
before every swap.** Both repetitions use the **same speed cap** — see below.

| Slot | Pack | Target resting OCV | What runs |
|---|---|---|---|
| A | Pack 1 | **≥ 12.6 V** | Gate, M0, M0b, M1 (fresh, cap 5.5), M2 |
| B | Pack 1 (drained) | ~11.8 V | M1 (cap 5.5), M3, M4, M7 if applicable |
| C | Pack 2 | ≥ 12.6 V | M1 (cap 5.5), M5, M8 |
| D | Pack 3 (or Pack 1 re-drained), deliberately depleted | ≤ 11.5 V resting | **M1 (cap 5.5), M9, then M6 absolutely last** |
| — | any healthy pack, once | — | the **two production-cap (3.5) M1 sets**, back-to-back, off the ladder |

Four slots, not five. The two intermediate SoC points the previous version bought with a
fifth pack and two extra swaps are largely constrained by the March regression above, and
each swap costs ~4 min of wall clock plus a mandatory gate re-run. Spend the recovered time
on M2, which has literally zero samples in its regime.

**Every ladder repetition of M1 runs at `kRobotMaxSpeed = 5.5`.** This was previously
unstated and the ladder was not apples-to-apples: at the 3.5 cap the velocity loop saturates
the cap long before the motor limit, so the accel-vs-`v` droop above 3.5 m/s and the voltage
dependence of top speed — the entire point of the ladder — are invisible. It matters
concretely: `kDriveV = 0.6` V per wheel-rps (`SwerveConstantsTalonFX.java:116`) means the
feedforward alone asks for ~11.8 V at 5.5 m/s, so achievable top speed is a direct function
of pack voltage. The two production-cap sets are a **separate, non-ladder pair** run
back-to-back on one pack.

**Make the cap a NetworkTables-tunable if you possibly can.** A recompile-and-redeploy for
the cap change costs a redeploy plus a gate re-run, twice.

**M1 must be driven on-axis.** `fromPercentToVelocity` clamps `vx` and `vy` **independently**
(`SwerveSubsystem.java:266-269`), so a diagonal stick commands `cap × √2` and the cap is
meaningless. Drive the lane, not across it.

**M7 moved to a healthy pack (slot B).** The previous version put trench transits — the
highest-consequence maneuver in the plan — on a deliberately drained pack. A brownout
mid-transit with the wrist in motion parks it near `u = 0.282`, which is the worst fouling
pose in the entire sweep at −49 mm. M7 is slow and low-current and gains nothing from a
depleted pack.

Record `resting OCV` with a voltmeter after the pack has sat off-load for ≥ 60 s. The
robot's loaded reading is not the same quantity and will not regress.

Do **not** swap batteries in the middle of a maneuver set. Do not run M6 (wall pushes) on
a pack you intend to use again in the session — it will heat the drive motors and sag the
pack, and everything after it inherits both.

Brownouts are data, not only a failure. If the robot browns out, note the maneuver and
keep going; that pairing of pack state, current draw and brownout is exactly what the sim
needs to reproduce the 39 brownout events in `17-17-19`.

---

## 7. Maneuvers, in priority order

### 7.0 What each maneuver actually closes

Earlier drafts referred to gaps as `G1`…`G10` and asserted that the 30-minute tier "closes
all ten drivetrain gaps". **Those labels were never defined anywhere** —
`grep -rn "\bG[0-9]\b" docs/ scripts/` finds no definition, and the only other hit is
`docs/policy_interface.md:100` using "G1" to mean something entirely different. The coverage
claim was therefore unfalsifiable, which is precisely the failure mode this protocol exists
to prevent. The G-numbers are **withdrawn**; parameters are named instead.

| # | Parameter / regime | State today | Closed by |
|---|---|---|---|
| D1 | Command convention: yaw sign, yaw scale, translation axes | Sign contradictory between logs (0.652 vs 0.192); scale derived, not measured in place | **M0** |
| D2 | Motor model: `kT`, resistance, real stator/supply limits | Zero current in any log. Code says 70 A / 30 A, both annotated `// TEMP`, never measured | **M1** + §0.1 + the pre-flight weigh |
| D3 | Accel-vs-speed droop `a = 7.34 − 1.36·v` above 3 m/s | Pure extrapolation; 0 of 45 launches reached 3.5 m/s | **M1** at cap 5.5 |
| D4 | Deceleration limit, brake/coast behaviour | Contaminated: −26.6 to −35 m/s² against an 11.8 ceiling | **M1** — **only if §0.2c lands.** Otherwise stays open |
| D5 | Combined translation + rotation | **Empty.** 0 samples with \|v\| > 2 and \|ω\| > 1.5 across 39 657 command samples | **M2** |
| D6 | Yaw moment of inertia and rotational damping | Never identified. No maneuver in the previous plan targeted it | **M0b** (new) |
| D7 | Lateral / scrub friction coefficient | Longest sustained sideways run 0.72 s; total 13.1 s | **M3b** — **only if §0.7 lands.** Otherwise stays open |
| D8 | Stall push force and current-limit behaviour under saturation | Longest "commanded high, chassis stopped" run is 0.18 s | **M6** |
| D9 | Traction ceiling μ | Inferred at 1.2, never observed at stall | **Not closed.** M6 returns a one-sided bound only — see M6 |
| D10 | Battery sag ↔ available torque | `corr(V, accel)` is −0.319 / −0.137, the wrong sign for physics | **M1 across the ladder** (§6) + the March regression |
| D11 | Effective rolling wheel radius | Nominal CAD 0.089 m, unloaded | **Pre-flight**, §3 |
| D12 | Robot mass and CoG | Unmeasured guess, 57.0 kg | **Pre-flight**, §3 |

D9 and D4 are the two that a completed session can still leave open, and both are called out
where they occur rather than being quietly absorbed into a coverage claim.

### M0 — Convention audit *(60 s, do first, closes §0.3 / D1)*

**Preconditions — write all three into `notes.md` before the first command.** The
translation half of this maneuver cannot be interpreted without them:

1. **The alliance colour as set on the DriverStation.** `SwerveMoveTeleop.execute()` applies
   `double multi = (BotConstants.alliance == Alliance.Red ? -1 : 1)` to **both** stick axes
   (`SwerveMoveTeleop.java:60`).
2. **The gyro zero.** Zero the gyro with the robot's nose pointed at a **named physical
   landmark** — "nose at the blue driver station", not "nose forward".
3. **The landmark, written down.** The drive is `FIELD_RELATIVE`
   (`SwerveMoveTeleop.java:89`), so "+X only" produces a field-frame velocity whose
   direction depends on (1) and (2) and on nothing you can recover afterwards.

Better, if a Test-mode binding exists: run the **translation half in `ROBOT_RELATIVE`** and
skip all three.

**What.** Robot on the floor with clear space, wheels visible. Four discrete commands,
each held ~2 s with a full stop between: (1) push the stick to command **+ω only**; call
out "plus omega" as you do it; (2) **−ω only**; (3) **+X only** (nominal forward); (4)
**+Y only** (nominal left). Then one gentle, deliberate in-place spin held at roughly
half-stick for 3 s.

**Reps.** 1 set. Do it twice if anyone disagrees about what they saw.

**Identifies.** D1: the sign of chassis ω against the commanded ω; the sign and axis of the
translation commands; and — from the held spin — the realised ω against the commanded ω,
which measures the 2.421× scale factor directly rather than inferring it.

**Good-take test.** Someone watching the robot writes down, in words, which way it
physically turned for "plus omega". That sentence, in the notes, is the deliverable. Then in
AdvantageScope check that `Odometry/Velocity`'s ω component has the sign you expect for that
physical direction.

For the **scale** check, do **not** use stick fraction as a proxy: `LocalMath.deadband(raw,
kRotDeadband, kRotMinValue)` rescales near zero, so "half stick ⇒ 3.8 rad/s" is not a valid
test. Instead reconstruct the commanded ω from `Wheels/*/requestedMps` and `requestedAngle`
and take the ratio against measured chassis ω. If §0.2d landed, this collapses to a
two-signal ratio against `SwerveSubsystem/commandedSpeeds` and is trivial.

**Unusable if.** Nobody wrote down the physical direction, or the alliance colour and gyro
landmark were not recorded. There is no way to recover any of it afterwards, and that is the
whole point of the maneuver.

---

### M0b — Yaw inertia snap *(60 s, immediately after M0; closes D6)*

**What.** In the open box, from rest, translation stick at **zero** throughout: snap the
rotation stick to full, hold 1.5 s, snap to zero and let the chassis **coast** to a stop
without braking. 5 reps each direction.

**Reps.** 10 total (5 CW, 5 CCW).

**Identifies.** D6 — yaw moment of inertia and rotational damping, neither of which any
maneuver in the previous plan targeted, and neither of which §12 acknowledged as missing.
The onset transient gives MOI given the now-measured mass (§3) and the module forces from
§0.1's current logging; the coast tail gives rotational damping. `RobotParams.moi = 4.0` is
currently "box-consistent with 57 kg × 0.5842 m frame", i.e. derived from a guessed mass.

Yaw MOI is a first-class sim parameter for a policy whose action space is short-horizon
trajectories: it sets how much of a commanded ω change is actually achievable inside the
0.60 s plan horizon.

**Why not M0 or M2.** M0's ±ω steps are one set at unspecified amplitude and exist to settle
a sign. M2's rotation ramp is deliberately slow (0 → full over ~5 s), which is precisely the
wrong excitation for an inertia fit — it never produces a clean step.

**Good-take test.** The chassis actually coasts: `Odometry/Velocity`'s ω decays smoothly
over ≥ 0.5 s after the stick returns to zero. If it stops dead, the drive is braking and the
damping half of the take is worthless — check the neutral mode.

**Unusable if.** Translation was non-zero (this is a pure-rotation excitation). The stick
transition took more than ~2 control ticks — it must be a snap, not a ramp.

---

### M1 — Straight-line launch and hard stop *(≈ 90 s per set; one set per battery slot, 4 ladder sets + 2 production-cap sets)*

**What.** From a full stop, snap the stick to full forward, hold until the speed stops
increasing (or until you run out of lane), then command a hard stop. Roll to rest, pause
2 s, repeat in the opposite direction down the lane. **On-axis only** — a diagonal stick
commands `cap × √2` (§6).

**Intake position: MIDDLE**, not BOTTOM, until Adam answers §0.5 q3. The previous version
specified BOTTOM as "lowest, most protected against a nose-down decel", which is backwards:
at BOTTOM the CAD envelope bottoms at z = −0.020 m — 20 mm *below* the carpet plane — and
reaches 177 mm past the bumper, so under forward load transfer during 25 hard stops from up
to 5.1 m/s a ground-contacting intake is being ploughed into the carpet. The
current-budget argument for BOTTOM (avoiding the ~10 A MIDDLE hold) is weak — a constant
hold current is trivially removable from any fit.

**Cap.** Every set that is part of the **battery ladder** runs at `kRobotMaxSpeed = 5.5 m/s`
(module free speed 5.66 m/s) — the *same* cap at every SoC, or the ladder is not
apples-to-apples (§6). The **two production-cap (3.5) sets are separate and off the ladder**,
run back-to-back on one healthy pack. You need both: the raised cap is the only way to see
the top of the envelope; the production cap is what the policy will run against.

**Reps.** **5 launches + 5 stops per set**, alternating directions. One set per ladder slot
(4) plus the two production-cap sets ⇒ ~30 launches. This is the single set size; §6's
"launch triplet" phrasing in earlier drafts contradicted it and is withdrawn. Existing data
has **45** launches from rest of which **0** reached 3.5 m/s and 0.70 s total above 4.0 m/s,
so almost any clean run here is new information.

**Identifies.** D2, D3, D10, and — **conditionally** — D4. Specifically: the accel-vs-speed
droop `a = 7.34 − 1.36·|v|` and its zero crossing (currently pure extrapolation from 1.2 s
of data above 3 m/s); the drive torque–speed curve and the real stator/supply limit (code
says stator 70 A / supply 30 A, both annotated `// TEMP`, neither ever measured); module
velocity-loop saturation; and, across the ladder, the voltage dependence of all of the above.

**The deceleration limit and brake/coast behaviour (D4) are identified only if §0.2c's IMU
acceleration channel is live.** Without it, braking cannot be separated from odometry
glitching — that is this document's own argument in §0.2c — and the claim must be struck
rather than left implied.

**And note what M1 does *not* identify without the pre-flight weigh.** Current plus odometry
acceleration gives `a = kT·I·G/(r·m)`, which pins the *ratio* `kT/m`, not `kT`. The 60-second
scale measurement in §3 is what turns this maneuver's output into a force.

**Good-take test.** Watch `Odometry/Velocity` magnitude flatten before the run ends — if
it is still climbing when you brake, the lane is too short and the run does not constrain
top speed. Watch `Wheels/*/driveStatorAmps` plateau during the launch: a flat top is the
current limit doing its job and is exactly the observation you came for.

**Unusable if.**
- The robot is not at rest at t₀ (|v| > 0.15 m/s) → useless for the acceleration fit.
- Speed had not flattened before braking → keep for accel, discard for top speed.
- Brownout inside the take → discard for motor fits.
- `|requested − current|` module speed exceeds 1.5 m/s for > 0.3 s → wheel slip; keep and
  **tag it**, do not silently fit through it. (This occurs in 1.15–1.57% of module samples
  in existing data and is the main contaminant of the braking numbers.)

**Safety.** The raised cap is untested code. Spotter at the far end, hand on disable,
intake at MIDDLE, first run at half stick before you commit to full.

---

### M2 — Combined translation + rotation *(≈ 3 min)*

**What.** Two parts, in two different spaces.

**(a) Circles, in the 8 × 8 m box. Specify the RADIUS, not the speed.** Cone off a
**1.5 m radius** circle and drive it as fast as the robot will hold it — that is
`v ≈ 3.5 m/s`, `ω = v/r ≈ 2.3 rad/s`, lateral acceleration 8 m/s², comfortably inside the
11.8 m/s² grip ceiling. Then a **2.5 m radius** circle at the same "as fast as it holds"
instruction (`v ≈ 4.0`, `ω ≈ 1.6`). ~20 s each, both directions.

**The rotation stick must be commanded throughout, and the robot's nose must sweep the full
360°.** `SwerveMoveTeleop` drives `DriveType.FIELD_RELATIVE` (`SwerveMoveTeleop.java:89`),
so a circle driven on the translation stick alone has **ω ≡ 0** and reproduces exactly the
empty region this maneuver exists to fill. Previous drafts specified circles by *speed*
(2, 3, 4 m/s), which in an 8 × 8 m box caps out at r ≈ 3 m and `ω = 4/3 = 1.33 rad/s` — below
the 1.5 rad/s threshold at every one of the three speeds. All three specified circles landed
in the region they were meant to escape.

**(b) The "spin while translating" ramp sweeps go in the 25 m lane, not the box.** Hold a
steady forward translation and ramp the rotation stick from zero to full and back over ~5 s,
three times. At 3 m/s a 5 s sweep is 15 m of travel, which does not fit an 8 m box.

**Reps.** 2 circles × 2 radii × 2 directions (~80 s), plus 3 ramp sweeps in the lane.

**Identifies.** D5, which is currently **empty**: across 24 477 + 15 180 reconstructed
command samples there are **zero** with |v| > 2 m/s *and* |ω| > 1.5 rad/s. Measured side:
zero samples with |ω| > 2.0 rad/s at v > 1.5 m/s in either log. This maneuver identifies
yaw–translation cross-coupling, rotational inertia under load, and the distortion caused by
the missing `desaturateWheelSpeeds` when combined demand exceeds module capability. **It is
the single highest information-per-second maneuver available**, because it is the regime a
short-horizon trajectory policy will spend most of its time in and the sim is currently
completely unconstrained there.

It is also the maneuver that constrains `docs/policy_interface.md` §2.5's coupled
feasibility projection: a module's tangential demand from yaw is `α·L`, and at the p95
`max_alpha = 13.8` that is 5.70 m/s² **on top of** translational acceleration. The combined
per-module demand is what M2 measures and what the projection must not exceed.

**Good-take test.** During the ramp sweep, watch that both |v| and |ω| are simultaneously
large — the failure mode is a driver who unconsciously backs off translation while
rotating, which reproduces exactly the empty region you are trying to fill. Call the
numbers out from the dashboard: you want to see v > 2 m/s and |ω| > 2 rad/s *at the same
instant*, repeatedly.

**Unusable if.** The take never gets both above threshold together — that is a redo, not a
salvage. Also discard if the robot leaves the box and the driver has to make a correction
that dominates the take.

---

### M3 — Scrub and module reversal *(≈ 2 min)*

**What.** Two parts. (a) At ~3 m/s in a straight line, command a full 180° reversal of
travel direction so the module optimizer takes the modules through a large azimuth error
under load; 10 reps. (b) 20 s of driving with the modules deliberately held off-axis, using
the **module-angle test mode specified in §0.7**.

**Part (b)'s dependency is real and it is on the critical path.** If §0.7 is not written by
the day of the session, part (b) does not happen, **the lateral/scrub friction coefficient
(D7) stays unpinned**, and that must be recorded in §12 as an open unknown rather than
absorbed as "did (a) only".

**Reps.** 10 reversals; one 20 s off-axis take if §0.7 landed.

**Identifies.** D7 (part b) and the azimuth-error force law (part a). The `cos(azimuth
error)` scaling (measured 0.999 at 0–5°, 0.707 at 30–60°, 0.259 at 60–90°) is identified
only across fast re-points — total sustained sideways drag in existing data is
**10.48 s + 2.66 s**, longest single run **0.72 s**. There is no held-sideways data at all.
With stator current now logged, part (b) measures the lateral coefficient directly.

**Good-take test.** `Wheels/*/rawCurrentAngle` should show a large, clean excursion; drive
stator current should spike during the reversal. If the modules snap over with no current
spike, the reversal happened at too low a speed to load them.

**Unusable if.** Wheel speed at the reversal instant was below 2 m/s — the load is too
small to separate scrub from rolling resistance. The 350 °/s steer rate cap is essentially
never binding (p99 steer rate is 308 °/s), so a take that appears rate-limited is more
likely an encoder wrap artifact — check before discarding.

---

### M4 — Intake at chassis speed *(≈ 7 min total; the highest-value mechanism block)*

The wrist mechanism itself is thoroughly characterised statically (407 hold plateaus,
2 006 s, 138 segmented moves). What has **never** happened is the wrist moving while the
robot moves: across both logs there are 20 wrist bucket transitions, of which exactly
**one** occurred above 0.5 m/s chassis speed, and the maximum was 1.198 m/s.

> **Read this before running any of M4.** Every amps-based criterion below is conditional on
> gate **G-3b** passing. The robot as currently deployed logs **no intake wrist current, no
> roller current, no index current and no shooter current** — only `Climber/OutputCurrent`
> exists (§0.2b). The hold-current figures quoted in M4b come from the March `.revlog`
> stream, which the current code does not enable. If G-3b fails, run M4 anyway for the
> *position* data, and strike the amps criteria explicitly in `notes.md` rather than
> pretending they were checked.

#### M4a — Wrist cycling while driving *(≈ 3 min)*

**What.** Drive a straight line at a held speed and command deploy→idle→retract→idle
cycles while moving. Do it at **1, 2 and 3 m/s**, and in each case once during steady
speed, once during hard acceleration, and once during hard braking.

**Reps.** 6 full cycles per speed ⇒ 18 cycles. Both accel and decel phases.

**Identifies.** Whether the measured transit times hold under chassis acceleration, and
the inertial/aero load on the arm. This is the direct input to the trench safety margin —
if MIDDLE→TOP takes longer than 2.13 s while the robot is accelerating, the ~8.2 m commit
distance grows and the shield in `intake_damage_and_trench.md` needs re-tuning.

**Good-take test.** `IntakeSubsystem/WristPosition` reaches its plateau (0.005 / 0.100 /
0.3385) and *stays* there for ≥ 0.5 s before the next command. A command issued before the
previous move settled produces a truncated move that looks like a fast transit and is
poison for the timing fit.

**Unusable if.** Consecutive commands overlap. Chassis speed changed by more than ~0.5 m/s
during a "steady speed" rep. *(If G-3b passed: also discard a down-direction rep whose wrist
current pegged at 20–22 A for the whole move — that means it was fighting something, not
free-falling, and the gravity model does not apply. If G-3b failed, this criterion cannot be
applied at all and the rep is kept.)*

**Intake position between cycles: MIDDLE**, per §0.5 q3, for the same ground-contact reason
as M1.

**Safety.** Open floor only. **Nowhere near a trench, at any speed, in any rep of M4a.**

#### M4b — Wrist plateau re-verification *(30 s — and it is in the 10-minute tier)*

**What.** Robot stationary, disabled-then-enabled: command BOTTOM, MIDDLE, TOP, hold each
5 s.

**Reps.** 2.

**Identifies.** That the encoder zeroOffset (0.113) and the three setpoints
{0.000, 0.100, 0.338} are unchanged since March/August. MIDDLE has already moved twice this
season (0.17 → 0.15 on Mar 15 → 0.10 on Mar 28), and it is not merely a tuning knob:
`docs/intake_damage_and_trench.md` §1.3b shows the safety constant `T_down` is a **function**
of it (0.66 s at MIDDLE = 0.16 versus 0.57 s at MIDDLE = 0.11), and §7 of that document shows
trench clearance at MIDDLE ranging from 111 mm at the current setpoint down to **17 mm** at
the March one.

Thirty seconds, stationary, no lane, no battery cost, and it is insurance against the entire
existing intake model being invalidated. **That is why it is in the 10-minute tier** — it is
the cheapest high-leverage check in the plan and it must not be the thing that gets dropped
at the door.

**Good-take test.** The three plateau values are **written down in `notes.md`**, not
eyeballed. That written record is the deliverable, and it is the same requirement as gate
G-6.

*(If G-3b passed, additionally:)* hold currents land near the March values — ~0.3 A at
BOTTOM, **9–11 A** at MIDDLE, ~2.6 A at TOP. A MIDDLE hold outside 8–12 A means the arm, the
gearing or the setpoint changed. **These figures come from the March `.revlog` stream, not
from any wpilog**, and they are unobtainable this session unless §0.2b landed.

#### M4c — Ball capture sweep *(≈ 4 min)*

**What.** Lay out 8–10 balls in a line with ~2 m spacing. With the intake deployed and
rollers running, drive the line at a **held** approach speed and count how many are
captured and how many are missed or jammed. Repeat at approximately 0.5, 1.0, 1.5, 2.0
and 3.0 m/s. Also do one pass approaching a ball resting against a wall, at ~1 m/s, to
capture the wall-contact-while-intaking case.

**Reps.** One pass of the line per speed, 5 speeds, plus 3 wall-adjacent balls.

**Identifies.** `capture_v_good` (currently a prior of 1.1 m/s), the capture-probability
curve versus approach speed, and `jam_intake_rate` (currently a hand-set prior of 0.08).
**This is the only way these can be calibrated.** Three independent attempts to find a
per-ball signature in roller current came back negative — no separable excursion
population, no roller/index cross-correlation peak, 18.2 A with the index feeding vs
20.8 A idle. There is no roller encoder and no ball sensor. Capture is only observable by
counting, and counting is only possible on video (§0.6).

**Counting protocol.** After **every** pass, the assigned counter (§0.6, not the driver)
walks the line and counts the balls still on the floor and calls the number out loud;
`captures = laid − remaining`. Jams are called out as they happen. Then the line is reset
and the count re-verified before the next pass. Ten seconds per pass, robust to total video
failure. Video is the backup record, not the primary instrument.

**Intake position: BOTTOM is unavoidable here** — the robot physically cannot intake with
the wrist raised (see the note below). This is the one place BOTTOM is required, so keep the
speeds and stay off any bump; if Adam's answer to §0.5 q3 is that BOTTOM contacts the
carpet, cap M4c at 2 m/s and note it.

**Good-take test.** The count was taken and written next to the timestamp, and the speed was
actually held (call it out; check `Odometry/Velocity` afterwards). A pass where the driver
slowed down for each ball is worthless — the whole variable is approach speed.

**Unusable if.** No count was taken. Ball positions were disturbed by a previous pass and
not reset. Approach speed varied by more than ~0.3 m/s across the pass. *(No video is
degraded, not fatal — that is the point of the human count.)*

**Note for the sim.** The real robot **cannot** intake with the wrist raised —
`IntakeCommand.execute()` sets wrist = BOTTOM and roller = +0.2 in the same branch, and
1 338 of 1 420 s of roller-on time has the wrist below θ = 0.02. If the sim's action space
allows deploy/idle/retract independently of the roller, it can learn a capture behaviour
the hardware cannot perform.

---

### M5 — Shooter and turret *(≈ 5 min core, +4 min for the yaw sweep)*

#### M5a — Spin-up and coast *(≈ 1 min)*

**What.** From rest, command 2400 RPM, hold 3 s, command 0 and let it coast to a stop
without braking. Repeat at 1500 and 2900 RPM.

**Reps.** 3 per setpoint ⇒ 9.

**Identifies.** Confirms the current-limited ramp (5 813 RPM/s, p10–p90 5 619–6 406), the
first-order tail (τ = 0.099 s), t95 = 0.44 s / t99 = 0.60 s, and the viscous coast decay
(0.197 /s, free-coast τ = 5.1 s). All of these are well established already — this is a
30-second regression check, and it is here because the setpoint→behaviour mapping is the
thing most likely to have drifted since March.

**Good-take test.** `Shooter/VelocityRPM` reaches the commanded setpoint and the ramp slope
lands inside 5 619–6 406 RPM/s. *(If G-3b passed, additionally: peak shooter stator current
pins near 60 A throughout the ramp — if it does not, the current limit changed and every
derived number moves. **The robot does not log shooter current today**; `ShooterSubsystem`
logs velocity, position and applied output only (`ShooterSubsystem.java:195-204`), so this
criterion is unexecutable without §0.2b.)*

**Unusable if.** Bus voltage drops below 8 V during the ramp (that is a brownout, not a
spin-up). Setpoint changed mid-take.

#### M5b — Sustained fire *(≈ 2 min)*

**What.** With a known ball count loaded, fire as fast as the operator can feed, from a
static robot at ~3 m distance. Then repeat while translating at ~2 m/s.

**Reps.** 3 bursts of ≥ 6 balls static, 2 bursts while moving.

**Identifies.** The fire-rate ceiling. The measured 2.15 balls/s (p05 gap 0.44 s over 395
gaps) is **index/feed-limited, not flywheel-limited** — dip fraction is flat against the
previous gap (0.126 at 0.3–0.5 s spacing vs 0.131 at > 3 s), so the flywheel fully recovers
even at the fastest observed cadence. The index itself is uncharacterised: the extracted
CAN 35 parquet carries only current/voltage/applied_output, **no velocity or position
column**, so the index roller's dynamics cannot be identified from logs. Counting balls
against wall-clock on video is the only route to a real fire-rate model.

**Good-take test.** Video shows balls leaving. Count them on the spot and write the count
next to the timestamp — this is the ground truth that `isShooting` cannot give you.

**Unusable if.** No video, or the ball count is unknown. `isShooting` alone produces 230
rising edges with a median gap of 0.34 s and no gap distribution that separates shots; it
will not rescue an uncounted burst.

#### M5c — Turret tracking during chassis rotation *(≈ 4 min, run only if you have the time)*

**What.** With the turret aiming at a fixed target, spin the chassis in place through a
ladder of yaw rates — **1, 2, 4, 6 and 7.2 rad/s** — holding each for ~3 s, both directions.
Then repeat while translating.

**Stick fractions, because the top of the ladder is nearly full stick.** The delivered
ceiling is `π / 0.41309 = 7.605 rad/s` at full stick (§0.3), so the rungs are **13 %, 26 %,
53 %, 79 % and 95 %**. The previous version's top rung of 8 rad/s is **unreachable in
place**. And §8 forbids sustained full-throttle spin at the raised cap in a confined space,
which is exactly the top of this ladder — so: **the top two rungs (6 and 7.2 rad/s) require a
clear radius of at least 3 m around the robot, spotter present, and the raised speed cap
restored to 3.5 first.** If you cannot get 3 m clear, stop the ladder at 4 rad/s and say so;
that still discriminates the 1.66 vs 0.97 deg/(rad/s) disagreement, which is the point.

**Reps.** 2 ladders in each direction.

**Identifies.** The one genuinely contested number in the mechanism set. Turret tracking
lag is **1.66 deg per rad/s** of chassis yaw in `16-55-54` but **0.97** in `17-17-19`, and
that disagreement propagates into the maximum chassis yaw that still permits firing:
**2.8 rad/s vs 4.7 rad/s**. Model-free, P(aim gate open) falls from 0.93 at 0–0.5 rad/s to
0.27–0.29 at 3.1–5.2 rad/s to **0.08 at 7.3–9.1 rad/s** (n = 367). At the measured chassis
peak of 8.87 rad/s the 4.584° gate is open in only 8% of loops. **Chassis yaw does not
outrun turret *rate* — it outruns turret *accuracy*.** That is a hard constraint on the
policy: it caps how aggressively the chassis may rotate while shooting, and a factor-of-two
error in it is a factor-of-two error in the achievable score.

The disagreement exists because only `16-55-54` has substantial data above 5 rad/s. A
deliberate yaw ladder resolves it in four minutes.

**Good-take test.** Watch `Turret/PositionRot` tracking error grow monotonically with the
yaw rate. Confirm the yaw feedforward is alive: `FF + 0.5 × YawRateRadPerSec` should be
exactly 0 (it is, in both existing logs, to machine precision — if it is not,
`TurretConstants.kFFCommand` changed).

**Unusable if.** The chassis yaw rate was not actually held (a swung-through transient
gives one sample per rate, not three seconds). The turret lost its target.

**Watch out.** `Turret/AppliedOutputWant` is **mislabelled in the robot code** — it logs
`getOutputCurrent()`, i.e. amps, not a duty command (`TurretSubsystem.java:150`).
`Turret/PositionDeg` is `[0, 360)`, not ±180. `Turret/Velocity` is **motor** RPM: divide by
3 and by 60 for turret rot/s.

---

### M6 — Wall push *(≈ 3 min; ALWAYS LAST, on a spendable pack)*

**What.** Drive squarely into the immovable barrier and hold throttle. Three throttle
levels — roughly 25%, 50%, 100% — held **3–4 s each**, in two directions (forward, and
one lateral/strafe).

**Reps.** 2 per throttle level per direction ⇒ 8–12 events.

**Identifies.** D8, which currently has **zero usable data**: the longest contiguous
"commanded high, chassis stopped" run in either log is **0.18 s**, and there are **no** runs
≥ 0.2 s at all. This maneuver gives the **stall push force**, the real **current-limit
behaviour under saturation**, robot-vs-robot push force, and — critically — the wall-contact
force model that the whole "contact while intaking must stay free, full-throttle impact must
be penalised" requirement rests on.

**It does NOT give the traction ceiling (D9), and the previous version claimed it did.** At
the configured 70 A stator limit (`SwerveConstantsTalonFX.java:127`), a Kraken's
`kT = 7.09/364 = 0.0195 N·m/A` delivers `70 × 0.0195 × 4.94 / 0.0445 = 151 N` per module, so
**~606 N total** — against a robot weighing `57 × 9.81 = 559 N`. The drivetrain can only
break traction if `μ < 1.08`, and this project's own grip figure is `μ = 1.2` while the sim's
carpet is `μ = 1.0` (`assets/field/rebuilt_2026.toml:32`). M6 is therefore a **threshold
test that returns a one-sided bound on μ**, not a measurement of it.

If the traction ceiling is genuinely wanted, it needs a **deliberate stator-limit raise for
M6 only**. That must be an explicit decision taken at the desk, with the limit restored
immediately afterwards — not something discovered on the field.

That requirement is currently unimplementable: `impact_min_force = 200.0 N` cannot
separate free contact from damaging contact, because a robot merely leaning on a wall
sustains `μ·m·g = 1.2 × 57 × 9.81 = 671 N` — 3.4× the threshold — rising to 2 684 N under
`traction_normal_ceiling = 4.0`. The detector fires continuously on exactly the contact
Adam requires to be free. M6 measures the actual force–throttle relationship so the
threshold can be set from data.

**Good-take test.** `Wheels/*/driveStatorAmps` plateaus flat for the whole hold. That
plateau **is** the measurement. If current is oscillating rather than plateauing, the robot
is creeping and it is not a stall.

**The slip discriminator — watch `Wheels/*/currentSpeed` during the hold.** A flat current
plateau looks identical whether the wheels are gripping or slipping, so without this the
operator cannot tell which case they got:

- **Non-zero wheel speed with the chassis stationary ⇒ the wheels are slipping**, and μ is
  measurable from the plateau force divided by the normal load.
- **Zero wheel speed ⇒ μ > 1.08**, and that one-sided bound is all this maneuver can give.

Write down which one you saw, per hold.

**Unusable if.** The barrier moved (then it is not a stall, it is a push). Any hold shorter
than 2 s. Brownout inside the hold — likely at 100%, so check, and if it browns out at
100% record that fact and drop to two levels.

**Safety.** **Approach at walking pace and make contact gently, then apply throttle.** Do
not accelerate into the wall.

**The intake must be at TOP, or physically removed. NOT at BOTTOM.** The previous version
of this document specified BOTTOM "protected against the ceiling case", which is a *trench*
argument applied to a *frontal-impact* maneuver and is exactly inverted. At BOTTOM the intake
envelope spans `x ∈ [+0.198, +0.634] m` against a 0.4572 m bumper half-length — it sticks out
**177 mm proud of the bumper** and therefore reaches the barrier **before** the bumpers do.
M6 then holds a ~606 N stall thrust against it for 3–4 s, 8–12 times. That is the single most
likely way this session destroys the most delicate mechanism on the robot. At TOP the intake
sits at `x ∈ [+0.007, +0.315] m`, entirely inside the bumper. **TOP is safe here precisely
because M6 is nowhere near a trench** — which is the only reason TOP is ever allowed to move.

Stop immediately on any smell, noise, or breaker trip. This will heat the drive motors and
sag the pack; nothing after it is trustworthy, which is why it is last.

---

### M7 — Trench transits *(≈ 5 min; **NOT AT THE PRACTICE FIELD** — runs as T4 in §13)*

§0.5 q6 is answered: the practice site has no trench, so this cannot run there and is not a
candidate for improvisation with a floor marking — the entire quantity it measures is
vertical clearance. It runs at the community field as **T4**. The procedure and the safety
notes below are the authority; §13 does not repeat them.

**What.** Straight, slow transits of the trench opening at **≤ 1.5 m/s**, with the wrist at
**BOTTOM** for the first three passes and at **MIDDLE** for the next three. Approach
square; do not yaw inside the trench.

**Reps.** 3 at BOTTOM, 3 at MIDDLE. **Zero at TOP.**

**Identifies.** The actual clearance margin and the pose accuracy of a trench transit. It
does **not** identify the failure mode, and must not be made to.

**Good-take test.** Nothing touches. `Odometry` shows the robot inside the trench footprint
(`x ∈ {4.6256, 11.9154} ± 0.5969`, arms at `y = 0.7504` and `7.3873`) for the expected
duration.

**Unusable if.** The robot yawed inside the opening.

**Safety — read this twice.**
- **NEVER command the wrist to TOP anywhere within 10 m of a trench.** The CAD wrist at
  TOP reaches z = 0.594 m against a 0.5652 m ceiling: **29 mm of interference**. Worse, the
  interference is **non-monotonic** — the worst pose in the sweep is u = 0.282 at
  **0.614 m** (−49 mm), so an *aborted* raise can be worse than a completed one. The
  trench-safe threshold is u ≤ 0.175 rot.
- **A yawed robot physically cannot fit the low trenches**: bumper diagonal 1.2932 m
  against a 1.2662 m clear opening.
- **"MIDDLE is safe" is setpoint-dependent.** At the current MIDDLE (0.100 rot) the
  clearance is 111 mm. At the March competition MIDDLE (0.12–0.16 rot) it was 76 mm down to
  **17 mm**. Confirm the setpoint with M4b before running M7 at MIDDLE.
- Recovery is not instant: from TOP, crossing back below the safe threshold takes up to
  **0.66 s measured** (n = 29, March revlogs; the design constant is **0.75 s**), and full
  TOP→MIDDLE takes **0.98 s ≈ 4.0 m of travel** at speed. The figure of 0.513 s that
  circulated earlier is **not a maximum** — see `docs/intake_damage_and_trench.md` §1.3b.
- **M7 runs on a healthy pack (slot B), not a drained one.** A brownout mid-transit with the
  wrist in motion parks it near `u = 0.282`, the worst fouling pose in the sweep at −49 mm.

---

### M8 — Long-range and moving shots *(≈ 5 min; only if the full hour is available)*

**What.** 30 shots spread over 2–8 m from the hub, half stationary and half while
translating at 1–3 m/s.

**Reps.** ~30 shots, at least 8 of them beyond 5 m.

**Identifies.** Extrapolation of the shot model. All 230 shooting windows in existing data
fall in a **1.047–4.436 m** band with **zero shots beyond 5 m**, and shots while moving
above 2 m/s number **9**. The robot's own model (`RPM = 135·d + 1928`, flight time
`0.295·d + 0.433 s`) is an empirical regression over that narrow window and is **not
ballistically self-consistent** with `kTurretTheta = 45°` — at d = 3 m it implies a 3.2 m/s
launch over a 1.32 s flight, which does not close. Do **not** invert it to obtain exit
velocity. Data beyond 5 m is the only way to know whether it extrapolates at all.

**Good-take test.** Distance-to-target is recorded per shot and the video shows hit/miss.

**Unusable if.** No hit/miss record — RPM alone tells you nothing about whether the shot
model is right.

**Priority note.** This is last among the mechanism items for a *drivetrain-and-navigation*
policy. If the policy is expected to choose shooting positions, it moves up sharply — ask
Adam which.

---

### M9 — Free validation drive *(whatever time remains)*

**What.** Drive it like a match for 3–5 minutes: accelerate, turn, stop, intake, shoot,
defend. No script.

**Identifies.** Nothing directly. It is the held-out set — the data you check the
calibrated model against, that was not used to fit it. Every fit in this project so far has
been evaluated on the same data it was fitted to.

**Good-take test.** It looks like a match.

**Unusable if.** It is used for fitting. Mark the file clearly: `..._HOLDOUT.wpilog`.

---

## 8. Do NOT attempt

| Never | Why |
|---|---|
| Command the wrist to **TOP** while inside or approaching a trench | 29 mm interference at TOP, up to **49 mm** mid-raise at u = 0.282. The intake is destroyed. This failure case is modelled, never measured |
| Trench transit above 1.5 m/s, or with any yaw | Up to **0.66 s measured** recovery from TOP (design constant 0.75 s); bumper diagonal 1.2932 m > 1.2662 m opening |
| Accelerate **into** the wall for M6 | It is a stall test, not an impact test. Contact gently, then apply throttle |
| Run M6 with the intake at **BOTTOM** | The deployed intake protrudes 177 mm past the bumper and hits the barrier first, then takes ~606 N of stall thrust for 3–4 s. M6 runs at **TOP** or with the intake removed |
| Drive with the intake at **BOTTOM** anywhere except M4c, until Adam answers §0.5 q3 | The CAD envelope bottoms 20 mm below the carpet plane; hard braking ploughs it |
| Raise the drive stator limit above 70 A for anything except a deliberate, desk-decided M6 traction run | It is the only thing bounding push force, and 70 A is what every other number this session assumes |
| Any deliberate impact to characterise `v_ref` | The number is worth having but not at the cost of the mechanism. Ask Adam (§0.5 q1) |
| Cross a BUMP with the intake at BOTTOM | **Answered, 2026-08-09: they never do.** MIDDLE or TOP only; BOTTOM probably damages the intake on the landing impact. Geometry agrees — crest 0.165 m vs intake underside z = −0.020 m |
| Change `kRobotMaxSpeed`, the yaw convention, a wrist setpoint, or `kMotorTelemetryHz` **mid-maneuver-set** | Invalidates takes on both sides of the change. Change it, re-run the gate, restart the set |
| Leave `kLogMotorTelemetry = true` on a competition deploy | CAN bus already peaks at 100% utilization |
| Run M6 on a pack you plan to reuse | Heats motors and sags the pack; everything downstream inherits both |
| Sustained full-throttle spin at the raised speed cap in a confined space | Effective yaw is 7.605 rad/s (436 °/s), 2.42× the documented cap. The robot is faster in yaw than anyone expects |

---

## 9. If the session is cut short

The gate (§4, ~2 min) comes out of every tier and is never skipped.

**Book wall clock, not enabled minutes. The multiplier is ~1.7×.** The previous version of
this section was labelled in robot-enabled minutes, its arithmetic did not close in those
units (the "30 minute" table summed to 33.5 and the "60 minute" table to 63.5), and none of
the overhead was counted: battery swaps at ~4 min each, a mandatory gate re-run after every
swap, redeploys for the cap change plus their gates, ~5 ball-line resets for M4c, ball
retrieval for M5b and M8, and cone/lane setup. A team that booked an hour would have
executed roughly the 30-minute tier. Both columns are given below so nobody plans the
session wrong.

This is a **single merged running order**: the pack column and the maneuver column are in
one table, so the operator is not reconciling two schedules on the field.

### Tier 1 — 10 enabled min / **~17 min wall clock**

| # | Item | Pack | Enabled | Wall |
|---|---|---|---|---|
| 1 | Gate (§4) | A | 2 | 3 |
| 2 | **M0** convention audit | A | 1 | 3 (landmark + alliance setup) |
| 3 | **M0b** yaw inertia snap | A | 1 | 1 |
| 4 | **M4b** wrist plateau check | A | 0.5 | 1 (stationary, write the three values down) |
| 5 | **M1** launch/stop, cap 5.5 | A | 3 | 5 (includes the cap redeploy + re-gate) |
| 6 | **M2** combined translation + rotation | A | 3 | 4 (cone the two circles) |
| — | slack | | 0.5 | — |

Closes D1, D6, D3, D5 and — if §0.2c landed — D4, plus current and voltage on all of them
because the new telemetry rides along on everything. **M4b is in this tier deliberately**: it
is 30 stationary seconds and it is the only guard against the entire intake model having been
silently invalidated by a setpoint change.

### Tier 2 — 30 enabled min / **~50 min wall clock**

Everything above, then:

| # | Item | Pack | Enabled | Wall |
|---|---|---|---|---|
| 7 | **M1** repeat, cap 5.5 | B (~11.8 V) | 2 | 8 (swap + gate re-run) |
| 8 | **M3** scrub and module reversal | B | 2 | 3 |
| 9 | **M4a** wrist cycling while driving | B | 3 | 4 |
| 10 | **M4c** ball capture sweep | B | 4 | 8 (5 line resets + counting) |
| 11 | **M5a** shooter spin-up and coast | C | 1 | 6 (swap + gate re-run) |
| 12 | **M5b** sustained fire | C | 2 | 5 (ball retrieval) |
| 13 | **M1** repeat, cap 5.5 | D (≤ 11.5 V) | 2 | 6 (swap + gate re-run) |
| 14 | **M6** wall push — **last loaded maneuver** | D | 3 | 4 |

Closes D2, D7 (if §0.7 landed), D8 and D10, plus the two intake priors (`capture_v_good`,
`jam_intake_rate`) that cannot be calibrated any other way, plus the force threshold that
makes the impact penalty implementable. **D9 is not closed** — M6 returns a bound.

### Tier 3 — 45 enabled min / **~75 min wall clock**

Everything in Tier 2, with two ordering changes: **M6 (Tier 2 item 14) moves to the very end
as item 20**, and **M7 is inserted on pack B immediately after M4c (Tier 2 item 10), before
the swap to pack C** — M7 needs a healthy pack, so it cannot wait until after two swaps. The
numbering below reflects the post-insertion order.

| # | Item | Pack | Enabled | Wall |
|---|---|---|---|---|
| 15 | **M7** trench transits — *only if a real trench exists* | B (healthy) | 5 | 6 |
| 16 | **M5c** turret yaw-rate ladder | C | 4 | 5 (needs 3 m clear radius, cap restored to 3.5) |
| 17 | **M1** ×2 at the production cap 3.5, back-to-back | C | 3 | 5 (cap redeploy + re-gate) |
| 18 | **M8** long-range and moving shots | C | 5 | 8 (ball retrieval) |
| 19 | **M9** holdout validation drive | D | 5 | 6 |
| 20 | **M6** wall push — **absolute last** | D | 3 | 4 |

**If M7's trench does not exist**, spend the five minutes on more M2 and M5c instead — the
combined regime and the yaw-vs-aim-accuracy limit are both still thin, and both directly
bound the policy's action space.

**If you can only book one hour of wall clock, plan Tier 2 and treat Tier 3 as a bonus.**

---

## 10. Prioritisation logic, stated plainly

The order is not "drivetrain first because drivetrain matters most". It is:

1. **Irreversibility.** Anything that cannot be recovered without robot access outranks
   anything that can. The desk items in §0 are free and therefore come before everything;
   the maneuvers that need 25 m of clear floor and a spotter come before the ones that need
   only a stationary robot.
2. **Emptiness over precision.** M2 (combined translation + rotation) outranks M5a (shooter
   spin-up) even though shooting is more visible, because M2's regime has **literally zero
   samples** while M5a's parameters are already known to ±5% from 75 spin-ups. Filling a
   hole beats tightening an interval.
3. **Unlock ordering.** M6 produces nothing without §0.1. M4c and M5b produce nothing
   without §0.6. Those dependencies fix the sequence more than any judgement about value.
4. **Battery as a variable, not a nuisance.** M1 is deliberately repeated rather than done
   once well, because the existing data's fatal flaw is that acceleration and pack state
   are inseparable within it. Spanning SoC costs 90 s per repetition and is the only fix.
5. **Degradation last.** M6 heats motors and sags the pack; M7 risks the most delicate
   mechanism on the robot. Both are genuinely valuable and both are sequenced where a
   failure costs the least remaining session.
6. **Counting is a first-class instrument.** Ball capture, jam rate and fire rate are all
   invisible to CAN — three independent detection attempts returned negative. They are
   recoverable only from video plus a known ball count, which makes §0.6 a hard dependency
   rather than a nicety.

---

## 11. Within one hour of leaving the field

Do these before the memory of the session is gone:

```sh
# 1. Inventory every file. Any Wheels/*/driveStatorAmps with a record count of 1 is a dead take.
uv run python scripts/logs/probe.py <file>.wpilog --list | grep -E "Wheels/.*(Amps|Volts|Timestamp)"

# 2. Confirm the regime holes are actually filled.
uv run python scripts/mechanism/regime_audit.py <file>.wpilog
uv run python scripts/mechanism/regime_deepdive.py <file>.wpilog
```

You are looking for, at minimum: > 10 s above 4.0 m/s (was 0.70 s); non-zero sample count
at |v| > 2 m/s **and** |ω| > 1.5 rad/s (was 0); contiguous stall runs ≥ 2 s (longest was
0.18 s); and wrist transitions above 1 m/s chassis speed (was one).

Then:

- Copy `.wpilog` + `<id>.json` + `.webm` **+ any `REV_*.revlog` written to `/U` during the
  session** into `Logs/<date>_<what>/`, one folder per session. The revlogs were missing from
  this list in the previous version; if REVLib logging was enabled (§0.2b), they are the only
  100 Hz mechanism-current record and they are on the same stick.
- Drop the battery log sheet, the M0 direction sentence, the alliance colour and gyro
  landmark, the measured **robot mass**, the measured **rolling radius**, the three wrist
  plateau values from M4b, the per-hold slip/grip call from M6, and the M4c ball counts in
  beside them as `notes.md`. None of these can be regenerated.
- Run `uv run python scripts/logs/label.py prep <file> --video <webm>` then `serve`, and
  label the takes **while you still remember which was which**. Confirm-and-annotate the
  pre-detected drafts; the ball counts from M4c and M5b are labels nothing can regenerate.
- Rename the M9 file to end `_HOLDOUT.wpilog` and do not fit anything to it.

**The holdout needs a metric and a threshold, stated now.** Fixing the data split without
defining the test is half a fix. M9 passes if, on the `_HOLDOUT` trace and nothing else:

1. **Open-loop 1 s velocity rollout RMSE < 0.35 m/s** in planar speed and **< 0.6 rad/s** in
   yaw rate, integrating the identified drivetrain model from the logged command stream with
   no state feedback. 0.35 m/s is ~8% of the 4.41 m/s measured top speed; if the model cannot
   hold that over one second it cannot support a 0.60 s plan horizon.
2. **Measured wrist transit times fall inside the ±15% domain-randomisation band** around the
   `wrist_model.py` predictions for the observed start pose and setpoint.
3. **Zero `TRENCH_STRIKE`-equivalent events** when the §4.2 shield is replayed offline against
   the holdout pose trace with the measured localiser jumps left in.

If (1) fails, the drivetrain model is not ready to train against and the failure mode should
be reported per-regime (launch / steady / brake / combined) rather than as one number.

---

## 12. Known unknowns this session will not close

Stated so nobody mistakes silence for coverage:

- **`v_ref` — the impact speed at which the intake actually breaks.** No log measures it
  and no safe maneuver produces it. It must come from Adam's judgement (§0.5 q1).
- **The traction ceiling μ (D9).** M6 returns only a one-sided bound, because at the
  configured 70 A stator limit the drivetrain delivers ~606 N against a ~559 N robot weight
  and probably cannot break traction at all. Closing D9 needs a deliberate stator-limit
  raise, which is a decision, not a maneuver.
- **The deceleration limit (D4), if §0.2c does not land.** `max_decel = 8.1` and
  `max_alpha_decel = 26.4` (`pwrdrive/config/models.py:202-203`) are commented "measured p95"
  but are p95s of a distribution contaminated by odometry glitches reaching −35 m/s² against
  an 11.8 m/s² ceiling. `docs/policy_interface.md` §2.5 uses both as **hard action-space
  projection bounds**. If the IMU channel does not appear, these stay unidentified and must be
  labelled so wherever they are consumed.
- **The lateral/scrub friction coefficient (D7), if §0.7 does not land.**
- **What the climber (SPARK CAN 46) costs the power budget.** All three documents dismissed
  it in one line as "endgame, fully 3D, out of scope" and nobody opened
  `Logs/extracted/*/climber.parquet`. It is the third-most-active mechanism in the dataset:
  `|applied_output| > 0.02` on **14.1%** of 1 177 850 samples across 35 logs, current p50
  **15.6 A** / p95 **39.7 A** / max 84.2 A on active samples. (It *does* move —
  `primary_pos` travels 0.28–0.32 rot in most logs, so it is not a stalled mechanism, which
  is the one thing worth correcting about the concern.) A motor drawing 15–40 A for a seventh
  of every match is a material term in the sag and brownout model that §6 here and
  `docs/policy_interface.md` §1.3 / §6.5 both omit. Excluding the climber from the *action*
  space is correct; excluding it from the *power* model is not.
- **Turret backlash.** Motor-vs-output discrepancy is 5° at rest but 29° at 200–600 °/s,
  which scales with rate and is therefore dominated by CAN frame-time skew, not lash. Upper
  bound ≤ 2.5°, not separable from encoder quantisation. Needs a bench test with the robot
  disabled, not a driving maneuver.
- **Shooter transport delay.** The NT logger stalled for 175 ms and 97 ms at the exact
  instants the shooter was commanded, so the apparent dead time is a logging artefact. REV
  data bounds it below 50 ms. Assume ≤ 1 robot loop and do not model it separately.
- **Roller spin-up time (0.15 s).** Pure guess. There is no roller encoder anywhere, so
  roller speed is unobservable in principle from the current logging.
- **Index dynamics.** CAN 35 logs current/voltage/applied_output only — no velocity, no
  position. The 2.15 balls/s ceiling stays empirical.
- **Ball exit velocity and flywheel contact radius.** In no log, and not derivable from the
  robot's own shot model, which is not ballistically self-consistent. The flywheel inertia
  figure (0.0033 kg·m²) inherits this and should be treated as order-of-magnitude; prefer
  the dimensionless 12.7% per-ball speed loss, which is scale-free and measured identically
  at 1 500 and 2 500 RPM.
- **Whether the two shooter wheels stay coupled.** They are independently controlled, they
  diverge by up to 435 RPM in transients, the follower dips ~18% deeper on a shot
  (318 vs 270 RPM), and `IsSpunUp` requires **both** inside 60 RPM. A single-flywheel sim
  model will under-predict gate-closed time. `Shooter/VelocityRPM` is their mean and hides
  this — do not fit to it alone.
- **Everything about terrain.** No log contains a BUMP or a trench transit, because the
  practice field has neither (§1.1). §13 is the only thing that closes this, and it is
  ≥ 1 week out.

---

## 13. The community-field session — terrain

**Everything in this section is unrunnable at the practice field.** It exists because the
simulator's terrain model is currently built from the game manual, from CAD, and from
Adam's recollection, and is calibrated against nothing. The sim's own terrain document
(`docs/bump_terrain.md`) states its provenance honestly; this session is what would let it
stop saying PROVISIONAL.

The geometry the sim assumes, so the survey has something to disagree with: BUMP crest
**0.16542 m**, ramp **15°**, span **2.2333 m** (`assets/field/rebuilt_2026.toml`; the crest
height and span are CAD, the 15° is a physics overlay chosen because two full ramps need
more run than the manual's 1.128 m footprint). **Expect the community field to differ.**
A field built by another team to the same drawings is exactly the kind of thing that is
±20 mm at the crest and a different surface material entirely, and both of those change the
answer.

### Prerequisites — non-negotiable, and different from §7's

- **§0.2c (IMU acceleration) is mandatory here, not merely valuable.** Pitch, roll, the loss
  of wheel contact and the landing impact are the entire content of this session, and
  `Odometry` cannot see any of them — a robot balanced on its belly with the wheels turning
  reports that it is driving. Without the IMU channel, T1–T3 produce a stopwatch reading and
  nothing else.
- **§0.1 (motor telemetry) ON.** The current spike as wheels unload and reload is the
  cleanest available proxy for contact loss.
- **A person with a phone at ground level, square to the bump.** Wheel contact is visible in
  video and in nothing else. Frame the wheels and the crest, not the whole robot.
- **Wrist at MIDDLE or TOP for every rep. Never BOTTOM.** Adam, 2026-08-09: they cross at
  MIDDLE or TOP, and BOTTOM probably damages the intake on the landing impact. The geometry
  agrees — the intake underside reaches z = −0.020 m against a 0.165 m crest, so at BOTTOM it
  fouls on *level* ground, let alone the ramp.

### T0 — Survey before driving *(≈ 10 min, no robot)*

**What.** Measure the actual structure. Crest height at three points along its length; ramp
run on both sides; total span; surface material; whether the plate flexes underfoot; whether
the two ramps are symmetric. Photograph it against a tape.

**Why first.** Every number T1–T3 produce is meaningless attached to the wrong geometry, and
this is ten minutes that cannot be recovered afterwards from a log.

**Good-take test.** Crest height, both ramp runs, span, and material written down, with a
photo showing the tape.

### T1 — Bump crossing speed ladder *(≈ 10 min; the highest-value item here)*

**What.** Square, perpendicular crossings at commanded **0.5, 1.0, 1.5, 2.0, 2.5 m/s**,
wrist at MIDDLE, 3 reps each. Call out the speed before each rep. Full stop between reps.

**Reps.** 15. If time collapses, keep 1.0 and 2.0 m/s and drop the rest — the shape of the
curve matters more than its ends.

**Identifies.** The crossing time cost (Adam's recollection is **~1 s**; the sim currently
produces its own figure from a model nobody has checked), the pitch and roll trajectory, how
much speed the crest actually takes out, whether the far ramp launches the robot, and how
hard it lands. The last of those is the input to the intake damage model, which is presently
calibrated only to "about one destroyed intake per competition".

**Good-take test.** IMU pitch shows a clean up-over-down; the entry and exit speeds are
recoverable from `Odometry`; the video shows whether all four wheels stayed down.

**Unusable if.** The approach was not square, or the robot was still accelerating at the toe
of the ramp — give it a run-up long enough to be at commanded speed **before** the ramp, and
say so on the call-out.

### T2 — Deliberate high-centre *(≈ 5 min)*

**What.** Creep onto the crest at ~0.3 m/s and stop astride it. Then try to drive off:
forward at full command for 3 s, then reverse, then a yaw. Three reps.

**Identifies.** Whether the real robot high-centres at all, and if so what gets it off. Adam
says getting stuck is "incredibly common", which the sim now reproduces — a robot astride the
modelled crest puts ~90% of its weight on the frame box and moves 5 mm under three seconds of
full command. **That is a simulated result standing in for a real one, and this maneuver is
the only thing that can confirm or kill it.**

**Good-take test.** Video shows the wheel-to-ramp gap; the drive currents show the motors
loaded but the robot not moving; `Odometry` disagrees with the video, which is itself the
finding.

**Unusable if.** The driver bailed out early. Hold the command for the full 3 s — the
question is whether it escapes, and an aborted attempt answers nothing.

**Safety.** Stop if anything scrapes that is not the frame belly. Adam has said the bottom of
the robot does scrape and that this is expected and not worth simulating; the intake is a
different matter and must not be the contact point.

### T3 — Oblique and one-sided crossings *(≈ 5 min)*

**What.** Cross at **30°** and **45°** to the bump, 1.5 m/s, 2 reps each; then two passes
with only the left-hand wheels on the structure.

**Identifies.** Asymmetric wheel support and the yaw disturbance it produces — the case a
policy will meet constantly and that a square-crossing-only dataset never shows. The sim
models the four wheels independently, so this is the maneuver that tests whether that model
is right rather than merely plausible.

**Good-take test.** Roll excursion is visible in the IMU and the commanded-versus-actual yaw
divergence is recoverable.

### T4 — Trench transits *(≈ 5 min)*

The maneuver formerly listed as M7 in §7. **Its procedure and its safety notes are written
there and are not repeated here** — read them, including the part about never commanding the
wrist to TOP within 10 m of a trench, and the non-monotonic interference that makes an
aborted raise worse than a completed one.

### If this session is cut short

**T0 then T1.** T0 costs ten minutes and makes everything else interpretable; T1 is the only
item that produces a curve rather than a point. T2 is third and is worth more than it looks,
because it is the one maneuver that can falsify a behaviour the simulator currently asserts.
