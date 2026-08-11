# Open decisions — the things the simulator cannot settle for you

Adam's brief was to get everything wired up *"until the point where we actually have to
decide what the policy will look like exactly."* This is that point, written down. Each
item below is blocked on a judgement or a measurement, not on more simulator work, and each
says what it costs to leave undecided.

Nothing here is a to-do list for an agent. These are yours.

---

## 1. What the policy observes — the single biggest unwired thing

**State.** `Sim.observation()` exists and is the surface a policy is meant to read: the same
instant seen through a gyro whose bias drifts, odometry that scrubs, and a transport delay.
Every `ObservationConfig` default is identity (`config/models.py:613-626`) and
`dr.enabled = False`, so **out of the box a policy reads exact pose and all 504 ball
positions**. The honest model is written and switched off.

`pwrdrive/belief/` — the tracker that would turn camera detections into an estimate — is
imported by nothing outside `scripts/` and the two detectors. It is not in any env, any
training path, or `sim2d/`.

**The decision.** What does the policy actually get?

| option | what it implies |
|---|---|
| Ground truth pose + ball positions | Trains fastest, transfers worst. The real robot has **no ball sensing of any kind** and gets its pose from an off-board Pi over Autobahn with uncompensated latency |
| Noisy pose, no ball positions | Honest about sensing; requires the policy to remember what it saw, because the intake sits inside the dead-ahead blind wedge (63° at 0.75 m) |
| Full belief pipeline in the loop | Most faithful, ~130× slower than `sim2d`, and makes perception the training bottleneck |

**Cost of not deciding:** every hour of training before this is settled is spent on an
observation space that will change.

---

## 2. Whether `sim2d` gets a fuel layer

**State.** `sim2d` runs at **826,986 robot-steps/s** against the 3D sim's ~500. It models the
drivetrain, the intake wrist, and trench damage. It has **no fuel, no shooter, no turret, no
ball capture** — `params.py:146` says `fuel: bool = False  # the disc layer is stage-2`.

**The decision.** If the policy trains in `sim2d`, it can only learn to drive. Scoring,
intaking and shooting are unreachable there. Either:

- **Navigation-only policy in `sim2d`**, with scoring behaviour scripted or handled by a
  second policy trained in 3D. Cheap, and honest about what 2D can represent.
- **Build the disc fuel layer** so the whole game is learnable at 2D speed. It is real work,
  and every mechanism behaviour then exists twice and can silently diverge.

**Cost of not deciding:** the 3D sim is where all the mechanism fidelity work has gone, and
it runs at 1/1600th the throughput. If the answer is "train in 2D", a large part of tonight's
work is not on the training path.

---

## 3. Frame height — a tape measure, not an argument

**State.** `config/models.py:160` sets `robot_height = 0.5` with the comment
`# < 0.565 trench clearance`. `glb_inventory.md:190` reports frame-only Z of **0.568 m**, but
that is a bounding-box *size* whose origin sits 53 mm below the frame bottom, and where that
origin lands relative to the carpet is never pinned down. Floor-aligned the frame clears by
50 mm; bumper-ring-aligned it fouls by 35 mm. **±85 mm of ambiguity against a 3 mm claim.**

**The measurement.** Frame top to carpet, on the built robot, battery in, bumpers on.

**Why it matters:** the TRENCH is the fastest cross-field lane and the sim currently drives
through it at 3.5 m/s with zero ceiling contacts. If the real robot cannot fit, a policy's
entire cycle strategy is built on a route it cannot take — and the failure is *silent* in
training, because there is no contact and no penalty. See `realism_census_v2.md` §1.

---

## 4. How often the robot crosses a BUMP in a match

**State.** `bump_strikes_to_destroy = 6` is derived from "the intake breaks about once per
competition" divided by an **assumed** number of crossings per competition. The assumption is
the whole content of the number.

**The answer needed:** roughly how many bump crossings happen in a match, and how many
matches in a competition. One sentence replaces a guess that currently governs the damage
model.

---

## 5. Whether shooting position is part of the policy's job

**State.** `docs/collection_protocol_v2.md` M8 (long-range and moving shots) is currently
last among the mechanism items. All 230 shooting windows in existing data fall in a
**1.047-4.436 m** band with **zero shots beyond 5 m**, and the shot model is an empirical
regression over that window that is not ballistically self-consistent.

**The decision.** If the policy chooses where to shoot from, M8 moves up sharply and the shot
model needs data it does not have. If shooting position is a human's or a scripted routine's
job, M8 can stay last.

---

## 6. The shot model's missing hood

**State.** `ballistics.py` says of itself that `muzzle_speed` is *"constructed, not
measured"*. A fixed-geometry launcher needs ~340 RPM/m; the team's regression is
`135·d + 1928`. That factor of 2.5 means the turret has a hood whose behaviour is in no log.
`kTurretTheta = 45°` is dead code and geometrically unusable. The sim launches at 60° and
says so.

The consequence is measurable: shot accuracy comes out as hard geometric bands rather than
smooth error, and the bands invert what a real field does (see `realism_census_v2.md` §2).

**What closes it:** M5 and M8 in the collection protocol — shots beyond 5 m, moving shots,
and a hit/miss record per shot. **Not** a better guess.

---

## 7. Terrain data does not exist

**State.** The practice field has no BUMP and no trench, so every terrain number — crossing
cost, high-centring, landing impact, pitch/roll excursion, intake fouling — is derived from
the manual and from recollection. `docs/collection_protocol_v2.md` §13 is the community-field
session that would close it; it is ≥ 1 week out.

The one thing that would make that session worth its travel is **§0.2c, the IMU acceleration
channel**. Without it, pitch, roll, contact loss and the landing impact are all unobservable
and T1-T3 produce a stopwatch reading. It is a desk change, so it costs nothing but attention.

---

## 8. `PinewoodRobotics/2026Rebuilt` PR #10

Adds per-module volts, stator and supply current behind
`SwerveConstants.kLogMotorTelemetry`, **default false**. It is the prerequisite for a real
motor model — without current, kV and kA are not identifiable, which is why the 2026-08-08
logs could not produce them. It has to be **turned on for a session** and turned off again
before a competition deploy (the CAN bus already peaks at 100% utilisation).
