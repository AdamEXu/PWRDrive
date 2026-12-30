# `pwrdrive/fakerobot` — fake-robot NetworkTables layer

The **observability half** of PWRDrive's perception-in-the-loop system. It runs an
**NT4 server** in the app process that republishes Sim `State` as if it were a real FRC 4765
robot, so you can open **AdvantageScope** on this Mac, connect to `localhost`, and watch live
match + robot telemetry — pose, odometry, mechanism state, match clock/scores — with the
"robot" being the simulator.

It is a pure **`core` consumer** (like `render/`): it reads immutable `State` snapshots off
the physics hot path on a background thread. Sim determinism (DESIGN §3.1) is **identical**
whether `--nt` is on or off (proven by `tests/test_fakerobot.py::test_sim_bit_identical_with_and_without_nt_publishing`).

## Running it

```sh
uv run pwrdrive run --nt                     # windowed sandbox + NT4 server on :5810
uv run pwrdrive run --nt --nt-port 5810       # explicit port
uv run pwrdrive run --frames 600 --headless --nt   # headless-friendly (CI / server host)
uv run pwrdrive run --flightstick --nt --dash      # plus the team dashboard's /dash topics
```

On start the app logs the connect string, e.g.:

```
note: NT4 fake-robot server on 0.0.0.0:5810 — connect AdvantageScope to 'localhost'
      (or this host's IP / team 4765) as an NT4 client
```

## Connecting AdvantageScope

1. **File → Connect to Robot** (or the connect button).
2. Set the server address to **`localhost`** (same machine) or this host's LAN IP from
   another machine. A team-number entry of **4765** also resolves to this host on a normal
   FRC network; on a laptop just use `localhost`.
3. AdvantageScope speaks **NT4** and connects on port **5810** (the default; match `--nt-port`
   if you changed it).
4. Drag topics onto tabs:
   - **Odometry tab / 2D Field** — drop `…/Odometry/Pose` (the drifting estimate) and
     `…/Global/TruePose` (ground truth) together to *see the odometry drift* against truth.
   - **3D Field tab** — drop `…/Global/TruePose3d` for the full 3D pose.
   - **Line graph** — `…/MatchStatus/ClockSeconds`, `…/Red/MatchPoints`, etc.

The dashboard (PWRUP admin panel) reads its own `/matchhud/state/…` topics (below) and the
robot-rig joint topics; those are published too, so the dashboard's minimap + 3D robot work
against this server as well.

## Wire format — AdvantageScope compatibility

Poses and chassis speeds are published as **WPILib structs** via ntcore's
`getStructTopic(name, Pose2d/Pose3d/ChassisSpeeds)`. These carry the canonical
`struct:Pose2d` / `struct:Pose3d` / `struct:ChassisSpeeds` type strings that AdvantageScope's
Odometry and 3D-Field tabs auto-detect — the **non-deprecated** format
(AdvantageScope deprecated the legacy number-array format for geometry; see
`docs.advantagescope.org/overview/legacy-formats`). This was verified two ways:

- `tests/test_fakerobot.py::test_nt_struct_pose_topics_are_advantagescope_typed` asserts the
  published topic type string is exactly `struct:Pose2d` and that an in-process client decodes
  the struct back to a `Pose2d`.
- Every struct pose additionally gets a **`*_arr` double-array sibling** in the documented
  layout AdvantageScope still accepts, for any client that prefers arrays:
  `Pose2d = [x, y, thetaRad]`, `Pose3d = [x, y, z, qw, qx, qy, qz]`.

Frame is **WPILib blue-origin** (x = length, y = width, z up; heading CCW-positive) — the same
frame the sim `State.robot_pose` uses and the real robot's `AimPoint`/`GlobalPosition` use
(robot_code.md §2), so no transform is applied.

## Topic tree

Per-robot topics live under `/AdvantageKit/RealOutputs`. A **single-robot** session uses the
**bare real-robot names** (a lone fake robot is indistinguishable from the real one); a
**multi-robot** session (e.g. the 6-robot battleroom) namespaces each robot as
`/AdvantageKit/RealOutputs/Robot<i>/…`. `<P>` below is that per-robot prefix.

### Pose channels — honest provenance (the critical semantics)

| Topic | Type | Meaning |
|---|---|---|
| `<P>/Odometry/Pose` (+ `_arr`) | `struct:Pose2d` / `double[]` | **Fake-robot odometry estimate** — integrated from chassis velocities with configurable drift/noise (`odometry.py`). **NOT ground truth**; drifts over a match exactly like a real RIO's dead-reckoning. |
| `<P>/Global/TruePose` (+ `_arr`) | `struct:Pose2d` / `double[]` | **Sim ground truth**, clearly labelled TRUE. The comparison baseline for the odometry overlay. |
| `<P>/Global/TruePose3d` (+ `_arr`) | `struct:Pose3d` / `double[]` | Ground-truth **3D** pose (full quaternion) for the 3D Field tab. |
| `<P>/Global/pose` (+ `_arr`) | `struct:Pose2d` / `double[]` | The **real robot's extrapolator-pose topic** (robot_code.md §2: `GlobalPosition.Get()`). Published **only** when an injected `ExternalPoseSource` supplies a value — the pos-extrapolator seam. Absent by default (honest "no fused pose yet"). |

> **Why two-plus pose channels?** A real robot never knows ground truth: its wheel odometry
> drifts and its fused (extrapolator) pose corrects that with AprilTags. Faithfully modelling
> the observability layer means publishing the *drifting* estimate and the *true* pose as
> distinct, clearly-named channels, and reserving the real fused-pose topic for the actual
> estimator. Publishing sim truth on `Global/pose` would be a lie about provenance.

### Drivetrain + mechanism (per robot)

| Topic | Type | Meaning |
|---|---|---|
| `<P>/Drivetrain/ChassisSpeeds` (+ `_arr`) | `struct:ChassisSpeeds` / `double[]` | Module-less chassis twist `(vx, vy, omega)` (field-relative m/s, rad/s). |
| `<P>/Turret/PositionRot` | `double` | Turret angle in **rotations**, signed-unit-wrapped to `[-0.5, 0.5)`. Yaw-tracks the robot's own hub while it holds fuel, else 0 — mirrors core's visual-joint logic. Consumed by the dashboard robot-rig (dashboard_assets.md §1). |
| `<P>/IntakeSubsystem/WristPosition` | `double` | Intake wrist in **rotations** (bottom/deployed `0.0`, stowed `0.1` — robot_code.md §8). Dashboard rig topic. |
| `<P>/IntakeSubsystem/Deployed` | `boolean` | Intake deployed this tick (actively intaking or holding fuel). |
| `<P>/Mechanism/PathOccupancy` | `int` | Balls in the flow-through "intestine" (the `robot_hopper` count; there is no hopper). |
| `<P>/Mechanism/IntakeImpacts` | `int` | Cumulative INTAKE_IMPACT count (another robot slamming a deployed intake — schema V4). |

### Match block — `/AdvantageKit/RealOutputs/MatchStatus`

Shared across robots (there is one match). Per-alliance fields are split into `Red/…` and
`Blue/…` subtrees (`State.match` arrays are ordered `[RED, BLUE]`).

| Topic | Type | Meaning |
|---|---|---|
| `MatchStatus/MatchState` | `int` | `0` PRE / `1` AUTO / `2` TELEOP / `3` POST. |
| `MatchStatus/Period` | `int` | Period code `0..6` (AUTO/TRANS/SHIFT1-4/ENDGAME) or `-1`. |
| `MatchStatus/Shift` | `int` | `0` none, `1..4` during SHIFT1-4. |
| `MatchStatus/Running` | `boolean` | Match started and not yet over. |
| `MatchStatus/ClockSeconds` | `double` | Seconds **remaining** (160 − elapsed enabled time). |
| `MatchStatus/ElapsedSeconds` | `double` | Elapsed enabled seconds since AUTO start. |
| `MatchStatus/GameDataLatched` | `boolean` | Whether the SHIFT-1 game-data letter is latched. |
| `MatchStatus/GameData` | `int` | `-1` none, `0` RED inactive in SHIFT1, `1` BLUE inactive in SHIFT1. |
| `MatchStatus/{Red,Blue}/HubStatus` | `int` | `0` NONE / `1` BOTH / `2` ACTIVE / `3` WARNING / `4` INACTIVE. |
| `MatchStatus/{Red,Blue}/HubActive` | `boolean` | Current active flag (ignoring grace). |
| `MatchStatus/{Red,Blue}/HubDeactivatedAt` | `double` | Deactivation time, `-1` if never. |
| `MatchStatus/{Red,Blue}/MatchPoints` | `int` | Total match points. |
| `MatchStatus/{Red,Blue}/AutoFuel` | `int` | Fuel scored in AUTO. |
| `MatchStatus/{Red,Blue}/TeleopFuel` | `int` | Fuel scored in TELEOP. |
| `MatchStatus/{Red,Blue}/TowerPoints` | `int` | Tower points. |
| `MatchStatus/{Red,Blue}/FoulPoints` | `int` | Foul points credited. |
| `MatchStatus/{Red,Blue}/RankingPoints` | `int` | Ranking points. |

### Dashboard match-HUD topics — `/matchhud/state` (robot 0)

The PWRUP dashboard's minimap reads these (dashboard_assets.md §2); they track **robot 0**
(the primary/human robot — the dashboard shows one robot).

| Topic | Type | Meaning |
|---|---|---|
| `/matchhud/state/robot_pose_x_m` | `double` | Robot-0 field x (m). |
| `/matchhud/state/robot_pose_y_m` | `double` | Robot-0 field y (m). |
| `/matchhud/state/robot_heading_rad` | `double` | Robot-0 heading (rad, CCW+). |
| `/matchhud/state/is_red_alliance` | `boolean` | Robot-0 alliance (drives bumper color; `null` when disconnected on the real one). |
| `/matchhud/state/match_phase` | `int` | Same MatchState code as above. |

### Team dashboard: `/dash` (`--dash`, `dash_feed.py`)

dash/1.3 with the encoders and publisher settings of `pwrdrive.dash_sim`. Our robot is the first
human-driven one. Capability bits: ROBOTS only, and with `--fsd` FSD, ROBOTS, FSD_CMD, REFUSALS,
FSD_ENGAGE and FSD_CANCEL, and FUEL too while the learned strategist v4 is the one that drives.

| Topic | Sent | From |
|---|---|---|
| `/dash/hello` | once | a new `boot_id` per start |
| `/dash/state` | on change | HUMAN, AUTO while the auton drives, PARKED after the match; our alliance |
| `/dash/clock` | 1 Hz in a match | seconds left in AUTO or TELEOP |
| `/dash/motion` | 50 Hz, 5 Hz parked and still | true pose and velocity, `localized` |
| `/dash/robots` | 10 Hz | the other robots as our cameras and a tracker see them (`[robot_sight]`); `--robots-truth` for the exact ones |
| `/dash/fsd` | once, with `--fsd` on change | idle without `--fsd` |
| `/dash/path` | `--fsd`: 10 Hz in HUMAN, FSD and AUTO | 16 points 0.2 s apart from the robot's pose at the timestamp. In HUMAN it is the path self-driving would start on if engaged now. By default the learned strategist v4 drives and chooses its goal anew for every message, so the end of the path can jump; the hand-written planner chooses its goals every 0.3 s and the path to them for every message. Empty while there is no plan, when tipped over (`drive` stays HUMAN) and all through AUTO, whose routines follow no trajectory; one empty value when disabled |
| `/dash/fsd/refusal` | `--fsd`: per refused engage | reason 1 only: disabled, AUTO or tipped over |
| `/dash/game/fuel` | v4: 5 Hz, whoever drives | a smoothed estimate of where the fuel is, for display. It is not a ball count (tall yellow reads as several balls) and not exactly what v4 sees: v4 decides by its own map, which the simulated cameras fill and this follows over about 0.5 s of simulation time. 67 x 33 cells of 0.25 m from the blue corner, x first. Each cell has the balls in twentieths (12.75 at most), which fade while no camera looks, and `conf`, 255 when just seen, falling with exp(-age / 3 s), 0 for unknown; `conf` is v4's own and not smoothed. A cell seen for the first time, or again after about 9 s, has v4's value at once. Cells with their centre in a hub always have 0 balls and `conf` 255: no camera can look there, but no ball can lie there either. Both are rounded to nearest, ties up. The timestamp is that of the tick the map is of |
| `/dash/ack` | per `/dash/cmd` | without `--fsd` nothing is applied: every `fsd.*` 3 (no FSD_CMD capability), `auto.select` 1 |

With `--fsd`, `fsd.goto` drives to a point: from HUMAN it engages, stops there and hands back, and
while engaged it is an errand. `fsd.clear` ends the trip and does nothing during own play.
`fsd.stance` is echoed on `/dash/fsd` and changes nothing else. `fsd.engage` starts own play, as T or
two presses of the trim wheel do, and changes nothing while engaged. Unlike those it is refused (1)
while the driver holds the stick and when it comes late, as [dash_sim.md](../../docs/dash_sim.md)
has it. `fsd.cancel` hands the robot back as one press of the wheel does, and also calls off the
engage that waits for the match after a reset. `/dash/path/meta` is not published. Self-driving
itself steers by the exact robots, also where `/dash/robots` misses one or puts it elsewhere.

`uv run python -m scripts.record_dash_feed OUT.wpilog` drives six robots headless for 30 s and
records the feed. `uv run python -m scripts.record_fsd_feed OUT.wpilog` records 90 s
(`--seconds`) with
self-driving engaged twice, driven by v4, or by the planner with `--strategist handwritten` or
without v4's files.

## Odometry integrator (`odometry.py`)

`OdometryIntegrator` integrates the sim's field-relative chassis velocity at 50 Hz into a
running pose estimate, corrupted by a small realistic **uncorrected dead-reckoning** error so
it tracks short-term but drifts over a match:

| `OdometryConfig` knob | Default | Effect |
|---|---|---|
| `drift_per_m` | `0.01` | Translation scale error as a fraction of distance (1 %/m) — error grows with path length. |
| `noise_xy` | `0.002` | Per-tick Gaussian std (m) on the translation delta (wheel slip). |
| `gyro_bias` | `0.0015` | Constant heading-rate bias (rad/s) — gyro drift. |
| `noise_theta` | `0.0005` | Per-tick Gaussian std (rad) on the heading delta. |

Each integrator owns a `numpy.Generator` seeded from `(config.seed, robot_index)`, so drift is
**deterministic** for a fixed run and never touches the sim's RNG streams. With every knob at
`0` it is an **exact integrator** (tracks truth to numeric precision). Tests prove both the
short-term tracking and the long-term drift (`test_odometry_*`).

## The `ExternalPoseSource` seam (extrapolator integration contract)

`Global/pose` — the real fused-pose topic — is published **only** from an injected
`ExternalPoseSource`. This is the seam where the parallel **pos-extrapolator** (the real-Pi
pipeline half) plugs in once it runs against the sim's camera feeds.

**Contract** (`external_pose.py`):

```python
@dataclass(frozen=True)
class ExternalPose:
    x: float; y: float; yaw: float        # WPILib blue-origin frame (m, m, rad CCW+)
    timestamp_us: int | None = None       # estimator capture time (NT us); None -> server now

class ExternalPoseSource(Protocol):
    def poll(self, robot_index: int, now_us: int) -> ExternalPose | None: ...
        # newest fused pose for `robot_index`, or None if no fresh fix.
        # Called once per publish tick per robot on the publisher thread —
        # must be cheap and non-blocking.
```

**To wire in the extrapolator**, implement the protocol and pass it to the server:

```python
class ExtrapolatorPoseSource:
    def poll(self, robot_index: int, now_us: int) -> ExternalPose | None:
        # subscribe to the extrapolator's output (NT / IPC / thrift / shared mem),
        # return the latest fused Pose2d for robot_index, or None if stale/unfixed.
        ...

server = FakeRobotNTServer(sim, external_pose=ExtrapolatorPoseSource())
```

On a non-`None` return the server publishes to `Global/pose` (struct + array), tagged with the
returned timestamp so AdvantageScope's pose-freshness (250 ms, robot_code.md §6) behaves like
the real robot. The default `NullExternalPoseSource` returns `None` forever, so `Global/pose`
stays absent — the honest "no fused pose yet" signal (tested both ways in
`test_global_pose_absent_without_external_source` / `test_global_pose_present_with_external_source`).

## Tests

`tests/test_fakerobot.py` (9 tests, in-process NT server + client on loopback):

- **NT round-trip** — a scripted Sim session drives the server; a client validates the topic
  tree, that `TruePose == ground truth`, that `Odometry/Pose` is a *distinct, drifted* channel,
  chassis speeds, turret rotation range, the match block, and the dashboard HUD topics.
- **Struct typing** — the pose topics announce `struct:Pose2d` (AdvantageScope-canonical).
- **~50 Hz cadence** — the client observes a paced multi-Hz update stream.
- **Odometry** — exact integrator with zero noise; provable long-path drift with short-term
  tracking; deterministic for a fixed seed.
- **External-pose seam** — `Global/pose` absent with the null source, present + correct with a
  source.
- **Determinism** — the sim is **bit-identical** with and without the NT layer publishing.
