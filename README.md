# PWRDrive

FRC team 4765 robot simulator for the 2026 **REBUILT** game. v1 is a local 3D physics
sandbox on Apple Silicon: up to 6 human/scripted-driven robots, believable fuel physics,
abstracted shooting, real 3D camera feeds, a top-down driving view, and full session
recording/replay. Physics and rendering share one MuJoCo scene; the simulation **core is
fully headless and deterministic** so a Gymnasium/training wrapper can slot in later
without touching the physics.

- **Architecture:** [DESIGN.md](DESIGN.md) — the authoritative design, engine choice,
  and per-module contracts.
- **Requirements / definition of done:** [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md).
- **Ground-truth game facts** (manual dims, robot constants): [docs/ground_truth/](docs/ground_truth/).
  The game manual itself is [FIRST's PDF](https://firstfrc.blob.core.windows.net/frc2026/Manual/2026GameManual.pdf).
- **Recording schema:** [docs/recording_schema.md](docs/recording_schema.md).
- **Linux headless proof** (DoD): [docs/linux_headless_proof.md](docs/linux_headless_proof.md).
- **BUMP terrain — PROVISIONAL, no validation data:**
  [docs/bump_terrain.md](docs/bump_terrain.md). Crossing cost, high-centring and intake
  damage are physics reasoning plus a verbal account; the practice field has no bump and the
  replay harness cannot score any of it.

Tooling is **`uv` only** (see [CLAUDE.md](CLAUDE.md)) — never `pip`. Python is pinned to
the 3.12 series.

---

## Quickstart

```sh
uv sync                                          # create the environment
make assets                                      # (once) build the CAD meshes → real visuals + camera feeds

uv run pwrdrive run                              # window, keyboard-driven (WASD, ESC quits)
uv run pwrdrive run --config configs/battleroom.toml   # full 6-robot 3v3, HID controllers
uv run pwrdrive run --config configs/battleroom-boxes.toml --flightstick --dash --fsd  # self-driving on T or two trim wheel presses

uv run pwrdrive run --record                     # record to sessions/<ts>_<seed>.parquet
uv run pwrdrive run --record my_run.parquet      # ...to a chosen path
uv run pwrdrive replay sessions/<ts>_<seed>.parquet    # scrub a recording (top-down + HUD)

uv run pytest                                    # test suite
make help                                        # all dev tasks (test/perf/lint/linux-proof/…)
```

**First time in?** Press **H** (or **?**) any time for the in-app keybinding + rules
overlay — it also pops up automatically for the first few seconds of every run. The
essentials:

- **Free-drive first.** On launch you're in **PRE-MATCH**: drive around freely (WASD /
  Q-E). Press **M** to start the match.
- **You keep driving through AUTO (by default).** The real field's AUTO rule only bars
  *human* input — in this sandbox the human driver is the point, so the default
  `match.strict_auto_lockout = false` lets you drive straight through the 20 s **AUTO**
  period (the banner shows *"AUTO — YOU DRIVE (sandbox)"* with the TELEOP countdown).
  Robots with `scripted`/`idle` teleop still run their **autonomous routine**
  (`auton_shoot` by default) during AUTO. Want FMS parity? Set
  `strict_auto_lockout = true` (the battleroom config does): every robot then runs its
  auton — your robot fires its **3 preloads** (the flow-through path holds
  `mechanism.path_capacity` = 3; a config `preload` above that is clamped, the rest go to
  neutral) from the ROBOT STARTING LINE — driver input is gated off, and the HUD shows
  *"AUTO — AUTONOMOUS RUNNING (auton_shoot) — driver control at 0:14"* counting down to
  **TELEOP** ("TELEOP — GO!"). Note the preloads **hold at rest until you press M** — they
  do not self-fire in PRE-MATCH; match start releases them into transit and the AUTO volley
  begins then. Configure the AUTO routine
  per-robot with `auton = "scripted:auton_shoot"` (default) or `auton = "idle"`
  (DESIGN §4).
- **Shots always talk back, and the ball is a real object.** There is no shoot button and
  nothing refuses a shot on position — the real robot has no such interlock. A ball leaves
  the muzzle in the direction the turret is actually pointing, at a speed set by the
  flywheel, and flies a real arc you can watch: it either drops through the hub's top
  opening or lands on the carpet for someone to collect. The HUD says why the indexer is
  holding (wheels not spun up / turret not there yet — the two gates in
  `ContinuousShooter.java`), where a miss went ("0.6 m short", "0.4 m left"), and when
  G407 means a shot did not count.
- **Camera feeds need meshes.** `uv run pwrdrive run` **auto-enables real CAD meshes +
  camera feeds when the build cache is present** (run `make assets` once to build it). Toggle
  the feed panel with **C**. Without the build cache the app falls back to fast primitive
  shapes and prints a one-line notice — feeds are unavailable until you `make assets`. An
  explicit `render.meshes` in your config always wins over the auto-detect.
- **Restart** the match with **R** (full reset back to PRE-MATCH — deterministic for a fixed
  seed) or, once a match is over, **M** to run it again.

Headless path (no window, saves PNG frames — lets a non-GUI host verify the
full app loop end to end):

```sh
uv run pwrdrive run --frames 60 --headless --out /tmp/frames
```

### Recording & replay

`--record` streams the full `State` per control tick (50 Hz) to a documented, fixed-width
Parquet trio — a tick table, a sparse event table, and a JSON header carrying the seed,
full resolved config, solver settings, and package versions. That header is everything
needed to **re-simulate** (not just re-watch) a session, which is the future BC/training
data surface. `pwrdrive replay <stem>.parquet` re-renders every view (top-down + HUD, and
camera feeds when meshes are on) from recorded state, so replays scrub freely. Schema:
[docs/recording_schema.md](docs/recording_schema.md).

---

## Battleroom (6-robot 3v3, HID controllers)

```sh
uv run pwrdrive run --config configs/battleroom.toml
```

Six robots — three RED at the red ROBOT STARTING LINE, three BLUE at the blue line
(alliance colors applied to each robot). `robot0` (red0) is human-driven on **pad0**; the
rest are a scripted/idle mix. Press **M** to start the match (or pass `--auto-start`),
**ESC** to quit. In PRE-MATCH you can free-drive; battleroom sets
`strict_auto_lockout = true` (FMS parity), so human input is gated off during AUTO and
re-enabled at TELEOP (DESIGN §4).

### Game controllers (hot-plug)

Plug in an Xbox, Nintendo Switch Pro, or generic USB/Bluetooth HID gamepad — **before or
during** a session. The app assigns physical pads to the config's `pad<n>` slots in the
order they connect (`pad0` first). Unplug a pad mid-match and that robot falls back to
**idle** (it holds its ground via the traction cap); plug it back in and control resumes.
Connect/disconnect events show as HUD toasts (bottom-right); each robot's live source +
connection status shows in the ROBOTS panel (bottom-left). Up to **5 pads** simultaneously;
a 6th robot uses the keyboard.

**No pads plugged in?** The first `pad`-bound human robot automatically falls back to the
**keyboard** so the sim is drivable at a desk.

> **Physical-controller verification is deferred to Adam.** This session tests the
> assignment / hot-plug / mapping logic against a stub SDL layer, not real hardware. To
> verify on hardware: plug in a gamepad, run the battleroom config, confirm the ROBOTS
> panel shows `pad0:<type>` for red0 and that the left stick drives it (in TELEOP); unplug
> it and confirm red0 goes idle with a disconnect toast; re-plug and confirm it resumes.

---

## Dashboard simulator

A fake robot for the team dashboard (`PinewoodRobotics/dashboard`, app `apps/comp-gpui`): an NT4
server that publishes the `/dash/*` contract (dash/1.2, `caps` 31: FSD, ROBOTS, FSD_CMD,
PATH_META, REFUSALS) as our robot would, on the 2026 field among five human-like robots. A
human-like driver has our robot in HUMAN, with `/dash/path` the learned driver's grey ghost; in FSD the learned
driver (version 3) drives to pickup and scoring spots in turn, or to a target tapped on the
dashboard. `/dash/path` is the learned driver rolled 3 s forward in the simulator, other robots
included, and `/dash/path/meta` goes with every path value at the same timestamp: the first
predicted contact (a structure, a likely foul on a robot, or a partner closing faster than
1.0 m/s), the strongest step-in of the safety filter since the last meta, and how far the plan
moved. `/dash/robots` is what our cameras make of the other robots at 10 Hz: noise growing with
distance, robots hidden behind hubs and towers or for a while, tracks dropped after 1.5 s unseen
that come back under a new id, a few false tracks, heading only from close up
(`--perfect-perception` sends the truth).

```sh
uv run python -m pwrdrive.dash_sim        # 127.0.0.1:5810; then: comp-gpui --nt-host=127.0.0.1
```

`--cycle HUMAN:15,REST:15,FSD:30` (the default) sets the stretches: PARKED (disabled; auto.select
is accepted only then), AUTO (the learned driver plays an auto, without the filter), HUMAN (our
driver drives, so a tap is refused with 1 while a stick is past 15%), REST (enabled, hands off: a
tap engages FSD) and FSD (engaged by the driver's own control). `fsd.goto` from HUMAN is a
go-to-then-stop trip behind the engage check (ack 6 when the first plan contacts something within
1.5 s or the filter has to replace or stop it), docking at rest on the target and handing back
with REACHED; while FSD drives it is an errand. `fsd.clear` and `fsd.stance` follow section 11.4;
the stance is stored and echoed and changes nothing yet. When an FSD stretch ends our driver
takes over (`--takeover fast|hold|button`), and after a hand-back the robot started, a stick
resting past the deadband is held at zero until it centres. `--scenario NAME` scripts taps,
takeovers, refusals and timeouts (`tap-goto`, `errand`, `takeovers`, `refusals`, `no-route`,
`covered`, `settle-timeout`, `safety-gave-up`, `auto`); the commands go out on the robot's own `/dash/cmd`.
`--game 2025` uses the 2025 field, `--teleop-clock 140` adds a practice countdown that runs while
enabled and holds while disabled, `--no-fsd-caps` (`caps` 10) and `--fault <name>` (see `--help`)
test the dashboard's failure handling (`planner-stops` ends FSD with INPUT_LOST). The contract lives in
`pwrdrive/dash_sim/contract.py`, FSD's rules in `fsd.py` (a pure calculator), the tracker in
`perception.py`.

`/dash/fsd/refusal` (section 9.6) carries every engage refused in HUMAN: a counter, the reason as
an ack code (1 not allowed now, 6 the engage check) and the source (0 the driver's own control,
1 `fsd.goto`, at its ack's timestamp). The counter is 1 for a boot's first refusal and wraps from
255 to 0; until then the topic is not published. A cancelled check, a replayed nonce, answers 2 to
5 and anything outside HUMAN publish nothing, and neither does `--no-fsd-caps`.

**Version 3 fails the engage check on most first plans on 2026.** From where the human-like
driver leaves the robot, a go-to-then-stop tap about 3 m away was refused on 18 of 36 tries, 16
of them because the filter had to stop or replace the plan to keep it off a structure; FSD's own
play from a random start was refused 14 times in 19. So the driver's own engage control skips the
check (a "should" in the spec) unless `--check-driver-engage` is given, or FSD stretches would
mostly not start.

`--stick` puts a person on our robot: the flightstick (10f5:7055, F2 firmware, PC mode) drives it
instead of the human-like driver. The stick takes FSD back by the takeover rule (15% for 100 ms,
50% at once), so `--takeover` and `--scenario` do not apply, and the cycle (default `HUMAN:3600`)
takes PARKED, AUTO and HUMAN only. The bindings are 2026Rebuilt's `SwerveMoveTeleop` on one
stick, field relative: forward is -axis 1, left -axis 0, counter-clockwise -axis 2 (the robot
turns with its left stick), and the driving deadband is the robot's 5%, rescaled to full
deflection as its `LocalMath.deadband` does (`--stick-deadband`). No button drives: on the robot
B5 and B6 (0-based 4 and 5) re-zero the driver-relative heading, which a field-relative sim has
no use for. FSD's takeover rule and no-drift latch read the raw stick, the latch with its own 8%
deadband. `--stick-forward-axis`, `--stick-strafe-axis` and `--stick-twist-axis` move an axis,
and `--stick-flip-forward`, `--stick-flip-strafe` and `--stick-flip-twist` negate one.

The trim wheel is FSD's own control, after Tesla's double press of the right scroll wheel. Its
press is button 14 (PWRUPCore's `SCROLLPRESS`). Two presses at most 0.45 s apart
(`--stick-double-press-s`) engage FSD's own play from HUMAN behind the engage check of a
`fsd.goto` from HUMAN: the sticks inside the takeover rule's input, FSD's inputs up, and the
first plan within `ENGAGE_CHECK_S` free of contact and of a safety replace or stop for 1.5 s. A
lone press does nothing. While FSD is engaged, or an engage check is pending, one press ends it
with `DRIVER_TAKEOVER` (or cancels the check), whatever started it, and a `fsd.goto` read in the
same loop is answered 1. Presses come in bursts, each within the window of the one before. A burst
that has cancelled cannot engage, and the presses right after a burst's own engage do not cancel
it, but any press cancels what the dashboard started, even between two presses. Both presses of
an engage must come from one unbroken stream of reports, the second no more than 100 ms ago; a
cancel counts however late it is read. The stick takes over at any time. With `--no-fsd-caps` the
wheel does nothing. A refused engage goes out on `/dash/fsd/refusal` with source 0 and
changes nothing else on NT; the reason in words goes to the log and, with `--record`, to
`debug/stick`. The dashboard's `fsd.goto` still engages a go-to-then-stop trip.
The switch bounces, so a press within 40 ms of the last release is not one.

Rolling the wheel sets the stance at any time, as `fsd.stance` does (0 again whenever the robot is
PARKED), by `--stick-stance-step` points a detent (5, so 40 detents from full defense to full
offense; negative reverses it). UP is defense. The wheel is an endless counter on axis 7 (the Dial,
`--stick-trim-axis`) that the stick itself miscounts: rolled DOWN it also counts backwards, the more
the faster. `pwrdrive/trim_wheel.py`, which the MuJoCo simulator's `--flightstick` uses too,
therefore reads a roll as strokes, which end after 120 ms without a change. A stroke is DOWN if at
least 30% of its changes are, whatever their sum. DOWN shows as it rolls; UP shows when the stroke
ends, or after 8 changes if none counted DOWN. A lost stick or 100 ms without a report ends the
stroke, and what the wheel did meanwhile is not counted. The stance is echoed on `/dash/fsd` and
changes nothing in how FSD drives on this branch. Version 3's own play, once engaged, ran 30 s from
each of 24 spots our human-like driver left it, with no crash and no end; the engage check refused
13 of those 24 starts, all for the safety filter stopping or replacing the first plan within 1.5 s.

A thread reads every report (`pwrdrive/dash_sim/stick.py`). Each 20 ms loop takes all of them at
once, so that axes and presses are of one moment, and drives by the newest, zero input if it is
older than 100 ms. That command goes to the robot every loop, as on the real one, and is what the
learned driver sees as the last action when FSD engages. The stick is opened
shared, so the dashboard reads it at the same time (on macOS hidapi seizes a device unless told
not to), and only read: nothing in the simulator can send it an output or feature report, as the
dashboard must stay the stick's only sender. Unplugged, the robot gets zero input, a line on
stderr says so, and the stick is tried every 0.5 s until reports come again.
`python -m pwrdrive.dash_sim.stick` prints the report rate, axes and buttons for 5 s.

```sh
uv run python -m pwrdrive.dash_sim --host 0.0.0.0 --stick
```

`--record PATH.wpilog` logs the run for replay, through ntcore's own entry data log: every `/dash`
topic and every `/.schema/struct:*` schema, each value at its NT timestamp (integer µs, the same
number a client reads as the value's server time), `/dash/cmd` as received and `/dash/ack` as
answered, and `NTConnection` for connects and disconnects. Entries are named as WPILib's
DataLogManager names them, `NT:` + the topic (`NT:/dash/motion`); an NT `int[]` is `int64[]` in
the log, and timestamps are as published, faults included (`stale-path`, `timestamps-x1000`).
Records need not be in timestamp order. AdvantageScope opens the file; `dash_sim.record.read(path)`
reads it back in Python.

```sh
uv run python -m pwrdrive.dash_sim --seed 1 --cycle PARKED:8,HUMAN:24,FSD:46,HUMAN:16 \
    --teleop-clock 140 --seconds 94 --record runs/dash_sim/sample_seed1.wpilog   # 94 s, 270 KB
```

**The learned driver crashes on the 2026 field; the safety filter stops it.** Version 3 was
trained on the 2025 field only. Among human-like robots (`python -m pwrdrive.dash_sim.measure
--episodes 2000`) it ends a trip in a crash this often on its own, with this simulator's
noise-free sensing (with training's sensor noise: 55.2% and 0.8%); the hand-written planner is
beside it:

| field | version 3 crashed | arrived | planner crashed |
|---|---|---|---|
| 2026 (`assets/field/rebuilt_2026_plan.toml`) | 54.5% | 44.7% | 5.6% |
| 2025 | 0.9% | 98.6% | 3.8% |

Most 2026 crashes are into the thin trench legs. So every command of the learned driver, in FSD
and in every `/dash/path` prediction, passes the safety filter (`pwrdrive.learned_driving.shield`,
on by default, `--no-shield` turns it off), and the path shown is the one followed. Each
decision it rolls the command forward through the drivetrain, the commands still in flight
included, then brakes; a command that would come within a margin of a structure, drive into an
opponent in a protected zone, push on toward a robot we are close to being called for pinning,
or hit a partner harder than 1.0 m/s is swapped for the closest one that does not (slower,
turned, the planner's route, or a stop). Other contact with robots never makes it step in.
Stuck, it lets the planner's route drive for 2 s; finding nothing safe for 3 s, it hands FSD back
to our human until FSD comes round again. With training's sensor noise and command delays,
2000 fresh trips per field (`python -m pwrdrive.learned_driving.shield_eval`, 95% intervals):

| field | driver | crashed | arrived | timed out | time to target |
|---|---|---|---|---|---|
| 2026 | version 3 | 55.9% [53.7, 58.1] | 43.2% [41.1, 45.4] | 0.9% | 4.05 s |
| 2026 | version 3 + filter | 1.2% [0.8, 1.8] | 86.0% [84.4, 87.5] | 12.8% | 6.58 s |
| 2026 | planner | 7.5% [6.5, 8.8] | 79.1% [77.3, 80.8] | 13.4% | 5.97 s |
| 2026 | planner + filter | 1.1% [0.7, 1.6] | 81.8% [80.0, 83.4] | 17.2% | 6.35 s |
| 2025 | version 3 | 0.9% [0.6, 1.4] | 98.6% [98.0, 99.0] | 0.5% | 4.58 s |
| 2025 | version 3 + filter | 0.0% [0.0, 0.2] | 99.1% [98.5, 99.4] | 0.9% | 4.89 s |

Times are over the trips that arrived; on trips both arrived on, the filter costs version 3
0.68 s on 2026 and 0.30 s on 2025. `--record` adds `debug/path_raw`, the plan without the filter,
with every `/dash/path` at its timestamp (empty with an empty path), `debug/intervention`, each
change of what the filter does (NONE, SLOWED, STEERED, FALLBACK_PLANNER, STOPPED, SAFETY_GAVE_UP),
`debug/strategy`, the strategist's decision as JSON twice a second while enabled (mode, mark,
reason, the values weighed and the stance from `fsd.stance`; shown, not yet driven), and
`dash/boot_id`; none is on NT.
`python -m pwrdrive.dash_sim.paths` counts plans that still predict contact and how far
consecutive plans disagree: in 16 min of FSD on 2026, 8.8% of the plans shown still touch a
structure somewhere in their 3 s (38.5% without the filter), with 1 crash against 102 without
it; consecutive plans disagree by 0.036 m on average (0.046 m without).

### Trenches, bumps and routes in time

Our drive base cannot cross a 2026 bump reliably (it may stick, high-centre or tip), so
`RobotParams.bump_crossable` is false and bumps are structures to our robot: in its routing, the
learned driver's route hint and progress reward, the planner, the safety filter and target
placement. In the simulator it high-centres on one for 3 s (`arena_kernel.BUMP_STUCK_*`, an
assumption). Every other robot crosses bumps at `field.OTHER_BUMP_MPS`, 1.5 m/s, also an
assumption until measured; `RobotParams.bump_max_mps` is ours if the mechanism changes. The
plan field (`assets/field/rebuilt_2026_plan.toml`) lists the bumps as `[[terrain]]` and the trench
openings as `[[passages]]`. Routing keeps its 0.70 m circle in the open, and through a passage
our footprint (0.914 m square, 3 cm a side, `field.LANE_CLEARANCE`) fits square-on, it drives a
lane. Route costs are seconds at top speed, written as metres at that speed, so a crossable
bump costs its slow crossing plus the braking and speeding up around it; on fields without
passages or bumps (2022-2025) routes are as before. In a passage the filter keeps 5 cm to the
faces instead of its growing margin, turns the robot square, and the planner keeps to the lane's
middle. A target another robot stands on is waited for beside it; a go-to-then-stop ends
NO_ROUTE only if it is still covered `GOTO_SETTLE_S` on.

`python -m pwrdrive.learned_driving.route_eval` measures 2000 fresh trips among human-like robots
(seeds from 400000 of "validation", training's sensing noise and delays, 95% intervals). "Before"
is the old routing and filter (`+legacy`); "as built" also leaves bumps out of the physics,
though the other robots still price them in their routes. On 2025, which has neither passages
nor bumps, outcomes with the old filter are identical to before the change on 300 fixed seeds:

| bumps | routing, filter | driver | arrived | timed out | crashed | median s | ratio median / p90 |
|---|---|---|---|---|---|---|---|
| none | as built | version 3 | 88.1% [86.6, 89.4] | 10.8% | 1.1% | 6.16 | 2.26 / 4.16 |
| none | as built | planner | 82.5% [80.8, 84.1] | 16.9% | 0.6% | 5.40 | 2.05 / 4.66 |
| closed | before | version 3 | 42.8% [40.6, 45.0] | 56.2% | 1.0% | 4.16 | 2.22 / 4.45 |
| closed | before | planner | 34.5% [32.5, 36.7] | 64.8% | 0.6% | 4.34 | 2.51 / 5.91 |
| closed | lanes, filter | version 3 | 89.5% [88.1, 90.8] | 8.5% | 2.0% | 7.29 | 2.38 / 3.89 |
| closed | lanes, old filter | version 3 | 82.1% [80.4, 83.7] | 15.6% | 2.3% | 7.15 | 2.46 / 3.95 |
| closed | lanes, filter | planner | 81.0% [79.2, 82.7] | 18.1% | 0.9% | 7.61 | 2.70 / 4.82 |
| 1.5 m/s | lanes, filter | version 3 | 88.2% [86.8, 89.6] | 10.4% | 1.3% | 6.46 | 2.30 / 4.03 |
| 1.5 m/s | lanes, filter | planner | 84.1% [82.4, 85.6] | 15.1% | 0.8% | 6.58 | 2.43 / 4.97 |

The ratio is trip time over the best possible: our robot alone, on its own route, at its top
speed and acceleration, slowing for corners and bumps. With bumps closed, version 3 behind the
filter goes through a trench on 68% of trips and fails to cross on 3% (64% before); its bumpers
touch a trench leg or wall, unpushed, on 16% of trench trips (the planner 5%), and other robots
push it onto a bump on 3.5%. Its arrived trips spend on average 2.2 s with the filter's planner
driving and 2.3 s being slowed or turned, against 2.9 s of best possible time; against a best
time that also gets past the other robots' recorded paths the median ratio is 2.27.

Retraining the learned driver for this: its progress reward is per metre of route cost, which is
now seconds of route time saved times the top speed, and its route hint runs through the trench
lanes and around closed bumps; it has never seen either. It should be trained with bumps closed,
on targets in and beyond trenches, with the reward in route seconds (`r_progress` divided by the
top speed to keep its scale), square to a passage before it enters, and ideally with the lanes in
its observation, so that the filter stops having to drive it there.

**Version 4** (`runs/learned_driving/v4/driver.npz`, `--driver` it) is version 3 trained on for
200 minutes, mostly on 2026 (`pwrdrive.learned_driving.train_2026`). Version 3 cut toward its
target and clipped the leg ends, which its rays from the robot's centre miss; version 4 also sees
how far its whole bumper can slide in each direction. On fresh seeds (`eval_2026`, noise-free,
among human-like robots, 95% intervals):

| field | v4 structure crash | v3 | v4 arrived | v3 | planner structure crash |
|---|---|---|---|---|---|
| 2026 | 1.3% [0.9, 1.9] | 54.8% [52.6, 57.0] | 97.6% | 44.6% | 5.5% |
| 2025 | 0.4% [0.2, 0.9] | 0.8% [0.5, 1.3] | 99.3% | 99.1% | 3.9% |
| dash sim 2026, taken over from our driver | 1.5% [0.7, 3.2] | 42.2% [37.5, 47.1] | 98.5% | 57.0% | - |

It touches alliance partners hard (over 1 m/s) more often than version 3, and it fails the plan's
pass rule by 0.4 points on one condition (2025 with scripted defenders: crashes counting fouls and
hard partner contact, 9.8% against 6.4%). The dashboard simulator still defaults to version 3.
Those partner numbers counted the contact point's normal speed, spin included, whoever brought
it; the arena now judges partner contact as the filter and the dashboard do (closing speed along
the line between the centres), and a hard contact is ours only when our robot brought at least
half of that speed.

**Version 5** (`runs/learned_driving/v5/driver.npz`) is version 4 trained on for 240 minutes
(`pwrdrive.learned_driving.train_v5`) on the 2026 field with the bumps closed and the trench lanes
open, as built and jittered, 30% of its targets in or past a trench, with 2025 and 2022-2024 kept
in the mix. It also sees casts that stop at closed bumps and the nearest lane. Rewards are in
route seconds at the robot's own top speed, less 1/s, with costs for structure touches, likely
fouls, running into teammates and for commands the safety filter would brake or turn
(`arena_kernel._filter_cost`). Fresh seeds (`eval_v5`, plan fixed before training), 2026, among
human-like robots with training's noise and delays, 2000 trips, 95% intervals:

| driver | arrived (reachable) | timed out | structure crash | crash incl. fouls, hard partner | trench-leg touch per trench trip | median time / best |
|---|---|---|---|---|---|---|
| version 5 | 96.5% [95.6, 97.2] | 3.4% | 0.1% [0.0, 0.4] | 2.1% [1.6, 2.8] | 4.4% [3.5, 5.6] | 1.92 [1.89, 1.95] |
| version 5 + filter | 94.5% [93.4, 95.4] | 5.3% | 0.2% [0.1, 0.5] | 3.2% [2.5, 4.1] | 3.6% [2.8, 4.7] | 2.04 [2.00, 2.07] |
| version 3 + filter | 87.6% [86.1, 89.0] | 10.3% | 2.0% [1.5, 2.7] | 7.3% [6.2, 8.5] | 15.9% [14.1, 17.9] | 2.36 [2.32, 2.43] |
| version 4 + filter | 86.0% [84.4, 87.5] | 11.9% | 2.1% [1.5, 2.8] | 8.0% [6.8, 9.2] | 16.5% [14.6, 18.6] | 2.47 [2.43, 2.51] |
| planner + filter | 79.8% [78.0, 81.5] | 19.5% | 0.7% [0.4, 1.2] | 4.2% [3.5, 5.2] | 6.7% [5.5, 8.1] | 2.65 [2.55, 2.74] |

The filter adds 0.06 s [0.04, 0.08] to version 5's median trip, but 64 timeouts against 25 it
removes, mostly where it hands a stuck robot to the planner, which then runs out of time; version 5
fails the plan's pass rule on those two counts (arrival with the filter at least 97%, no net added
timeouts) and passes the rest. On 2025 it arrives as often as version 4 (99.6% against 99.1%) but
takes longer (median ratio 1.79 against 1.65). Results: `runs/learned_driving/v5/eval/results.md`.

Version 5 now gets its own filter (`shield.LIGHT`, chosen by `shield.config_for` in `shield_eval`
and the dashboard). Of the trips the old filter turned into timeouts on validation seeds, half
were the planner driving: handed the robot after 4 s without progress, it was slower than
version 5 in traffic and could not hand back inside a trench. Restarting stalled trips from their
saved state shows the planner turns more of version 5's would-be arrivals into timeouts than it
rescues, at every trigger tried. Turning version 5 square near a passage also doubled its trench
touches. The light filter keeps margins of 0.03 m plus 0.02 m a second with no headway, leaves
the driver's turning alone until it steps in, gives the planner the robot only when the driver
keeps driving into structures or stands idle, and takes it back after 0.5 s of the driver's own
command passing or 1.5 s without the planner gaining 0.3 m. Versions 3 and 4 keep the default
filter, which they need (with the light one they hit structures twice as often). On 2000 trips
of seeds no run had used (`eval_v5 --at 100000 --guards "" +shield +before`):

| 2026 | arrived (reachable) | timed out | structure crash | trench-leg touch per trench trip | median time / best | filter timeouts +/- | filter adds s (median) |
|---|---|---|---|---|---|---|---|
| version 5 | 95.2% [94.2, 96.1] | 4.5% | 0.2% [0.1, 0.5] | 4.3% [3.4, 5.5] | 1.95 [1.92, 1.98] | | |
| version 5 + light filter | 95.3% [94.3, 96.1] | 4.5% | 0.2% [0.1, 0.5] | 1.2% [0.8, 1.9] | 1.95 [1.92, 1.98] | +18 / -19 | 0.00 [0.00, 0.00] |
| version 5 + old filter | 93.8% [92.7, 94.8] | 5.9% | 0.3% [0.1, 0.7] | 4.2% [3.2, 5.3] | 2.07 [2.03, 2.11] | +66 / -39 | 0.06 [0.04, 0.08] |

On 2025 the light filter arrives at 98.9% [98.3, 99.2] (old 99.0%, version 5 alone 99.2%).
`handoff_audit` sorts the trips a filter turns into timeouts by what held them up, and
`shield_latency` times single-row calls on replayed trips: p99 0.08 ms for the light filter, 0.13
to 0.19 ms for the old one. Results: `runs/learned_driving/shield_handoff/`.

The weights, `runs/learned_driving/v3/driver.npz`, are not in git (`runs/` is local). Ask the
repository's owner for the file, or make it with `pwrdrive.learned_driving.human_train` (`train`,
then `pick`), and point `--driver` at it if it lives elsewhere.

## Defense: points denied

Each game file under `pwrdrive/learned_driving/human_play/` has a `[scoring]` table from its
manual: points per visit to a score place by skill level (2022-2025), or FUEL shot while a robot
stands loaded at its hub (2026, the hubs taking turns in the four 25 s shifts). A score counts
only if the robot stays on its spot, slow and untouched, for the whole stop: a shove pauses the
stop and costs 0.5-1.5 s to line up again, a big one sends it back to the spot, and a robot
hindered for longer than its patience may try another place. Scoring is off unless asked for
(`human_sim --scored`, `play(scored=True)`); without it every fixed-seed match plays exactly as
before, which `tests/test_defense.py` holds the judged 2022-2024 matches to.

```sh
uv run python -m pwrdrive.learned_driving.defense_eval baseline --game 2026 --game 2025
uv run python -m pwrdrive.learned_driving.defense_eval realism   # 2022-2024 against the data
```

`baseline` plays full 3v3 matches in pairs on the same seeds and robots: red's slot 0 scores
(`none`), defends all match as the recorded defenders do (`human`), or is the hand-written
`shadow` (`pwrdrive/learned_driving/defense.py`): it marks the opponent with the most points per
second so far, stands 1.1 m goal-side of it on the way to where it last scored, pushes it off its
spot at 1.5 m/s at most, lets go of a pin at 2.0 s and stays 2 m off until the count is over,
never touches an opponent in a protected zone, keeps the 2025 one-defender cap and 2026's G419,
and changes mark every 4-12 s. `gentle` is the shadow that never pushes. 600 pairs per arm,
seed 20261221, 95% intervals; denial is the opponents' points without a defender minus with
one, cost is what our alliance scores less, fouls are the defender's, and the margin is denial
minus cost minus foul points:

| game | arm | their points | denied | cost to us | fouls | foul points | margin |
|---|---|---|---|---|---|---|---|
| 2026 | none | 157.3 | | | | | |
| 2026 | human | 121.5 | 35.7 [32.8, 38.7] | 40.9 | 3.16 | 28.3 | -33.4 [-38.4, -28.3] |
| 2026 | shadow | 108.4 | 48.8 [45.7, 52.0] | 43.9 | 2.08 | 13.2 | -8.2 [-13.4, -3.0] |
| 2026 | gentle | 116.3 | 41.0 [38.1, 43.9] | 44.6 | 1.20 | 8.0 | -11.6 [-16.7, -6.5] |
| 2025 | none | 80.7 | | | | | |
| 2025 | human | 67.7 | 13.0 [12.0, 14.1] | 20.2 | 4.50 | 23.4 | -30.6 [-32.8, -28.4] |
| 2025 | shadow | 72.7 | 7.9 [6.9, 9.0] | 22.3 | 1.77 | 7.2 | -21.6 [-23.4, -19.7] |
| 2025 | gentle | 73.1 | 7.6 [6.5, 8.7] | 22.0 | 1.54 | 7.3 | -21.8 [-23.6, -19.9] |

Pushing gives 16% [11, 21] of the shadow's denial in 2026 and 5% [-8, 16] in 2025, under the
design's 30% limit. With our pushing force 0.6 to 1.6 times a drawn robot's, the shadow denies
44.9 to 50.5 points in 2026 and 7.5 to 8.6 in 2025, with push shares of 11-18% and 5-16%. A pin
count keeps running while the robots are within 72 in, so letting go at 2.0 s leaves a second to
get that far: the shadow draws 2.06 pin fouls a match in 2026 and 0.86 in 2025; letting go at 1.0 s
it draws 0.95 fouls in either and denies 41.6 and 7.2. The 2025 zone fouls looked at were
opponents driving into it at the edge of their reef zone. The 2026 and 2025 scoring tables are
guesses from the manuals, with no recordings behind them.

`realism` holds 2022-2024 with scoring against the development `check` events nobody tuned on
(300 matches, seed 77). Median cycles move from 22.0, 30.2 and 26.1 s to 22.1, 30.5 and 26.4 s
(real 21.6, 28.2 and 18.0; 2024's slow crossings were there before), and the mean distance over
every measure from 0.320, 0.383 and 0.691 to 0.319, 0.389 and 0.703. Defended robots lose a
median 1.4, 0.7 and 1.8 s per encounter (real 0.9, 1.5 and 1.7). How often a hindered robot
tries another place could not be fitted: chances from 0 to 0.9 all land within the noise, so
the game files keep the guess of 0.2-0.6.

## Defense: the strategist

`pwrdrive/learned_driving/strategist.py` decides, for our robot, between offense (its own play:
drive to a scoring or pickup point) and defense (the shadow on one opponent), one at a time.
Twice a second it weighs a plan per opponent: drive there, defend until just in time to be back
for our hub (one spell at least, 15 s from now at most), drive back. The plan gains the
opponent's observed points per second of active hub times its active seconds while defended,
times the share the shadow denies (0.71 in 2026, 0.17 in 2025, from `defense_eval calibrate`)
and a sim-to-real discount of 0.5, less the fouls it draws; it costs what our robot would have
scored in the same time, fetching game pieces while our hub is off included. The slider
`offense` biases it: with w = offense / 100 it defends when (1 - w) gain > (1 + w) cost, and at
-100 or +100 it skips the comparison. A switch needs a 25% win on two evaluations in a row (one
after a slider move of 20), spells last 4-12 s on a mark, a mark left waits 3 s, an offense leg
within 3 s of its end is finished, an errand (`fsd.goto`, a climb) comes first, and a lead larger
than 1.5 times what the opponents can still score ends defending. Rules gate every stance: no
mark in its protected zone, no post that closes a 2026 pair's second passage, none across the
2025 line while a teammate is beyond it; at -100 our robot then holds a post on our side of the
centre line. Every parameter is in `StrategyConfig`, and every decision carries a reason and the
numbers: "defending 4: worth more (denies 1.9 in 15 s, scoring 0.0)", "offense: worth more
(defending 4 denies 0.7 in 5 s, scoring 2.6)", "holding a post: the one-defender cap: a teammate
is across the line".

The shadow now lets go of a pin after 1.0 s of the count, stays away until it has been 72 in
apart for the count's wait, picks its way out anew at every decision and away from any other
robot it lets go of, and keeps its bumpers 1.5 m from the edge of a zone that protects an
opponent (2025 reef and barge zones, the 2026 tower in the last 30 s). Played all match it draws
0.46 fouls in 2026 and 0.28 in 2025, against 2.08 and 1.77 before; `baseline` above no longer
gives its table.

```sh
uv run python -m pwrdrive.learned_driving.defense_eval strategy --matches 1000 --seed 20261222
uv run python -m pwrdrive.learned_driving.defense_eval calibrate --matches 600 --seed 7
```

Numba's on-disk cache does not notice a change to a function that a cached kernel calls from
another module, and runs the old one: after editing `defense`, `human_kernel` or `strategist`,
delete the `.nbi` and `.nbc` files under `pwrdrive/**/__pycache__/`.

`strategy` pairs 1000 full matches per arm on seeds no setting was chosen on. Our robot, red's
slot 0, plays offense alone, the shadow all match, or the strategist; it climbs at the same time
as in offense alone except under the shadow. The net margin is our alliance's points less
theirs less what our robot's fouls give them, per match; fouls are our robot's, offense's
accidental ones included; 95% intervals:

| game | arm | net margin | against offense | fouls | defending s (our hub off) | switches |
|---|---|---|---|---|---|---|
| 2026 | offense | -0.8 | | 0.08 | | |
| 2026 | shadow all match | -6.6 | -5.8 [-9.7, -2.0] | 0.46 | 140 (50) | |
| 2026 | strategist -100 | -5.9 | -5.2 [-8.8, -1.6] | 0.42 | 120 (50) | 2.0 |
| 2026 | strategist -50 | 12.3 | 13.0 [10.5, 15.6] | 0.23 | 35 (32) | 4.0 |
| 2026 | strategist 0 | 10.1 | 10.9 [8.4, 13.3] | 0.17 | 24 (24) | 3.2 |
| 2026 | strategist +50 | 9.0 | 9.8 [7.4, 12.2] | 0.18 | 20 (20) | 2.9 |
| 2026 | strategist +100 | -0.8 | 0.0, the same matches | 0.08 | 0 | 0 |
| 2026 | strategist 0, no discount | 11.1 | 11.9 [9.3, 14.4] | 0.23 | 31 (30) | 3.7 |
| 2025 | offense | -1.5 | | 0.21 | | |
| 2025 | shadow all match | -19.5 | -18.1 [-19.5, -16.7] | 0.28 | 135 | |
| 2025 | strategist -100 | -19.2 | -17.7 [-19.1, -16.4] | 0.39 | 113, a post 5 s | 2.0 |
| 2025 | strategist -50 to +100 | -1.5 | 0.0, the same matches | 0.21 | 0 | 0 |

In 2026 it defends only while our hub is off: in the shifts at 10-35 s and 60-85 s of teleop it
defends up to 74% of the time, and it leaves in the last 5 s before our hub comes back. In 2025
defense never pays: the reef zone protects opponents where they score, so the shadow played
all match denies 4.2 points and costs 22.2 of ours. Pushing gives 19% [8, 30] of the strategist's denial in 2026. With
every robot's hopper size, firing rate or accuracy 30% lower or higher than the game file
guesses, while the strategist keeps its own, it gains 6.9 to 14.1 points a match over offense
in 2026 (each interval above 5), and nothing changes in 2025.

## Defense: a learned skill (2026)

`pwrdrive/learned_driving/defense_skill.py` is a small network that can stand in for the shadow
inside the strategist's defense mode. Against one mark it picks a point (an anchor anywhere on
the way from the mark to where it was last seen scoring, plus up to 3 m along and across that
way) and a closing speed of 0 to 1.5 m/s. The shadow's shield drives there, so pin release,
protected zones and G419 stay masked, in training too. `defense_spells.py` plays spells of 4-12 s
on one mark inside full human-like matches, started while the mark's hub is active, from where
our own play left our robot or 1.5-8 m away, with our pushing force 0.6-1.6 times its kind's, and
counts the 8 s after each spell, since points only put off are not denied. The opponents are the
game file's human-like robots and never learn.

```sh
sh scripts/learned_driving/train_defense.sh 180 RUN [--mode vine]   # takes the GPU lock
uv run python -m pwrdrive.learned_driving.defense_spells --skill SKILL.npz --cases 4000
uv run python -m pwrdrive.learned_driving.defense_eval skill --game 2026 --skill SKILL.npz
uv run python -m pwrdrive.learned_driving.defense_eval stage3 --game 2026 --skill SKILL.npz \
    --matches 1000 --seed 20261224
uv run python -m pwrdrive.learned_driving.defense_video --skill SKILL.npz --out DIR
```

`defense_train.py` first copies the shadow, then improves it against a reward in points: minus
what the mark banks, minus 3 times each foul's manual value, half a point per second of a pin
count against us, 0.3 per metre the mark is pushed back, and crash costs. Two improvers are
there. PPO, rewarded against a twin world in which the shadow plays the same spell, and paired
branches (`--mode vine`): the same world twice on the same random stream, the action nudged one
way and the other for half a second, both played on 6 s. Independent plays of one spell differ by
about 8 points, paired branches by about 2. Numba's parallel loop drops a store at its index into
an array unpacked from a tuple argument and reads the stored value back in its place
(`scripts/numba_prange_tuple_store_repro.py`), which broke the branch copies while their code sat
in the loop; the per-world bodies are now plain functions, a test holds that an unnudged pair
plays the same world, and `tests/test_prange_equivalence.py` holds every parallel kernel to its
serial build. The twin's copy was never hit: given our robot's controller it plays the same world
to the bit, so what it adds is the spread of two plays with different defenders, noise and no
bias. Paired branches cut pin counts by about a third but gave up denial in whole matches
(0.65-0.69 against the shadow's 0.71, 600 matches); the skill kept is PPO iteration 60 from the
copy, rewarded against the twin, which held the shadow's denial with fewer fouls on the
selection seeds.
`runs/learned_driving/defense/stage3/skill.npz` holds it; `defense/stage3/video/` has spells
of it beside the shadow.

It does not beat the shadow. Spells, 4000 fresh cases (seed 20261223); both defenders let go of
pin counts before handing back to our own play, since 84% of the shadow's spell fouls were
called after the spell, in our own play:

| arm | denial share of spell and tail | denied per s of spell | fouls per s | pin count share | push share | crashes per 100 spells |
|---|---|---|---|---|---|---|
| shadow | 0.186 [0.167, 0.205] | 0.258 [0.229, 0.288] | 0.0047 | 0.177 | 0.26 [0.19, 0.33] | 193 [188, 199] |
| skill | 0.177 [0.158, 0.196] | 0.245 [0.216, 0.276] | 0.0031 | 0.148 | 0.23 [0.16, 0.31] | 201 [196, 207] |

Fouls per second include our own play in the tail; over offense alone they are 0.0032 and
0.0017. Played all match with the shadow's choice of marks, 1000 matches (seed 20261225), the
skill denies 0.667 [0.623, 0.713] of a marked robot's points as `calibrate` counts it, the
shadow 0.675 [0.635, 0.716], 0.39 points a match fewer [-1.47, 2.26]; fouls 0.0031 per second of
defending for both, push shares 0.25 and 0.26, and the skill crashes into structures 1.2 more
times a match [0.9, 1.6] (15.0 against 13.8). In the strategist, with its priors from
`calibrate` on seed 7 (denied 0.672, 0.0034 fouls per s), 1000 fresh matches (seed 20261224),
net margin against offense alone:

| stance | stage 2 (shadow) | skill | skill over stage 2 | fouls, stage 2 / skill |
|---|---|---|---|---|
| 0 | 7.4 [5.0, 9.8] | 7.6 [5.2, 10.0] | 0.2 [-2.2, 2.6] | 0.23 / 0.20 |
| -50 | 10.7 [8.1, 13.2] | 11.3 [8.8, 13.7] | 0.6 [-1.8, 3.0] | 0.30 / 0.23 |
| -100 | -8.7 [-12.3, -5.1] | -7.5 [-11.2, -3.8] | 1.2 [-1.2, 3.6] | 0.46 / 0.41 |

These seeds give stage 2 at 0 only 7.4 over offense, against 10.9 on stage 2's own seeds:
compare arms only on the same seeds. Pushing gives 26% [14, 37] of the skill's denial at 0. The
strategist's `release_first` (getting clear of a pin count before leaving defense) changes its
margin by -0.2 [-2.0, 1.6] and is off by default, so the strategist plays stage 2 exactly. In
2025 the skill denies 0.031 points per second of defending (the shadow 0.030), far below the
0.2 at which defense would pay there.

## Controls

### Keyboard (dev / fallback / 6th driver)

| Key | Action |
|---|---|
| **W A S D** | Translate (field-relative, holonomic) |
| **Q / E** | Rotate CCW / CW |
| **SPACE** | Intake — the **one** mechanism control. The robot has no hopper: an intaked ball flows through the "intestine" and **leaves out the turret** as soon as the indexer feeds. Shoot from outside your alliance zone and it still flies; G407 just means it does not count. |
| **X** | Extake / **Unclog** — reverse-eject the frontmost ball out the intake (clears a jam). |
| **F** | Fire. With `--fsd` or `--flightstick` (where it is button **A** of the stick) our robot takes balls in and shoots only while it is held; let go, it shoots what is still inside and stops, because it cannot store balls. From our own zone it shoots at our hub; from anywhere else it passes to our side, and where no pass is possible (behind a hub, under a trench, right at the line, too far away) it holds the balls until one is. A line above the robots panel says which and why. Self-driving fires by itself, by the same rule. Without those flags balls leave by themselves and F only matters with `shooting.manual_fire = true`. |
| **M** | Start the match (leave PRE-MATCH); after a match, restart it |
| **R** | Full reset — reseed back to PRE-MATCH (re-arms **M**; deterministic per seed) |
| **C** | Toggle the camera-feed side panel (needs meshes — `make assets`) |
| **H** / **?** | Toggle the keybinding + rules help overlay |
| **ESC** | Quit |

> **Heads-up:** during **AUTO** (the first 20 s after **M**) the default sandbox keeps
> YOU driving (`match.strict_auto_lockout = false`; the banner reads "AUTO — YOU DRIVE").
> With `strict_auto_lockout = true` (battleroom / FMS parity) driver control is gated off
> by design (DESIGN §4) — but your robot runs its **auton** (fires its preloads), it does
> not freeze. The HUD says so and counts down to TELEOP; control returns on its own.

### Gamepad (field-relative swerve — matches the real drive feel)

Default layout is the **real FRC 4765** driver mapping — **LEFT stick = rotate, RIGHT stick
= translate** (the FlightModule flight-stick convention). Flip it with
`controls.stick_layout = "standard"` (LEFT translate, RIGHT rotate) if you prefer the common
sim layout.

| Input | Action (`stick_layout = "4765"`, default) | Action (`"standard"`) |
|---|---|---|
| Left stick | **Rotate** (X: left = CCW / +ω) | Translate (field-relative) |
| Right stick | **Translate** (field-relative, holonomic — world-frame regardless of heading) | Rotate (X: left = CCW / +ω) |
| Right trigger **or** right bumper | Intake (the one mechanism control — auto-fire handles shooting) | ← same |
| Left trigger **or** left bumper | Manual-fire trigger (only with `shooting.manual_fire = true`) | ← same |
| X **or** B face button | Extake / Unclog | ← same |

Deadband (default 0.12, radial on the sticks) and expo (default 0.35, cubic) condition the
stick inputs. Xbox / Switch Pro / generic pads are auto-detected by name and mapped
per-family (they share the SDL GameController axis layout; face-button/trigger indices are
picked per type).

---

## Configuration

One TOML file is the single config root (DESIGN §7); defaults live in code
(`pwrdrive/config/models.py`) and the TOML overrides selectively. Anything you don't set
keeps its default, and the **full resolved config is written into every session header**,
so recordings are self-describing. Point at one with `--config path.toml`.

- [`configs/default.toml`](configs/default.toml) — a documented menu of every knob you'll
  actually reach for, all commented out (so it yields the code defaults). Start here.
- [`configs/battleroom.toml`](configs/battleroom.toml) — a complete, heavily-commented
  6-robot 3v3 setup with meshes + camera feeds on.
- [`configs/boxes.toml`](configs/boxes.toml),
  [`configs/battleroom-boxes.toml`](configs/battleroom-boxes.toml): one robot, or the
  battleroom's six, in box visuals and run as on a real field. Every robot is disabled until
  **M** starts the match, and ours stands still through AUTO. `--practice` allows driving
  before the match.

The tunables you'll touch most:

| Section | Key | What it does |
|---|---|---|
| top level | `seed` | Drives all model RNG; same seed+config+binaries → bit-exact re-sim (§3.1) |
| `[robot_params]` | `mass` | The most impactful contact knob (57 kg default; PathPlanner's 100 kg is a believed-wrong override) |
| `[robot_params]` | `wheel_cof`, `traction_cap_scale` | Push/defense authority: traction cap = μ·N |
| `[fuel]` | `restitution`, `sliding_friction`, `linear_damping` | Ball bounce / friction / coast-down feel |
| `[fuel]` | `depot_count`, `chute_count`, `preload`, `pool_size` | Staging layout & counts (preload is clamped to `mechanism.path_capacity`; budget uses the clamped value) |
| `[intake]` | `capture_rate`, `dwell_ticks` | How forgiving/fast capture is |
| `[mechanism]` | `path_capacity`, `transit_time`, `jam_*_rate`, `path_points`, `impact_min_force` | Flow-through "intestine": path size, transit, jam rates, the route through the robot, intake-impact threshold |
| `[our_shooter]` | `spinup_check`, `max_rate`, `max_accel`, `turret_offset`, `muzzle_radius` | Our robot's shooter as measured, instead of `[shooting]`'s and `[shooter]`'s |
| `[shooting]` | `manual_fire`, `policy`, `turret_offset`, `muzzle_radius`, `hub_opening_z`, `opening_radius`, `fire_rate` | Where the ball leaves from and what it has to hit. No validity gates — the robot code has none |
| `[controls]` | `stick_layout` | Gamepad sticks: `"4765"` (default, LEFT rotate / RIGHT translate) or `"standard"` |
| `[match]` | `practice_mode`, `practice_drive`, `strict_auto_lockout`, `event_tier` | PRE-MATCH gating; driving before the match (false = every robot disabled until M, `--practice` overrides); AUTO human lockout (false = sandbox driving, true = FMS parity); RP threshold row (Table 6-5) |
| `[[robots]]` | `control`, `auton`, `alliance`, `pad`, `start_pose` | Per-robot TELEOP source (`human`/`scripted`/`idle`), AUTO routine (`scripted:auton_shoot`/`idle`), color, controller slot, spawn |
| `[others]` | `strength` | How well the robots nobody drives play: 0 (the default) leaves it to their `control`, 0.5 a usual qualification match (set in `configs/fsd.toml` and `configs/battleroom-boxes.toml`), 1 strong. Above 0 each is a scorer, a feeder or a defender, by the seed. `--others 0.8` sets it for one run |
| `[render]` | `meshes`, `feeds_on`, `feed_fps` | Real CAD meshes + camera feeds vs. fast primitives |

Run `uv run pwrdrive run --help` for the CLI flags.

---

## Architecture map

Full design in [DESIGN.md](DESIGN.md); this is the file-level map.

```
pwrdrive/
  config/     # pydantic models + TOML loader; the single config root      (DESIGN §7)
  core/       # HEADLESS sim — MJCF assembly, Sim API, swerve, fuel FSM,    (DESIGN §3)
              #   intake, shooting, match FSM, scoring. Physics-API only.
  assets/     # GLB→OBJ mesh conversion + MJCF generation; build cache      (DESIGN §1, §5)
  render/     # offscreen renderers over core State: top-down ortho, feeds  (DESIGN §5)
  others/     # drivers of the other robots: roles, habits, one kernel for all
  control/    # control sources: keyboard, HID hot-plug, scripted           (DESIGN §4)
  record/     # session recording/replay: Parquet writer/reader + schema    (DESIGN §6)
  app/        # the sandbox: window, HUD, realtime loop, CLI, replay
assets/field/ # field geometry (rebuilt_2026.toml) + WPILib AprilTag map
configs/      # checked-in run configs
scripts/      # perf gates + the Linux headless proof driver
tests/        # purity, determinism, field-sanity, scoring, record, … contracts
```

**Perception-in-the-loop:** `pwrdrive/{perception,fakerobot}` + `infra/pis` close the loop —
sim cameras → the team's REAL april-servers + pos-extrapolator on 3 emulated Pis → NT `Global/pose`
(`uv run pwrdrive run --perception`). Operator's guide: [docs/USING_PERCEPTION.md](docs/USING_PERCEPTION.md).

**Core-purity rule (DESIGN §3.0):** `pwrdrive/core` touches only the MuJoCo physics API —
no GL, no rendering, no pygame. `render`/`control`/`app`/`record` import `core`, never the
reverse. This is *enforced* (not asserted) by `tests/test_purity.py`
(`make headless-test`, with `MUJOCO_GL=disable`), and proven end-to-end on a plain Linux
container without GL libraries by `make linux-proof` (see [docs/linux_headless_proof.md](docs/linux_headless_proof.md)).

---

## Performance notes

Rendering is decoupled from physics (DESIGN §5, `pwrdrive/render/pipeline.py`): the 50 Hz
physics loop publishes latest-wins state snapshots and never waits on a renderer; the
top-down view (+HUD) and the 4 camera feeds render on worker threads with their own
offscreen GL contexts (macOS CGL — thread-safe offscreen, no main-thread GL constraint).
Measured on the target M3 Max with the full meshed 6-robot + 504-fuel battleroom scene
(`make perf`, or `uv run python scripts/step5_perf.py`):

| metric | measured | target |
|---|---|---|
| physics, flat-out, full rendering active | ~2.9× realtime | ≥ 1.5× |
| physics tick cost in the paced app loop | ~7.5 ms mean / ~9 ms p95 | 20 ms budget |
| top-down view | ~44 fps rendered / display blit-capped at 50 | 60 target, 30 floor |
| camera feeds (4×, 800×600) | ~24 fps each | 24 target, ~10 floor |
| top-down input-to-screen latency | ~60 ms ballpark | — |

The binding constraint is the ~16 ms fixed cost of each offscreen `Renderer.render` (GL
draw + readback; scene rebuild via `update_scene` is negligible). Offscreen renders
parallelize across threads (~2× at 2 contexts, ~2.4× at 3), which is what buys the feed
rates; the top-down view saturates its worker at ~44 fps. Lower `render.feed_fps` in config
to trade feed freshness for top-down fps (DESIGN allows feeds at 20–30 fps). Determinism is
unaffected by rendering on/off/slow — workers get read-only snapshot copies, never the live
`MjData` (`tests/test_render_pipeline.py`).

---

## Known limitations (v1)

Honest list of the modeling shortcuts and open items. None block the definition of done;
each has a documented rationale and, where relevant, is flagged for Adam.

- **The launch elevation is the one number in the shot that is assumed.** Everything else
  comes from the robot code or the manual: the turret pivot and hood radius are CAD, the
  flywheel setpoint is `ShooterConstants.DistanceFromTargetToVelocity`, the feed gates are
  `ContinuousShooter.java:115-120`, the target is the manual's 41.7 in opening at 72 in.
  `TurretConstants.kTurretTheta`'s 45° is dead code in the robot (its only reader sits in a
  `@SuppressWarnings("unused")` method and a commented-out block) and cannot reach a 1.83 m
  top opening from under 2.86 m, which would make the near-hub half of the alliance zone
  unscoreable. The sim launches at 60° and says so — see `core/ballistics.py`. Relatedly,
  the team's 135 RPM/m range regression is ~2.5x too shallow to be a fixed-geometry
  launcher at all; the sim treats it as the calibration it is and models only deviation
  from setpoint.
- **CAD-vs-manual field element offset.** Where the field GLB and manual dimensions
  disagree, the sim commits to the manual dims for colliders. Notably the BUMP footprint:
  the manual's 1.128 m depth is geometrically inconsistent with two full 15° ramps to the
  0.16537 m crest, so the sim models the angle + height exactly and lets the footprint be
  ~1.335 m (see `assets/field/rebuilt_2026.toml`).
- **Ball roll uses a viscous tail, not true Coulomb rolling resistance.** The cheap model
  (condim-3 + linear damping on the ball's linear DOFs, tuned to ~3.5 m coast from 2 m/s)
  is used because true condim-6 rolling friction ~doubles solver cost at 500 balls and
  busts the realtime gate (349 vs 725 steps/s measured). Config can switch to the physical
  model (`fuel.condim = 6`) at a performance cost.
- **Top-down ~44 fps ceiling with meshes + feeds.** With the full meshed scene and 4
  camera feeds active, the top-down view saturates its render worker at ~44 fps (blit-capped
  at the 50 Hz loop); the 60 fps target is met only with feeds off / lighter scenes. Lower
  `render.feed_fps` to buy top-down headroom.
- **Camera mount heights/pitch are CAD-derived with a pitch-0 assumption.** Real mount
  heights and pitch are unknown; v1 estimates heights from the robot GLB and assumes level
  (pitch 0). Getting measured values from Adam/CAD would make the feeds faithful (DESIGN §5, §10).
- **Robot mass (57 kg) is pending Adam's measurement.** Mass drives every contact behavior
  the DoD cares about. 57 kg is the FRC-class default; PathPlanner's 100.089 kg is available
  as an override but believed wrong (DESIGN §3.4). Confirm the real weight (with battery +
  bumpers).
- **Determinism is same-machine, not cross-platform.** Bit-exact re-simulation is guaranteed
  for a fixed (seed, config, binary versions) on the same machine — not across architectures
  (DESIGN §3.1).
- **Out of scope for v1** (architected as additive, not built): RL/BC training, networking,
  other teams' robot library, perception/detection outputs, climber mechanics, SITL,
  alliance-station POV windows, multi-monitor output.

## License

MIT, see LICENSE.
