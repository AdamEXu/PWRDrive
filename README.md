# PWRDrive

A simulator of FRC team 4765's robot in the 2026 game, **REBUILT**. Up to six robots play a match
with real ball physics in MuJoCo, and you drive one of them with a keyboard, a game controller or a
flightstick.

![Four robots among hundreds of yellow balls on the REBUILT field: our blue robot takes in balls in front while passed balls fly toward the blue hub](docs/img/readme/match.webp)

*Our robot (front) passes balls to its own side while two partners and an opponent work the middle.*

It also has:

- **Self-driving** for our robot (`--fsd`), by a learned strategist or a hand-written planner.
- **Other robots** that score, feed and defend, at a strength you set.
- **The team dashboard's data** over NT4, from this simulator (`--dash`) or from a lighter 2D one
  with a learned driver ([Dashboard simulator](#dashboard-simulator)).
- **Perception in the loop**: rendered camera frames go through the team's real AprilTag and pose
  code on three emulated Pis (`--perception`, [guide](docs/USING_PERCEPTION.md)).
- **Recording and replay** of whole sessions.
- **Fast 2D simulators** for training: driving matched to MuJoCo
  ([docs/sim2d_from_mujoco.md](docs/sim2d_from_mujoco.md)), whole matches with balls
  (`pwrdrive/sim2d/match.py`), and an older one ([docs/sim2d.md](docs/sim2d.md)).

The physics core runs without a display and is deterministic.

## Quickstart

You need [uv](https://docs.astral.sh/uv/); it installs Python 3.12 if it is missing.

```sh
uv sync

# six robots, flightstick, dashboard data and self-driving
uv run pwrdrive run --config configs/battleroom-boxes.toml --flightstick --dash --fsd

uv run pwrdrive run                      # one robot, keyboard or game controller
uv run pwrdrive run --fsd                # six robots, self-driving on by itself
uv run pwrdrive run --help               # all flags
```

With `configs/battleroom-boxes.toml` every robot is disabled until you press **M**, and ours stands
still through the 20 s of AUTO. You can drive, or turn on self-driving, once TELEOP starts. Add
`--practice` to drive before the match. Without the flightstick plugged in, the keyboard drives.

| Flag | What it does |
|---|---|
| `--config PATH` | Settings file, see [Configuration](#configuration) |
| `--flightstick` | Drive with the flightstick (USB `10f5:7055`, PC mode); game controllers are ignored |
| `--fsd` | Allow self-driving, [by v4 or by the planner](#who-drives). Without `--config` the match starts at once with it on |
| `--strategist handwritten` | With `--fsd`: the hand-written planner drives instead of the learned strategist (`v4`, the default) |
| `--strategist v4.0` | With `--fsd`: v4 as it was before v4.1, to compare |
| `--strategist-files DIR` | Where v4's `policy.npz` and `driver.npz` are, if not in `~/.local/share/pwrdrive/strategist/v4` |
| `--dash` | Publish the dashboard's `/dash` topics on NT4, port 5810 |
| `--nt` | Only publish the robot's state on NT4, for AdvantageScope |
| `--others 0.8` | How well the other robots play, from 0 (nearly idle) to 1 (strong) |
| `--view driver` | See the field from the driver station instead of from above |
| `--practice` | Drive before the match also where the config forbids it |
| `--auto-start` | Start the match without pressing M |
| `--record [PATH]` | Record the session |

![The field seen from behind the blue alliance wall, with score, clock, hub status and robot list on screen](docs/img/readme/driver-view.webp)

*`--view driver`: the match as seen from the blue driver station, here with self-driving on.*

**CAD visuals and camera feeds** need a mesh cache that `make assets` builds once. The CAD files
(GLB) it reads are not in this repo; `uv run python -m pwrdrive.assets.pipeline --help` lists the
options for their paths. Without the cache the app draws boxes and has no camera feeds.

![The whole field from straight above, with six CAD robots among the balls](docs/img/readme/field-from-above.webp)

*The default view with CAD meshes, on-screen display left out.*

**Without a window**, `uv run pwrdrive run --frames 60 --headless --out frames` runs 60 ticks and
saves pictures.

**Tests**: `uv run pytest`. A few need the CAD meshes or depth model weights, which are not in the
repo, and crash without them ([#8](https://github.com/AdamEXu/PWRDrive/issues/8)). `make help` lists
the other development tasks.

## Controls

### Keyboard

| Key | Action |
|---|---|
| **M** | Start the match, or restart it once it is over |
| **T** | Self-driving on / off (with `--fsd`) |
| **R** | Reset to before the match |
| **H** or **?** | Show or hide the help |
| **C** | Show or hide the camera feeds (needs the CAD meshes) |
| **ESC** | Quit |
| **W A S D** | Drive, relative to the field: W is always toward the red wall |
| **Q / E** or **left / right arrow** | Turn left / right |
| **SPACE** | Intake on / off (press once for each) |
| **F** | Fire while held (with `--fsd` or `--flightstick`) |
| **X** | Unclog: push balls back out of the intake while held |
| **Z** | Stow the intake while held |

### Flightstick

| Input | Action |
|---|---|
| Push / pull, left / right | Drive, as seen from your own alliance wall |
| Twist | Turn |
| **TRIGGER** | Intake while held |
| **A** | Fire while held |
| **B17** | Unclog while held |
| **Y** | Stow the intake while held |
| Trim wheel, two quick presses | Self-driving on (with `--fsd`) |
| Trim wheel, one press | Self-driving off |
| Trim wheel, roll | Offense / defense stance: shown, but changes nothing yet |

`uv run python -m pwrdrive.control.flightstick` shows the stick's axes and buttons live.

### Self-driving

Turn it on with **T**, two presses of the trim wheel within 0.45 s, or the dashboard. Turn it off
with **T**, one press, the dashboard, or by driving: the stick takes over at 50% deflection at once,
or above 15% after 0.1 s, and any drive key or controller stick at once. It is refused while the
robot is disabled, during its AUTO routine, and when the robot has tipped over.

![Top-down view with a cyan line from our robot through the trench to the next balls, and a status bar saying what self-driving is doing](docs/img/readme/self-driving.webp)

*Self-driving shows its planned path (cyan), its next stop (the planner: the next two), and what it
is doing and why.*

#### Who drives

- **v4**, a learned strategist, is the default. It chooses where to go, and a learned driver takes
  the robot there. Its two files, `policy.npz` and `driver.npz`, are not published. The version that
  drives is v4.1; `--strategist v4.0` runs the one before it, [see below](#v41-against-v40).
- **The hand-written planner** drives with `--strategist handwritten`. It also drives, and the app
  says why in one line, when v4's files are missing or not the tested ones, or when the config has
  another field, another number of robots or a robot that v4 does not know. Trips to a point that the
  dashboard asks for are always the planner's.

| Command | Driver | Settings |
|---|---|---|
| `--fsd` | v4.1 | `configs/battleroom-v4.toml`, what v4 was tested with |
| `--fsd --strategist v4.0` | v4.0 | `configs/battleroom-v4.toml` |
| `--fsd` without v4's files | planner | `configs/fsd.toml` |
| `--fsd --strategist handwritten` | planner | `configs/fsd.toml` |
| `--fsd --config FILE` | v4 if it can, else the planner | `FILE`, as written |

To press M yourself and drive with the stick on the settings v4 was tested with, use
`--config configs/battleroom-v4.toml --flightstick --dash --fsd`.

Without `--config` the match starts at once and self-driving turns itself on: with `fsd.toml` in the
first moment, with `battleroom-v4.toml` after the 20 s of AUTO, in which our robot stands still.

**How good v4 is** has been measured only in this simulator, never on a real robot, and always with
the settings of `battleroom-v4.toml`. Each pair is two whole matches with the same seed and place,
one with each of the two drivers compared.

##### v4.1 against v4.0

v4.1 is v4.0 with a slower map of the balls: a new camera image replaces a quarter of what the map
holds in a cell, not half. The two files are the same, and v4 was not trained again: it was trained
with the faster map. 360 pairs in MuJoCo, with the nine marks to pass set before the test; it passed
all nine:

| A match, in MuJoCo | v4.1 | v4.0 | Difference (95% interval) |
|---|---|---|---|
| Lead over the other alliance, points | 61.6 | 57.9 | +3.7 (+0.6 to +6.8) |
| **Structure touches** | 9.51 | 8.76 | **+0.74 (+0.34 to +1.16)** |
| Robot contacts | 7.67 | 7.79 | -0.13 (-0.56 to +0.32) |
| Hard hits | 1.09 | 1.09 | -0.01 (-0.16 to +0.15) |
| Hard intake hits | 0.89 | 0.88 | +0.01 (-0.13 to +0.14) |
| Penalties, all 360 matches | 4 | 6 | |

- It touches structures 8.5% more often. That is a real rise, inside the 20% that the marks allowed.
- There were no illegal shots, tips or broken intakes with either.
- An earlier 120 pairs in MuJoCo gave a lead of +2.3 (-3.3 to +7.8), which alone shows nothing.
- 900 pairs in the 2D simulator gave +4.8 (+2.9 to +6.9), but also 0.18 more hard hits a match
  (+0.09 to +0.28), which MuJoCo did not show.

##### v4.0 against the planner

v4.1 has not been played against the planner: all that follows is of v4.0.

**Against the planner as `--fsd` runs it**, which knows exactly where every robot and ball is, v4.0
scores more but hits harder:

| | v4.0 | planner |
|---|---|---|
| v4.0's lead, points a match, 120 pairs in MuJoCo (95% interval) | +8.6 (3.5 to 13.5) | |
| v4.0's lead, points a match, 400 pairs in 2D (95% interval) | +8.9 (6.1 to 11.7) | |
| Hard hits, 120 matches in MuJoCo | 143 | 45 |
| Hard intake hits | 97 | 45 |
| Structure touches | 1097 | 672 |
| Penalties | 1 | 1 |
| Broken intakes | 1 | 0 |

The MuJoCo test was extended from 60 to 120 pairs under a rule written beforehand; the first 60 gave
+5.4 (-2.3 to 12.5). The two were not compared with the settings of `fsd.toml`, the default before v4.

**Against the planner told only what v4.0 is told**, which is not how `--fsd` runs it, so these leads
do not say how much better than the planner of `--fsd` v4.0 is. 180 pairs each, in MuJoCo:

| Test | Code | Seeds | v4.0's lead over it, points a match (95% interval) | Wins of 180, v4.0 / planner | Rule set before the test |
|---|---|---|---|---|---|
| Earlier | `ef2c1fa`, an earlier version that is not published | 1003249-1003428 | 19.1 (13.8 to 24.3) | 174 / 164 | passed, 9 of 9 marks |
| Latest | `7038862`, main | 1003600-1003779 | 17.7 (13.3 to 22.0) | 178 / 165 | **failed**, 8 of 9 marks |

The latest test failed on broken intakes: one with v4.0, none with the planner. One case is too few to
show a real difference, but by the rule as written the test failed. v4.0 had driven into its own
partner, which stood in the gap between the two front cameras. This is not fixed: v4 can hit a
partner that it does not see.

v4 has not been tested with the settings of `battleroom-boxes.toml`: the older field, a faster feed,
exact shots and no delay.

### Game controllers

Xbox, Switch Pro and generic pads can be plugged in before or during a session, up to five. Each
drives one robot with `control = "human"`. When one is unplugged, the keyboard takes over the first
human robot without a pad and any others stand still.

| Input | Action |
|---|---|
| Left stick / right stick | Drive / turn (`controls.stick_layout = "4765"` swaps them, as on the real robot) |
| Right trigger or bumper | Intake on / off |
| Left trigger or bumper | Fire (with `--fsd`) |
| Xbox **X** or **B**, Switch **Y** or **A** | Unclog |
| Xbox **Y**, Switch **X** | Stow the intake while held |

### Shooting

Our robot cannot store balls: what it takes in goes through and out of the turret. Without `--fsd`
or `--flightstick`, balls leave by themselves once the wheels and turret are ready. With either
flag, our robot takes balls in and shoots only while you hold fire; let go and it shoots what is
still inside and stops. It then shoots at our hub from our own zone and passes to our side from
elsewhere, or holds the ball if neither is possible. A line on screen says which and why.
Self-driving fires by itself.

![Clip: our robot drives through a pile of balls, takes them in at the front and shoots them out of the turret](docs/img/readme/intake-and-pass.webp)

*Balls go in at the front, through the robot and out of the turret.*

## Configuration

One TOML file sets everything. Anything left out keeps its default from
[`pwrdrive/config/models.py`](pwrdrive/config/models.py).

| File | What it is |
|---|---|
| [`default.toml`](configs/default.toml) | The common settings, commented out. Start here |
| [`battleroom-boxes.toml`](configs/battleroom-boxes.toml) | Six robots drawn as boxes, run as on a real field |
| [`battleroom.toml`](configs/battleroom.toml) | Six robots with CAD meshes and camera feeds |
| [`boxes.toml`](configs/boxes.toml) | One robot drawn as a box, run as on a real field |
| [`fsd.toml`](configs/fsd.toml) | What `--fsd` uses on its own when the hand-written planner drives |
| [`battleroom-v4.toml`](configs/battleroom-v4.toml) | What `--fsd` uses on its own when v4 drives: the field and the robot it was tested with, [see below](#a-robot-closer-to-the-real-one) |

Settings you are most likely to change:

| Section | Key | What it does |
|---|---|---|
| top level | `seed` | Same seed, config and package versions on the same machine: same match |
| `[match]` | `practice_drive` | Whether you can drive before the match |
| `[match]` | `strict_auto_lockout` | `true`: AUTO runs each robot's routine, as on a real field. `false` (default): you keep driving |
| `[others]` | `strength` | As `--others`. At 0 (default) each robot follows its own `control` |
| `[[robots]]` | `control`, `auton`, `alliance`, `pad`, `start_pose` | One entry per robot |
| `[robot_params]` | `mass`, `wheel_cof` | Weight and grip, which decide pushing |
| `[fuel]` | `restitution`, `linear_damping`, `preload` | Bounce, rolling, and balls at the start (at most 3 fit in a robot) |
| `[render]` | `meshes`, `feeds_on`, `feed_fps` | CAD meshes and camera feeds. If `meshes` is not set, it is on when the mesh cache exists |

### A robot closer to the real one

By default our robot shoots exactly where it aims, takes in every ball and answers the stick within
20 ms. `configs/battleroom-v4.toml` makes it more like a real one: 2.5 balls a second, scattered
shots (those of the other five robots too), one ball in ten bouncing off the intake, and 60 ms from
a command to the wheels. This is the robot that v4 was tested with. It is the same whoever drives,
so the robot also follows your stick 40 ms later than with the other files. The settings are
`[our_intake] turret_feed` and `[handicaps]`; every other file leaves `[handicaps]` off.

## Recording and replay

```sh
uv run pwrdrive run --record             # sessions/<time>_<seed>.parquet, or give a path
uv run pwrdrive replay sessions/<file>.parquet
```

A recording holds the full state and controls at 50 Hz and the config, so it can be simulated again
as well as watched. In the replay, SPACE plays or pauses, left / right step one tick, up / down jump
1 s, and `[` / `]` change the speed. Format: [docs/recording_schema.md](docs/recording_schema.md).

## Dashboard simulator

A fake robot for working on the team dashboard (`PinewoodRobotics/dashboard`, app `apps/comp-gpui`)
without the 3D simulator. It publishes the `/dash/*` topics (dash/1.3) from a 2D match with five
human-like robots, while our robot switches between a human-like driver and a learned one.

```sh
uv run python -m pwrdrive.dash_sim            # 127.0.0.1:5810; then: comp-gpui --nt-host=127.0.0.1
uv run python -m pwrdrive.dash_sim --stick    # drive our robot with the flightstick
uv run python -m pwrdrive.dash_sim --record runs/dash_sim/run.wpilog
```

It needs the learned driver's weights, `runs/learned_driving/v3/driver.npz`, which are not in git.
Ask the maintainer for the file, or train one with `pwrdrive.learned_driving.human_train` (`train`,
then `pick`). `--driver PATH` uses another file.

Details: [docs/dash_sim.md](docs/dash_sim.md) for its modes, scenarios, faults and logs, and
[docs/learned_driving.md](docs/learned_driving.md) for the learned driver, its safety filter and
their measured results. [docs/defense.md](docs/defense.md) has the strategist and what defense gains.

## Code map

```
pwrdrive/
  core/             # the 3D simulation: robots, balls, scoring, match. No display code
  dynamics/         # swerve, battery and intake-arm models shared by the 3D and 2D simulators
  config/           # settings and the TOML loader
  control/          # keyboard, game controllers, flightstick, scripted routines
  fsd/              # self-driving in the 3D simulator
  others/           # drivers of the other robots
  render/           # top-down view, driver view, camera feeds, HUD
  app/              # window, main loop, command line, replay
  record/           # session recording
  assets/           # CAD mesh conversion
  fakerobot/        # NT4 server: robot state and the /dash topics
  perception/       # camera export, tag, ball, robot and depth detection
  belief/           # tracking of what the cameras saw
  fuel_map/         # heatmap of balls on the floor, from camera images or simulated
  dash_sim/         # dashboard simulator
  learned_driving/  # learned driver, human-like robots, safety filter, training
  sim2d/            # batched 2D simulators, whole matches included
  simref/           # reference runs from MuJoCo that grade another simulator
assets/field/       # field geometry: rebuilt_2026.toml (the default) and rebuilt_2026_v2.toml (corrected)
infra/pis/          # the emulated Pis
```

`core` must run without a display: `tests/test_purity.py` checks this, and `make linux-proof` runs it
in a Linux container without graphics libraries.

More to read: [DESIGN.md](DESIGN.md) and [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) (written for
version 1), [docs/ground_truth/](docs/ground_truth/) for game and robot facts, and
[FIRST's game manual](https://firstfrc.blob.core.windows.net/frc2026/Manual/2026GameManual.pdf).

## Known limitations

**Assumed, not measured**

- **Launch angle.** Shots leave at 60 degrees, because neither the robot code nor any log says what
  the real angle is (`pwrdrive/core/ballistics.py`).
- **Robot weight.** 57 kg is a guess; the robot has not been weighed. Pushing, grip and impacts all
  depend on it.
- **Our intake.** Its speeds, forces and jam rates are assumed or come from other teams' robots
  ([docs/our_intake.md](docs/our_intake.md)).
- **Bumps.** Nothing about crossing a bump has been checked on a real one
  ([docs/bump_terrain.md](docs/bump_terrain.md)). Robots can hang on the crest
  ([#15](https://github.com/AdamEXu/PWRDrive/issues/15)).
- **Cameras.** Mount heights come from CAD, which has three camera plates for four cameras, and all
  cameras are taken to be level.

**Simplified**

- **Field shapes.** On the default field the bumps are 1.335 m long instead of 1.128 m, the towers are
  solid blocks and a ball can score through the side of the hub. `field_file = "assets/field/rebuilt_2026_v2.toml"`
  in a config gives the field with the official sizes, which `battleroom-v4.toml` uses.
- **Rolling balls** slow down by damping instead of real rolling friction, which was about twice as
  slow to simulate. `fuel.condim = 6` turns on the real one.
- **Climbing** is not simulated.
- **Repeatability** holds on one machine, not between different ones.

**Known bugs**

- CAD meshes change the physics, so a match with them plays out differently than with boxes
  ([#6](https://github.com/AdamEXu/PWRDrive/issues/6)).
- The top-down view is slow with CAD meshes: one frame takes about 44 ms
  ([#7](https://github.com/AdamEXu/PWRDrive/issues/7)).
- With `strict_auto_lockout`, the driver's command still acts on the first two ticks of AUTO
  ([#4](https://github.com/AdamEXu/PWRDrive/issues/4)).
- On the default field, the alliance wall stands in front of the OUTPOST, so robots touch the wall
  first
  ([#5](https://github.com/AdamEXu/PWRDrive/issues/5)).
- The robot does not fire while turning at 3 rad/s or more
  ([#14](https://github.com/AdamEXu/PWRDrive/issues/14)).
- Self-driving can meet oncoming robots head-on in a trench
  ([#13](https://github.com/AdamEXu/PWRDrive/issues/13)).
- One robot seen by two cameras can be listed twice
  ([#3](https://github.com/AdamEXu/PWRDrive/issues/3)).
- The depth fit can be badly wrong next to a robot and still report success. Only scripts and tests
  use it ([#9](https://github.com/AdamEXu/PWRDrive/issues/9)).
- The 2D simulator drifts from the 3D one with command delay and jitter
  ([#16](https://github.com/AdamEXu/PWRDrive/issues/16)).

## License

MIT, see [LICENSE](LICENSE).
