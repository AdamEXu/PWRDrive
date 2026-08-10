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
- **Shots always talk back.** **F** fires only from inside YOUR alliance zone (G407):
  a refused shot prints its reason on the HUD (out of zone / no line of sight / out of
  range), a fired shot shows a muzzle flash + a tracer to the hub, and a scoring arrival
  pulses the hub and flashes the score.
- **Camera feeds need meshes.** `uv run pwrdrive run` **auto-enables real CAD meshes +
  camera feeds when the build cache is present** (run `make assets` once to build it). Toggle
  the feed panel with **C**. Without the build cache the app falls back to fast primitive
  shapes and prints a one-line notice — feeds are unavailable until you `make assets`. An
  explicit `render.meshes` in your config always wins over the auto-detect.
- **Restart** the match with **R** (full reset back to PRE-MATCH — deterministic for a fixed
  seed) or, once a match is over, **M** to run it again.

Headless / CI-friendly path (no window, saves PNG frames — lets a non-GUI host verify the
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

## Controls

### Keyboard (dev / fallback / 6th driver)

| Key | Action |
|---|---|
| **W A S D** | Translate (field-relative, holonomic) |
| **Q / E** | Rotate CCW / CW |
| **SPACE** | Intake — the **one** mechanism control. The robot has no hopper: an intaked ball flows through the "intestine" and **auto-fires** out the turret when it reaches the end (in your alliance zone with LOS to your hub; otherwise it dribbles out). |
| **X** | Extake / **Unclog** — reverse-eject the frontmost ball out the intake (clears a jam). |
| **F** | Manual-fire trigger — only does anything for a robot with `shooting.manual_fire = true`; with the default **auto-fire** it is ignored. |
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

The tunables you'll touch most:

| Section | Key | What it does |
|---|---|---|
| top level | `seed` | Drives all model RNG; same seed+config+binaries → bit-exact re-sim (§3.1) |
| `[robot_params]` | `mass` | The most impactful contact knob (57 kg default; PathPlanner's 100 kg is a believed-wrong override) |
| `[robot_params]` | `wheel_cof`, `traction_cap_scale` | Push/defense authority: traction cap = μ·N |
| `[fuel]` | `restitution`, `sliding_friction`, `linear_damping` | Ball bounce / friction / coast-down feel |
| `[fuel]` | `depot_count`, `chute_count`, `preload`, `pool_size` | Staging layout & counts (preload is clamped to `mechanism.path_capacity`; budget uses the clamped value) |
| `[intake]` | `capture_rate`, `dwell_ticks` | How forgiving/fast capture is |
| `[mechanism]` | `path_capacity`, `transit_time`, `jam_*_rate`, `eject_invalid`, `impact_min_force` | Flow-through "intestine": path size, transit → auto-fire, jam rates, invalid-shot dribble-vs-hold, intake-impact threshold |
| `[shooting]` | `manual_fire`, `policy`, `los_check`, `max_range`, `fire_rate` | Auto-fire vs. button-gated firing; shot legality & flight (LOS is disableable — the real robot code has none) |
| `[controls]` | `stick_layout` | Gamepad sticks: `"4765"` (default, LEFT rotate / RIGHT translate) or `"standard"` |
| `[match]` | `practice_mode`, `strict_auto_lockout`, `event_tier` | PRE-MATCH gating; AUTO human lockout (false = sandbox driving, true = FMS parity); RP threshold row (Table 6-5) |
| `[[robots]]` | `control`, `auton`, `alliance`, `pad`, `start_pose` | Per-robot TELEOP source (`human`/`scripted`/`idle`), AUTO routine (`scripted:auton_shoot`/`idle`), color, controller slot, spawn |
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
reverse. This is *enforced* (not asserted) by `tests/test_purity.py` and the ubuntu
`headless-core` CI job (`MUJOCO_GL=disable`, no GL libraries), and proven end-to-end on a
plain Linux container by `make linux-proof` (see [docs/linux_headless_proof.md](docs/linux_headless_proof.md)).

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

- **Shot-legality LOS is a horizontal simplification.** The shot-validity raycast is cast
  in plan view at turret height (another robot physically between shooter and hub blocks
  the shot); the ball's real arc up to the 1.83 m hub opening is not ray-traced (that's the
  hub-net abstraction). Field geoms are excluded from the cast on purpose. LOS is also
  disableable (`shooting.los_check`) since the real robot code has no LOS check (robot_code.md §9).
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
