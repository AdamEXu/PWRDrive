# PWRDrive recording schema (`RECORDING_SCHEMA_V1`)

A recorded session is the fixed-width, deterministic log of a `Sim` run (DESIGN §6). It is
both a **replay** artifact (scrub-friendly state playback) and a **re-simulation** artifact
(re-run `Sim` from the header seed + config feeding the recorded per-tick controls and get
the same `State` trajectory back, bit-for-bit — the BC/training substrate guarantee, §3.1).

## File format

Three artifacts share a stem `sessions/<timestamp>_<seed>`:

| file | contents |
|---|---|
| `<stem>.parquet` | **tick table** — one fixed-width row per 50 Hz control tick (the full `State`). |
| `<stem>.events.parquet` | **event table** — sparse, one row per event (captures, shots, arrivals, recirculations, fouls, period/hub transitions, game-data latch). |
| `<stem>.header.json` | **session header** — everything needed to re-simulate (schema version, resolved config incl. pinned solver, seed, MJCF hash, package versions, git sha, date). |

**Why a trio, not one file with three row-groups?** The header is small, human-readable, and
frequently read alone (to validate/re-simulate without opening the big tick table); JSON is
the natural fit and keeps the header inspectable with `cat`. The tick and event tables are
genuinely different schemas, so they are separate Parquet files rather than mixed row-groups
in one file — this keeps lazy per-tick access (`SessionReader.state_at`) reading only tick
row-groups, and a schema-versioned header is checked *before* any table row is touched.

**File naming.** `sessions/<YYYYmmdd-HHMMSS>_<seed>.parquet` (UTC timestamp) — sessions sort
chronologically and the seed is visible in the name. `--record` with no path uses this;
`--record PATH` overrides it.

Timestamp/seed are also inside the header, so a renamed file is still fully identified.

## Tick table (`<stem>.parquet`)

One row per control tick, in tick order (row `i` == control tick `i`). **Every row is
exactly the same width** regardless of gameplay: a HOPPERED ball carries its real position
inside the robot at its place in the intestine queue (STATE_SCHEMA_V7), IN_FLIGHT and
CHUTE_QUEUED balls carry their parking pose, and per-robot/per-ball arrays are
Arrow `fixed_size_list`s of a config-determined length. Captures, shots, and recirculations
change *values*, never widths.

Array columns are `fixed_size_list<value>` with `list_size` fixed by the config:
per-alliance arrays have length `2·K` (order **[RED, BLUE]**), robot arrays `N·K`, fuel
arrays `POOL·K`, all flattened **row-major**. The list `value_type` is the column dtype.
The reader reshapes back to `(2, K)` / `(N, K)` / `(POOL, K)`.

The tick-table schema also carries file-level Arrow metadata: `recording_schema`,
`num_robots`, `pool_size`, `num_alliances`.

### Scalars

| column | dtype | units / meaning |
|---|---|---|
| `tick` | int32 | control ticks since reset (row index). |
| `sim_time` | float64 | seconds = `tick · substeps · timestep`. |
| `running` | bool | match started (not PRE_MATCH) and not yet POST_MATCH. |
| `match_state` | int8 | `0` PRE_MATCH, `1` AUTO, `2` TELEOP, `3` POST_MATCH. |
| `period` | int8 | `0` AUTO, `1` TRANSITION, `2..5` SHIFT1..4, `6` ENDGAME, `-1` pre/post. |
| `shift` | int8 | `1..4` during SHIFT1..4, else `0`. |
| `clock` | float64 | seconds **remaining** in the match (`160 − elapsed`, clamped ≥ 0). |
| `elapsed` | float64 | elapsed enabled seconds since AUTO start. |
| `game_data_latched` | bool | game data synthesized yet (latch at AUTO-end + 3 s, the start of TELEOP). |
| `game_data` | int8 | `-1` none, `0` RED inactive in SHIFT1, `1` BLUE inactive in SHIFT1. |

### Per-alliance match arrays — `fixed_size_list`, length `2·K`, order [RED, BLUE]

| column | K | dtype | meaning |
|---|---|---|---|
| `hub_status` | 1 | int8 | HubStatus code: `0` NONE, `1` BOTH, `2` ACTIVE, `3` WARNING, `4` INACTIVE. |
| `hub_active` | 1 | bool | current active flag (ignoring the 3 s grace). |
| `hub_deactivated_at` | 1 | float32 | enabled-time seconds of deactivation, `-1` if never. |
| `match_points` | 1 | int32 | total match points. |
| `auto_fuel` | 1 | int32 | AUTO fuel count. |
| `teleop_fuel` | 1 | int32 | TELEOP fuel count. |
| `tower_points` | 1 | int32 | tower level points. |
| `foul_points` | 1 | int32 | foul credits received (points). |
| `rp_total` | 1 | int32 | ranking points. |
| `rp_flags` | 5 | bool | `[energized, supercharged, traversal, win, tie]` (stored `2·5 = 10`). |

### Robots[N] arrays — `fixed_size_list`, length `N·K`, row-major

| column | K | dtype | frame / units |
|---|---|---|---|
| `robot_pose` | 3 | float64 | `x, y, yaw` — WPILib blue-origin field frame; metres, radians. |
| `robot_z` | 1 | float64 | body z height, metres. |
| `robot_quat` | 4 | float64 | full orientation `w, x, y, z`. |
| `robot_vel` | 6 | float64 | world linear `(3)` + angular `(3)` velocity; m/s, rad/s. |
| `robot_last_controls` | 3 | float64 | chassis command **actually applied** (post-gating, post-latency) that tick: `vx, vy, omega`. |
| `robot_hopper` | 1 | int16 | **flow-through-path** ball count (mechanism rebuild — there is no hopper; `HOPPERED` now means "in the robot's intestine"). |
| `robot_intake_impacts` | 1 | int32 | **STATE_SCHEMA_V4** — cumulative `INTAKE_IMPACT` count (another robot slamming this robot's deployed intake). |
| `robot_intake_down` | 1 | bool | **STATE_SCHEMA_V4** — intake deployed (wrist down) this tick. |
| `robot_flywheel_rpm` | 2 | float64 | **STATE_SCHEMA_V6** — leader, follower wheel speed. Kept separate because `IsSpunUp` needs BOTH inside the 60 RPM band and they diverge by up to 435 RPM in transients. |
| `robot_flywheel_sp` | 1 | float64 | **STATE_SCHEMA_V6** — commanded RPM: `135·d + 1928` clamped to [1500, 3000] while the path holds fuel, else the 1500 RPM idle base speed. |
| `robot_spun_up` | 1 | bool | **STATE_SCHEMA_V6** — both wheels inside the band. Gates whether the indexer feeds. |
| `robot_turret` | 1 | float64 | **STATE_SCHEMA_V6** — robot-frame turret azimuth, radians. A rate-limited slew, not the hub bearing. |
| `robot_turret_err` | 1 | float64 | **STATE_SCHEMA_V6** — signed shortest-path aim error, radians. Feeding needs \|error\| ≤ 0.08 rad (4.584 deg). |
| `robot_intake_damage` | 1 | float32 | **STATE_SCHEMA_V5** — cumulative impact severity on the intake. |
| `robot_intake_destroyed` | 1 | bool | **STATE_SCHEMA_V5** — intake written off: it takes in and lets out no ball until the reset. |
| `robot_path_jammed` | 1 | uint8 | **STATE_SCHEMA_V7** — jammed balls in the flow-through path. **PRIVILEGED**: like `robot_hopper`, no sensor on the real robot can produce it (no ball sensor, no roller encoder, no limit switch, and `STALL_WARNING` is false in all 35 March logs). Reward shaping and diagnostics only. |
| `robot_shot_exit` | 1 | bool | **STATE_SCHEMA_V7** — a ball left the turret this tick. **Observable**: the flywheel velocity dip (`ShooterSubsystem.periodic` logs velocity; 395 inter-shot gaps segmented in `docs/mechanism_parameters.md` §3). |
| `robot_feed_dry` | 1 | int32 | **STATE_SCHEMA_V7** — control ticks the roller has run deployed with no turret exit; 0 while the intake is not running. **Observable**: wrist absolute encoder + the robot's own roller command + those flywheel dips. This is the jam signal a driver actually reads. |

### Applied controls (the re-simulation inputs) — `fixed_size_list`, length `N·K`

These are the `Controls` the app fed to `sim.step` this tick — the exact inputs a
re-simulation replays. (`robot_last_controls` above is the *effective* chassis echo after
phase-gating + latency; `ctrl_chassis` is the *commanded* value pre-gating.)

| column | K | dtype | meaning |
|---|---|---|---|
| `ctrl_chassis` | 3 | float64 | commanded chassis `vx, vy, omega` (field-relative). |
| `ctrl_intake_active` | 1 | bool | intake deployed + running. |
| `ctrl_extake` | 1 | bool | reversed intake (eject). |
| `ctrl_shoot` | 1 | bool | shot request. |
| `ctrl_aim` | 2 | float64 | field point the turret aims at; NaN = the own hub. Absent in older files. |

### Fuel[POOL] arrays — `fixed_size_list`, length `POOL·K`, row-major

Index == stable ball id for the whole session (`fuel.pool_size`, default 504).

| column | K | dtype | meaning |
|---|---|---|---|
| `fuel_pos` | 3 | float32 | world position; inside the robot on the intestine polyline while `HOPPERED`, parking pose while `IN_FLIGHT` / `CHUTE_QUEUED`. |
| `fuel_vel` | 3 | float32 | linear velocity; the prescribed feed velocity while `HOPPERED`, zeros while parked. |
| `fuel_state` | 1 | uint8 | FuelState: `0` IN_PLAY, `1` HOPPERED, `2` IN_FLIGHT, `3` CHUTE_QUEUED. |
| `fuel_owner` | 1 | int16 | owning robot id, `-1` when unowned. |

## Event table (`<stem>.events.parquet`)

Sparse — one row per event, in emission order. Columns:

| column | dtype | meaning |
|---|---|---|
| `tick` | int32 | control tick the event was emitted at (or the arrival/recirc tick). |
| `t` | float64 | enabled-time seconds for the event (`tick · 0.02`, or the FSM event's `t`). |
| `kind` | string | event tag (below). |
| `robot` | int16 | robot id for robot-scoped events, `-1` otherwise. |
| `payload` | string | `repr` of the event's data tuple; the reader parses it back with `ast.literal_eval`. |

### Event kinds

From the **match FSM** (`core.match.EventType`):

| kind | payload |
|---|---|
| `MATCH_START` | `()` — the match left PRE_MATCH (AUTO began). Its `t` is enabled-time `0.0`; its `tick` is the enabled-time tick (`0`). The **Sim tick** the match started at is in the header (`match_start_tick`), which is what a re-simulation replays. |
| `PERIOD_TRANSITION` | `(prev_period_or_None, new_period_or_None)` |
| `HUB_STATE_CHANGE` | `(alliance, prev_status, new_status)` (HUD status edges) |
| `FUEL_SCORED` | `(alliance, assessed_period, None)` — trailing `None` mirrors the miss-reason slot. |
| `FUEL_MISSED` | `(alliance, assessed_period_or_None, reason)` — `reason` is `"hub_inactive"` (reached the hub while this alliance's hub was inactive, past the 3 s deactivation grace) or `"out_of_window"` (arrived after match-end + 3 s). Lets the app show *"hub inactive — wait for your shift"* (deliverable 6). |
| `GAME_DATA_LATCH` | `(game_data_letter, red_auto, blue_auto)` |
| `G403_FOUL` | `(robot_id, crossing_alliance, beneficiary_alliance)` — an AUTO robot fully across the center line; MAJOR foul (15) credited to the opponent, once per robot per AUTO. Only with `match.rules = "old"`; else it is a `FOUL`. |
| `FOUL` | `(rule, robot_id, alliance, opponent_robot_id_or_-1, points, card)`: a penalty of `core.fouls`: `rule` is `"G210"`..`"G420"`, `points` (5, 15, or 0 for a card alone) go to the other alliance, `card` is `"NONE"`, `"YELLOW"` or `"RED"`. |
| `MATCH_END` | `()` |

From the **shooting system** (`core.shooting.ShotEvent`):

| kind | payload |
|---|---|
| `FIRED` | `(ball_id, arrival_tick, goes_in)` — the indexer fed and the ball left the muzzle. `arrival_tick` is the tick its ARC crosses the hub opening plane, or `-1` when the arc does not go in; `goes_in` is the same fact as a bool. Both are decided at release from the launch state — flight is analytic. |
| `HELD` | `(reason,)` — the indexer did NOT feed. `reason` ∈ `spinup`/`aim` (the two gates in `ContinuousShooter.java:115-120`) or `manual` (`shooting.manual_fire` with no trigger — a sim-only seam). There are no others: the real robot has no position, range or line-of-sight check. |
| `MISSED` | `(ball_id, long_m, left_m)` — the ball came down without going in, and WHERE it crossed the opening plane relative to the opening centre: metres along the shot line (positive = long) and across it (positive = left). Both `NaN` when the shot never climbed to the opening height at all. The ball is handed back to the physics engine and becomes loose IN_PLAY fuel where it lands. |
| `FOUL_G407` | `(beneficiary_alliance, 15)`: a ball launched into the own HUB from outside the own ALLIANCE ZONE: a MAJOR foul (manual p65), with a `FOUL` event of its own. With `match.rules = "old"`, any launch from there under `shooting.policy=miss_eject`. The ball still flies; G407 is a scoring rule, not an interlock. |
| `ARRIVAL` | `(ball_id, alliance, scored_bool, True)` — the ball fell through the opening. `scored=False` when the hub was inactive or G407 applied. The fourth field is retained for schema stability and is always `True` (a ball that did not go in emits `MISSED`, not `ARRIVAL`). |
| `RECIRC` | `(ball_id, alliance)` |

> `REFUSED`, `MISS_EJECT` and `DRIBBLE` are retired. The first two predate the mechanism
> rebuild; `DRIBBLE` went with the out-of-zone dribble-eject, which had no counterpart in the
> robot code — the real robot shoots from wherever it is standing.

Synthesized from the **fuel-state diff** / detected in `Sim` (read-only):

| kind | payload |
|---|---|
| `CAPTURE` | `(ball_id,)` — IN_PLAY → HOPPERED (into the flow-through path; owner = `robot`). |
| `EXTAKE` | `(ball_id,)` — HOPPERED → IN_PLAY via the driver's **Unclog** (reverse-eject the frontmost path ball; owner_before = `robot`). A launch is *not* synthesized as an `EXTAKE`. |
| `INTAKE_IMPACT` | `(victim, aggressor, impulse_newtons)` — another robot slammed `victim`'s DEPLOYED intake with normal force ≥ `mechanism.impact_min_force`. A future-RL signal (no damage modeling); also bumps `robot_intake_impacts[victim]`. |

Events **align** with the tick table: an event with tick `i` was produced during
`sim.step` that advanced the state recorded in tick-row `i` (or, for `ARRIVAL`/`RECIRC`,
the scheduled tick they resolve at). `FUEL_SCORED`'s `t` is the *arrival* time (which may
lie in a grace window past a period boundary), so `t` can differ from `tick · 0.02` for
arrival-scored fuel — this is intentional and mirrors the FSM's assessment semantics (§3.7).

## Session header (`<stem>.header.json`)

| field | meaning |
|---|---|
| `recording_schema` | `"RECORDING_SCHEMA_V1"` — validated on load. |
| `state_schema` | the `State` schema the rows encode (`"STATE_SCHEMA_V7"` — adds `robot_path_jammed` / `robot_shot_exit` / `robot_feed_dry`, and a `HOPPERED` ball now reports its real position inside the robot rather than a parking slot. V6 added the flywheel/turret block; V5 the intake-damage fields; V4 `robot_intake_impacts` + `robot_intake_down` and the re-interpretation of `robot_hopper` as flow-through-path occupancy). |
| `rng_stream_doc_version` | version of the documented RNG spawn/draw order (sim.py). |
| `seed` | the seed passed to `sim.reset` — re-simulation reseeds from this. |
| `num_robots`, `pool_size`, `num_alliances` | fixed shapes the reader reshapes to. |
| `mjcf_model_hash` | SHA-256 of the compiled **primitive** MJCF XML (physics definition). |
| `config` | the **full resolved `Config`** (`model_dump(mode="json")`), incl. the pinned solver settings (§3.1). Round-trips exactly via `Config.model_validate`. |
| `package_versions` | `{mujoco, numpy, pyarrow, pwrdrive}` — determinism is per binary set (§3.1). |
| `git_sha` | current commit, or `null` if unavailable. |
| `created_utc` | ISO-8601 UTC creation time. |
| `recorded_ticks`, `dropped_ticks` | counts (see backpressure below). |
| `match_start_tick` | **Sim tick the match started** (AUTO began) while recording. `0` when the match ran from reset (non-practice / `--auto-start`); a positive tick for a practice-mode session where the operator pressed **M** mid-session; `-1` if the match never started while recording (pure PRE_MATCH capture). The re-simulation recipe replays `start_match()` at exactly this tick. |

## Determinism & the re-simulation contract (§3.1)

The recording is a **valid training substrate** because it is re-simulatable, not just
re-watchable:

1. Load the header → `Config` (`SessionReader.rebuild_config`), `seed`, and
   `match_start_tick`.
2. `sim = Sim(config); sim.reset(seed)`.
3. For each tick `i` in order:
   * if `match_start_tick >= 0` **and** `i == match_start_tick`, call `sim.start_match()`
     **before** stepping — this replays the operator's **M**-press at the exact tick;
   * feed `reader.controls_at(i)` to `sim.step`.

   For a non-practice / `--auto-start` session `match_start_tick == 0`, so `start_match()`
   is (re-)issued at tick 0 before the first step (a no-op when the match already runs from
   reset). For a practice-mode session where **M** was pressed mid-session,
   `match_start_tick` is that tick, so the match begins in re-simulation exactly when it did
   in the recording. `match_start_tick == -1` means the match never started while recording
   (pure PRE_MATCH capture) — never call `start_match()`.
4. The resulting `State` trajectory is **bit-identical** to the recorded rows — same
   machine, same package versions (the guarantee is per binary set, not cross-platform).

`tests/test_record_resim.py` asserts exactly this: `test_resimulation_bit_identical` over a
non-practice scripted session (captures, shots, arrivals, recirculations), and
`test_practice_mode_resimulation_bit_identical` over a **practice-mode** session with a
mid-session **M**-press (the twin that proves the start tick is recorded and replayable).
Together they are THE test that recordings are a valid BC/training substrate.

The `mjcf_model_hash` + `package_versions` let a re-simulation *detect* an environment
mismatch (different model or engine build) before trusting bit-exactness.

## Buffering & backpressure (§6)

Writes are off the hot path: `ParquetRecorder.record` flattens the `State` and enqueues it
on a bounded queue; a **background daemon thread** batches rows into Parquet row-groups. The
physics tick never blocks on IO.

If the disk can't keep up and the queue fills, the default **backpressure policy** drops the
tick (incrementing `dropped_ticks`) and emits a single `RuntimeWarning`. A dropped tick
leaves a gap the header's `dropped_ticks` reports; it never blocks the sim and never corrupts
the file. (Constructing `ParquetRecorder(..., drop_on_full=False)` would instead block, but
that is not the default precisely because blocking the physics tick is the thing §6 forbids.)

## Versioning policy

`RECORDING_SCHEMA_V1` is the current version. The reader validates
`header.recording_schema` on construction and raises `SchemaVersionError` on an unknown
version — old readers refuse new files rather than misread them. A schema change (new
columns, changed dtypes, reordered flatten) bumps to `V2` and the reader gains an explicit
`V2` path; `state_schema` is validated independently so a `State` layout change is caught
too. `rng_stream_doc_version` is bumped when the documented RNG spawn/draw order changes, so
a re-simulation can detect an incompatible determinism contract.
