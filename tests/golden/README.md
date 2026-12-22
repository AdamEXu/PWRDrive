# Golden sessions

Digests of scripted sessions of the real app loop, captured from the unmodified simulator. They say
"nothing changed" bit for bit, or name the first tick, stream and field that did (A-BASE-1).

- `<physics build>/box/`: the authority. The unmodified code of `a22e8e9`, primitives only.
- `<physics build>/cadhist_accidental_physics/`: G-KEYS and G-MATCH with the CAD scene compiled into
  the stepped model, as `a22e8e9` does it. Historical, accidental physics: the drawn meshes change
  the trajectories. Never a pass target. These files and their two tests end with F-SPLIT.
- `DELTA-<fix>.toml`: what a named fix may change (below).

The scenarios are `tests/scenarios/golden_*.toml`, the code is `tests/golden_lib.py`, the tests are
`tests/test_golden_session.py`. Raw traces (poses, commands, hopper, wrist, points per tick) are in
the fixture store under `golden/<physics build>/`, for measuring how far a changed run went.

## How a session runs

`cli.main(["run", "--config", ...])` runs `run_windowed` unchanged under the SDL dummy driver, with
the real `Sim`, control sources and render workers. Only the edge is replaced: `pygame.time` (one
call of `Clock.tick(50)` advances the clock by 20 ms, so a session runs as fast as it can compute and
the interface sees exact times), `pygame.key.get_pressed` (posted events do not change it) and
`pygame.joystick` (one stub Xbox pad). `Sim.step`, `Sim.reset`, `Sim.start_match` and
`RenderPipeline.publish` are wrapped to observe; each wrapper calls the real method.

Tick `t` is the `t`-th call of `Sim.step`, counted from 0 and not restarted by R. A timeline entry
`[t, ...]` is posted just before the event pump of that tick, in file order:

| Entry | Meaning |
|---|---|
| `down K`, `up K` | the key goes down or up, as an event and in the key state |
| `tap K` | down and up between two frames: the event is seen, the key state never shows it |
| `plug`, `unplug`, `axis A V`, `button B V` | the stub pad |

`render.fps` is 4 per wall-clock second instead of 60, to save time. The renderer does not reach the
digests: every capture is run twice, in two processes with different hash seeds, the second with
0.3 s added to every rendered frame, and the two must be equal.

## Streams

One value per tick. Each field is encoded, hashed with SHA-256, and the tick's value of the stream is
the SHA-256 of its fields' digests in order.

| Stream | Fields |
|---|---|
| `D_state` | the 43 leaves of `State` in dataclass order, the match block expanded in place |
| `D_controls` | `chassis`, `intake_active`, `extake`, `shoot`, `wrist_cmd` exactly as passed to `Sim.step`. The version string is left out: a later control schema adds a stream, it does not change this one |
| `D_events` | `Sim.last_events` |
| `D_drive` | the arrays of `module_state()`, `module_drive_state()` and `power_state()` |
| `D_ui` | banner text (from the HUD's own `_phase_banner`), toasts as the HUD joins them, help visibility, source labels, window size, shot message |

The header also lists the epochs: every reset and match start with its tick, `State.tick` and the
SHA-256 of the `State` it left. A stream never changes its fields or its encoding. A new quantity is
a new stream.

Encoding, never pickle:

| Value | Bytes |
|---|---|
| array, numpy scalar | `a`, `dtype.str`, the shape as Python prints it, a bar, then the raw bytes in C order |
| `bool` | `b0` or `b1` |
| `int` | `i`, then 8 bytes little endian, signed |
| `float` | `f`, then the 8 bytes of the little-endian double |
| `str` | `s`, the UTF-8 length in 4 bytes, the text |
| `None` | `n` |
| tuple, list | `t`, the length in 4 bytes, the encoded items |
| enum | `e`, then its name as a `str` |
| dataclass (events) | `d`, then the list of (name, value) |

Anything else is an error. `-0.0` and `0.0` differ, and so do two NaNs with different bits.

## Files

`<scenario>.toml` holds the provenance (commit, command, machine, versions), epochs, event counts,
and for each stream the full SHA-256 over all its tick values (`chain`) and one over each field.
`<scenario>.npz` holds, per stream, the first 4 bytes of every tick value (`<stream>.tick`) and the
first byte of every field digest on every tick (`<stream>.leaf`). The chains decide equality; the
truncated values find the tick and the field. One byte can miss a changed field 1 time in 256
(`shoot` on and off with one robot is such a pair); the stream and the tick are still right, and the
report then names the fields whose chains differ.

A session shorter than its golden is compared over its own ticks with the truncated values only.
The suite does this for the CAD match (2,700 of 8,700 ticks). `PWRDRIVE_GOLDEN_FULL=1` or the capture
script compares all of it.

## Where they hold

Captured on macOS (Darwin 27.3.0, arm64), Python 3.12.4, MuJoCo 3.10.0, NumPy 2.5.1, pygame-ce 2.5.7,
from commit `a22e8e98de27ff79005f8f5b8d4996546c975f4e`. Every header repeats this. The digests are of
raw floating-point results, so another processor, MuJoCo or maths library may differ in the last bit
without anything being wrong. A failure prints both environments.

    uv run python scripts/golden_capture.py check                    # this tree, every scenario
    uv run python scripts/golden_capture.py check --commit a22e8e9   # the baseline itself
    uv run python scripts/golden_capture.py capture --commit <sha> --physics-build <n>

`capture` takes the files of the commit with `git archive` into a temporary folder, runs them there
with this tree's `tests/golden_lib.py` and scenarios, and refuses to overwrite a golden.

## The delta rule

A golden is never edited. A fix that changes one bumps `PHYSICS_BUILD` and is captured into the folder
of the new build; a scenario that is not in that folder keeps its newest older golden. The reviewer
writes `DELTA-<fix>.toml` BEFORE the changed code is run:

```toml
fix = "F-PHASE"
physics_build = 3

[[may_change]]
scenario = "G-STRICT-HUMAN"
variant = "box"
streams = ["D_state", "D_controls", "D_events", "D_drive", "D_ui"]
first_tick = 100
last_tick = 399

[[must_not_change]]
scenario = "G-MATCH"
variant = "box"
```

Every scenario of build 1 is named in one of the two lists. `epochs` can be listed as a stream.
`test_the_committed_goldens_keep_the_delta_rule` compares each golden with the one it replaces and
fails on a missing file, an unnamed scenario, or a change outside the stated streams and ticks. It
also pins the files of build 1 by hash.
