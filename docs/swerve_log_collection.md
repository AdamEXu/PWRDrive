# Swerve Log Collection Protocol

A practice-field session to capture real swerve/pose telemetry so we can calibrate
the PWRDrive simulator against the actual robot. Plan on ~30-40 min of robot time.

This assumes the logging patch is deployed: `Robot.java` now registers a
`WPILOGWriter` alongside the `NT4Publisher`, so every enabled run writes a
`.wpilog` file to the USB stick at `/U/logs` on the roboRIO. Without a USB stick
plugged in, AdvantageKit falls back to roboRIO internal storage — so **use the
stick** or logs are hard to get off and can fill the RIO.

## Two ways to capture

| | RIO-side `WPILOGWriter` | Dashboard **Record** app |
|---|---|---|
| Setup | deploy the patch, insert a USB stick | none — it ships in the comp dashboard |
| Captures | everything the robot logs, incl. `DriverStation/*` joystick axes and `SystemStats/*` battery/brownout/CAN | only what is **published to NetworkTables** |
| Retrieval | pull the stick or download over the RIO | already on the driver-station laptop |
| Survives radio drops | yes | no — anything lost off the wire is lost |

**Use both.** They fail in different ways, and the dashboard one costs nothing to leave
running. The RIO log is the authority; the dashboard log is the one you will actually
have when someone forgets the stick.

Note the asymmetry that already bit us once: `swerve_envelope_calibration.md` records
that `actuallog.wpilog` was a client-side NT recording, so 300 of its 561 channels were
announced but carried **zero** values — every joystick axis and all of `SystemStats`
among them. That is a property of NT-side capture in general, this app included.
Per-module kV/kA, `wheel_cof`, `mass`/`moi` and any brownout question still need the
RIO-side file.

### The dashboard Record app

In the touchscreen dashboard, open **Record** in the dock. It records **every
NetworkTables topic** the robot publishes, at full rate, to a `.wpilog` whose channels
are `NT:`-prefixed — byte-compatible with AdvantageScope's own client-side NT
recordings, so the tooling here reads it unchanged:

```sh
uv run python scripts/logs/probe.py <file.wpilog> --list
```

- **Auto Record** starts on robot enable and stops 5 s after disable, so a practice
  session needs no operator attention. Leave it armed.
- Optionally records a **field-facing webcam** to a `.webm` beside the log, so a
  maneuver can be matched against what the robot was actually doing.
- Each session also writes a `<id>.json` sidecar (duration, topic/sample counts, host,
  and whether NT dropped mid-recording).
- Files land in the app's data directory by default; change it in the app, or point it
  straight at a USB stick.

Copy the `.wpilog` (plus `.json` / `.webm`) into `Logs/<date>_<what>/` alongside the RIO
logs. **Check `hadConnectionLoss` in the sidecar before trusting a take** — a dropped
radio link leaves a gap that reads like the robot briefly stopped moving, which will
quietly corrupt any acceleration fit made from it.

## Pre-flight (do this before driving)

- [ ] **Deploy the patched code** to the robot (`./gradlew deploy`) and confirm it's
      the build with the `WPILOGWriter` change.
- [ ] **Insert a USB stick** into the roboRIO USB port. FAT32-formatted, a few GB
      free is plenty. Ideally a fresh/empty stick so files are easy to find.
- [ ] **Confirm a log file appears.** Enable the robot briefly (teleop, ~5 s),
      disable, then in AdvantageScope connect to the robot and check the file
      download list, or watch the DriverStation console. You want to see a new
      file under `/U/logs` named by date/time (and match number if set). If no
      file shows up, the stick isn't mounting — fix that before collecting data.
- [ ] **Fresh, full battery.** Log the battery ID and note it. Swap to another
      **full** battery if voltage sags below ~12.0 V under load — sag corrupts
      kV/kA and current-limit data. Note battery swaps against the clock so we can
      line them up with the logs.
- [ ] **Clear, flat, known surface** (practice carpet if that's what we compete on
      — friction depends on it). Give the robot a lane of at least ~20 ft.
- [ ] **Note the surface and tread condition** in your session notes.

Keep a running log on paper/phone: wall-clock time + what maneuver you just ran.
That timeline is how we'll segment the `.wpilog` afterward.

## Maneuvers

Run each cleanly with a short pause (robot at rest, disabled or idle) between them
so segments are easy to cut apart. Do 2-3 reps of each. Call out the maneuver name
as you start it so it's on the notes timeline.

| # | Maneuver | How to drive it | Calibrates in sim |
|---|----------|-----------------|-------------------|
| 1 | **Quasistatic forward ramp** | From rest, *slowly* ramp the throttle straight forward up to full over ~4-5 s. Smooth, no jerk. | Drive motor **kV** (velocity vs. voltage), rolling friction |
| 2 | **Quasistatic strafe ramp** | Same slow ramp, pure sideways (90°) translation. | kV / friction with modules at 90°, confirms isotropy |
| 3 | **Step input – full throttle from rest** | Robot at rest, then snap to full-forward instantly. Let it reach top speed. | Drive **kA** (acceleration), effective **mass**, current limit saturation |
| 4 | **Hard stop** | At speed, command zero / brake hard. | Deceleration, brake behavior, mass/inertia |
| 5 | **Max-speed straight run** | Full throttle straight for the whole lane, reach and hold top speed. | True **top speed** (`kMaxSpeed` is currently a `0` placeholder — this sets it), steady-state friction |
| 6 | **In-place rotation sweep** | Pure spin in place: slow ramp up to full rotational speed, both directions. | Rotational **inertia (MOI)**, steer dynamics, max angular rate |
| 7 | **Step rotation** | From rest, snap to full rotation. | Angular **kA**, MOI under hard command |
| 8 | **Figure-8 / combined** | Smooth figure-8s mixing translation + rotation for ~1 min. | Coupled translation+rotation, module angle tracking, general validation |
| 9 | **Drive-into-wall stall (brief!)** | Push squarely into a wall/bumper-safe barrier at moderate throttle for **~1-2 s only**, then release. 2-3 reps. | **Current limits** (drive limit is set to 30 A), stall torque, saturation behavior |
| 10 | **Normal driving** | Just drive it around like a match — accel, turns, stops, defense-style pushing — for a few minutes. | Realistic mixed validation set to check the calibrated model against |

Notes:
- **Maneuver 9 is the risky one.** Keep it short (1-2 s), moderate throttle, and
  stop if you smell/hear/feel anything wrong or the breaker trips. It's for
  current-limit data, not a strength test.
- Don't overlap maneuvers. A clean 5 s of one thing beats 30 s of mixed motion.

## Retrieving the logs afterward

1. Leave the USB stick in and connect a laptop to the robot (tethered USB-B or the
   robot WiFi).
2. Open **AdvantageScope** → **File** → **Download Logs…** (or the roboRIO download
   dialog). Point it at the roboRIO; it lists the `.wpilog` files under `/U/logs`.
3. Download **all** files from the session.
4. Alternatively, power down and pull the USB stick, then copy the `.wpilog` files
   off it directly.

## Where to put them

- Copy the downloaded `.wpilog` files into **`PWRDrive/Logs/`**.
- Put each session in its own dated subfolder, e.g.
  `PWRDrive/Logs/2026-07-16_swerve-calib/`, and drop your maneuver-timeline notes
  (the paper/phone log) in the same folder as a `.txt` or `.md`. The notes are what
  let us map each `.wpilog` segment to the maneuver it came from.
- Bring the recorder's `<id>.json` sidecar and `<id>.webm` **with** the log. The sidecar
  carries `hadConnectionLoss`, and the `.webm`'s offset is stamped into the log itself,
  so it aligns with zero fiddling — an external camera has to be synced by eye.

## Labelling a session

Paper notes drift against the log. `scripts/logs/label.py` replaces them with a
browser UI that scrubs video and telemetry on one cursor, so a range gets annotated
where it actually happened:

```sh
uv run python scripts/logs/label.py prep <file.wpilog> [--video <gopro.mp4>]
uv run python scripts/logs/label.py serve <file.wpilog>
```

It writes `Logs/labeled/<stem>.labels.json`. Notes on reading it:

- Timestamps in a dashboard recording are **robot FPGA uptime**, not recorder session
  time, so a window may start thousands of seconds in. `prep` trims to the span after
  the `nt connected` marker; everything earlier is announcements with no samples.
- Draft events are pre-detected from what the robot already reports (`isShooting`,
  wrist position, chassis speed, `BrownedOut`) so labelling is confirm-and-annotate.
  A draft becomes "confirmed" once it carries a note.
- **`shooting` spans are not ball counts.** `MatchStatus/isShooting` pulses per feed
  command — 230 rising edges in a 161 s session, median gap 0.34 s, with no gap
  distribution that separates shots. How many balls actually left the robot is
  precisely what the human labels supply.
- A span already open when the recorder attached is marked `partial`: its true start is
  off the front of the log.
