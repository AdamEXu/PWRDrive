# The 2D simulator measured against MuJoCo

`pwrdrive/sim2d/physics.py` moves bumper outlines with MuJoCo's own motor law and soft contact, one 20 ms tick as five 4 ms steps. Two things use it:

- `pwrdrive.sim2d.bumpers.BumperSim`: robots and nothing else, for measurements.
- `ArenaConfig(physics="mujoco")`: the trainers' arena. The default, `physics="tracker"`, is the arena as it was.

The older `Sim2D` (`docs/sim2d.md`) is unchanged.

```
uv run python -m pwrdrive.sim2d.parity            # parity and closed-loop tables, from nothing
uv run python -m pwrdrive.sim2d.parity --folder DIR   # keeps the MuJoCo runs
uv run python -m pwrdrive.sim2d.parity --fit-bump # fits the bump again
uv run python -m pwrdrive.sim2d.parity --speed
uv run pytest tests/test_sim2d_mujoco_parity.py tests/test_pose_error.py
```

The tests hold the simulator to `tests/fixtures/sim2d_mujoco_reported.json`; `--update` writes it.

## How the comparison is made

25 manoeuvres, 16 seeded variants each, MuJoCo's box build, identical commands per tick. The 2D robot starts from MuJoCo's pose after it has settled. Commands are turned by a degree or two, because at exactly 90 degrees both wheel solutions are equal and either simulator may take either. The fit of the bump uses other seeds than the table.

## Command delay and jitter

The 0.18 m position error at p95 after 2 s in `delay_and_jitter` came from which way a wheel turned. In variant 10 at 1.24 s, both robots had the same command. The rear right module had 89.4 degrees to turn in 2D and 90.7 in MuJoCo. Only MuJoCo reversed the wheel. Variant 1 split the same way at 1.70 s.

MuJoCo's drivetrain reads the body orientation (`xmat`) from before the last 4 ms step and the velocity from after it. The planar drivetrain now uses that timing for both module targets and wheel forces in free motion. From first contact with a robot, wall or bump through the first sample of the next tick it keeps the current pose used by the contact and bump models. On the same 16 runs the position error at p95 is now 0.24 mm after 2 s and 0.37 mm after 4 s.

In `parity.new.run_trainer`, a missed control tick freezes both the delay queue and the wheel targets. Sending the same field command again would recalculate those targets as the chassis turns. The arena's own command jitter still controls when a command arrives.

## Bumps and trenches

A bump has no shape in 2D. `physics._bump` applies its effect wheel by wheel with 16 parameters (`BUMP_KEYS`): the pull up and down the slope, the strike of a wheel on the ramp, flight over the crest, lost grip and belly drag. `bump_fit.json` holds them, with the number of MuJoCo crossings they were fitted to and the loss before and after. Position after 4 s is right to 0.03 to 0.14 m in the median and 0.11 to 0.89 m at p95; heading after a diagonal crossing is off by up to 10 degrees in the median and 30 at p95. The largest errors are diagonal crossings that nearly stop on the crest: one simulator gets over, the other does not.

There are two fits. `bump_fit.json` belongs to the bump with the size of the official CAD, game `2026_v2`; `bump_fit_old.json` to the bump of `rebuilt_2026.toml`, game `2026`, which the v3 drivers learned.

`RobotParams.bump_crossable` is False: in the arena our own robot is still stopped by a bump, as it was. MuJoCo lets it cross. Other robots cross with the fitted bump.

A trench is its walls. In the arena a robot too tall for it is not stopped; no robot in the table is.

## Robots

`assets/robots/bumpers.toml` describes its format at the top and holds our robot in three states. `assets/robots/catalogue.toml` holds the other teams' robots, written by `python -m pwrdrive.sim2d.catalogue FOLDER` from the catalogue of published CAD. In the arena robot 0 is ours and every other one is drawn by the world's seed from the whole table except the 11 robots marked `split = "held_out"`, the same ones as in `bumpers.csv` of the camera work. The outline drawn is what collides, and what `env.outlines()` reports.

Parts that reach over a bumper are only there for our own robot. The catalogue has how far they reach but not where along the side.

## What a driver sees

- `ArenaConfig.pose_error=True`: robots driven by a brain see the estimate of `pose_error.py`, never the true state. Physics, rules and rewards keep the truth. The ranges are the `pose_*` fields of `ArenaRandomization`, each labelled MEASURED, SIZED or ASSUMED.
- `ArenaEnv(detector=...)`: gets `Outlines` and returns `Detections`, which replace the other robots' true positions in the observation. `outlines.ground_truth` is the stand-in and returns the truth.
- `ArenaEnv(fuel=...)`: gets the environment, returns an array kept as `env.fuel`. The arena has no balls, so there is no true position to replace, and the policy does not read it yet.

## MuJoCo behaviour not copied

The sloped sides of the trench base: a lowered intake reaches 0.15 m over them in MuJoCo and stops at their edge here (`pwrdrive.sim2d.match` has it right); bumpers without friction (the arena keeps its 0.2 to 0.6, which has no measurement behind it); the intake sinking into robots and walls beyond its soft contact; start poses inside a wall.

## Not simulated

Balls, collecting, shooting; height, pitch, roll and tipping; anything above bumper height except the parts in the robots table. The driver is told its robot's size as one square half-width, not its outline. Only the 2026 field has been compared with MuJoCo. The other fields use the same motion and contact, with no reference to compare to.

## Missing for a full match

Balls on the field; an intake that picks them up; shooting; scoring by zone; the hub's on and off schedule; the match clock. The arena plays single trips to a target.

## Open

- Heading after a diagonal bump crossing.
- Bumper friction: no measurement.
- Fields other than 2026 have no MuJoCo reference.
