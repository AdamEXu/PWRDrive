# Our robot's intake

`core/our_intake.py`, configured by `[our_intake]`. It replaces, for robot 0 only, the capture dice
of `core/intake.py`. `enabled = false` brings the old intake back exactly;
`robots[0].stores_balls = true` does the same for holding balls.

## How it works

- A driven compliant roller over the ball and two side plates, inside the old bar's envelope
  (front 0.636 m, width 0.674 m). Each acts on a ball only while it touches it, with a spring, a
  damper, Coulomb friction and no more than the roller's motor can push. The robot takes the
  opposite force.
- A ball goes into the lane once the roller holds it against the bumper, within 0.20 m of the
  middle. It is then carried from the place it was taken at.
- Balls keep one diameter apart in the lane, which holds 5. A ball on its own takes 0.5 s to the
  launch; the last 0.15 m runs at `turret_feed`, which spaces the shots.
- When the lane is full the roller holds what it has and pushes the rest along.

## Where the numbers come from

| number | value | basis |
|---|---|---|
| balls inside | 5 | 0.749 m path |
| intake to launch, one ball | 0.5 s | match video of ours, 0.25 to 0.8 s |
| shots per second, sustained | 4.5 | **assumed**, never measured: gaps of 0.083 s and 0.20 s seen once each, 3 balls in 0.6 s, wheels that recover in 0.20 to 0.30 s |
| roller surface | 6.0 m/s | published rule of thumb: at least twice the robot's top speed; others report about 10 m/s |
| roller force | 70 N | assumed: one motor at a 40 A limit |
| stiffness, damping, friction | 1600 N/m, 15 N s/m, 0.8 | assumed: soft wheels on a foam ball |
| jams | 0.5% a ball, 3% two abreast, 1% at the turret | assumed |
| clog after a forced stop | 30% | assumed |

The published figures are from the FRC 2026 REBUILT robot study at
<https://dmeglan.github.io/frc2026-rebuilt-dashboard>. None is a measurement of our robot.

## Results

`scripts/intake_bench.py`, seeds 100 to 115, which nothing was tuned on. Old / new, share of the balls
the intake's width passed over:

| layout | slow | | | fast |
|---|---|---|---|---|
| one ball, 1.0 / 2.0 / 2.5 / 3.5 m/s | 100 / 100% | 56 / 100% | 31 / 100% | 0 / 100% |
| row, 0.6 / 1.0 / 2.0 / 3.0 m/s | 94 / 100% | 68 / 100% | 24 / 78% | 17 / 59% |
| loose, 1.0 / 1.5 / 2.0 / 3.0 m/s | 46 / 83% | 26 / 68% | 23 / 58% | 19 / 42% |
| pile, 0.5 / 1.0 / 1.5 / 2.0 m/s | 30 / 50% | 18 / 30% | 9 / 21% | 7 / 17% |

Driving past our hub through loose fuel and shooting on the way, balls scored per pass: 9.6 / 20.3 at
0.5 m/s, 5.7 / 12.4 at 1.0 m/s, 3.8 / 9.3 at 1.5 m/s.

@@SHOOTER@@

## Weak spots

- A ball in a corner is out of reach: the bumpers are wider than the intake.
- 60 degrees off the way it drives, or 45 against a wall, it takes 7 balls in 10. Sideways, none.
- With the lane full, balls pop up in front of the bumper and pile up there.
- The other robots keep the old bar, which sinks up to 140 mm into what it hits.
