# Our robot's intake

`core/our_intake.py`, configured by `[our_intake]`. It replaces, for the robots like ours, the capture
dice of `core/intake.py`. `enabled = false` brings the old intake back exactly;
`robots[0].stores_balls = true` does the same for holding balls.

`robot` in `[our_intake]` and `[our_shooter]` says which robots are like ours: 0 by default, or a list,
`robot = [0, 3, 4]`, of either alliance. Give both the same list. Those robots do not store balls.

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
the intake's width passed over, measured with the old 2.2 balls/s feed (see "The shooter behind it"
for the present one):

| layout | slow | | | fast |
|---|---|---|---|---|
| one ball, 1.0 / 2.0 / 2.5 / 3.5 m/s | 100 / 100% | 56 / 100% | 31 / 100% | 0 / 100% |
| row, 0.6 / 1.0 / 2.0 / 3.0 m/s | 94 / 100% | 68 / 100% | 24 / 78% | 17 / 59% |
| loose, 1.0 / 1.5 / 2.0 / 3.0 m/s | 46 / 83% | 26 / 68% | 23 / 58% | 19 / 42% |
| pile, 0.5 / 1.0 / 1.5 / 2.0 m/s | 30 / 50% | 18 / 30% | 9 / 21% | 7 / 17% |

Driving past our hub through loose fuel and shooting on the way, balls scored per pass: 9.6 / 20.3 at
0.5 m/s, 5.7 / 12.4 at 1.0 m/s, 3.8 / 9.3 at 1.5 m/s.

## The shooter behind it

`[our_shooter]`, robot 0 by default; `enabled = false` gives it the common shooter back, except the feed,
which is `lane_speed` and `turret_feed` in `[our_intake]`.

| | before | now |
|---|---|---|
| one ball, taken in to launched | 1.12 s | 0.5 s |
| full supply | 2.2 balls/s | 4.5 balls/s, **assumed**, see above |
| launch point | common robot | 0.50 m high, 0.02 m ahead of the turret axis |
| turret | common robot | 30 rad/s, 170 rad/s2, no stop |
| wheel speed checked | every ball | once per burst (`spinup_check`), aim every ball |

A burst ends when the path is empty. The minimum gap is 0.22 s: the 0.083 s seen once is not
reproduced. At that rate the wheels stay about 1.2% slow, so the aim keeps 3% spare at close range.

Checking once costs nothing standing, turning or at a steady speed. While the robot changes speed,
97.2% of the shots `aiming.shot` allows go in, against 99.8% with a check on every ball.

Same bench, before / now, share of the balls caught (loose, 4 seeds) and balls scored per pass
(shooting on the way, 6 seeds):

| | slow | | | fast |
|---|---|---|---|---|
| loose, 1.0 / 1.5 / 2.0 / 3.0 m/s | 81 / 98% | 64 / 96% | 53 / 85% | 39 / 64% |
| pile, 0.5 / 1.0 / 1.5 / 2.0 m/s | 51 / 77% | 31 / 48% | 22 / 37% | 16 / 27% |
| scored, 0.5 / 1.0 / 1.5 m/s | 20.2 / 21.3 | 12.2 / 19.8 | 9.2 / 15.5 | |

## Several of ours in one match

The 2D match sim against MuJoCo, averages with their standard errors:

- One of ours on red as robot 2: 174 numbers of the reference kit (taking in, feed, shots standing,
  driving and turning, passes, spitting out), 48 runs of each. Two have p < 0.05, where luck gives nine.
- Two of ours intake to intake, 100 runs of each of six cases: they come to the same place within 2 cm
  and share 12 balls between them alike, 10.30 +- 0.11 in MuJoCo and 10.32 +- 0.10 in 2D. A ball exactly
  half way between two mirrored robots goes to either.
- Whole matches with four of ours, all six at speed, 50 in MuJoCo and 110 in 2D:

| | MuJoCo | 2D |
|---|---|---|
| points, red / blue | 161 +- 4 / 144 +- 4 | 152 +- 3 / 147 +- 2 |
| balls a minute taken by each of the four | 79, 132, 73, 131, all +- 2 | 77, 129, 72, 131, all +- 1 |
| share of the scorers' shots that go in | 0.911 / 0.932, +- 0.008 | 0.919 / 0.924, +- 0.006 |
| damage to the four intakes | 6.4, 7.3, 6.9, 7.7, all +- 0.3 | 6.2, 7.9, 6.2, 7.8, all +- 0.2 |

One number of 146 differs for certain: one passer touches a bump 14.0 times a minute in 2D and 11.9 in
MuJoCo. The other passer does not.

Two rollers on one ball add up, and a ball one robot has just spat out is touched by no roller in that
tick, whatever the order of the robots.

Time for a step against one of ours, in the middle of a match: with four 1.02 to 1.07 times while robots
drive about, 1.25 times while they stand in piles of balls; with six 1.1 and 1.5 times. Memory is the same.

## Weak spots

- A ball in a corner is out of reach: the bumpers are wider than the intake.
- 60 degrees off the way it drives, or 45 against a wall, it takes 7 balls in 10. Sideways, none.
- With the lane full, balls pop up in front of the bumper and pile up there.
- The other robots keep the old bar, which sinks up to 140 mm into what it hits.
