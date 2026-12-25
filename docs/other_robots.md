# The scripted drivers

`pwrdrive/others` drives the robots nobody else does: scorers, feeders and defenders. One compiled
function, `drive.part`, gives every command, in MuJoCo (`others/crew.py`) and in the 2D match sim
(`sim2d/match_others.py`). The same state gives the same command in both, bit for bit:
`tests/test_sim2d_others.py` plays a match in each and asks the other.

`others.strength` in the config turns them on: 0 the simple drivers from before, 0.2 weak, 0.5 a usual
qualification match, 1 strong. Each driver is as good as that give or take 0.13, by the seed.
`configs/fsd.toml` and `configs/battleroom-boxes.toml` set 0.5; `pwrdrive run --others 0.8` sets it for one run.

## In a batch of worlds

```python
sim = MatchSim(config, worlds=1024)       # config.others.strength above 0
sim.driven[:, 0] = False                  # robot 0 is somebody else's; at first all but `human` ones are driven
sim.others.strength[:] = rng.uniform(0.2, 1.0, sim.driven.shape)
sim.others.role[:, 3] = DEFENDER          # SCORER, FEEDER, DEFENDER, or ANY: by the seed
sim.reset(poses, seeds)                   # reads the three and deals the drivers
sim.start()
while training:
    sim.scripted()                        # once a tick, before step
    sim.command.chassis[:, 0] = ...       # never written by the line above
    sim.step()
    sim.reset(poses, new_seeds, which=over)   # new drivers for those worlds alone
```

- All three arrays are (worlds, robots) and are read when a world is reset, so change them just before.
- ANY fills up an alliance with what suits it. The others take a robot with `driven` off for a scorer;
  give it a role if it plays another.
- The same seed gives the same drivers as in MuJoCo. Asking for a role does not change how good they are.

## The same matches in both

40 whole matches in each simulator at each strength, seeds 0 to 39, all six robots on these drivers and
none of them the robot with our intake and shooter (`scripts/others_compare.py`). Each cell is
MuJoCo / 2D, a robot a match. "seen" is the smallest true difference that 40 matches show 8 times in 10.
Touches are by the speed at which two robots closed, in m/s.

| | | 0.2 | seen | 0.5 | seen | 1.0 | seen |
|---|---|--:|--:|--:|--:|--:|--:|
| scorer | points | 31.4 / 31.4 | 1.8 | 43.9 / 44.3 | 2.5 | 59.8 / 57.7 | 3.0 |
|  | balls taken in | 74.1 / 73.5 | 2.7 | 85.5 / 85.7 | 3.9 | 96.9 / 94.9 | 3.1 |
|  | shots that score, % | 63.4 / 63.8 | 3.1 | 78.2 / 77.4 | 2.1 | 96.7 / 96.5 | 0.8 |
|  | passes | 13.6 / 14.4 | 2.0 | 16.8 / 16.1 | 2.6 | 18.4 / 18.8 | 1.9 |
|  | time moving, % | 91.7 / 91.9 | 0.8 | 92.5 / 92.4 | 0.7 | 92.9 / 92.9 | 0.9 |
|  | stuck, s | 0.2 / 0.2 | 0.3 | 0.1 / 0.2 | 0.2 | 0.1 / 0.1 | 0.2 |
|  | touches under 0.5 m/s | 4.6 / 4.1 | 1.2 | 4.0 / 3.9 | 1.2 | 3.4 / 3.5 | 0.9 |
|  | 0.5 to 1.5 | 4.1 / 4.0 | 0.8 | 4.4 / 4.8 | 1.0 | 4.8 / 4.7 | 1.0 |
|  | 1.5 to 2.5 | 1.6 / 1.5 | 0.4 | 2.0 / 1.9 | 0.6 | 2.9 / 2.3 | 0.6 |
|  | over 2.5 | 0.09 / 0.07 | 0.14 | 0.10 / 0.14 | 0.13 | 0.30 / 0.39 | 0.21 |
| feeder | points | 28.0 / 29.6 | 4.7 | 40.1 / 37.7 | 3.8 | 48.1 / 49.6 | 5.7 |
|  | balls taken in | 69.0 / 70.3 | 5.8 | 81.3 / 80.3 | 5.4 | 88.8 / 91.2 | 6.2 |
|  | shots that score, % | 66.0 / 66.1 | 4.1 | 81.9 / 80.1 | 2.7 | 97.9 / 97.6 | 1.0 |
|  | passes | 16.8 / 16.5 | 3.5 | 20.3 / 21.0 | 3.6 | 25.1 / 25.6 | 4.7 |
|  | time moving, % | 92.5 / 91.1 | 3.6 | 93.5 / 93.3 | 0.9 | 94.5 / 94.1 | 0.6 |
|  | stuck, s | 0.2 / 2.3 | 5.0 | 0.3 / 0.5 | 1.2 | 0.1 / 0.1 | 0.2 |
|  | touches under 0.5 m/s | 4.2 / 4.8 | 1.5 | 4.3 / 3.5 | 1.4 | 3.3 / 4.2 | 1.2 |
|  | 0.5 to 1.5 | 4.0 / 4.4 | 1.1 | 5.3 / 4.5 | 1.4 | 4.6 / 4.7 | 1.2 |
|  | 1.5 to 2.5 | 1.4 / 1.7 | 0.7 | 2.1 / 2.1 | 0.8 | 2.6 / 2.3 | 0.8 |
|  | over 2.5 | 0.07 / 0.05 | 0.14 | 0.13 / 0.18 | 0.23 | 0.39 / 0.36 | 0.31 |
| defender | points | 14.7 / 15.3 | 2.4 | 21.7 / 22.7 | 4.0 | 28.2 / 29.9 | 4.2 |
|  | balls taken in | 29.7 / 31.0 | 3.5 | 36.4 / 36.7 | 4.4 | 40.8 / 42.1 | 4.5 |
|  | shots that score, % | 64.7 / 68.1 | 4.8 | 81.5 / 82.5 | 3.8 | 97.5 / 97.3 | 1.8 |
|  | passes | 4.6 / 4.7 | 1.4 | 5.4 / 4.9 | 1.7 | 5.9 / 5.0 | 2.0 |
|  | time moving, % | 93.9 / 93.9 | 2.2 | 94.2 / 94.8 | 2.6 | 95.8 / 95.3 | 0.9 |
|  | stuck, s | 1.9 / 1.4 | 2.8 | 1.4 / 0.8 | 2.7 | 0.5 / 0.4 | 0.4 |
|  | touches under 0.5 m/s | 4.6 / 4.5 | 1.7 | 4.1 / 4.2 | 1.6 | 3.9 / 4.0 | 1.1 |
|  | 0.5 to 1.5 | 7.4 / 7.1 | 1.4 | 8.0 / 8.6 | 1.4 | 8.5 / 8.3 | 1.5 |
|  | 1.5 to 2.5 | 3.3 / 3.6 | 0.8 | 4.6 / 4.8 | 0.9 | 6.2 / 5.7 | 1.2 |
|  | over 2.5 | 0.26 / 0.38 | 0.34 | 0.43 / 0.55 | 0.41 | 1.09 / 1.03 | 0.58 |

No difference here is shown to be real. Of 243 comparisons 12 fall outside their 95% interval, which is
what chance gives, and none does so at two strengths. With all 120 matches together a robot scores 37.5
points in both; a difference of 1.0 would have shown.

Not settled: a robot that comes to rest on the crest of a bump can hang there. In 120 matches it
happened 3 times for over 5 s in MuJoCo (16, 32 and 98 s) and 10 times in 2D (6 to 123 s), 0.1% and 0.3%
of all robot time. Chance gives a gap like that about 1 time in 11.

## Speed

World steps a second on a 16-thread Linux PC, using 3 threads while other work kept it busy (load 45), strength 0.5,
all six robots driven. Compare within a row; an idle machine is faster.

| worlds | | step alone | with the drivers |
|--:|---|--:|--:|
| 256 | opening | 3270 | 2869 |
| 256 | 60 s in | 951 | 888 |
| 1024 | opening | 3674 | 3305 |
| 1024 | 60 s in | 1217 | 1138 |

The simple drivers from before (strength 0) leave most robots standing, so 60 s in they run at 2214 and
2676. That gap is the physics of six robots that play, not the drivers.
