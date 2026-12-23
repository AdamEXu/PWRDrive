# The scripted drivers

`pwrdrive/others` drives the robots nobody else does: scorers, feeders and defenders. One compiled
function, `drive.part`, gives every command, in MuJoCo (`others/crew.py`) and in the 2D match sim
(`sim2d/match_others.py`). The same state gives the same command in both, bit for bit:
`tests/test_sim2d_others.py` plays a match in each and asks the other.

`others.strength` in the config turns them on: 0 the simple drivers from before, 0.2 weak, 0.5 a usual
qualification match, 1 strong. Each driver is as good as that give or take 0.13, by the seed.

## In a batch of worlds

```python
sim = MatchSim(config, worlds=1024)       # config.others.strength above 0
sim.driven[:, 0] = False                  # robot 0 is somebody else's; the rest have control = "scripted"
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
