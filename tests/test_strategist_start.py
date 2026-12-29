"""What a match starts from is what a team knows before it."""

import numpy as np

from pwrdrive.sim2d import match_physics as mp
from pwrdrive.sim2d.match import MatchSim
from pwrdrive.strategist.interface import Interface
from pwrdrive.strategist.setup import config_for
from pwrdrive.strategist.watch import Watch

ME = 4


def test_every_match_starts_from_the_same_layout():
    config, poses = config_for((ME,))
    sim = MatchSim(config, 1, threads=1)
    play = Interface(sim, np.arange(6) == ME, sensing="real")
    starts = []
    for seed in (970_810, 970_816):
        sim.reset(poses, np.array([seed], np.uint64))
        sim.start()
        play.reset()
        watch = Watch(play)
        watch.start()
        starts.append(watch.memory.believed[0].copy())
    np.testing.assert_array_equal(*starts)
    lying = (sim.balls.state[0] == mp.FIELD).sum()
    assert (starts[0].sum(1) == lying).all()
