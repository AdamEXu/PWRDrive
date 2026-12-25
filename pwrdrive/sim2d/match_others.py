"""The drivers of `pwrdrive.others` for the robots of many worlds. All they do is in that package,
which MuJoCo's robots use too; here they get to see these arrays, and their commands go into them.

    sim = MatchSim(config, worlds=1024)      # config.others.strength above 0
    sim.driven[:, 0] = False                 # robot 0 is left to somebody else
    sim.others.strength[:] = rng.uniform(0.2, 1.0, sim.driven.shape)
    sim.others.role[:, 3] = DEFENDER         # the rest stay ANY: by the seed
    sim.reset(poses, seeds)                  # reads all three and deals the drivers

A world keeps its drivers until it is reset."""

from __future__ import annotations

import numpy as np

from pwrdrive.others.drive import Command, View, part
from pwrdrive.others.field import field_map
from pwrdrive.others.mind import ANY, DEFENDER, FEEDER, SCORER, deal, mind

from . import match_game as mg
from . import match_physics as mp
from . import physics as ph


@ph.nb.njit(cache=True, nogil=True, error_model="numpy")
def look_part(first, every, B, G, V):
    for w in range(first, V.pose.shape[0], every):
        V.z[w, :] = B.pos[w, :, 2]
        V.state[w] = mg.state_of(G, w)
        V.elapsed[w] = max(G.clock[w], 0) * mg.TICK


def drive_part(W, first, every, B, G, M, V, Q, C, who):
    look_part(first, every, B, G, V)
    part(first, every, M, V, Q, C, who)


class Others:
    """`strength` and `role`: (worlds, robots), read when a world is reset."""

    def __init__(self, sim):
        config, S, F, G = sim.config, sim.state, sim.balls, sim.game
        w, n = G.alliance.shape
        self.top, self.driven, self.seed = config.robot_params.max_vel, sim.driven, S.seed
        self.bots, self.game = sim.bots, G
        self.map, self.mind = field_map(config, lying=mp.FIELD), mind(w, n)
        self.strength = np.full((w, n), config.others.strength)
        self.role = np.full((w, n), ANY)
        self.view = View(
            pose=S.pose, vel=S.vel, z=np.zeros((w, n)), held=G.path_n, ball=F.pos, kind=F.state,
            alliance=G.alliance, tick=G.tick, state=np.zeros(w, np.int64), elapsed=np.zeros(w),
            dark=G.leader,
        )  # fmt: skip
        self.command = Command(*(getattr(sim.command, k) for k in Command._fields))

    def deal(self, worlds) -> None:
        for w in worlds:
            deal(self.mind, w, self.game.alliance[w], self.driven[w], self.strength[w],
                 int(self.seed[w]), self.top, self.role[w])  # fmt: skip

    def parts(self) -> tuple:
        return self.bots, self.game, self.map, self.view, self.mind, self.command

    def nbytes(self) -> int:
        return sum(a.nbytes for a in (*self.mind, *self.map) if isinstance(a, np.ndarray))


__all__ = ["ANY", "DEFENDER", "FEEDER", "SCORER", "Others"]
