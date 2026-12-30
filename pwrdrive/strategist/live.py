"""The learned strategist on one robot of a `core.sim.Sim` that something else steps.

    live = Live(sim, robot, driver, policy)
    while ...:
        live.command(state)     # or live.idle(controls), while a person drives
        live.commanded(controls)
        state = sim.step(controls)
        live.after(state)

Its cameras, tracks and memory run from the simulator's reset on, whoever drives. A tick is that of
`scripts.strategist_experiment`, with the same draws, so the same match gives the same choices.
"""

from __future__ import annotations

import copy
import math
from collections import deque

import numpy as np

from pwrdrive.learned_driving import arena_kernel as ak
from pwrdrive.learned_driving.kernel import OMEGA_SCALE, VEL_SCALE
from pwrdrive.sim2d import match_game as mg
from pwrdrive.sim2d.match import MatchSim

from . import kernel as sk
from . import steer
from .chooser import STEERING, Chooser
from .mujoco_match import MujocoInterface, MujocoMatch, own_part
from .watch import Watch


class Shadow(MujocoMatch):
    """The arrays of a `MatchSim`, filled from a simulator that it never steps or resets."""

    def __init__(self, sim):
        MatchSim.__init__(self, sim.config, 1)
        self.show(sim)

    def adopt(self, state, seed: int) -> None:
        MatchSim.reset(self, state.robot_pose[:, :3], np.array([seed], np.uint64))
        self.fouls, self.graded = self.mujoco.fouls, set()
        self.copy(state)
        if self.mujoco.match_running:
            MatchSim.start(self)

    def reset(self, *_args, **_kw):
        raise TypeError("the simulator is somebody else's: `adopt`")

    start = step = reset


CHANGING = ("brain", "heat", "sight", "tracks", "stats")  # of `Interface`, beside `V`


def _arrays(t) -> dict[str, np.ndarray]:
    return {k: x for k, x in t._asdict().items() if isinstance(x, np.ndarray) and x.flags.writeable}


def _own(t):
    return t._replace(**{k: x.copy("K") for k, x in _arrays(t).items()})


def _refill(own, t) -> None:
    for k, x in _arrays(t).items():
        np.copyto(getattr(own, k), x)


class Live:
    def __init__(self, sim, robot: int, driver, policy, gain: float | None = None):
        self.robot, self.match = robot, Shadow(sim)
        self.seed = int(sim.config.seed)
        self.who = np.arange(self.match.robots) == robot
        self.play = MujocoInterface(
            self.match, self.who, driver, told=True, sensing="real", seed=self.seed, gain=gain,
            **dict.fromkeys(STEERING, True),
        )  # fmt: skip
        self.watch = Watch(self.play)
        self.chooser = Chooser(self.watch, policy, self.seed)
        self.practice = sim.config.match.practice_drive
        self.stale, self.running, self.fresh = True, False, True
        self.driving = False
        self.state_time: float = 0.0
        self.look_time: float | None = None
        self.side = int(self.match.game.alliance[0, robot])
        self.recent: deque = deque(maxlen=ak.HISTORY + 1)  # (velocity, command), newest first
        self._double: Live | None = None

    def _reset(self, state) -> None:
        play, m = self.play, self.match
        m.adopt(state, self.seed)
        play.rng = np.random.default_rng(self.seed)
        play.brain.cap[:] = sk.CAPS[1]  # as in a new interface: the first choice looks at it
        play.reset()
        self.look_time = self.state_time
        play.tracks.rough[:] = play.tracks.stray[:] = 1.0
        self.watch.start()
        self.brain.drives[:] = self.brain.fuels[:] = False
        self.watch.recall(self.robot)
        self.chooser.start(self.seed)
        self.phase, self.stale, self.fresh = 0, False, True
        self.recent.clear()

    @property
    def brain(self):
        return self.play.brain

    @property
    def view(self):
        return self.play.V[0, self.side]

    def _begins(self) -> bool:
        return self.match.mujoco.match_running and not self.running and not self.practice

    def _catch_up(self, state) -> None:
        self.state_time = float(state.sim_time)
        if self.stale or self._begins():
            self._reset(state)
        self.running = self.match.mujoco.match_running

    def _look(self) -> None:
        self.play.sense()
        self.play.look()
        self.watch.step()
        self.watch.recall(self.robot)  # it updates the memory
        self.phase, self.look_time = 0, self.state_time

    def _take_over(self) -> None:
        if self.phase:
            self._look()
        self.play.engage(self.robot, 0, True, True)
        self.fresh = False
        if not any(cmd.any() for _, cmd in self.recent):
            return
        v, i, A = self.view, self.robot, self.brain
        top = float(v["max_speed"][i])
        shares = []
        for k, (vel, cmd) in enumerate(self.recent):
            if k < A.sent.shape[2]:
                A.sent[0, i, k] = cmd
            share = np.array((*cmd[:2] / top, cmd[2] / self.play.K.max_omega))
            share[:2] /= max(math.hypot(*share[:2]), 1.0)
            shares.append((vel, np.clip(share, -1.0, 1.0)))
        v["prev"][i] = shares[0][1]
        for k, (vel, share) in enumerate(shares[1:]):
            v["past"][i, k] = *vel[:2] / VEL_SCALE, vel[2] / OMEGA_SCALE, *share

    def _choose(self) -> None:
        if self.brain.due[0, self.robot]:
            self.chooser(self.who[None])

    def _copied(self) -> Live:
        """Itself as of now, with everything of its own that a choice changes."""
        if self._double is None:
            d = self._double = copy.copy(self)
            d.play, d.watch, d.chooser = map(copy.copy, (self.play, self.watch, self.chooser))
            d.play.V, d.play.cells, d.play.fuels = (
                x.copy() for x in (self.play.V, self.play.cells, self.play.fuels))  # fmt: skip
            for k in CHANGING:
                setattr(d.play, k, _own(getattr(self.play, k)))
            d.watch.play, d.watch.memory = d.play, _own(self.watch.memory)
            d.chooser.watch, d.chooser.rng = d.watch, np.random.default_rng()
        d = self._double
        np.copyto(d.play.V, self.play.V)
        for k in CHANGING:
            _refill(getattr(d.play, k), getattr(self.play, k))
        _refill(d.watch.memory, self.watch.memory)
        d.chooser.rng.bit_generator.state = self.chooser.rng.bit_generator.state
        d.chooser.count, d.phase, d.side = self.chooser.count, self.phase, self.side
        return d

    def preview(self) -> Live | None:
        """A copy that has just taken over and chosen, None before the first tick of a match."""
        if self.stale or self._begins():
            return None
        d = self._copied()
        d._take_over()  # noqa: SLF001
        d._choose()  # noqa: SLF001
        return d

    def command(self, state):
        """Our robot's part of `sim2d.match_game.Command` for the coming tick."""
        self._catch_up(state)
        play, c, i = self.play, self.match.command, self.robot
        c.chassis[0, i], c.intake[0, i], c.extake[0, i] = 0.0, False, False
        c.arm[0, i], c.aim[0, i], c.shoot[0, i] = -1, np.nan, True
        if self.fresh:
            self._take_over()
        if self.phase == 0:
            self._choose()
            play.drive()
        self._own_part()
        shooting, G = self.match.mujoco.shooting, self.match.game
        shooting.believed[i], shooting.readied[i] = G.perr[0, i], G.readied[0, i]
        shooting.gauged[i], shooting.gauge[i] = G.gauged[0, i], G.gauge[0, i]
        shooting.trusted = True  # it was tested without the guard on passes
        self.driving = True
        return c

    def idle(self, state, controls) -> None:
        """Somebody else drives, with `controls`."""
        self._catch_up(state)
        c, i = self.match.command, self.robot
        self.release()
        c.chassis[0, i], c.intake[0, i] = controls.chassis[i], controls.intake_active[i]
        c.arm[0, i] = controls.wrist_cmd[i]
        self._own_part()

    def release(self) -> None:
        self.brain.drives[:] = self.brain.fuels[:] = False
        self.fresh, self.driving = True, False
        shooting = self.match.mujoco.shooting
        shooting.believed[self.robot], shooting.readied[self.robot] = 0.0, mg.BY_BALL
        shooting.gauged[self.robot] = shooting.trusted = False

    def _own_part(self) -> None:
        p, s = self.play, self.match
        own_part(s.state, s.game, s.command, p.V, p.F, p.R, p.heat, p.tracks, p.brain, p.stats)

    def commanded(self, controls) -> None:
        self.match.command.chassis[0] = controls.chassis

    def after(self, state) -> None:
        if self.stale:
            return
        self.state_time = float(state.sim_time)
        m = self.match
        was, vel = m.state.pose[0].copy(), m.state.vel[0].copy()
        gate = m.mujoco._gate_mask  # noqa: SLF001
        m.command.gated[0] = np.where(gate[:, None], 0.0, m.command.chassis[0])
        m.copy(state)
        self.play.judge(was, vel)
        self.phase += 1
        if self.phase == sk.DECISION:
            self._look()
            s = -1.0 if self.side == mg.RED else 1.0
            told, cmd = self.view["e_seen"][self.robot], m.command.gated[0, self.robot]
            self.recent.appendleft((told[3:6].copy(), cmd * (s, s, 1.0)))

    @property
    def goal(self) -> tuple[float, float]:
        x, y = self.play.turned(self.robot, *self.brain.goal[0, self.robot])
        return float(x), float(y)

    def way(self) -> np.ndarray:
        """The corners of the route to the goal, in the field's frame."""
        p, i = self.play, self.robot
        over = self.brain.over[0, i] == steer.CROSSING
        x, y = float(self.view["x"][i]), float(self.view["y"][i])
        to = map(float, self.brain.goal[0, i])
        corners = sk.way_to(p.bare if over else p.F, x, y, *to)
        return np.column_stack(p.turned(i, *corners.T))
