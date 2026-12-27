"""`MatchSim` as a `simref.api.Simulator`, for the kit that compares it with MuJoCo."""

from __future__ import annotations

import numpy as np

from pwrdrive.simref.api import Command, Frame
from pwrdrive.simref.drivers import config_of
from pwrdrive.simref.scenario import AT_MUZZLE, Scenario

from . import match_game as mg
from . import match_physics as mp
from .match import MatchSim

NOBODY = (-50.0, -50.0, 0.0)


class Sim2d:
    features = frozenset({"aim"})

    def __init__(self):
        self._key, self.sim = None, None

    def start(self, s: Scenario) -> Frame:
        config = config_of(s)
        self.n = len(s.robots)
        full = s.layout == "match"
        pool = len(s.balls) + sum(r.held for r in s.robots) + sum(s.waiting) + s.spare
        self.pool = config.fuel.pool_size if full else pool
        plain = [r.model_copy(update={"start_pose": None}) for r in config.robots]
        key = repr((config.model_copy(update={"robots": tuple(plain)}), self.pool))
        if key != self._key:
            self._key, self.sim = key, MatchSim(config, 1, self.pool)
        sim = self.sim
        S, B, F, G = sim.state, sim.bots, sim.balls, sim.game
        poses = np.array([r.pose for r in s.robots], float).reshape(-1, 3)
        sim.reset(poses, np.array([s.seed], np.uint64), stage=full)
        self.spare = []
        if not full:
            self._balls(s)
        for i, r in enumerate(s.robots):
            B.vel[0, i, :2], B.spin[0, i, 2] = r.vel[:2], r.vel[2]
            S.vel[0, i] = r.vel
        if s.match == "running":
            sim.start()
        elif any(r.held for r in s.robots):
            sim.release()
        mg.carry(B, F, G, sim.rules, 0, self.n)
        return self._frame()

    def _balls(self, s: Scenario) -> None:
        F, G = self.sim.balls, self.sim.game
        k = len(s.balls)
        if k:
            rows = np.array(s.balls, float)
            F.pos[0, :k], F.vel[0, :k], F.state[0, :k] = rows[:, :3], rows[:, 3:], mp.FIELD
        for i, r in enumerate(s.robots):
            self.sim.load(0, i, np.arange(k, k + r.held))
            k += r.held
        for end, count in enumerate(s.waiting):
            G.chute[0, end, :count], G.chute_n[0, end] = np.arange(k, k + count), count
            k += count
        self.spare = list(range(k, self.pool))

    def _give(self, i: int, where: int) -> None:
        S, F, G, T = self.sim.state, self.sim.balls, self.sim.game, self.sim.rules.intake
        if self.spare:
            b = self.spare.pop(0)
        else:
            lying = np.flatnonzero(F.state[0, : self.pool] == mp.FIELD)
            if not len(lying):
                return
            b = int(lying[0])
        mg._park(F, 0, b)
        ours, G.ours[0, i] = G.ours[0, i], False  # the kit gives balls by the old intake's way in
        if where == AT_MUZZLE:
            way = self.sim.rules.ours.lane if ours else T.path
            at, state, n = way.length, mg.READY, G.path_n[0, i]
            if n:
                at, state = G.path_s[0, i, n - 1] - T.pitch, mg.MOVING
            mg._take(F, G, 0, i, b, at, state)
        elif mg.has_room(G, T, 0, i):
            mg.capture(S, F, G, T, 0, i, b, T.jam_in, 0.0)
        else:
            F.state[0, b], F.owner[0, b] = mp.WAITING, -1
            self.spare.insert(0, b)
        G.ours[0, i] = ours

    def step(self, command: Command) -> Frame:
        for i in np.flatnonzero(command.give):
            self._give(int(i), int(command.give[i]))
        c, n = self.sim.command, self.n
        if n:
            c.chassis[0, :n], c.arm[0, :n] = command.chassis, command.wrist_cmd
            c.intake[0, :n], c.extake[0, :n] = command.intake_active, command.extake
            c.shoot[0, :n] = command.shoot
            c.aim[0, :n] = np.nan if command.aim is None else command.aim
        self.sim.step()
        return self._frame()

    def _frame(self) -> Frame:
        sim, n, p = self.sim, self.n, self.pool
        S, B, F, G = sim.state, sim.bots, sim.balls, sim.game
        state = mg.state_of(G, 0)
        t = max(int(G.clock[0]), 0) * mg.TICK
        dark = mg.dark_hub(G, 0, t)
        on = np.array([a != dark for a in (0, 1)])
        jammed = np.array([mg._stuck(G, 0, i) for i in range(n)], np.uint8)
        fuel = G.fuel_auto[0] + G.fuel_teleop[0]
        return Frame(
            pose=S.pose[0, :n].copy(), vel=S.vel[0, :n].copy(), ball_pos=F.pos[0, :p].copy(),
            ball_vel=F.vel[0, :p].copy(), ball_state=F.state[0, :p].copy(),
            ball_owner=F.owner[0, :p].copy(), z=B.pos[0, :n, 2] - sim.body.rest,
            quat=B.quat[0, :n].copy(), jammed=jammed, rpm=G.rpm[0, :n].copy(),
            rpm_set=G.rpm_set[0, :n].copy(), turret=G.turret[0, :n].copy(),
            wrist=G.wrist[0, :n].copy(), damage=G.damage[0, :n].copy(), touch=B.touch[0, :n].copy(),
            sent=S.eff[0, :n].copy(), feed_dry=G.dry[0, :n].copy(),
            elapsed=t if state != mg.BEFORE else np.nan, match_state=int(state),
            game_data=int(G.leader[0]), hub_on=on, auto_fuel=G.fuel_auto[0].copy(),
            teleop_fuel=G.fuel_teleop[0].copy(), fouls=G.fouls[0].copy(), points=fuel + G.fouls[0],
            penalties=sim.fouls.count[0, :n].copy(),
        )  # fmt: skip
