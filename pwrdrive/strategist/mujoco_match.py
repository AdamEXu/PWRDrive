"""The strategist's interface with its match played by `core.sim` in MuJoCo.

`MujocoMatch` keeps the arrays of a `MatchSim` of one world and fills them from MuJoCo after every
tick, so the interface, the cameras, the other robots' drivers and every count are the code that
runs in 2D. `MujocoInterface.play` is `kernel.ticks_part` with MuJoCo between its two halves.
"""

from __future__ import annotations

import math
import warnings
from collections import deque

import numpy as np

from pwrdrive.core.sim import Controls, Sim
from pwrdrive.learned_driving import pose_error as pe
from pwrdrive.learned_driving.contact import CONTACT, MAX_CONTACTS
from pwrdrive.others.drive import part
from pwrdrive.sim2d import match_game as mg
from pwrdrive.sim2d import match_others as mo
from pwrdrive.sim2d import physics as ph
from pwrdrive.sim2d.match import MatchSim
from pwrdrive.simref.mujoco_sim import MujocoSim

from . import heat, tracks
from . import kernel as sk
from .interface import Interface


@ph.nb.njit(cache=True, nogil=True, error_model="numpy")
def command_part(S, B, G, C, scripted, others, V, FA, R, H, X, A, Z):
    play, OF, OV, OQ, OC = others
    if not play:
        raise ValueError("needs the drivers of pwrdrive.others")
    mo.look_part(0, 1, B, G, OV)
    part(0, 1, OF, OV, OQ, OC, scripted)
    own_part(S, G, C, V, FA, R, H, X, A, Z)


@ph.nb.njit(cache=True, nogil=True, error_model="numpy")
def own_part(S, G, C, V, FA, R, H, X, A, Z):
    """`command_part` where something else drives the other robots."""
    for i in range(S.n[0]):
        if A.drives[0, i]:
            C.chassis[0, i] = A.held[0, i]
        if A.fuels[0, i]:
            v = V[0, G.alliance[0, i]]
            told = tracks.own(X, v, i, True)
            pe.swap(v, i, told)
            sk._fuel_tick(v, G, C, A, R, FA, H, 0, i)
            pe.swap(v, i, told)
        if A.learns[0, i]:
            A.open[0, i] = C.intake[0, i] and C.arm[0, i] != sk.UP
            A.idle[0, i] = 0 if A.open[0, i] else A.idle[0, i] + 1
            ready = A.idle[0, i] * sk.TICK <= R.way + sk.STOW_S
            G.readied[0, i] = mg.READIED if ready else mg.STOWED
        if G.damage[0, i] >= 1.0:
            C.intake[0, i] = False
            Z.broke[0, i] = 1


@ph.nb.njit(cache=True, nogil=True, error_model="numpy")
def judge_part(S, M, B, F, G, K, C, J, was, vel, V, FA, KA, R, H, E, X, A, Z):
    sk.against(S, B, G, Z, 0)
    sk.struck(S, G, Z, 0, vel)
    for k in range(J.calls_n[0]):
        Z.given[0, J.calls[0, k, 1]] += J.calls[0, k, 3]
        if J.calls[0, k, 2] >= 0:
            Z.drew[0, J.calls[0, k, 2]] += J.calls[0, k, 3]
    cs = np.empty(MAX_CONTACTS, CONTACT)
    counted = False
    for a in range(2):
        v = V[0, a]
        if v.n:
            for i in range(S.n[0]):
                u = G.wrist[0, i]
                down = u <= K.arm.u_bottom + K.arm.tolerance
                up = u >= K.arm.u_top - K.arm.tolerance
                v.b_kind[0, i] = R.kinds[0 if down else 2 if up else 1]
            sk.watch(v, S, FA, KA, Z, 0, a, cs, not counted)
            counted = True
    heat.note(H, S, F, G, 0)
    for i in range(S.n[0]):
        sk.count(S, F, G, K, Z, 0, i, was[i, 0], was[i, 1], was[i, 2])
        if A.learns[0, i]:
            sk.feel(G, A, 0, i)
            red = G.alliance[0, i] == mg.RED
            v = V[0, G.alliance[0, i]]
            if X.on[0] and X.real[tracks.OWN]:
                heat.aim_by(v, G, 0, i)
            tracks.feel(X, v, FA, KA, M, S, 0, i, C.gated[0, i], red)
            told = tracks.own(X, v, i, True)
            pe.swap(v, i, told)
            sk._events(v, H, E, F, G, A, 0, i)
            pe.swap(v, i, told)


class MujocoMatch(MatchSim):
    def __init__(self, config, worlds: int = 1):
        if worlds != 1:
            raise ValueError("one world")
        super().__init__(config, 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.show(Sim(config))

    def show(self, sim: Sim) -> None:
        self.mujoco, config = sim, sim.config
        self.seen = MujocoSim()
        self.seen.sim, self.seen.stand_z = self.mujoco, config.robot_params.robot_height / 2.0
        self.seen._touchable()
        self.graded = set()  # contacts of intakes that went on in the last tick
        self.recorder = None  # a `record.writer.ParquetRecorder`, for `pwrdrive replay`

    def reset(self, poses, seed=0, which=None, stage: bool = True) -> None:
        super().reset(poses, seed, which, stage)
        sim = self.mujoco
        for q, (x, y, yaw) in zip(sim._qpos_adr, np.asarray(poses, float), strict=True):
            sim._home_qpos[q : q + 2] = x, y
            sim._home_qpos[q + 3 : q + 7] = math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            state = sim.reset(int(np.ravel(seed)[0]))
        self.fouls = sim.fouls
        G, drive = self.game, sim._drivetrain
        for i in np.flatnonzero(G.ours[0]):
            d = drive._lat_depth[i] = int(self.plant.latency[0, i])
            drive._cmd_queue[i] = deque([np.zeros(3)] * d, maxlen=d + 1)
        sim.intake.rate[:], sim.intake.refuse[:] = G.rate[0], G.refuse[0]
        sim.shooting.scatter[:] = G.scatter[0]
        sim.shooting.scatter_rng = np.random.default_rng((int(np.ravel(seed)[0]), 7))
        self.graded = set()
        self.copy(state)

    def start(self, which=slice(None)) -> None:
        super().start(which)
        self.mujoco.start_match()

    def step(self) -> None:
        c = self.command
        controls = Controls(
            chassis=c.chassis[0].copy(), intake_active=c.intake[0].copy(),
            extake=c.extake[0].copy(), shoot=c.shoot[0].copy(), wrist_cmd=c.arm[0].copy(),
        )  # fmt: skip
        controls.aim = c.aim[0].copy()
        shooting = self.mujoco.shooting
        shooting.believed[:], shooting.readied[:] = self.game.perr[0], self.game.readied[0]
        shooting.gauged[:], shooting.gauge[:] = self.game.gauged[0], self.game.gauge[0]
        state = self.mujoco.step(controls)
        c.gated[0] = np.where(self.mujoco._gate_mask[:, None], 0.0, c.chassis[0])
        if self.recorder:
            self.recorder.record(state.tick - 1, state, controls, self.mujoco.last_events)
        self.copy(state)

    def copy(self, state) -> None:
        S, B, F, G, sim = self.state, self.bots, self.balls, self.game, self.mujoco
        f, m = self.seen._frame(state), state.match
        self.frame = f
        S.pose[0], S.vel[0], S.eff[0] = f.pose, f.vel, f.sent
        S.az[0], _, _ = sim.module_state()
        S.vbus[0], S.brown[0], _ = sim._drivetrain.power_state()
        B.pos[0, :, :2], B.pos[0, :, 2], B.quat[0] = f.pose[:, :2], state.robot_z, f.quat
        B.vel[0], B.spin[0], B.touch[0] = state.robot_vel[:, :3], state.robot_vel[:, 3:], f.touch
        F.pos[0], F.vel[0], F.state[0], F.owner[0] = (
            f.ball_pos, f.ball_vel, f.ball_state, f.ball_owner)  # fmt: skip
        G.tick[0], G.running[0], G.paused[0] = state.tick, sim.match_running, sim.paused
        G.clock[0] = round(m.elapsed / mg.TICK) if f.match_state else -1
        G.leader[0], G.path_n[0], G.wrist[0] = m.game_data, state.robot_hopper, sim._wrist.u
        G.fuel_auto[0], G.fuel_teleop[0], G.fouls[0] = m.auto_fuel, m.teleop_fuel, m.foul_points
        G.damage[0], G.left[0] = state.robot_intake_damage, state.robot_shot_exit
        G.dry[0], G.rpm[0], G.turret[0] = state.robot_feed_dry, f.rpm, f.turret
        for fl in sim.shooting.pending_flights():
            if fl.launch_tick == state.tick - 1:
                b = fl.ball
                G.launched[0, b], G.shot_by[0, b] = fl.launch_tick, fl.robot
                G.arrives[0, b] = -1 if fl.arrival_tick is None else fl.arrival_tick
                G.counts[0, b], G.at_hub[0, b] = fl.score, fl.at_hub
                G.p0[0, b], G.v0[0, b] = fl.p0, fl.v0

        G.chute_n[0] = [len(balls) for balls in sim._fuel.chutes]
        self.copy_impacts()

    def copy_impacts(self) -> None:
        """The hits on intakes, as `match_game._hurt` keeps them."""
        E, sim = self.game.episodes[0], self.mujoco
        E[:] = 0.0
        used = np.zeros(len(E), int)
        newest = lambda x: (x[0] in self.graded, -x[1].v_n)  # noqa: E731
        for (i, other), hit in sorted(sim._impact_episodes.items(), key=newest):
            j = sim._box_to_robot.get(other, sim._intake_to_robot.get(other, -1))
            if used[i] < E.shape[1]:
                q = E[i, used[i]]
                used[i] += 1
                q[0], q[1], q[mg.STRUCK] = 1.0, hit.v_n, j
                q[5], q[mg.COUNTED] = hit.jacked, (i, other) in self.graded
        self.graded = set(sim._impact_episodes)


class MujocoInterface(Interface):
    def play(self, ticks: int) -> None:
        s = self.sim
        for _ in range(ticks):
            was, vel = s.state.pose[0].copy(), s.state.vel[0].copy()
            command_part(s.state, s.bots, s.game, s.command, self.scripted, self.others,
                         self.V, self.F, self.R, self.heat, self.tracks, self.brain,
                         self.stats)  # fmt: skip
            s.step()
            self.judge(was, vel)

    def judge(self, was, vel) -> None:
        """After a tick: `was` and `vel`, every robot's pose and velocity before it."""
        s = self.sim
        judge_part(s.state, s.motor, s.bots, s.balls, s.game, s.rules, s.command, s.fouls, was,
                   vel, self.V, self.F, self.K, self.R, self.heat, self.sight, self.tracks,
                   self.brain, self.stats)  # fmt: skip
