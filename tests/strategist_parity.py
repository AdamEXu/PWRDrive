"""The driver's inputs in the match simulator beside those of its training arena, number for number.

The arena plays an episode. Its robots' poses, tick by tick, go into a match world, and the
interface builds the observation from them, its own goals, commands and nothing else."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from pwrdrive.dash_sim import kernel as dk
from pwrdrive.learned_driving import arena_kernel as ak
from pwrdrive.learned_driving.arena import ArenaEnv
from pwrdrive.learned_driving.arena_config import (
    HUMAN_MATCH,
    ArenaConfig,
    ArenaRandomization,
    Lineup,
)
from pwrdrive.learned_driving.arena_policy import ArenaPolicy
from pwrdrive.learned_driving.contact import CONTACT, MAX_CONTACTS
from pwrdrive.learned_driving.human_config import game
from pwrdrive.learned_driving.sweeps import Sweeps
from pwrdrive.sim2d.match import MatchSim
from pwrdrive.simref.behaviours.matches import match
from pwrdrive.simref.drivers import config_of
from pwrdrive.strategist import kernel as sk
from pwrdrive.strategist.interface import Interface
from pwrdrive.strategist.setup import FIELD

QUIET = dict(other_pos_sigma=(0.0, 0.0), other_vel_sigma=(0.0, 0.0), dropout_start=(0.0, 0.0))
OWN = ("max_speed", "half", "plant", "b_kind", "b_mass", "b_moi", "role")


def arena(worlds: int, sweeps: bool, sensed: bool, estimate: bool, seed: int) -> ArenaEnv:
    noise = dict(QUIET, command_jitter=(0, 0))
    config = ArenaConfig(
        field_path=game(FIELD).field_path, human_game=FIELD, human_defended=0.5,
        physics="mujoco", sensed_only=sensed, pose_error=estimate,
        randomization=replace(ArenaRandomization(), **noise),
        sweeps=Sweeps(share=1.0 if sweeps else 0.0),
    )  # fmt: skip
    env = ArenaEnv(worlds, config, autoreset=False, threads=2)
    env.reset(seed=seed, lineups=Lineup.EMPTY if estimate else HUMAN_MATCH)
    return env


def _put(sim, w, a, s) -> None:
    n = int(s["n"])
    sim.state.n[w] = n
    pose = np.stack([s["x"], s["y"], s["yaw"]], 1)[:n]
    vel = np.stack([s["vx"], s["vy"], s["w"]], 1)[:n]
    if a == 0:
        F = sim.arena_field
        pose = np.array([F.length, F.width, np.pi]) - pose * (1.0, 1.0, -1.0)
        vel = vel * (-1.0, -1.0, 1.0)
    sim.state.pose[w, :n], sim.state.vel[w, :n] = pose, vel


def compare(worlds=24, decisions=60, *, sweeps=False, sensed=False, estimate=False, red=False,
            driver=None, seed=3):  # fmt: skip
    """(largest difference of each number, how many observations differ in it, how many
    observations, largest difference in what `driver` does with the two)."""
    env = arena(worlds, sweeps, sensed, estimate, seed)
    S, F, K = env.state, env.field.arrays, env._k
    sim = MatchSim(config_of(match("fsd", 160)), worlds, 1, threads=1)
    sim.arena_field = F
    a = 0 if red else 1
    learner = np.arange(6) == 0
    play = Interface(sim, learner, told=sweeps, sensed_only=sensed,
                     sensing="trained" if estimate else "true", shield=False, near=False,
                     room=False, slow=False, frees=False, bumps=False)  # fmt: skip
    sim.game.alliance[:] = np.where(S["team"] == 0, a, 1 - a)
    for w in range(worlds):
        _put(sim, w, a, S[w])
    play.brain.cap[:, 0] = S["max_speed"][:, 0]
    play.reset()
    V, A = play.V, play.brain
    for name in OWN + (("rng", "past", "prev", *(f for f in ak.WORLD.names if f[:2] == "e_"))
                       if estimate else ("past", "prev")):  # fmt: skip
        V[name][:, a] = S[name]
    V["n"][:, a] = S["n"]
    if not estimate:
        play.sense(first=True)
    policy = ArenaPolicy(driver) if driver else None
    rng = np.random.default_rng(seed)
    act = np.zeros((worlds, ak.MAX_ROBOTS, 3), np.float32)
    told_at = np.zeros(worlds, np.int64)
    cs = np.empty(MAX_CONTACTS, CONTACT)
    work, own = dk.scratch(), np.zeros(1, np.uint64)
    live, seen, acts = np.ones(worlds, bool), 0, 0.0
    worst, off = np.zeros(ak.ARENA_OBS_SIZE), np.zeros(ak.ARENA_OBS_SIZE, int)
    for k in range(decisions):
        for w in np.flatnonzero(live):
            v, to = V[w, a], np.array([S["tx"][w, 0], S["ty"][w, 0]])
            v["max_speed"][0] = A.cap[w, 0] = S["max_speed"][w, 0]
            if k == 0 or S["s_next"][w] != told_at[w]:
                sk.set_goal(v, F, A, w, 0, *to, False, np.nan)
                told_at[w] = S["s_next"][w]
            if not S["s_on"][w]:
                v["tyaw"][0] = S["tyaw"][w, 0]
            if sweeps and not S["s_on"][w]:
                A.told[w, 0] = False
        sim._each(sk.observe_part, sim.state, sim.game, V, F, K, play.tracks, A,
                  play.obs)  # fmt: skip
        mine, truth = play.obs[live, 0], env._obs[live, 0]
        gap = np.abs(mine - truth)
        worst, off = np.maximum(worst, gap.max(0)), off + (gap > 1e-6).sum(0)
        seen += len(mine)
        if policy:
            act[:, 0] = policy.act(env._obs[:, 0], live)
            acts = max(
                acts, float(np.abs(act[live, 0] - policy.act(play.obs[:, 0], live)[live]).max())
            )
        elif k % 4 == 0:
            act[:, 0] = rng.uniform(-1.0, 1.0, (worlds, 3))
        play.act[:, 0] = act[:, 0]
        sim._each(sk.command_part, sim.state, sim.game, V, F, K, play.P, play.planner,
                  play.tracks, A,
                  sim.command, play.obs, play.act, False, play.N,
                  play.bare)  # fmt: skip
        ahead = S.copy()
        env.step(act)
        ends = live & (S["outcome"] != 0)
        live &= ~ends
        for w in np.flatnonzero(live):
            one = ahead[w : w + 1]
            dk.begin(one, F, K, act[w, 0], own)
            for _ in range(4):
                dk.tick(one, F, K, *work)
                _put(sim, w, a, one[0])
                sk.watch(V[w, a], sim.state, F, K, play.stats, w, a, cs, False)
            assert one["x"][0, 0] == S["x"][w, 0] and one["yaw"][0, 0] == S["yaw"][w, 0]
        play.sense(live)
        if not live.any():
            break
    return worst, off, seen, acts
