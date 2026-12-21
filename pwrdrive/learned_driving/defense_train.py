"""Train the learned defense skill (`defense_skill`) in spells inside 2026 matches of human-like
robots, resuming where the last run stopped.

    sh scripts/learned_driving/train_defense.sh 180       # holds the GPU lock
    uv run python -m pwrdrive.learned_driving.defense_train train --run main --minutes 30

Every world is a full match. Our robot plays its own game, and every few seconds, while the
opponents' hub is active, it defends one of them for 4 to 12 s (`defense_spells`), sometimes from
a spot 1.5 to 8 m away, with a pushing force drawn from 0.6 to 1.6 times its kind's; then it goes
back to its own play for 8 s, which still count. The opponents are the game file's human-like
robots and never learn. Reward per decision, in points: minus what the mark banks, minus 1.5
times each foul's value in the manual, minus 3 per crash of ours into a structure and 2 per
opponent we push into one, minus the impact price on structures.

The network first copies the shadow (behaviour cloning), then PPO improves it. The critic also
sees what the policy cannot: the mark's load, its interrupted stop, the push ratio and the
spell's time left. Checkpoints go to the T9 and a copy to ~/Library/Caches/pwrdrive-defense3; the
one kept as best scores highest on validation cases that the report does not use.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numba as nb
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from . import arena_kernel as ak
from . import defense_skill as ds
from . import defense_spells as sp
from .arena_config import MAX_ROBOTS
from .config import TICK
from .contact import CONTACT, MAX_CONTACTS
from .defense import (
    SEEN,
    STATE,
    _steer,
    let_go_first,
    passage_table,
    reset,
    settings,
    shadow_follow,
)
from .defense_eval import _kernel_config
from .env import thread_limit
from .geometry import njit
from .human_config import game
from .human_kernel import M_BANKED
from .human_sim import DT, SETTLE_TICKS
from .kernel import _mix, _rnd, _uni

RUNS = sp.OUT
MIRROR = Path.home() / "Library" / "Caches" / "pwrdrive-defense3"
GAP_S = (1.0, 5.0)
TELEPORT = 0.4
HIDDEN = 128
CRITIC_HIDDEN = 256
STD_FLOOR = 0.1
BATCH = 8192
LR = 3e-4
VALID_SEED = 4242
SWAP_LIMIT_MB = 4096
DISK_FLOOR_GB = 8.0

(E_PHASE, E_MARK, E_UNTIL, E_NEXT, E_RATIO, E_TOTAL, E_MATCH, E_BANK, E_QUIT, E_SPELL_END,
 E_TWIN, E_TWIN_ON, E_TWIN_BANK, E_RELEASING, E_TWIN_RELEASING) = range(15)  # fmt: skip
E_SIZE = 15
OFF, SPELL, TAIL = 0.0, 1.0, 2.0
# Per sample: the mark's points in the spell and after it, and in the twin world where the
# shadow defends; then the costs as `defense_spells`.
X_SPELL, X_TAIL, X_TWIN = 0, 1, 2
X_ACC = 3
N_STAT = X_ACC + sp.N_ACC


@nb.njit(parallel=True, cache=True, error_model="numpy")
def _rollout(S, ST, SEENS, SK, E, LEAVE, PF, TWINS, base, F, K, P, passages, theta, std, noise,
             teacher, samples, minor, major, obs, priv, act, mean, rew, done, stat, last_obs,
             last_priv, open_):  # fmt: skip
    for q in nb.prange(S.shape[0]):
        _rollout_world(q, S, ST, SEENS, SK, E, LEAVE, PF, TWINS, base, F, K, P, passages, theta,
                       std, noise, teacher, samples, minor, major, obs, priv, act, mean, rew,
                       done, stat, last_obs, last_priv, open_)  # fmt: skip


@njit
def _rollout_world(q, S, ST, SEENS, SK, E, LEAVE, PF, TWINS, base, F, K, P, passages, theta, std,
                   noise, teacher, samples, minor, major, obs, priv, act, mean, rew, done, stat,
                   last_obs, last_priv, open_):  # fmt: skip
    """One world's part of `_rollout`. Kept out of the parallel loop's body, whose rewriting by
    numba broke the copies into the twin world."""
    T = obs.shape[1]
    dk = K.decision_ticks
    S2, ST2, SEENS2, SK2, LEAVE2, PF2 = TWINS
    if True:
        w, st, seen, sk, e, leave, pf = S[q], ST[q], SEENS[q], SK[q], E[q], LEAVE[q], PF[q]
        w2, st2, seen2, sk2, leave2, pf2 = S2[q], ST2[q], SEENS2[q], SK2[q], LEAVE2[q], PF2[q]
        cs = np.empty(MAX_CONTACTS, CONTACT)
        V, H = np.empty((MAX_ROBOTS, 4, 2)), np.empty((MAX_ROBOTS, 4, 3))
        work = np.empty((5, 4))
        touched, before = np.empty(MAX_ROBOTS), np.empty(MAX_ROBOTS + 1)
        o, pv = np.empty(ds.OBS_SIZE), np.empty(ds.PRIV_SIZE)
        a, mu = np.empty(ds.N_ACT), np.empty(ds.N_ACT)
        acc = np.empty(sp.N_ACC)
        steps, cur = 0, -1
        open_[q] = 0
        while True:
            if e[E_TOTAL] == 0.0 or w.tick > e[E_TOTAL]:
                if cur >= 0:
                    done[q, cur] = 1
                cur = -1
                e[E_TWIN] = e[E_RELEASING] = 0.0
                e[E_MATCH] += 1.0
                match = np.uint64(q) << np.uint64(20) ^ np.uint64(e[E_MATCH])
                seed = _mix(np.uint64(base) ^ _mix(match))
                e[E_TOTAL] = sp.new_match(S, q, F, K, seed >> np.uint64(1), samples, leave)
                e[E_QUIT] = leave[0]
                reset(st, seen)
                ds.reset_memory(sk)
                pf[:] = 0.0
                e[E_PHASE], e[E_MARK] = OFF, -1.0
                first = 100.0 if e[E_MATCH] == 1.0 else 8.0
                e[E_NEXT] = SETTLE_TICKS + _uni(w, 0.0, first) / TICK
                continue
            tick = w.tick
            m = int(e[E_MARK])
            if e[E_PHASE] == SPELL and (tick >= e[E_UNTIL] or not sp.legal(w, F, K, P, m)):
                e[E_PHASE], e[E_UNTIL], e[E_RELEASING] = TAIL, tick + sp.TAIL_S / TICK, 1.0
            elif e[E_PHASE] == TAIL and tick >= e[E_UNTIL]:
                if cur >= 0:
                    done[q, cur] = 1
                cur = -1
                e[E_TWIN] = 0.0
                if e[E_RELEASING] == 1.0:
                    sp.end_spell(w, F, K, e[E_RATIO])
                    e[E_RELEASING] = 0.0
                e[E_PHASE], e[E_MARK] = OFF, -1.0
                e[E_NEXT] = tick + _uni(w, GAP_S[0], GAP_S[1]) / TICK
            soon = tick < e[E_QUIT] - (sp.SPELL_S[0] + sp.TAIL_S) / TICK
            if e[E_PHASE] == OFF and tick >= SETTLE_TICKS and tick >= e[E_NEXT] and soon:
                m = -1
                if ds._hub_at(w, K, 1 - w.team[0], tick):
                    m = sp.choose_mark(w, F, K, P, st, seen, _rnd(w))
                if m < 0:
                    e[E_NEXT] = tick + 0.5 / TICK
                else:
                    if _rnd(w) < TELEPORT:
                        sp.place_near(w, F, m, _uni(w, sp.START_M[0], sp.START_M[1]))
                    e[E_RATIO] = _uni(w, sp.RATIO[0], sp.RATIO[1])
                    sp.begin_spell(w, m, e[E_RATIO])
                    e[E_PHASE], e[E_MARK] = SPELL, m
                    spell = _uni(w, sp.SPELL_S[0], sp.SPELL_S[1])
                    e[E_UNTIL] = e[E_SPELL_END] = tick + int(round(spell / TICK / dk)) * dk
                    e[E_BANK] = e[E_TWIN_BANK] = w.hm[m, M_BANKED]
                    if not teacher:
                        key = np.uint64(q) << np.uint64(40) ^ np.uint64(e[E_MATCH]) << np.uint64(20)
                        w.rng = _mix(np.uint64(base) ^ _mix(key ^ np.uint64(tick)))
                        S2[q] = S[q]
                        st2[:], seen2[:], sk2[:] = st, seen, sk
                        leave2[:], pf2[:] = leave, pf
                        e[E_TWIN] = e[E_TWIN_ON] = 1.0
                        e[E_TWIN_RELEASING] = 0.0
            m = int(e[E_MARK])
            if e[E_PHASE] == SPELL and steps == T:
                ds.observe(w, F, K, 0, m, P, st, seen, sk, last_obs[q])
                ds.privileged(w, K, 0, m, e[E_RATIO], (e[E_UNTIL] - tick) * TICK, last_priv[q])
                open_[q] = 1
                break
            for j in range(MAX_ROBOTS):
                cx = cy = cw = 0.0
                if tick >= SETTLE_TICKS:
                    if j == 0 and e[E_PHASE] == SPELL:
                        ds.prepare(w, F, K, 0, P, st, seen, sk, m, o)
                        ds.privileged(w, K, 0, m, e[E_RATIO], (e[E_UNTIL] - tick) * TICK, pv)
                        obs[q, steps] = o
                        priv[q, steps] = pv
                        if teacher:
                            ds.shadow_action(w, F, K, 0, P, seen, m, a)
                            mean[q, steps] = a
                            act[q, steps] = a
                            cx, cy, cw = _steer(w, F, K, 0, P, st, seen, passages, m)
                        else:
                            ds.mlp(theta, o, mu)
                            for c in range(ds.N_ACT):
                                a[c] = mu[c] + std[c] * noise[q, steps, c]
                            mean[q, steps] = mu
                            act[q, steps] = a
                            cx, cy, cw = ds.command(w, F, K, 0, P, st, seen, passages, m, a, sk)
                        cur = steps
                        steps += 1
                    elif j == 0 and e[E_RELEASING] == 1.0:
                        cx, cy, cw, busy = let_go_first(w, F, K, 0, P, st, seen, passages)
                        if not busy:
                            sp.end_spell(w, F, K, e[E_RATIO])
                            e[E_RELEASING] = 0.0
                            cx, cy, cw = sp.our_play(w, F, K, j, leave, seen, sk)
                    else:
                        cx, cy, cw = sp.our_play(w, F, K, j, leave, seen, sk)
                ak._send(w, K, j, cx, cy, cw)
            acc[:] = 0.0
            for _ in range(dk):
                sp.before_tick(w, touched, before)
                ak.physics_tick(w, F, K, cs, V, H, work)
                sp.account(w, F, K, m, touched, before, pf, acc)
            if cur >= 0 and m >= 0:
                gained = w.hm[m, M_BANKED] - e[E_BANK]
                e[E_BANK] = w.hm[m, M_BANKED]
                rew[q, cur] += -gained - sp.penalty_of(acc, minor, major)
                stat[q, cur, X_SPELL if e[E_PHASE] == SPELL else X_TAIL] += gained
                for c in range(sp.N_ACC):
                    stat[q, cur, X_ACC + c] += acc[c]
            if e[E_TWIN] == 1.0 and cur >= 0:
                if e[E_TWIN_ON] == 1.0:
                    ended = w2.tick >= e[E_SPELL_END] or not sp.legal(w2, F, K, P, m)
                    if ended:
                        e[E_TWIN_ON], e[E_TWIN_RELEASING] = 0.0, 1.0
                for j in range(MAX_ROBOTS):
                    if j == 0 and e[E_TWIN_ON] == 1.0:
                        cx, cy, cw = shadow_follow(w2, F, K, 0, P, st2, seen2, passages, m)
                    elif j == 0 and e[E_TWIN_RELEASING] == 1.0:
                        cx, cy, cw, busy = let_go_first(w2, F, K, 0, P, st2, seen2, passages)
                        if not busy:
                            sp.end_spell(w2, F, K, e[E_RATIO])
                            e[E_TWIN_RELEASING] = 0.0
                            cx, cy, cw = sp.our_play(w2, F, K, j, leave2, seen2, sk2)
                    else:
                        cx, cy, cw = sp.our_play(w2, F, K, j, leave2, seen2, sk2)
                    ak._send(w2, K, j, cx, cy, cw)
                acc[:] = 0.0
                for _ in range(dk):
                    sp.before_tick(w2, touched, before)
                    ak.physics_tick(w2, F, K, cs, V, H, work)
                    sp.account(w2, F, K, m, touched, before, pf2, acc)
                gained = w2.hm[m, M_BANKED] - e[E_TWIN_BANK]
                e[E_TWIN_BANK] = w2.hm[m, M_BANKED]
                rew[q, cur] += gained + sp.penalty_of(acc, minor, major)
                stat[q, cur, X_TWIN] += gained


@njit
def _branch(w, st, seen, sk, leave, pf, F, K, P, passages, theta, fixed, hold, ticks, m, spell_end,
            ratio, minor, major, scratch, first):  # fmt: skip
    """Play on from here for `ticks`: the skill holds action `fixed` for `hold` decisions, then
    acts by `theta`; at the spell's end it lets go and goes back to its own play. Minus the mark's
    points and the costs; the observation at the start goes into `first`."""
    cs, V, H, work, touched, before, acc, o, mu = scratch
    dk = K.decision_ticks
    end = w.tick + ticks
    bank = w.hm[m, M_BANKED]
    total = 0.0
    defending, releasing, k = True, False, 0
    while w.tick < end and w.tick <= w.ends:
        if defending and (w.tick >= spell_end or not sp.legal(w, F, K, P, m)):
            defending, releasing = False, True
        for j in range(MAX_ROBOTS):
            if j == 0 and defending:
                ds.prepare(w, F, K, 0, P, st, seen, sk, m, o)
                if k == 0:
                    first[:] = o
                if k < hold:
                    mu[:] = fixed
                else:
                    ds.mlp(theta, o, mu)
                cx, cy, cw = ds.command(w, F, K, 0, P, st, seen, passages, m, mu, sk)
                k += 1
            elif j == 0 and releasing:
                cx, cy, cw, releasing = let_go_first(w, F, K, 0, P, st, seen, passages)
                if not releasing:
                    sp.end_spell(w, F, K, ratio)
                    cx, cy, cw = sp.our_play(w, F, K, j, leave, seen, sk)
            else:
                cx, cy, cw = sp.our_play(w, F, K, j, leave, seen, sk)
            ak._send(w, K, j, cx, cy, cw)
        acc[:] = 0.0
        for _ in range(dk):
            sp.before_tick(w, touched, before)
            ak.physics_tick(w, F, K, cs, V, H, work)
            sp.account(w, F, K, m, touched, before, pf, acc)
        total -= sp.penalty_of(acc, minor, major)
    return total - (w.hm[m, M_BANKED] - bank)


@nb.njit(parallel=True, cache=True, error_model="numpy")
def _vines(S, ST, SEENS, SK, E, LEAVE, PF, BRANCHES, base, F, K, P, passages, theta, step, noise,
           odds, hold, ticks, samples, minor, major, obs, eps, gain):  # fmt: skip
    """Pairs of branches from states of the skill's own spells: the same world twice, drawing
    from the same stream, with the skill's action nudged by +eps and -eps for `hold` decisions;
    `gain` is what each branch is worth."""
    A, B = BRANCHES
    for q in nb.prange(S.shape[0]):
        _vine_world(q, S, ST, SEENS, SK, E, LEAVE, PF, A, B, base, F, K, P, passages, theta, step,
                    noise, odds, hold, ticks, samples, minor, major, obs, eps, gain)  # fmt: skip


@njit
def _vine_world(q, S, ST, SEENS, SK, E, LEAVE, PF, A, B, base, F, K, P, passages, theta, step,
                noise, odds, hold, ticks, samples, minor, major, obs, eps, gain):  # fmt: skip
    """One world's part of `_vines`, kept out of the parallel loop's body for the same reason as
    `_rollout_world`."""
    count = obs.shape[1]
    dk = K.decision_ticks
    if True:
        w, st, seen, sk, e, leave, pf = S[q], ST[q], SEENS[q], SK[q], E[q], LEAVE[q], PF[q]
        cs = np.empty(MAX_CONTACTS, CONTACT)
        V, H = np.empty((MAX_ROBOTS, 4, 2)), np.empty((MAX_ROBOTS, 4, 3))
        work = np.empty((5, 4))
        touched, before = np.empty(MAX_ROBOTS), np.empty(MAX_ROBOTS + 1)
        o, mu = np.empty(ds.OBS_SIZE), np.empty(ds.N_ACT)
        acc = np.empty(sp.N_ACC)
        scratch = (cs, V, H, work, touched, before, acc, o, mu)
        a, center = np.empty(ds.N_ACT), np.empty(ds.N_ACT)
        sta, seena, ska, leavea, pfa = np.empty(STATE), np.empty((MAX_ROBOTS, SEEN)), \
            np.empty(ds.K_SIZE), np.empty(MAX_ROBOTS), np.empty(MAX_ROBOTS)
        made = 0
        while made < count:
            if e[E_TOTAL] == 0.0 or w.tick > e[E_TOTAL]:
                e[E_MATCH] += 1.0
                match = np.uint64(q) << np.uint64(20) ^ np.uint64(e[E_MATCH])
                seed = _mix(np.uint64(base) ^ _mix(match))
                e[E_TOTAL] = sp.new_match(S, q, F, K, seed >> np.uint64(1), samples, leave)
                e[E_QUIT] = leave[0]
                reset(st, seen)
                ds.reset_memory(sk)
                pf[:] = 0.0
                e[E_PHASE], e[E_MARK], e[E_RELEASING] = OFF, -1.0, 0.0
                first = 100.0 if e[E_MATCH] == 1.0 else 8.0
                e[E_NEXT] = SETTLE_TICKS + _uni(w, 0.0, first) / TICK
                continue
            tick = w.tick
            m = int(e[E_MARK])
            if e[E_PHASE] == SPELL and (tick >= e[E_UNTIL] or not sp.legal(w, F, K, P, m)):
                e[E_PHASE], e[E_RELEASING] = OFF, 1.0
                e[E_NEXT] = tick + _uni(w, GAP_S[0], GAP_S[1]) / TICK
            soon = tick < e[E_QUIT] - (sp.SPELL_S[0] + sp.TAIL_S) / TICK
            free = e[E_RELEASING] == 0.0
            if e[E_PHASE] == OFF and free and tick >= SETTLE_TICKS and tick >= e[E_NEXT] and soon:
                m = -1
                if ds._hub_at(w, K, 1 - w.team[0], tick):
                    m = sp.choose_mark(w, F, K, P, st, seen, _rnd(w))
                if m < 0:
                    e[E_NEXT] = tick + 0.5 / TICK
                else:
                    if _rnd(w) < TELEPORT:
                        sp.place_near(w, F, m, _uni(w, sp.START_M[0], sp.START_M[1]))
                    e[E_RATIO] = _uni(w, sp.RATIO[0], sp.RATIO[1])
                    sp.begin_spell(w, m, e[E_RATIO])
                    e[E_PHASE], e[E_MARK] = SPELL, m
                    spell = _uni(w, sp.SPELL_S[0], sp.SPELL_S[1])
                    e[E_UNTIL] = tick + int(round(spell / TICK / dk)) * dk
            m = int(e[E_MARK])
            if e[E_PHASE] == SPELL and _rnd(w) < odds:
                key = np.uint64(q) << np.uint64(40) ^ np.uint64(e[E_MATCH]) << np.uint64(20)
                rng = _mix(np.uint64(base) ^ _mix(key ^ np.uint64(tick)))
                ds.observe(w, F, K, 0, m, P, st, seen, sk, o)
                ds.mlp(theta, o, center)
                for side in range(2):
                    sign = 1.0 if side == 0 else -1.0
                    for c in range(ds.N_ACT):
                        a[c] = center[c] + sign * step * noise[q, made, c]
                    X = A if side == 0 else B
                    X[q] = S[q]
                    X[q].rng = rng
                    sta[:], seena[:], ska[:], leavea[:], pfa[:] = st, seen, sk, leave, pf
                    gain[q, made, side] = _branch(
                        X[q], sta, seena, ska, leavea, pfa, F, K, P, passages, theta, a, hold,
                        ticks, m, e[E_UNTIL], e[E_RATIO], minor, major, scratch, obs[q, made],
                    )
                eps[q, made] = noise[q, made]
                made += 1
            for j in range(MAX_ROBOTS):
                cx = cy = cw = 0.0
                if tick >= SETTLE_TICKS:
                    if j == 0 and e[E_PHASE] == SPELL:
                        ds.prepare(w, F, K, 0, P, st, seen, sk, m, o)
                        ds.mlp(theta, o, mu)
                        cx, cy, cw = ds.command(w, F, K, 0, P, st, seen, passages, m, mu, sk)
                    elif j == 0 and e[E_RELEASING] == 1.0:
                        cx, cy, cw, busy = let_go_first(w, F, K, 0, P, st, seen, passages)
                        if not busy:
                            sp.end_spell(w, F, K, e[E_RATIO])
                            e[E_RELEASING] = 0.0
                            cx, cy, cw = sp.our_play(w, F, K, j, leave, seen, sk)
                    else:
                        cx, cy, cw = sp.our_play(w, F, K, j, leave, seen, sk)
                ak._send(w, K, j, cx, cy, cw)
            for _ in range(dk):
                sp.before_tick(w, touched, before)
                ak.physics_tick(w, F, K, cs, V, H, work)
                sp.account(w, F, K, m, touched, before, pf, acc)


def vine_loss(params, norm, obs, eps, coef, old_mu, kappa):
    mu = forward(params["pi"], normed(obs, norm["mean"], norm["std"]))
    ascent = (coef[:, None] * eps * mu).sum(-1).mean()
    near = mx.square(mu - old_mu).sum(-1).mean()
    return -ascent + kappa * near, near


class Worlds:
    """Matches that go on from one rollout to the next, and the buffers of one rollout."""

    def __init__(self, worlds: int, steps: int, threads: int, seed: int):
        g = game(sp.GAME)
        self.K, self.F = _kernel_config(g, None), g.field.arrays
        self.P, self.passages = settings(), passage_table(g)
        self.samples = round((g.teleop[1] - g.teleop[0]) / DT) + SETTLE_TICKS // 5
        self.minor, self.major = (float(v) for v in g.scoring.fouls)
        self.threads, self.seed = threads, int(seed)
        n, T = worlds, steps
        self.S = np.zeros(n, ak.WORLD)
        self.ST, self.SEENS = np.zeros((n, STATE)), np.zeros((n, MAX_ROBOTS, SEEN))
        self.SK, self.E = np.zeros((n, ds.K_SIZE)), np.zeros((n, E_SIZE))
        self.LEAVE, self.PF = np.zeros((n, MAX_ROBOTS)), np.zeros((n, MAX_ROBOTS))
        self.twins = (
            np.zeros(n, ak.WORLD), np.zeros((n, STATE)), np.zeros((n, MAX_ROBOTS, SEEN)),
            np.zeros((n, ds.K_SIZE)), np.zeros((n, MAX_ROBOTS)), np.zeros((n, MAX_ROBOTS)),
        )  # fmt: skip
        self.obs = np.zeros((n, T, ds.OBS_SIZE))
        self.priv = np.zeros((n, T, ds.PRIV_SIZE))
        self.act, self.mean = np.zeros((n, T, ds.N_ACT)), np.zeros((n, T, ds.N_ACT))
        self.rew, self.done = np.zeros((n, T)), np.zeros((n, T), np.uint8)
        self.stat = np.zeros((n, T, N_STAT))
        self.last_obs, self.last_priv = np.zeros((n, ds.OBS_SIZE)), np.zeros((n, ds.PRIV_SIZE))
        self.open = np.zeros(n, np.uint8)

    def run(self, theta: np.ndarray, std: np.ndarray, noise: np.ndarray, teacher: bool) -> None:
        self.rew[:] = 0.0
        self.done[:] = 0
        self.stat[:] = 0.0
        with thread_limit(self.threads):
            _rollout(self.S, self.ST, self.SEENS, self.SK, self.E, self.LEAVE, self.PF,
                     self.twins, np.uint64(self.seed), self.F, self.K, self.P, self.passages,
                     np.ascontiguousarray(theta, float), np.asarray(std, float), noise,
                     bool(teacher), self.samples, self.minor, self.major, self.obs, self.priv,
                     self.act, self.mean, self.rew, self.done, self.stat, self.last_obs,
                     self.last_priv, self.open)  # fmt: skip


class Vines(Worlds):
    """Worlds that give pairs of branches instead of rollouts."""

    def __init__(self, worlds: int, count: int, threads: int, seed: int):
        super().__init__(worlds, 1, threads, seed)
        n = worlds
        self.branches = (np.zeros(n, ak.WORLD), np.zeros(n, ak.WORLD))
        self.vobs = np.zeros((n, count, ds.OBS_SIZE))
        self.eps = np.zeros((n, count, ds.N_ACT))
        self.gain = np.zeros((n, count, 2))

    def grow(self, theta, step: float, noise, odds: float, hold: int, seconds: float) -> None:
        ticks = int(seconds / TICK)
        with thread_limit(self.threads):
            _vines(self.S, self.ST, self.SEENS, self.SK, self.E, self.LEAVE, self.PF,
                   self.branches, np.uint64(self.seed), self.F, self.K, self.P, self.passages,
                   np.ascontiguousarray(theta, float), float(step), noise, float(odds), int(hold),
                   ticks, self.samples, self.minor, self.major, self.vobs, self.eps,
                   self.gain)  # fmt: skip


# --- networks ---------------------------------------------------------------------------


def init_mlp(rng, n: int, h: int, k: int, out_scale: float) -> dict:
    return {
        "w1": rng.normal(0.0, 1.0 / math.sqrt(n), (n, h)).astype(np.float32),
        "b1": np.zeros(h, np.float32),
        "w2": rng.normal(0.0, 1.0 / math.sqrt(h), (h, h)).astype(np.float32),
        "b2": np.zeros(h, np.float32),
        "w3": rng.normal(0.0, out_scale / math.sqrt(h), (h, k)).astype(np.float32),
        "b3": np.zeros(k, np.float32),
    }


def forward(p, x):
    a = mx.tanh(x @ p["w1"] + p["b1"])
    b = mx.tanh(a @ p["w2"] + p["b2"])
    return b @ p["w3"] + p["b3"]


def normed(x, mean, std):
    return mx.clip((x - mean) / std, -10.0, 10.0)


def log_prob(mu, log_std, a):
    z = (a - mu) * mx.exp(-log_std)
    return (-0.5 * z * z - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)


def np_log_prob(mu, log_std, a):
    z = (a - mu) * np.exp(-log_std)
    return (-0.5 * z * z - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)


class Model:
    def __init__(self, params: dict, norm: dict):
        self.params = tree_map(mx.array, params)
        self.norm = {k: mx.array(v) for k, v in norm.items()}
        self.opt = optim.Adam(learning_rate=LR)

    def theta(self) -> np.ndarray:
        net = {k: np.array(v, float) for k, v in self.params["pi"].items()}
        mean, std = (np.array(self.norm[k], float) for k in ("mean", "std"))
        return ds.flatten(net, mean, std)

    def std(self) -> np.ndarray:
        return np.exp(np.array(self.params["log_std"], float))

    def values(self, obs: np.ndarray, priv: np.ndarray) -> np.ndarray:
        out = []
        for k in range(0, len(obs), 65536):
            x = mx.array(np.concatenate([obs[k : k + 65536], priv[k : k + 65536]], 1), mx.float32)
            v = forward(self.params["vf"], normed(x, self.norm["cmean"], self.norm["cstd"]))
            out.append(np.array(v[:, 0], float))
        return np.concatenate(out) if out else np.zeros(0)

    def save(self, path: Path, extra: dict) -> None:
        flat = {f"{k}": np.array(v) for k, v in tree_flatten(self.params)}
        flat = {k.replace(".", "/"): v for k, v in flat.items()}
        flat |= {f"norm/{k}": np.array(v) for k, v in self.norm.items()}
        flat |= {f"opt/{k}": np.array(v) for k, v in tree_flatten(self.opt.state)}
        flat["meta"] = np.array(json.dumps(extra))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **flat)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> tuple[Model, dict]:
        with np.load(path) as f:
            params, norm, opt = {}, {}, []
            for k in f.files:
                if k.startswith("norm/"):
                    norm[k[5:]] = f[k]
                elif k.startswith("opt/"):
                    opt.append((k[4:], mx.array(f[k])))
                elif k != "meta":
                    params[k.replace("/", ".")] = f[k]
            meta = json.loads(str(f["meta"]))
        model = cls(tree_unflatten(list(params.items())), norm)
        if opt:
            model.opt.state = tree_unflatten(opt)
        return model, meta


def ppo_loss(params, norm, obs, priv, act, old_logp, adv, ret, entropy):
    x = normed(obs, norm["mean"], norm["std"])
    mu = forward(params["pi"], x)
    logp = log_prob(mu, params["log_std"], act)
    ratio = mx.exp(logp - old_logp)
    surrogate = mx.minimum(ratio * adv, mx.clip(ratio, 0.8, 1.2) * adv).mean()
    c = normed(mx.concatenate([obs, priv], 1), norm["cmean"], norm["cstd"])
    value_loss = mx.square(forward(params["vf"], c)[:, 0] - ret).mean()
    beyond = mx.square(mx.maximum(mx.abs(mu) - 1.0, 0.0)).sum(-1).mean()
    loss = -surrogate + 0.5 * value_loss + 0.01 * beyond - entropy * params["log_std"].sum()
    return loss, (value_loss, ((ratio - 1.0) - (logp - old_logp)).mean())


def bc_loss(params, norm, obs, priv, act, ret):
    mu = forward(params["pi"], normed(obs, norm["mean"], norm["std"]))
    c = normed(mx.concatenate([obs, priv], 1), norm["cmean"], norm["cstd"])
    value_loss = mx.square(forward(params["vf"], c)[:, 0] - ret).mean()
    return mx.square(mu - act).sum(-1).mean() + 0.5 * value_loss, value_loss


def advantages(rew, done, values, last, open_, gamma, lam):
    """GAE over (worlds, steps); `values` (worlds, steps), `last` the values after the last."""
    n, T = rew.shape
    adv = np.zeros((n, T))
    run = np.zeros(n)
    nxt = np.where(open_ == 1, last, 0.0)
    for t in range(T - 1, -1, -1):
        d = done[:, t] == 1
        nv = np.where(d, 0.0, nxt)
        run = rew[:, t] + gamma * nv - values[:, t] + gamma * lam * np.where(d, 0.0, run)
        adv[:, t] = run
        nxt = values[:, t]
    return adv, adv + values


# --- the run ----------------------------------------------------------------------------


def _say(log: Path, **fields) -> None:
    line = json.dumps({"time": time.strftime("%H:%M:%S")} | fields)
    print(line, flush=True)
    with log.open("a") as f:
        f.write(line + "\n")


def _trouble() -> str:
    """A reason to pause: heavy thermal pressure, swap or the laptop's disk running out."""
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    swap = float(out.split("used = ")[1].split("M")[0]) if "used = " in out else 0.0
    if swap > SWAP_LIMIT_MB:
        return f"swap {swap:.0f} MB"
    free = shutil.disk_usage("/System/Volumes/Data").free / 1e9
    if free < DISK_FLOOR_GB:
        return f"disk {free:.1f} GB"
    level = subprocess.run(
        ["notifyutil", "-g", "com.apple.system.thermalpressurelevel"],
        capture_output=True, text=True,
    ).stdout.split()  # fmt: skip
    if len(level) >= 2 and level[1].isdigit() and int(level[1]) >= 2:
        return f"thermal pressure {level[1]}"
    return ""


def _dirs(run: str) -> tuple[Path, Path]:
    return RUNS / run, MIRROR / run


def _store(model: Model, name: str, run: str, meta: dict) -> None:
    out, mirror = _dirs(run)
    for d in (out, mirror):
        try:
            model.save(d / name, meta)
        except OSError as err:
            print(f"could not write {d / name}: {err}", flush=True)


def _latest(run: str, name: str = "last.npz") -> Path | None:
    found = [d / name for d in _dirs(run) if (d / name).exists()]
    if not found:
        return None
    return max(found, key=lambda p: json.loads(str(np.load(p)["meta"])).get("iteration", -1))


def _summary(w: Worlds) -> dict:
    s = w.stat.reshape(-1, N_STAT)
    spell_s = w.rew.size * TICK * w.K.decision_ticks
    acc = s[:, X_ACC:]
    fouls = acc[:, sp.A_MINOR] + acc[:, sp.A_MAJOR] + acc[:, sp.A_ZONE]
    return {
        "episodes": int(w.done.sum()),
        "reward per s": float(w.rew.sum() / spell_s),
        "mark points per s": float(s[:, X_SPELL].sum() / spell_s),
        "tail points per s": float(s[:, X_TAIL].sum() / spell_s),
        "over the shadow per s": float(
            (s[:, X_TWIN].sum() - s[:, X_SPELL].sum() - s[:, X_TAIL].sum()) / spell_s
        ),
        "fouls per s": float(fouls.sum() / spell_s),
        "crashes per 100 s": float(100.0 * acc[:, sp.A_CRASH].sum() / spell_s),
        "shoved per 100 s": float(100.0 * acc[:, sp.A_SHOVED].sum() / spell_s),
        "contact share": float(acc[:, sp.A_CONTACT].sum() / spell_s),
    }


def clone(run: str, worlds: int, steps: int, threads: int, rounds: int, epochs: int) -> Model:
    """Behaviour cloning of the shadow, and a critic fitted to the shadow's returns."""
    log = _dirs(run)[0] / "log.jsonl"
    w = Worlds(worlds, steps, threads, seed=1)
    obs, priv, act, ret = [], [], [], []
    noise = np.zeros((worlds, steps, ds.N_ACT))
    dummy = np.zeros(1)
    for k in range(rounds):
        t = time.time()
        w.run(dummy, np.zeros(ds.N_ACT), noise, teacher=True)
        _, r = advantages(w.rew, w.done, np.zeros_like(w.rew), np.zeros(worlds), w.open, 0.995, 1.0)
        obs.append(w.obs.reshape(-1, ds.OBS_SIZE).copy())
        priv.append(w.priv.reshape(-1, ds.PRIV_SIZE).copy())
        act.append(w.act.reshape(-1, ds.N_ACT).copy())
        ret.append(r.reshape(-1))
        _say(log, stage="clone data", round=k, seconds=round(time.time() - t, 1), **_summary(w))
    obs, priv, act, ret = (np.concatenate(x) for x in (obs, priv, act, ret))
    c = np.concatenate([obs, priv], 1)
    norm = {
        "mean": obs.mean(0), "std": np.maximum(obs.std(0), STD_FLOOR),
        "cmean": c.mean(0), "cstd": np.maximum(c.std(0), STD_FLOOR),
    }  # fmt: skip
    norm = {k: v.astype(np.float32) for k, v in norm.items()}
    rng = np.random.default_rng(0)
    params = {
        "pi": init_mlp(rng, ds.OBS_SIZE, HIDDEN, ds.N_ACT, 0.1),
        "vf": init_mlp(rng, ds.OBS_SIZE + ds.PRIV_SIZE, CRITIC_HIDDEN, 1, 1.0),
        "log_std": np.full(ds.N_ACT, math.log(0.3), np.float32),
    }
    model = Model(params, norm)
    model.opt = optim.Adam(learning_rate=1e-3)
    grad = mx.value_and_grad(bc_loss)
    data = [mx.array(x, mx.float32) for x in (obs, priv, act, ret)]
    n = len(obs)
    for epoch in range(epochs):
        order = rng.permutation(n)
        total = vtotal = 0.0
        for k in range(0, n - BATCH + 1, BATCH):
            idx = mx.array(order[k : k + BATCH])
            (loss, vloss), g = grad(model.params, model.norm, *(x[idx] for x in data))
            g = {key: v for key, v in g.items() if key != "log_std"} | {
                "log_std": mx.zeros_like(model.params["log_std"])
            }
            g, _ = optim.clip_grad_norm(g, 1.0)
            model.opt.update(model.params, g)
            mx.eval(model.params, model.opt.state)
            total, vtotal = total + float(loss), vtotal + float(vloss)
        batches = max(n // BATCH, 1)
        _say(log, stage="clone fit", epoch=epoch, loss=total / batches, value_loss=vtotal / batches)
    model.opt = optim.Adam(learning_rate=LR)
    return model


def validate(theta: np.ndarray, n: int, threads: int, cache: dict) -> dict:
    """The skill against no defense and the shadow on validation cases, in points per second of
    spell: denied, less the points its costs are worth; and what pushing gives of its denial."""
    c = cache.setdefault("cases", sp.cases(n, VALID_SEED))
    for arm in ("none", "shadow"):
        if arm not in cache:
            cache[arm] = sp.play(arm, c, threads=threads)
    arms = {
        "none": cache["none"],
        "shadow": cache["shadow"],
        "skill": sp.play("skill", c, theta, threads=threads),
        "skill gentle": sp.play("skill", c, theta, gentle=True, threads=threads),
    }
    r = sp.compare(arms)
    out = {}
    for arm in ("shadow", "skill"):
        o = arms[arm]
        valid = (cache["none"][:, sp.V_VALID] == 1) & (o[:, sp.V_VALID] == 1)
        spell = o[valid, sp.V_SPELL_S].sum()
        cost = sp.penalty_rows(o[valid, sp.V_ACC :]).sum() / spell
        out[arm] = {
            "denied per s": r[arm]["denied per spell s"].mean,
            "share": r[arm]["denial share"].mean,
            "fouls per s": r[arm]["fouls per spell s"].mean,
            "pin count share": r[arm]["pin count share"].mean,
            "crashes per 100": r[arm]["crashes per 100 spells"].mean,
            "score": r[arm]["denied per spell s"].mean - cost,
        }
    out["skill"]["push share"] = r["skill"]["push share"].mean
    return out


def _wait_out_trouble(log: Path) -> None:
    why = _trouble()
    while why:
        _say(log, stage="pause", why=why)
        time.sleep(60)
        why = _trouble()


def _checkpoint(model, meta, run, it, args, threads, cache, log) -> None:
    if it % args.valid_every == 0:
        v = validate(model.theta(), args.valid, threads, cache)
        better = bool(v["skill"]["score"] > meta["best"])
        if better:
            meta["best"] = v["skill"]["score"]
        _say(log, stage="validate", iteration=it, best=better, **v)
        if better:
            _store(model, "best.npz", run, meta)
        _store(model, f"it{it:04d}.npz", run, meta)
    _store(model, "last.npz", run, meta)


def vines(model, meta, run, stop_at, worlds, threads, args, cache, log) -> None:
    """Improve the skill from paired branches: for each pair, how much better the action nudged
    by +eps did than the one nudged by -eps, on the same world and stream, moves the network's
    action along eps; a penalty keeps each step near the last network."""
    w = Vines(worlds, args.count, threads, seed=5000 + meta["iteration"])
    rng = np.random.default_rng([11, meta["iteration"]])
    grad = mx.value_and_grad(vine_loss, argnums=0)
    model.opt = optim.Adam(learning_rate=args.vine_lr)
    while time.time() < stop_at:
        _wait_out_trouble(log)
        t = time.time()
        it = meta["iteration"] + 1
        noise = rng.standard_normal((worlds, args.count, ds.N_ACT))
        w.grow(model.theta(), args.step, noise, args.odds, args.hold, args.horizon)
        t_grow = time.time() - t
        obs = w.vobs.reshape(-1, ds.OBS_SIZE)
        eps = w.eps.reshape(-1, ds.N_ACT)
        gain = w.gain.reshape(-1, 2)
        diff = gain[:, 0] - gain[:, 1]
        coef = diff / (diff.std() + 1e-8)
        x = mx.array(obs, mx.float32)
        old_mu = forward(model.params["pi"], normed(x, model.norm["mean"], model.norm["std"]))
        data = [x, mx.array(eps, mx.float32), mx.array(coef, mx.float32), old_mu]
        n = len(obs)
        near = 0.0
        updates = 0
        for _ in range(args.vine_epochs):
            order = rng.permutation(n)
            for k in range(0, n - BATCH + 1, BATCH):
                idx = mx.array(order[k : k + BATCH])
                (_, nr), g = grad(model.params, model.norm, *(d[idx] for d in data), args.kappa)
                g, _ = optim.clip_grad_norm(g, 1.0)
                model.opt.update(model.params, g)
                mx.eval(model.params, model.opt.state)
                near, updates = near + float(nr), updates + 1
        meta["iteration"] = it
        along = (diff[:, None] * eps).mean(0) / (2.0 * args.step)
        _say(log, stage="vine", iteration=it, grow_s=round(t_grow, 1),
             update_s=round(time.time() - t - t_grow, 1), pairs=int(n),
             value_per_s=float(gain.mean() / args.horizon),
             diff_sd=float(diff.std()), along=along.round(3).tolist(),
             moved=near / max(updates, 1))  # fmt: skip
        _checkpoint(model, meta, run, it, args, threads, cache, log)
    _say(log, stage="stopped", iteration=meta["iteration"])


def train(run: str, minutes: float, worlds: int, steps: int, threads: int, args) -> None:
    out, mirror = _dirs(run)
    out.mkdir(parents=True, exist_ok=True)
    mirror.mkdir(parents=True, exist_ok=True)
    log = out / "log.jsonl"
    stop_at = time.time() + 60.0 * minutes
    found = _latest(run)
    if found is not None:
        model, meta = Model.load(found)
        _say(log, stage="resume", path=str(found), iteration=meta["iteration"])
        if args.reset_best:
            meta["best"] = -1e9
    else:
        found = _latest(run, "clone.npz")
        if found is not None:
            model, meta = Model.load(found)
        else:
            model = clone(run, worlds, steps, threads, args.clone_rounds, args.clone_epochs)
            meta = {"iteration": 0, "best": -1e9}
            _store(model, "clone.npz", run, meta)
        meta = {"iteration": 0, "best": -1e9}
    cache: dict = {}
    if meta["iteration"] == 0:
        v = validate(model.theta(), args.valid, threads, cache)
        _say(log, stage="validate", iteration=0, **v)
        meta["best"] = v["skill"]["score"]
        _store(model, "best.npz", run, meta)
    if args.mode == "vine":
        vines(model, meta, run, stop_at, worlds, threads, args, cache, log)
        return
    w = Worlds(worlds, steps, threads, seed=1000 + meta["iteration"])
    rng = np.random.default_rng([7, meta["iteration"]])
    grad = mx.value_and_grad(ppo_loss, argnums=0)
    while time.time() < stop_at:
        why = _trouble()
        while why:
            _say(log, stage="pause", why=why)
            time.sleep(60)
            why = _trouble()
        t = time.time()
        it = meta["iteration"] + 1
        noise = rng.standard_normal((worlds, steps, ds.N_ACT))
        theta, std = model.theta(), model.std()
        w.run(theta, std, noise, teacher=False)
        t_roll = time.time() - t
        obs = w.obs.reshape(-1, ds.OBS_SIZE)
        priv = w.priv.reshape(-1, ds.PRIV_SIZE)
        act, mean = w.act.reshape(-1, ds.N_ACT), w.mean.reshape(-1, ds.N_ACT)
        values = model.values(obs, priv).reshape(worlds, steps)
        last = model.values(w.last_obs, w.last_priv)
        adv, ret = advantages(w.rew, w.done, values, last, w.open, args.gamma, args.lam)
        adv, ret = adv.reshape(-1), ret.reshape(-1)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        old = np_log_prob(mean, np.log(std), act)
        data = [mx.array(x, mx.float32) for x in (obs, priv, act, old, adv, ret)]
        n = len(obs)
        kl = vloss = 0.0
        updates = 0
        for _ in range(args.epochs):
            order = rng.permutation(n)
            for k in range(0, n - BATCH + 1, BATCH):
                idx = mx.array(order[k : k + BATCH])
                (_, (vl, k_l)), g = grad(model.params, model.norm, *(x[idx] for x in data),
                                         args.entropy)  # fmt: skip
                g, _ = optim.clip_grad_norm(g, 1.0)
                model.opt.update(model.params, g)
                model.params["log_std"] = mx.clip(model.params["log_std"], math.log(0.05), 0.0)
                mx.eval(model.params, model.opt.state)
                kl, vloss, updates = kl + float(k_l), vloss + float(vl), updates + 1
        meta["iteration"] = it
        _say(log, stage="ppo", iteration=it, rollout_s=round(t_roll, 1),
             update_s=round(time.time() - t - t_roll, 1), kl=kl / max(updates, 1),
             value_loss=vloss / max(updates, 1), std=model.std().round(3).tolist(),
             **_summary(w))  # fmt: skip
        if it % args.valid_every == 0:
            v = validate(model.theta(), args.valid, threads, cache)
            better = bool(v["skill"]["score"] > meta["best"])
            if better:
                meta["best"] = v["skill"]["score"]
            _say(log, stage="validate", iteration=it, best=better, **v)
            if better:
                _store(model, "best.npz", run, meta)
            _store(model, f"it{it:04d}.npz", run, meta)
        _store(model, "last.npz", run, meta)
    _say(log, stage="stopped", iteration=meta["iteration"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("action", choices=("train",))
    p.add_argument("--run", default="main")
    p.add_argument("--minutes", type=float, default=60.0)
    p.add_argument("--worlds", type=int, default=4096)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.9)
    p.add_argument("--entropy", type=float, default=0.0)
    p.add_argument("--clone-rounds", type=int, default=4)
    p.add_argument("--clone-epochs", type=int, default=30)
    p.add_argument("--valid", type=int, default=1500)
    p.add_argument("--valid-every", type=int, default=10)
    p.add_argument("--reset-best", action="store_true", help="after a change of the reward")
    p.add_argument("--mode", choices=("ppo", "vine"), default="ppo")
    p.add_argument("--count", type=int, default=4, help="vine: pairs per world and round")
    p.add_argument("--step", type=float, default=0.25, help="vine: size of the nudge")
    p.add_argument("--odds", type=float, default=0.12, help="vine: chance per decision")
    p.add_argument("--hold", type=int, default=6, help="vine: decisions the nudge is held")
    p.add_argument("--horizon", type=float, default=6.0, help="vine: s each branch plays")
    p.add_argument("--kappa", type=float, default=1.0, help="vine: pull toward the last network")
    p.add_argument("--vine-lr", type=float, default=1e-4)
    p.add_argument("--vine-epochs", type=int, default=3)
    args = p.parse_args()
    train(args.run, args.minutes, args.worlds, args.steps, args.threads, args)


if __name__ == "__main__":
    main()
