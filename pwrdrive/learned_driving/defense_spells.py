"""Spells of defense on one mark inside full matches of human-like robots: where the learned skill
trains, and the paired test of it against the shadow and against no defense at all.

A spell starts while the mark's hub is active, lasts 4 to 12 s, and is followed by 8 s in which
our robot is back at its own play. Those 8 s count too, since points only put off are not denied.
The test plays every case once per arm on the same seed and the same robots; until the spell
starts every arm is the same match, and from then on the world draws from the same new stream.

    uv run python -m pwrdrive.learned_driving.defense_spells --skill PATH --cases 4000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pwrdrive.jit_cache import nb

from . import arena_kernel as ak
from . import defense_skill as ds
from .arena_config import MAX_ROBOTS
from .config import TICK
from .contact import CONTACT, MAX_CONTACTS
from .defense import (
    P_HANDS_OFF,
    SEEN,
    STATE,
    _pick_mark,
    _watch_scores,
    deny_point,
    let_go_first,
    passage_table,
    reset,
    settings,
    shadow_follow,
)
from .defense_eval import Interval, _kernel_config, interval, ratio_interval
from .env import thread_limit
from .field import REPO_ROOT
from .geometry import njit, robot_gap, structure_gap
from .human_config import game
from .human_kernel import (
    DEAD,
    DEFEND,
    M_BANKED,
    M_MODE,
    T_DIES_AT,
    go_climb,
    must_not_touch,
    resume_driving,
)
from .human_sim import DT, SETTLE_TICKS, _start, human_decide
from .kernel import _mix, _uni

OUT = REPO_ROOT / "runs" / "learned_driving" / "defense" / "stage3"
GAME = "2026"
TAIL_S = 8.0
SPELL_S = (4.0, 12.0)
START_M = (1.5, 8.0)
RATIO = (0.6, 1.6)  # our pushing force over that of a robot of its kind
NEW_TOUCH_S = 0.5
RESEED = np.uint64(0x5DEECE66D2F1A3B7)

# Counted per physics tick: our fouls, crashes into structures (ours, and opponents' while we
# touch them), impact price on structures, contact with the mark and how far it went backward.
(A_MINOR, A_MAJOR, A_ZONE, A_CRASH, A_SHOVED, A_STRUCT, A_CONTACT, A_BACK, A_JAMMED,
 A_PIN) = range(10)  # fmt: skip
N_ACC = 10
ARMS = {"none": 0, "shadow": 1, "skill": 2}
NONE, SHADOW, SKILL = 0, 1, 2
# Per case of the test.
(V_VALID, V_MARK_SPELL, V_MARK_TAIL, V_THEIRS, V_OURS, V_SPELL_S, V_DEFENDED_S, V_START_M,
 V_ACC) = range(9)  # fmt: skip
V_SIZE = V_ACC + N_ACC


@njit
def new_match(S, q, F, K, seed, samples, leave):
    """A fresh full match in world `q`, as `defense_eval` plays it; its last tick."""
    w = S[q]
    S[q] = ak._BLANK[0]
    w.rng = _mix(np.uint64(seed) ^ np.uint64(0x9FB21C651E98DF25))
    w.seed = seed
    _start(w, F, K, np.full(MAX_ROBOTS, -1), np.full(MAX_ROBOTS, -1))
    w.ht[0, T_DIES_AT] = 1e9
    total = samples * 5
    w.ends = total
    for j in range(MAX_ROBOTS):
        leave[j] = total - _uni(w, 8.0, 24.0) / TICK
    return total


@njit
def legal(w, F, K, P, m):
    return w.hm[m, M_MODE] != DEAD and not must_not_touch(w, F, K, 0, m, 0.0)


@njit
def _candidate(w, F, K, P, i):
    return (
        w.team[i] != w.team[0]
        and w.hm[i, M_MODE] != DEAD
        and not must_not_touch(w, F, K, 0, i, P[P_HANDS_OFF])
    )


@njit
def choose_mark(w, F, K, P, st, seen, u):
    """For `u` under 0.5 the opponent the shadow would mark, else one drawn by `u`."""
    count = 0
    for i in range(w.n):
        count += _candidate(w, F, K, P, i)
    if count == 0:
        return -1
    if u < 0.5:
        m = _pick_mark(w, F, K, 0, st, seen)
        if m >= 0:
            return m
        u = 0.75
    k = min(int((2.0 * u - 1.0) * count), count - 1)
    for i in range(w.n):
        if _candidate(w, F, K, P, i):
            if k == 0:
                return i
            k -= 1
    return -1


@njit
def place_near(w, F, m, d):
    """Our robot moved to a free spot `d` m from the mark, standing; False if none was found."""
    for _ in range(24):
        a = _uni(w, 0.0, 2.0 * np.pi)
        x, y = w.x[m] + d * np.cos(a), w.y[m] + d * np.sin(a)
        if not (0.5 < x < F.length - 0.5 and 0.5 < y < F.width - 0.5):
            continue
        if structure_gap(F, x, y, w.yaw[0], w.half[0]) < 0.15:
            continue
        free = True
        for i in range(1, w.n):
            gap = robot_gap(x, y, w.yaw[0], w.half[0], w.x[i], w.y[i], w.yaw[i], w.half[i])
            free = free and gap > 0.4
        if free:
            w.x[0], w.y[0], w.vx[0], w.vy[0], w.w[0] = x, y, 0.0, 0.0, 0.0
            w.prev[0, 0] = w.prev[0, 1] = 0.0
            return True
    return False


@njit
def begin_spell(w, m, ratio):
    w.plant[0, 2] *= ratio
    w.plant[0, 5] *= ratio
    w.behaviour[0], w.role[0], w.mark[0] = ak.BRAIN, ak.DEFENDER, m
    w.hm[0, M_MODE] = DEFEND


@njit
def end_spell(w, F, K, ratio):
    w.plant[0, 2] /= ratio
    w.plant[0, 5] /= ratio
    w.behaviour[0] = ak.HUMAN
    resume_driving(w, F, K, 0)


@njit
def our_play(w, F, K, j, leave, seen, sk):
    """Robot `j`'s own play, a climb at the end of the match included."""
    if j == 0:
        _watch_scores(w, F, K, 0, seen)
        ds.remember(w, 0, sk, TICK * K.decision_ticks)
    if w.tick > leave[j]:
        leave[j] = 1e18
        go_climb(w, F, K, j)
    return human_decide(w, F, K, j)


@njit
def before_tick(w, touched, before):
    for i in range(w.n):
        touched[i] = w.touch[0, i]
        before[i] = w.shitmax[i] * ak.HIT_FADE
    before[MAX_ROBOTS] = w.c_shit[0]


@njit
def account(w, F, K, m, touched, before, pf, acc):
    """What the tick just played cost us, into `acc`."""
    pinning = False
    for i in range(w.n):
        if w.team[i] == w.team[0]:
            continue
        pinning = pinning or w.pin[0, i] > 0.0
        if w.pfouls[0, i] > pf[i]:
            acc[A_MINOR if w.pfouls[0, i] == 1 else A_MAJOR] += 1.0
        pf[i] = w.pfouls[0, i]
        if w.touch[0, i] == 0.0:
            if touched[i] > NEW_TOUCH_S and must_not_touch(w, F, K, 0, i, 0.0):
                acc[A_ZONE] += 1.0
            if i == m:
                acc[A_CONTACT] += TICK
                ux, uy, _ = ak._unit(w.tx[i] - w.x[i], w.ty[i] - w.y[i])
                acc[A_BACK] += max(-(w.vx[i] * ux + w.vy[i] * uy), 0.0) * TICK
        if w.shitmax[i] >= K.crash_speed > before[i] and w.touch[0, i] < 0.5:
            acc[A_SHOVED] += 1.0
    if w.shitmax[0] >= K.crash_speed > before[0]:
        acc[A_JAMMED if ak._shoved(w, K, 0) else A_CRASH] += 1.0
    acc[A_STRUCT] += w.c_shit[0] - before[MAX_ROBOTS]
    if pinning:
        acc[A_PIN] += TICK


# Points per foul, as a share of its value in the manual, and per crash into a structure: ours
# driving in at the arena's crash speed, ours while another robot shoves us, an opponent's while
# we touch it; per unit of impact price on structures; per second that a referee counts a pin
# against us, since a foul is too rare to learn from alone; and per metre we push the mark back
# from where it is going, since pushing rests on guessed physics.
FOUL_WEIGHT, CRASH, JAMMED, SHOVED, IMPACT, PIN, BACK = 3.0, 0.5, 0.25, 1.0, 0.1, 0.5, 0.3


@njit
def penalty_of(acc, minor, major):
    fouls = minor * acc[A_MINOR] + major * (acc[A_MAJOR] + acc[A_ZONE])
    return (
        FOUL_WEIGHT * fouls
        + CRASH * acc[A_CRASH]
        + JAMMED * acc[A_JAMMED]
        + SHOVED * acc[A_SHOVED]
        + IMPACT * acc[A_STRUCT]
        + PIN * acc[A_PIN]
        + BACK * acc[A_BACK]
    )


def penalty_rows(acc: np.ndarray) -> np.ndarray:
    minor, major = game(GAME).scoring.fouls
    return np.array([penalty_of(a, float(minor), float(major)) for a in acc])


@njit
def _sums(w, team):
    theirs = ours = 0.0
    for i in range(w.n):
        if w.team[i] == team:
            ours += w.hm[i, M_BANKED]
        else:
            theirs += w.hm[i, M_BANKED]
    return theirs, ours


# Per recorded frame: the tick, whether our robot defends, the mark, the mark's points, our
# fouls so far, where the mark was last seen scoring; then by robot x, y and yaw.
R_TICK, R_DEFENDING, R_MARK, R_POINTS, R_FOULS, R_DENY_X, R_DENY_Y = range(7)
R_POSE = 7
R_SIZE = R_POSE + 3 * MAX_ROBOTS
FRAME_TICKS = 2


@njit
def _record(w, F, K, seen, rec, k, defending, m, acc):
    if k >= rec.shape[0]:
        return k
    r = rec[k]
    r[R_TICK], r[R_DEFENDING], r[R_MARK] = w.tick, 1.0 if defending else 0.0, m
    r[R_POINTS] = w.hm[m, M_BANKED] if m >= 0 else 0.0
    if m >= 0:
        r[R_DENY_X], r[R_DENY_Y] = deny_point(w, F, K, m, seen)
    r[R_FOULS] = acc[A_MINOR] + acc[A_MAJOR] + acc[A_ZONE]
    for j in range(MAX_ROBOTS):
        r[R_POSE + 3 * j], r[R_POSE + 3 * j + 1], r[R_POSE + 3 * j + 2] = w.x[j], w.y[j], w.yaw[j]
    return k + 1


@njit
def one_spell(S, q, F, K, P, passages, seed, t0, pick, start_m, spell_s, ratio, arm, theta,
              samples, o, rec, lead_s):  # fmt: skip
    """Case `q` in world `q` for one arm, into `o`; with `rec` rows, a frame every
    FRAME_TICKS from `lead_s` before the spell to the end of its tail."""
    dk = K.decision_ticks
    w = S[q]
    o[:] = 0.0
    leave = np.empty(MAX_ROBOTS)
    total = new_match(S, q, F, K, seed, samples, leave)
    st, seen = np.empty(STATE), np.empty((MAX_ROBOTS, SEEN))
    reset(st, seen)
    sk = np.empty(ds.K_SIZE)
    ds.reset_memory(sk)
    cs = np.empty(MAX_CONTACTS, CONTACT)
    V, H = np.empty((MAX_ROBOTS, 4, 2)), np.empty((MAX_ROBOTS, 4, 3))
    work = np.empty((5, 4))
    touched, before = np.empty(MAX_ROBOTS), np.empty(MAX_ROBOTS + 1)
    pf = np.zeros(MAX_ROBOTS)
    start = SETTLE_TICKS + int(t0 / TICK)
    latest = start + int(30.0 / TICK)
    acc = o[V_ACC:]
    lead = np.zeros((int(lead_s / TICK / FRAME_TICKS) + 1, R_SIZE))
    k = 0
    m = -1
    while w.tick < total:
        if w.tick % dk == 0 and w.tick >= start and ds._hub_at(w, K, 1 - w.team[0], w.tick):
            m = choose_mark(w, F, K, P, st, seen, pick)
            if m >= 0 or w.tick >= latest:
                break
        if w.tick % dk == 0:
            for j in range(MAX_ROBOTS):
                cx = cy = cw = 0.0
                if w.tick >= SETTLE_TICKS:
                    cx, cy, cw = our_play(w, F, K, j, leave, seen, sk)
                ak._send(w, K, j, cx, cy, cw)
        ak.physics_tick(w, F, K, cs, V, H, work)
        if rec.shape[0] > 0 and w.tick % FRAME_TICKS == 0:
            _record(w, F, K, seen, lead, k % lead.shape[0], False, -1, acc)
            k += 1
    if m < 0:
        return
    kept = min(k, lead.shape[0], rec.shape[0])
    for r in range(kept):
        rec[r] = lead[(k - kept + r) % lead.shape[0]]
        rec[r, R_MARK] = m
        rec[r, R_DENY_X], rec[r, R_DENY_Y] = deny_point(w, F, K, m, seen)
    if start_m > 0.0:
        o[V_START_M] = start_m if place_near(w, F, m, start_m) else 0.0
    if o[V_START_M] == 0.0:
        o[V_START_M] = np.hypot(w.x[0] - w.x[m], w.y[0] - w.y[m])
    w.rng = _mix(np.uint64(seed) ^ RESEED)
    until = w.tick + int(round(spell_s / TICK / dk)) * dk
    end = until + int(TAIL_S / TICK)
    defending = arm != NONE
    releasing = False
    if defending:
        begin_spell(w, m, ratio)
    for i in range(w.n):
        pf[i] = w.pfouls[0, i]
    mark0 = w.hm[m, M_BANKED]
    for r in range(kept):
        rec[r, R_POINTS] = mark0
    theirs0, ours0 = _sums(w, w.team[0])
    o[V_VALID], o[V_SPELL_S] = 1.0, (until - w.tick) * TICK
    while w.tick < end and w.tick < total:
        if w.tick == until:
            o[V_MARK_SPELL] = w.hm[m, M_BANKED] - mark0
        if defending and (w.tick >= until or not legal(w, F, K, P, m)):
            defending, releasing = False, True
        if w.tick % dk == 0:
            for j in range(MAX_ROBOTS):
                if j == 0 and releasing:
                    cx, cy, cw, releasing = let_go_first(w, F, K, 0, P, st, seen, passages)
                    if not releasing:
                        end_spell(w, F, K, ratio)
                        cx, cy, cw = our_play(w, F, K, j, leave, seen, sk)
                elif j == 0 and defending:
                    if arm == SHADOW:
                        cx, cy, cw = shadow_follow(w, F, K, 0, P, st, seen, passages, m)
                    else:
                        cx, cy, cw = ds.skill_follow(
                            w, F, K, 0, P, st, seen, passages, m, theta, sk
                        )
                else:
                    cx, cy, cw = our_play(w, F, K, j, leave, seen, sk)
                ak._send(w, K, j, cx, cy, cw)
            if defending:
                o[V_DEFENDED_S] += TICK * dk
        if rec.shape[0] > 0 and w.tick % FRAME_TICKS == 0:
            kept = _record(w, F, K, seen, rec, kept, defending, m, acc)
        before_tick(w, touched, before)
        ak.physics_tick(w, F, K, cs, V, H, work)
        account(w, F, K, m, touched, before, pf, acc)
    if w.tick < until:
        o[V_MARK_SPELL] = w.hm[m, M_BANKED] - mark0
    o[V_MARK_TAIL] = w.hm[m, M_BANKED] - mark0 - o[V_MARK_SPELL]
    theirs, ours = _sums(w, w.team[0])
    o[V_THEIRS], o[V_OURS] = theirs - theirs0, ours - ours0


@nb.njit(parallel=True, cache=True, error_model="numpy")
def _spells(S, F, K, P, passages, seeds, t0, pick, start_m, spell_s, ratio, arm, theta, samples,
            out):  # fmt: skip
    none = np.zeros((0, R_SIZE))
    for q in nb.prange(S.shape[0]):
        one_spell(S, q, F, K, P, passages, seeds[q], t0[q], pick[q], start_m[q], spell_s[q],
                  ratio[q], arm, theta, samples, out[q], none, 0.0)  # fmt: skip


def cases(n: int, seed: int, teleport: float = 0.4) -> dict[str, np.ndarray]:
    """Test cases: match seed, when the spell may start, how the mark is chosen, where our robot
    starts (0: where its own play left it), how long the spell is and how hard we push."""
    rng = np.random.default_rng([seed, 31])
    start = np.where(rng.random(n) < teleport, rng.uniform(*START_M, n), 0.0)
    return {
        "seeds": rng.integers(0, 2**63, n, np.uint64),
        "t0": rng.uniform(5.0, 90.0, n),
        "pick": rng.random(n),
        "start_m": start,
        "spell_s": rng.uniform(*SPELL_S, n),
        "ratio": rng.uniform(*RATIO, n),
    }


def play(arm: str, c: dict, theta: np.ndarray | None = None, gentle: bool = False,
         threads: int = 6) -> np.ndarray:  # fmt: skip
    """(case, V_SIZE) for one arm: "none", "shadow" or "skill" (needs `theta`)."""
    g = game(GAME)
    K = _kernel_config(g, None)
    P = settings(push=0.0 if gentle else 1.0)
    samples = round((g.teleop[1] - g.teleop[0]) / DT) + SETTLE_TICKS // 5
    n = len(c["seeds"])
    out = np.zeros((n, V_SIZE))
    S = np.zeros(n, ak.WORLD)
    theta = ds.NONE if theta is None else np.ascontiguousarray(theta, float)
    with thread_limit(threads):
        _spells(S, g.field.arrays, K, P, passage_table(g), c["seeds"], c["t0"], c["pick"],
                c["start_m"], c["spell_s"], c["ratio"], ARMS[arm], theta, samples, out)  # fmt: skip
    return out


def _fouls(acc):
    return acc[:, A_MINOR] + acc[:, A_MAJOR] + acc[:, A_ZONE]


def _mark(o):
    return o[:, V_MARK_SPELL] + o[:, V_MARK_TAIL]


def compare(arms: dict[str, np.ndarray], rng_seed: int = 5) -> dict:
    """Each arm against `none` on the cases valid in all: the share of the mark's points denied
    over spell and tail, points denied per second of spell, fouls per second of spell, their
    points, crashes, and for an arm with a gentle twin the share of its denial that pushing
    gives."""
    valid = np.all([o[:, V_VALID] == 1.0 for o in arms.values()], 0)
    base = arms["none"][valid]
    rng = np.random.default_rng(rng_seed)
    out = {"cases": int(valid.sum()), "none": {"mark points": interval(_mark(base))}}
    for name, o in arms.items():
        if name == "none":
            continue
        o = o[valid]
        acc = o[:, V_ACC:]
        denied = _mark(base) - _mark(o)
        spell = o[:, V_SPELL_S]
        fouls = _fouls(acc)
        out[name] = {
            "denial share": ratio_interval(denied, _mark(base), rng),
            "denied per spell s": ratio_interval(denied, spell, rng),
            "all opponents denied per spell s": ratio_interval(
                base[:, V_THEIRS] - o[:, V_THEIRS], spell, rng
            ),
            "fouls per spell s": ratio_interval(fouls, spell, rng),
            "foul points per spell s": ratio_interval(penalty_fouls(acc), spell, rng),
            "crashes per 100 spells": interval(100.0 * acc[:, A_CRASH]),
            "crashes over none per 100 spells": interval(
                100.0 * (acc[:, A_CRASH] - base[:, V_ACC + A_CRASH])
            ),
            "crashes while shoved per 100 spells": interval(100.0 * acc[:, A_JAMMED]),
            "fouls over none per spell s": ratio_interval(
                fouls - _fouls(base[:, V_ACC:]), spell, rng
            ),
            "opponents pushed into structures per 100": interval(100.0 * acc[:, A_SHOVED]),
            "structure impact price per spell": interval(acc[:, A_STRUCT]),
            "contact share": ratio_interval(acc[:, A_CONTACT], spell, rng),
            "pin count share": ratio_interval(acc[:, A_PIN], spell, rng),
            "pushed back m per spell": interval(acc[:, A_BACK]),
            "our points lost": interval(base[:, V_OURS] - o[:, V_OURS]),
            "defended s": interval(o[:, V_DEFENDED_S]),
        }
        gentle = arms.get(f"{name} gentle")
        if gentle is not None:
            push = _mark(gentle[valid]) - _mark(o)
            out[name]["push share"] = ratio_interval(push, denied, rng)
    return out


def penalty_fouls(acc: np.ndarray) -> np.ndarray:
    minor, major = game(GAME).scoring.fouls
    return minor * acc[:, A_MINOR] + major * (acc[:, A_MAJOR] + acc[:, A_ZONE])


def plain(x):
    if isinstance(x, Interval):
        return {"mean": x.mean, "low": x.low, "high": x.high}
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    return x


def test(theta: np.ndarray, n: int, seed: int, threads: int, teleport: float = 0.4) -> dict:
    c = cases(n, seed, teleport)
    arms = {
        "none": play("none", c, threads=threads),
        "shadow": play("shadow", c, threads=threads),
        "shadow gentle": play("shadow", c, gentle=True, threads=threads),
        "skill": play("skill", c, theta, threads=threads),
        "skill gentle": play("skill", c, theta, gentle=True, threads=threads),
    }
    return {"result": compare(arms), "arms": arms, "cases": c}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--skill", type=Path, required=True)
    p.add_argument("--cases", type=int, default=4000)
    p.add_argument("--seed", type=int, default=20261223)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    done = test(ds.load(args.skill), args.cases, args.seed, args.threads)
    print(json.dumps(plain(done["result"]), indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(plain(done["result"]), indent=1))


if __name__ == "__main__":
    main()
