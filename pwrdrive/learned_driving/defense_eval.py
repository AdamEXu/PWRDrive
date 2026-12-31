"""How many points defence denies: paired full matches with and without one of us defending.

    uv run python -m pwrdrive.learned_driving.defense_eval baseline --game 2026 --matches 600
    uv run python -m pwrdrive.learned_driving.defense_eval realism       # scoring against data

Six human-like robots play a full match by the game's [scoring]; red is ours, and slot 0 is the
robot that may defend. Arms, all on the same seeds and the same drawn robots:
  none     slot 0 scores like its teammates
  human    slot 0 defends all match as the defenders in the recordings do (`human_kernel`)
  shadow   slot 0 is the hand-written defender of `defense`
  gentle   the shadow that never pushes, only stands in the way
Denial is the opponents' points with nobody defending minus their points in the arm, matched by
seed. What pushing adds is shadow's denial over gentle's; the design trusts a result only while
that share stays under 30%.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pwrdrive.jit_cache import nb

from ..workers import WorkerPool, add_memory_options
from . import arena_kernel as ak
from . import defense_skill as ds
from . import strategist as sg
from .arena_config import MAX_ROBOTS, ArenaConfig, arena_kernel_config
from .config import TICK
from .contact import CONTACT, MAX_CONTACTS
from .defense import (
    SEEN,
    STATE,
    hold_post,
    let_go_first,
    passage_table,
    reset,
    settings,
    shadow_decide,
    shadow_follow,
)
from .env import thread_limit
from .field import REPO_ROOT
from .geometry import njit
from .human_config import SCORING_AT, game, human_arrays
from .human_kernel import (
    DEFEND,
    M_BANKED,
    M_MODE,
    M_SCORES,
    T_DEFEND,
    T_DIES_AT,
    T_FULL_TIME,
    go_climb,
    hub_active,
    must_not_touch,
    own_view,
    resume_driving,
    start_defending,
)
from .human_sim import BRAINS, DT, SETTLE_TICKS, _start, human_decide
from .kernel import _mix

OUT = REPO_ROOT / "runs" / "learned_driving" / "defense"
NONE, HUMAN_DEFENDER, SHADOW, STRATEGIST = 0, 1, 2, 3
ARMS = {"none": NONE, "human": HUMAN_DEFENDER, "shadow": SHADOW, "gentle": SHADOW,
        "strategist": STRATEGIST, "strategist gentle": STRATEGIST, "skill": SHADOW,
        "skill gentle": SHADOW, "strategist skill": STRATEGIST,
        "strategist skill gentle": STRATEGIST}  # fmt: skip
BIN_S, N_BINS = 5.0, 30
N_REASONS = len(sg.REASONS)
# Per match: points and scores by robot, then the defender's fouls and contact, then what the
# strategist did: switches, defending with our hub on and off, holding a post, seconds with more
# of our alliance across the 2025 line than the cap allows, whether our hub was the first off,
# defending and switches by 5 s of the match, and evaluations by reason; then our robot's
# crashes into structures, alone and while shoved, opponents it pushes into one, and its impact
# price on structures. A switch is between offense or an errand and defense or a post.
O_POINTS, O_SCORES = 0, MAX_ROBOTS
(
    O_MINOR,
    O_MAJOR,
    O_ZONE,
    O_CONTACT,
    O_BACK,
    O_DEFENDING,
    O_SWITCHES,
    O_REMARKS,
    O_DEF_ON,
    O_DEF_OFF,
    O_POST,
    O_OVER_CAP,
    O_OURS_FIRST_OFF,
    O_CRASH,
    O_JAMMED,
    O_SHOVED,
    O_STRUCT,
) = range(2 * MAX_ROBOTS, 2 * MAX_ROBOTS + 17)
O_BINS = O_STRUCT + 1
O_SWITCH_BINS = O_BINS + N_BINS
O_REASONS = O_SWITCH_BINS + N_BINS
O_SIZE = O_REASONS + N_REASONS
NEW_TOUCH_S = 0.5


@njit
def _to_mode(w, F, K, was, mode, robot):
    """Our robot changes hands between its own play and the defense skill or a post."""
    if mode == sg.DEFENSE or mode == sg.POST:
        w.behaviour[0] = ak.BRAIN
        w.role[0] = ak.DEFENDER if mode == sg.DEFENSE else ak.DRIVER
        w.mark[0] = robot
        w.hm[0, M_MODE] = DEFEND
        return
    if was == sg.DEFENSE or was == sg.POST:
        w.behaviour[0] = ak.HUMAN
        resume_driving(w, F, K, 0)
    if mode == sg.ERRAND:
        go_climb(w, F, K, 0)


@njit
def _over_cap(w, F, K):
    if K.human_pin_rule[3] >= 99.0:
        return False
    count, foe = 0, 1 - w.team[0]
    for i in range(w.n):
        if w.team[i] == w.team[0]:
            u, _ = own_view(F, K, foe, w.x[i], w.y[i])
            count += u < K.human_pin_rule[4] - w.half[i]
    return count > K.human_pin_rule[3]


@njit
def _our_move(w, F, K, P, passages, C, offense, mem, o, theta, sk):
    """Our robot's command under the strategist; `held` is its mode, mark, errand and whether it
    is still getting clear of a pin count before it leaves defense. With a learned skill in
    `theta` it defends with that instead of the shadow."""
    st, seen, sst, sout, me, opp, held = mem
    first_off = float((w.seed >> np.uint64(11)) & np.uint64(1))
    left = (w.ends - w.tick) * TICK
    sg.inputs_of(w, F, K, 0, seen, passages, me, opp, offense, held[2], left, first_off)
    if sg.step(C, me, opp, sst, sout):
        o[O_REASONS + int(sout[sg.O_REASON])] += 1.0
    mode, robot = int(held[0]), int(held[1])
    now = int(sout[sg.O_MODE])
    mark = int(opp[int(sout[sg.O_MARK]), sg.P_ROBOT]) if now == sg.DEFENSE else -1
    if now != mode or mark != robot:
        defended, defends = mode in (sg.DEFENSE, sg.POST), now in (sg.DEFENSE, sg.POST)
        if defended != defends:
            o[O_SWITCHES] += 1.0
            o[O_SWITCH_BINS + min(int(w.tick * TICK / BIN_S), N_BINS - 1)] += 1.0
        elif mode == now == sg.DEFENSE:
            o[O_REMARKS] += 1.0
        playing_on = now == sg.OFFENSE or now == sg.ERRAND
        if mode == sg.DEFENSE and playing_on and C[sg.C_RELEASE] > 0.0:
            held[3] = 1.0
        elif held[3] == 1.0 and now == sg.DEFENSE:
            held[3] = 0.0
            w.mark[0] = mark
        elif held[3] == 1.0 and not playing_on:
            held[3] = 0.0
            _to_mode(w, F, K, sg.DEFENSE, now, mark)
        elif held[3] == 0.0:
            _to_mode(w, F, K, mode, now, mark)
        held[0], held[1] = now, mark
    if held[3] == 1.0:
        cx, cy, cw, busy = let_go_first(w, F, K, 0, P, st, seen, passages)
        if busy:
            return cx, cy, cw
        held[3] = 0.0
        _to_mode(w, F, K, sg.DEFENSE, now, mark)
    if now == sg.DEFENSE:
        if theta.shape[0] > 0:
            return ds.skill_follow(w, F, K, 0, P, st, seen, passages, mark, theta, sk)
        return shadow_follow(w, F, K, 0, P, st, seen, passages, mark)
    if now == sg.POST:
        return hold_post(w, F, K, 0, P, st, seen, sout[sg.O_POST_X], sout[sg.O_POST_Y])
    return human_decide(w, F, K, 0)


@njit
def _structures(w, F, K, before, o):
    if w.shitmax[0] >= K.crash_speed > before[0]:
        o[O_JAMMED if ak._shoved(w, K, 0) else O_CRASH] += 1.0
    for i in range(w.n):
        foe = w.team[i] != w.team[0] and w.touch[0, i] < 0.5
        if foe and w.shitmax[i] >= K.crash_speed > before[i]:
            o[O_SHOVED] += 1.0
    o[O_STRUCT] += w.c_shit[0] - before[MAX_ROBOTS]


@nb.njit(parallel=True, cache=True, error_model="numpy")
def _matches(S, F, K, seeds, levels, leave, arm, P, passages, samples, C, offense, theta, out):
    for q in nb.prange(S.shape[0]):
        w = S[q]
        S[q] = ak._BLANK[0]
        w.rng = _mix(np.uint64(seeds[q]) ^ np.uint64(0x9FB21C651E98DF25))
        w.seed = seeds[q]
        _start(w, F, K, levels[q], np.full(MAX_ROBOTS, -1))
        w.ht[0, T_DIES_AT] = 1e9
        if arm != NONE:
            w.plant[0, 2] *= P[1]
            w.plant[0, 5] *= P[1]
        if arm == HUMAN_DEFENDER:
            w.ht[0, T_DEFEND] = w.ht[0, T_FULL_TIME] = 1.0
        elif arm == SHADOW:
            w.behaviour[0], w.role[0] = ak.BRAIN, ak.DEFENDER
            w.hm[0, M_MODE] = DEFEND
        st, seen = np.empty(STATE), np.empty((MAX_ROBOTS, SEEN))
        reset(st, seen)
        sst, sout = np.zeros(sg.STATE), np.zeros(sg.OUT_SIZE)
        sst[sg.S_MODE], sst[sg.S_MARK], sst[sg.S_T], sst[sg.S_RIVAL] = sg.OFFENSE, -1.0, -1.0, -2.0
        sst[sg.S_SLIDER] = np.nan
        me, opp = np.zeros(len(sg.ME)), np.zeros((sg.N_OPP, len(sg.OPP)))
        first_off = float((w.seed >> np.uint64(11)) & np.uint64(1))
        held = np.array([sg.OFFENSE, -1.0, 0.0, 0.0])
        mem = (st, seen, sst, sout, me, opp, held)
        sk = np.empty(ds.K_SIZE)
        ds.reset_memory(sk)
        before = np.empty(MAX_ROBOTS + 1)
        cs = np.empty(MAX_CONTACTS, CONTACT)
        V, H = np.empty((MAX_ROBOTS, 4, 2)), np.empty((MAX_ROBOTS, 4, 3))
        work = np.empty((5, 4))
        total = samples * 5
        w.ends = total
        quits = np.empty(MAX_ROBOTS)
        for j in range(MAX_ROBOTS):
            quits[j] = total - leave[q, j]
        if arm != NONE and arm != STRATEGIST:
            quits[0] = 1e18
        o = out[q]
        o[:] = 0.0
        o[O_OURS_FIRST_OFF] = 1.0 if first_off == w.team[0] else 0.0
        pins, touched = np.zeros(MAX_ROBOTS), np.zeros(MAX_ROBOTS)
        for tick in range(total + 1):
            if tick % K.decision_ticks == 0:
                ds.remember(w, 0, sk, TICK * K.decision_ticks)
                for j in range(MAX_ROBOTS):
                    cx = cy = cw = 0.0
                    if tick >= SETTLE_TICKS:
                        if j == 0 and arm == HUMAN_DEFENDER and tick == SETTLE_TICKS:
                            start_defending(w, F, K, 0)
                        if j == 0 and arm == STRATEGIST:
                            if tick > quits[0]:
                                quits[0], held[2] = 1e18, 1.0
                            cx, cy, cw = _our_move(
                                w, F, K, P, passages, C, offense, mem, o, theta, sk
                            )
                            ak._send(w, K, j, cx, cy, cw)
                            continue
                        if tick > quits[j]:
                            quits[j] = 1e18
                            go_climb(w, F, K, j)
                        if j == 0 and arm == SHADOW and theta.shape[0] > 0:
                            cx, cy, cw = ds.skill_decide(
                                w, F, K, 0, P, st, seen, passages, theta, sk
                            )
                            w.mark[0] = int(st[0])
                        elif j == 0 and arm == SHADOW:
                            cx, cy, cw = shadow_decide(w, F, K, 0, P, st, seen, passages)
                            w.mark[0] = int(st[0])
                        else:
                            cx, cy, cw = human_decide(w, F, K, j)
                    ak._send(w, K, j, cx, cy, cw)
            for i in range(w.n):
                touched[i] = w.touch[0, i]
                before[i] = w.shitmax[i] * ak.HIT_FADE
            before[MAX_ROBOTS] = w.c_shit[0]
            ak.physics_tick(w, F, K, cs, V, H, work)
            if tick < SETTLE_TICKS:
                continue
            _structures(w, F, K, before, o)
            mode = int(held[0])
            if arm == STRATEGIST:
                defending = mode == sg.DEFENSE
            else:
                defending = arm == SHADOW or (arm != NONE and w.hm[0, M_MODE] == DEFEND)
            if defending:
                o[O_DEFENDING] += TICK
                o[O_DEF_ON if hub_active(w, K, w.team[0]) else O_DEF_OFF] += TICK
                o[O_BINS + min(int(tick * TICK / BIN_S), N_BINS - 1)] += TICK
            if arm == STRATEGIST and mode == sg.POST:
                o[O_POST] += TICK
            if _over_cap(w, F, K):
                o[O_OVER_CAP] += TICK
            for i in range(w.n):
                if w.team[i] == w.team[0]:
                    continue
                if w.pfouls[0, i] > pins[i]:
                    o[O_MINOR if w.pfouls[0, i] == 1 else O_MAJOR] += 1.0
                pins[i] = w.pfouls[0, i]
                if w.touch[0, i] == 0.0:
                    o[O_CONTACT] += TICK
                    if touched[i] > NEW_TOUCH_S and must_not_touch(w, F, K, 0, i, 0.0):
                        o[O_ZONE] += 1.0
                    ux, uy, _ = ak._unit(w.tx[i] - w.x[i], w.ty[i] - w.y[i])
                    o[O_BACK] += max(-(w.vx[i] * ux + w.vy[i] * uy), 0.0) * TICK
        for j in range(MAX_ROBOTS):
            o[O_POINTS + j] = w.hm[j, M_BANKED]
            o[O_SCORES + j] = w.hm[j, M_SCORES]


SCALED = {"capacity": "capacity", "fire": "fire", "accuracy": "points"}


def _kernel_config(g, scale: dict[str, float] | None):
    humans = human_arrays(g, scored=True)
    values = humans.scoring.copy()
    for name, factor in (scale or {}).items():
        at = SCORING_AT[SCALED[name]]
        values[at : at + 3] *= factor
    return arena_kernel_config(
        ArenaConfig(
            field_path=g.field_path,
            pin_limit_s=float(g.rules.pin[0]),
            pin_distance=float(g.rules.pin[1]),
            pin_clear_s=float(g.rules.pin[2]),
        ),
        BRAINS,
        humans._replace(scoring=values),
    )


def play_arm(
    name: str,
    arm: str,
    matches: int,
    seed: int,
    threads: int = 4,
    offense: float = 0.0,
    scale: dict[str, float] | None = None,
    strategy: dict | None = None,
    skill: np.ndarray | None = None,
    **shadow,
) -> np.ndarray:
    """(match, O_SIZE) for one arm. The same seed gives the same robots in every arm. `scale`
    multiplies the game's capacity, fire rate or accuracy ("accuracy" is the points per FUEL or
    per visit) for every robot; the strategist keeps its own guesses, changed by `strategy`.
    Arms named with "skill" defend with the learned skill `skill` (`defense_skill.load`)."""
    if ("skill" in arm) != (skill is not None):
        raise ValueError(f"arm {arm!r} and the learned skill go together")
    g = game(name)
    K = _kernel_config(g, scale)
    rng = np.random.default_rng([seed, 7])
    seeds = rng.integers(0, 2**63, matches, np.uint64)
    levels = rng.integers(0, 3, (matches, MAX_ROBOTS))
    leave = rng.uniform(8.0, 24.0, (matches, MAX_ROBOTS)) / TICK
    P = settings(push=0.0 if arm.endswith("gentle") else 1.0, **shadow)
    C = sg.params(name, sg.config(name, **(strategy or {})))
    samples = round((g.teleop[1] - g.teleop[0]) / DT) + SETTLE_TICKS // 5
    out = np.zeros((matches, O_SIZE))
    S = np.zeros(matches, ak.WORLD)
    with thread_limit(threads):
        theta = ds.NONE if skill is None else np.ascontiguousarray(skill, float)
        _matches(S, g.field.arrays, K, seeds, levels, leave, ARMS[arm], P, passage_table(g),
                 samples, C, float(offense), theta, out)  # fmt: skip
    return out


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.mean:7.2f} [{self.low:6.2f}, {self.high:6.2f}]"


def interval(values: np.ndarray) -> Interval:
    values = np.asarray(values, float)
    half = 1.96 * values.std(ddof=1) / np.sqrt(len(values))
    return Interval(float(values.mean()), float(values.mean() - half), float(values.mean() + half))


def ratio_interval(top: np.ndarray, bottom: np.ndarray, rng, draws: int = 4000) -> Interval:
    """top.mean() / bottom.mean(), resampling matches together."""
    n = len(top)
    picks = rng.integers(0, n, (draws, n))
    ratios = top[picks].mean(1) / bottom[picks].mean(1)
    return Interval(float(top.mean() / bottom.mean()), *np.percentile(ratios, (2.5, 97.5)))


def theirs(o: np.ndarray) -> np.ndarray:
    return o[:, O_POINTS + 3 : O_POINTS + 6].sum(1)


def ours(o: np.ndarray) -> np.ndarray:
    return o[:, O_POINTS : O_POINTS + 3].sum(1)


def fouls(o: np.ndarray) -> np.ndarray:
    return o[:, O_MINOR] + o[:, O_MAJOR] + o[:, O_ZONE]


def foul_points(name: str, o: np.ndarray) -> np.ndarray:
    minor, major = game(name).scoring.fouls
    return minor * o[:, O_MINOR] + major * (o[:, O_MAJOR] + o[:, O_ZONE])


def net(name: str, o: np.ndarray) -> np.ndarray:
    """Our alliance's margin per match: our points less theirs less what our fouls give them."""
    return ours(o) - theirs(o) - foul_points(name, o)


def summary(name: str, arms: dict[str, np.ndarray]) -> dict:
    """Per arm against `none`: points denied, what defending costs our side, fouls, contact. The
    margin counts only the fouls that `none`, which can foul by accident too, does not draw."""
    base = arms["none"]
    out = {"none": {"theirs": interval(theirs(base)), "ours": interval(ours(base))}}
    for arm, o in arms.items():
        if arm == "none":
            continue
        drawn = foul_points(name, o)
        denied = theirs(base) - theirs(o)
        cost = ours(base) - ours(o)
        out[arm] = {
            "theirs": interval(theirs(o)),
            "denied": interval(denied),
            "ours": interval(ours(o)),
            "cost": interval(cost),
            "fouls": interval(fouls(o)),
            "pin fouls": interval(o[:, O_MINOR] + o[:, O_MAJOR]),
            "zone fouls": interval(o[:, O_ZONE]),
            "foul points": interval(drawn),
            "margin": interval(denied - cost - drawn + foul_points(name, base)),
            "contact s": interval(o[:, O_CONTACT]),
            "pushed back m": interval(o[:, O_BACK]),
            "defending s": interval(o[:, O_DEFENDING]),
        }
    if "gentle" in arms and "shadow" in arms:
        rng = np.random.default_rng(5)
        push = theirs(arms["gentle"]) - theirs(arms["shadow"])
        out["push share"] = ratio_interval(push, theirs(base) - theirs(arms["shadow"]), rng)
    return out


def baseline(name: str, matches: int, seed: int, ratios: tuple[float, ...], threads: int) -> dict:
    """The four arms, then the shadow letting go of pins at 1 s instead of 2, then other push
    force ratios."""
    arms = {
        arm: play_arm(name, arm, matches, seed, threads)
        for arm in ("none", "human", "shadow", "gentle")
    }
    result = {"main": summary(name, arms), "ratio": {}}

    def pair(**given):
        return {"none": arms["none"]} | {
            arm: play_arm(name, arm, matches, seed, threads, **given)
            for arm in ("shadow", "gentle")
        }

    result["release 1 s"] = summary(name, pair(release=1.0))
    for r in ratios:
        result["ratio"][r] = summary(name, pair(ratio=r))
    return result


def calibrate(name: str, matches: int, seed: int, threads: int, skill: np.ndarray | None = None,
              none: np.ndarray | None = None) -> dict:  # fmt: skip
    """The strategist's priors from the shadow, or from the learned `skill`, played all match:
    points per robot and second of its hub being active, the share of a marked robot's points it
    denies, and its fouls per second of defending and their mean value."""
    g = game(name)
    if none is None:
        none = play_arm(name, "none", matches, seed, threads)
    arm = "shadow" if skill is None else "skill"
    shadow = play_arm(name, arm, matches, seed, threads, skill=skill)
    C = sg.params(name)
    teleop = g.teleop[1] - g.teleop[0]
    active = np.mean([sg.active_s(C, 1.0, f, teleop, 0.0, teleop) for f in (0.0, 1.0)])
    rate = float(ours(none).mean() / 3 / active)
    expected = rate * active * shadow[:, O_DEFENDING].mean() / teleop
    drawn = fouls(shadow).sum()
    return {
        "our_rate": rate,
        "their_rate": float(theirs(none).mean() / 3 / active),
        "denied": float((theirs(none) - theirs(shadow)).mean() / expected),
        "fouls_per_s": float(drawn / shadow[:, O_DEFENDING].sum()),
        "foul_points": float(foul_points(name, shadow).sum() / max(drawn, 1.0)),
    }


STANCES = (0, -50, 50, -100, 100)
SCALES = {"2026": ("capacity", "fire", "accuracy"), "2025": ("accuracy",)}


def _times(o: np.ndarray, at: int) -> dict:
    """Per 5 s of the match, by whether our hub was the first to be off: share of the time
    defending and switches per match."""
    out = {}
    for first, label in ((1.0, "ours off first"), (0.0, "theirs off first")):
        some = o[o[:, O_OURS_FIRST_OFF] == first]
        out[label] = {
            "defending share": (some[:, at : at + N_BINS].mean(0) / BIN_S).round(3).tolist(),
            "switches": some[:, O_SWITCH_BINS : O_SWITCH_BINS + N_BINS].mean(0).round(3).tolist(),
        }
    return out


def strategy(name: str, matches: int, seed: int, threads: int) -> dict:
    """Always offense (`none`), always defense (the shadow) and the strategist at each stance and
    at 0 trusting the simulator's denial in full, paired on the same seeds; the share of the
    strategist's denial that pushing gives; when it defends; and the strategist against offense
    alone with the game's scoring guesses 30% off either way."""
    arms = {"offense": play_arm(name, "none", matches, seed, threads)}
    arms["defense"] = play_arm(name, "shadow", matches, seed, threads)
    for stance in STANCES:
        arms[f"strategist {stance:+d}"] = play_arm(
            name, "strategist", matches, seed, threads, offense=stance
        )
    arms["strategist +0, no discount"] = play_arm(
        name, "strategist", matches, seed, threads, strategy={"discount": 1.0}
    )
    gentle = play_arm(name, "strategist gentle", matches, seed, threads, offense=0)
    base = arms["offense"]
    result = {"arms": {}}
    for arm, o in arms.items():
        reasons = o[:, O_REASONS : O_REASONS + N_REASONS].sum(0)
        result["arms"][arm] = {
            "net margin": interval(net(name, o)),
            "vs offense": interval(net(name, o) - net(name, base)),
            "ours": interval(ours(o)),
            "theirs": interval(theirs(o)),
            "fouls": interval(fouls(o)),
            "foul points": interval(foul_points(name, o)),
            "defending s": interval(o[:, O_DEFENDING]),
            "defending s, our hub on": interval(o[:, O_DEF_ON]),
            "defending s, our hub off": interval(o[:, O_DEF_OFF]),
            "post s": interval(o[:, O_POST]),
            "over the cap s": interval(o[:, O_OVER_CAP]),
            "switches": interval(o[:, O_SWITCHES]),
            "new marks": interval(o[:, O_REMARKS]),
            "reasons": {
                sg.REASONS[k]: round(float(reasons[k] / max(reasons.sum(), 1.0)), 4)
                for k in range(N_REASONS)
                if reasons[k]
            },
        }
    zero = arms["strategist +0"]
    denied = theirs(base) - theirs(zero)
    result["push share"] = ratio_interval(
        theirs(gentle) - theirs(zero), denied, np.random.default_rng(5)
    )
    result["when"] = _times(zero, O_BINS)
    result["sensitivity"] = {}
    for what in SCALES.get(name, ()):
        for factor in (0.7, 1.3):
            scale = {what: factor}
            off = play_arm(name, "none", matches, seed, threads, scale=scale)
            on = play_arm(name, "strategist", matches, seed, threads, scale=scale)
            result["sensitivity"][f"{what} x{factor}"] = {
                "offense net": interval(net(name, off)),
                "strategist vs offense": interval(net(name, on) - net(name, off)),
                "fouls": interval(fouls(on)),
                "defending s": interval(on[:, O_DEFENDING]),
            }
    return result


def show_strategy(name: str, result: dict) -> None:
    print(f"== {name}")
    for arm, rows in result["arms"].items():
        off = rows["defending s, our hub off"].mean
        print(f"  {arm:16} net {rows['net margin']}  vs offense {rows['vs offense']}  "
              f"fouls {rows['fouls'].mean:.2f}  defending {rows['defending s'].mean:5.1f} s "
              f"(hub off {off:5.1f})  switches {rows['switches'].mean:.1f}  "
              f"post {rows['post s'].mean:.1f} s")  # fmt: skip
    print(f"  push share at 0: {result['push share']}")
    for label, rows in result["sensitivity"].items():
        print(f"  {label:14} offense net {rows['offense net']}  "
              f"strategist vs offense {rows['strategist vs offense']}  "
              f"fouls {rows['fouls'].mean:.2f}")  # fmt: skip


def skill_table(name: str, matches: int, seed: int, threads: int, skill: np.ndarray) -> dict:
    """The learned skill against the shadow, each played all match with the shadow's choice of
    marks, with gentle twins that never push: the share of a marked robot's points denied as
    `calibrate` counts it, points denied per second of defending, fouls per second of defending,
    the share of denial that pushing gives, and crashes into structures."""
    g = game(name)
    C = sg.params(name)
    teleop = g.teleop[1] - g.teleop[0]
    active = np.mean([sg.active_s(C, 1.0, f, teleop, 0.0, teleop) for f in (0.0, 1.0)])
    none = play_arm(name, "none", matches, seed, threads)
    arms = {
        "shadow": play_arm(name, "shadow", matches, seed, threads),
        "shadow gentle": play_arm(name, "gentle", matches, seed, threads),
        "skill": play_arm(name, "skill", matches, seed, threads, skill=skill),
        "skill gentle": play_arm(name, "skill gentle", matches, seed, threads, skill=skill),
    }
    rate = ours(none) / 3 / active
    rng = np.random.default_rng(5)
    out = {"none": {"theirs": interval(theirs(none)), "crashes": interval(none[:, O_CRASH])}}
    for arm, o in arms.items():
        denied = theirs(none) - theirs(o)
        defending = o[:, O_DEFENDING]
        out[arm] = {
            "denial share": ratio_interval(denied, rate.mean() * active * defending / teleop, rng),
            "denied per s": ratio_interval(denied, defending, rng),
            "fouls per s": ratio_interval(fouls(o), defending, rng),
            "fouls": interval(fouls(o)),
            "pin fouls": interval(o[:, O_MINOR] + o[:, O_MAJOR]),
            "zone fouls": interval(o[:, O_ZONE]),
            "foul points": interval(foul_points(name, o)),
            "crashes": interval(o[:, O_CRASH]),
            "crashes over none": interval(o[:, O_CRASH] - none[:, O_CRASH]),
            "crashes while shoved": interval(o[:, O_JAMMED]),
            "opponents pushed into structures": interval(o[:, O_SHOVED]),
            "structure impact price": interval(o[:, O_STRUCT]),
            "contact s": interval(o[:, O_CONTACT]),
            "pushed back m": interval(o[:, O_BACK]),
            "defending s": interval(defending),
            "margin": interval(
                denied - (ours(none) - ours(o)) - foul_points(name, o) + foul_points(name, none)
            ),
        }
    for arm in ("shadow", "skill"):
        push = theirs(arms[f"{arm} gentle"]) - theirs(arms[arm])
        out[arm]["push share"] = ratio_interval(push, theirs(none) - theirs(arms[arm]), rng)
    out["skill over shadow, denied"] = interval(theirs(arms["shadow"]) - theirs(arms["skill"]))
    out["skill over shadow, crashes"] = interval(
        arms["skill"][:, O_CRASH] - arms["shadow"][:, O_CRASH]
    )
    return out


def stage3(name: str, matches: int, seed: int, threads: int, skill: np.ndarray,
           priors: dict) -> dict:  # fmt: skip
    """Offense alone, the strategist of stage 2 (the shadow) and the strategist defending with the
    learned skill (its priors `priors` from `calibrate`), at stances 0, -50 and -100, paired on
    the same seeds; and the stage 2 strategist getting clear of pin counts before it leaves
    defense (`release_first`)."""
    arms = {"offense": play_arm(name, "none", matches, seed, threads)}
    for stance in (0, -50, -100):
        arms[f"stage 2 {stance:+d}"] = play_arm(
            name, "strategist", matches, seed, threads, offense=stance
        )
        arms[f"skill {stance:+d}"] = play_arm(
            name, "strategist skill", matches, seed, threads, offense=stance, strategy=priors,
            skill=skill,
        )  # fmt: skip
    arms["stage 2 letting go first +0"] = play_arm(
        name, "strategist", matches, seed, threads, strategy={"release_first": 1.0}
    )
    gentle = play_arm(name, "strategist skill gentle", matches, seed, threads, strategy=priors,
                      skill=skill)  # fmt: skip
    base = arms["offense"]
    result = {"arms": {}}
    for arm, o in arms.items():
        result["arms"][arm] = {
            "net margin": interval(net(name, o)),
            "vs offense": interval(net(name, o) - net(name, base)),
            "fouls": interval(fouls(o)),
            "foul points": interval(foul_points(name, o)),
            "defending s": interval(o[:, O_DEFENDING]),
            "defending s, our hub off": interval(o[:, O_DEF_OFF]),
            "switches": interval(o[:, O_SWITCHES]),
            "crashes": interval(o[:, O_CRASH]),
            "denied": interval(theirs(base) - theirs(o)),
        }
    for stance in (0, -50, -100):
        a, b = arms[f"skill {stance:+d}"], arms[f"stage 2 {stance:+d}"]
        result[f"skill over stage 2 {stance:+d}"] = interval(net(name, a) - net(name, b))
    result["letting go first over stage 2 +0"] = interval(
        net(name, arms["stage 2 letting go first +0"]) - net(name, arms["stage 2 +0"])
    )
    zero = arms["skill +0"]
    result["push share skill +0"] = ratio_interval(
        theirs(gentle) - theirs(zero), theirs(base) - theirs(zero), np.random.default_rng(5)
    )
    return result


def show_stage3(name: str, result: dict) -> None:
    print(f"== {name}")
    for arm, rows in result["arms"].items():
        print(f"  {arm:28} net {rows['net margin']}  vs offense {rows['vs offense']}  "
              f"fouls {rows['fouls'].mean:.2f}  defending {rows['defending s'].mean:5.1f} s  "
              f"switches {rows['switches'].mean:.1f}  "
              f"crashes {rows['crashes'].mean:.2f}")  # fmt: skip
    for k, v in result.items():
        if k != "arms":
            print(f"  {k:44} {v}")


def show(name: str, result: dict) -> None:
    print(f"== {name}")
    for arm, rows in result["main"].items():
        if isinstance(rows, Interval):
            print(f"  {arm:14}{rows}")
            continue
        print(f"  {arm}")
        for k, v in rows.items():
            print(f"    {k:16}{v}")
    for label, some in (("release 1 s", result["release 1 s"]), *result["ratio"].items()):
        shadow = some["shadow"]
        print(f"  {label}: shadow denies {shadow['denied']}, gentle {some['gentle']['denied']}, "
              f"push share {some['push share']}, fouls {shadow['fouls']}, "
              f"foul points {shadow['foul points']}")  # fmt: skip


def _plain(x):
    if isinstance(x, Interval):
        return {"mean": x.mean, "low": x.low, "high": x.high}
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    return x


REALISM = ("cycle", "to_score", "at_score", "stop_score", "defended_delay", "defend_length")


def realism(matches: int, seed: int, jobs: int, habits: dict | None = None) -> dict:
    """2022-2024 with and without [scoring] against the development `check` events that nobody
    tuned on: medians, `human_fit` distances, and the mean distance over every measure."""
    from dataclasses import replace

    from .human_fit import SEASONS, distances, loss, real, simulate

    out = {}
    with WorkerPool(jobs) as pool:
        for year in SEASONS:
            unseen = real(year, "check", jobs)
            row = {
                "real": {k: float(np.nanmedian(unseen["rows"][k].astype(float))) for k in REALISM}
            }
            for label, scored in (("before", False), ("scored", True)):
                kept = replace(game(str(year)).habits, **(habits or {})) if scored else None
                sim = simulate(year, matches, seed, pool, jobs, habits=kept, scored=scored)
                apart = distances(sim, unseen)
                row[label] = {
                    "median": {
                        k: float(np.nanmedian(sim["rows"][k].astype(float))) for k in REALISM
                    },
                    "distance": {k: apart.get(k, float("nan")) for k in REALISM},
                    "loss": loss(apart),
                }
            out[str(year)] = row
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "action", choices=("baseline", "realism", "calibrate", "strategy", "skill", "stage3")
    )
    p.add_argument("--skill", type=Path, default=None, help="a learned skill, for skill, stage3")
    p.add_argument("--priors-seed", type=int, default=7, help="calibration seed, for stage3")
    p.add_argument("--priors-matches", type=int, default=600)
    p.add_argument("--game", action="append", help="2025, 2026, ...; repeatable")
    p.add_argument("--matches", type=int, default=600)
    p.add_argument("--seed", type=int, default=20261221)
    p.add_argument("--ratios", type=float, nargs="*", default=(0.6, 0.8, 1.3, 1.6))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, default=None, help="write the numbers here as JSON")
    p.add_argument("--jobs", type=int, default=3, help="processes measuring tracks, for realism")
    add_memory_options(p)
    args = p.parse_args()
    if args.action == "realism":
        results = realism(args.matches, 77, args.jobs)
        print(json.dumps(results, indent=1))
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(results, indent=1))
        return
    results = {}
    skill = ds.load(args.skill) if args.skill else None
    for name in args.game or ("2026", "2025"):
        if args.action == "calibrate":
            results[name] = calibrate(name, args.matches, args.seed, args.threads, skill)
            print(name, json.dumps(results[name]))
        elif args.action == "skill":
            results[name] = skill_table(name, args.matches, args.seed, args.threads, skill)
            print(name, json.dumps(_plain(results[name]), indent=1))
        elif args.action == "stage3":
            priors = calibrate(name, args.priors_matches, args.priors_seed, args.threads, skill)
            keep = ("denied", "fouls_per_s", "foul_points")
            priors = {k: v for k, v in priors.items() if k in keep}
            print(name, "priors", json.dumps(priors))
            results[name] = stage3(name, args.matches, args.seed, args.threads, skill, priors)
            results[name]["priors"] = priors
            show_stage3(name, results[name])
        elif args.action == "strategy":
            results[name] = strategy(name, args.matches, args.seed, args.threads)
            show_strategy(name, results[name])
        else:
            results[name] = baseline(
                name, args.matches, args.seed, tuple(args.ratios), args.threads
            )
            show(name, results[name])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(_plain(results), indent=1))


if __name__ == "__main__":
    main()
