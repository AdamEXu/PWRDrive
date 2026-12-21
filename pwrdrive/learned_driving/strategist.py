"""The strategist: for our robot, offense (drive to a scoring or pickup point) or defense (the
shadow on one opponent), one at a time and never blended.

Every half second it weighs, for each opponent, a plan: drive there, defend it until just in time
to be back when our hub comes on (at least one spell, and no later than 15 s from now), drive
back. What the plan gains is that opponent's observed points per second of active hub, times its
active seconds while we defend, times the share a defender denies, less the fouls it draws. What
it costs is what our robot would have scored on offense in the same time, the fetching of game
pieces while our hub is off included. In 2026 the hubs take turns, so the plan costs almost
nothing while ours is off and we hold game pieces.

The slider `offense` (-100 to +100) biases it: with w = offense / 100 it defends when
(1 - w) gain > (1 + w) cost; at -100 and +100 the comparison is skipped. A switch needs a 25% win
on two evaluations in a row (one after a slider move of 20 or more). A spell on one mark lasts
4 to 12 s, and a mark left waits 3 s before it is marked again. An offense leg within 3 s of its
end is finished first. An errand (`fsd.goto`, a climb) outranks all of it. Rules come before the
slider: no defense in autonomous, none across the line while the 2025 cap is used up, no mark in
its protected zone, no post that closes the second passage of a 2026 pair. When they forbid
defense at -100, our robot holds a post on our side and says why.

`step` runs in the match kernels and, through `inputs_of`, in the dashboard simulator; `explain`
turns its output into words.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import numpy as np

from .config import TICK
from .defense import _closes_both, _watch_scores, deny_point
from .geometry import njit
from .human_config import SCORING_AT, game
from .human_kernel import (
    DEAD,
    DRIVE,
    M_BANKED,
    M_FAV_SCORE_X,
    M_FAV_SCORE_Y,
    M_FINAL,
    M_KIND,
    M_LOAD,
    M_MAIN_X,
    M_MAIN_Y,
    M_MODE,
    M_TIMER,
    PICKUP,
    SCORE,
    STAND,
    T_CAPACITY,
    T_FIRE,
    hub_active,
    must_not_touch,
    own_view,
)


@dataclass(frozen=True, slots=True)
class StrategyConfig:
    horizon_s: float = 15.0
    every_s: float = 0.5
    win: float = 1.25
    wins: int = 2
    win_floor: float = 0.5  # points: a win over a value near zero still needs this much
    spell_min_s: float = 4.0
    spell_max_s: float = 12.0
    cooldown_s: float = 3.0
    finish_leg_s: float = 3.0
    slider_jump: float = 20.0
    discount: float = 0.5  # sim to real, on the share denied, until robot tests
    prior_s: float = 20.0  # seconds of play that the prior rates count for
    travel_mps: float = 2.5
    lead: float = 1.5  # a lead this many times what they can still score ends defending
    post_u: float = 1.2  # m on our side of the centre line
    # `defense_eval calibrate`, 600 matches on seed 7: points per robot and second of its hub
    # being active, before anything is seen; the share of a marked robot's points the shadow
    # denies; its fouls per second of defending, and their mean value.
    our_rate: float = 0.5
    their_rate: float = 0.5
    denied: float = 0.5
    fouls_per_s: float = 0.005
    foul_points: float = 5.0
    refill_s: float = 8.0  # GUESS: s to fetch a load, offense that can be done while our hub is off
    release_first: float = 1.0  # 1: leaving defense, get clear of any pin count before playing on


SEASONS = {
    "2026": StrategyConfig(
        our_rate=0.56,
        their_rate=0.57,
        refill_s=7.0,
        denied=0.71,
        fouls_per_s=0.0033,
        foul_points=8.6,
    ),
    "2025": StrategyConfig(
        our_rate=0.195,
        their_rate=0.195,
        refill_s=9.0,
        denied=0.17,
        fouls_per_s=0.0019,
        foul_points=4.1,
    ),
}

FIELDS = tuple(asdict(StrategyConfig()))
GAME = ("hub_end", "hub_s", "hub_shifts", "cap", "beyond_x", "length", "width")
NAMES = FIELDS + GAME
(C_HORIZON, C_EVERY, C_WIN, C_WINS, C_FLOOR, C_SPELL_MIN, C_SPELL_MAX, C_COOLDOWN, C_LEG,
 C_JUMP, C_DISCOUNT, C_PRIOR, C_TRAVEL, C_LEAD, C_POST, C_OUR_RATE, C_THEIR_RATE, C_DENIED,
 C_FOULS, C_FOUL_POINTS, C_REFILL, C_RELEASE, C_HUB_END, C_HUB_S, C_SHIFTS, C_CAP, C_BEYOND,
 C_LENGTH, C_WIDTH) = range(len(NAMES))  # fmt: skip
assert NAMES[C_RELEASE] == "release_first" and NAMES[C_WIDTH] == "width"

ME = ("t", "left", "auto", "first_off", "team", "x", "y", "load", "points", "eta", "errand",
      "margin", "offense", "beyond", "home_x", "home_y")  # fmt: skip
(I_T, I_LEFT, I_AUTO, I_FIRST_OFF, I_TEAM, I_X, I_Y, I_LOAD, I_POINTS, I_ETA, I_ERRAND, I_MARGIN,
 I_OFFENSE, I_BEYOND, I_HOME_X, I_HOME_Y) = range(len(ME))  # fmt: skip
OPP = ("robot", "x", "y", "points", "out", "protected", "deny_x", "deny_y", "closes")
P_ROBOT, P_X, P_Y, P_POINTS, P_OUT, P_PROTECTED, P_DENY_X, P_DENY_Y, P_CLOSES = range(len(OPP))
N_OPP = 3

OFFENSE, DEFENSE, POST, ERRAND = 0, 1, 2, 3
MODES = ("offense", "defense", "post", "errand")
(R_START, R_SLIDER, R_VALUE, R_LEG, R_AUTO, R_LEAD, R_ERRAND, R_RULES, R_SPELL, R_WAIT,
 R_ROTATE) = range(11)  # fmt: skip
REASONS = (
    "start", "the slider", "worth more", "finishing the leg", "autonomous", "a safe lead",
    "an errand", "the rules", "the spell is too young to end", "not won twice by 25% yet",
    "12 s on one mark",
)  # fmt: skip
G_NONE, G_CAP, G_PROTECTED, G_PASSAGE, G_OUT, G_COOL = range(6)
GATES = (
    "", "the one-defender cap: a teammate is across the line",
    "every opponent is in a zone that protects it", "it would close the second passage (G419)",
    "no opponent left to defend", "every opponent was marked a moment ago",
)  # fmt: skip

ST = ("mode", "mark", "since", "t", "next", "slider", "wins", "rival", "our_s")
S_MODE, S_MARK, S_SINCE, S_T, S_NEXT, S_SLIDER, S_WINS, S_RIVAL, S_OUR_S = range(len(ST))
S_THEIR_S = len(ST)
S_COOL = S_THEIR_S + N_OPP
STATE = S_COOL + N_OPP

PLANS = tuple(f"{name}{k}" for name in ("gain", "cost", "window") for k in range(N_OPP))
OUT = ("mode", "mark", "reason", "gate", "pick", "v_off", *PLANS, "post_x", "post_y", "evaluated")
O_MODE, O_MARK, O_REASON, O_GATE, O_PICK, O_V_OFF = range(6)
O_GAIN, O_COST, O_WINDOW = 6, 6 + N_OPP, 6 + 2 * N_OPP
O_POST_X, O_POST_Y, O_EVALUATED = 6 + 3 * N_OPP, 7 + 3 * N_OPP, 8 + 3 * N_OPP
OUT_SIZE = len(OUT)
NOT_LEGAL = -1e9


def config(name: str, **changes) -> StrategyConfig:
    return replace(SEASONS.get(name, StrategyConfig()), **changes)


def params(name: str, cfg: StrategyConfig | None = None) -> np.ndarray:
    """The flat array `step` reads: the config, then the game's hub shifts, 2025 cap and field."""
    g = game(name)
    cfg = cfg or config(name)
    s, rule, F = g.scoring.values, g.rules.pin, g.field.arrays
    shifts = s[SCORING_AT["hub_shifts"]]
    tail = (s[SCORING_AT["hub_end"]], s[SCORING_AT["hub_s"]], shifts, rule[3], rule[4], F.length,
            F.width)  # fmt: skip
    return np.array([*(float(v) for v in asdict(cfg).values()), *tail], float)


def reset(st: np.ndarray) -> None:
    st[:] = 0.0
    st[S_MODE], st[S_MARK], st[S_T], st[S_RIVAL] = OFFENSE, -1.0, -1.0, -2.0
    st[S_SLIDER] = math.nan


@njit
def hub_on(C, team, first_off, left):
    """2026's shifts as `human_kernel.hub_active`, from the seconds left; always elsewhere."""
    if C[C_SHIFTS] == 0.0 or first_off < 0.0 or left < C[C_HUB_END]:
        return True
    shift = int(C[C_SHIFTS]) - 1 - int((left - C[C_HUB_END]) // C[C_HUB_S])
    if shift < 0:
        return True
    return (shift % 2 == 0) != (team == first_off)


@njit
def active_s(C, team, first_off, left, a, b):
    """Seconds from `a` to `b` from now in which `team`'s hub is active and the match is on."""
    if C[C_SHIFTS] == 0.0 or first_off < 0.0:
        return max(min(b, left) - min(a, left), 0.0)
    total, t = 0.0, a
    while t < b - 1e-9:
        dt = min(0.25, b - t)
        mid = left - t - 0.5 * dt
        if mid > 0.0 and hub_on(C, team, first_off, mid):
            total += dt
        t += dt
    return total


@njit
def _rate(points, seconds, prior, prior_s):
    return (points + prior * prior_s) / (seconds + prior_s)


@njit
def _until_on(C, team, first_off, left):
    if C[C_SHIFTS] == 0.0 or first_off < 0.0:
        return 0.0
    t = 0.0
    while t < left and not hub_on(C, team, first_off, left - t):
        t += 0.25
    return t


@njit
def _scoring(C, me, r, a, b):
    """What our robot scores on offense from `a` to `b` seconds from now, fetching included."""
    left = me[I_LEFT]
    on = active_s(C, me[I_TEAM], me[I_FIRST_OFF], left, a, b)
    idle = max(min(b, left) - min(a, left) - on, 0.0)
    return r * (on + (1.0 - me[I_LOAD]) * min(idle, C[C_REFILL]))


@njit
def values(C, me, opp, st, out):
    """Each opponent's defense plan into `out`: gain (NOT_LEGAL where it may not be defended),
    cost and length; and V_off, what offense scores in the next 15 s. Returns the gate that
    stops all defense and the opponent most worth defending, rules aside."""
    H, left, first = C[C_HORIZON], me[I_LEFT], me[I_FIRST_OFF]
    ours, theirs = me[I_TEAM], 1.0 - me[I_TEAM]
    r = _rate(me[I_POINTS], st[S_OUR_S], C[C_OUR_RATE], C[C_PRIOR])
    out[O_V_OFF] = _scoring(C, me, r, 0.0, H)
    wake = _until_on(C, ours, first, left)
    gate = G_CAP if C[C_CAP] < 99.0 and me[I_BEYOND] >= C[C_CAP] else G_NONE
    why = np.zeros(6)
    best, best_gain = -1, -1e18
    for k in range(N_OPP):
        p = opp[k]
        go = min(math.hypot(p[P_X] - me[I_X], p[P_Y] - me[I_Y]) / C[C_TRAVEL], H)
        back = math.hypot(p[P_DENY_X] - me[I_HOME_X], p[P_DENY_Y] - me[I_HOME_Y]) / C[C_TRAVEL]
        marked = st[S_MODE] == DEFENSE and st[S_MARK] == k
        least = go + (C[C_EVERY] if marked else C[C_SPELL_MIN])
        until = min(max(wake - back, least), max(H - back, least))
        rate = _rate(p[P_POINTS], st[S_THEIR_S + k], C[C_THEIR_RATE], C[C_PRIOR])
        denied = rate * active_s(C, theirs, first, left, go, until) * C[C_DENIED] * C[C_DISCOUNT]
        gain = denied - C[C_FOULS] * C[C_FOUL_POINTS] * max(min(until, left) - go, 0.0)
        out[O_COST + k] = _scoring(C, me, r, 0.0, until + back)
        out[O_WINDOW + k] = until + back
        if p[P_OUT] == 0.0 and gain - out[O_COST + k] > best_gain:
            best, best_gain = k, gain - out[O_COST + k]
        cause = G_NONE
        if p[P_OUT] != 0.0:
            cause = G_OUT
        elif p[P_PROTECTED] != 0.0:
            cause = G_PROTECTED
        elif p[P_CLOSES] != 0.0:
            cause = G_PASSAGE
        elif me[I_T] < st[S_COOL + k]:
            cause = G_COOL
        out[O_GAIN + k] = gain
        if gate != G_NONE or cause != G_NONE:
            out[O_GAIN + k] = NOT_LEGAL
            why[cause] += 1.0
    if gate == G_NONE and max(out[O_GAIN], out[O_GAIN + 1], out[O_GAIN + 2]) == NOT_LEGAL:
        gate = G_OUT
        for c in (G_PROTECTED, G_PASSAGE, G_COOL):
            if why[c] > 0.0 and why[c] + why[G_OUT] == N_OPP:
                gate = c
    return gate, best


@njit
def _beats(C, a, b):
    return a > b + (C[C_WIN] - 1.0) * max(abs(b), C[C_FLOOR])


@njit
def _post(C, me, opp, best):
    """On our side of the centre line, across from the opponent most worth defending."""
    u = 0.5 * C[C_LENGTH] + C[C_POST]
    v = opp[best, P_Y] if best >= 0 else 0.5 * C[C_WIDTH]
    if me[I_TEAM] == 0.0:
        return C[C_LENGTH] - u, v
    return u, v


@njit
def _still_theirs(C, me, opp, st):
    total = 0.0
    for k in range(N_OPP):
        rate = _rate(opp[k, P_POINTS], st[S_THEIR_S + k], C[C_THEIR_RATE], C[C_PRIOR])
        total += rate * active_s(C, 1.0 - me[I_TEAM], me[I_FIRST_OFF], me[I_LEFT], 0.0, me[I_LEFT])
    return total


@njit
def _worth(out, w, k):
    """Defending `k` against offense, with the slider's bias."""
    return (1.0 - w) * out[O_GAIN + k] - (1.0 + w) * out[O_COST + k]


@njit
def _contest(C, out, w, mode, mark, want, wmark):
    """Whether `want` beats what we do now by the margin a switch needs."""
    if want == DEFENSE and mode == DEFENSE:
        return _beats(C, _worth(out, w, wmark), _worth(out, w, mark))
    if want == DEFENSE:
        return _beats(C, (1.0 - w) * out[O_GAIN + wmark], (1.0 + w) * out[O_COST + wmark])
    return _beats(C, (1.0 + w) * out[O_COST + mark], (1.0 - w) * out[O_GAIN + mark])


@njit
def step(C, me, opp, st, out):
    """One call per decision of our robot. Fills `out` and returns True when it evaluated."""
    t, left = me[I_T], me[I_LEFT]
    if st[S_T] >= 0.0:
        dt = max(t - st[S_T], 0.0)
        if st[S_MODE] == OFFENSE and hub_on(C, me[I_TEAM], me[I_FIRST_OFF], left):
            st[S_OUR_S] += dt
        if hub_on(C, 1.0 - me[I_TEAM], me[I_FIRST_OFF], left):
            for k in range(N_OPP):
                st[S_THEIR_S + k] += dt
    st[S_T] = t
    slider = me[I_OFFENSE]
    jump = abs(slider - st[S_SLIDER]) >= C[C_JUMP]
    errand = me[I_ERRAND] != 0.0
    out[O_EVALUATED] = 0.0
    if t < st[S_NEXT] - 1e-9 and not jump and errand == (st[S_MODE] == ERRAND):
        return False
    st[S_NEXT] = t + C[C_EVERY]
    st[S_SLIDER] = slider
    out[O_EVALUATED] = 1.0
    mode, mark = int(st[S_MODE]), int(st[S_MARK])
    if mode == DEFENSE and t - st[S_SINCE] >= C[C_SPELL_MAX] - 1e-9:
        st[S_COOL + mark] = t + C[C_COOLDOWN]
    gate, best = values(C, me, opp, st, out)
    out[O_GATE] = gate
    w = slider / 100.0
    pick = -1
    for k in range(N_OPP):
        legal = out[O_GAIN + k] > NOT_LEGAL
        if legal and (pick < 0 or _worth(out, w, k) > _worth(out, w, pick)):
            pick = k
    out[O_PICK] = pick
    hard = mode == DEFENSE and out[O_GAIN + mark] == NOT_LEGAL
    if errand:
        want, wmark, reason, hard = ERRAND, -1, R_ERRAND, True
    elif me[I_AUTO] != 0.0:
        want, wmark, reason, hard = OFFENSE, -1, R_AUTO, True
    elif slider >= 100.0:
        want, wmark, reason = OFFENSE, -1, R_SLIDER
    elif slider <= -100.0:
        if pick >= 0:
            want, wmark, reason = DEFENSE, pick, R_SLIDER
        else:
            want, wmark, reason, hard = POST, -1, R_RULES, True
    elif me[I_MARGIN] > C[C_LEAD] * _still_theirs(C, me, opp, st):
        want, wmark, reason, hard = OFFENSE, -1, R_LEAD, True
    elif pick >= 0 and _worth(out, w, pick) > 0.0:
        want, wmark, reason = DEFENSE, pick, R_VALUE
    else:
        want, wmark, reason = OFFENSE, -1, R_RULES if pick < 0 and gate != G_COOL else R_VALUE
    if hard and mode == DEFENSE and want == DEFENSE and st[S_COOL + mark] > t:
        reason = R_ROTATE
    hard = hard or (mode in (POST, ERRAND) and want != mode)
    forced = abs(slider) >= 100.0 and want != mode
    if want == mode and (want != DEFENSE or wmark == mark):
        st[S_WINS], st[S_RIVAL] = 0.0, -2.0
    elif not hard:
        young = mode == DEFENSE and t - st[S_SINCE] < C[C_SPELL_MIN] - 1e-9 and not forced
        if mode == OFFENSE and me[I_ETA] < C[C_LEG]:
            want, wmark, reason = mode, mark, R_LEG
        elif young:
            want, wmark, reason = mode, mark, R_SPELL
        elif not forced:
            rival = wmark if want == DEFENSE and mode == DEFENSE else -1.0 - want
            if _contest(C, out, -1.0 if slider <= -100.0 else w, mode, mark, want, wmark):
                st[S_WINS] = st[S_WINS] + 1.0 if st[S_RIVAL] == rival else 1.0
                st[S_RIVAL] = rival
                if st[S_WINS] < (1.0 if jump else C[C_WINS]):
                    want, wmark, reason = mode, mark, R_WAIT
            else:
                st[S_WINS], st[S_RIVAL] = 0.0, -2.0
                want, wmark, reason = mode, mark, R_WAIT
    if want != mode or (want == DEFENSE and wmark != mark):
        if mode == DEFENSE and mark >= 0 and st[S_COOL + mark] <= t:
            st[S_COOL + mark] = t + C[C_COOLDOWN]
        st[S_MODE], st[S_MARK], st[S_SINCE] = want, wmark, t
        st[S_WINS], st[S_RIVAL] = 0.0, -2.0
    out[O_MODE], out[O_MARK], out[O_REASON] = st[S_MODE], st[S_MARK], reason
    out[O_POST_X], out[O_POST_Y] = _post(C, me, opp, best)
    return True


@njit
def _leg_eta(w, K, j):
    """Seconds until robot `j`'s offense leg is over: inf when none is under way, as while it
    waits loaded at a hub that is off."""
    m = w.hm[j]
    if m[M_MODE] == DRIVE:
        x, y = (w.tx[j], w.ty[j]) if m[M_FINAL] == 1.0 else (m[M_MAIN_X], m[M_MAIN_Y])
        return math.hypot(x - w.x[j], y - w.y[j]) / max(math.hypot(w.vx[j], w.vy[j]), 1.0)
    if m[M_MODE] == STAND and m[M_FINAL] == 1.0:
        if m[M_KIND] == PICKUP:
            return max(m[M_TIMER], 0.0)
        if m[M_KIND] == SCORE and w.ht[j, T_FIRE] < 1e8:
            if m[M_LOAD] <= 0.0:
                return 0.0
            return m[M_LOAD] / w.ht[j, T_FIRE] if hub_active(w, K, w.team[j]) else math.inf
        if m[M_KIND] == SCORE:
            return max(m[M_TIMER], 0.0)
    return math.inf


@njit
def _beyond(w, F, K, j):
    """Teammates of `j` on the opponents' side of the line, as `human_kernel.may_cross` counts."""
    count, foe = 0, 1 - w.team[j]
    for i in range(w.n):
        if i != j and w.team[i] == w.team[j]:
            u, _ = own_view(F, K, foe, w.x[i], w.y[i])
            gu, _ = own_view(F, K, foe, w.tx[i], w.ty[i])
            count += min(u, gu) < K.human_pin_rule[4] - 0.4
    return count


@njit
def inputs_of(w, F, K, j, seen, passages, me, opp, offense, errand, left, first_off):
    """What our robot `j` knows, for `step`, from a world of human-like robots."""
    _watch_scores(w, F, K, j, seen)
    me[I_T], me[I_LEFT], me[I_AUTO], me[I_FIRST_OFF] = w.tick * TICK, left, 0.0, first_off
    me[I_TEAM], me[I_X], me[I_Y] = w.team[j], w.x[j], w.y[j]
    cap = w.ht[j, T_CAPACITY]
    me[I_LOAD] = min(w.hm[j, M_LOAD] / cap, 1.0) if cap > 0.0 else 0.0
    me[I_POINTS], me[I_ETA], me[I_ERRAND] = w.hm[j, M_BANKED], _leg_eta(w, K, j), errand
    me[I_OFFENSE], me[I_BEYOND] = offense, _beyond(w, F, K, j)
    me[I_HOME_X], me[I_HOME_Y] = w.hm[j, M_FAV_SCORE_X], w.hm[j, M_FAV_SCORE_Y]
    ours = theirs = 0.0
    k = 0
    for i in range(w.n):
        if w.team[i] == w.team[j]:
            ours += w.hm[i, M_BANKED]
            continue
        theirs += w.hm[i, M_BANKED]
        if k >= N_OPP:
            continue
        p = opp[k]
        p[P_ROBOT], p[P_X], p[P_Y], p[P_POINTS] = i, w.x[i], w.y[i], seen[i, 0]
        p[P_OUT] = 1.0 if w.hm[i, M_MODE] == DEAD else 0.0
        p[P_PROTECTED] = 1.0 if must_not_touch(w, F, K, j, i, 0.0) else 0.0
        p[P_DENY_X], p[P_DENY_Y] = deny_point(w, F, K, i, seen)
        p[P_CLOSES] = 1.0 if _closes_both(w, F, K, j, passages, p[P_DENY_X], p[P_DENY_Y]) else 0.0
        k += 1
    me[I_MARGIN] = ours - theirs


def explain(out: np.ndarray, opp: np.ndarray, names: dict[int, str] | None = None) -> str:
    """The decision in words, e.g. 'defending 4: worth more (denies 2.1 in 11 s, scoring 0.0)'."""
    mode, mark = int(out[O_MODE]), int(out[O_MARK])
    reason, gate = REASONS[int(out[O_REASON])], GATES[int(out[O_GATE])]

    def plan(k: int) -> str:
        name = (names or {}).get(int(opp[k, P_ROBOT]), str(int(opp[k, P_ROBOT])))
        gain = out[O_GAIN + k]
        denies = f"{gain:.1f}" if gain > NOT_LEGAL else "nothing allowed"
        window, cost = out[O_WINDOW + k], out[O_COST + k]
        return name, f"denies {denies} in {window:.0f} s, scoring {cost:.1f}"

    if mode == DEFENSE:
        name, numbers = plan(mark)
        return f"defending {name}: {reason} ({numbers})"
    if mode == POST:
        return f"holding a post: {gate or reason}"
    if mode == ERRAND:
        return "on an errand"
    why = f"{reason}: {gate}" if int(out[O_REASON]) == R_RULES and gate else reason
    pick = int(out[O_PICK])
    if pick < 0:
        return f"offense: {why} (scoring {out[O_V_OFF]:.1f} in 15 s)"
    name, numbers = plan(pick)
    return f"offense: {why} (defending {name} {numbers})"
