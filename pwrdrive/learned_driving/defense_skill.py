"""A learned defense skill: against one mark, where to stand and how hard to close on it.

A small network reads what our robot can see of the mark, the place it scores, the rules' counts
and the robots and structures around, and answers with a point and a closing speed of 0 to
1.5 m/s. The point is within 3 m of an anchor, in the mark's frame (along the way from the mark
to the place it scores, and across it); the anchor lies on that way, anywhere from the mark to
the place itself, so it can wait where the mark is going. The shadow's shield
(`defense.steer_to`) drives there: it lets go of pins in time, keeps out of protected zones and
hands off the robots in them, does not close the second passage of a 2026 pair, and routes
around structures. The rules are masked, in training too; what the network learns is position
and timing.

`defense_train` trains it; `skill_follow` plays it wherever the shadow played.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import arena_kernel as ak
from .config import TICK
from .defense import (
    P_CLOSING,
    P_COOLDOWN,
    P_HANDS_OFF,
    P_SPELL,
    S_COOL,
    S_COUNT,
    S_FROM,
    S_MARK,
    S_UNTIL,
    _count_pins,
    _markable,
    _pick_mark,
    _watch_scores,
    deny_point,
    shadow_point,
    steer_to,
)
from .geometry import clip, njit, robot_gap, structure_gap
from .human_kernel import (
    DEFEND,
    M_BANKED,
    M_FINAL,
    M_KIND,
    M_LOAD,
    M_MODE,
    M_PAUSED,
    M_PRESSED,
    S_HUB_END,
    S_HUB_S,
    S_HUBS,
    SCORE,
    STAND,
    T_CAPACITY,
    T_FIRE,
    T_PATIENCE,
    T_POINTS,
    T_SETTLE,
    TARGET,
    VISITOR,
    _applies,
    _depth,
    must_not_touch,
    own_view,
)

REACH = 3.0  # m from the mark, the farthest point it may choose
CLOSING = 1.5  # m/s toward the mark over the mark's own speed, the most it may choose
N_ACT = 4
PROBES = 8
PROBE_M = 0.8
OTHERS = 4
OBS_SIZE = 33 + 6 * OTHERS + PROBES + N_ACT
PRIV_SIZE = 16
# Its memory per world: the last action, then by robot its points when last seen and the seconds
# since they last grew.
K_PREV, K_BANKED = 0, N_ACT
K_SINCE = K_BANKED + ak.MAX_ROBOTS
K_SIZE = K_SINCE + ak.MAX_ROBOTS
SINCE_MOST = 9.0


@njit
def reset_memory(sk):
    sk[:] = 0.0
    sk[K_SINCE : K_SINCE + ak.MAX_ROBOTS] = SINCE_MOST


@njit
def frame(w, F, K, j, m, seen):
    """The mark's frame: `u` from the mark toward the place it scores, or from us through the
    mark once it is there; `v` across, turning the same way for either alliance."""
    dx, dy = deny_point(w, F, K, m, seen)
    ux, uy, far = ak._unit(dx - w.x[m], dy - w.y[m])
    if far < 0.2:
        ux, uy, d = ak._unit(w.x[m] - w.x[j], w.y[m] - w.y[j])
        if d < 1e-6:
            ux, uy = 1.0, 0.0
    hand = -1.0 if w.team[j] == 1 and K.human_mirrored else 1.0
    return ux, uy, -hand * uy, hand * ux, dx, dy, far


@njit
def _hub_at(w, K, team, tick):
    S = K.human_scoring
    left = (w.ends - tick) * TICK
    if S[S_HUBS] == 0.0 or w.ends <= 0 or left < S[S_HUB_END]:
        return True
    shift = int(S[S_HUBS]) - 1 - int((left - S[S_HUB_END]) // S[S_HUB_S])
    if shift < 0:
        return True
    first_off = int((w.seed >> np.uint64(11)) & np.uint64(1))
    return (shift % 2 == 0) != (team == first_off)


@njit
def hub_change_s(w, K, team, most):
    """Seconds until `team`'s hub turns on or off, up to `most`."""
    now = _hub_at(w, K, team, w.tick)
    t = 0.0
    while t < most:
        t += 0.5
        if _hub_at(w, K, team, w.tick + int(t / TICK)) != now:
            return t
    return most


@njit
def _zone_room(w, F, K, j, i, robot):
    """m between `robot`'s bumpers and the nearest zone in which `j` may not touch `i`."""
    room = 3.0
    for z in range(K.human_zones.shape[0]):
        if not _applies(w, K, z):
            continue
        who = int(K.human_zones[z, 0])
        if (robot == i and who == VISITOR) or (robot == j and who == TARGET):
            continue
        d, _, _ = _depth(F, K, z, w.team[i], w.x[robot], w.y[robot])
        room = min(room, -d - w.half[robot])
    return clip(room, -1.0, 3.0)


@njit
def remember(w, j, sk, dt):
    for i in range(w.n):
        if w.team[i] != w.team[j]:
            if w.hm[i, M_BANKED] > sk[K_BANKED + i]:
                sk[K_BANKED + i] = w.hm[i, M_BANKED]
                sk[K_SINCE + i] = 0.0
            else:
                sk[K_SINCE + i] = min(sk[K_SINCE + i] + dt, SINCE_MOST)


@njit
def _put(o, q, ux, uy, vx, vy, x, y, scale):
    o[q] = (x * ux + y * uy) / scale
    o[q + 1] = (x * vx + y * vy) / scale


@njit
def observe(w, F, K, j, m, P, st, seen, sk, o):
    """What our robot `j` sees of mark `m` and around it, for the network."""
    ux, uy, vx, vy, dx, dy, far = frame(w, F, K, j, m, seen)
    team = w.team[j]
    for q, i in ((0, j), (2, m)):
        cx, cy = own_view(F, K, team, w.x[i], w.y[i])
        o[q], o[q + 1] = 2.0 * cx / F.length - 1.0, 2.0 * cy / F.width - 1.0
    cx, cy = own_view(F, K, team, w.x[j] + ux, w.y[j] + uy)
    bx, by = own_view(F, K, team, w.x[j], w.y[j])
    o[4], o[5] = cx - bx, cy - by
    _put(o, 6, ux, uy, vx, vy, w.x[j] - w.x[m], w.y[j] - w.y[m], 5.0)
    _put(o, 8, ux, uy, vx, vy, w.vx[j], w.vy[j], 4.0)
    _put(o, 10, ux, uy, vx, vy, w.vx[m], w.vy[m], 4.0)
    o[12] = min(far, 10.0) / 5.0
    _put(o, 13, ux, uy, vx, vy, dx - w.x[j], dy - w.y[j], 5.0)
    gap = robot_gap(w.x[j], w.y[j], w.yaw[j], w.half[j], w.x[m], w.y[m], w.yaw[m], w.half[m])
    o[15] = clip(gap, -0.2, 3.0) / 3.0
    o[16] = 1.0 if w.touch[j, m] < 0.1 else 0.0
    o[17] = max(1.0 - w.touch[j, m], 0.0)
    o[18] = math.hypot(w.vx[m], w.vy[m]) / 4.0
    o[19] = min(w.calm[m], 3.0) / 3.0
    o[20] = sk[K_SINCE + m] / SINCE_MOST
    o[21] = min(st[S_COUNT + m] / K.pin_limit_s, 2.0)
    o[22] = min(w.pin[j, m] / K.pin_limit_s, 2.0)
    o[23] = 1.0 if st[S_FROM] >= 0 else 0.0
    o[24] = 1.0 if must_not_touch(w, F, K, j, m, P[P_HANDS_OFF]) else 0.0
    o[25] = _zone_room(w, F, K, j, m, m) / 3.0
    o[26] = _zone_room(w, F, K, j, m, j) / 3.0
    theirs = 1 - team
    o[27] = 1.0 if _hub_at(w, K, theirs, w.tick) else 0.0
    o[28] = hub_change_s(w, K, theirs, 25.0) / 25.0
    o[29] = 1.0 if _hub_at(w, K, team, w.tick) else 0.0
    o[30] = min(math.hypot(w.x[j] - w.x[m], w.y[j] - w.y[m]), 15.0) / 5.0
    o[31] = clip(structure_gap(F, w.x[m], w.y[m], w.yaw[m], w.half[m]), 0.0, 1.5) / 1.5
    o[32] = clip(structure_gap(F, w.x[j], w.y[j], w.yaw[j], w.half[j]), 0.0, 1.5) / 1.5
    used = 0
    for rank in range(OTHERS):
        best, at = 1e18, -1
        for i in range(w.n):
            if i != j and i != m and not used >> i & 1:
                d = (w.x[i] - w.x[j]) ** 2 + (w.y[i] - w.y[j]) ** 2
                if d < best:
                    best, at = d, i
        q = 33 + 6 * rank
        if at < 0:
            o[q : q + 6] = 0.0
            continue
        used |= 1 << at
        o[q] = 1.0
        o[q + 1] = 1.0 if w.team[at] != team else 0.0
        _put(o, q + 2, ux, uy, vx, vy, w.x[at] - w.x[j], w.y[at] - w.y[j], 5.0)
        _put(o, q + 4, ux, uy, vx, vy, w.vx[at] - w.vx[j], w.vy[at] - w.vy[j], 4.0)
    q = 33 + 6 * OTHERS
    for k in range(PROBES):
        a = 2.0 * math.pi * k / PROBES
        px = w.x[j] + PROBE_M * (math.cos(a) * ux + math.sin(a) * vx)
        py = w.y[j] + PROBE_M * (math.cos(a) * uy + math.sin(a) * vy)
        o[q + k] = clip(structure_gap(F, px, py, w.yaw[j], w.half[j]), -0.5, 1.0)
    for c in range(N_ACT):
        o[q + PROBES + c] = sk[K_PREV + c]


@njit
def privileged(w, K, j, m, ratio, spell_left, o):
    """What only a critic may see: the mark's load, its interrupted stop and its kind."""
    t, h = w.ht[m], w.hm[m]
    cap = max(t[T_CAPACITY], 1e-9)
    o[0] = min(h[M_LOAD] / cap, 1.0)
    o[1] = h[M_PAUSED]
    o[2] = h[M_PRESSED] / max(t[T_PATIENCE], 0.1)
    o[3] = 1.0 if h[M_MODE] == STAND else 0.0
    o[4] = 1.0 if h[M_KIND] == SCORE else 0.0
    o[5] = h[M_FINAL]
    o[6] = min(t[T_FIRE], 20.0) / 8.0
    o[7] = t[T_POINTS]
    o[8] = t[T_SETTLE]
    o[9] = ratio
    o[10] = spell_left / 12.0
    o[11] = (w.ends - w.tick) * TICK / 140.0
    o[12] = (w.tx[m] - w.x[m]) / 5.0
    o[13] = (w.ty[m] - w.y[m]) / 5.0
    o[14] = 1.0 if h[M_MODE] == DEFEND else 0.0
    o[15] = min(cap, 30.0) / 12.0


@njit
def mlp(theta, o, out):
    """The network's mean action: tanh layers over inputs normalised by its own scales."""
    n, h, k = int(theta[0]), int(theta[1]), int(theta[2])
    at = 3
    x = np.empty(n)
    for i in range(n):
        x[i] = clip((o[i] - theta[at + i]) / theta[at + n + i], -10.0, 10.0)
    at += 2 * n
    a = np.empty(h)
    for c in range(h):
        a[c] = theta[at + n * h + c]
    for i in range(n):
        xi, base = x[i], at + i * h
        for c in range(h):
            a[c] += xi * theta[base + c]
    for c in range(h):
        a[c] = math.tanh(a[c])
    at += n * h + h
    b = np.empty(h)
    for c in range(h):
        b[c] = theta[at + h * h + c]
    for i in range(h):
        ai, base = a[i], at + i * h
        for c in range(h):
            b[c] += ai * theta[base + c]
    for c in range(h):
        b[c] = math.tanh(b[c])
    at += h * h + h
    for c in range(k):
        out[c] = theta[at + h * k + c]
    for i in range(h):
        bi, base = b[i], at + i * k
        for c in range(k):
            out[c] += bi * theta[base + c]


@njit
def prepare(w, F, K, j, P, st, seen, sk, m, o):
    """The bookkeeping of a decision against mark `m`, then its observation into `o`."""
    _watch_scores(w, F, K, j, seen)
    _count_pins(w, F, K, j, P, st, seen)
    remember(w, j, sk, TICK * K.decision_ticks)
    st[S_MARK] = m
    observe(w, F, K, j, m, P, st, seen, sk, o)


@njit
def command(w, F, K, j, P, st, seen, passages, m, a, sk):
    """The field-relative command for action `a` against mark `m`."""
    for c in range(N_ACT):
        sk[K_PREV + c] = clip(a[c], -1.0, 1.0)
    a0, a1, a2, a3 = sk[K_PREV], sk[K_PREV + 1], sk[K_PREV + 2], sk[K_PREV + 3]
    ux, uy, vx, vy, dx, dy, _ = frame(w, F, K, j, m, seen)
    along = 0.5 * (a3 + 1.0)
    px = w.x[m] + along * (dx - w.x[m]) + REACH * (a0 * ux + a1 * vx)
    py = w.y[m] + along * (dy - w.y[m]) + REACH * (a0 * uy + a1 * vy)
    return steer_to(w, F, K, j, P, st, passages, m, px, py, 0.5 * (a2 + 1.0) * CLOSING)


@njit
def shadow_action(w, F, K, j, P, seen, m, a):
    """The shadow's choice as an action of the skill: what behaviour cloning copies."""
    ux, uy, vx, vy, _, _, _ = frame(w, F, K, j, m, seen)
    px, py = shadow_point(w, F, K, j, P, seen, m)
    rx, ry = px - w.x[m], py - w.y[m]
    a[0] = clip((rx * ux + ry * uy) / REACH, -1.0, 1.0)
    a[1] = clip((rx * vx + ry * vy) / REACH, -1.0, 1.0)
    a[2] = clip(2.0 * P[P_CLOSING] / CLOSING - 1.0, -1.0, 1.0)
    a[3] = -1.0


@njit
def skill_follow(w, F, K, j, P, st, seen, passages, m, theta, sk):
    """The skill on mark `m`, chosen by someone else, as `defense.shadow_follow`."""
    o = np.empty(OBS_SIZE)
    a = np.empty(N_ACT)
    prepare(w, F, K, j, P, st, seen, sk, m, o)
    mlp(theta, o, a)
    return command(w, F, K, j, P, st, seen, passages, m, a, sk)


@njit
def skill_decide(w, F, K, j, P, st, seen, passages, theta, sk):
    """The skill choosing its own marks as the shadow does (`defense.shadow_decide`)."""
    now = w.tick
    _watch_scores(w, F, K, j, seen)
    m = int(st[S_MARK])
    if m < 0 or now >= st[S_UNTIL] or not _markable(w, F, K, j, m, st):
        if m >= 0:
            st[S_COOL + m] = now + P[P_COOLDOWN] / TICK
        m = _pick_mark(w, F, K, j, st, seen)
        st[S_MARK] = m
        st[S_UNTIL] = now + ak._uni(w, P[P_SPELL], P[P_SPELL + 1]) / TICK
    if m < 0:
        _count_pins(w, F, K, j, P, st, seen)
        return 0.0, 0.0, 0.0
    return skill_follow(w, F, K, j, P, st, seen, passages, m, theta, sk)


NONE = np.zeros(0)


def flatten(net: dict, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """The network as the flat array `mlp` reads."""
    n, h = net["w1"].shape
    k = net["w3"].shape[1]
    parts = [np.array([n, h, k], float), mean, std]
    for name in ("w1", "b1", "w2", "b2", "w3", "b3"):
        parts.append(np.asarray(net[name], float).ravel())
    return np.concatenate(parts)


def load(path: str | Path) -> np.ndarray:
    """A trained skill from `defense_train`'s .npz."""
    with np.load(path) as f:
        net = {k[3:]: f[k] for k in f.files if k.startswith("pi/")}
        return flatten(net, f["norm/mean"], f["norm/std"])
