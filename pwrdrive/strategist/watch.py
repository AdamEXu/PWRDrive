"""What the strategist is told: nothing its robot could not know.

`Watch` keeps what the inputs remember (where fuel was believed to lie, the last shots) and writes
them for any robots of an `Interface`, all in their alliance's own frame. Fuel is a map of the
yellow its cameras saw (`heat`), its own pose and the other robots those the driver is given, and
contacts and pins those it worked out itself (`tracks.feel`).
`privileged` is the truth, for the critic alone, which is never deployed."""

from __future__ import annotations

import math
from collections import namedtuple

import numpy as np

from pwrdrive.fuel_map import geometry as fg
from pwrdrive.jit_cache import nb
from pwrdrive.learned_driving.geometry import keepout_gap, njit
from pwrdrive.sim2d import match_config as mc
from pwrdrive.sim2d import match_game as mg
from pwrdrive.sim2d import match_physics as mp

from . import heat, sight, steer, tracks
from . import kernel as sk

GRID = (sk.CELLS_X, sk.CELLS_Y)
MAPS = ("known", "believed", "age", "partner", "partner_vx", "partner_vy", "foe", "foe_vx",
        "foe_vy", "open")  # fmt: skip
NUMBERS = (
    "x", "y", "cos", "sin", "vx", "vy", "spin", "auto", "left", "lit", "change", "ordered",
    "endgame", "pays", "pays_later", "stance", "home", "lob", "shots_1", "shots_3", "since_shot",
    "open", *(f"fuel_{k}" for k in range(sk.FUELS)), *(f"cap_{k}" for k in range(len(sk.CAPS))),
    "goal_x", "goal_y", "since", "there", "stop", "path", "blocked", "over", "pinning", "pinned",
)  # fmt: skip
AT = {k: q for q, k in enumerate(NUMBERS)}
OTHERS = 5
OTHER = ("is", "dx", "dy", "vx", "vy", "foe", "age", "still", "pin_us", "pin_it", "touch")
FLAT = len(NUMBERS) + OTHERS * len(OTHER)
TRUE_MAPS = ("balls", "partner", "foe")
TRUE_NUMBERS = ("ahead", "ours", "theirs", "coming", "going", "at_home", "at_theirs", "inside",
                "damage", "chute", "foe_chute")  # fmt: skip
TRUE_OTHER = ("is", "dx", "dy", "vx", "vy", "foe", "inside", "same")
TRUE_FLAT = len(TRUE_NUMBERS) + OTHERS * len(TRUE_OTHER)

FADE_S = 20.0  # half-life of a belief about a cell out of sight
AGE_S = 20.0
ARRIVES_S = 1.4  # from the intake into the hub
BALLS = 4.0
SPEED = 3.0
NEVER_S = 5.0

Memory = namedtuple("Memory", "believed seen_at when shots_1 shots_3 since_shot fired blocked")


def static_maps(F, R) -> np.ndarray:
    """(24, 12, k) of the field itself, in the own frame."""
    out = np.zeros((sk.CELLS, 8), np.float32)
    for c in range(sk.CELLS):
        x, y = sk.centre(F, c)
        gap = keepout_gap(F, x, y, 0.0, R.half)
        out[c] = (x < R.line, x > R.length - R.line, R.ok[c], not math.isnan(R.spots[c, 2]),
                  min(max(gap, -0.5), 1.0), sk._under(R, x, y),
                  2.0 * x / R.length - 1.0, 2.0 * y / R.width - 1.0)  # fmt: skip
    return out.reshape(*GRID, -1)


@njit
def _lit(G, w, a, t):
    return mg.dark_hub(G, w, t) != a


@njit
def hub_clock(G, w, a, t):
    """(our hub is on, seconds until that changes as far as anyone has said)."""
    on = _lit(G, w, a, t)
    if G.leader[w] < 0:
        return on, max(mg.SHIFTS[0] - t, 0.0)
    for s in mg.SHIFTS:
        if s > t and _lit(G, w, a, s) != on:
            return on, s - t
    return on, max(mg.MATCH_S - t, 0.0)


@njit
def _own(v, i, estimated):
    if estimated:
        o = v.e_seen[i]
        return o[0], o[1], o[2], o[3], o[4], o[5]
    return v.x[i], v.y[i], v.yaw[i], v.vx[i], v.vy[i], v.w[i]


@njit
def _cells_seen(S, T, D, E, w, i, a, F, out):
    """Which cells this robot's cameras show now: their middle is in an image, nothing before it."""
    out[:] = False
    n, still = S.n[w], E.static.shape[0]
    boxes = np.zeros((still + 2 * (n - 1), 6))
    boxes[:still] = E.static
    others = np.empty((n - 1, 6))
    for j in range(n - 1):
        k = j + (j >= i)
        others[j, 0], others[j, 1] = S.pose[w, k, 0], S.pose[w, k, 1]
        others[j, 2], others[j, 3] = E.body[0], E.body[1]
        others[j, 4], others[j, 5] = S.pose[w, k, 2], E.body[2]
    fg.robot_boxes(others, E.core, boxes[still:])
    view = (np.zeros(fg.OCC_COLS, np.int64), np.zeros((fg.OCC_COLS, fg.OCC_MAX)),
            np.zeros((fg.OCC_COLS, fg.OCC_MAX)))  # fmt: skip
    m, o, pose = np.zeros((3, 3)), np.zeros(3), np.zeros(6)
    sight._pose(S, T, D, w, i, 0.0, pose)
    for q in range(E.cams.shape[0]):
        fg.camera_frame(E.cams[q], pose, m, o)
        fg.occlusion(E.cams[q], m, o, boxes, *view)
        for c in range(sk.CELLS):
            if not out[c]:
                x, y = sk._turned(a, F, *sk.centre(F, c))
                out[c] = sight._shows(E.cams[q], m, o, view, x, y, fg.BALL_R, E.reach)[0]


@njit
def _believe(S, T, D, B, G, H, E, M, F, w, i, a, known, seen):
    """What it now thinks lies in each cell: what it sees, elsewhere what it saw, fading."""
    tick = G.tick[w]
    known[:] = 0.0
    if H.on[0]:
        share = np.empty(sk.CELLS)
        heat.by_cell(H, F, w, i, a, sk.CELLS_X, sk.CELLS_Y, known, share)
        seen[:] = share >= 0.5
    else:
        for b in range(B.state.shape[1]):
            lies, x, y = sight.ball(E, B, w, i, b)
            if lies:
                known[sk.cell_of(F, *sk._turned(a, F, x, y))] += 1.0
        seen[:] = True
        if E.on[0]:
            _cells_seen(S, T, D, E, w, i, a, F, seen)
    fade = 0.5 ** ((tick - M.when[w, i]) * mg.TICK / FADE_S)
    M.when[w, i] = tick
    for c in range(sk.CELLS):
        if seen[c]:
            M.believed[w, i, c], M.seen_at[w, i, c] = known[c], tick
        else:
            M.believed[w, i, c] = max(M.believed[w, i, c] * fade, known[c])


@nb.njit(cache=True, nogil=True, error_model="numpy")
def recall_part(W, first, every, S, T, D, B, G, H, E, F, M, who, left):
    """Balls that the robots `who` remember in each cell out of sight, beside those on the map."""
    known, seen = np.empty(sk.CELLS), np.empty(sk.CELLS, np.bool_)
    for w in range(first, S.pose.shape[0], every):
        for i in range(S.n[w]):
            if who[w, i]:
                _believe(S, T, D, B, G, H, E, M, F, w, i, G.alliance[w, i], known, seen)
                for c in range(sk.CELLS):
                    left[w, i, c] = 0.0 if seen[c] else max(M.believed[w, i, c] - known[c], 0.0)


def laid_out(config, F) -> np.ndarray:
    """(alliances, cells): the balls in each cell of the alliance's own frame before a match, where
    the manual puts them. How they come to lie in one match is for the cameras to see."""
    fuel = config.fuel.model_copy(update={"stage_jitter": 0.0})
    staging = mc.Staging(config.model_copy(update={"fuel": fuel}), config.num_robots)
    staging.reset(None, np.random.default_rng(0))
    out = np.zeros((2, sk.CELLS))
    for x, y, _ in staging.pos[staging.state == mp.FIELD]:
        for a in (mg.RED, mg.BLUE):
            out[a, sk.cell_of(F, *sk._turned(a, F, x, y))] += 1.0
    return out


@nb.njit(cache=True, nogil=True, error_model="numpy")
def pass_part(W, first, every, S, G, V, A, M, estimated, seconds):
    """After every step: the shots it felt in its wheel speed, and whether it is held up."""
    for w in range(first, S.pose.shape[0], every):
        for i in range(S.n[w]):
            if not A.learns[w, i]:
                continue
            fired = A.felt[w, i]
            new = max(fired - M.fired[w, i], 0)
            M.fired[w, i] = fired
            M.shots_1[w, i] = M.shots_1[w, i] * math.exp(-seconds) + new
            M.shots_3[w, i] = M.shots_3[w, i] * math.exp(-seconds / 3.0) + new
            M.since_shot[w, i] = 0.0 if new else min(M.since_shot[w, i] + seconds, NEVER_S)
            _, _, _, vx, vy, _ = _own(V[w, G.alliance[w, i]], i, estimated)
            slow = math.hypot(vx, vy) < 0.2
            M.blocked[w, i] = min(M.blocked[w, i] + seconds, 2.0) if slow else 0.0


@njit
def _numbers(v, G, A, R, M, w, i, a, pause, x, y, yaw, vx, vy, spin, stance, o):
    t = max(G.clock[w], 0) * mg.TICK
    lit, change = hub_clock(G, w, a, t)
    o[0], o[1] = 2.0 * x / R.length - 1.0, 2.0 * y / R.width - 1.0
    o[2], o[3], o[4], o[5], o[6] = math.cos(yaw), math.sin(yaw), vx / SPEED, vy / SPEED, spin / 5.0
    o[7] = mg.state_of(G, w) in (mg.BEFORE, mg.AUTO)
    o[8], o[9], o[10] = 1.0 - t / mg.MATCH_S, lit, min(change / 25.0, 2.0)
    o[11], o[12] = G.leader[w] >= 0, t >= mg.SHIFTS[4]
    o[13] = sk.credited(G, w, a, G.tick[w] + int(ARRIVES_S / mg.TICK), pause)
    o[14] = sk.credited(G, w, a, G.tick[w] + int((ARRIVES_S + 3.0) / mg.TICK), pause)
    o[15] = stance
    o[16] = sk.at_home(R, x, y, yaw, vx)
    o[17] = sk.lob_from(R, x, y, -1)[0]
    o[18], o[19] = M.shots_1[w, i] / 4.0, M.shots_3[w, i] / 10.0
    o[20], o[21] = M.since_shot[w, i] / NEVER_S, A.open[w, i]
    q = 22
    o[q + A.fuel[w, i]] = 1.0
    q += sk.FUELS
    for k in range(len(sk.CAPS)):
        o[q + k] = abs(A.cap[w, i] - sk.CAPS[k]) < 0.1
    q += len(sk.CAPS)
    first = A.first[w, i]
    o[q] = 0.0 if first else (A.want[w, i, 0] - x) / 8.0
    o[q + 1] = 0.0 if first else (A.want[w, i, 1] - y) / 8.0
    o[q + 2], o[q + 3], o[q + 4] = A.since[w, i] / sk.PERIOD, A.there[w, i], A.stop[w, i]
    o[q + 5] = min(v.path[i] / 10.0, 2.0)
    o[q + 6], o[q + 7] = M.blocked[w, i], A.over[w, i] != steer.FREE
    ours = theirs = 0.0
    for j in range(v.n):
        if j == i or tracks.lost(v, i, j):
            continue
        ours, theirs = max(ours, v.pin[i, j]), max(theirs, v.pin[j, i])
    o[q + 8], o[q + 9] = min(ours / 3.0, 2.0), min(theirs / 3.0, 2.0)


@nb.njit(cache=True, nogil=True, error_model="numpy")
def observe_part(W, first, every, S, T, D, B, G, V, F, R, H, E, X, A, M, row, stance, cells, pause,
                 estimated, maps, flat):  # fmt: skip
    """Robot (w, i) into row `row[w, i]`, where that is not negative."""
    known, seen = np.empty(sk.CELLS), np.empty(sk.CELLS, np.bool_)
    for w in range(first, S.pose.shape[0], every):
        for i in range(S.n[w]):
            r = row[w, i]
            if r < 0:
                continue
            a = G.alliance[w, i]
            v = V[w, a]
            maps[r], flat[r] = 0.0, 0.0
            tracks.tell(X, v, w, i, tracks.STRATEGIST)
            tracks.swap_contacts(X, v, w, i)
            _believe(S, T, D, B, G, H, E, M, F, w, i, a, known, seen)
            for c in range(sk.CELLS):
                p, q = c // sk.CELLS_Y, c % sk.CELLS_Y
                maps[r, p, q, 0] = known[c] / BALLS
                maps[r, p, q, 1] = M.believed[w, i, c] / BALLS
                age = (G.tick[w] - M.seen_at[w, i, c]) * mg.TICK
                maps[r, p, q, 2] = min(age / AGE_S, 1.0)
                maps[r, p, q, 9] = cells[w, i, c]
            x, y, yaw, vx, vy, spin = _own(v, i, estimated)
            _numbers(v, G, A, R, M, w, i, a, pause, x, y, yaw, vx, vy, spin, stance[w, i], flat[r])
            k = 0
            for j in range(v.n):
                if j == i or tracks.lost(v, i, j):
                    continue
                t, foe = v.track[i, j], v.team[j] != v.team[i]
                sure = 1.0 / (1.0 + v.sage[i, j])
                c, ch = sk.cell_of(F, t[0], t[1]), 6 if foe else 3
                p, q = c // sk.CELLS_Y, c % sk.CELLS_Y
                maps[r, p, q, ch] += sure
                maps[r, p, q, ch + 1] += sure * t[2] / SPEED
                maps[r, p, q, ch + 2] += sure * t[3] / SPEED
                o = flat[r, len(NUMBERS) + k * len(OTHER) :]
                o[0], o[1], o[2] = 1.0, (t[0] - x) / 8.0, (t[1] - y) / 8.0
                o[3], o[4], o[5] = t[2] / SPEED, t[3] / SPEED, foe
                o[6], o[7] = min(v.sage[i, j], 4.0) / 2.0, v.still[i, j] / 2.0
                o[8], o[9] = min(v.pin[j, i] / 3.0, 2.0), min(v.pin[i, j] / 3.0, 2.0)
                o[10] = v.touch[i, j] < 0.5
                k += 1
            tracks.swap_contacts(X, v, w, i)


@nb.njit(cache=True, nogil=True, error_model="numpy")
def truth_part(W, first, every, S, B, G, V, F, R, row, kind, maps, flat):
    """The same rows as they truly are. `kind` (w, n): who drives, to tell copies of the policy."""
    for w in range(first, S.pose.shape[0], every):
        if not (row[w] >= 0).any():
            continue
        for i in range(S.n[w]):
            r = row[w, i]
            if r < 0:
                continue
            a = G.alliance[w, i]
            v = V[w, a]
            maps[r], flat[r] = 0.0, 0.0
            o, home, away = flat[r], 0, 0
            for b in range(B.state.shape[1]):
                if B.state[w, b] == mp.FIELD:
                    x, y = sk._turned(a, F, B.pos[w, b, 0], B.pos[w, b, 1])
                    c = sk.cell_of(F, x, y)
                    maps[r, c // sk.CELLS_Y, c % sk.CELLS_Y, 0] += 1.0 / BALLS
                    home += x < R.line
                    away += x > R.length - R.line
                elif B.state[w, b] == mp.FLYING and G.arrives[w, b] >= 0 and G.counts[w, b]:
                    o[3 if G.alliance[w, G.shot_by[w, b]] == a else 4] += 0.2
            ours = G.fuel_auto[w, a] + G.fuel_teleop[w, a]
            theirs = G.fuel_auto[w, 1 - a] + G.fuel_teleop[w, 1 - a]
            o[0], o[1], o[2] = (ours - theirs) / 50.0, ours / 100.0, theirs / 100.0
            o[5], o[6], o[7] = home / 50.0, away / 50.0, G.path_n[w, i] / 4.0
            o[8] = G.damage[w, i]
            mine = 1 if a == mg.RED else 0
            o[9], o[10] = G.chute_n[w, mine] / 25.0, G.chute_n[w, 1 - mine] / 25.0
            k = len(TRUE_NUMBERS)
            for j in range(S.n[w]):
                if j == i:
                    continue
                foe = G.alliance[w, j] != a
                c = sk.cell_of(F, v.x[j], v.y[j])
                maps[r, c // sk.CELLS_Y, c % sk.CELLS_Y, 2 if foe else 1] += 1.0
                q = o[k : k + len(TRUE_OTHER)]
                q[0], q[1], q[2] = 1.0, (v.x[j] - v.x[i]) / 8.0, (v.y[j] - v.y[i]) / 8.0
                q[3], q[4], q[5] = v.vx[j] / SPEED, v.vy[j] / SPEED, foe
                q[6], q[7] = G.path_n[w, j] / 4.0, kind[w, j] >= 0
                k += len(TRUE_OTHER)


class Watch:
    def __init__(self, play):
        r = (play.sim.worlds, play.sim.robots)
        f = np.zeros
        self.play = play
        self.memory = Memory(
            f((*r, sk.CELLS)), f((*r, sk.CELLS), np.int64), f(r, np.int64), f(r), f(r), f(r),
            f(r, np.int64), f(r),
        )  # fmt: skip
        self.stance = f(r)
        self.static = static_maps(play.F, play.R)
        self.laid = laid_out(play.sim.config, play.F)
        self.estimated = bool(play.arena.pose_error)

    def start(self, which=None) -> None:
        """After `Interface.reset` of the worlds `which` (all)."""
        s, M = self.play.sim, self.memory
        at = np.arange(s.worlds) if which is None else np.flatnonzero(which)
        M.believed[at] = self.laid[s.game.alliance[at]]
        M.when[at] = s.game.tick[at, None]
        M.seen_at[at] = s.game.tick[at, None, None]
        M.shots_1[at] = M.shots_3[at] = M.blocked[at] = 0.0
        M.since_shot[at], M.fired[at] = NEVER_S, 0

    def step(self) -> None:
        """After every `Interface.step`."""
        p = self.play
        p.sim._each(pass_part, p.sim.state, p.sim.game, p.V, p.brain, self.memory, self.estimated,
                    sk.DECISION * mg.TICK)  # fmt: skip

    def recall(self, robot: int, world: int = 0) -> np.ndarray:
        """What the maps `believed` hold beyond `known`, as points of the field for code that reads
        a list of balls: each at the middle of its cell."""
        p, s = self.play, self.play.sim
        who = np.zeros((s.worlds, s.robots), bool)
        who[world, robot] = True
        left = np.zeros((*who.shape, sk.CELLS))
        s._each(recall_part, s.state, s.bots, s.body, s.balls, s.game, p.heat, p.sight, p.F,
                self.memory, who, left)  # fmt: skip
        n = np.rint(left[world, robot]).astype(int)
        at = [p.turned(robot, *sk.centre(p.F, c), world) for c in np.flatnonzero(n)]
        return np.repeat(np.array(at).reshape(-1, 2), n[n > 0], axis=0)

    def rows(self, who) -> np.ndarray:
        return np.where(who, np.cumsum(who).reshape(who.shape) - 1, -1)

    def observe(self, who) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(maps, flat, cells that may be chosen) of the robots `who` (worlds, robots), in order."""
        p, s = self.play, self.play.sim
        cells, _ = p.masks()
        n = int(who.sum())
        maps, flat = np.empty((n, *GRID, len(MAPS)), np.float32), np.empty((n, FLAT), np.float32)
        s._each(observe_part, s.state, s.bots, s.body, s.balls, s.game, p.V, p.F, p.R, p.heat,
                p.sight, p.tracks, p.brain, self.memory, self.rows(who), self.stance, cells,
                s.rules.pause, self.estimated, maps, flat)  # fmt: skip
        return maps, flat, cells[who]

    def truth(self, who, kind) -> tuple[np.ndarray, np.ndarray]:
        p, s = self.play, self.play.sim
        n = int(who.sum())
        maps = np.empty((n, *GRID, len(TRUE_MAPS)), np.float32)
        flat = np.empty((n, TRUE_FLAT), np.float32)
        s._each(truth_part, s.state, s.balls, s.game, p.V, p.F, p.R, self.rows(who), kind, maps,
                flat)  # fmt: skip
        return maps, flat


__all__ = ["Watch", "static_maps"]
