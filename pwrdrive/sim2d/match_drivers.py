"""`control.scripted`'s two drivers for every robot of many worlds: the one that collects and shoots
in teleop, and `auton_shoot`."""

from __future__ import annotations

import math
from collections import namedtuple

import numpy as np

from pwrdrive.control import scripted as cs

from . import match_game as mg
from . import physics as ph
from .match_physics import FIELD

njit = ph.njit

Script = namedtuple("Script", "start_y last stall nudge unclog turn")
Plan = namedtuple(
    "Plan",
    "zone spot_x spot_y hold_x collect_x top nudge_max nudge_step stall unclog_after unclog hub_x turns",
)


def script(w: int, n: int) -> Script:
    i = np.int64
    s = Script(np.full((w, n), np.nan), *(np.zeros((w, n), i) for _ in range(4)),
               np.full((w, n, 2), -1))  # fmt: skip
    s.last[:] = -1
    return s


def plan(config) -> Plan:
    top = config.robot_params.max_vel
    spots = np.array([cs._shoot_spot(a, config.field_file) for a in ("red", "blue")], float)
    away = cs._AUTON_COLLECT_STANDOFF
    return Plan(
        zone=np.array([cs._zone_line(a, config.field_file) for a in ("red", "blue")]),
        spot_x=spots[:, 0], spot_y=spots[:, 1],
        hold_x=np.array([cs._AUTON_HOLD_X_RED, cs._AUTON_HOLD_X_BLUE]),
        collect_x=np.array([cs._CENTER_X + away, cs._CENTER_X - away]), top=float(top),
        nudge_max=cs._AUTON_NUDGE_MAX, nudge_step=cs._AUTON_NUDGE_STEP, stall=cs._AUTON_STALL_TICKS,
        unclog_after=cs._AUTON_UNCLOG_AFTER, unclog=cs._AUTON_UNCLOG_TICKS,
        hub_x=np.array([cs._HUB_X["red"], cs._HUB_X["blue"]]),
        turns=cs.starts_on_the_line(config.field_file),
    )  # fmt: skip


@njit
def _nearest(F, w, x, y, lo, hi):
    best, at = np.inf, -1
    for b in range(F.state.shape[1]):
        if F.state[w, b] == FIELD:
            bx, by = F.pos[w, b, 0], F.pos[w, b, 1]
            d = (bx - x) ** 2 + (by - y) ** 2
            if d < best and lo < bx < hi:
                best, at = d, b
    return at


@njit
def _toward(C, w, i, dx, dy, top, least):
    d = math.hypot(dx, dy)
    v = min(top, max(least, d)) / d if d >= 1e-6 else 0.0
    C.chassis[w, i, 0], C.chassis[w, i, 1] = dx * v, dy * v


@njit
def _turn(S, G, T, A, w, i, routine):
    """`scripted.HomeTurn.omega`."""
    a = G.alliance[w, i]
    off = (0.0 if a == mg.BLUE else math.pi) - S.pose[w, i, 2]
    off = math.atan2(math.sin(off), math.cos(off))
    if A.turn[w, i, routine] < 0:
        A.turn[w, i, routine] = T.turns and abs(off) > math.pi / 2
    if abs(off) <= cs._TURN_DONE:
        A.turn[w, i, routine] = 0
    if not A.turn[w, i, routine] or abs(S.pose[w, i, 0] - T.hub_x[a]) < cs._TURN_ROOM:
        return 0.0
    return min(max(cs._TURN_GAIN * off, -cs._TURN_MAX), cs._TURN_MAX)


@njit
def _teleop(S, F, G, T, A, C, w, i):
    a = G.alliance[w, i]
    x, y = S.pose[w, i, 0], S.pose[w, i, 1]
    if not G.running[w] or mg.state_of(G, w) not in (mg.AUTO, mg.TELEOP):
        return
    C.intake[w, i] = True
    C.chassis[w, i, 2] = _turn(S, G, T, A, w, i, 1)
    if G.path_n[w, i]:
        if not (x <= T.zone[a] if a == mg.BLUE else x >= T.zone[a]):
            _toward(C, w, i, T.spot_x[a] - x, T.spot_y[a] - y, T.top, 0.6)
        return
    b = _nearest(F, w, x, y, -np.inf, np.inf)
    if b >= 0:
        _toward(C, w, i, F.pos[w, b, 0] - x, F.pos[w, b, 1] - y, T.top, 0.6)


@njit
def _auton(S, F, G, T, A, C, w, i):
    a = G.alliance[w, i]
    x, y = S.pose[w, i, 0], S.pose[w, i, 1]
    if math.isnan(A.start_y[w, i]):
        A.start_y[w, i] = y
    if A.unclog[w, i] > 0 or G.dry[w, i] >= T.unclog_after:
        A.unclog[w, i] = T.unclog if A.unclog[w, i] <= 0 else A.unclog[w, i] - 1
        A.stall[w, i] = 0
        C.extake[w, i] = True
        return
    C.chassis[w, i, 2] = _turn(S, G, T, A, w, i, 0)
    n = G.path_n[w, i]
    C.intake[w, i] = True
    if n == 0:
        A.last[w, i], A.stall[w, i] = 0, 0
        tx, ty = T.collect_x[a], A.start_y[w, i]
        b = _nearest(F, w, x, y, min(T.hold_x[a], tx), max(T.hold_x[a], tx))
        if b >= 0:
            tx, ty = F.pos[w, b, 0], F.pos[w, b, 1]
        _toward(C, w, i, tx - x, ty - y, T.top, 0.4)
        return
    A.stall[w, i] = A.stall[w, i] + 1 if 0 <= A.last[w, i] <= n else 0
    A.last[w, i] = n
    if A.stall[w, i] >= T.stall:
        A.stall[w, i] = 0
        step = abs(A.nudge[w, i]) + 1
        if step * T.nudge_step > T.nudge_max:
            step = 1
        A.nudge[w, i] = -step if A.nudge[w, i] >= 0 else step
    _toward(
        C, w, i, T.hold_x[a] - x, A.start_y[w, i] + A.nudge[w, i] * T.nudge_step - y, T.top, 0.4
    )


@njit
def drive(S, F, G, T, A, C, w, i):
    """Robot i's command for the coming tick."""
    C.chassis[w, i, :] = 0.0
    C.intake[w, i] = C.extake[w, i] = C.shoot[w, i] = False
    C.arm[w, i] = -1
    C.aim[w, i, :] = np.nan
    if mg.state_of(G, w) == mg.AUTO:
        _auton(S, F, G, T, A, C, w, i)
    else:
        _teleop(S, F, G, T, A, C, w, i)


@ph.nb.njit(cache=True, nogil=True, error_model="numpy")
def drive_part(W, first, every, S, F, G, T, A, C, who):
    for w in range(first, S.pose.shape[0], every):
        for i in range(S.n[w]):
            if who[w, i]:
                drive(S, F, G, T, A, C, w, i)
