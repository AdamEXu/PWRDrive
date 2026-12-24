"""`arena_kernel.step_world` split into ticks, for one world whose robot 0 may change hands.

Robot 0 is driven by the learned driver (behaviour BRAIN), by a human-like driver (HUMAN) or by
nobody (PARKED). Whoever drives it, its own tracks of the others and its recent motion are kept
up to date, so that the learned driver can take over, or be asked what it would do, at any time.
Every function takes the (1,) WORLD array, not a record, so that writes reach the caller.
"""

from __future__ import annotations

import math

import numpy as np

from pwrdrive.learned_driving import arena_kernel as ak
from pwrdrive.learned_driving.arena_config import MAX_ROBOTS, Behaviour
from pwrdrive.learned_driving.config import TICK
from pwrdrive.learned_driving.contact import CONTACT, MAX_CONTACTS, TOUCH_GAP
from pwrdrive.learned_driving.geometry import clip, njit, robot_gap, route, route_table
from pwrdrive.learned_driving.human_kernel import T_DEFEND, T_DIES_AT, human_setup
from pwrdrive.learned_driving.kernel import OMEGA_SCALE, VEL_SCALE
from pwrdrive.learned_driving.shield import closing_speed

BRAIN, PARKED, HUMAN = int(Behaviour.BRAIN), int(Behaviour.PARKED), int(Behaviour.HUMAN)
DRIVER = 0
OBEY_ALL = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])


@njit
def scratch():
    return (
        np.empty(MAX_CONTACTS, CONTACT),
        np.empty((MAX_ROBOTS, 4, 2)),
        np.empty((MAX_ROBOTS, 4, 3)),
        np.empty((5, 4)),
    )


@njit
def _remember_human(w, K):
    for k in range(ak.HISTORY - 1, 0, -1):
        w.past[0, k] = w.past[0, k - 1]
    w.past[0, 0, 0], w.past[0, 0, 1] = w.vx[0] / VEL_SCALE, w.vy[0] / VEL_SCALE
    w.past[0, 0, 2] = w.w[0] / OMEGA_SCALE
    w.past[0, 0, 3] = clip(w.prev[0, 0] / w.max_speed[0], -1.0, 1.0)
    w.past[0, 0, 4] = clip(w.prev[0, 1] / w.max_speed[0], -1.0, 1.0)
    w.past[0, 0, 5] = clip(w.prev[0, 2] / K.max_omega, -1.0, 1.0)


@njit
def begin(S, F, K, action, own):
    begin_masked(S, F, K, action, own, OBEY_ALL, False)


@njit
def begin_masked(S, F, K, action, own, mask, live):
    """Commands for the decision that starts now; `action` is robot 0's when the driver has it.
    A human-like driver of robot 0 draws from its own stream `own` (1,), so that the others draw
    the same numbers whoever drives robot 0, and a rollout in which the learned driver has it
    meets the same future as the next one. A human driver's x, y and turn commands are scaled
    by `mask[:3]` and `mask[3:]` (m/s, rad/s) added: what our robot obeys of the sticks. With
    `live` a person has the sticks and `send_live` sends every tick: the human-like driver of
    robot 0 only keeps up the intentions its partners go by."""
    w = S[0]
    shared = w.rng
    for i in range(w.n):
        w.c_hit[i] = w.c_shit[i] = w.c_scrape[i] = w.c_bump[i] = 0.0
        w.c_foul[i] = w.verdict[i] = 0
        if i == 0 and w.behaviour[0] == BRAIN:
            ak.remember(w, 0, w.vx[0], w.vy[0], w.w[0])
            ax, ay = clip(action[0], -1.0, 1.0), clip(action[1], -1.0, 1.0)
            aw = clip(action[2], -1.0, 1.0)
            size = max(math.hypot(ax, ay), 1.0)
            ax, ay = ax / size, ay / size
            w.prev[0, 0], w.prev[0, 1], w.prev[0, 2] = ax, ay, aw
            cx, cy, cw = ax * w.max_speed[0], ay * w.max_speed[0], aw * K.max_omega
        else:
            if i == 0:
                _remember_human(w, K)
                shared, w.rng = w.rng, own[0]
                px, py = w.prev[0, 0], w.prev[0, 1]
            cx, cy, cw = ak.decide(w, F, K, i)
            cw = clip(cw, -K.max_omega, K.max_omega)
            if i == 0:
                own[0], w.rng = w.rng, shared
                if live:
                    w.prev[0, 0], w.prev[0, 1] = px, py
                    continue
                w.prev[0, 2] = cw
                cx, cy = cx * mask[0] + mask[3], cy * mask[1] + mask[4]
                cw = cw * mask[2] + mask[5]
        ak._send(w, K, i, cx, cy, cw)


@njit
def send_live(S, K, x, y, turn):
    """A person's command to robot 0 for this tick (m/s, rad/s)."""
    w = S[0]
    w.prev[0, 0], w.prev[0, 1], w.prev[0, 2] = x, y, turn
    ak._send(w, K, 0, x, y, turn)


@njit
def tick(S, F, K, cs, V, H, work):
    """One physics tick; robot 0's verdict, 0 while nothing happened."""
    w = S[0]
    ak.physics_tick(w, F, K, cs, V, H, work)
    if w.behaviour[0] == BRAIN and w.role[0] == DRIVER:
        ak._judge_task(w, K, 0)
    return w.verdict[0]


@njit
def finish(S, F, K, obs):
    """End of a decision: robot 0's route, sightings and observation."""
    w = S[0]
    ak._judge_camping(w, K, TICK * K.decision_ticks)
    if w.behaviour[0] == BRAIN:
        w.path[0], w.wx[0], w.wy[0] = route(F, w.table[0], w.x[0], w.y[0], w.tx[0], w.ty[0])
    ak.sense(w, K, 0, False)
    ak.write_agent(w, F, K, 0, obs)


@njit
def observe(S, F, K, obs):
    w = S[0]
    if w.behaviour[0] == BRAIN:
        w.path[0], w.wx[0], w.wy[0] = route(F, w.table[0], w.x[0], w.y[0], w.tx[0], w.ty[0])
    ak.write_agent(w, F, K, 0, obs)


@njit
def set_task(S, F, K, x, y, yaw):
    w = S[0]
    w.tx[0], w.ty[0], w.tyaw[0] = x, y, yaw
    route_table(F, x, y, w.table[0])
    w.path[0], w.wx[0], w.wy[0] = route(F, w.table[0], w.x[0], w.y[0], x, y)
    w.path0[0] = w.path[0]
    w.t0[0] = w.tick
    w.camp[0] = w.cclear[0] = 0.0
    w.cfouls[0] = 0
    w.verdict[0] = 0


@njit
def to_driver(S, K):
    """Robot 0 to the learned driver; the human's last stick (m/s) becomes its last action."""
    w = S[0]
    if w.behaviour[0] == HUMAN:
        w.prev[0, 0] = clip(w.prev[0, 0] / w.max_speed[0], -1.0, 1.0)
        w.prev[0, 1] = clip(w.prev[0, 1] / w.max_speed[0], -1.0, 1.0)
        w.prev[0, 2] = clip(w.prev[0, 2] / K.max_omega, -1.0, 1.0)
    elif w.behaviour[0] == PARKED:
        w.prev[0, :] = 0.0
    w.behaviour[0], w.role[0], w.brain[0], w.mark[0] = BRAIN, DRIVER, 0, -1


@njit
def to_human(S, F, K, level, own):
    """Robot 0 to a human-like driver of skill `level` who never defends nor breaks down, drawn
    from the stream `own`. It keeps our robot's plant and top speed."""
    w = S[0]
    if w.behaviour[0] == BRAIN:
        w.prev[0, 0] *= w.max_speed[0]
        w.prev[0, 1] *= w.max_speed[0]
        w.prev[0, 2] *= K.max_omega
    elif w.behaviour[0] == PARKED:
        w.prev[0, :] = 0.0
    top, plant = w.max_speed[0], w.plant[0].copy()
    shared, w.rng = w.rng, own[0]
    human_setup(w, F, K, 0, level, -1)
    own[0], w.rng = w.rng, shared
    w.max_speed[0] = w.speed[0] = top
    w.plant[0, :] = plant
    w.ht[0, T_DEFEND] = 0.0
    w.ht[0, T_DIES_AT] = 1e18
    w.behaviour[0], w.role[0], w.brain[0], w.mark[0] = HUMAN, DRIVER, -1, -1


@njit
def to_parked(S):
    w = S[0]
    w.behaviour[0], w.role[0], w.brain[0], w.mark[0] = PARKED, DRIVER, -1, -1


@njit
def ghost(S, F, K, tx, ty, tyaw, obs):
    """Turn a copy of the world into one where the learned driver has robot 0, bound for
    (tx, ty, tyaw) with a fresh clock."""
    w = S[0]
    to_driver(S, K)
    w.tx[0], w.ty[0], w.tyaw[0], w.t0[0] = tx, ty, tyaw, w.tick
    route_table(F, tx, ty, w.table[0])
    observe(S, F, K, obs)


@njit
def place(S, K, x, y, yaw):
    """Robot 0 stands still at (x, y, yaw), and every other robot's last look at it and its
    track of it start there, so that none acts on where it was."""
    w = S[0]
    w.x[0], w.y[0], w.yaw[0] = x, y, yaw
    w.vx[0] = w.vy[0] = w.w[0] = 0.0
    dt = TICK * K.decision_ticks
    for j in range(1, w.n):
        s = w.hseen[j, 0]
        s[0], s[1], s[5], s[6] = x, y, x, y
        s[2] = s[3] = s[7] = s[8] = 0.0
        w.sx[j, 0], w.sy[j, 0], w.svx[j, 0], w.svy[j, 0] = x, y, 0.0, 0.0
        w.sage[j, 0] = w.sdrop[j, 0] = 0.0
        ak.update_track(w, j, 0, dt, True)


@njit
def quiet(S):
    """Robot 0 sees the others without noise or dropouts, and its commands arrive on time."""
    w = S[0]
    w.pos_sigma[0] = w.vel_sigma[0] = w.drop_p[0] = 0.0
    w.jitter[0] = 0


@njit
def partner_hit(w):
    """The hardest closing speed, along the line between the centres, at which robot 0 is
    driving into a partner it touches now; 0 when there is none."""
    hardest = 0.0
    for j in range(1, w.n):
        if w.team[j] != w.team[0]:
            continue
        if robot_gap(w.x[0], w.y[0], w.yaw[0], w.half[0], w.x[j], w.y[j], w.yaw[j],
                     w.half[j]) >= TOUCH_GAP:  # fmt: skip
            continue
        rx, ry = w.x[j] - w.x[0], w.y[j] - w.y[0]
        if w.vx[0] * rx + w.vy[0] * ry <= 0.0:
            continue
        hardest = max(hardest, closing_speed(rx, ry, w.vx[0], w.vy[0], w.vx[j], w.vy[j]))
    return hardest


@njit
def run_until_decision(S, F, K, obs, xy, k, horizon, every, cs, V, H, work, hit):
    """Ticks until the next decision is due or `horizon` ticks have passed since the rollout
    began; robot 0's position goes to xy[k // every] every `every` ticks, and the hardest
    `partner_hit` so far to hit[0]. Returns k."""
    w = S[0]
    while k < horizon:
        tick(S, F, K, cs, V, H, work)
        hit[0] = max(hit[0], partner_hit(w))
        k += 1
        if k % every == 0:
            xy[k // every, 0], xy[k // every, 1] = w.x[0], w.y[0]
        if w.tick % K.decision_ticks == 0:
            finish(S, F, K, obs)
            break
    return k
