"""What `core.sim` does around the physics, once a tick in one world: clock, hubs, points, arm,
intake, the way through the robot, shooter, flights, human players, damage. The rules and the order
are those of `core/match.py`, `intake.py`, `our_intake.py`, `shooter.py`, `aiming.py`, `shooting.py`
and `sim.py`, and every number comes from the shared `Config` (`match_config.py`). The fouls are
`core/fouls.py` itself."""

from __future__ import annotations

import math
from collections import namedtuple

import numpy as np

from pwrdrive.core import fouls, strikes
from pwrdrive.core.intake import REFUSED_MPS, REFUSED_TICKS
from pwrdrive.core.shooter import BY_BALL, READIED, SPREAD, STOWED

from . import match_physics as mp
from . import match_shapes as sh
from . import physics as ph
from .match_physics import BALL_R, FIELD, FLYING, HELD, IN_HUB, WAITING

njit = ph.njit
TICK = ph.DT * ph.SUBSTEPS
LID_REACH = 0.05  # `core.shooting.LID_REACH`
RED, BLUE = 0, 1
MOVING, STUCK_IN, STUCK_END, READY, STAGED = range(5)
PATH = 8  # balls in a robot at most
EPISODES = 6
# Columns of `Game.episodes`, after the six of the damage and 6, the ticks since the hit began.
STRUCK, COUNTED = 7, 8  # the robot struck, or -1; for whoever counts hits to set, 0 at the start
BEFORE, AUTO, TELEOP, OVER = range(4)
AUTO_S, GRACE_S, MATCH_S = 20.0, 3.0, 160.0
NEVER = -(1 << 30)  # the tick at which a ball was launched that no robot has
SHIFTS = (30.0, 55.0, 80.0, 105.0, 130.0)  # s, starts of the four shifts and of the endgame

Game = namedtuple(
    "Game",
    # the match, by world; clock: ticks the robots have been enabled, -1 before the match
    "tick began running paused clock leader fuel_auto fuel_teleop fouls chute chute_n chute_wait "
    "trigger cold "
    # robots
    "alliance human auto_idle stores ours fouled wrist wrist_v wrist_sp wrist_cmd wrist_dead "
    "path path_n path_s path_ds path_state path_off shover eject_wait dry left ran stopped "
    "rpm rpm_set feeding turret turret_to turret_v azimuth fire_wait flywheel inrush damage "
    "episodes "
    # balls
    "dwell dwell_by barred barred_by p0 v0 launched arrives returns shot_by counts at_hub "
    "strikes hub "
    # robots, as `core.intake` and `core.shooting` have them; perr: `believed`
    "rate scatter refuse perr readied gauged gauge",
)
Command = namedtuple("Command", "chassis intake extake shoot arm aim gated")
Path = namedtuple("Path", "points way cum length")
Intake = namedtuple(
    "Intake",
    "path pitch limit_store limit_flow feed grab half dwell rate v_good v_falloff rate_min slow_v "
    "slow_extra angle_power angle_min_v bounce_min_v bounce_keep bounce_lat bounce_lat_min "
    "bounce_pop bounce_ticks eject_ticks eject_speed eject_jitter eject_x x0 x1 y0 y1 jam_in "
    "jam_end jam_shove restart",
)
Ours = namedtuple(
    "Ours",
    "lane half_width throat_x throat_half grip_speed lane_speed turret_feed shift_speed jam "
    "jam_abreast jam_end jam_clear roller_r surface",
)
Arm = namedtuple(
    "Arm",
    "u_bottom u_mid u_top u_ceiling u_trench_safe tolerance deadband k_up k_down w_up0 w_up1 "
    "w_down_cap a_down0 a_down1 a_up a_brake tau deadtime current_limit_a hold_i_bottom_a "
    "hold_i_mid_a hold_i_top_a turn centre shift",
)
Shooter = namedtuple(
    "Shooter",
    "rpm_per_m rpm_intercept min_rpm max_rpm base_rpm ramp tau coast follower band track_tau "
    "aim_tolerance park wait handoff processing eject_foul exit_speed exit_jitter exit_lateral cos "
    "sin tan firm past lowest",
)
Launch = namedtuple("Launch", "offset muzzle_r max_rate max_accel loss check_once softest")
Field = namedtuple(
    "Field",
    "length width hub open_z open_r flat parts exits exit_way zone solid outpost chute_at chute_way "
    "chute_of chute_r chute_ticks middle margin bumper",
)
Power = namedtuple(
    "Power",
    "roller inrush inrush_s index setpoint ramp tau decay loss limit climber standing scale",
)
Damage = namedtuple("Damage", "v_free v_ref j_ref strikes strike_j mass")
Rules = namedtuple(
    "Rules", "intake ours arm shooter launch field power damage strict old pause fouls"
)


# --- the clock --------------------------------------------------------------------------


@njit
def state_of(G, w):
    if G.clock[w] < 0:
        return BEFORE
    t = G.clock[w] * TICK
    return AUTO if t < AUTO_S or G.paused[w] else TELEOP if t < MATCH_S else OVER


@njit
def shift_of(t):
    """0 to 3 in a shift, -1 elsewhere."""
    for k in range(4):
        if SHIFTS[k] <= t < SHIFTS[k + 1]:
            return k
    return -1


@njit
def dark_hub(G, w, t):
    """The alliance whose hub is off, -1 for none."""
    k = shift_of(t)
    if k < 0 or G.leader[w] < 0:
        return -1
    return G.leader[w] if k % 2 == 0 else 1 - G.leader[w]


@njit
def enabled(t, pause):
    """Ticks the robots have been enabled, from those since AUTO began."""
    end = round(AUTO_S / TICK)
    return t if t < end else max(end, t - pause)


@njit
def _advance_clock(S, G, w, pause):
    if not G.running[w]:
        return
    t = G.tick[w] - G.began[w]
    if t > round(MATCH_S / TICK) + pause:
        G.running[w] = False
        return
    G.clock[w] = enabled(t, pause)
    G.paused[w] = round(AUTO_S / TICK) <= t < round(AUTO_S / TICK) + pause
    if G.leader[w] < 0 and t * TICK >= AUTO_S + GRACE_S:
        r, b = G.fuel_auto[w, RED], G.fuel_auto[w, BLUE]
        if r == b:
            G.leader[w] = RED if ph.uniform(S.seed, w) < 0.5 else BLUE
        else:
            G.leader[w] = RED if r > b else BLUE


@njit
def _arrive(G, w, alliance, ticks, pause):
    """A ball in the hub `ticks` after AUTO began."""
    in_auto = ticks * TICK <= AUTO_S + GRACE_S
    t = enabled(ticks, pause) * TICK
    if t >= MATCH_S + GRACE_S:
        return False
    if dark_hub(G, w, t) == alliance and t - SHIFTS[shift_of(t)] > GRACE_S:
        return False
    if in_auto:
        G.fuel_auto[w, alliance] += 1
    else:
        G.fuel_teleop[w, alliance] += 1
    return True


# --- balls that change hands ----------------------------------------------------------------


@njit
def _loose(F, w, b, x, y, z, vx, vy, vz):
    F.state[w, b], F.owner[w, b], F.still[w, b] = FIELD, -1, 0
    F.pos[w, b, 0], F.pos[w, b, 1], F.pos[w, b, 2] = x, y, z
    F.vel[w, b, 0], F.vel[w, b, 1], F.vel[w, b, 2] = vx, vy, vz
    F.spin[w, b, :] = 0.0


@njit
def _park(F, w, b):
    F.pos[w, b, 0], F.pos[w, b, 1] = 1.0 + 0.3 * (b % 24), -3.0 - 0.3 * (b // 24)
    F.pos[w, b, 2] = -5.0
    F.vel[w, b, :] = 0.0


@njit
def _drop(G, w, i, k):
    """Take entry k out of a robot's path."""
    n = G.path_n[w, i]
    b = G.path[w, i, k]
    for j in range(k, n - 1):
        G.path[w, i, j], G.path_s[w, i, j] = G.path[w, i, j + 1], G.path_s[w, i, j + 1]
        G.path_ds[w, i, j] = G.path_ds[w, i, j + 1]
        G.path_state[w, i, j] = G.path_state[w, i, j + 1]
        G.path_off[w, i, j] = G.path_off[w, i, j + 1]
    G.path_n[w, i] = n - 1
    if G.shover[w, i] == b:
        G.shover[w, i] = -1
    return b


@njit
def _take(F, G, w, i, b, s, state):
    k = G.path_n[w, i]
    G.path[w, i, k], G.path_s[w, i, k], G.path_ds[w, i, k] = b, s, 0.0
    G.path_state[w, i, k] = state
    G.path_off[w, i, k, :] = 0.0
    G.path_n[w, i] = k + 1
    F.state[w, b], F.owner[w, b] = HELD, i
    F.vel[w, b, :] = 0.0


@njit
def _stuck(G, w, i):
    m = 0
    for k in range(G.path_n[w, i]):
        m += G.path_state[w, i, k] in (STUCK_IN, STUCK_END)
    return m


@njit
def _limit(G, T, w, i):
    most = T.limit_store if G.stores[w, i] else T.limit_flow
    return min(most + (1 if _stuck(G, w, i) else 0), PATH)


@njit
def has_room(G, T, w, i):
    n = G.path_n[w, i]
    if n >= _limit(G, T, w, i):
        return False
    if n == 0:
        return True
    last = G.path_s[w, i, n - 1]
    return last >= T.pitch if G.ours[w, i] else last >= -1e-9


@njit
def capture(S, F, G, T, w, i, b, jam, s):
    if G.path_n[w, i]:
        s = min(s, G.path_s[w, i, G.path_n[w, i] - 1] - T.pitch)
    if not G.ours[w, i]:
        s = max(s, -T.pitch)
    stuck = ph.uniform(S.seed, w) < jam
    _take(F, G, w, i, b, s, STUCK_IN if stuck else MOVING)
    G.shover[w, i] = b


# --- the way through the robot ----------------------------------------------------------------


@njit
def point_at(P, s):
    n = P.way.shape[0]
    k = 0
    if s >= P.length:
        k = n - 1
    elif s > 0.0:
        while k < n - 1 and P.cum[k + 1] <= s:
            k += 1
    d = s - P.cum[k]
    return (P.points[k, 0] + P.way[k, 0] * d, P.points[k, 1] + P.way[k, 1] * d,
            P.points[k, 2] + P.way[k, 2] * d, k)  # fmt: skip


@njit
def nearest_s(P, x, y, z):
    best, at = 1e18, 0.0
    for k in range(P.way.shape[0]):
        a, d = P.points[k], P.way[k]
        t = (x - a[0]) * d[0] + (y - a[1]) * d[1] + (z - a[2]) * d[2]
        if k:
            t = max(t, 0.0)
        t = min(t, P.cum[k + 1] - P.cum[k])
        g = (x - a[0] - t * d[0]) ** 2 + (y - a[1] - t * d[1]) ** 2 + (z - a[2] - t * d[2]) ** 2
        if g < best:
            best, at = g, P.cum[k] + t
    return at


@njit
def _shove(S, G, T, w, i):
    """A ball pressed in behind stuck ones frees them, and may stick itself."""
    n, k = G.path_n[w, i], -1
    for j in range(n):
        if G.path[w, i, j] == G.shover[w, i]:
            k = j
    if G.shover[w, i] < 0 or k < 0:
        return
    end = -1
    for j in range(k - 1, -1, -1):
        if G.path_s[w, i, j] - G.path_s[w, i, j + 1] > T.pitch + 1e-6:
            break
        if G.path_state[w, i, j] in (STUCK_IN, STUCK_END):
            end = j
    if end < 0:
        return
    for j in range(end, k):
        if G.path_state[w, i, j] in (STUCK_IN, STUCK_END):
            G.path_state[w, i, j] = MOVING
    G.shover[w, i] = -1
    if ph.uniform(S.seed, w) < T.jam_shove:
        G.path_state[w, i, k] = STUCK_END


@njit
def _advance(S, G, T, w, i):
    limit = T.path.length
    for k in range(G.path_n[w, i]):
        st, s = G.path_state[w, i, k], G.path_s[w, i, k]
        if st in (STAGED, STUCK_IN, STUCK_END):
            G.path_ds[w, i, k] = 0.0
            limit = s - T.pitch
            continue
        new = max(s, min(s + T.feed * TICK, limit))
        G.path_s[w, i, k], G.path_ds[w, i, k] = new, new - s
        if st == MOVING and new >= T.path.length - 1e-9:
            G.path_state[w, i, k] = STUCK_END if ph.uniform(S.seed, w) < T.jam_end else READY
        limit = new - T.pitch


@njit
def _advance_lane(S, G, T, U, w, i):
    length = limit = U.lane.length
    for k in range(G.path_n[w, i]):
        st, s = G.path_state[w, i, k], G.path_s[w, i, k]
        if st in (STUCK_IN, STUCK_END) and ph.uniform(S.seed, w) < TICK / U.jam_clear:
            st = G.path_state[w, i, k] = MOVING
        v = U.turret_feed * G.rate[w, i] if s >= length - T.pitch else U.lane_speed
        fixed = st in (STAGED, STUCK_IN, STUCK_END)
        new = s if fixed else max(s, min(s + v * TICK, limit))
        G.path_s[w, i, k], G.path_ds[w, i, k] = new, new - s
        if st == MOVING and new >= length - 1e-9:
            stuck = s < length - 1e-9 and ph.uniform(S.seed, w) < U.jam_end
            G.path_state[w, i, k] = STUCK_END if stuck else READY
        limit = new - T.pitch


@njit
def _reverse_lane(S, B, F, G, T, U, w, i):
    n = G.path_n[w, i]
    if n == 0:
        return
    back = min(U.lane_speed * TICK, G.path_s[w, i, n - 1])
    for k in range(n):
        G.path_s[w, i, k] -= back
        G.path_ds[w, i, k] = -back
        G.path_state[w, i, k] = MOVING
    if G.path_s[w, i, n - 1] > 1e-9:
        return
    R = np.empty(9)
    sh.matrix(B.quat[w, i], R)
    x, y, z, _ = point_at(U.lane, 0.0)
    o = G.path_off[w, i, n - 1]
    x, y, z = sh.to_world(R, x + o[0], y + o[1], z + o[2])
    x, y, z = B.pos[w, i, 0] + x, B.pos[w, i, 1] + y, B.pos[w, i, 2] + z
    near = (0.95 * T.pitch) ** 2
    for b in range(F.state.shape[1]):
        if F.state[w, b] == FIELD:
            p = F.pos[w, b]
            if (p[0] - x) ** 2 + (p[1] - y) ** 2 + (p[2] - z) ** 2 < near:
                return
    fwd = T.eject_speed + T.eject_jitter * (2.0 * ph.uniform(S.seed, w) - 1.0)
    vx, vy, vz = sh.to_world(R, fwd, T.eject_jitter * (2.0 * ph.uniform(S.seed, w) - 1.0), 0.0)
    v = B.vel[w, i]
    b = _drop(G, w, i, n - 1)
    _loose(F, w, b, x, y, z, v[0] + vx, v[1] + vy, v[2] + vz)
    F.let_go[w, b] = True  # `OurIntake.command` has already listed what the roller can touch


@njit
def _eject(S, B, F, G, T, w, i, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    x = ph.clip(B.pos[w, i, 0] + c * T.eject_x, T.x0, T.x1)
    y = ph.clip(B.pos[w, i, 1] + s * T.eject_x, T.y0, T.y1)
    v = T.eject_speed + T.eject_jitter * (2.0 * ph.uniform(S.seed, w) - 1.0)
    u = T.eject_jitter * (2.0 * ph.uniform(S.seed, w) - 1.0)
    b = _drop(G, w, i, G.path_n[w, i] - 1)
    _loose(F, w, b, x, y, BALL_R + 0.002, c * v - s * u, s * v + c * u, 0.0)


@njit
def _our_mouth(S, B, F, G, T, U, w, i):
    """Take in what the roller has gripped at the throat, the ball nearest the middle first."""
    R = np.empty(9)
    sh.matrix(B.quat[w, i], R)
    c, a, x = B.roller_at[w, i], B.roller_axis[w, i], B.pos[w, i]
    ids, off, at = np.empty(8, np.int64), np.empty(8), np.empty((8, 3))
    n = 0
    for b in range(F.state.shape[1]):
        if F.state[w, b] != FIELD or abs(F.pos[w, b, 0] - x[0]) > 1.0:
            continue
        px, py, pz = sh.to_local(R, F.pos[w, b, 0] - x[0], F.pos[w, b, 1] - x[1],
                                 F.pos[w, b, 2] - x[2])  # fmt: skip
        if not 0.3 < px < 0.8 or px >= U.throat_x or abs(py) >= min(U.throat_half, U.half_width):
            continue
        ox, oy, oz = px - c[0], py - c[1], pz - c[2]
        t = ph.clip(ox * a[0] + oy * a[1] + oz * a[2], -U.half_width, U.half_width)
        ox, oy, oz = ox - t * a[0], oy - t * a[1], oz - t * a[2]
        if ox * ox + oy * oy + oz * oz >= (U.roller_r + BALL_R) ** 2:
            continue
        v, u = F.vel[w, b], B.vel[w, i]
        vx, vy, _ = sh.to_local(R, v[0] - u[0], v[1] - u[1], v[2] - u[2])
        if math.hypot(vx, vy) >= U.grip_speed or n == 8:
            continue
        ids[n], off[n] = b, abs(py)
        at[n, 0], at[n, 1], at[n, 2] = px, py, pz
        n += 1
    for _ in range(n):
        k = 0
        for j in range(n):
            if off[j] < off[k]:
                k = j
        off[k] += 1e9
        b = ids[k]
        if (G.barred[w, b] > 0 and G.barred_by[w, b] == i) or not has_room(G, T, w, i):
            continue
        if G.refuse[w, i] > 0.0 and ph.uniform(S.seed, w) < G.refuse[w, i]:
            G.barred[w, b], G.barred_by[w, b] = REFUSED_TICKS, i
            F.vel[w, b, 0] = B.vel[w, i, 0] + REFUSED_MPS * R[0]
            F.vel[w, b, 1] = B.vel[w, i, 1] + REFUSED_MPS * R[3]
            F.still[w, b] = 0
            continue
        s = max(nearest_s(U.lane, at[k, 0], at[k, 1], at[k, 2]), 0.0)
        capture(S, F, G, T, w, i, b, U.jam_abreast if n > 1 else U.jam, s)
        m = G.path_n[w, i] - 1
        x0, y0, z0, _ = point_at(U.lane, G.path_s[w, i, m])
        o = G.path_off[w, i, m]
        o[0], o[1], o[2] = at[k, 0] - x0, at[k, 1] - y0, at[k, 2] - z0


@njit
def _mouth(S, B, F, G, T, w, i, yaw, seen):
    """The intake every other robot has: a roll of the dice for each ball at the roller bar."""
    x, a, d = B.pos[w, i], B.arm_pos[w, i], B.arm_axis[w, i]
    c, s = math.cos(yaw), math.sin(yaw)
    vx, vy = B.vel[w, i, 0], B.vel[w, i, 1]
    into, across = vx * c + vy * s, -vx * s + vy * c
    speed = math.hypot(into, across)
    rate = T.rate
    if speed > T.v_good:
        rate /= 1.0 + ((speed - T.v_good) / T.v_falloff) ** 2
    rate = max(rate, T.rate_min)
    if speed > T.angle_min_v:
        rate *= max(0.0, into / speed) ** T.angle_power
    jam = min(0.95, T.jam_in + T.slow_extra * max(0.0, 1.0 - speed / T.slow_v))
    for b in range(F.state.shape[1]):
        if F.state[w, b] != FIELD:
            continue
        dx, dy = F.pos[w, b, 0] - x[0], F.pos[w, b, 1] - x[1]
        if abs(dx) > 1.0 or abs(dy) > 1.0:
            continue
        lx, ly, lz = c * dx + s * dy, -s * dx + c * dy, F.pos[w, b, 2] - x[2]
        ox, oy, oz = lx - a[0], ly - a[1], lz - a[2]
        t = ph.clip(ox * d[0] + oy * d[1] + oz * d[2], -T.half, T.half)
        ox, oy, oz = ox - t * d[0], oy - t * d[1], oz - t * d[2]
        if ox * ox + oy * oy + oz * oz > T.grab * T.grab:
            continue
        if G.barred[w, b] > 0 and G.barred_by[w, b] == i:
            continue
        seen[b] = True
        if G.dwell_by[w, b] == -1 or G.dwell_by[w, b] == i:
            G.dwell_by[w, b] = i
            G.dwell[w, b] += 1
        if G.dwell_by[w, b] != i or G.dwell[w, b] < T.dwell:
            continue
        if has_room(G, T, w, i) and ph.uniform(S.seed, w) < rate:
            capture(S, F, G, T, w, i, b, jam, nearest_s(T.path, lx, ly, lz))
        elif abs(into) >= T.bounce_min_v:
            fwd = abs(into) * T.bounce_keep
            mag = 2.0 * ph.uniform(S.seed, w) - 1.0
            side = math.copysign(1.0, ly if abs(ly) > 0.02 else mag)
            lat = side * (T.bounce_lat_min + T.bounce_lat * abs(mag))
            v = F.vel[w, b]
            v[0], v[1] = c * fwd - s * lat, s * fwd + c * lat
            v[2] = T.bounce_pop * (0.5 + 0.5 * ph.uniform(S.seed, w))
            F.still[w, b] = 0
            G.barred[w, b], G.barred_by[w, b] = T.bounce_ticks, i
        else:
            continue
        G.dwell[w, b], G.dwell_by[w, b] = 0, -1


@njit
def _note_stop(S, G, T, w, i, on):
    """A robot that lets its balls through and is stopped with some inside may start up clogged."""
    if not on:
        G.stopped[w, i] |= G.ran[w, i]
        G.ran[w, i] = False
        return
    n = G.path_n[w, i]
    if G.stopped[w, i] and n and ph.uniform(S.seed, w) < T.restart:
        G.path_state[w, i, 0] = STUCK_END
        G.shover[w, i] = -1
    G.stopped[w, i] = False
    G.ran[w, i] = False
    for k in range(n):
        G.ran[w, i] |= G.path_state[w, i, k] != STAGED


@njit
def _intake_tick(S, B, F, G, K, w, n, active, extake, on, seen):
    T, U = K.intake, K.ours
    for b in range(F.state.shape[1]):
        seen[b] = False
        if G.barred[w, b] > 0:
            G.barred[w, b] -= 1
        if G.barred[w, b] == 0:
            G.barred_by[w, b] = -1
    for i in range(n):
        G.left[w, i] = False
        G.dry[w, i] = G.dry[w, i] + 1 if active[i] else 0
        G.eject_wait[w, i] = max(G.eject_wait[w, i] - 1, 0)
    for i in range(n):
        if G.ours[w, i]:
            out = extake[i] and on[i]
            B.roller[w, i, 1] = -1.0 if out else (1.0 if active[i] else 0.0)
            if out:
                _reverse_lane(S, B, F, G, T, U, w, i)
            elif active[i] and B.roller[w, i, 0] >= 0.25 * U.surface:
                _our_mouth(S, B, F, G, T, U, w, i)
        elif extake[i]:
            if G.eject_wait[w, i] == 0 and G.path_n[w, i]:
                _eject(S, B, F, G, T, w, i, S.pose[w, i, 2])
                G.eject_wait[w, i] = T.eject_ticks
        elif active[i]:
            _mouth(S, B, F, G, T, w, i, S.pose[w, i, 2], seen)
    for b in range(F.state.shape[1]):
        if G.dwell_by[w, b] >= 0 and not seen[b]:
            G.dwell[w, b], G.dwell_by[w, b] = 0, -1
    for i in range(n):
        if not G.stores[w, i]:
            _note_stop(S, G, T, w, i, on[i])
        if not on[i]:
            continue
        _shove(S, G, T, w, i)
        if not G.ours[w, i]:
            _advance(S, G, T, w, i)
        elif not extake[i]:
            _advance_lane(S, G, T, U, w, i)


@njit
def carry(B, F, G, K, w, n):
    """Draw the balls inside a robot where they are on their way."""
    R = np.empty(9)
    for i in range(n):
        if G.path_n[w, i] == 0:
            continue
        sh.matrix(B.quat[w, i], R)
        ours = G.ours[w, i]
        way = K.ours.lane if ours else K.intake.path
        if not ours:
            h = math.hypot(R[0], R[3])
            c, s = R[0] / h, R[3] / h
        for k in range(G.path_n[w, i]):
            b = G.path[w, i, k]
            x, y, z, e = point_at(way, G.path_s[w, i, k])
            v = G.path_ds[w, i, k] / TICK
            u = way.way[e]
            vx, vy, vz = u[0] * v, u[1] * v, u[2] * v
            if ours:
                o = G.path_off[w, i, k]
                far = math.sqrt(o[0] * o[0] + o[1] * o[1] + o[2] * o[2])
                if far > 0.0:
                    keep = max(1.0 - K.ours.shift_speed * TICK / far, 0.0)
                    f = (keep - 1.0) / TICK
                    vx, vy, vz = vx + f * o[0], vy + f * o[1], vz + f * o[2]
                    o *= keep
                x, y, z = sh.to_world(R, x + o[0], y + o[1], z + o[2])
                vx, vy, vz = sh.to_world(R, vx, vy, vz)
            else:
                x, y = c * x - s * y, s * x + c * y
                vx, vy = c * vx - s * vy, s * vx + c * vy
            p, q = F.pos[w, b], F.vel[w, b]
            p[0], p[1], p[2] = B.pos[w, i, 0] + x, B.pos[w, i, 1] + y, B.pos[w, i, 2] + z
            q[0], q[1], q[2] = B.vel[w, i, 0] + vx, B.vel[w, i, 1] + vy, vz


# --- arm ---------------------------------------------------------------------------------


@njit
def pose_arm(B, A, D, w, i, u, roller):
    """`core.model.intake_collider_pose`, and the roller's place on it if the robot has one."""
    q = -2.0 * math.pi * u
    c, s = math.cos(q), math.sin(q)
    x, y, z = A.centre
    y, z = c * y - s * z, s * y + c * z
    for r in range(3):
        m = A.turn[r]
        B.arm_pos[w, i, r] = m[0] * x + m[1] * y + m[2] * z + A.shift[r]
        B.arm_axis[w, i, r] = m[0]
        B.roller_axis[w, i, r] = (
            roller[1, 0] * m[0]
            + (m[1] * c + m[2] * s) * roller[1, 1]
            + (m[2] * c - m[1] * s) * roller[1, 2]
        )
        B.roller_at[w, i, r] = (
            m[0] * roller[0, 0] + (m[1] * c + m[2] * s) * roller[0, 1]
            + (m[2] * c - m[1] * s) * roller[0, 2] + A.shift[r]
        )  # fmt: skip


@njit
def _move_arm(G, A, w, i, to):
    if to != G.wrist_cmd[w, i]:
        G.wrist_dead[w, i] = A.deadtime
    G.wrist_cmd[w, i] = to
    G.wrist_dead[w, i] -= TICK
    if G.wrist_dead[w, i] <= 0.0:
        G.wrist_sp[w, i] = to
    u, v = G.wrist[w, i], G.wrist_v[w, i]
    e = G.wrist_sp[w, i] - u
    cos = math.cos(2.0 * math.pi * u)
    want = min(A.k_up * e, A.w_up0 - A.w_up1 * cos) if e > 0.0 else max(A.k_down * e, -A.w_down_cap)
    dv = want - v
    if dv > 0.0:
        most = A.a_up if v >= 0.0 else A.a_brake
    else:
        most = max(A.a_down0 + A.a_down1 * cos, 0.2) if v <= 0.0 else A.a_brake
    new = v + ph.clip(dv / A.tau, -most, most) * TICK
    if abs(e) < A.deadband and abs(v) < SETTLE_W:
        new = 0.0
    u += new * TICK
    if u <= A.u_bottom:
        u, new = A.u_bottom, max(new, 0.0)
    elif u >= A.u_ceiling:
        u, new = A.u_ceiling, min(new, 0.0)
    G.wrist[w, i], G.wrist_v[w, i] = u, new


SETTLE_W = 0.02


@njit
def _arm_amps(A, u, v):
    moving = abs(v) > SETTLE_W
    if u >= A.u_top - A.tolerance and not moving:
        return A.hold_i_top_a
    if u <= A.u_bottom + A.tolerance and not moving:
        return A.hold_i_bottom_a
    if v > SETTLE_W:
        return A.current_limit_a
    turn = 2.0 * math.pi
    return ph.clip(A.hold_i_mid_a / math.cos(turn * A.u_mid) * math.cos(turn * u), 0.0,
                   A.current_limit_a)  # fmt: skip


@njit
def _amps(G, K, w, i, roller, indexing, climbing, on, shots):
    E = K.power
    G.flywheel[w, i] *= (1.0 - E.loss) ** shots
    drive = ph.clip(((E.setpoint if on else 0.0) - G.flywheel[w, i]) / E.tau, 0.0, E.ramp)
    G.flywheel[w, i] += (drive - E.decay * G.flywheel[w, i]) * TICK
    G.inrush[w, i] = max(G.inrush[w, i] - TICK, 0.0) if roller else E.inrush_s
    total = _arm_amps(K.arm, G.wrist[w, i], G.wrist_v[w, i]) + E.limit * drive / E.ramp
    if roller:
        total += E.inrush if G.inrush[w, i] > 0.0 else E.roller
    if indexing:
        total += E.index
    if climbing:
        total += E.climber
    return E.scale * total - E.standing


# --- shooter ------------------------------------------------------------------------------


@njit
def _topping_out(H, at, rise):
    return 2.0 * rise / H.tan * (at + math.sqrt(at * (at - 1.0)))


@njit
def _off(H, ahead, far, rise, up, dx, dy, vx, vy):
    """How far short a shot with the wheels set for range `far` falls, its flight time, its way."""
    across = far * math.sqrt(mp.G / (2.0 * (far * H.tan - rise)))
    climb = across * H.tan
    t = (climb + math.sqrt(max(climb * climb - 2.0 * mp.G * up, 0.0))) / mp.G
    px, py = dx - vx * t, dy - vy * t
    return math.hypot(px, py) - ahead - across * t, t, math.atan2(py, px)


@njit
def _reaching(H, ahead, past, near, far, rise, up, dx, dy, vx, vy):
    if _off(H, ahead, near, rise, up, dx, dy, vx, vy)[0] <= -past:
        return near
    if _off(H, ahead, far, rise, up, dx, dy, vx, vy)[0] >= -past:
        return far
    low = mid = near
    for _ in range(24):
        mid = 0.5 * (low + far)
        if _off(H, ahead, mid, rise, up, dx, dy, vx, vy)[0] > -past:
            low = mid
        else:
            far = mid
    return mid


@njit
def _solve(H, o, ahead, softest, open_z, x, y, z, yaw, vx, vy, tx, ty, tz):
    """`aiming._solve`: range for the wheels, field azimuth."""
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = tx - x - c * o[0] + s * o[1], ty - y - s * o[0] - c * o[1]
    rise, up = max(open_z - z - o[2], H.lowest), tz - z - o[2]
    near = _topping_out(H, softest, rise)
    far = max((H.max_rpm - H.rpm_intercept) / H.rpm_per_m, near)
    best, firm = (
        _reaching(H, ahead, 0.0, near, far, rise, up, dx, dy, vx, vy),
        _topping_out(H, H.firm, rise),
    )
    if up > 0.0 and best < firm:
        best = max(best, _reaching(H, ahead, H.past, near, firm, rise, up, dx, dy, vx, vy))
    return best, _off(H, ahead, best, rise, up, dx, dy, vx, vy)[2]


@njit
def aim_at(G, K, w, i, pose, z, vx, vy, spin, aim):
    """`aiming.shot`: the range to set the wheels for, where to send the turret, and where it has to
    point as the ball leaves, both in the robot's frame."""
    H, X, L = K.shooter, K.field, K.launch
    o, ahead, softest = L.offset[i], L.muzzle_r[i], L.softest[i]
    hub, open_z = X.hub[G.alliance[w, i]], X.open_z
    tx, ty, tz = hub[0], hub[1], open_z
    if not at_own_hub(hub, aim):
        tx, ty, tz = aim[0], aim[1], mp.BALL_R
    x, y, yaw = pose
    distance, azimuth = _solve(
        H, o, ahead, softest, open_z, x, y, z, yaw, vx, vy, tx, ty, tz
    )
    lag = H.track_tau
    soon, later = _solve(
        H, o, ahead, softest, open_z, x + vx * lag, y + vy * lag, z, yaw + spin * lag, vx, vy,
        tx, ty, tz,
    )  # fmt: skip
    swing = _around(later - azimuth - spin * lag)
    if abs(swing) > H.aim_tolerance:
        swing = 0.0
    trailing = (soon - distance) / lag * H.rpm_per_m * (H.tau - TICK)
    rise = max(open_z - z - o[2], H.lowest)
    gain = 1.0 / distance - H.tan / (2.0 * (distance * H.tan - rise))
    wheels = distance + trailing / (H.rpm_per_m * distance + H.rpm_intercept) / max(gain, 0.05)
    hardest = max((H.max_rpm - H.rpm_intercept) / H.rpm_per_m, distance)
    wheels = min(max(wheels, _topping_out(H, softest, rise)), hardest)
    return wheels, _around(azimuth - yaw + swing), _around(azimuth - yaw)


@njit
def at_own_hub(hub, aim):
    return math.isnan(aim[0]) or math.hypot(aim[0] - hub[0], aim[1] - hub[1]) < 1.0


@njit
def _around(a):
    """`math.remainder(a, tau)`."""
    return a - 2.0 * math.pi * np.rint(a / (2.0 * math.pi))


@njit
def _spin(G, H, L, w, i, d, bearing):
    armed = G.path_n[w, i] > 0 if G.readied[w, i] == BY_BALL else G.readied[w, i] == READIED
    G.feeding[w, i] &= armed
    to = H.base_rpm
    if armed:
        to = ph.clip(H.rpm_per_m * d + H.rpm_intercept, H.min_rpm, H.max_rpm)
    G.rpm_set[w, i] = to
    for k in range(2):
        r = G.rpm[w, i, k]
        G.rpm[w, i, k] = max(r + ph.clip((to - r) / H.tau, -H.coast * r, H.ramp) * TICK, 0.0)
    target = bearing if armed or not H.park else 0.0
    rate = ph.wrap(target - G.turret_to[w, i]) / TICK
    err = ph.wrap(G.turret_to[w, i] - G.turret[w, i])
    left = err - H.track_tau * rate
    end = H.track_tau * rate + left * math.exp(-TICK / H.track_tau)
    want = ph.wrap(target - end - G.turret[w, i]) / TICK
    a = L.max_accel[i]
    if a < math.inf:
        brake = a * (math.sqrt(TICK * TICK + 2.0 * abs(left) / a) - TICK)
        want = rate + ph.clip(want - rate, -brake, brake)
        want = ph.clip(want, G.turret_v[w, i] - a * TICK, G.turret_v[w, i] + a * TICK)
    want = G.turret_v[w, i] = ph.clip(want, -L.max_rate[i], L.max_rate[i])
    G.turret[w, i] = ph.wrap(G.turret[w, i] + want * TICK)
    G.turret_to[w, i] = target


@njit
def _inside(X, x, y, z):
    for k in range(X.solid.shape[0]):
        cx, cy, hx, hy, top = X.solid[k]
        if z < top + BALL_R and abs(x - cx) < hx + BALL_R and abs(y - cy) < hy + BALL_R:
            return True
    return False


@njit
def _land(F, G, K, w, b, x, y, z, vx, vy, vz):
    X = K.field
    if X.flat:
        _loose(F, w, b, x, y, z, vx, vy, vz)
        _drop_in(F, G, K, w, b)
        return
    pad = BALL_R + 0.02
    for k in range(X.solid.shape[0]):
        cx, cy, hx, hy, top = X.solid[k]
        if z > top or abs(x - cx) > hx or abs(y - cy) > hy:
            continue
        if hx - abs(x - cx) < hy - abs(y - cy):
            x = cx + math.copysign(hx + pad, x - cx)
        else:
            y = cy + math.copysign(hy + pad, y - cy)
    _loose(F, w, b, x, y, z, vx, vy, vz)


@njit
def _drop_in(F, G, K, w, b):
    """A loose ball that a bounce took into a hub's opening, whoever's hub it is."""
    H, X = K.shooter, K.field
    x, y, z = F.pos[w, b]
    if not X.open_z < z < X.open_z + BALL_R + LID_REACH:
        return
    for a in range(2):
        if strikes.in_hexagon(x - X.hub[a, 0], y - X.hub[a, 1], X.flat):
            if G.counts[w, b] and G.running[w]:
                _arrive(G, w, a, max(0, G.tick[w] - G.began[w]), K.pause)
            G.hub[w, b], G.returns[w, b] = a, G.tick[w] + H.processing
            F.state[w, b] = IN_HUB
            _park(F, w, b)


@njit
def _flights(S, F, G, K, w):
    H, X = K.shooter, K.field
    tick = G.tick[w]
    for b in range(F.state.shape[1]):
        if X.flat and F.state[w, b] == FIELD and F.pos[w, b, 2] > X.open_z:
            _drop_in(F, G, K, w, b)
        if F.state[w, b] != FLYING:
            continue
        if 0 <= G.arrives[w, b] <= tick:
            if G.counts[w, b]:
                _arrive(G, w, G.hub[w, b],
                        max(0, G.arrives[w, b] - G.began[w]), K.pause)  # fmt: skip
            G.returns[w, b] = G.arrives[w, b] + H.processing
            F.state[w, b] = IN_HUB
            _park(F, w, b)
            continue
        t = (tick - G.launched[w, b]) * TICK
        p, v = G.p0[w, b], G.v0[w, b]
        x, y, z = p[0] + v[0] * t, p[1] + v[1] * t, p[2] + v[2] * t - 0.5 * mp.G * t * t
        vz = v[2] - mp.G * t
        free = G.arrives[w, b] < 0
        if X.flat:
            struck = 0.0 <= G.strikes[w, b] <= t
            before = G.strikes[w, b]
        else:
            struck = free and _inside(X, x, y, z)
            before = max(0.0, t - TICK)
        if struck:
            t = before
            x, y, z = p[0] + v[0] * t, p[1] + v[1] * t, p[2] + v[2] * t - 0.5 * mp.G * t * t
            vz = v[2] - mp.G * t
        if struck or (free and vz < 0.0 and z <= H.handoff):
            _land(F, G, K, w, b, x, y, z, v[0], v[1], vz)
            continue
        q, u = F.pos[w, b], F.vel[w, b]
        q[0], q[1], q[2], u[0], u[1], u[2] = x, y, z, v[0], v[1], vz


@njit
def _hub_returns(S, F, G, K, J, w):
    H, X = K.shooter, K.field
    for b in range(F.state.shape[1]):
        if F.state[w, b] == IN_HUB and G.tick[w] >= G.returns[w, b]:
            a, k = G.hub[w, b], min(int(4.0 * ph.uniform(S.seed, w)), 3)
            e, d = X.exits[a, k], X.exit_way[a, k]
            v = H.exit_speed + H.exit_jitter * (2.0 * ph.uniform(S.seed, w) - 1.0)
            u = H.exit_lateral * (2.0 * ph.uniform(S.seed, w) - 1.0)
            _loose(F, w, b, e[0], e[1], e[2], d[0] * v, d[1] * v + u, 0.0)
            G.launched[w, b] = NEVER
            fouls.released(J, w, b)


@njit
def in_zone(X, alliance, x, y, yaw):
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    ax, ay = X.bumper[0] * c + X.bumper[1] * s, X.bumper[0] * s + X.bumper[1] * c
    z = X.zone[alliance]
    return x + ax >= z[0] and x - ax <= z[2] and y + ay >= z[1] and y - ay <= z[3]


@njit
def exit_speed(H, rpm, setpoint, rise):
    """`ballistics.muzzle_speed`."""
    d = max((setpoint - H.rpm_intercept) / H.rpm_per_m, 2.0 * rise / H.tan * 1.0001)
    v = math.sqrt(mp.G * d * d / (2.0 * H.cos * H.cos * (d * H.tan - rise)))
    return v * rpm / setpoint if setpoint > 0.0 else 0.0


@njit
def _fire(S, B, F, G, K, J, w, i, aim):
    """Launch the ball at the muzzle if wheels and turret are ready. True if it left."""
    H, X, L = K.shooter, K.field, K.launch
    if G.fire_wait[w, i] > 0:
        return False
    to = G.rpm_set[w, i]
    ready = max(abs(to - G.rpm[w, i, 0]), abs(to - G.rpm[w, i, 1])) <= H.band
    if not ready and not (L.check_once[i] and G.feeding[w, i]):
        return False
    if (abs(ph.wrap(G.turret_to[w, i] - G.turret[w, i])) > H.aim_tolerance
            or abs(ph.wrap(G.turret[w, i] - G.azimuth[w, i])) > H.aim_tolerance):  # fmt: skip
        return False
    G.fire_wait[w, i] = H.wait
    x, y, yaw = S.pose[w, i]
    c, s = math.cos(yaw), math.sin(yaw)
    az = yaw + G.turret[w, i]
    o = L.offset[i]
    px = x + c * o[0] - s * o[1] + L.muzzle_r[i] * math.cos(az)
    py = y + s * o[0] + c * o[1] + L.muzzle_r[i] * math.sin(az)
    pz = B.pos[w, i, 2] + o[2]
    a = G.alliance[w, i]
    hub = X.hub[a]
    v = exit_speed(H, 0.5 * (G.rpm[w, i, 0] + G.rpm[w, i, 1]), to, X.open_z - pz)
    if G.scatter[w, i] > 0.0:
        far = G.scatter[w, i] * math.sqrt(-2.0 * math.log(1.0 - ph.uniform(S.seed, w)))
        way = 2.0 * math.pi * ph.uniform(S.seed, w)
        az += SPREAD[0] * far * math.cos(way)
        v *= 1.0 + SPREAD[1] * far * math.sin(way)
    vx, vy = v * H.cos * math.cos(az) + B.vel[w, i, 0], v * H.cos * math.sin(az) + B.vel[w, i, 1]
    vz = v * H.sin
    G.rpm[w, i, 0] *= 1.0 - L.loss[i]
    G.rpm[w, i, 1] *= 1.0 - L.loss[i] * H.follower
    G.feeding[w, i] = True
    b = _drop(G, w, i, 0)
    G.arrives[w, b] = -1
    t = -1.0
    disc = vz * vz - 2.0 * mp.G * (X.open_z - pz)
    if disc >= 0.0:
        t = (vz + math.sqrt(disc)) / mp.G
    if t > 0.0:
        dx, dy = px + vx * t - hub[0], py + vy * t - hub[1]
        falls_in = strikes.in_hexagon(dx, dy, X.flat) if X.flat else math.hypot(dx, dy) <= X.open_r
        if falls_in:
            G.arrives[w, b] = G.tick[w] + max(1, int(np.rint(t / TICK)))
    if X.flat:
        s = G.strikes[w, b] = strikes.arc_strike(
            X.parts, px, py, pz, vx, vy, vz, BALL_R, a if G.arrives[w, b] >= 0 else -1, TICK,
            H.handoff,
        )  # fmt: skip
        if 0.0 <= s < t:
            G.arrives[w, b] = -1
    home = in_zone(X, a, x, y, yaw)
    G.p0[w, b, 0], G.p0[w, b, 1], G.p0[w, b, 2] = px, py, pz
    G.v0[w, b, 0], G.v0[w, b, 1], G.v0[w, b, 2] = vx, vy, vz
    G.launched[w, b], G.shot_by[w, b], G.hub[w, b] = G.tick[w], i, a
    G.counts[w, b] = G.running[w] and home
    G.at_hub[w, b] = at_own_hub(hub, aim)
    F.state[w, b], F.owner[w, b] = FLYING, i
    G.left[w, i] = True
    G.dry[w, i] = 0
    if G.running[w] and not K.old:
        fouls.launched(J, K.fouls, w, i, a, home, G.arrives[w, b] >= 0)
    elif H.eject_foul and G.running[w] and not home:
        G.fouls[w, 1 - a] += 15
    return True


# --- before and after the physics -----------------------------------------------------------


@njit
def before(S, P, B, F, G, K, D, C, J, w, seen, cmd):
    """Everything that precedes the 5 physics steps. Writes the gated chassis command to `cmd`."""
    n = S.n[w]
    J.calls_n[w] = 0
    _advance_clock(S, G, w, K.pause)
    state = state_of(G, w)
    waiting = (G.cold[w] and not G.running[w] and G.clock[w] < 0) or G.paused[w]
    active, extake = np.zeros(n, np.bool_), np.zeros(n, np.bool_)
    shoot, on = np.zeros(n, np.bool_), np.zeros(n, np.bool_)
    aim = np.full((n, 2), np.nan)
    A = K.arm
    for i in range(n):
        off = waiting
        if G.running[w] and state == AUTO and not waiting:
            off = G.auto_idle[w, i] and (K.strict or not G.human[w, i])
        elif state == OVER:
            off = G.human[w, i]
        on[i] = not off and not (G.running[w] and state == AUTO and G.auto_idle[w, i])
        arm = -1
        cmd[i, :] = 0.0
        if not off:
            cmd[i, :] = C.chassis[w, i]
            works = K.old or G.damage[w, i] < 1.0
            active[i], extake[i] = C.intake[w, i] and works, C.extake[w, i] and works
            shoot[i] = C.shoot[w, i]
            arm = C.arm[w, i]
            aim[i] = C.aim[w, i]
        if active[i] and not G.running[w]:
            for j in range(n):
                for k in range(G.path_n[w, j]):
                    if G.path_state[w, j, k] == STAGED:
                        G.path_state[w, j, k] = MOVING
        if not waiting:
            to = (
                A.u_bottom
                if arm == 0 or (arm < 0 and active[i])
                else A.u_top
                if arm == 2
                else A.u_mid
            )
            _move_arm(G, A, w, i, to)
        pose_arm(B, A, D, w, i, G.wrist[w, i], D.roller)
    lit = active.copy()
    for i in range(n):
        down = G.wrist[w, i] <= A.u_bottom + A.tolerance
        shut = G.trigger[w] and not G.stores[w, i] and not shoot[i]
        active[i] = active[i] and down and not shut
        shoot[i] |= not G.stores[w, i]
    _intake_tick(S, B, F, G, K, w, n, active, extake, on, seen)
    for i in range(n):
        G.fire_wait[w, i] = max(G.fire_wait[w, i] - 1, 0)
        z, vx, vy, spin = B.pos[w, i, 2], B.vel[w, i, 0], B.vel[w, i, 1], B.spin[w, i, 2]
        if G.gauged[w, i]:
            z, vx, vy, spin = G.gauge[w, i]
        d, bearing, G.azimuth[w, i] = aim_at(
            G, K, w, i, S.pose[w, i] + G.perr[w, i], z, vx, vy, spin, aim[i]
        )
        if not waiting:
            _spin(G, K.shooter, K.launch, w, i, d, bearing)
    _flights(S, F, G, K, w)
    t = G.clock[w] * TICK
    last = G.running[w] and SHIFTS[4] <= t < MATCH_S
    for i in range(n):
        fired = False
        if on[i] and G.path_n[w, i] and G.path_state[w, i, 0] == READY:
            wanted = shoot[i] or not (G.trigger[w] or not math.isnan(aim[i, 0]))
            wanted &= G.readied[w, i] != STOWED
            fired = wanted and _fire(S, B, F, G, K, J, w, i, aim[i])
        moving = False
        for k in range(G.path_n[w, i]):
            moving |= G.path_state[w, i, k] == MOVING
        P.amps[w, i] = _amps(G, K, w, i, on[i] and (lit[i] or extake[i]), on[i] and moving,
                             last and on[i], on[i], 1.0 if fired else 0.0)  # fmt: skip
    _hub_returns(S, F, G, K, J, w)


@njit
def _hurt(S, B, G, K, J, w):
    """Damage to the intakes from the contacts of the tick, by the old rules of its last physics
    step."""
    X = K.damage
    n = S.n[w]
    E = G.episodes
    R = np.empty(9)
    for c in range(B.hits_n[w]):
        g, f = B.hits_i[w, c], B.hits[w, c]
        for side in range(2):
            i = g[side]
            if i < 0 or g[2 + side] != mp.ARM or (G.damage[w, i] >= 1.0 and not K.old):
                continue
            j = g[1 - side]
            key = 1 + (g[4] if j < 0 else 100 + 10 * j + g[3 - side])
            slot = -1
            for e in range(EPISODES):
                if E[w, i, e, 0] == key:
                    slot = e
                    break
                if E[w, i, e, 0] == 0.0 and slot < 0:
                    slot = e
            if slot < 0:
                continue
            q = E[w, i, slot]
            if q[0] != key:
                vx = vy = vz = 0.0
                for r, sign in ((i, 1.0), (j, -1.0)):
                    if r < 0:
                        continue
                    v, x = B.was_vel[w, r], B.was_pos[w, r]
                    s = B.was_spin[w, r, 0], B.was_spin[w, r, 1], B.was_spin[w, r, 2]
                    if not K.old:
                        sh.matrix(B.was_quat[w, r], R)
                        s = sh.to_world(R, s[0], s[1], s[2])
                    ax, ay, az = f[0] - x[0], f[1] - x[1], f[2] - x[2]
                    vx += sign * (v[0] + s[1] * az - s[2] * ay)
                    vy += sign * (v[1] + s[2] * ax - s[0] * az)
                    vz += sign * (v[2] + s[0] * ay - s[1] * ax)
                q[0], q[1] = key, abs(vx * f[3] + vy * f[4] + vz * f[5])
                q[2] = q[3] = q[6] = 0.0
                q[STRUCK], q[COUNTED] = j, 0.0
                q[5] = 1.0 if j < 0 and abs(f[5]) >= 0.5 else 0.0
            q[4] = 1.0
            if K.old:
                q[2] += f[7] / mp.DT * TICK
            elif q[5] > 0.0 or q[6] < fouls.HIT_TICKS:
                q[2] += f[7]
            if q[5] > 0.0:
                worth = min(1.0, q[2] / X.strike_j) / X.strikes
            else:
                if q[1] <= X.v_free or q[2] <= X.mass * (0.5 if j >= 0 else 1.0) * X.v_free:
                    continue
                worth = min(((q[1] - X.v_free) / (X.v_ref - X.v_free)) ** 2, 1.0)
                worth *= min(1.0, q[2] / X.j_ref)
            if worth > q[3]:
                more = worth - q[3]
                if j >= 0:
                    by_arm = int(g[3 - side] == mp.ARM)
                    J.harm[w, i, j, by_arm] += min(more, 1.0 - G.damage[w, i])
                G.damage[w, i] += more
                q[3] = worth
    for i in range(n):
        for e in range(EPISODES):
            if E[w, i, e, 4] == 0.0:
                E[w, i, e, 0] = 0.0
            E[w, i, e, 4] = 0.0
            E[w, i, e, 6] += 1.0


@njit
def _trench(S, B, G, K, Q, D, w):
    """An arm raised under a trench breaks and stops the robot where it was."""
    for i in range(S.n[w]):
        if G.wrist[w, i] <= K.arm.u_trench_safe:
            continue
        R, a, d = B.seen[w, i], B.arm_pos[w, i], B.arm_axis[w, i]
        x, y, _ = sh.to_world(R, a[0], a[1], a[2])
        x, y = x + B.seen_z[w, i, 0], y + B.seen_z[w, i, 1]
        ax, ay, _ = sh.to_world(R, d[0], d[1], d[2])
        ex, ey = abs(ax) * D.arm_half + D.arm_r, abs(ay) * D.arm_half + D.arm_r
        for o in range(Q.kind.shape[0]):
            if (Q.kind[o] == mp.CEILING and x + ex > Q.low[o, 0] and x - ex < Q.high[o, 0]
                    and y + ey > Q.low[o, 1] and y - ey < Q.high[o, 1]):  # fmt: skip
                B.pos[w, i], B.quat[w, i] = B.was_pos[w, i], B.was_quat[w, i]
                B.vel[w, i, :], B.spin[w, i, :], S.vel[w, i, :] = 0.0, 0.0, 0.0
                sh.matrix(B.quat[w, i], B.seen[w, i])
                B.seen_z[w, i] = B.pos[w, i]
                mp.plan(S, B, w, i)
                G.damage[w, i] = max(G.damage[w, i], 1.0)
                break


@njit
def _queue(F, G, X, w, end, b):
    if X.flat and G.chute_n[w, end] == 0:
        G.chute_wait[w, end] = max(G.chute_wait[w, end], X.chute_ticks)
    F.state[w, b], F.owner[w, b] = WAITING, -1
    _park(F, w, b)
    G.chute[w, end, G.chute_n[w, end]] = b
    G.chute_n[w, end] += 1


@njit
def _coast(F, D, w):
    """MuJoCo's own step carries a ball in flight one tick on from where the flight put it."""
    keep = 1.0 / (1.0 + mp.DT * D.ball_damping / D.ball_m)
    way = 0.0
    for k in range(ph.SUBSTEPS):
        way += mp.DT * keep ** (k + 1)
    for b in range(F.state.shape[1]):
        if F.state[w, b] == FLYING:
            for a in range(3):
                F.pos[w, b, a] += way * F.vel[w, b, a]
                F.vel[w, b, a] *= keep**ph.SUBSTEPS


@njit
def _watch(S, B, F, G, K, D, C, J, w, n):
    arm, upright = np.zeros(n), np.zeros(n)
    for i in range(n):
        arm[i] = B.arm_pos[w, i, 0] + D.arm_r - K.fouls.half[0]
        upright[i] = 1.0 - 2.0 * (B.quat[w, i, 1] ** 2 + B.quat[w, i, 2] ** 2)
    state = state_of(G, w)
    live = G.running[w] and not G.paused[w] and state != OVER
    fouls.tick(J, K.fouls, w, n, live, state == AUTO, G.clock[w] * TICK, G.alliance[w], S.pose[w],
               B.vel[w], C.gated[w], B.pairs[w], arm, upright, F.owner[w])  # fmt: skip
    G.fouls[w, RED], G.fouls[w, BLUE] = J.points[w, RED], J.points[w, BLUE]


@njit
def after(S, B, F, G, K, Q, D, C, J, w):
    n = S.n[w]
    _coast(F, D, w)
    X = K.field
    _hurt(S, B, G, K, J, w)
    _trench(S, B, G, K, Q, D, w)
    m = X.margin
    for b in range(F.state.shape[1]):
        if F.state[w, b] != FIELD:
            continue
        x, y, z = F.pos[w, b]
        if x < -m or x > X.length + m or y < -m or y > X.width + m or z < -m:
            _queue(F, G, X, w, 1 if x >= X.length / 2.0 else 0, b)
            if G.running[w]:
                i = G.shot_by[w, b]
                if not fouls.through_the_outpost(K.fouls, x, y, z):
                    fouls.ejected(J, K.fouls, w, i, G.alliance[w, i],
                                  (G.tick[w] - G.launched[w, b]) * TICK,
                                  G.at_hub[w, b])  # fmt: skip
                G.launched[w, b] = NEVER
    for end in range(2):
        G.chute_wait[w, end] = max(G.chute_wait[w, end] - 1, 0)
        if G.chute_n[w, end] == 0 or G.chute_wait[w, end] > 0:
            continue
        near = False
        for i in range(n):
            near |= (
                G.alliance[w, i] == X.chute_of[end]
                and math.hypot(
                    S.pose[w, i, 0] - X.outpost[end, 0], S.pose[w, i, 1] - X.outpost[end, 1]
                )
                <= X.chute_r
            )
        if not near:
            continue
        b = G.chute[w, end, 0]
        for k in range(G.chute_n[w, end] - 1):
            G.chute[w, end, k] = G.chute[w, end, k + 1]
        G.chute_n[w, end] -= 1
        G.chute_wait[w, end] = X.chute_ticks
        v = 1.0 + 0.4 * (2.0 * ph.uniform(S.seed, w) - 1.0)
        u = 0.3 * (2.0 * ph.uniform(S.seed, w) - 1.0)
        d = X.chute_way[end]
        _loose(F, w, b, X.chute_at[end, 0], X.chute_at[end, 1], X.chute_at[end, 2],
               d[0] * v - d[1] * u, d[1] * v + d[0] * u, 0.0)  # fmt: skip
    if K.fouls.on:
        _watch(S, B, F, G, K, D, C, J, w, n)
    elif K.old and G.running[w] and state_of(G, w) == AUTO:
        for i in range(n):
            if G.fouled[w, i]:
                continue
            x, yaw = S.pose[w, i, 0], S.pose[w, i, 2]
            ax = X.bumper[0] * abs(math.cos(yaw)) + X.bumper[1] * abs(math.sin(yaw))
            a = G.alliance[w, i]
            if (x - ax > X.middle) if a == BLUE else (x + ax < X.middle):
                G.fouls[w, 1 - a] += 15
                G.fouled[w, i] = True
    carry(B, F, G, K, w, n)
    G.tick[w] += 1


@ph.nb.njit(cache=True, nogil=True, error_model="numpy")
def before_part(W, first, every, S, P, B, F, G, K, D, C, J):
    for w in range(first, S.pose.shape[0], every):
        before(S, P, B, F, G, K, D, C, J, w, W.busy, C.gated[w])


@ph.nb.njit(cache=True, nogil=True, error_model="numpy")
def after_part(W, first, every, S, B, F, G, K, Q, D, C, J):
    for w in range(first, S.pose.shape[0], every):
        after(S, B, F, G, K, Q, D, C, J, w)
