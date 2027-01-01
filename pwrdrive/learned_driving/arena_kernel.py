"""The arena's simulation: up to six robots per world, every one of them with the swerve force
law, plant draw, sensor noise and command delay of the robot under test.

A world is one `WORLD` record. Slot 0 is the primary robot, whose task defines the episode.
Scripted robots read the true state when they decide; robots driven by a brain get only
`write_agent`.
"""

from __future__ import annotations

import math

import numpy as np

from pwrdrive.jit_cache import nb

from . import pose_error as pe
from . import sweeps as sw
from .arena_config import (
    ARENA_RAND,
    CMD_QUEUE,
    HELD_OUT_BEHAVIOURS,
    HUMAN_MATCH,
    MAX_ROBOTS,
    TRAINING_DEFENDERS,
    Behaviour,
    Bump,
    Lineup,
)
from .baseline import BaselineConfig, _add_octagon
from .bumper_tick import bodies, equip, world_fields
from .config import TICK, Outcome
from .contact import (
    CONTACT,
    MAX_CONTACTS,
    TOUCH_GAP,
    find_contacts,
    separate,
    solve_contacts,
    square,
)
from .field import _RP, LANE_CLEARANCE, NAV_MAX, OUR_HALF, FieldArrays
from .geometry import (
    body_cast,
    box_span,
    clip,
    in_lane,
    in_lane_box,
    in_passage,
    in_zone,
    keepout_cast,
    keepout_gap,
    leg_cost,
    line_free,
    nearest_lane,
    njit,
    out_of_gap,
    passage_box,
    push_to_free,
    robot_gap,
    route,
    route_shut,
    route_table,
    route_table_shut,
    structure_gap,
    wrap,
    zone_gap,
)
from .human_kernel import (
    DEFEND,
    H_DEFEND_S,
    H_DEFEND_SPREAD,
    M_ANGLE,
    M_MARK,
    M_MODE,
    M_UNTIL,
    N_MEMORY,
    N_SEEN,
    N_TRAITS,
    T_ANGLE,
    human_decide,
    human_setup,
    must_not_touch,
)
from .kernel import (
    OBS_SIZE,
    OMEGA_SCALE,
    RAY_REACH,
    TARGET_SCALE,
    VEL_SCALE,
    _int,
    _mix,
    _rnd,
    _uni,
    body_accel_into,
    observe,
)

HISTORY = 3
TRACK_SIZE = 19

# The first OBS_SIZE numbers are version 1's observation, so version 1's controllers run on a
# prefix. For a defender the "target" in it is where it believes its mark to be.
OBS_HINT = OBS_SIZE  # shortest route around the structures to the target: unit vector to the next
#   waypoint, its distance, route length, unit vector of the leg after it, 1 if it is the target
OBS_DETOUR = OBS_HINT + 7  # the same route bent around robots that stand still: 1 if bent,
#   unit vector to its waypoint, distance, extra length
OBS_ROLE = OBS_DETOUR + 5  # driver, defender
OBS_GOAL = OBS_ROLE + 2  # a defender told its mark's target: 1, dx, dy; a driver whose goal keeps
#   moving, to be driven through and not stopped at: 1, how far it last moved / TARGET_SCALE
OBS_TOUCH = OBS_GOAL + 3  # fading from 1 over a second: touched a structure, touched a robot
OBS_PAST = OBS_TOUCH + 2  # HISTORY earlier decisions, newest first: vx, vy, omega, action
OBS_TRACKS = OBS_PAST + 6 * HISTORY  # filtered tracks of the others, nearest first:
#   present, dx, dy, relative vx, vy, own vx, vy, seconds unseen, position sigma, time standing
#   still, two-second mean vx, vy, opponent, my mark, distance along and across the first leg of
#   the route, touching, its count toward a foul against me, mine against it
OBS_CAST = OBS_TRACKS + TRACK_SIZE * (MAX_ROBOTS - 1)  # how far the bumper outline can slide
#   before it meets a structure, / RAY_REACH: N_CASTS directions as the rays, then along the own
#   velocity, then seconds to that contact at the present speed / CAST_SECONDS
N_CASTS = 16
CAST_SECONDS = 2.0
OBS_KEEPOUT = OBS_CAST + N_CASTS + 2  # the same casts with closed bumps counted as structures
OBS_LANE = OBS_KEEPOUT + N_CASTS  # the nearest passage lane within LANE_SEE: present, offset
#   to the nearest point of its middle line / TARGET_SCALE, offset across it / LANE_ACROSS, along
#   it from the passage's middle / its half length, sin and cos of 4 * (yaw - lane direction),
#   1 if it runs along x
LANE_SIZE = 8
LANE_SEE = 3.0  # m
LANE_ACROSS = 0.5  # m
OBS_ROUTE = OBS_LANE + LANE_SIZE  # the first passage on the route ahead: 1 if there is one,
#   route m before it / TARGET_SCALE, then from the own tracks the robot in it or at its mouths
#   that holds it up longest: present, along the passage from its middle in our direction / its
#   half length, velocity that way / VEL_SCALE, seconds standing still / 2, opponent, expected
#   wait / WAIT_SCALE; then the route with that wait priced in: 1 if it goes round the passage,
#   unit vector to its waypoint, its cost / 10, going round less the open route / TARGET_SCALE
ROUTE_SIZE = 13
ARENA_OBS_SIZE = OBS_ROUTE + ROUTE_SIZE
ROUTE_LEGS = 8
LANE_PAD = 0.3  # m around a lane's box, run-outs included, in which a robot holds it
# ASSUMPTIONS for pricing a passage another robot holds: a robot standing in it stays a while
# longer the longer it has stood; one leaving it takes its time to clear the lane.
WAIT_STILL_S = 2.0
WAIT_PER_STILL = 0.5
WAIT_STILL_CAP_S = 8.0
WAIT_CAP_S = 10.0
WAIT_SCALE = 5.0
PRICE_HYSTERESIS = 0.5  # m of route cost before the priced route changes its mind

PRIV_SELF = 20
PRIV_OTHER = 24
PRIV_SIZE = PRIV_SELF + PRIV_OTHER * (MAX_ROBOTS - 1)

BRAIN, PARKED, WANDERER, CROSSER, BLOCKER = (int(b) for b in list(Behaviour)[:5])
WALL, RAMMER, PUSHER, GOALKEEPER, HIT_AND_RUN, SWEEPER, HUMAN = (
    int(b) for b in list(Behaviour)[5:]
)
_FIRST_DEFENDER = int(TRAINING_DEFENDERS[0])
_FIRST_HELD_OUT = int(HELD_OUT_BEHAVIOURS[0])
L_PARKED, L_WANDER, L_CROSSING, L_BLOCKING, L_MIXED = 1, 2, 3, 4, 5
L_DUEL, L_MATCH, L_UNSEEN = int(Lineup.DUEL), int(Lineup.MATCH), int(Lineup.UNSEEN)
L_HUMAN = HUMAN_MATCH
DRIVER, DEFENDER = 0, 1
SWEPT = int(Outcome.SWEPT)
STILL_ROBOT, TEAMMATE, OPPONENT, OWN_DEFENDER = (int(b) for b in Bump)
PLAN_MARGIN = 0.3  # m
PATH_CAP = 30.0  # m; a robot with no route reports 1e9
UNROUTED = 1e8
TRENCH_BEYOND = 1.0  # m past a lane's run-out that trench targets still reach
# The light safety filter (`shield.LIGHT`): delay plus hold before braking, margin, its growth
# per second ahead and per m/s, how much closer than now it lets a command bring the robot, in a
# passage square-on the margin to its faces and the creep, how far ahead a passage counts as
# near, and how far off square it lets the robot be in one.
FILTER_REACT_S = 0.36
FILTER_MARGIN = 0.03
FILTER_GROWTH = 0.02
FILTER_HEADWAY = 0.0
FILTER_CREEP = 0.03
FILTER_LANE_MARGIN = 0.05
FILTER_LANE_CREEP = 0.01
FILTER_LANE_LOOK_S = 1.5
FILTER_SQUARE = math.radians(5.0)
PARTNER_TOUCHED = 1e-3  # m/s; marks a touch without speed
NEW_TOUCH_S = 0.5  # apart for this long, and the next touch is a new one
GUESS_S = 1.0  # how far along its present course others take a driver to be headed

_R = {name: i for i, name in enumerate(ARENA_RAND)}
_PLANT = np.array(
    [_R[n] for n in ("drive_tau", "drive_gain", "accel_a0", "accel_droop", "steer_k",
                     "wheel_cof", "mass", "moi")]
)  # fmt: skip
R_MAX_SPEED, R_HALF, R_MASS, R_MOI = _R["max_speed"], _R["half_size"], _R["mass"], _R["moi"]
R_DELAY, R_JITTER, R_FRICTION = (
    _R["command_delay"], _R["command_jitter"], _R["bumper_friction"],
)  # fmt: skip
R_POS_SIG, R_VEL_SIG, R_DROP, R_DROP_S = (
    _R["other_pos_sigma"], _R["other_vel_sigma"], _R["dropout_start"], _R["dropout_seconds"],
)  # fmt: skip

_TORQUE = np.array(
    [_R[n] for n in ("drive_efficiency", "module_spread", "battery_v_oc", "battery_r_pack",
                     "module_angle_deg")]
)  # fmt: skip
_POSE = np.array([_R[n] for n in pe.FIELDS])

_BC = BaselineConfig()
TRACK_Q = _BC.track_accel**2
TRACK_RP, TRACK_RV = _BC.track_pos_sigma**2, _BC.track_vel_sigma**2
DETOUR_RADIUS, OTHER_RADIUS = _BC.detour_radius, _BC.other_radius
STILL_SPEED = 0.3  # m/s
VIA_PASSAGE, VIA_BUMP = 1, 2  # `via` bits: robot 0 went through a passage, onto a bump
# ASSUMPTIONS, not measured: how far a robot that cannot cross bumps gets onto one before it
# high-centres, and how long it then stays stuck before its driver rocks it free.
BUMP_STUCK_DEPTH = 0.10  # m of footprint over the bump
BUMP_STUCK_S = 3.0
HIT_FADE = math.exp(-TICK / 0.25)
LONG_AGO = 99.0
NOMINAL_A0 = _RP.accel_a0

_N = MAX_ROBOTS
WORLD = np.dtype(
    [
        ("rng", "u8"),
        ("seed", "u8"),
        ("lineup", "i8"),
        ("outcome", "i8"),  # of the primary's task; `Outcome`
        ("tick", "i8"),
        ("n", "i8"),
        ("friction", "f8"),
        *world_fields(_N),
        *pe.world_fields(_N),
        *sw.world_fields(_N),
        # bodies
        *((name, "f8", (_N,)) for name in ("x", "y", "yaw", "vx", "vy", "w")),
        ("az", "f8", (_N, 4)),
        # plant (tau, gain, a0, droop, steer_k, cof, mass, moi), sensors, transport
        ("plant", "f8", (_N, 8)),
        *((name, "f8", (_N,)) for name in ("max_speed", "half", "mass", "moi")),
        *((name, "f8", (_N,)) for name in ("pos_sigma", "vel_sigma", "drop_p")),
        ("delay", "i8", (_N,)),
        ("jitter", "i8", (_N,)),
        ("q_at", "i8", (_N, CMD_QUEUE)),
        ("q_cmd", "f8", (_N, CMD_QUEUE, 3)),
        ("q_head", "i8", (_N,)),
        # who it is
        *((name, "i8", (_N,)) for name in ("team", "role", "behaviour", "brain", "mark")),
        ("knows_goal", "i8", (_N,)),
        # task; for scripted traffic the target is its current destination
        *((name, "f8", (_N,)) for name in ("tx", "ty", "tyaw", "path", "wx", "wy", "path0")),
        ("table", "f8", (_N, NAV_MAX)),
        ("t0", "i8", (_N,)),
        ("verdict", "i8", (_N,)),
        ("prev", "f8", (_N, 3)),
        ("past", "f8", (_N, HISTORY, 6)),
        # script memory
        *((name, "f8", (_N,)) for name in ("speed", "wait", "phase", "turn")),
        ("lawful", "i8", (_N,)),
        ("yields", "i8", (_N,)),
        # human-like robots: what each is like, what it is doing, the others as it last saw them
        ("ht", "f8", (_N, N_TRAITS)),
        ("hm", "f8", (_N, N_MEMORY)),
        ("hseen", "f8", (_N, _N, N_SEEN)),
        ("ends", "i8"),  # tick at which a full match ends, 0 where there is none
        # sightings and tracks: [viewer, seen]
        *((name, "f8", (_N, _N)) for name in ("sx", "sy", "svx", "svy", "sage", "sdrop")),
        ("track", "f8", (_N, _N, 4)),
        ("cov", "f8", (_N, _N, 3)),
        ("slow", "f8", (_N, _N, 2)),
        ("still", "f8", (_N, _N)),
        # contact
        ("touch", "f8", (_N, _N)),  # seconds since
        ("blame", "f8", (_N, _N)),  # share of the approach speed at the start of this touch
        ("kind", "i8", (_N, _N)),  # `Bump` of it
        ("calm", "f8", (_N,)),  # seconds it has been standing still
        ("stouch", "f8", (_N,)),
        ("hitmax", "f8", (_N, _N)),
        ("pline", "f8", (_N, _N)),  # fastest centre-line closing of this touch, by teammates
        ("shitmax", "f8", (_N,)),
        # pins: [pinner, pinned]
        *((name, "f8", (_N, _N)) for name in ("hold", "pin", "pclear")),
        ("porigin", "f8", (_N, _N, 4)),
        ("pfouls", "i8", (_N, _N)),
        ("pins_open", "i8"),
        # defenders camping on a driver's target, by driver
        *((name, "f8", (_N,)) for name in ("camp", "cclear")),
        ("cfouls", "i8", (_N,)),
        # costs gathered during one decision
        *((name, "f8", (_N,)) for name in ("c_hit", "c_shit", "c_scrape", "c_bump")),
        ("c_foul", "i8", (_N,)),
        # episode record
        *((name, "f8", (_N,)) for name in ("ret", "travel", "peak_hit", "hit_cost")),
        *((name, "f8", (_N,)) for name in ("contact_s", "pinned_s", "structure_s")),
        *((name, "i8", (_N,)) for name in ("hard_hits", "hard_taken", "fouls", "arrivals")),
        *((name, "i8", (_N,)) for name in ("crashes", "timeouts")),
        ("bumps", "i8", (_N, len(Bump))),
        ("protected", "i8", (_N,)),  # bumps where the game's zones forbid them
        # fastest closing speed along the line between the centres of a touch with a teammate,
        # and the same of touches it brought at least half of that speed to
        ("partner_peak", "f8", (_N,)),
        ("partner_own", "f8", (_N,)),
        ("touches", "i8", (_N,)),  # touches of a structure it was not pushed into
        *((name, "f8", (_N,)) for name in ("rub_s", "idle_s")),
        # bumps and passages
        *((name, "f8", (_N,)) for name in ("x0", "y0", "stuck_s", "stuck_for")),
        *((name, "i8", (_N,)) for name in ("via", "stuck", "lane_hits", "lane_shoved")),
        # the route round a passage: the lane + 1 its table is for (0 for none) and to where
        ("shut_lane", "i8", (_N,)),
        *((name, "f8", (_N,)) for name in ("shut_tx", "shut_ty")),
        ("shut_table", "f8", (_N, NAV_MAX)),
        # the last observation's pricing: lane + 1 (0 for none), 1 if it went round, the route
        # cost it gave, the wait it priced; how far the robot is behind its best along such
        # routes, the most since it was last at its best and in the episode, seconds round
        *((name, "i8", (_N,)) for name in ("plane", "palt")),
        *((name, "f8", (_N,)) for name in ("ppath", "pwait", "back", "back_peak", "back_max")),
        ("alt_s", "f8", (_N,)),
        ("loiter", "i8", (_N,)),  # tick until which it stands where it was put
        ("loiterer", "i8"),  # the robot put in or at the primary's passage; 0 for none
    ],
    align=True,
)
EPISODE = np.dtype(
    [
        (name, WORLD.fields[name][0])
        for name in (
            "seed", "lineup", "outcome", "tick", "n", "team", "role", "behaviour", "brain",
            "max_speed", "path0", "ret", "travel", "peak_hit", "hit_cost", "contact_s",
            "pinned_s", "structure_s", "hard_hits", "hard_taken", "fouls", "arrivals",
            "crashes", "timeouts", "bumps", "protected", "rub_s", "idle_s", "x0", "y0", "tx",
            "ty", "plant", "via", "stuck", "stuck_s", "lane_hits", "lane_shoved",
            "partner_peak", "partner_own", "touches", "back_max", "alt_s", "loiterer",
            "s_on", "s_touches", *sw.STATS,
        )
    ],
    align=True,
)  # fmt: skip


@njit
def _draw(w, K, i):
    return _uni(w, K.rand[i, 0], K.rand[i, 1])


@njit
def _pick(w, cdf):
    u = _rnd(w)
    k = 0
    while k < cdf.shape[0] - 1 and u >= cdf[k]:
        k += 1
    return k


# --- reset ----------------------------------------------------------------------------


@njit
def _sample_target(w, F, K, i):
    """A reachable pose for robot `i`, clear of structures, parked robots and the others'
    targets. For the primary, `trench_targets` of them lie on a passage's lane, between its
    faces or past them, square to it."""
    if i == 0 and F.lane.shape[0] and K.trench_targets > 0.0 and _rnd(w) < K.trench_targets:
        for _ in range(200):
            k = _int(w, 0, F.lane.shape[0] - 1)
            b = F.lane[k]
            if b[2] - b[0] >= b[3] - b[1]:
                x, y = _uni(w, b[0] - TRENCH_BEYOND, b[2] + TRENCH_BEYOND), _uni(w, b[1], b[3])
                heading = 0.0
            else:
                x, y = _uni(w, b[0], b[2]), _uni(w, b[1] - TRENCH_BEYOND, b[3] + TRENCH_BEYOND)
                heading = 0.5 * math.pi
            need = LANE_CLEARANCE - 0.005 if in_lane(F, k, x, y) else K.target_clearance
            yaw = heading + 0.5 * math.pi * _int(w, 0, 3)
            if _target_ok(w, F, K, i, x, y, yaw, need):
                return True
    beside = _rnd(w) < K.near_structure_targets
    h = w.half[i]
    for attempt in range(400):
        if beside and attempt < 200:
            k = _int(w, 0, F.edges.shape[0] - 1)
            t = _rnd(w)
            off = h + K.target_clearance + 0.15 * _rnd(w)
            x = F.edges[k, 0] + t * (F.edges[k, 2] - F.edges[k, 0]) + off * F.edge_n[k, 0]
            y = F.edges[k, 1] + t * (F.edges[k, 3] - F.edges[k, 1]) + off * F.edge_n[k, 1]
            yaw = math.atan2(F.edge_n[k, 1], F.edge_n[k, 0]) + 0.5 * math.pi * _int(w, 0, 3)
        else:
            x, y = _uni(w, 0.0, F.length), _uni(w, 0.0, F.width)
            yaw = _uni(w, -math.pi, math.pi)
        if _target_ok(w, F, K, i, x, y, yaw, K.target_clearance):
            return True
    return False


@njit
def _target_ok(w, F, K, i, x, y, yaw, clearance):
    """Sets robot `i`'s target to (x, y, yaw) if it is far enough away, `clearance` from the
    structures and closed bumps, and clear of parked robots and other drivers' targets."""
    h = w.half[i]
    if (
        math.hypot(x - w.x[i], y - w.y[i]) < K.min_travel
        or keepout_gap(F, x, y, yaw, h) < clearance - 1e-9
    ):
        return False
    for j in range(w.n):
        if j == i:
            continue
        parked = w.behaviour[j] == PARKED
        if parked and robot_gap(x, y, yaw, h, w.x[j], w.y[j], w.yaw[j], w.half[j]) <= 0.30:
            return False
        driver = not parked and w.behaviour[j] == BRAIN and w.role[j] == DRIVER
        if driver and math.hypot(x - w.tx[j], y - w.ty[j]) <= 1.5:
            return False
    w.tx[i], w.ty[i], w.tyaw[i] = x, y, wrap(yaw)
    return True


@njit
def _start_task(w, F, K, i):
    found = _sample_target(w, F, K, i)
    route_table(F, w.tx[i], w.ty[i], w.table[i])
    w.path[i], w.wx[i], w.wy[i] = route(F, w.table[i], w.x[i], w.y[i], w.tx[i], w.ty[i])
    w.path0[i] = w.path[i]
    w.x0[i], w.y0[i] = w.x[i], w.y[i]
    w.t0[i] = w.tick
    w.camp[i] = w.cclear[i] = 0.0
    w.cfouls[i] = 0
    w.back[i] = w.back_peak[i] = 0.0
    w.plane[i] = w.palt[i] = 0
    return found


@njit
def _set_goal(w, F, j, x, y):
    w.tx[j], w.ty[j] = push_to_free(F, x, y, F.route_radius)
    route_table(F, w.tx[j], w.ty[j], w.table[j])


@njit
def _wander_goal(w, F, j):
    x, y = w.x[j], w.y[j]
    for _ in range(50):
        x, y = _uni(w, 0.0, F.length), _uni(w, 0.0, F.width)
        if (
            structure_gap(F, x, y, 0.0, 0.0) >= F.route_radius
            and math.hypot(x - w.tx[0], y - w.ty[0]) > 1.6
            and math.hypot(x - w.x[j], y - w.y[j]) > 1.5
        ):
            break
    _set_goal(w, F, j, x, y)


@njit
def _clear_spot(w, F, j, x, y, yaw, primary_gap):
    h = w.half[j]
    if structure_gap(F, x, y, yaw, h) < 0.02:
        return False
    if robot_gap(w.tx[0], w.ty[0], w.tyaw[0], w.half[0], x, y, yaw, h) < 0.30:
        return False
    for i in range(j):
        need = primary_gap if i == 0 else 0.10
        if robot_gap(w.x[i], w.y[i], w.yaw[i], w.half[i], x, y, yaw, h) < need:
            return False
    return True


@njit
def _plan_crossing(w, F, j, place):
    """Aim robot `j` across the primary's remaining path, timed to meet it there. With `place`
    it is also put at its starting point; returns False if that point is unusable."""
    dx, dy = w.wx[0] - w.x[0], w.wy[0] - w.y[0]
    leg = math.hypot(dx, dy)
    if leg < 2.2:
        if not place:
            _wander_goal(w, F, j)
        return not place
    f = max(_uni(w, 0.35, 0.85), 1.7 / leg)
    mx, my = w.x[0] + f * dx, w.y[0] + f * dy
    eta = max(f * leg / (0.8 * w.max_speed[0]) + 0.4 + _uni(w, -0.4, 0.4), 0.2)
    if place:
        side = 0.5 * math.pi if _rnd(w) < 0.5 else -0.5 * math.pi
        ang = math.atan2(dy, dx) + side + _uni(w, -0.7, 0.7)
        back = min(w.speed[j] * eta, 5.0)
        sx, sy = mx, my
        for _ in range(12):
            sx, sy = mx - back * math.cos(ang), my - back * math.sin(ang)
            if structure_gap(F, sx, sy, 0.0, 0.0) >= F.route_radius:
                break
            back *= 0.85
        if back < 1.2 or not _clear_spot(w, F, j, sx, sy, w.yaw[j], 0.6):
            return False
        w.x[j], w.y[j] = sx, sy
    else:
        ang = math.atan2(my - w.y[j], mx - w.x[j])
        back = math.hypot(mx - w.x[j], my - w.y[j])
    w.wait[j] = max(eta - back / w.speed[j], 0.0)
    through = _uni(w, 2.0, 4.0)
    _set_goal(w, F, j, mx + through * math.cos(ang), my + through * math.sin(ang))
    return True


@njit
def _equip(w, K, i):
    """Draw a robot's plant, sensors and transport delay."""
    for k in range(8):
        w.plant[i, k] = _draw(w, K, _PLANT[k])
    w.mass[i], w.moi[i] = w.plant[i, 6], w.plant[i, 7]
    w.max_speed[i] = _draw(w, K, R_MAX_SPEED)
    if i == 0:
        w.half[i] = _draw(w, K, R_HALF)
    else:
        w.half[i] = _uni(w, K.other_half_size[0], K.other_half_size[1])
    w.delay[i] = _int(w, int(K.rand[R_DELAY, 0]), int(K.rand[R_DELAY, 1]))
    w.jitter[i] = _int(w, int(K.rand[R_JITTER, 0]), int(K.rand[R_JITTER, 1]))
    w.pos_sigma[i] = _draw(w, K, R_POS_SIG)
    w.vel_sigma[i] = _draw(w, K, R_VEL_SIG)
    w.drop_p[i] = _draw(w, K, R_DROP)
    w.az[i] = _uni(w, -math.pi, math.pi)
    w.yaw[i] = _uni(w, -math.pi, math.pi)
    B = K.bumpers[0]
    if B.on:
        ranges, noise = np.empty((5, 2)), np.empty((3, 4))
        for k in range(5):
            ranges[k] = K.rand[_TORQUE[k]]
        kind = _pick(w, B.our_cdf if i == 0 else B.cdf)
        for k in range(12):
            noise[k // 4, k % 4] = _rnd(w)
        equip(w, B, i, kind, ranges, noise)


@njit
def _add(w, F, K, team, role, behaviour, brain):
    """Place one more robot; does nothing if no room is found."""
    j = w.n
    if j >= MAX_ROBOTS:
        return
    _equip(w, K, j)
    w.team[j], w.role[j], w.behaviour[j], w.brain[j] = team, role, behaviour, brain
    w.mark[j] = 0 if role == DEFENDER else -1
    w.lawful[j] = 1 if _rnd(w) < K.lawful else 0
    w.yields[j] = 1 if _rnd(w) < 0.5 else 0
    w.knows_goal[j] = 1 if _rnd(w) < K.defender_knows_goal else 0
    w.phase[j] = _uni(w, 0.0, 2.0 * math.pi)
    w.speed[j] = _uni(w, K.other_speed[0], K.other_speed[1])
    if behaviour == BLOCKER:
        w.speed[j] = _uni(w, K.blocker_speed[0], K.blocker_speed[1]) * w.max_speed[0]
    elif behaviour > BLOCKER:
        w.speed[j] = _uni(w, K.defender_speed[0], K.defender_speed[1]) * w.max_speed[0]
    w.turn[j] = _uni(w, -1.5, 1.5) if behaviour in (WANDERER, CROSSER) else 0.0
    if behaviour == CROSSER:
        for _ in range(30):
            if _plan_crossing(w, F, j, True):
                w.n += 1
                return
        w.behaviour[j] = behaviour = WANDERER
    on_path = behaviour == PARKED and _rnd(w) < 0.5
    gap = 0.4 if behaviour == PARKED else 0.8
    for attempt in range(200):
        if on_path and attempt < 60:
            f, spread = _uni(w, 0.2, 0.9), 0.5
        elif role == DEFENDER and attempt < 100:
            f, spread = _uni(w, 0.4, 1.0), 1.0
        else:
            f, spread = -1.0, 0.0
        if f >= 0.0:
            x = w.x[0] + f * (w.wx[0] - w.x[0]) + spread * _gauss(w)
            y = w.y[0] + f * (w.wy[0] - w.y[0]) + spread * _gauss(w)
        else:
            x, y = _uni(w, 0.0, F.length), _uni(w, 0.0, F.width)
        if behaviour != PARKED:
            x, y = push_to_free(F, x, y, F.route_radius)
        if _clear_spot(w, F, j, x, y, w.yaw[j], gap):
            w.x[j], w.y[j] = x, y
            w.n += 1
            if behaviour == WANDERER:
                _wander_goal(w, F, j)
            elif behaviour == HUMAN:
                human_setup(w, F, K, j, K.human_level, -1)
            elif behaviour == BRAIN and role == DRIVER:
                _start_task(w, F, K, j)
            return


@njit
def _gauss(w):
    u = max(_rnd(w), 1e-300)
    return math.sqrt(-2.0 * math.log(u)) * math.cos(2.0 * math.pi * _rnd(w))


@njit
def _scripted_defender(w, K):
    return _FIRST_DEFENDER + _pick(w, K.defender_cdf)


@njit
def _line_up(w, F, K):
    kind = w.lineup
    if kind in (L_PARKED, L_WANDER):
        for _ in range(_int(w, 1, MAX_ROBOTS - 1)):
            _add(w, F, K, 1, DRIVER, PARKED if kind == L_PARKED else WANDERER, -1)
    elif kind == L_CROSSING:
        for _ in range(_int(w, 1, 3)):
            _add(w, F, K, 1, DRIVER, CROSSER, -1)
    elif kind == L_BLOCKING:
        for _ in range(_int(w, 1, 2)):
            _add(w, F, K, 1, DEFENDER, BLOCKER, -1)
    elif kind == L_MIXED:
        blockers = 0
        for _ in range(MAX_ROBOTS - 1):
            b = _int(w, PARKED, BLOCKER)
            blockers += b == BLOCKER
            if b == BLOCKER and blockers > 2:
                b = WANDERER
            _add(w, F, K, 1, DEFENDER if b == BLOCKER else DRIVER, b, -1)
    elif kind == L_DUEL:
        _add(w, F, K, 1, DEFENDER, BRAIN, _pick(w, K.defender_brain_cdf))
    elif kind == L_MATCH:
        for _ in range(2):
            if _rnd(w) < 0.6:
                _add(w, F, K, 0, DRIVER, BRAIN, _pick(w, K.driver_cdf))
            else:
                _add(w, F, K, 0, DRIVER, _int(w, PARKED, WANDERER), -1)
        defenders = _int(w, 1, 2)
        for d in range(3):
            if d < defenders:
                if _rnd(w) < 0.6:
                    _add(w, F, K, 1, DEFENDER, BRAIN, _pick(w, K.defender_brain_cdf))
                else:
                    _add(w, F, K, 1, DEFENDER, _scripted_defender(w, K), -1)
                j = w.n - 1
                if w.role[j] == DEFENDER and _rnd(w) < 0.3:
                    for i in range(1, j):
                        if w.role[i] == DRIVER and w.behaviour[i] == BRAIN and w.team[i] == 0:
                            w.mark[j] = i
            elif _rnd(w) < 0.6:
                _add(w, F, K, 1, DRIVER, BRAIN, _pick(w, K.driver_cdf))
            else:
                _add(w, F, K, 1, DRIVER, WANDERER, -1)
    elif kind == L_HUMAN:
        for j in range(1, MAX_ROBOTS):
            parked = K.human_parked > 0.0 and _rnd(w) < K.human_parked
            _add(w, F, K, 0 if j < MAX_ROBOTS // 2 else 1, DRIVER, PARKED if parked else HUMAN, -1)
        if K.human_defended > 0.0 and _rnd(w) < K.human_defended:
            _send_defender(w, K)
    elif kind >= L_BLOCKING:
        for _ in range(_int(w, 1, 2)):
            b = _int(w, GOALKEEPER, SWEEPER) if kind == L_UNSEEN else _scripted_defender(w, K)
            _add(w, F, K, 1, DEFENDER, b, -1)
        for _ in range(_int(w, 0, 2)):
            _add(w, F, K, _int(w, 0, 1), DRIVER, _int(w, PARKED, CROSSER), -1)


@njit
def _send_defender(w, K):
    """Have one human-like opponent defend the primary from the start."""
    first = _int(w, 0, w.n - 1)
    for k in range(w.n):
        j = (first + k) % w.n
        if w.behaviour[j] == HUMAN and w.team[j] != w.team[0]:
            m, h = w.hm[j], K.human_habits
            m[M_MODE], m[M_MARK] = DEFEND, 0.0
            m[M_UNTIL] = h[H_DEFEND_S] * math.exp(h[H_DEFEND_SPREAD] * _gauss(w))
            m[M_ANGLE] = w.ht[j, T_ANGLE] * _uni(w, -1.0, 1.0)
            w.role[j], w.mark[j] = DEFENDER, 0
            return


@njit
def _hand_over(w, F, K, toward):
    """Start the primary under way, as when the driver hands it over: moving the way a person
    was driving it, toward its route (a share `toward` of the time) or anywhere, its wheels along
    the motion and the person's command still in flight. Never so fast toward a structure that
    it cannot stop in time."""
    if _rnd(w) < toward:
        heading = math.atan2(w.wy[0] - w.y[0], w.wx[0] - w.x[0]) + 0.6 * _gauss(w)
    else:
        heading = _uni(w, -math.pi, math.pi)
    if _rnd(w) < 0.5:
        yaw = wrap(heading + 0.3 * _gauss(w) + math.pi * _int(w, 0, 1))
        if structure_gap(F, w.x[0], w.y[0], yaw, w.half[0]) >= 0.15:
            w.yaw[0] = yaw
    ux, uy = math.cos(heading), math.sin(heading)
    speed = _uni(w, 0.3, 0.95) * w.max_speed[0]
    brake = max(w.plant[0, 2], 1.0)
    room = body_cast(F, w.x[0], w.y[0], w.yaw[0], w.half[0], ux, uy, RAY_REACH) - 0.2
    speed = min(speed, math.sqrt(2.0 * brake * max(room, 0.0)))
    if speed < 0.3:
        return
    turn = _uni(w, -1.0, 1.0) if _rnd(w) < 0.3 else 0.0
    w.vx[0], w.vy[0], w.w[0] = speed * ux, speed * uy, turn
    w.az[0] = wrap(heading - w.yaw[0])
    w.prev[0, 0], w.prev[0, 1] = w.vx[0] / w.max_speed[0], w.vy[0] / w.max_speed[0]
    w.prev[0, 2] = turn / K.max_omega
    for k in range(HISTORY):
        w.past[0, k, 0], w.past[0, k, 1] = w.vx[0] / VEL_SCALE, w.vy[0] / VEL_SCALE
        w.past[0, k, 2] = turn / OMEGA_SCALE
        for c in range(3):
            w.past[0, k, 3 + c] = w.prev[0, c]
    for h in range(CMD_QUEUE):
        w.q_cmd[0, h, 0], w.q_cmd[0, h, 1], w.q_cmd[0, h, 2] = w.vx[0], w.vy[0], turn


@njit
def _near_start(w, F, K):
    """Move the primary to within 0.5-2 m of its target, as when a trip ends at speed."""
    h = w.half[0]
    for _ in range(60):
        d, a = _uni(w, 0.5, 2.0), _uni(w, -math.pi, math.pi)
        x, y = w.tx[0] + d * math.cos(a), w.ty[0] + d * math.sin(a)
        near_yaw = _rnd(w) < 0.5
        yaw = wrap(w.tyaw[0] + _uni(w, -0.6, 0.6)) if near_yaw else _uni(w, -math.pi, math.pi)
        if keepout_gap(F, x, y, yaw, h) < 0.15:
            continue
        length, wx, wy = route(F, w.table[0], x, y, w.tx[0], w.ty[0])
        if length > 3.0:
            continue
        w.x[0], w.y[0], w.yaw[0] = x, y, yaw
        w.path[0] = w.path0[0] = length
        w.wx[0], w.wy[0] = wx, wy
        w.x0[0], w.y0[0] = x, y
        return True
    return False


@njit
def _loiter(w, F, K, k, sign):
    """Put one of the others in passage `k`, which the primary's route runs through, or at one
    of its mouths, standing there for a while or for good."""
    b = F.lane[k]
    along_x = b[2] - b[0] >= b[3] - b[1]
    lo, hi = (b[4], b[6]) if along_x else (b[5], b[7])
    mid_across = 0.5 * (b[1] + b[3]) if along_x else 0.5 * (b[0] + b[2])
    heading = 0.0 if along_x else 0.5 * math.pi
    first = _int(w, 1, w.n - 1)
    for t in range(w.n - 1):
        j = 1 + (first - 1 + t) % (w.n - 1)
        if w.role[j] == DEFENDER and w.mark[j] == 0:
            continue
        h = min(w.half[j], OUR_HALF - 0.005)
        for _ in range(30):
            if _rnd(w) < 0.5:
                along = _uni(w, lo + b[8], hi - b[8])
                across = mid_across + _uni(w, -0.5, 0.5) * 0.5 * (
                    (b[3] - b[1]) if along_x else (b[2] - b[0])
                )
                yaw = heading + 0.5 * math.pi * _int(w, 0, 3) + _uni(w, -0.03, 0.03)
            else:
                low_end = (sign > 0) == (_rnd(w) < 0.65)
                mouth, out = (lo + b[8], -1.0) if low_end else (hi - b[8], 1.0)
                along = mouth + out * _uni(w, 0.5, 1.3)
                across = mid_across + _uni(w, -0.3, 0.3)
                yaw = _uni(w, -math.pi, math.pi)
            x, y = (along, across) if along_x else (across, along)
            if structure_gap(F, x, y, yaw, h) < 0.005:
                continue
            if robot_gap(w.tx[0], w.ty[0], w.tyaw[0], w.half[0], x, y, yaw, h) < 0.3:
                continue
            clear = True
            for i in range(w.n):
                if i != j:
                    need = 0.6 if i == 0 else 0.1
                    if robot_gap(w.x[i], w.y[i], w.yaw[i], w.half[i], x, y, yaw, h) < need:
                        clear = False
            if not clear:
                continue
            w.x[j], w.y[j], w.yaw[j], w.half[j] = x, y, wrap(yaw), h
            w.vx[j] = w.vy[j] = w.w[j] = 0.0
            for q in range(CMD_QUEUE):
                w.q_cmd[j, q, 0] = w.q_cmd[j, q, 1] = w.q_cmd[j, q, 2] = 0.0
            u = _rnd(w)
            if u < 0.3:
                stay = 1e6
            elif u < 0.65:
                stay = _uni(w, 1.0, 4.0)
            else:
                stay = _uni(w, 4.0, 10.0)
            w.loiter[j] = w.tick + int(stay / TICK)
            w.loiterer = j
            return


@njit
def reset_world(w, F, K, seed, lineup):
    w.rng = _mix(np.uint64(seed) ^ np.uint64(0x2545F4914F6CDD1D))
    w.seed = np.uint64(seed)
    pick = _pick(w, K.lineup_cdf)
    w.lineup = pick if lineup < 0 else lineup
    if lineup < 0 and K.human_share > 0.0 and _rnd(w) < K.human_share:
        w.lineup = L_HUMAN
    w.touch[:] = LONG_AGO
    w.stouch[:] = LONG_AGO
    w.friction = max(_draw(w, K, R_FRICTION), 0.0)
    w.brain[:] = -1
    w.mark[:] = -1

    _equip(w, K, 0)
    w.behaviour[0], w.role[0], w.team[0] = BRAIN, DRIVER, 0
    w.brain[0] = _pick(w, K.primary_cdf)
    while True:
        w.x[0], w.y[0] = _uni(w, 0.0, F.length), _uni(w, 0.0, F.width)
        if keepout_gap(F, w.x[0], w.y[0], w.yaw[0], w.half[0]) >= 0.15 and _start_task(
            w, F, K, 0
        ):
            break
    V = K.bumpers[0].sweeps
    if (
        V[sw.SHARE] > 0.0
        and _rnd(w) < V[sw.SHARE]
        and sw.start_sweep(w, F, V, K.decision_ticks)
    ):
        if _rnd(w) < V[sw.UNDER_WAY]:
            _hand_over(w, F, K, 0.8)
    elif K.near_start > 0.0 and _rnd(w) < K.near_start and _near_start(w, F, K):
        _hand_over(w, F, K, 0.8)
    elif K.moving_start > 0.0 and _rnd(w) < K.moving_start:
        _hand_over(w, F, K, 0.5)
    w.n = 1
    if not (w.s_on and lineup < 0 and _rnd(w) < V[sw.ALONE]):
        _line_up(w, F, K)
    if w.s_on or V[sw.TRIP_CAPS] > 0.0:
        sw.set_cap(w, V)
    if K.lane_loiter > 0.0 and F.lane.shape[0] and w.n > 1:
        k, ahead, sign = route_lane(F, w.table[0], w.x[0], w.y[0], w.wx[0], w.wy[0], w.tx[0],
                                    w.ty[0])  # fmt: skip
        if k >= 0 and ahead > 1.0 and _rnd(w) < K.lane_loiter:
            _loiter(w, F, K, k, sign)
    for i in range(w.n):
        if w.behaviour[i] == BRAIN:
            sense(w, K, i, True)


# --- sensing --------------------------------------------------------------------------


@njit
def _look(w, K, i, first):
    """The estimate of its own pose robot `i` is given this decision."""
    if not K.bumpers[0].pose_error:
        return
    if not first:
        pe.look(w, i)
        return
    rand = np.empty((len(_POSE), 2))
    for k in range(len(_POSE)):
        rand[k] = K.rand[_POSE[k]]
    pe.start(w, i, rand)
    for k in range(HISTORY):
        if w.past[i, k, 0] != 0.0 or w.past[i, k, 1] != 0.0 or w.past[i, k, 2] != 0.0:
            _past_velocity(w, i, k, w.e_seen[i, 3], w.e_seen[i, 4], w.e_seen[i, 5])


@njit
def sense(w, K, i, first):
    """What robot `i` sees of the others this decision, then its filtered tracks of them.

    Sightings carry no noise of identity: FRC bumpers show the team number, so a track is never
    attached to the wrong robot. With `detected` they come from `ArenaEnv.detector` instead,
    through `detected_batch`."""
    if K.bumpers[0].detected:
        return
    dt = TICK * K.decision_ticks
    _look(w, K, i, first)
    for j in range(w.n):
        if j == i:
            continue
        seen = True
        if not first:
            if w.sdrop[i, j] <= 0.0 and _rnd(w) < w.drop_p[i]:
                w.sdrop[i, j] = _draw(w, K, R_DROP_S)
            if w.sdrop[i, j] > 0.0:
                w.sdrop[i, j] -= dt
                w.sage[i, j] += dt
                seen = False
        if seen:  # stands in for a detector, see `ArenaEnv.detector`
            w.sx[i, j] = w.x[j] + w.pos_sigma[i] * _gauss(w)
            w.sy[i, j] = w.y[j] + w.pos_sigma[i] * _gauss(w)
            w.svx[i, j] = w.vx[j] + w.vel_sigma[i] * _gauss(w)
            w.svy[i, j] = w.vy[j] + w.vel_sigma[i] * _gauss(w)
            if K.bumpers[0].pose_error:
                pe.relocate(w, i, j)
            w.sage[i, j] = 0.0
        update_track(w, i, j, dt, first)


@njit
def sense_detected(w, K, i, first, pose, velocity, valid):
    """`sense` from a detector's output for viewer `i`: (R, 3), (R, 3) and (R,)."""
    dt = TICK * K.decision_ticks
    _look(w, K, i, first)
    for j in range(w.n):
        if j == i:
            continue
        if valid[j] or first:
            w.sx[i, j], w.sy[i, j] = pose[j, 0], pose[j, 1]
            w.svx[i, j], w.svy[i, j] = velocity[j, 0], velocity[j, 1]
            if K.bumpers[0].pose_error:
                pe.relocate(w, i, j)
            w.sage[i, j] = 0.0
        else:
            w.sage[i, j] += dt
        update_track(w, i, j, dt, first)


@njit
def update_track(w, i, j, dt, first):
    """Constant-velocity Kalman filter with the baseline tracker's constants, plus two slow
    memories: how the robot has moved on average lately and how long it has stood still."""
    t, p = w.track[i, j], w.cov[i, j]
    seen = w.sage[i, j] <= 1e-9
    if first:
        t[0], t[1], t[2], t[3] = w.sx[i, j], w.sy[i, j], w.svx[i, j], w.svy[i, j]
        p[0], p[1], p[2] = TRACK_RP, 0.0, TRACK_RV
        w.slow[i, j, 0], w.slow[i, j, 1] = t[2], t[3]
        w.still[i, j] = 0.0
        return
    t[0] += t[2] * dt
    t[1] += t[3] * dt
    a = p[0] + 2.0 * dt * p[1] + dt * dt * p[2] + 0.25 * dt**4 * TRACK_Q
    b = p[1] + dt * p[2] + 0.5 * dt**3 * TRACK_Q
    c = p[2] + dt * dt * TRACK_Q
    p[0], p[1], p[2] = a, b, c
    if seen:
        rp, rv = TRACK_RP, TRACK_RV
        det = (a + rp) * (c + rv) - b * b
        k00, k01 = (a * (c + rv) - b * b) / det, b * rp / det
        k10, k11 = b * rv / det, (c * (a + rp) - b * b) / det
        ex, ey = w.sx[i, j] - t[0], w.sy[i, j] - t[1]
        eu, ev = w.svx[i, j] - t[2], w.svy[i, j] - t[3]
        t[0] += k00 * ex + k01 * eu
        t[1] += k00 * ey + k01 * ev
        t[2] += k10 * ex + k11 * eu
        t[3] += k10 * ey + k11 * ev
        p[0] = (1.0 - k00) * a - k01 * b
        p[1] = (1.0 - k00) * b - k01 * c
        p[2] = (1.0 - k11) * c - k10 * b
    else:
        # An unseen robot is more likely to have stopped than to have driven off the field.
        t[2] *= 0.95
        t[3] *= 0.95
    f = dt / 2.0
    w.slow[i, j, 0] += f * (t[2] - w.slow[i, j, 0])
    w.slow[i, j, 1] += f * (t[3] - w.slow[i, j, 1])
    speed = math.hypot(t[2], t[3])
    if speed < STILL_SPEED:
        w.still[i, j] = min(w.still[i, j] + dt, 2.0)
    elif speed > 2.0 * STILL_SPEED:
        w.still[i, j] = 0.0


@njit
def find_route(F, x, y, gx, gy):
    """(length, waypoint) to a goal that moves, building a distance table only when the goal is
    out of sight."""
    px, py = push_to_free(F, x, y, F.route_radius)
    qx, qy = push_to_free(F, gx, gy, F.route_radius)
    if line_free(F, px, py, qx, qy):
        return out_of_gap(F, x, y, leg_cost(F, x, y, gx, gy), gx, gy)
    table = np.empty(NAV_MAX)
    route_table(F, gx, gy, table)
    return route(F, table, x, y, gx, gy)


@njit
def _unit(dx, dy):
    d = math.hypot(dx, dy)
    if d < 1e-6:
        return 0.0, 0.0, 0.0
    return dx / d, dy / d, d


@njit
def route_between(F, x, y, gx, gy, ox, oy, radii):
    """(length, waypoint) of the shortest route that also stays out of a circle around each
    (ox, oy) whose radius is above zero; length 1e9 if there is none. A* over the field's routing
    nodes and eight more per circle, testing visibility only where it could shorten a path."""
    base, m0 = F.grown_n.shape[0], F.nav.shape[0]
    count = int((radii > 0.0).sum())
    grown_h = np.zeros((base + count, max(F.grown_h.shape[1], 8), 3))
    grown_n = np.full(base + count, 8)
    grown_h[:base, : F.grown_h.shape[1]] = F.grown_h
    grown_n[:base] = F.grown_n
    size = m0 + 8 * count + 1
    nodes = np.empty((size, 2))
    at, m = base, 0
    centres, keep = np.empty((count, 2)), np.empty(count)
    for j in range(radii.shape[0]):
        if radii[j] > 0.0:
            _add_octagon(grown_h, at, ox[j], oy[j], radii[j])
            centres[at - base, 0], centres[at - base, 1] = ox[j], oy[j]
            keep[at - base] = radii[j]
            at += 1
    G = FieldArrays(
        F.length, F.width, F.solid_v, F.solid_h, F.solid_n, F.bump_box,
        F.bound, F.poly_v, F.poly_h, F.poly_n, F.edges, F.edge_n,
        F.route_radius, grown_h, grown_n, F.nav, F.nav_d, F.zone_v, F.zone_h, F.zone_n, F.lane,
        F.bump_mps, F.other_mps, F.route_mps, F.route_accel, F.nav_shut, F.gap,
    )  # fmt: skip
    outer = 1.0 / math.cos(math.pi / 8)
    for i in range(size - 1):
        q = i - m0
        if q < 0:
            px, py = F.nav[i, 0], F.nav[i, 1]
        else:
            a = 0.25 * math.pi * (q % 8)
            corner = (keep[q // 8] + 0.01) * outer
            px = centres[q // 8, 0] + corner * math.cos(a)
            py = centres[q // 8, 1] + corner * math.sin(a)
        ok = True
        for c in range(count):
            if q >= 0 and c == q // 8:
                continue
            ok = ok and (px - centres[c, 0]) ** 2 + (py - centres[c, 1]) ** 2 >= keep[c] ** 2
        if ok and q >= 0:
            cx, cy = push_to_free(F, px, py, F.route_radius)
            ok = abs(cx - px) + abs(cy - py) < 1e-6
        if ok:
            nodes[m, 0], nodes[m, 1] = px, py
            m += 1
    nodes[m, 0], nodes[m, 1] = push_to_free(G, gx, gy, F.route_radius)
    goal = m
    px, py = push_to_free(G, x, y, F.route_radius)
    cost = np.full(goal + 1, 1e9)
    parent = np.full(goal + 1, -1)
    closed = np.zeros(goal + 1, np.bool_)
    fx, fy, g, here = px, py, 0.0, -1
    while True:
        for q in range(goal, -1, -1):
            if closed[q]:
                continue
            if here < 0:
                d = leg_cost(F, x, y, nodes[q, 0], nodes[q, 1])
            else:
                d = g + leg_cost(F, fx, fy, nodes[q, 0], nodes[q, 1])
            if d >= cost[q] or d >= cost[goal]:
                continue
            clear = True
            ex, ey = nodes[q, 0] - fx, nodes[q, 1] - fy
            span = max(ex * ex + ey * ey, 1e-12)
            maybe = False
            for c in range(count):
                cx, cy = centres[c, 0] - fx, centres[c, 1] - fy
                s = clip((cx * ex + cy * ey) / span, 0.0, 1.0)
                near = (cx - s * ex) ** 2 + (cy - s * ey) ** 2
                if near < 0.999 * keep[c] ** 2:
                    clear = False
                    break
                maybe = maybe or near < (keep[c] * outer) ** 2
            if clear and line_free(G if maybe else F, fx, fy, nodes[q, 0], nodes[q, 1]):
                cost[q], parent[q] = d, here
        best, at = 1e9, -1
        for q in range(goal + 1):
            if not closed[q] and cost[q] < 1e9:
                ahead = cost[q] + math.hypot(nodes[q, 0] - gx, nodes[q, 1] - gy)
                if ahead < best:
                    best, at = ahead, q
        if at < 0:
            return 1e9, gx, gy
        if at == goal:
            break
        closed[at] = True
        here, g, fx, fy = at, cost[at], nodes[at, 0], nodes[at, 1]
    wx, wy = gx, gy
    q = parent[goal]
    while q >= 0:
        # Skip a node the robot already stands on, or the direction to it is noise.
        if math.hypot(nodes[q, 0] - x, nodes[q, 1] - y) > 0.05:
            wx, wy = nodes[q, 0], nodes[q, 1]
        q = parent[q]
    return out_of_gap(F, x, y, cost[goal], wx, wy)


@njit
def _detour(w, F, i, gx, gy, length, wx, wy):
    """The route bent around robots that stand still: (bent, length, waypoint). Built from the
    robot's own tracks, like the baseline's.

    It is planned whenever such a robot is known, not only when one is in the way: a separate
    test for that disagrees with the planner at the margin and makes the hint flicker."""
    x, y = w.x[i], w.y[i]
    radii, room = np.zeros(w.n), np.zeros(w.n)
    ox, oy = np.empty(w.n), np.empty(w.n)
    any_still = False
    for j in range(w.n):
        ox[j], oy[j] = w.track[i, j, 0], w.track[i, j, 1]
        if j != i and w.still[i, j] >= 0.4:
            any_still = True
            # Neither end may start inside a circle, or the route leaves it sideways.
            near = min(math.hypot(ox[j] - x, oy[j] - y), math.hypot(ox[j] - gx, oy[j] - gy))
            room[j] = max(0.92 * near, 0.5)
    if not any_still:
        return False, length, wx, wy
    tight = w.half[i] + OTHER_RADIUS + 0.02
    for attempt in range(3):
        radius = DETOUR_RADIUS + 0.5 * attempt * (tight - DETOUR_RADIUS)
        for j in range(w.n):
            radii[j] = min(radius, room[j])
        d, ax, ay = route_between(F, x, y, gx, gy, ox, oy, radii)
        if d < 1e8:
            return abs(ax - wx) + abs(ay - wy) > 1e-6, d, ax, ay
    return False, length, wx, wy


@njit
def _foul_count(w, i, j):
    """Seconds counted toward robot `i`'s next foul against `j`, as a referee would call out."""
    if w.role[i] == DEFENDER and w.team[i] != w.team[j]:
        return max(w.pin[i, j], w.camp[j])
    return w.pin[i, j]


@njit
def write_agent(w, F, K, i, o):
    """Robot `i`'s observation. Everything in it comes from its own state, its own target, the
    field map and its own sightings."""
    defender = w.role[i] == DEFENDER
    m = w.mark[i]
    clock = i
    hidden = K.bumpers[0].sensed_only and w.brain[i] == 0
    tx, ty, tyaw = w.tx[i], w.ty[i], w.tyaw[i]
    if defender:
        tx, ty, tyaw, clock = w.track[i, m, 0], w.track[i, m, 1], w.yaw[i], m
        tx, ty = clip(tx, 0.0, F.length), clip(ty, 0.0, F.width)
    observe(
        F,
        o,
        (w.x[i], w.y[i], w.yaw[i], w.vx[i], w.vy[i], w.w[i]),
        (tx, ty, tyaw, 1.0 - (w.tick - w.t0[clock]) / K.timeout_ticks),
        (w.max_speed[i], NOMINAL_A0 if hidden else w.plant[i, 2], w.half[i]),
        w.prev[i],
        i,
        w.n,
        w.sx[i],
        w.sy[i],
        w.svx[i],
        w.svy[i],
        w.sage[i],
    )
    x, y = w.x[i], w.y[i]
    if defender:
        length, wx, wy = find_route(F, x, y, tx, ty)
        nx = ny = 0.0
    else:
        length, wx, wy = w.path[i], w.wx[i], w.wy[i]
        nx = ny = 0.0
        if wx != tx or wy != ty:
            _, ax, ay = route(F, w.table[i], wx, wy, tx, ty)
            nx, ny, _ = _unit(ax - wx, ay - wy)
    ux, uy, leg = _unit(wx - x, wy - y)
    q = OBS_HINT
    o[q], o[q + 1], o[q + 2] = ux, uy, min(leg / TARGET_SCALE, 2.0)
    o[q + 3], o[q + 4], o[q + 5] = length / 10.0, nx, ny
    o[q + 6] = 1.0 if wx == tx and wy == ty else 0.0

    bent, dlen, dx, dy = False, length, wx, wy
    if K.detour_hint and not defender:
        bent, dlen, dx, dy = _detour(w, F, i, tx, ty, length, wx, wy)
    bx, by, dleg = _unit(dx - x, dy - y)
    q = OBS_DETOUR
    o[q], o[q + 1], o[q + 2] = 1.0 if bent else 0.0, bx, by
    o[q + 3] = min(dleg / TARGET_SCALE, 2.0)
    o[q + 4] = clip((dlen - length) / TARGET_SCALE, 0.0, 2.0)

    o[OBS_ROLE], o[OBS_ROLE + 1] = 0.0 if defender else 1.0, 1.0 if defender else 0.0
    q = OBS_GOAL
    o[q : q + 3] = 0.0
    if defender and w.knows_goal[i]:
        o[q], o[q + 1] = 1.0, (w.tx[m] - x) / TARGET_SCALE
        o[q + 2] = (w.ty[m] - y) / TARGET_SCALE
    elif i == 0 and w.s_on:
        o[q], o[q + 1], o[q + 2] = 1.0, w.s_dx / TARGET_SCALE, w.s_dy / TARGET_SCALE
    last = LONG_AGO
    for j in range(w.n):
        if j != i:
            last = min(last, w.touch[i, j])
    o[OBS_TOUCH] = 0.0 if hidden else max(1.0 - w.stouch[i], 0.0)
    o[OBS_TOUCH + 1] = 0.0 if hidden else max(1.0 - last, 0.0)
    for k in range(HISTORY):
        for c in range(6):
            o[OBS_PAST + 6 * k + c] = w.past[i, k, c]

    used = 0
    for rank in range(MAX_ROBOTS - 1):
        best, at = 1e18, -1
        for j in range(w.n):
            if j != i and not used >> j & 1:
                d = (w.track[i, j, 0] - x) ** 2 + (w.track[i, j, 1] - y) ** 2
                if d < best:
                    best, at = d, j
        q = OBS_TRACKS + rank * TRACK_SIZE
        if at < 0:
            o[q : q + TRACK_SIZE] = 0.0
            continue
        used |= 1 << at
        t = w.track[i, at]
        rx, ry = t[0] - x, t[1] - y
        o[q] = 1.0
        o[q + 1], o[q + 2] = rx / TARGET_SCALE, ry / TARGET_SCALE
        o[q + 3], o[q + 4] = (t[2] - w.vx[i]) / VEL_SCALE, (t[3] - w.vy[i]) / VEL_SCALE
        o[q + 5], o[q + 6] = t[2] / VEL_SCALE, t[3] / VEL_SCALE
        o[q + 7] = w.sage[i, at]
        o[q + 8] = min(math.sqrt(max(w.cov[i, at, 0], 0.0)), 2.0)
        o[q + 9] = 0.5 * w.still[i, at]
        o[q + 10], o[q + 11] = w.slow[i, at, 0] / VEL_SCALE, w.slow[i, at, 1] / VEL_SCALE
        o[q + 12] = 1.0 if w.team[at] != w.team[i] else 0.0
        o[q + 13] = 1.0 if at == m else 0.0
        o[q + 14] = clip((rx * ux + ry * uy) / TARGET_SCALE, -1.0, 1.0)
        o[q + 15] = clip(ux * ry - uy * rx, -2.0, 2.0)
        o[q + 16] = 1.0 if w.touch[i, at] < 0.1 and not hidden else 0.0
        o[q + 17] = min(_foul_count(w, at, i) / K.pin_limit_s, 3.0)
        o[q + 18] = min(_foul_count(w, i, at) / K.pin_limit_s, 3.0)
    write_casts(F, w.x[i], w.y[i], w.yaw[i], w.half[i], w.vx[i], w.vy[i], o)
    write_route(w, F, i, o, length, wx, wy, ux, uy, defender)


@njit
def route_lane(F, table, x, y, wx, wy, gx, gy):
    """(lane, route m before it, +1 or -1 along its axis) of the first passage the route from
    (x, y) by waypoint (wx, wy) drives through; lane -1 if none."""
    ax, ay, bx, by = x, y, wx, wy
    gone = 0.0
    for _ in range(ROUTE_LEGS):
        first, at = 2.0, -1
        for k in range(F.lane.shape[0]):
            lo_x, lo_y, hi_x, hi_y = passage_box(F, k)
            t0, t1 = box_span(lo_x, lo_y, hi_x, hi_y, ax, ay, bx, by)
            if t0 < t1 and t0 < first:
                first, at = t0, k
        leg = math.hypot(bx - ax, by - ay)
        if at >= 0:
            b = F.lane[at]
            d = bx - ax if b[2] - b[0] >= b[3] - b[1] else by - ay
            return at, gone + first * leg, 1.0 if d >= 0.0 else -1.0
        gone += leg
        if bx == gx and by == gy:
            break
        _, cx, cy = route(F, table, bx, by, gx, gy)
        if abs(cx - bx) + abs(cy - by) < 1e-6:
            break
        ax, ay, bx, by = bx, by, cx, cy
    return -1, 0.0, 0.0


@njit
def _occupant(w, F, i, k, sign):
    """(seconds, robot) of the robot in or at passage `k` ahead of robot `i` that holds it up
    longest by `i`'s own tracks, crossing in direction `sign`; robot -1 if none."""
    b = F.lane[k]
    along_x = b[2] - b[0] >= b[3] - b[1]
    lo, hi = (b[4], b[6]) if along_x else (b[5], b[7])
    mid, half_len = 0.5 * (lo + hi), 0.5 * (hi - lo)
    mine = ((w.x[i] if along_x else w.y[i]) - mid) * sign
    best, at = -1.0, -1
    for j in range(w.n):
        if j == i:
            continue
        px, py = w.track[i, j, 0], w.track[i, j, 1]
        if not (b[4] - LANE_PAD <= px <= b[6] + LANE_PAD):
            continue
        if not (b[5] - LANE_PAD <= py <= b[7] + LANE_PAD):
            continue
        s = ((px if along_x else py) - mid) * sign
        if s < mine - LANE_PAD:
            continue
        vx, vy = w.track[i, j, 2], w.track[i, j, 3]
        va = (vx if along_x else vy) * sign
        if math.hypot(vx, vy) < STILL_SPEED:
            wait = WAIT_STILL_S + WAIT_PER_STILL * min(w.still[i, j], WAIT_STILL_CAP_S)
        elif va > STILL_SPEED:
            rest = max(half_len - s + LANE_PAD, 0.0)
            wait = max(rest / va - rest / w.max_speed[i], 0.0)
        elif va < -STILL_SPEED:
            wait = (s + half_len + LANE_PAD) / -va + 0.5
        else:
            wait = 1.0
        wait = min(wait, WAIT_CAP_S)
        if wait > best:
            best, at = wait, j
    return max(best, 0.0), at


@njit
def _round(w, F, i, k, x, y):
    """(cost, waypoint) of robot `i`'s route from (x, y) with lane `k` closed."""
    if w.shut_lane[i] != k + 1 or w.shut_tx[i] != w.tx[i] or w.shut_ty[i] != w.ty[i]:
        route_table_shut(F, k, w.tx[i], w.ty[i], w.shut_table[i])
        w.shut_lane[i], w.shut_tx[i], w.shut_ty[i] = k + 1, w.tx[i], w.ty[i]
    return route_shut(F, k, w.shut_table[i], x, y, w.tx[i], w.ty[i])


@njit
def write_route(w, F, i, o, length, wx, wy, ux, uy, defender):
    """`OBS_ROUTE`, and the pricing it shows in `plane`, `palt`, `ppath` and `pwait`."""
    q = OBS_ROUTE
    for c in range(ROUTE_SIZE):
        o[q + c] = 0.0
    o[q + 9], o[q + 10], o[q + 11] = ux, uy, min(length, PATH_CAP) / 10.0
    was_round, was_lane = w.palt[i], w.plane[i]
    w.ppath[i], w.plane[i], w.palt[i], w.pwait[i] = length, 0, 0, 0.0
    if F.lane.shape[0] == 0 or length >= UNROUTED or defender:
        return
    x, y = w.x[i], w.y[i]
    k, ahead, sign = route_lane(F, w.table[i], x, y, wx, wy, w.tx[i], w.ty[i])
    if k < 0:
        return
    o[q], o[q + 1] = 1.0, min(ahead / TARGET_SCALE, 2.0)
    wait, j = _occupant(w, F, i, k, sign)
    if j >= 0:
        b = F.lane[k]
        along_x = b[2] - b[0] >= b[3] - b[1]
        lo, hi = (b[4], b[6]) if along_x else (b[5], b[7])
        t = w.track[i, j]
        o[q + 2] = 1.0
        o[q + 3] = clip(((t[0] if along_x else t[1]) - 0.5 * (lo + hi)) * sign / (0.5 * (hi - lo)),
                        -3.0, 3.0)  # fmt: skip
        o[q + 4] = (t[2] if along_x else t[3]) * sign / VEL_SCALE
        o[q + 5] = min(0.5 * w.still[i, j], 3.0)
        o[q + 6] = 1.0 if w.team[j] != w.team[i] else 0.0
        o[q + 7] = wait / WAIT_SCALE
    if ahead <= 0.0:
        return
    alt, ax, ay = _round(w, F, i, k, x, y)
    o[q + 12] = 3.0 if alt >= UNROUTED else clip((alt - length) / TARGET_SCALE, 0.0, 3.0)
    priced = length + wait * F.route_mps
    keep = PRICE_HYSTERESIS if was_round and was_lane == k + 1 else -PRICE_HYSTERESIS
    w.plane[i], w.pwait[i] = k + 1, wait
    if alt < UNROUTED and alt < priced + keep:
        w.palt[i], w.ppath[i] = 1, alt
        bx, by, _ = _unit(ax - x, ay - y)
        o[q + 8], o[q + 9], o[q + 10], o[q + 11] = 1.0, bx, by, min(alt, PATH_CAP) / 10.0


@njit
def write_casts(F, x, y, yaw, half, vx, vy, o):
    for k in range(N_CASTS):
        a = 2.0 * math.pi * k / N_CASTS
        d = body_cast(F, x, y, yaw, half, math.cos(a), math.sin(a), RAY_REACH)
        o[OBS_CAST + k] = d / RAY_REACH
    speed = math.hypot(vx, vy)
    d, ahead = RAY_REACH, CAST_SECONDS
    if speed > 0.1:
        d = body_cast(F, x, y, yaw, half, vx / speed, vy / speed, RAY_REACH)
        ahead = min(d / speed, CAST_SECONDS)
    o[OBS_CAST + N_CASTS] = d / RAY_REACH
    o[OBS_CAST + N_CASTS + 1] = ahead / CAST_SECONDS
    for k in range(N_CASTS):
        a = 2.0 * math.pi * k / N_CASTS
        d = keepout_cast(F, x, y, yaw, half, math.cos(a), math.sin(a), RAY_REACH)
        o[OBS_KEEPOUT + k] = d / RAY_REACH
    write_lane(F, x, y, yaw, o)


@njit
def write_lane(F, x, y, yaw, o):
    for k in range(LANE_SIZE):
        o[OBS_LANE + k] = 0.0
    k, d = nearest_lane(F, x, y)
    if k < 0 or d > LANE_SEE:
        return
    b = F.lane[k]
    along_x = b[2] - b[0] >= b[3] - b[1]
    if along_x:
        mid = 0.5 * (b[1] + b[3])
        px, py = clip(x, b[0], b[2]), mid
        across, along = y - mid, x - 0.5 * (b[4] + b[6])
        length, heading = 0.5 * (b[6] - b[4]) - b[8], 0.0
    else:
        mid = 0.5 * (b[0] + b[2])
        px, py = mid, clip(y, b[1], b[3])
        across, along = x - mid, y - 0.5 * (b[5] + b[7])
        length, heading = 0.5 * (b[7] - b[5]) - b[8], 0.5 * math.pi
    o[OBS_LANE] = 1.0
    o[OBS_LANE + 1], o[OBS_LANE + 2] = (px - x) / TARGET_SCALE, (py - y) / TARGET_SCALE
    o[OBS_LANE + 3] = clip(across / LANE_ACROSS, -3.0, 3.0)
    o[OBS_LANE + 4] = clip(along / max(length, 0.1), -3.0, 3.0)
    o[OBS_LANE + 5] = math.sin(4.0 * (yaw - heading))
    o[OBS_LANE + 6] = math.cos(4.0 * (yaw - heading))
    o[OBS_LANE + 7] = 1.0 if along_x else 0.0


@njit
def write_privileged(w, F, K, i, o):
    """What only a critic may see: hidden plant, true states, behaviours and intentions."""
    o[:] = 0.0
    for k in range(4):
        o[k], o[4 + k] = math.cos(w.az[i, k] + w.yaw[i]), math.sin(w.az[i, k] + w.yaw[i])
    tau, gain, _, droop, steer_k, cof, mass, moi = w.plant[i]
    o[8], o[9], o[10], o[11], o[12] = tau, gain, droop, steer_k, cof
    o[13], o[14] = mass / 60.0, moi / 7.0
    o[15], o[16] = w.delay[i] / 10.0, w.jitter[i] / 3.0
    o[17], o[18] = w.pos_sigma[i] * 10.0, w.drop_p[i] * 10.0
    o[19] = w.friction
    for j in range(w.n):
        if j == i:
            continue
        q = PRIV_SELF + PRIV_OTHER * (j if j < i else j - 1)
        task = w.mark[j] if w.role[j] == DEFENDER else j
        o[q] = 1.0
        o[q + 1], o[q + 2] = (w.x[j] - w.x[i]) / TARGET_SCALE, (w.y[j] - w.y[i]) / TARGET_SCALE
        o[q + 3], o[q + 4] = (w.vx[j] - w.vx[i]) / VEL_SCALE, (w.vy[j] - w.vy[i]) / VEL_SCALE
        o[q + 5] = (w.tx[task] - w.x[i]) / TARGET_SCALE
        o[q + 6] = (w.ty[task] - w.y[i]) / TARGET_SCALE
        o[q + 7], o[q + 8] = (w.wx[j] - w.x[j]) / TARGET_SCALE, (w.wy[j] - w.y[j]) / TARGET_SCALE
        o[q + 9] = min(w.path[task], PATH_CAP) / 10.0
        o[q + 10] = 1.0 if w.team[j] != w.team[i] else 0.0
        o[q + 11] = 1.0 if w.role[j] == DEFENDER else 0.0
        o[q + 12] = 1.0 if w.mark[j] == i else 0.0
        o[q + 13] = 1.0 if w.mark[i] == j else 0.0
        o[q + 14] = 1.0 if w.behaviour[j] == BRAIN else 0.0
        # Held-out behaviours look like none of these, so a critic cannot have met them.
        for b in range(PARKED, _FIRST_HELD_OUT):
            o[q + 14 + b] = 1.0 if w.behaviour[j] == b else 0.0
        o[q + 22] = w.mass[j] / 60.0
        o[q + 23] = (
            w.max_speed[j] / VEL_SCALE if w.behaviour[j] == BRAIN else (w.speed[j] / VEL_SCALE)
        )


# --- scripts --------------------------------------------------------------------------


@njit
def _toward(w, j, gx, gy, gain):
    ux, uy, d = _unit(gx - w.x[j], gy - w.y[j])
    v = min(w.speed[j], gain * d)
    return v * ux, v * uy


@njit
def _keep_off_target(w, m, x, y, radius):
    """Move a station out of a circle around the mark's target."""
    ux, uy, d = _unit(x - w.tx[m], y - w.ty[m])
    if d >= radius:
        return x, y
    if d < 1e-6:
        ux, uy, d = _unit(w.x[m] - w.tx[m], w.y[m] - w.ty[m])
    return w.tx[m] + radius * ux, w.ty[m] + radius * uy


@njit
def _go(w, F, j, gx, gy, gain):
    """Velocity toward a station, around structures if one is in the way."""
    gx, gy = push_to_free(F, gx, gy, F.route_radius)
    length, wx, wy = find_route(F, w.x[j], w.y[j], gx, gy)
    ux, uy, _ = _unit(wx - w.x[j], wy - w.y[j])
    v = min(w.speed[j], gain * length)
    return v * ux, v * uy


@njit
def _charge(w, j, m):
    _, _, d = _unit(w.x[m] - w.x[j], w.y[m] - w.y[j])
    lead = min(d / w.speed[j], 0.8)
    return _toward(w, j, w.x[m] + lead * w.vx[m], w.y[m] + lead * w.vy[m], 1e3)


@njit
def _defend(w, F, K, j):
    m, kind = w.mark[j], w.behaviour[j]
    rx, ry, apart = _unit(w.x[j] - w.x[m], w.y[j] - w.y[m])
    if w.lawful[j] and w.pin[j, m] > 0.5 * K.pin_limit_s:
        return _go(w, F, j, w.x[m] + 3.0 * rx, w.y[m] + 3.0 * ry, 3.0)
    if w.lawful[j] and w.camp[m] > 0.5 * K.pin_limit_s:
        ux, uy, _ = _unit(w.x[j] - w.tx[m], w.y[j] - w.ty[m])
        return _go(w, F, j, w.tx[m] + 3.0 * ux, w.ty[m] + 3.0 * uy, 3.0)
    gx, gy, leg = _unit(w.wx[m] - w.x[m], w.wy[m] - w.y[m])
    if kind == BLOCKER:
        depth = 0
        for i in range(1, j):
            depth += w.behaviour[i] == BLOCKER
        ahead = min(K.blocker_lead + 1.5 * depth, 0.6 * max(leg, 1.0))
        sx, sy = _keep_off_target(w, m, w.x[m] + ahead * gx, w.y[m] + ahead * gy, 1.5)
        vx, vy = _go(w, F, j, sx, sy, 3.0)
        closing = -(vx * rx + vy * ry)
        # Its own commands arrive late, so it must give up the ground it covers meanwhile.
        late = TICK * (w.delay[j] + w.jitter[j]) + 0.15
        room = (
            apart
            - K.blocker_standoff
            - late
            * max(-(w.vx[j] * rx + w.vy[j] * ry) + max(w.vx[m] * rx + w.vy[m] * ry, 0.0), 0.0)
        )
        allowed = math.sqrt(2.0 * 3.0 * room) if room > 0.0 else 4.0 * room
        if closing > allowed:
            vx += (closing - allowed) * rx
            vy += (closing - allowed) * ry
        return vx, vy
    if kind == WALL:
        ahead = min(1.15, 0.6 * max(leg, 1.0))
        sx, sy = _keep_off_target(w, m, w.x[m] + ahead * gx, w.y[m] + ahead * gy, 1.3)
        vx, vy = _go(w, F, j, sx, sy, 3.0)
        return vx + 0.5 * w.vx[m], vy + 0.5 * w.vy[m]
    if kind == RAMMER:
        if apart > 2.0:
            return _go(w, F, j, w.x[m] + 0.4 * w.vx[m], w.y[m] + 0.4 * w.vy[m], 1e3)
        return _charge(w, j, m)
    if kind == PUSHER:
        if apart > 2.0:
            return _go(w, F, j, w.x[m] + 1.2 * gx, w.y[m] + 1.2 * gy, 4.0)
        if rx * gx + ry * gy > 0.7:
            side = apart * (gx * ry - gy * rx)
            v = min(w.speed[j], 2.0)
            return -v * gx + 3.0 * side * gy, -v * gy - 3.0 * side * gx
        ax, ay, _ = _unit(rx + 0.8 * gx + 0.2 * gy, ry + 0.8 * gy - 0.2 * gx)
        return _toward(w, j, w.x[m] + 1.35 * ax, w.y[m] + 1.35 * ay, 5.0)
    if kind == GOALKEEPER:
        ux, uy, d = _unit(w.x[m] - w.tx[m], w.y[m] - w.ty[m])
        if d < 2.5 and apart < 1.8:
            return _charge(w, j, m)
        return _go(w, F, j, w.tx[m] + 1.25 * ux, w.ty[m] + 1.25 * uy, 3.0)
    if kind == HIT_AND_RUN:
        w.wait[j] -= TICK * K.decision_ticks
        if w.phase[j] < 0.0:
            if w.wait[j] <= 0.0:
                w.phase[j], w.wait[j] = 1.0, 3.0
            return _go(w, F, j, w.x[m] + 3.5 * rx, w.y[m] + 3.5 * ry, 4.0)
        if w.touch[j, m] < 0.1 or w.wait[j] < -3.0:
            w.phase[j], w.wait[j] = -1.0, _uni(w, 0.8, 1.6)
        if apart > 2.0:
            return _go(w, F, j, w.x[m] + 0.4 * w.vx[m], w.y[m] + 0.4 * w.vy[m], 1e3)
        return _charge(w, j, m)
    w.phase[j] += 2.5 * TICK * K.decision_ticks
    ahead, side = min(2.0, 0.6 * max(leg, 1.0)), 1.4 * math.sin(w.phase[j])
    sx, sy = _keep_off_target(
        w, m, w.x[m] + ahead * gx - side * gy, w.y[m] + ahead * gy + side * gx, 1.3
    )
    return _go(w, F, j, sx, sy, 5.0)


@njit
def _decide_unaware(w, F, K, j):
    """`human_decide`, which looks up where others are headed. The goal of a robot with a brain is
    its own secret, so it gets what can be seen from outside: the course the robot is on."""
    goal = np.empty((w.n, 4))
    for i in range(w.n):
        if w.behaviour[i] == BRAIN:
            goal[i, 0], goal[i, 1], goal[i, 2], goal[i, 3] = w.tx[i], w.ty[i], w.wx[i], w.wy[i]
            w.tx[i] = w.wx[i] = clip(w.x[i] + GUESS_S * w.vx[i], 0.0, F.length)
            w.ty[i] = w.wy[i] = clip(w.y[i] + GUESS_S * w.vy[i], 0.0, F.width)
    out = human_decide(w, F, K, j, TICK * K.decision_ticks)
    for i in range(w.n):
        if w.behaviour[i] == BRAIN:
            w.tx[i], w.ty[i], w.wx[i], w.wy[i] = goal[i, 0], goal[i, 1], goal[i, 2], goal[i, 3]
    return out


@njit
def decide(w, F, K, j):
    """A scripted robot's field-relative command, m/s and rad/s."""
    kind = w.behaviour[j]
    if kind == PARKED or w.loiter[j] > w.tick:
        return 0.0, 0.0, 0.0
    if kind == HUMAN:
        return _decide_unaware(w, F, K, j)
    turn = w.turn[j]
    if kind >= BLOCKER:
        m = w.mark[j]
        vx, vy = _defend(w, F, K, j)
        face = math.atan2(w.y[m] - w.y[j], w.x[m] - w.x[j]) - w.yaw[j]
        quarter = 0.5 * math.pi
        turn = 3.0 * ((face + 0.5 * quarter) % quarter - 0.5 * quarter)
    else:
        if w.wait[j] > 0.0:
            w.wait[j] -= TICK * K.decision_ticks
            return 0.0, 0.0, turn
        length, wx, wy = route(F, w.table[j], w.x[j], w.y[j], w.tx[j], w.ty[j])
        if length < 0.35:
            if kind == CROSSER:
                _plan_crossing(w, F, j, False)
            else:
                _wander_goal(w, F, j)
                w.wait[j] = _uni(w, 0.0, 1.0)
            return 0.0, 0.0, turn
        w.path[j], w.wx[j], w.wy[j] = length, wx, wy
        ux, uy, _ = _unit(wx - w.x[j], wy - w.y[j])
        # Braking has to allow for the command delay, or the robot circles its goal for good.
        late = 3.0 * (TICK * (w.delay[j] + w.jitter[j]) + 0.1)
        brake = math.sqrt(late * late + 2.0 * 3.0 * max(length - 0.1, 0.0)) - late
        v = min(w.speed[j], brake)
        vx, vy = v * ux, v * uy
        if kind == WANDERER and w.yields[j]:
            rx, ry = w.x[0] - w.x[j], w.y[0] - w.y[j]
            if 0.0 < rx * ux + ry * uy < 1.4 + v * v / 8.0 and abs(rx * uy - ry * ux) < 1.1:
                vx = vy = 0.0
    for i in range(1, w.n):
        if i != j and i != w.mark[j]:
            rx, ry, d = _unit(w.x[j] - w.x[i], w.y[j] - w.y[i])
            if d < 1.6:
                vx += 4.0 * (1.6 - d) * rx
                vy += 4.0 * (1.6 - d) * ry
    size = math.hypot(vx, vy)
    if size > w.speed[j]:
        vx, vy = vx * w.speed[j] / size, vy * w.speed[j] / size
    return vx, vy, turn


# --- physics --------------------------------------------------------------------------


@njit
def _send(w, K, i, cx, cy, cw):
    h = (w.q_head[i] + 1) % CMD_QUEUE
    w.q_head[i] = h
    late = w.delay[i]
    if w.jitter[i] > 0:
        late += _int(w, 0, w.jitter[i])
    w.q_at[i, h] = w.tick + late
    w.q_cmd[i, h, 0], w.q_cmd[i, h, 1], w.q_cmd[i, h, 2] = cx, cy, cw


@njit
def _arrived(w, i):
    """Where in the queue the newest command is that has arrived."""
    for back in range(CMD_QUEUE):
        at = (w.q_head[i] - back) % CMD_QUEUE
        if w.q_at[i, at] <= w.tick:
            return at
    return w.q_head[i]


@njit
def _drive(w, K, i, work):
    """Wheel forces for one tick, under the newest command that has arrived."""
    h = _arrived(w, i)
    c, s = math.cos(w.yaw[i]), math.sin(w.yaw[i])
    p = w.plant[i]
    cx, cy, vx, vy = w.q_cmd[i, h, 0], w.q_cmd[i, h, 1], w.vx[i], w.vy[i]
    ax, ay, alpha = body_accel_into(
        (p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]),
        K.module_offset,
        TICK,
        c * cx + s * cy,
        -s * cx + c * cy,
        w.q_cmd[i, h, 2],
        c * vx + s * vy,
        -s * vx + c * vy,
        w.w[i],
        w.az[i],
        work,
    )
    w.vx[i] += (c * ax - s * ay) * TICK
    w.vy[i] += (s * ax + c * ay) * TICK
    w.w[i] += alpha * TICK


@njit
def _price(K, v):
    return max(v - K.r_free_speed, 0.0) ** 2


@njit
def _open_touch(w, F, K, c):
    """Who started the touch that begins with contact `c`, and at whose expense."""
    a, b = c.a, c.b
    push_a, push_b = c.push_a, c.push_b
    if push_a + push_b < 0.05:
        push_a, push_b = math.hypot(w.vx[a], w.vy[a]), math.hypot(w.vx[b], w.vy[b])
    share = push_a / max(push_a + push_b, 1e-9)
    for i, j, own in ((a, b, share), (b, a, 1.0 - share)):
        w.blame[i, j] = own if own >= 0.5 else 0.0
        if w.role[j] == DEFENDER and w.mark[j] == i:
            kind, price = OWN_DEFENDER, K.r_bump_defender
        elif w.calm[j] >= 0.3:
            kind, price = STILL_ROBOT, K.r_bump_still
        elif w.team[i] == w.team[j]:
            kind, price = TEAMMATE, K.r_bump_team
        else:
            kind, price = OPPONENT, K.r_bump_opponent
        w.kind[i, j] = kind
        if i == 0 and w.s_on:
            w.s_touches += 1
            price += K.bumpers[0].sweeps[sw.TOUCH]
        if own < 0.5:
            continue
        w.bumps[i, kind] += 1
        if w.team[i] != w.team[j] and must_not_touch(w, F, K, i, j, 0.0):
            w.protected[i] += 1
            price += K.r_protected
        w.c_bump[i] += price * own


@njit
def _judge_contacts(w, F, K, cs, count):
    """Turn this tick's contacts into touch times, impact costs and crashes."""
    for i in range(w.n):
        w.stouch[i] += TICK
        w.shitmax[i] *= HIT_FADE
        for j in range(w.n):
            w.touch[i, j] += TICK
            w.hitmax[i, j] *= HIT_FADE
    for structures in (False, True):
        for k in range(count):
            c = cs[k]
            a, b = c.a, c.b
            if (a < 0) != structures or (c.jn <= 0.0 and c.gap > TOUCH_GAP):
                continue
            v = c.closing if c.jn > 0.0 else 0.0
            if not structures:
                if w.touch[a, b] > NEW_TOUCH_S:
                    _open_touch(w, F, K, c)
                    w.pline[a, b] = w.pline[b, a] = 0.0
                w.touch[a, b] = w.touch[b, a] = 0.0
                if w.team[a] == w.team[b]:
                    _partner_touch(w, K, c, a, b)
                if v <= w.hitmax[a, b]:
                    continue
                cost = _price(K, v) - _price(K, w.hitmax[a, b])
                share = c.push_a / max(c.push_a + c.push_b, 1e-9)
                fresh = v >= K.hard_hit_speed > w.hitmax[a, b]
                w.hitmax[a, b] = w.hitmax[b, a] = v
                low = K.r_victim_share
                for i, own in ((a, share), (b, 1.0 - share)):
                    w.c_hit[i] += cost * (low + (1.0 - low) * own)
                    w.peak_hit[i] = max(w.peak_hit[i], v)
                    if fresh:
                        if own >= 0.5:
                            w.hard_hits[i] += 1
                        else:
                            w.hard_taken[i] += 1
                continue
            if w.stouch[b] > NEW_TOUCH_S and not _shoved(w, K, b):
                w.touches[b] += 1
                w.c_bump[b] += K.r_touch
            if b == 0 and w.stouch[b] > NEW_TOUCH_S:
                for q in range(F.lane.shape[0]):
                    if in_lane_box(F, q, w.x[b], w.y[b]):
                        if _shoved(w, K, b):
                            w.lane_shoved[b] += 1
                        else:
                            w.lane_hits[b] += 1
                        break
            w.stouch[b] = 0.0
            if v > w.shitmax[b]:
                w.c_shit[b] += _price(K, v) - _price(K, w.shitmax[b])
                w.shitmax[b] = v
                if v >= K.crash_speed and not _shoved(w, K, b) and w.verdict[b] == 0:
                    w.verdict[b] = 2
    for i in range(w.n):
        if w.stouch[i] == 0.0:
            w.structure_s[i] += TICK
            if not _shoved(w, K, i):
                w.c_scrape[i] += 1.0 / K.decision_ticks
        touched = rubbed = False
        for j in range(w.n):
            if j != i and w.touch[i, j] == 0.0:
                touched = True
                kind = w.kind[i, j]
                counts = kind != OWN_DEFENDER and (kind != OPPONENT or K.r_rub_opponent > 0.0)
                rubbed = rubbed or (w.blame[i, j] > 0.0 and counts)
        if touched:
            w.contact_s[i] += TICK
        if rubbed:
            w.rub_s[i] += TICK
            w.c_bump[i] += K.r_rub * TICK


@njit
def _partner_touch(w, K, c, a, b):
    """Statistics and costs of a touch between teammates, judged as the safety filter and the
    dashboard judge it: by the closing speed along the line between the centres, the robot's
    own share of it deciding whose touch it was."""
    line = max(c.line, 0.0) if c.jn > 0.0 else 0.0
    for i, own in ((a, c.line_a), (b, c.line_b)):
        w.partner_peak[i] = max(w.partner_peak[i], line, PARTNER_TOUCHED)
        if own < 0.5 * line:
            continue
        w.partner_own[i] = max(w.partner_own[i], line, PARTNER_TOUCHED)
        before = w.pline[a, b]
        if line <= before:
            continue
        w.c_bump[i] -= K.r_team_hit * (_price(K, line) - _price(K, before))
        if line > K.partner_hard_mps >= before:
            w.c_bump[i] += K.r_partner_hard
    w.pline[a, b] = w.pline[b, a] = max(w.pline[a, b], line)


@njit
def _shoved(w, K, i):
    for j in range(w.n):  # noqa: SIM110  numba has no any()
        if j != i and w.touch[i, j] < K.shove_window_s:
            return True
    return False


_AROUND = 2.0 * np.pi * (np.arange(32) + 0.5) / 32
_FREE_DIRECTIONS = np.stack((np.cos(_AROUND), np.sin(_AROUND)), -1)


@njit
def _trapped(w, cs, count, j):
    """True when what touches robot `j` leaves it less than about 80 degrees to move into.

    One robot in the way is not a trap, since the manual does not count the direction the team
    wanted to go; it takes something on the other side as well."""
    free = 0
    for k in range(32):
        ux, uy = _FREE_DIRECTIONS[k]
        ok = True
        for q in range(count):
            c = cs[q]
            if c.gap > TOUCH_GAP or (c.a != j and c.b != j):
                continue
            s = 1.0 if c.b == j else -1.0
            if s * (ux * c.nx + uy * c.ny) < -0.1:
                ok = False
                break
        free += ok
    return free <= 7


@njit
def _judge_pins(w, K, cs, count):
    """The G425 count for every ordered pair of opponents."""
    robots = False
    for q in range(count):
        robots = robots or cs[q].a >= 0
    if not robots and not w.pins_open:
        return
    w.pins_open = 0
    for j in range(w.n):
        held = False
        for i in range(w.n):
            held = held or (w.team[i] != w.team[j] and w.touch[i, j] == 0.0)
        held = held and math.hypot(w.vx[j], w.vy[j]) < 0.5 and _trapped(w, cs, count, j)
        pinned = False
        for i in range(w.n):
            if w.team[i] == w.team[j]:
                continue
            if held and w.touch[i, j] == 0.0:
                w.hold[i, j] += TICK
                pinned = True
            else:
                w.hold[i, j] = max(w.hold[i, j] - TICK, 0.0)
            if w.hold[i, j] > 0.0 or w.pin[i, j] > 0.0:
                w.pins_open = 1
            if w.pin[i, j] <= 0.0:
                if w.hold[i, j] >= K.pin_recognise_s:
                    w.pin[i, j], w.pclear[i, j], w.pfouls[i, j] = w.hold[i, j], 0.0, 0
                    o = w.porigin[i, j]
                    o[0], o[1], o[2], o[3] = w.x[i], w.y[i], w.x[j], w.y[j]
                continue
            o = w.porigin[i, j]
            away = (
                math.hypot(w.x[i] - o[0], w.y[i] - o[1]) >= K.pin_distance
                or math.hypot(w.x[j] - o[2], w.y[j] - o[3]) >= K.pin_distance
                or robot_gap(
                    w.x[i], w.y[i], w.yaw[i], w.half[i], w.x[j], w.y[j], w.yaw[j], w.half[j]
                )
                >= K.pin_distance
            )
            if away:
                w.pclear[i, j] += TICK
                if w.pclear[i, j] > K.pin_clear_s:
                    w.pin[i, j] = w.hold[i, j] = 0.0
                continue
            w.pclear[i, j] = 0.0
            w.pin[i, j] += TICK
            if w.pin[i, j] > K.pin_limit_s * (w.pfouls[i, j] + 1):
                w.pfouls[i, j] += 1
                w.c_foul[i] += 1
                w.fouls[i] += 1
        if pinned:
            w.pinned_s[j] += TICK
            for k in range(w.n):
                w.pin[j, k] = w.hold[j, k] = 0.0


@njit
def _judge_camping(w, K, dt):
    """The count for every driver that is kept off its target. It belongs to the driver, not to
    a defender, so two defenders cannot take turns."""
    for m in range(w.n):
        if w.behaviour[m] != BRAIN or w.role[m] != DRIVER:
            continue
        inside = 0
        for i in range(w.n):
            if w.role[i] == DEFENDER and w.team[i] != w.team[m]:
                gap = robot_gap(
                    w.tx[m], w.ty[m], w.tyaw[m], w.half[m], w.x[i], w.y[i], w.yaw[i], w.half[i]
                )
                if gap < K.camp_gap:
                    inside |= 1 << i
        if not inside:
            if w.camp[m] > 0.0:
                w.cclear[m] += dt
                if w.cclear[m] > K.pin_clear_s:
                    w.camp[m] = 0.0
                    w.cfouls[m] = 0
            continue
        w.cclear[m] = 0.0
        if math.hypot(w.x[m] - w.tx[m], w.y[m] - w.ty[m]) > K.camp_reach:
            continue
        w.camp[m] += dt
        if w.camp[m] > K.pin_limit_s * (w.cfouls[m] + 1):
            w.cfouls[m] += 1
            for i in range(w.n):
                if inside >> i & 1:
                    w.c_foul[i] += 1
                    w.fouls[i] += 1


@njit
def _bump_depth(F, x, y, yaw, half):
    depth = -1e9
    for z in range(F.zone_n.shape[0]):
        depth = max(depth, -zone_gap(F, z, x, y, yaw, half))
    return depth


@njit
def _on_bumps(w, F, i):
    """Robots that can cross a bump slow to their speed over it. Robot 0, if it cannot, high-
    centres on one: held for BUMP_STUCK_S, then free to back off it but not to go on."""
    x, y = w.x[i], w.y[i]
    cap = F.bump_mps if i == 0 else F.other_mps
    if cap > 0.0:
        for z in range(F.zone_n.shape[0]):
            if in_zone(F, z, x, y):
                if i == 0:
                    w.via[i] |= VIA_BUMP
                speed = math.hypot(w.vx[i], w.vy[i])
                if speed > cap:
                    w.vx[i] *= cap / speed
                    w.vy[i] *= cap / speed
                return
        return
    if w.stuck_for[i] > 0.0:
        w.stuck_for[i] -= TICK
        w.stuck_s[i] += TICK
        if w.stuck_for[i] <= 0.0:
            w.stuck_for[i] = -1.0
        w.vx[i] = w.vy[i] = w.w[i] = 0.0
        return
    depth = _bump_depth(F, x, y, w.yaw[i], w.half[i])
    if depth < 0.5 * BUMP_STUCK_DEPTH:
        w.stuck_for[i] = 0.0
    elif depth > BUMP_STUCK_DEPTH:
        if w.stuck_for[i] == 0.0:
            w.stuck_for[i] = BUMP_STUCK_S
            w.stuck[i] += 1
            w.via[i] |= VIA_BUMP
            w.vx[i] = w.vy[i] = w.w[i] = 0.0
        elif _bump_depth(F, x + w.vx[i] * TICK, y + w.vy[i] * TICK, w.yaw[i], w.half[i]) > depth:
            w.vx[i] = w.vy[i] = 0.0


@njit
def _stick(w, F, x, y, yaw):
    """`_on_bumps` for a robot 0 that cannot cross bumps, after it has moved from (x, y, yaw)."""
    held = w.stuck_for[0] > 0.0
    depth = _bump_depth(F, w.x[0], w.y[0], w.yaw[0], w.half[0])
    if held:
        w.stuck_for[0] -= TICK
        w.stuck_s[0] += TICK
        if w.stuck_for[0] <= 0.0:
            w.stuck_for[0] = -1.0
    elif depth < 0.5 * BUMP_STUCK_DEPTH:
        w.stuck_for[0] = 0.0
    elif depth > BUMP_STUCK_DEPTH:
        if w.stuck_for[0] == 0.0:
            held = True
            w.stuck_for[0] = BUMP_STUCK_S
            w.stuck[0] += 1
            w.via[0] |= VIA_BUMP
        held = held or depth > _bump_depth(F, x, y, yaw, w.half[0])
    if held:
        w.x[0], w.y[0], w.yaw[0] = x, y, yaw
        w.vx[0] = w.vy[0] = w.w[0] = 0.0


@njit
def _bumper_tick(w, F, K, cs, held):
    """`physics_tick`'s motion and contacts under `ArenaConfig.physics` "mujoco"."""
    x, y, yaw = w.x[0], w.y[0], w.yaw[0]
    for i in range(w.n):
        w.calm[i] = w.calm[i] + TICK if math.hypot(w.vx[i], w.vy[i]) < STILL_SPEED else 0.0
        h = _arrived(w, i)
        for a in range(3):
            w.b_eff[0, i, a] = w.q_cmd[i, h, a]
    count = bodies(w, F, K.bumpers[0], cs, held)
    if F.zone_n.shape[0]:
        if F.bump_mps <= 0.0:
            _stick(w, F, x, y, yaw)
        else:
            for z in range(F.zone_n.shape[0]):
                if in_zone(F, z, w.x[0], w.y[0]):
                    w.via[0] |= VIA_BUMP
    for i in range(w.n):
        w.travel[i] += math.hypot(w.vx[i], w.vy[i]) * TICK
    return count


@njit
def _tracker_tick(w, F, K, cs, V, H, work):
    n = w.n
    for i in range(n):
        w.calm[i] = w.calm[i] + TICK if math.hypot(w.vx[i], w.vy[i]) < STILL_SPEED else 0.0
        _drive(w, K, i, work)
        if F.zone_n.shape[0]:
            _on_bumps(w, F, i)
        square(w.x[i], w.y[i], w.yaw[i], w.half[i], V[i], H[i])
    count = find_contacts(F, n, w.x, w.y, w.half, V, H, cs)
    if count:
        solve_contacts(cs, count, TICK, w.friction, w.x, w.y, w.vx, w.vy, w.w, w.mass, w.moi)
    for i in range(n):
        w.x[i] += w.vx[i] * TICK
        w.y[i] += w.vy[i] * TICK
        w.yaw[i] = wrap(w.yaw[i] + w.w[i] * TICK)
        w.travel[i] += math.hypot(w.vx[i], w.vy[i]) * TICK
    if count:
        separate(F, cs, count, w.x, w.y, w.yaw, w.half, w.mass, V, H)
    return count


@njit
def physics_tick(w, F, K, cs, V, H, work, held=None):
    """`held` optionally replays MuJoCo loop overruns in the bumper model, one per robot."""
    if K.bumpers[0].on:
        count = _bumper_tick(w, F, K, cs, held)
    else:
        count = _tracker_tick(w, F, K, cs, V, H, work)
    for k in range(F.lane.shape[0]):
        if in_passage(F, k, w.x[0], w.y[0]):
            w.via[0] |= VIA_PASSAGE
    w.tick += 1
    _judge_contacts(w, F, K, cs, count)
    _judge_pins(w, K, cs, count)
    if K.bumpers[0].pose_error:
        B = K.bumpers[0]
        for i in range(w.n):
            if w.behaviour[i] == BRAIN:
                on_bump = F.zone_n.shape[0] > 0 and _bump_depth(
                    F, w.x[i], w.y[i], w.yaw[i], w.half[i]
                ) > 0.0  # fmt: skip
                pe.follow(w, i, B.tags, B.n_tags, on_bump)


# --- step -----------------------------------------------------------------------------


@njit
def _potential(w, K, i, path, sweeping):
    near = math.exp(-path / K.r_heading_fade)
    progress = (K.r_progress + K.r_progress_s / w.max_speed[i]) * path
    if sweeping:
        return progress
    return progress + K.r_heading_progress * near * abs(wrap(w.tyaw[i] - w.yaw[i]))


@njit
def _priced_path(w, F, i):
    """Robot `i`'s route cost now, priced as its last observation priced it."""
    if w.palt[i] and w.plane[i] > 0:
        return _round(w, F, i, w.plane[i] - 1, w.x[i], w.y[i])[0]
    return w.path[i]


@njit
def _reversal(w, K, i, delta, shoved):
    """The cost of falling `delta` m further behind the best it has made along its route:
    `reverse` per m of a fall back past `reverse_dead`, counted once until it is back at its
    best, and nothing while it is being pushed."""
    w.back[i] = max(w.back[i] + delta, 0.0)
    if w.back[i] <= 0.0:
        w.back_peak[i] = 0.0
        return 0.0
    w.back_max[i] = max(w.back_max[i], w.back[i])
    over = w.back[i] - max(w.back_peak[i], K.r_reverse_dead)
    w.back_peak[i] = max(w.back_peak[i], w.back[i])
    if over <= 0.0 or shoved:
        return 0.0
    return K.r_reverse * over


@njit
def _judge_task(w, K, i):
    if w.verdict[i] != 0:
        return
    if (
        math.hypot(w.tx[i] - w.x[i], w.ty[i] - w.y[i]) <= K.arrive_pos
        and abs(wrap(w.tyaw[i] - w.yaw[i])) <= K.arrive_yaw
        and math.hypot(w.vx[i], w.vy[i]) <= K.arrive_speed
        and abs(w.w[i]) <= K.arrive_omega
    ):
        w.verdict[i] = 1
    elif w.tick - w.t0[i] >= K.timeout_ticks:
        w.verdict[i] = 5


@njit
def _nearest_gap(w, i):
    gap = 10.0
    for j in range(w.n):
        if j != i and abs(w.x[j] - w.x[i]) < 2.0 and abs(w.y[j] - w.y[i]) < 2.0:
            gap = min(
                gap,
                robot_gap(w.x[i], w.y[i], w.yaw[i], w.half[i], w.x[j], w.y[j], w.yaw[j], w.half[j]),
            )
    return gap


@njit
def old_plan_open(w, F, i):
    """Whether the last command could still be followed to a stop: its line is clear of
    structures and of other robots for its braking distance and a margin."""
    px, py = w.prev[i, 0], w.prev[i, 1]
    size = math.hypot(px, py)
    if size < 0.1:
        return False
    ux, uy = px / size, py / size
    speed = size * w.max_speed[i]
    need = speed * speed / (2.0 * max(w.plant[i, 2], 1.0)) + PLAN_MARGIN
    if body_cast(F, w.x[i], w.y[i], w.yaw[i], w.half[i], ux, uy, need + 0.01) < need:
        return False
    for j in range(w.n):
        if j == i:
            continue
        rx, ry = w.x[j] - w.x[i], w.y[j] - w.y[i]
        along = rx * ux + ry * uy
        if 0.0 < along < need + w.half[j] and abs(ux * ry - uy * rx) < w.half[i] + w.half[j] + 0.1:
            return False
    return True


@njit
def _switch_cost(w, F, K, i, ax, ay):
    """What turning away from a command that could still be followed costs."""
    change = math.hypot(ax - w.prev[i, 0], ay - w.prev[i, 1]) - K.r_switch_dead
    if change <= 0.0 or not old_plan_open(w, F, i):
        return 0.0
    return K.r_switch * change * change


@njit
def _filter_cost(w, F, K, i, ax, ay):
    """What the light safety filter would hold against a command, roughly: how far its path to
    a stop, at the speed the command can reach within the filter's assumed delay, falls short
    of the room before a structure or closed bump with the filter's margin, which never asks
    for more than the robot has now less a creep, and less again in a passage square-on; and,
    on or heading into a passage, how far the robot is turned off square beyond what fits. In a
    sweep only on one: `ahead` reaches most of the field, where a sweep needs the nose forward."""
    x, y, yaw = w.x[i], w.y[i], w.yaw[i]
    cost = 0.0
    size = math.hypot(ax, ay)
    if K.r_margin != 0.0 and size > 0.05:
        brake = max(w.plant[i, 2], 1.0)
        now = math.hypot(w.vx[i], w.vy[i])
        speed = min(size * w.max_speed[i], now + brake * FILTER_REACT_S)
        ahead = FILTER_REACT_S + speed / brake
        margin = FILTER_MARGIN + FILTER_GROWTH * ahead + FILTER_HEADWAY * speed
        gap0 = keepout_gap(F, x, y, yaw, w.half[i])
        on_lane = False
        for k in range(F.lane.shape[0]):
            on_lane = on_lane or in_lane(F, k, x, y)
        off = (yaw + 0.25 * math.pi) % (0.5 * math.pi) - 0.25 * math.pi
        if on_lane and abs(off) <= FILTER_SQUARE:
            margin = min(margin, FILTER_LANE_MARGIN, gap0 - FILTER_LANE_CREEP)
        else:
            margin = min(margin, gap0 - FILTER_CREEP)
        need = speed * FILTER_REACT_S + 0.5 * speed * speed / brake + max(margin, 0.0)
        room = keepout_cast(F, x, y, yaw, w.half[i], ax / size, ay / size, need + 0.01)
        cost += K.r_margin * max(need - room, 0.0)
    if K.r_square != 0.0 and F.lane.shape[0]:
        k, d = nearest_lane(F, x, y)
        ahead = math.hypot(w.vx[i], w.vy[i]) * FILTER_LANE_LOOK_S
        sweeping = i == 0 and w.s_on > 0
        if k >= 0 and (in_lane_box(F, k, x, y) or (d < ahead and not sweeping)):
            b = F.lane[k]
            heading = 0.0 if b[2] - b[0] >= b[3] - b[1] else 0.5 * math.pi
            off = abs(wrap(4.0 * (yaw - heading))) / 4.0
            cost += K.r_square * max(off - FILTER_SQUARE, 0.0)
    return cost


@njit
def _past_velocity(w, i, k, vx, vy, omega):
    w.past[i, k, 0], w.past[i, k, 1] = vx / VEL_SCALE, vy / VEL_SCALE
    w.past[i, k, 2] = omega / OMEGA_SCALE


@njit
def remember(w, i, vx, vy, omega):
    for k in range(HISTORY - 1, 0, -1):
        w.past[i, k] = w.past[i, k - 1]
    _past_velocity(w, i, 0, vx, vy, omega)
    for k in range(3):
        w.past[i, 0, 3 + k] = w.prev[i, k]


@njit
def step_world(w, F, K, actions, reward, terminated, truncated):
    """Advance one decision. A finished world is left untouched."""
    reward[:] = 0.0
    if w.outcome != 0:
        terminated[:] = True
        truncated[:] = False
        return
    terminated[:] = False
    truncated[:] = False
    before = np.zeros(MAX_ROBOTS)
    start = np.zeros(MAX_ROBOTS)
    routed = np.zeros(MAX_ROBOTS, np.bool_)
    switch = np.zeros(MAX_ROBOTS)
    for i in range(w.n):
        w.c_hit[i] = w.c_shit[i] = w.c_scrape[i] = w.c_bump[i] = 0.0
        w.c_foul[i] = w.verdict[i] = 0
        if w.behaviour[i] != BRAIN:
            cx, cy, cw = decide(w, F, K, i)
            cw = clip(cw, -K.max_omega, K.max_omega)
        else:
            if K.bumpers[0].pose_error:
                remember(w, i, w.e_seen[i, 3], w.e_seen[i, 4], w.e_seen[i, 5])
            else:
                remember(w, i, w.vx[i], w.vy[i], w.w[i])
            ax, ay = clip(actions[i, 0], -1.0, 1.0), clip(actions[i, 1], -1.0, 1.0)
            aw = clip(actions[i, 2], -1.0, 1.0)
            size = max(math.hypot(ax, ay), 1.0)
            ax, ay = ax / size, ay / size
            if K.r_switch != 0.0 and w.role[i] == DRIVER:
                switch[i] = _switch_cost(w, F, K, i, ax, ay)
            if (K.r_margin != 0.0 or K.r_square != 0.0) and w.role[i] == DRIVER:
                switch[i] += _filter_cost(w, F, K, i, ax, ay)
            w.prev[i, 0], w.prev[i, 1], w.prev[i, 2] = ax, ay, aw
            cx, cy, cw = ax * w.max_speed[i], ay * w.max_speed[i], aw * K.max_omega
            if w.role[i] == DRIVER:
                start[i] = w.ppath[i] if K.lane_price else w.path[i]
                before[i] = _potential(w, K, i, start[i], i == 0 and w.s_on > 0)
                routed[i] = start[i] < UNROUTED
            else:
                m = w.mark[i]
                before[i] = K.r_defend_approach * math.hypot(w.x[i] - w.x[m], w.y[i] - w.y[m])
                before[i] -= K.r_defend_progress * w.path[m]
        _send(w, K, i, cx, cy, cw)

    cs = np.empty(MAX_CONTACTS, CONTACT)
    V, H = np.empty((MAX_ROBOTS, 4, 2)), np.empty((MAX_ROBOTS, 4, 3))
    work = np.empty((5, 4))
    for _ in range(K.decision_ticks):
        physics_tick(w, F, K, cs, V, H, work)
        if w.s_on:
            sw.follow(w)
        for i in range(w.n):
            if w.behaviour[i] == BRAIN and w.role[i] == DRIVER and not (i == 0 and w.s_on):
                _judge_task(w, K, i)
        if w.verdict[0] != 0:
            w.outcome = w.verdict[0]
            break
    _judge_camping(w, K, TICK * K.decision_ticks)
    if w.s_on and sw.swept(w) and w.outcome == 0:
        w.outcome = SWEPT

    for i in range(w.n):
        if w.behaviour[i] == BRAIN and w.role[i] == DRIVER:
            w.path[i], w.wx[i], w.wy[i] = route(F, w.table[i], w.x[i], w.y[i], w.tx[i], w.ty[i])
    for i in range(w.n):
        hits = K.r_hit * w.c_hit[i] + K.r_structure_hit * w.c_shit[i]
        w.hit_cost[i] += hits
        if w.behaviour[i] != BRAIN:
            continue
        r = K.r_foul * w.c_foul[i] - hits + K.r_scrape * w.c_scrape[i] + w.c_bump[i]
        if w.role[i] == DRIVER:
            if w.calm[i] > 0.0 and w.path[i] > 0.5 and not _shoved(w, K, i):
                w.idle_s[i] += TICK * K.decision_ticks
            now = _priced_path(w, F, i) if K.lane_price else w.path[i]
            if routed[i] and now < UNROUTED:
                r += before[i] - _potential(w, K, i, now, i == 0 and w.s_on > 0)
                if K.r_reverse != 0.0 and not (i == 0 and w.s_on):
                    r += _reversal(w, K, i, now - start[i], _shoved(w, K, i))
            if w.palt[i]:
                w.alt_s[i] += TICK * K.decision_ticks
            if i == 0 and w.s_on:
                r += K.bumpers[0].sweeps[sw.NOSE] / w.max_speed[0] * w.s_cost
                w.s_cost = 0.0
            r += K.r_time + switch[i]
            r += K.r_proximity * clip(1.0 - _nearest_gap(w, i) / K.r_proximity_range, 0.0, 1.0)
            v = w.verdict[i]
            if v == 1:
                left = max(1.0 - (w.tick - w.t0[i]) / K.timeout_ticks, 0.0)
                r += K.r_arrive + K.r_arrive_left * left
                w.arrivals[i] += 1
            elif v == 2:
                r += K.r_crash
                w.crashes[i] += 1
            elif v == 5:
                r += K.r_timeout
                w.timeouts[i] += 1
            terminated[i] = v != 0
        else:
            m = w.mark[i]
            v = w.verdict[m]
            r += before[i] + K.r_defend_progress * w.path[m]
            r -= K.r_defend_approach * math.hypot(w.x[i] - w.x[m], w.y[i] - w.y[m])
            if v == 0:
                r += K.r_defend_time
            elif v == 1:
                r += K.r_defend_arrive
            elif v == 5:
                r += K.r_defend_hold
            if w.verdict[i] == 2:
                r += K.r_crash
                w.crashes[i] += 1
            terminated[i] = w.outcome not in (0, SWEPT) and m == 0
        truncated[i] = w.outcome != 0 and not terminated[i]
        reward[i] = r
        w.ret[i] += r

    for i in range(1, w.n):
        if w.outcome == 0 and terminated[i]:
            _start_task(w, F, K, i)
    if w.s_on and w.outcome == 0:
        sw.next_goal(w, F, K.bumpers[0].sweeps, K.decision_ticks, K.timeout_ticks)
    for i in range(w.n):
        if w.behaviour[i] == BRAIN:
            sense(w, K, i, False)


# --- batch entry points ---------------------------------------------------------------

_BLANK = np.zeros(1, WORLD)


@nb.njit(parallel=True, cache=True, error_model="numpy")
def reset_batch(S, F, K, seeds, lineups, obs):
    for i in nb.prange(S.shape[0]):
        S[i] = _BLANK[0]
        reset_world(S[i], F, K, seeds[i], lineups[i])
        if not K.bumpers[0].detected:
            _write_world(S[i], F, K, obs[i])


@nb.njit(parallel=True, cache=True, error_model="numpy")
def detected_batch(S, F, K, mask, first, pose, velocity, valid, obs):
    """Tracks and observations of the worlds in `mask` from a detector's output, (W, viewer, seen,
    ...). `first`: they have just been reset."""
    for i in nb.prange(S.shape[0]):
        if mask[i]:
            w = S[i]
            for r in range(w.n):
                if w.behaviour[r] == BRAIN:
                    sense_detected(w, K, r, first, pose[i, r], velocity[i, r], valid[i, r])
            _write_world(w, F, K, obs[i])


if "ppath" in WORLD.names:

    @njit
    def _swap_pricing(w, i):
        w.plane[i], w.e_plane[i] = w.e_plane[i], w.plane[i]
        w.palt[i], w.e_palt[i] = w.e_palt[i], w.palt[i]
        w.ppath[i], w.e_ppath[i] = w.e_ppath[i], w.ppath[i]
        w.pwait[i], w.e_pwait[i] = w.e_pwait[i], w.pwait[i]

    @njit
    def _true_pricing(w, F, i, o):
        """The priced route rewards are measured along, from where the robot really is."""
        ux, uy, _ = _unit(w.wx[i] - w.x[i], w.wy[i] - w.y[i])
        write_route(w, F, i, o, w.path[i], w.wx[i], w.wy[i], ux, uy, w.role[i] == DEFENDER)

else:

    @njit
    def _swap_pricing(w, i):
        pass

    @njit
    def _true_pricing(w, F, i, o):
        pass


@njit
def _write_estimated(w, F, K, i, o):
    """`write_agent` for a robot that knows itself only by its estimate."""
    _true_pricing(w, F, i, o)
    held = w.e_seen[i].copy()
    path, wx, wy = w.path[i], w.wx[i], w.wy[i]
    pe.swap(w, i, held)
    _swap_pricing(w, i)
    if w.role[i] == DRIVER:
        w.path[i], w.wx[i], w.wy[i] = route(F, w.table[i], w.x[i], w.y[i], w.tx[i], w.ty[i])
    write_agent(w, F, K, i, o)
    _swap_pricing(w, i)
    pe.swap(w, i, held)
    w.path[i], w.wx[i], w.wy[i] = path, wx, wy


@njit
def _write_world(w, F, K, obs):
    for i in range(MAX_ROBOTS):
        if i < w.n and w.behaviour[i] == BRAIN:
            if K.bumpers[0].pose_error:
                _write_estimated(w, F, K, i, obs[i])
            else:
                write_agent(w, F, K, i, obs[i])
        else:
            obs[i] = 0.0


@njit
def _write_privileged_world(w, F, K, out):
    for i in range(MAX_ROBOTS):
        if i < w.n and w.behaviour[i] == BRAIN:
            write_privileged(w, F, K, i, out[i])
        else:
            out[i] = 0.0


@nb.njit(parallel=True, cache=True, error_model="numpy")
def step_batch(S, F, K, actions, obs, reward, terminated, truncated):
    for i in nb.prange(S.shape[0]):
        w = S[i]
        live = w.outcome == 0
        step_world(w, F, K, actions[i], reward[i], terminated[i], truncated[i])
        if live and not K.bumpers[0].detected:
            _write_world(w, F, K, obs[i])


@njit
def _record(w, e):
    e.seed, e.lineup, e.outcome, e.tick, e.n = w.seed, w.lineup, w.outcome, w.tick, w.n
    e.team[:], e.role[:], e.behaviour[:], e.brain[:] = w.team, w.role, w.behaviour, w.brain
    e.max_speed[:], e.path0[:], e.ret[:], e.travel[:] = w.max_speed, w.path0, w.ret, w.travel
    e.peak_hit[:], e.hit_cost[:], e.contact_s[:] = w.peak_hit, w.hit_cost, w.contact_s
    e.pinned_s[:], e.structure_s[:] = w.pinned_s, w.structure_s
    e.hard_hits[:], e.hard_taken[:], e.fouls[:] = w.hard_hits, w.hard_taken, w.fouls
    e.arrivals[:], e.crashes[:], e.timeouts[:] = w.arrivals, w.crashes, w.timeouts
    e.bumps[:], e.protected[:], e.rub_s[:], e.idle_s[:] = w.bumps, w.protected, w.rub_s, w.idle_s
    e.x0[:], e.y0[:], e.tx[:], e.ty[:], e.plant[:] = w.x0, w.y0, w.tx, w.ty, w.plant
    e.via[:], e.stuck[:], e.stuck_s[:], e.lane_hits[:] = w.via, w.stuck, w.stuck_s, w.lane_hits
    e.lane_shoved[:] = w.lane_shoved
    e.partner_peak[:], e.partner_own[:] = w.partner_peak, w.partner_own
    e.touches[:] = w.touches
    e.back_max[:], e.alt_s[:], e.loiterer = w.back_max, w.alt_s, w.loiterer
    e.s_on, e.s_touches, e.s_time, e.s_move = w.s_on, w.s_touches, w.s_time, w.s_move
    e.s_nose, e.s_dist, e.s_caps = w.s_nose, w.s_dist, w.s_caps


@nb.njit(parallel=True, cache=True, error_model="numpy")
def record_batch(S, mask, out):
    for i in nb.prange(S.shape[0]):
        if mask[i]:
            _record(S[i], out[i])


@nb.njit(parallel=True, cache=True, error_model="numpy")
def autoreset_batch(S, F, K, obs, final_obs, final_priv, ended, seed_span):
    for i in nb.prange(S.shape[0]):
        w = S[i]
        if w.outcome != 0:
            final_obs[i] = obs[i]
            _write_privileged_world(w, F, K, final_priv[i])
            _record(w, ended[i])
            nxt = (w.seed + np.uint64(S.shape[0])) % np.uint64(seed_span)
            S[i] = _BLANK[0]
            reset_world(w, F, K, nxt, -1)
            if not K.bumpers[0].detected:
                _write_world(w, F, K, obs[i])


@nb.njit(parallel=True, cache=True, error_model="numpy")
def privileged_batch(S, F, K, out):
    for i in nb.prange(S.shape[0]):
        _write_privileged_world(S[i], F, K, out[i])
