"""A safety filter between any driver and the drivetrain: it keeps our robot off structures and
out of likely fouls, and changes nothing else.

Every decision it rolls the driver's command forward through a model of the drivetrain, from
what the observation shows: the commands still on their way, then the new command for
`hold_s`, then braking. It does so for the shortest and the longest command delay assumed, and
while the wheel angles are only a guess, with them turned either way. The command passes if
every rollout keeps a margin to the structures and commits no likely foul: driving into an
opponent inside a protected zone of the game file, or closer to one we are being counted for
pinning. Braking is always available against what stands still, so a robot that only ever
takes such commands does not drive into a structure. Otherwise it takes the cheapest command
that passes, from: the same command slower, turned aside, the hand-written planner's
route-following command, turning toward the target heading or square to the nearest edge
(while moving, in place, or backing off that edge), and a stop. Cheapest means closest to what
the driver wanted, with a bonus for progress along the route and a charge for stopping. Without
the turns a robot at 45 degrees stops for good at a trench opening it fits through square, and
one at its target with the wrong heading never turns.

Other contact with robots is normal in FRC and no reason to step in; keeping off robots that
stand still is an option (`avoid_parked`). When the driver is overridden at most decisions of
the last second, or corrected without progress, or gets no nearer than ever for
`escalate_still_s`, the planner drives, still filtered: its route-following command with a turn
toward the target heading near the end, or the whole planner where one is given. The
route-following command is never faster toward a surface than lets it stop. It hands back
once its command has passed for `clear_s` away from structures, and never within `finish_path`
of the target. When nothing passes for `give_up_s`, the filter says it gave up. `LIGHT`, for a
driver trained against the filter (`config_for`), keeps smaller margins, leaves the driver's
turning alone in a passage until it steps in, counts only step-ins for structures and an idle
driver's standing still toward the hand-over, and hands back once the driver's own command has
passed for `own_clear_s` or the planner has gained nothing for `planner_stall_s`. With such
thin margins its model has to be close: it assumes delays up to the arena's longest, steps the
rollout at the arena's tick, and tracks the wheel angles (`track_wheels`).

    shield = Shield(field.arrays, rules=game.rules, mirrored=game.mirrored)
    safe, kinds = shield.filter(obs, actions)      # (N, ARENA_OBS_SIZE), (N, 3)
"""

from __future__ import annotations

import math
from collections import namedtuple
from dataclasses import dataclass, fields
from enum import IntEnum
from pathlib import Path
from typing import NamedTuple

import numba as nb
import numpy as np

from pwrdrive.config.models import RobotParams

from .arena_config import MAX_ROBOTS
from .arena_kernel import OBS_HINT, OBS_PAST, OBS_TRACKS, TRACK_SIZE
from .baseline import ARENA_BASELINE, _follow, _square_to_disc
from .baseline import _params as planner_params
from .config import TICK, EnvConfig
from .geometry import (
    boundary_gap,
    clip,
    closest_on_obstacle,
    in_lane,
    in_lane_box,
    njit,
    obstacle_gap,
    wrap,
    zone_gap,
)
from .kernel import (
    ACCEL_SCALE,
    OBS_LIMITS,
    OBS_POS,
    OBS_PREV,
    OBS_TARGET,
    OBS_TARGET_YAW,
    OBS_TIME,
    OBS_VEL,
    OBS_YAW,
    OMEGA_SCALE,
    TARGET_SCALE,
    VEL_SCALE,
    body_accel_into,
)

_RP = RobotParams()
HISTORY = 4
WHEEL_STARTS = 7  # hypotheses of where the wheels started: six angles 30 degrees apart, and
# along the motion; the arena turns all four the same way at random
WHEEL_DELAYS = 3  # and of how late commands arrive, from the shortest delay to the longest,
# with the wheels steering from the fastest to the slowest rate of STEER_RANGE, which brackets
# how soon they come round
STEER_RANGE = (2.9, 4.3)  # 1/s, the arena's steering rates
N_HYP = WHEEL_STARTS * WHEEL_DELAYS
WHEEL_APART = math.radians(15.0)  # rolled-out wheel angle sets differ by at least this
BUMP_GAP = 0.15  # m: this near another robot, being pushed explains a misfit
PARTNER_HARD_MPS = 1.0  # m/s of closing speed above which running into a partner counts
TOUCH = 0.02  # m of bumper gap that counts as contact, as in `contact.TOUCH_GAP`


class Intervention(IntEnum):
    NONE = 0
    SLOWED = 1
    STEERED = 2
    FALLBACK_PLANNER = 3
    STOPPED = 4


NONE, SLOWED, STEERED, FALLBACK, STOPPED = (int(k) for k in Intervention)


@dataclass(frozen=True, slots=True)
class ShieldConfig:
    latency_s: float = 0.2  # command delay assumed; every check is made for this and for
    latency_min_s: float = 0.04  # this one, since commands that arrive early hurt too
    wheels_s: float = 0.5  # this long after the filter starts, wheel angles are only guessed
    track_wheels: bool = False  # in place of the guess above, weigh hypotheses of where the wheels
    # started and how late commands arrive by how well each foretells the robot's motion, and
    # roll out each still about as likely as the best
    wheel_memory: float = 0.6  # share of a hypothesis's past misfit kept each decision
    wheel_doubt: float = 0.01  # (m/s)^2 of misfit within which a hypothesis counts as likely
    wheel_lost: float = 0.15  # (m/s)^2: the likeliest misfitting this much, the wheels are taken
    # as unknown again, as at the start, around where it had them
    wheel_square: float = math.radians(20.0)  # a command still to reach the wheels that turns one
    # within this of square to where it points rolls out with them also `wheel_straddle` either
    # way, since which way a wheel turns and drives from square is a toss-up
    wheel_straddle: float = math.radians(15.0)
    wheel_lurch: float = 0.3  # m/s: a wheel commanded slower lurches too little to count
    short_latency_s: float = 0.0  # with `track_wheels`, the longest delay rolled out once the
    # slowest hypotheses misfit by `delay_doubt` more over the long run than the best; 0 never
    delay_memory: float = 0.95
    delay_doubt: float = 0.2
    horizon_s: float = 2.0
    step_s: float = 0.04  # between checks of the room left
    substeps: int = 1  # rollout steps per check: at 0.04 s steps the robot brakes about 1 cm per
    # m/s shorter than in the arena's 0.02 s ticks
    margin: float = 0.06  # m of bumper gap kept to structures and parked robots
    margin_growth: float = 0.04  # m more per second ahead, for model error
    hold_s: float = 0.16  # how long a command is assumed to last before braking can start
    headway_s: float = 0.05  # m more per m/s of speed, for the plant's unknowns
    lane_margin: float = 0.05  # m kept to the faces of a passage our robot drives square-on
    # through, in place of the margin above, which grows past what the passage leaves
    lane_creep: float = 0.01  # m closer to a passage's face than now that a command may bring
    # it, where elsewhere 0.03 is allowed: a lane leaves too little room to creep in on
    lane_square: float = math.radians(5.0)  # off square by more, it keeps the usual margin
    lane_turn: float = 6.0  # 1/s: in or near a passage, our robot is turned square to it
    lane_turn_max: float = 2.5  # rad/s, at most: a corner swung into a face is a hit too
    lane_look_s: float = 1.5  # this far ahead at its present velocity counts as near
    lane_moving: float = 0.5  # m/s; slower, only being on the lane counts
    cof: float = 0.95  # tire friction the rollout assumes: the low end of the range brakes
    # too curved, the middle too short
    avoid_parked: bool = False  # robots standing still as obstacles too; contact with them is
    # legal, so this is off unless asked for
    robot_radius: float = 0.62  # m, another robot as a disc
    still_s: float = 0.5  # standing this long, a robot counts as parked
    still_speed: float = 0.3  # m/s
    foul_gap: float = 0.15  # m: closer than this to an opponent in a protected zone is a foul
    pin_warn: float = 0.5  # share of the pin limit counted against us: no closer to that robot
    partner_hard_mps: float = PARTNER_HARD_MPS
    progress: float = 0.3  # cost per unit of normalized velocity along the route
    steady: float = 0.15  # cost per unit of normalized change from the last command
    stuck_s: float = 1.0  # corrected this long without 0.3 m of progress: the planner drives
    fallback_s: float = 2.0
    give_up_s: float = 3.0
    explain: bool = True  # find what the driver's command would have run into, for `CAUSES`;
    # it costs up to three more rollouts each time the filter steps in
    stop_cost: float = 0.5  # extra cost of stopping, so a safe way to move or turn wins
    turn_gain: float = 3.0  # 1/s toward the heading a candidate turns to; 0 leaves turning out
    escalate: bool = True  # past the triggers below the planner drives until clear
    escalate_overrides: int = 9  # of the last 12 decisions
    escalate_still_s: float = 4.0  # this long without getting 0.3 m nearer than ever before
    clear_s: float = 1.0  # escalated, this long with the planner's command passing hands back
    clear_gap: float = 0.3  # m from structures needed to hand back
    finish_path: float = 1.5  # m of route left within which the planner finishes the trip
    route_brake: bool = True  # the route-following command no faster toward a surface than
    # lets it stop before it, as `barrier_one` limits any command
    square_driver: bool = True  # in or near a passage the driver's own command is turned square
    # too, not only the filter's own
    partner_share: float = 0.0  # a hard hit on a partner counts only where we bring at least
    # this share of the closing speed, as the arena blames
    structure_escalates: bool = False  # only step-ins for structures count toward handing the
    # robot to the planner, not those for robots
    still_idle: float = 0.0  # share of top speed and turn rate below which the driver's own
    # command counts as idle; above 0, `escalate_still_s` counts only while it is idle
    own_clear_s: float = 0.0  # escalated, this long with the driver's own command passing hands
    # back, wherever it is, unless the driver idles; 0 leaves it out
    planner_stall_s: float = 0.0  # escalated, this long without the planner getting 0.3 m
    # nearer hands back, outside `finish_path`; 0 leaves it out
    stall_hold_s: float = 3.0  # after that, this long before the planner may drive again


# The filter before it could turn the robot or hand it over for long: `stuck_s` of correction
# without progress gave the planner's route-following command `fallback_s`.
LEGACY = ShieldConfig(stop_cost=0.0, turn_gain=0.0, escalate=False, route_brake=False)
# For a driver trained against this filter's margins and lanes (version 5): it squares itself in
# a passage and keeps off structures on its own, and the planner drives worse than it in traffic
# even when it stalls, so the filter keeps only the margin safety needs, leaves its turning
# alone until it steps in, hands it the planner only when it keeps driving into structures or
# idles, and takes the robot back as soon as its own command is safe again. Its 3 cm margin
# leaves 1 cm beyond a touch, so commands that arrive up to 0.26 s late (the arena's 10 ticks
# of delay and 3 of jitter), the 0.04 s rollout step's short stops, and wheel angles guessed
# wrong each crashed it into structures.
LIGHT = ShieldConfig(
    margin=0.03, margin_growth=0.02, headway_s=0.0, square_driver=False, partner_share=0.5,
    structure_escalates=True, still_idle=0.1, own_clear_s=0.5, planner_stall_s=1.5,
    latency_s=0.26, substeps=2, track_wheels=True, short_latency_s=0.2, delay_doubt=1.0,
)  # fmt: skip
TRAINED_AGAINST_FILTER = ("v5",)


def config_for(driver) -> ShieldConfig:
    """The filter for a driver checkpoint, by the version directory it is in."""
    return LIGHT if Path(str(driver)).parent.name in TRAINED_AGAINST_FILTER else ShieldConfig()

ShieldParams = namedtuple(
    "ShieldParams",
    (*(f.name for f in fields(ShieldConfig)), "period", "max_omega", "module_offset", "plant",
     "zones", "mirrored", "foe", "field_length", "field_width"),
)  # fmt: skip
TARGET, VISITOR = 0, 1  # `human_config.WHO`
PARKED_ROBOT, FOE, PINNED, PARTNER = 0, 1, 2, 3
CAUSES = ("none", "structure", "parked robot", "partner hard hit", "likely foul", "stuck")
NO_CAUSE, STRUCTURE, PARKED_CAUSE, PARTNER_CAUSE, FOUL, STUCK = range(len(CAUSES))


def _params(c: ShieldConfig, period, max_omega, rules, mirrored: bool, team: int, field):
    zones = np.zeros((0, 4 + 3 * 8)) if rules is None else np.asarray(rules.zones, float)
    return ShieldParams(
        **{f.name: getattr(c, f.name) for f in fields(ShieldConfig)},
        period=float(period),
        max_omega=float(max_omega),
        module_offset=float(EnvConfig().module_offset),
        plant=np.array(
            [_RP.drive_tau, _RP.drive_gain, _RP.accel_a0, _RP.accel_droop, _RP.steer_k, c.cof,
             _RP.mass, _RP.moi]
        ),  # fmt: skip
        zones=zones,
        mirrored=bool(mirrored),
        foe=1 - int(team),
        field_length=float(field.length),
        field_width=float(field.width),
    )


STATE = np.dtype(
    [
        ("last", "f8", (3,)),  # command sent last decision, normalized
        ("best_path", "f8"),  # shortest route length seen since the last progress
        ("since_best", "f8"),  # seconds since then
        ("corrected", "f8"),  # of which seconds corrected
        ("fallback", "f8"),  # seconds left of the planner driving
        ("blocked", "f8"),  # seconds in a row with no command passing
        ("gave_up", "i8"),
        ("kind", "i8"),  # `Intervention` of the last decision
        ("unsafe", "i8"),  # 1 if even the command taken did not pass
        ("cause", "i8"),  # what the command wanted would have run into: CAUSES
        ("gap", "f8"),  # m from our bumpers to the nearest structure or parked robot
        ("az", "f8", (4,)),  # wheel azimuths, steered through the commands sent
        ("wheels", "i8"),  # 1 once `az` holds an estimate
        ("known", "f8"),  # seconds since then
        ("recent", "i8"),  # bit k set if the decision k ago was overridden
        ("least_path", "f8"),  # shortest route length of the trip so far
        ("since_least", "f8"),  # seconds since it last shrank by 0.3 m
        ("escalated", "f8"),  # seconds the planner has been driving, 0 when it is not
        ("clear", "f8"),  # escalated, seconds in a row its command passed
        ("own_clear", "f8"),  # escalated, seconds in a row the driver's own command passed
        ("esc_best", "f8"),  # escalated, shortest route length since the planner last gained
        ("esc_since", "f8"),  # escalated, seconds since then
        ("hold", "f8"),  # seconds before the planner may drive again
        ("idle_s", "f8"),  # seconds in a row the driver's own command was idle
        ("guesses", "i8"),  # wheel angle sets rolled out this decision
        ("seen", "f8", (4,)),  # yaw, vx, vy, w at the last decision
        ("hyp_az", "f8", (N_HYP, 4)),  # wheel azimuths under each hypothesis
        ("hyp_err", "f8", (N_HYP,)),  # its misfit to the motion seen
        ("delay_err", "f8", (WHEEL_DELAYS,)),  # long-run misfit of each delay's best hypothesis
        ("longest", "f8"),  # s, the longest delay rolled out this decision
    ],
    align=True,
)
SLOW = np.array([1.0, 0.75, 0.5, 0.3, 0.15])
TURNS = np.radians(np.array([20.0, -20.0, 40.0, -40.0, 60.0, -60.0, 90.0, -90.0, 120.0, -120.0,
                             150.0, -150.0, 180.0]))  # fmt: skip
SPEEDS = np.array([1.0, 0.6, 0.3])
KEEP = np.array([1.0, 0.5, 0.0])  # share of the translation kept while turning
RETREAT = 0.15  # share of top speed at which a turning candidate backs off the nearest edge
N_CANDIDATES = 2 * len(SLOW) + len(TURNS) * len(SPEEDS) + 3 + 2 * (len(KEEP) + 1)
WINDOW = 12
MAX_NEAR = 64
CREEP = 1e-3  # m/s: braking by commanding this along the motion keeps the wheels where they are
LEAD_K, LEAD_AZ, LEAD_STATE = 0, 1, 5  # a `_lead` row: steps, wheel azimuths, state
LEAD_FIRST = LEAD_STATE + 6  # row 0 only: the rollout to try first
LEAD_SIZE = LEAD_FIRST + 1
N_GUESSES = 5  # wheel angle sets: up to three likely ones, then the likeliest straddled
N_LEADS = 2 * N_GUESSES  # with two delays each


class Body(NamedTuple):
    x: float
    y: float
    yaw: float
    vx: float
    vy: float
    w: float
    vmax: float
    a0: float
    half: float


@njit
def _body(F, o):
    return Body(
        o[OBS_POS] * F.length,
        o[OBS_POS + 1] * F.width,
        math.atan2(o[OBS_YAW + 1], o[OBS_YAW]),
        o[OBS_VEL] * VEL_SCALE,
        o[OBS_VEL + 1] * VEL_SCALE,
        o[OBS_VEL + 2] * OMEGA_SCALE,
        max(o[OBS_LIMITS] * VEL_SCALE, 0.5),
        o[OBS_LIMITS + 1] * ACCEL_SCALE,
        o[OBS_LIMITS + 2],
    )


@njit
def _sent(P, o, b, hist):
    """Commands sent at the last HISTORY decisions, newest first, in m/s and rad/s."""
    for k in range(HISTORY):
        q = OBS_PREV if k == 0 else OBS_PAST + 6 * (k - 1) + 3
        hist[k, 0], hist[k, 1] = o[q] * b.vmax, o[q + 1] * b.vmax
        hist[k, 2] = o[q + 2] * P.max_omega


@njit
def _others(P, o, others):
    """The robots that matter, as (kind, x, y relative to us, vx, vy, radius grown by their
    sigma): parked ones if asked for, opponents where the game has protected zones, those we
    are close to being called for pinning, and partners, which only a hard hit concerns."""
    n = 0
    for r in range(MAX_ROBOTS - 1):
        q = OBS_TRACKS + r * TRACK_SIZE
        if o[q] < 0.5:
            continue
        vx, vy = o[q + 5] * VEL_SCALE, o[q + 6] * VEL_SCALE
        foe = o[q + 12] > 0.5
        if foe and o[q + 18] >= P.pin_warn:
            kind = PINNED
        elif foe and P.zones.shape[0] > 0:
            kind = FOE
        elif P.avoid_parked and 2.0 * o[q + 9] >= P.still_s and math.hypot(vx, vy) <= P.still_speed:
            kind, vx, vy = PARKED_ROBOT, 0.0, 0.0
        elif not foe:
            kind = PARTNER
        else:
            continue
        others[n, 0] = kind
        others[n, 1], others[n, 2] = o[q + 1] * TARGET_SCALE, o[q + 2] * TARGET_SCALE
        others[n, 3], others[n, 4] = vx, vy
        others[n, 5] = P.robot_radius + o[q + 8]
        n += 1
    return n


@njit
def _inside(P, owner, x, y, z, half):
    """Whether a robot of half size `half` at (x, y) touches zone `z` of alliance `owner`."""
    Z = P.zones
    u, v = x, y
    if owner == 1:
        u = P.field_length - x
        v = y if P.mirrored else P.field_width - y
    least = 1e18
    for k in range(int(Z[z, 3])):
        least = min(least, Z[z, 6 + 3 * k] - Z[z, 4 + 3 * k] * u - Z[z, 5 + 3 * k] * v)
    return least > -half


@njit
def _protected(P, x, y, half, fx, fy, foe_half):
    """Whether contact between us at (x, y) and an opponent at (fx, fy) would be our foul."""
    for z in range(P.zones.shape[0]):
        who = int(P.zones[z, 0])
        if who != VISITOR and _inside(P, P.foe, fx, fy, z, foe_half):
            return True
        if who != TARGET and _inside(P, P.foe, x, y, z, half):
            return True
    return False


@njit
def closing_speed(rx, ry, vx, vy, ovx, ovy):
    """Relative speed along the line between two robot centres, positive while they close:
    the other robot at (rx, ry) from us, our velocity (vx, vy), its (ovx, ovy)."""
    d = max(math.hypot(rx, ry), 1e-9)
    return ((vx - ovx) * rx + (vy - ovy) * ry) / d


@njit
def hard_partner_hit(gap, closing, ours, limit):
    """Contact with a partner counts only when it is hard, and only when we drive into it."""
    return gap < TOUCH and closing > limit and ours > 0.0


@njit
def _foul_room(P, others, n_oth, x, y, yaw, half, vx, vy, t, ox, oy, gaps0):
    """Least room in m before a likely foul of ours: driving into an opponent in a protected
    zone, or closer to one we are about to be called for pinning, or a hard hit on a partner.
    An opponent's driving into us is theirs, as the referee and the arena blame whoever brought
    most of the approach speed."""
    room = 1e9
    for j in range(n_oth):
        kind = int(others[j, 0])
        if kind == PARKED_ROBOT:
            continue
        fx, fy = ox + others[j, 1] + others[j, 3] * t, oy + others[j, 2] + others[j, 4] * t
        rx, ry = fx - x, fy - y
        if abs(rx) > 3.0 or abs(ry) > 3.0:
            continue
        d = max(math.hypot(rx, ry), 1e-6)
        ours = (vx * rx + vy * ry) / d
        if kind == PARTNER:
            gap = _square_to_disc(rx, ry, yaw, half, others[j, 5])
            closing = closing_speed(rx, ry, vx, vy, others[j, 3], others[j, 4])
            if hard_partner_hit(gap, closing, ours, P.partner_hard_mps) and (
                    ours >= P.partner_share * closing):  # fmt: skip
                room = min(room, gap - TOUCH)
            continue
        if ours < max(-(others[j, 3] * rx + others[j, 4] * ry) / d, 0.1):
            continue
        gap = _square_to_disc(rx, ry, yaw, half, others[j, 5])
        if kind == PINNED:
            room = min(room, gap - (gaps0[j] - 0.01))
        elif _protected(P, x, y, half, fx, fy, others[j, 5]):
            room = min(room, gap - P.foul_gap)
    return room


@njit
def _near(F, P, b, near):
    reach = b.vmax * P.horizon_s + 2.0 * b.half + 0.5
    n = 0
    for k in range(F.poly_n.shape[0]):
        lo_x = hi_x = F.poly_v[k, 0, 0]
        lo_y = hi_y = F.poly_v[k, 0, 1]
        for v in range(F.poly_n[k]):
            lo_x, hi_x = min(lo_x, F.poly_v[k, v, 0]), max(hi_x, F.poly_v[k, v, 0])
            lo_y, hi_y = min(lo_y, F.poly_v[k, v, 1]), max(hi_y, F.poly_v[k, v, 1])
        dx = max(lo_x - b.x, b.x - hi_x, 0.0)
        dy = max(lo_y - b.y, b.y - hi_y, 0.0)
        if math.hypot(dx, dy) < reach and n < MAX_NEAR:
            near[n] = k
            n += 1
    if F.bump_mps <= 0.0:
        for z in range(F.zone_n.shape[0]):
            lo_x, hi_x = F.zone_v[z, :, 0].min(), F.zone_v[z, :, 0].max()
            lo_y, hi_y = F.zone_v[z, :, 1].min(), F.zone_v[z, :, 1].max()
            dx = max(lo_x - b.x, b.x - hi_x, 0.0)
            dy = max(lo_y - b.y, b.y - hi_y, 0.0)
            if math.hypot(dx, dy) < reach and n < MAX_NEAR:
                near[n] = F.poly_n.shape[0] + z
                n += 1
    return n


@njit
def _gap(F, x, y, yaw, half, near, n_near, others, n_oth, ox, oy):
    """Gap to the nearest structure, bump our robot may not cross, or parked robot among
    `others`. `near` lists obstacles by index, then such bumps after them."""
    g = boundary_gap(F, x, y, yaw, half)
    count = F.poly_n.shape[0]
    for k in range(n_near):
        if near[k] < count:
            g = min(g, obstacle_gap(F, near[k], x, y, yaw, half))
        else:
            g = min(g, zone_gap(F, near[k] - count, x, y, yaw, half))
    for j in range(n_oth):
        if others[j, 0] != PARKED_ROBOT:
            continue
        rx, ry = ox + others[j, 1] - x, oy + others[j, 2] - y
        if abs(rx) < 3.0 and abs(ry) < 3.0:
            g = min(g, _square_to_disc(rx, ry, yaw, half, others[j, 5]))
    return g


@njit
def _wheels(P, b, hist, az):
    """Wheel azimuths, which the observation leaves out: along each module's ground velocity
    when it rolls, else along the newest command."""
    c, s = math.cos(b.yaw), math.sin(b.yaw)
    bx, by = c * b.vx + s * b.vy, -s * b.vx + c * b.vy
    ux, uy = c * hist[0, 0] + s * hist[0, 1], -s * hist[0, 0] + c * hist[0, 1]
    r = P.module_offset
    for i in range(4):
        rx = r if i < 2 else -r
        ry = r if i % 2 == 0 else -r
        mx, my = bx - b.w * ry, by + b.w * rx
        if math.hypot(mx, my) < 0.1:
            mx, my = ux - hist[0, 2] * ry, uy + hist[0, 2] * rx
        az[i] = math.atan2(my, mx) if math.hypot(mx, my) > 1e-6 else 0.0


@njit
def _steer_wheels(P, b, hist, st, work):
    """Carry the wheel azimuths through the decision just past: they turn toward whatever
    command was arriving then, whatever the robot did. Rolling wheels then pull them toward
    their own ground velocity, since the delay is only assumed."""
    c, s = math.cos(b.yaw), math.sin(b.yaw)
    ticks = int(round(P.period / TICK))
    plant = _plant(P, b)
    for k in range(ticks):
        t = -P.period + k * TICK
        j = min(max(int(math.ceil((P.latency_s - t) / P.period - 1e-9)) - 1, 0), HISTORY - 1)
        ex, ey = hist[j, 0], hist[j, 1]
        body_accel_into(plant, P.module_offset, TICK, c * ex + s * ey, -s * ex + c * ey,
                        hist[j, 2], 0.0, 0.0, 0.0, st.az, work)  # fmt: skip
    bx, by = c * b.vx + s * b.vy, -s * b.vx + c * b.vy
    r = P.module_offset
    for i in range(4):
        rx = r if i < 2 else -r
        ry = r if i % 2 == 0 else -r
        mx, my = bx - b.w * ry, by + b.w * rx
        err = wrap(math.atan2(my, mx) - st.az[i])
        if abs(err) > 0.5 * math.pi:
            err = wrap(err + math.pi)
        st.az[i] = wrap(st.az[i] + 0.3 * min(math.hypot(mx, my), 1.0) * err)


@njit
def _apart(a, b):
    """Largest difference between two sets of wheel azimuths, a wheel and its reverse alike."""
    d = 0.0
    for i in range(4):
        e = wrap(a[i] - b[i])
        d = max(d, min(abs(e), math.pi - abs(e)))
    return d


@njit
def _track_wheels(P, b, hist, st, work, bumped):
    """Carry every hypothesis through the decision just past from what was seen then, and add
    how far its velocity now misses the one seen. Unless `bumped`, by which any would miss,
    a misfitting best starts them over."""
    W = P.plant
    ticks = int(round(P.period / TICK))
    least = np.full(WHEEL_DELAYS, 1e18)
    for h in range(N_HYP):
        d = h // WHEEL_STARTS
        f = d / (WHEEL_DELAYS - 1)
        latency = P.latency_min_s + (P.latency_s - P.latency_min_s) * f
        steer = STEER_RANGE[1] - (STEER_RANGE[1] - STEER_RANGE[0]) * f
        plant = (W[0], W[1], b.a0, W[3], steer, W[5], W[6], W[7])
        s = (0.0, 0.0, st.seen[0], st.seen[1], st.seen[2], st.seen[3])
        az = st.hyp_az[h]
        for k in range(ticks):
            t = -P.period + k * TICK
            j = min(max(int(math.ceil((latency - t) / P.period - 1e-9)) - 1, 0), HISTORY - 1)
            s = _advance(plant, P, TICK, hist[j, 0], hist[j, 1], hist[j, 2], s, az, work)
        miss = (s[3] - b.vx) ** 2 + (s[4] - b.vy) ** 2 + (0.3 * (s[5] - b.w)) ** 2
        st.hyp_err[h] = P.wheel_memory * st.hyp_err[h] + miss
        least[d] = min(least[d], miss)
    if not bumped:
        for d in range(WHEEL_DELAYS):
            st.delay_err[d] = P.delay_memory * st.delay_err[d] + least[d]
    best = np.argmin(st.hyp_err)
    if st.hyp_err[best] > P.wheel_lost and not bumped:
        _seed_wheels(P, b, hist, st, st.hyp_az[best].copy())


@njit
def _bumped(P, o, b):
    """Whether another robot is close enough to be pushing ours."""
    for r in range(MAX_ROBOTS - 1):
        q = OBS_TRACKS + r * TRACK_SIZE
        if o[q] < 0.5:
            continue
        rx, ry = o[q + 1] * TARGET_SCALE, o[q + 2] * TARGET_SCALE
        if _square_to_disc(rx, ry, b.yaw, b.half, P.robot_radius + o[q + 8]) < BUMP_GAP:
            return True
    return False


@njit
def _seed_wheels(P, b, hist, st, base):
    """Hypotheses with the wheels anywhere: turned 0 to 150 degrees from `base`, or along the
    motion, each with every delay."""
    along = np.empty(4)
    _wheels(P, b, hist, along)
    for h in range(N_HYP):
        m = h % WHEEL_STARTS
        if m < WHEEL_STARTS - 1:
            st.hyp_az[h, :] = base + m * math.pi / (WHEEL_STARTS - 1)
        else:
            st.hyp_az[h, :] = along
        st.hyp_err[h] = 0.0


@njit
def _turns_square(P, b, hist, cmd, az):
    """Whether a command that may still reach the wheels, `cmd` last, turns some wheel to
    within `wheel_square` of square to where it points before: `az` for the first."""
    c, s = math.cos(b.yaw), math.sin(b.yaw)
    r = P.module_offset
    prev = az.copy()
    late = min(int(math.ceil(P.latency_s / P.period - 1e-9)), HISTORY)
    for j in range(late - 1, -2, -1):
        ex, ey, ew = (cmd[0], cmd[1], cmd[2]) if j < 0 else (hist[j, 0], hist[j, 1], hist[j, 2])
        ux, uy = c * ex + s * ey, -s * ex + c * ey
        for i in range(4):
            rx = r if i < 2 else -r
            ry = r if i % 2 == 0 else -r
            mx, my = ux - ew * ry, uy + ew * rx
            aim = math.atan2(my, mx)
            d = abs(wrap(aim - prev[i]))
            if min(d, math.pi - d) > 0.5 * math.pi - P.wheel_square and (
                    math.hypot(mx, my) > P.wheel_lurch):  # fmt: skip
                return True
            prev[i] = aim
    return False


@njit
def _wheel_guesses(P, st, out):
    """The likely wheel angle sets to roll out into `out[:3]`, the likeliest first, and how many:
    with `track_wheels`, the likeliest hypothesis and those still about as likely that differ
    most from the ones taken; else the estimate, and while it is a guess, it turned 60 degrees
    either way."""
    if not P.track_wheels:
        n = 3 if st.known < P.wheels_s else 1
        for k in range(n):
            for i in range(4):
                out[k, i] = st.az[i] + (0.0, 1.0, -1.0)[k] * math.pi / 3.0
        return n
    best = 0
    for h in range(N_HYP):
        if st.hyp_err[h] < st.hyp_err[best]:
            best = h
    out[0] = st.hyp_az[best]
    st.az[:] = out[0]
    limit = st.hyp_err[best] + P.wheel_doubt
    n = 1
    while n < 3:
        far, pick = 0.0, -1
        for h in range(N_HYP):
            if st.hyp_err[h] > limit:
                continue
            d = 1e9
            for g in range(n):
                d = min(d, _apart(out[g], st.hyp_az[h]))
            if d > far:
                far, pick = d, h
        if far < WHEEL_APART:
            break
        out[n] = st.hyp_az[pick]
        n += 1
    return n


@njit
def _update_wheels(P, b, hist, st, work, guesses, bumped):
    """Bring the wheel angle estimate up to this decision; the sets to roll out into
    `guesses` (N_GUESSES, 4), the count of likely ones into `st.guesses`."""
    if st.wheels:
        if P.track_wheels:
            _track_wheels(P, b, hist, st, work, bumped)
        else:
            _steer_wheels(P, b, hist, st, work)
        st.known += P.period
    else:
        _wheels(P, b, hist, st.az)
        st.wheels, st.known = 1, 0.0
        if P.track_wheels:
            _seed_wheels(P, b, hist, st, np.zeros(4))
            st.delay_err[:] = 0.0
    st.longest = P.latency_s
    if P.track_wheels and P.short_latency_s > 0.0 and (
            st.delay_err[WHEEL_DELAYS - 1] > st.delay_err.min() + P.delay_doubt):  # fmt: skip
        st.longest = P.short_latency_s
    st.seen[0], st.seen[1], st.seen[2], st.seen[3] = b.yaw, b.vx, b.vy, b.w
    st.guesses = _wheel_guesses(P, st, guesses)
    for i in range(4):
        guesses[N_GUESSES - 2, i] = guesses[0, i] + P.wheel_straddle
        guesses[N_GUESSES - 1, i] = guesses[0, i] - P.wheel_straddle


@njit
def _slack(F, P, b, cmd, hist, az0, near, n_near, others, n_oth, gaps0, gap0, work, lead, cut,
           st):  # fmt: skip
    """`_slack_at` for the shortest and the longest delay assumed, and for each of the
    `st.guesses` wheel angle sets in `az0` (N_GUESSES, 4), and the two straddling the first
    where `_turns_square`. Below `cut`, any value below it. `lead` (N_LEADS, LEAD_SIZE) is
    filled as needed by `_lead`, and holds for one decision."""
    worst = 1e9
    n = st.guesses
    turns = n + (2 if P.track_wheels and _turns_square(P, b, hist, cmd, az0[0]) else 0)
    first = int(lead[0, LEAD_FIRST])
    for q in range(2 * turns):
        r = (first + q) % (2 * turns)
        li, k = r // turns, r % turns
        g = k if k < n else N_GUESSES - 2 + k - n
        latency = P.latency_min_s if li == 0 else st.longest
        row = lead[N_GUESSES * li + g]
        if row[LEAD_K] < 0.0:
            row[LEAD_AZ:LEAD_STATE] = az0[g]
            _lead(P, b, hist, work, latency, row)
        worst = min(worst, _slack_at(F, P, b, cmd, row, near, n_near, others, n_oth, gaps0,
                                     gap0, work, cut, latency))  # fmt: skip
        if worst < cut:
            # The order of the rollouts changes only how soon a failure shows, so the one
            # that showed the last goes first.
            lead[0, LEAD_FIRST] = r
            return worst
    return worst


@njit
def _advance(plant, P, dt, ex, ey, ew, s, az, work):
    """One rollout step of state `s` (x, y, yaw, vx, vy, w) under command (ex, ey, ew)."""
    x, y, yaw, vx, vy, w = s
    c, sn = math.cos(yaw), math.sin(yaw)
    ax, ay, alpha = body_accel_into(
        plant, P.module_offset, dt, c * ex + sn * ey, -sn * ex + c * ey, ew,
        c * vx + sn * vy, -sn * vx + c * vy, w, az, work,
    )  # fmt: skip
    vx += (c * ax - sn * ay) * dt
    vy += (sn * ax + c * ay) * dt
    w += alpha * dt
    x += vx * dt
    y += vy * dt
    yaw += w * dt
    return x, y, yaw, vx, vy, w


@njit
def _plant(P, b):
    return (P.plant[0], P.plant[1], b.a0, P.plant[3], P.plant[4], P.plant[5], P.plant[6],
            P.plant[7])  # fmt: skip


@njit
def _lead(P, b, hist, work, latency, row):
    """Fill `row` with the rollout through the commands already on their way, which every
    candidate shares: the steps taken, then the wheel azimuths and the state after them.
    `row[LEAD_AZ:LEAD_STATE]` holds the azimuths to start from."""
    plant = _plant(P, b)
    az = row[LEAD_AZ:LEAD_STATE].copy()
    s = (b.x, b.y, b.yaw, b.vx, b.vy, b.w)
    sub = int(P.substeps)
    dt = P.step_s / sub
    steps = int(round(P.horizon_s / P.step_s)) * sub
    k = 0
    while k < steps and k * dt < latency - 1e-9:
        t = k * dt
        j = min(int(math.ceil((latency - t) / P.period - 1e-9)) - 1, HISTORY - 1)
        s = _advance(plant, P, dt, hist[j, 0], hist[j, 1], hist[j, 2], s, az, work)
        k += 1
    row[LEAD_K] = k
    row[LEAD_AZ:LEAD_STATE] = az
    for i in range(6):
        row[LEAD_STATE + i] = s[i]


@njit
def _slack_at(F, P, b, cmd, row, near, n_near, others, n_oth, gaps0, gap0, work, cut,
              latency):  # fmt: skip
    """Least room left, in m beyond the margin, to a structure, a parked robot or a likely foul
    along the plan: the commands on their way (`row`, from `_lead`), `cmd` for a decision, then
    braking. Only from when `cmd` arrives, since nothing can change what happens before.
    Negative means it fails. It returns as soon as the room falls below `cut`, with a value
    below `cut` that need not be the least."""
    plant = _plant(P, b)
    k0 = int(row[LEAD_K])
    az = row[LEAD_AZ:LEAD_STATE].copy()
    s = (row[LEAD_STATE], row[LEAD_STATE + 1], row[LEAD_STATE + 2], row[LEAD_STATE + 3],
         row[LEAD_STATE + 4], row[LEAD_STATE + 5])  # fmt: skip
    sub = int(P.substeps)
    dt = P.step_s / sub
    steps = int(round(P.horizon_s / P.step_s)) * sub
    hold_until = latency + P.hold_s
    floor = gap0 - 0.03
    worst = 1e9
    for k in range(max(k0 - 1, 0), steps):
        t = k * dt
        if k >= k0:
            if t < hold_until - 1e-9:
                ex, ey, ew = cmd[0], cmd[1], cmd[2]
            else:
                speed = math.hypot(s[3], s[4])
                if speed < 0.03 and abs(s[5]) < 0.05:
                    break
                ex, ey, ew = CREEP * s[3] / speed, CREEP * s[4] / speed, 0.0
            s = _advance(plant, P, dt, ex, ey, ew, s, az, work)
        if t + dt < latency - 1e-9 or (k >= k0 and (k + 1) % sub):
            continue
        x, y, yaw, vx, vy, _ = s
        need = P.margin + P.margin_growth * (t + dt) + P.headway_s * math.hypot(vx, vy)
        if _on_lanes(F, x, y) and abs(_off_square(yaw)) <= P.lane_square:
            need = min(need, P.lane_margin, gap0 - P.lane_creep)
        else:
            need = min(need, floor)
        room = _gap(F, x, y, yaw, b.half, near, n_near, others, n_oth, b.x, b.y) - need
        if n_oth:
            room = min(room, _foul_room(P, others, n_oth, x, y, yaw, b.half, vx, vy, t + dt,
                                        b.x, b.y, gaps0))  # fmt: skip
        worst = min(worst, room)
        if worst < cut:
            break
    return worst


@njit
def _in_lanes(F, x, y):
    for k in range(F.lane.shape[0]):  # noqa: SIM110  numba has no any()
        if in_lane_box(F, k, x, y):
            return True
    return False


@njit
def _off_square(yaw):
    return (yaw + 0.25 * math.pi) % (0.5 * math.pi) - 0.25 * math.pi


@njit
def _on_lanes(F, x, y):
    for k in range(F.lane.shape[0]):  # noqa: SIM110  numba has no any()
        if in_lane(F, k, x, y):
            return True
    return False


@njit
def _square_up(F, P, b, o, want):
    """On a lane, or driving into or past a passage, turn square to it, which is how the lane
    assumes it is driven; True if it does. Slow beside one, as when docking, it does not. Of
    the square headings it takes the nearest, or the one nearest the target's heading when the
    target is in the passage, since a square robot cannot turn round inside one."""
    ahead = P.lane_look_s
    moving = math.hypot(b.vx, b.vy) > P.lane_moving
    near = _in_lanes(F, b.x, b.y) or _in_lanes(F, b.x + b.vx * ahead, b.y + b.vy * ahead)
    if not (_on_lanes(F, b.x, b.y) or (moving and near)):
        return False
    top = min(P.lane_turn_max, P.max_omega)
    tx, ty = b.x + o[OBS_TARGET] * TARGET_SCALE, b.y + o[OBS_TARGET + 1] * TARGET_SCALE
    err = -_off_square(b.yaw)
    if _in_lanes(F, tx, ty):
        heading = b.yaw + math.atan2(o[OBS_TARGET_YAW + 1], o[OBS_TARGET_YAW])
        err = wrap(heading - _off_square(heading) - b.yaw)
    want[2] = clip(P.lane_turn * err, -top, top)
    return True


@njit
def _route_command(F, R, b, o):
    """The planner's global layer: along the route, slowing to stop at the target, keeping to
    the middle of a lane."""
    ux, uy = o[OBS_HINT], o[OBS_HINT + 1]
    leg = o[OBS_HINT + 2] * TARGET_SCALE
    tail = max(o[OBS_HINT + 3] * 10.0 - leg, 0.0)
    return _follow(F, R, b.x, b.y, b.vx, b.vy, b.x + ux * leg, b.y + uy * leg, tail, b.vmax)


@njit
def _normalize(P, b, a, out):
    ax, ay = clip(a[0], -1.0, 1.0), clip(a[1], -1.0, 1.0)
    size = max(math.hypot(ax, ay), 1.0)
    out[0], out[1] = ax / size * b.vmax, ay / size * b.vmax
    out[2] = clip(a[2], -1.0, 1.0) * P.max_omega


@njit
def _cause(F, P, b, want, others, n_oth, args, st):
    """What the driver's command would have run into: structures first, then parked robots,
    then partners."""
    hist, az, near, n_near, _, _, gaps0, gap0, work, lead = args
    if _slack(F, P, b, want, hist, az, near, n_near, others, 0, gaps0, gap0, work, lead, 0.0,
              st) < 0.0:  # fmt: skip
        return STRUCTURE
    some = others.copy()
    some_gaps = gaps0.copy()
    for kind, cause in ((PARKED_ROBOT, PARKED_CAUSE), (PARTNER, PARTNER_CAUSE)):
        k = 0
        for j in range(n_oth):
            if others[j, 0] == kind:
                some[k], some_gaps[k] = others[j], gaps0[j]
                k += 1
        if k and _slack(F, P, b, want, hist, az, near, n_near, some, k, some_gaps, gap0, work,
                        lead, 0.0, st) < 0.0:  # fmt: skip
            return cause
    return FOUL


@njit
def _square_yaw(F, b):
    """The heading nearest ours that squares our bumpers to the nearest edge of the field, and
    that edge's index."""
    best, ang, at = 1e18, 0.0, 0
    for k in range(F.edges.shape[0]):
        x0, y0 = F.edges[k, 0], F.edges[k, 1]
        dx, dy = F.edges[k, 2] - x0, F.edges[k, 3] - y0
        t = clip(((b.x - x0) * dx + (b.y - y0) * dy) / max(dx * dx + dy * dy, 1e-12), 0.0, 1.0)
        d = math.hypot(x0 + t * dx - b.x, y0 + t * dy - b.y)
        if d < best:
            best, ang, at = d, math.atan2(dy, dx), k
    q = 0.5 * math.pi
    return ang + round((b.yaw - ang) / q) * q, at


@njit
def _same(a, b):
    """Bit for bit, since -0.0 turns a wheel otherwise than 0.0."""
    for i in range(3):
        if a[i] != b[i] or math.copysign(1.0, a[i]) != math.copysign(1.0, b[i]):
            return False
    return True


@njit
def _seen(cands, i, before):
    for j in before:  # noqa: SIM110  numba has no any()
        if _same(cands[i], cands[j]):
            return True
    return False


@njit
def _seen_at(cands, i, lo, hi):
    for j in range(lo, hi):
        if _same(cands[i], cands[j]):
            return j
    return -1


@njit
def _bits(v):
    n = 0
    while v:
        n += v & 1
        v >>= 1
    return n


@njit
def shield_one(F, P, R, o, a, st, out, planner):
    """Filter one normalized command `a` (3,) into `out`; returns the `Intervention`. `R` is
    the planner's parameters."""
    b = _body(F, o)
    if o[OBS_TIME] > 1.0 - 1e-6:
        st.last[:] = 0.0
        st.best_path = 1e9
        st.since_best = st.corrected = st.fallback = st.blocked = 0.0
        st.gave_up = st.wheels = st.recent = 0
        st.least_path = 1e9
        st.since_least = st.escalated = st.clear = 0.0
        st.own_clear = st.esc_since = st.hold = st.idle_s = 0.0
        st.esc_best = 1e9
    hist = np.empty((HISTORY, 3))
    _sent(P, o, b, hist)
    others = np.empty((MAX_ROBOTS, 6))
    n_oth = _others(P, o, others)
    gaps0 = np.empty(MAX_ROBOTS)
    for j in range(n_oth):
        gaps0[j] = _square_to_disc(others[j, 1], others[j, 2], b.yaw, b.half, others[j, 5])
    near = np.empty(MAX_NEAR, np.int64)
    n_near = _near(F, P, b, near)
    work = np.empty((5, 4))
    gap0 = _gap(F, b.x, b.y, b.yaw, b.half, near, n_near, others, n_oth, b.x, b.y)
    az = np.empty((N_GUESSES, 4))
    _update_wheels(P, b, hist, st, work, az, _bumped(P, o, b))

    path = o[OBS_HINT + 3] * 10.0
    if path < st.best_path - 0.3 or path > st.best_path + 1.0:
        st.best_path, st.since_best, st.corrected = path, 0.0, 0.0
    else:
        st.since_best += P.period
    if path < st.least_path - 0.3:
        st.least_path, st.since_least = path, 0.0
    else:
        st.since_least += P.period
    full = np.isfinite(planner[0])
    if full:
        rx, ry = planner[0] * b.vmax, planner[1] * b.vmax
    else:
        rx, ry = _route_command(F, R, b, o)
        if P.route_brake:
            rx, ry = _barrier(F, P, b, near, n_near, others, n_oth, rx, ry)
    to_target = math.atan2(o[OBS_TARGET_YAW + 1], o[OBS_TARGET_YAW])
    want = np.empty(3)
    _normalize(P, b, a, want)
    own = want.copy()
    idle = (math.hypot(own[0], own[1]) < P.still_idle * b.vmax
            and abs(own[2]) < P.still_idle * P.max_omega)  # fmt: skip
    st.idle_s = st.idle_s + P.period if idle else 0.0
    escalated = st.escalated > 0.0
    fallback = st.fallback > 0.0 or escalated
    if escalated:
        st.escalated += P.period
    elif fallback:
        st.fallback -= P.period
    if fallback:
        want[0], want[1] = rx, ry
        if escalated and full:
            want[2] = clip(planner[2], -1.0, 1.0) * P.max_omega
        elif escalated:
            near_end = path < 2.0 * P.finish_path
            want[2] = clip(P.turn_gain * to_target, -P.max_omega, P.max_omega) if near_end else 0.0
    squared = want.copy()
    square = F.lane.shape[0] > 0 and _square_up(F, P, b, o, squared)
    if P.square_driver or fallback:
        want[2] = squared[2]

    kind = FALLBACK if fallback else NONE
    st.gap = gap0
    st.cause = STUCK if fallback else NO_CAUSE
    lead = np.full((N_LEADS, LEAD_SIZE), -1.0)
    lead[0, LEAD_FIRST] = 0.0
    args = (hist, az, near, n_near, others, n_oth, gaps0, gap0, work, lead)
    counts = False
    if _slack(F, P, b, want, *args, 0.0, st) >= 0.0:
        chosen = want
        st.blocked = 0.0
        st.unsafe = 0
    else:
        if P.explain:
            st.cause = _cause(F, P, b, want, others, n_oth, args, st)
        elif P.structure_escalates:
            alone = _slack(F, P, b, want, hist, az, near, n_near, others, 0, gaps0, gap0, work,
                           lead, 0.0, st)  # fmt: skip
            st.cause = STRUCTURE if alone < 0.0 else NO_CAUSE
        cands = np.zeros((N_CANDIDATES, 3))
        kinds = np.zeros(N_CANDIDATES, np.int64)
        m = 0
        for f in SLOW:
            for spin in (1.0, 0.0):
                if f == 1.0 and spin == 1.0:
                    continue
                cands[m, 0], cands[m, 1], cands[m, 2] = want[0] * f, want[1] * f, want[2] * spin
                kinds[m] = SLOWED if f < 1.0 else STEERED
                m += 1
        speed = max(math.hypot(want[0], want[1]), 0.4 * b.vmax)
        base = math.atan2(want[1], want[0]) if math.hypot(want[0], want[1]) > 0.05 else (
            math.atan2(ry, rx))  # fmt: skip
        for turn in TURNS:
            for f in SPEEDS:
                cands[m, 0] = speed * f * math.cos(base + turn)
                cands[m, 1] = speed * f * math.sin(base + turn)
                cands[m, 2] = squared[2] if square else 0.0
                kinds[m] = STEERED
                m += 1
        cands[m, 0], cands[m, 1] = rx, ry
        kinds[m] = FALLBACK
        m += 1
        cands[m, 0], cands[m, 1], cands[m, 2] = 0.5 * rx, 0.5 * ry, 0.0
        kinds[m] = FALLBACK
        m += 1
        if P.turn_gain > 0.0:
            square, edge = _square_yaw(F, b)
            for err in (wrap(square - b.yaw), to_target):
                turn = clip(P.turn_gain * err, -P.max_omega, P.max_omega)
                for f in KEEP:
                    cands[m, 0], cands[m, 1], cands[m, 2] = want[0] * f, want[1] * f, turn
                    kinds[m] = STEERED
                    m += 1
                cands[m, 0] = RETREAT * b.vmax * F.edge_n[edge, 0]
                cands[m, 1] = RETREAT * b.vmax * F.edge_n[edge, 1]
                cands[m, 2] = turn
                kinds[m] = STEERED
                m += 1
        speed = math.hypot(b.vx, b.vy)
        if speed > 1e-3:
            cands[m, 0], cands[m, 1] = CREEP * b.vx / speed, CREEP * b.vy / speed
        kinds[m] = STOPPED
        m += 1
        cost = np.empty(m)
        ux, uy = o[OBS_HINT], o[OBS_HINT + 1]
        lx, ly = st.last[0] * b.vmax, st.last[1] * b.vmax
        for i in range(m):
            dev = math.hypot(cands[i, 0] - want[0], cands[i, 1] - want[1])
            steady = math.hypot(cands[i, 0] - lx, cands[i, 1] - ly)
            along = cands[i, 0] * ux + cands[i, 1] * uy
            spin = 0.3 * abs(cands[i, 2] - want[2]) / P.max_omega
            cost[i] = (dev + P.steady * steady - P.progress * along) / b.vmax + spin
            if kinds[i] == STOPPED:
                cost[i] += P.stop_cost
        order = np.argsort(cost)
        pick = -1
        for q in range(m):
            i = order[q]
            if _same(cands[i], want) or _seen(cands, i, order[:q]):
                continue
            if _slack(F, P, b, cands[i], *args, 0.0, st) >= 0.0:
                pick = i
                break
        safe = pick >= 0
        if not safe:
            best, pick = -1e18, m - 1
            rooms = np.empty(m)
            for i in range(m - 1, -1, -1):
                limit = best + 0.01
                j = _seen_at(cands, i, i + 1, m)
                if j >= 0:
                    room = rooms[j]
                else:
                    # Only a room above `limit` can win, so its rollouts stop at or below it.
                    room = _slack(F, P, b, cands[i], *args, np.nextafter(limit, np.inf), st)
                rooms[i] = room
                if room > limit:
                    best, pick = room, i
        chosen = cands[pick]
        kind = kinds[pick]
        st.unsafe = 0 if safe else 1
        st.blocked = 0.0 if safe else st.blocked + P.period
        if st.blocked >= P.give_up_s:
            st.gave_up = 1
        counts = not P.structure_escalates or st.cause == STRUCTURE
        if counts:
            st.corrected += P.period
    counts = counts and kind != NONE and not fallback
    st.recent = ((st.recent << 1) | counts) & ((1 << WINDOW) - 1)
    st.hold = max(st.hold - P.period, 0.0)
    stuck = st.since_best >= P.stuck_s and st.corrected >= 0.5 * st.since_best
    still = st.since_least >= P.escalate_still_s and (
        P.still_idle <= 0.0 or st.idle_s >= P.escalate_still_s)
    if escalated:
        st.clear = st.clear + P.period if kind == FALLBACK else 0.0
        if P.own_clear_s > 0.0 and not (idle and P.still_idle > 0.0):
            passes = _slack(F, P, b, own, *args, 0.0, st) >= 0.0
            st.own_clear = st.own_clear + P.period if passes else 0.0
        else:
            st.own_clear = 0.0
        if path < st.esc_best - 0.3:
            st.esc_best, st.esc_since = path, 0.0
        else:
            st.esc_since += P.period
        stalled = (P.planner_stall_s > 0.0 and st.esc_since >= P.planner_stall_s
                   and path >= P.finish_path)  # fmt: skip
        clear = st.clear >= P.clear_s and gap0 >= P.clear_gap
        own_clear = P.own_clear_s > 0.0 and st.own_clear >= P.own_clear_s
        if stalled or (st.escalated >= P.fallback_s and path >= P.finish_path
                       and (clear or own_clear)):  # fmt: skip
            st.escalated = st.clear = st.since_least = st.since_best = st.corrected = 0.0
            st.own_clear = 0.0
            st.recent = 0
            if stalled:
                st.hold = P.stall_hold_s
    elif P.escalate and not fallback and st.hold <= 0.0 and (
            stuck or still or _bits(st.recent) >= P.escalate_overrides):  # fmt: skip
        st.escalated, st.clear = 1e-9, 0.0
        st.since_best = st.corrected = 0.0
        st.own_clear, st.esc_best, st.esc_since = 0.0, path, 0.0
    elif not fallback and stuck and not (P.escalate and st.hold > 0.0):
        st.fallback = P.fallback_s
        st.since_best, st.corrected = 0.0, 0.0
    out[0], out[1] = chosen[0] / b.vmax, chosen[1] / b.vmax
    out[2] = chosen[2] / P.max_omega
    st.last[0], st.last[1], st.last[2] = out[0], out[1], out[2]
    st.kind = kind
    return kind


@njit
def _limit(ux, uy, nx, ny, room, vn_now, brake, latency):
    """Cut the velocity toward a surface `room` m away to what can still stop before it."""
    room -= max(vn_now, 0.0) * latency
    top = math.sqrt(2.0 * brake * max(room, 0.0))
    vn = ux * nx + uy * ny
    if vn > top:
        ux -= (vn - top) * nx
        uy -= (vn - top) * ny
    return ux, uy


@njit
def _barrier(F, P, b, near, n_near, others, n_oth, ux, uy):
    """(ux, uy) cut to what can stop before every nearby structure and parked robot."""
    brake = 0.8 * min(b.a0, P.cof * 9.81)
    c, s = math.cos(b.yaw), math.sin(b.yaw)
    for _ in range(3):
        for k in range(F.bound.shape[0]):
            nx, ny = F.bound[k, 0], F.bound[k, 1]
            reach = b.half * (abs(nx * c + ny * s) + abs(ny * c - nx * s))
            room = F.bound[k, 2] - nx * b.x - ny * b.y - reach - P.margin
            ux, uy = _limit(ux, uy, nx, ny, room, b.vx * nx + b.vy * ny, brake, P.latency_s)
        for q in range(n_near):
            if near[q] >= F.poly_n.shape[0]:
                continue
            dx, dy = closest_on_obstacle(F, near[q], b.x, b.y)
            d = max(math.hypot(dx, dy), 1e-6)
            nx, ny = dx / d, dy / d
            room = obstacle_gap(F, near[q], b.x, b.y, b.yaw, b.half) - P.margin
            ux, uy = _limit(ux, uy, nx, ny, room, b.vx * nx + b.vy * ny, brake, P.latency_s)
        for j in range(n_oth):
            if others[j, 0] != PARKED_ROBOT:
                continue
            rx, ry = others[j, 1], others[j, 2]
            d = max(math.hypot(rx, ry), 1e-6)
            nx, ny = rx / d, ry / d
            room = _square_to_disc(rx, ry, b.yaw, b.half, others[j, 5]) - P.margin
            ux, uy = _limit(ux, uy, nx, ny, room, b.vx * nx + b.vy * ny, brake, P.latency_s)
    return ux, uy


@njit
def barrier_one(F, P, o, a, st, out):
    """The alternative to `shield_one`: a barrier-function speed limit toward every nearby
    structure and parked robot, with no rollout."""
    b = _body(F, o)
    others = np.empty((MAX_ROBOTS, 6))
    n_oth = _others(P, o, others)
    near = np.empty(MAX_NEAR, np.int64)
    n_near = _near(F, P, b, near)
    want = np.empty(3)
    _normalize(P, b, a, want)
    ux, uy = _barrier(F, P, b, near, n_near, others, n_oth, want[0], want[1])
    before, after = math.hypot(want[0], want[1]), math.hypot(ux, uy)
    kind = NONE
    if math.hypot(ux - want[0], uy - want[1]) > 0.05:
        if after < 0.1:
            kind = STOPPED
        elif ux * want[0] + uy * want[1] > 0.985 * before * after:
            kind = SLOWED
        else:
            kind = STEERED
    out[0], out[1], out[2] = ux / b.vmax, uy / b.vmax, want[2] / P.max_omega
    st.last[0], st.last[1], st.last[2] = out[0], out[1], out[2]
    st.kind = kind
    return kind


@nb.njit(parallel=True, cache=True, error_model="numpy")
def _shield_batch(F, P, R, obs, actions, active, states, out, kinds, barrier, planner):
    for i in nb.prange(obs.shape[0]):
        if active[i] and barrier:
            kinds[i] = barrier_one(F, P, obs[i].astype(np.float64),
                                   actions[i].astype(np.float64), states[i], out[i])  # fmt: skip
        elif active[i]:
            kinds[i] = shield_one(F, P, R, obs[i].astype(np.float64), actions[i].astype(np.float64),
                                  states[i], out[i], planner[i].astype(np.float64))  # fmt: skip
        else:
            out[i] = 0.0
            kinds[i] = 0


@njit
def _shield_rows(F, P, R, obs, actions, active, states, out, kinds, barrier, planner):
    for i in range(obs.shape[0]):
        if active[i] and barrier:
            kinds[i] = barrier_one(F, P, obs[i].astype(np.float64),
                                   actions[i].astype(np.float64), states[i], out[i])  # fmt: skip
        elif active[i]:
            kinds[i] = shield_one(F, P, R, obs[i].astype(np.float64), actions[i].astype(np.float64),
                                  states[i], out[i], planner[i].astype(np.float64))  # fmt: skip
        else:
            out[i] = 0.0
            kinds[i] = 0


def fresh(n: int) -> np.ndarray:
    states = np.zeros(n, STATE)
    states["best_path"] = states["least_path"] = 1e9
    return states


class Shield:
    """One filter state per row of the batch; a row restarts by itself with its observation's
    task clock, as the planner's tracks do."""

    def __init__(
        self,
        field,
        config: ShieldConfig | None = None,
        *,
        period: float = 0.08,
        max_omega: float = EnvConfig().max_omega,
        barrier: bool = False,
        rules=None,
        mirrored: bool = False,
        team: int = 0,
    ):
        """`rules` is the game's `human_config.Rules`, for its protected zones; `mirrored` and
        `team` as in `human_config`: the field's symmetry and our alliance, 0 blue."""
        self.field = field
        self.barrier = barrier
        self.config = config or ShieldConfig()
        self.params = _params(self.config, period, max_omega, rules, mirrored, team, field)
        self.planner = planner_params(ARENA_BASELINE)
        self.states = np.zeros(0, STATE)

    def reset(self, n: int) -> None:
        self.states = fresh(n)

    def filter(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        active: np.ndarray | None = None,
        planner: np.ndarray | None = None,
        states: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """`planner` (N, 3), the planner's commands, takes the place of its route-following
        command where it is finite. `states` (N,) STATE, if given, is used and updated instead
        of the filter's own, as for a rollout."""
        n = len(obs)
        if states is None:
            if len(self.states) != n:
                self.reset(n)
            states = self.states
        out = np.zeros((n, 3), np.float32)
        kinds = np.zeros(n, np.int64)
        run = _shield_rows if n < 4 else _shield_batch
        run(
            self.field,
            self.params,
            self.planner,
            np.ascontiguousarray(obs, np.float32),
            np.ascontiguousarray(actions, np.float32),
            np.ones(n, bool) if active is None else np.asarray(active, bool),
            states,
            out,
            kinds,
            self.barrier,
            np.full((n, 3), np.nan, np.float32) if planner is None else planner.astype(np.float32),
        )
        return out, kinds
