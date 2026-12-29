"""The shared `Config` as the numba structures of `match_game`. No number of its own."""

from __future__ import annotations

import math

import numpy as np

from pwrdrive.config.models import Config, MatchRules, ShotPolicy
from pwrdrive.core import aiming, ballistics, fouls, strikes
from pwrdrive.core import model as core_model
from pwrdrive.core.fuel import FuelSystem
from pwrdrive.core.intake import PathGeometry
from pwrdrive.core.match import PAUSE_DURATION
from pwrdrive.dynamics import PowerParams, from_mechanism_config

from . import match_field as mf
from . import match_game as mg
from . import match_physics as mp

ALLIANCES = ("red", "blue")


def _path(points) -> mg.Path:
    g = PathGeometry(points)
    return mg.Path(
        points=np.array(g._pts), way=np.array(g._dir), cum=np.array(g._cum), length=float(g.length)
    )


def _ticks(seconds: float, least: int = 1) -> int:
    return max(least, int(round(seconds / mg.TICK)))


def stores_balls(config: Config, robot: int) -> bool:
    own = getattr(config, "stores_balls", None)
    return True if own is None else bool(own(robot))


def is_ours(config: Config, robot: int) -> bool:
    ours = getattr(config, "our_intake", None)
    return ours is not None and ours.on(robot)


def _intake(config: Config, field) -> mg.Intake:
    c, m = config.intake, config.mechanism
    path = _path(m.path_points)
    wall = mp.BALL_R + 0.02
    return mg.Intake(
        path=path, pitch=config.fuel.diameter, limit_store=m.path_capacity,
        limit_flow=int(getattr(config, "in_transit", m.path_capacity)),
        feed=path.length / max(m.transit_time, 1e-6),
        grab=core_model.INTAKE_RADIUS + mp.BALL_R + c.capture_reach,
        half=core_model.INTAKE_HALF_LEN, dwell=c.dwell_ticks, rate=c.capture_rate,
        v_good=c.capture_v_good, v_falloff=max(c.capture_v_falloff, 1e-6),
        rate_min=c.capture_rate_min, slow_v=max(c.jam_slow_v, 1e-6), slow_extra=c.jam_slow_extra,
        angle_power=c.capture_angle_power, angle_min_v=c.capture_angle_min_v,
        bounce_min_v=c.bounce_min_v, bounce_keep=1.0 - c.bounce_restitution,
        bounce_lat=c.bounce_lateral, bounce_lat_min=c.bounce_lateral_min, bounce_pop=c.bounce_pop,
        bounce_ticks=_ticks(c.bounce_cooldown_s), eject_ticks=c.extake_interval_ticks,
        eject_speed=c.extake_speed, eject_jitter=c.extake_jitter, eject_x=c.capture_center[0],
        x0=wall, x1=field.length - wall, y0=wall, y1=field.width - wall, jam_in=m.jam_intake_rate,
        jam_end=m.jam_end_rate, jam_shove=m.jam_shover_rate,
        restart=float(getattr(m, "restart_clog_rate", 0.0)),
    )  # fmt: skip


def _ours(config: Config, feed: float) -> mg.Ours:
    c = getattr(config, "our_intake", None)
    if c is None:
        way = _path(config.mechanism.path_points)
        return mg.Ours(way, *([0.0] * 10), 1.0, 0.0, 1.0)
    return mg.Ours(
        lane=_path(c.lane_points), half_width=c.half_width, throat_x=c.throat_x,
        throat_half=c.throat_half, grip_speed=c.grip_speed, lane_speed=c.lane_speed,
        turret_feed=float(feed if c.turret_feed is None else c.turret_feed),
        shift_speed=c.shift_speed, jam=c.jam_rate, jam_abreast=c.jam_rate_abreast,
        jam_end=c.jam_end_rate, jam_clear=c.jam_clear_s, roller_r=c.roller_radius,
        surface=c.surface_speed,
    )  # fmt: skip


def _arm(config: Config) -> mg.Arm:
    p = from_mechanism_config(config.mechanism)
    turn, centre, shift = mf.arm_joint(config)
    own = {k: float(getattr(p, k)) for k in mg.Arm._fields if hasattr(p, k)}
    return mg.Arm(**own, turn=turn, centre=centre, shift=shift)


def _shooter(config: Config) -> mg.Shooter:
    c, s, r = config.shooter, config.shooting, config.recirculation
    up = ballistics.LAUNCH_ELEVATION
    if not (s.enabled and c.enabled):
        raise ValueError("a match without a shooter, or with one that is always ready")
    return mg.Shooter(
        rpm_per_m=c.rpm_per_m, rpm_intercept=c.rpm_intercept, min_rpm=c.min_rpm, max_rpm=c.max_rpm,
        base_rpm=c.base_rpm, ramp=c.ramp_rpm_per_s, tau=c.spinup_tau, coast=c.coast_decay,
        follower=c.follower_loss_ratio, band=c.spunup_band_rpm, track_tau=c.track_tau,
        aim_tolerance=c.aim_tolerance, park=c.park_when_empty,
        wait=_ticks(1.0 / max(s.fire_rate, 1e-9)),
        handoff=s.handoff_z, processing=_ticks(r.processing_delay),
        eject_foul=s.policy is ShotPolicy.MISS_EJECT, exit_speed=r.exit_speed,
        exit_jitter=r.exit_speed_jitter, exit_lateral=r.exit_lateral_jitter,
        cos=math.cos(up), sin=math.sin(up), tan=math.tan(up),
        firm=aiming.FIRM, past=aiming.PAST, lowest=aiming.LOWEST,
    )  # fmt: skip


def _launch(config: Config) -> mg.Launch:
    """What a robot's shooter has of its own, by robot."""
    common, rows = config.shooter, []
    for i in range(max(config.num_robots, 1)):
        at = config.launch(i) if hasattr(config, "launch") else config.shooting
        own = at is not config.shooting
        c = at if own else common
        rows.append(
            (
                at.turret_offset, at.muzzle_radius, c.max_rate, c.max_accel if own else math.inf,
                c.ball_speed_loss, own and c.spinup_check.value == "burst",
                aiming._softest(config, at, i) if own else aiming.SOFTEST,
            )
        )  # fmt: skip
    offset, *rest, once, softest = zip(*rows, strict=True)
    return mg.Launch(
        np.array(offset, float), *(np.array(v, float) for v in rest), np.array(once, bool),
        np.array(softest, float),
    )  # fmt: skip


def _field(config: Config, field, parts: strikes.Parts) -> mg.Field:
    s, rp, r = config.shooting, config.robot_params, mp.BALL_R
    middle = np.array(field.center, float)
    hub = np.array([field.hub_opening_center(a, s.hub_opening_z)[:2] for a in ALLIANCES], float)
    exits = [field.hub_exits(a, r, config.recirculation.exit_inset) for a in ALLIANCES]
    solid = [
        (*e["center"], *e["half"][:2], 2.0 * e["half"][2])
        for key in ("hubs", "towers", "outposts") for e in field.raw.get(key, [])
    ]  # fmt: skip
    posts = field.raw["outposts"][:2]
    at = np.array([o["center"] for o in posts], float)
    chutes = [field.chute(k, r) for k in range(len(posts))]
    margin = config.fuel.out_of_bounds_margin
    return mg.Field(
        length=float(field.length), width=float(field.width), hub=hub, open_z=s.hub_opening_z,
        open_r=s.opening_radius, flat=field.opening_flats, parts=parts,
        exits=np.array([e[0] for e in exits]), exit_way=np.array([e[1] for e in exits]),
        zone=fouls.alliance_zones(field, config.match.rules is MatchRules.OLD),
        solid=np.array(solid, float), outpost=at,
        chute_at=np.array([c[0] for c in chutes]), chute_way=np.array([c[1] for c in chutes]),
        chute_of=np.array([ALLIANCES.index(str(o["alliance"])) for o in posts]),
        chute_r=config.chute.trigger_radius if config.chute.enabled else -1.0,
        chute_ticks=_ticks(config.chute.release_interval), middle=float(middle[0]),
        margin=margin if margin >= 0.0 else 1e9,
        bumper=np.array([rp.bumper_length / 2.0, rp.bumper_width / 2.0]),
    )  # fmt: skip


def rules(config: Config, parts: strikes.Parts) -> mg.Rules:
    field = core_model.load_field(config.field_file)
    m, p = config.mechanism, PowerParams()
    intake = _intake(config, field)
    v_ref, j_ref = config.breaking_hit
    return mg.Rules(
        intake=intake, ours=_ours(config, intake.feed), arm=_arm(config), shooter=_shooter(config),
        launch=_launch(config),
        field=_field(config, field, parts),
        power=mg.Power(
            roller=p.roller_i_a, inrush=p.roller_inrush_i_a, inrush_s=p.roller_inrush_s,
            index=p.index_i_a, setpoint=p.flywheel_setpoint_rpm, ramp=p.flywheel_ramp_rpm_s,
            tau=p.flywheel_tau, decay=p.flywheel_decay, loss=p.flywheel_shot_loss,
            limit=p.flywheel_i_limit_a, climber=p.climber_i_a * p.climber_duty,
            standing=p.standing_a, scale=p.scale,
        ),
        damage=mg.Damage(
            v_free=m.impact_v_free, v_ref=max(v_ref, m.impact_v_free + 1e-6),
            j_ref=j_ref, strikes=max(m.bump_strikes_to_destroy, 1e-6),
            strike_j=max(m.bump_strike_j_ref, 1e-6), mass=config.robot_params.mass,
        ),
        strict=config.match.strict_auto_lockout, old=config.match.rules is MatchRules.OLD,
        pause=0 if config.match.rules is MatchRules.OLD else _ticks(PAUSE_DURATION),
        fouls=fouls.rules(config, field),
    )  # fmt: skip


def game(w: int, n: int, balls: int) -> mg.Game:
    f, i, b = np.zeros, np.int64, bool
    shape = dict(
        tick=(i,), began=(i,), running=(b,), paused=(b,), clock=(i,), leader=(i,), fuel_auto=(i, 2),
        fuel_teleop=(i, 2), fouls=(i, 2), chute=(i, 2, balls), chute_n=(i, 2), chute_wait=(i, 2),
        trigger=(b,), cold=(b,), alliance=(i, n), human=(b, n), auto_idle=(b, n), stores=(b, n),
        ours=(b, n), fouled=(b, n), wrist=(float, n), wrist_v=(float, n), wrist_sp=(float, n),
        wrist_cmd=(float, n), wrist_dead=(float, n), path=(i, n, mg.PATH), path_n=(i, n),
        path_s=(float, n, mg.PATH), path_ds=(float, n, mg.PATH), path_state=(i, n, mg.PATH),
        path_off=(float, n, mg.PATH, 3), shover=(i, n), eject_wait=(i, n), dry=(i, n), left=(b, n),
        ran=(b, n), stopped=(b, n), rpm=(float, n, 2), rpm_set=(float, n), feeding=(b, n),
        turret=(float, n), turret_to=(float, n), turret_v=(float, n), azimuth=(float, n),
        fire_wait=(i, n), flywheel=(float, n), inrush=(float, n), damage=(float, n),
        episodes=(float, n, mg.EPISODES, 9),
        dwell=(np.int32, balls), dwell_by=(np.int8, balls), barred=(np.int32, balls),
        barred_by=(np.int8, balls), p0=(float, balls, 3), v0=(float, balls, 3),
        launched=(np.int32, balls),
        arrives=(np.int32, balls), returns=(np.int32, balls), shot_by=(np.int8, balls),
        counts=(b, balls), at_hub=(b, balls), strikes=(float, balls),
        hub=(np.int8, balls),
        rate=(float, n), scatter=(float, n), refuse=(float, n), perr=(float, n, 3),
        readied=(i, n), gauged=(b, n), gauge=(float, n, 4),
    )  # fmt: skip
    return mg.Game(**{k: f((w, *v[1:]), v[0]) for k, v in shape.items()})


class Staging(FuelSystem):
    """`FuelSystem.reset` with plain arrays in place of a MuJoCo model."""

    def __init__(self, config: Config, robots: int):
        self._config, self._field = config, core_model.load_field(config.field_file)
        self._n_robots, self._pool = robots, config.fuel.pool_size
        self._radius = config.fuel.diameter / 2.0
        self.state = np.zeros(self._pool, np.uint8)
        self.owner = np.zeros(self._pool, np.int16)
        self.pos = np.zeros((self._pool, 3))

    def _park_ball(self, data, ball):
        self.pos[ball] = core_model.parking_pos(ball)

    def _activate_ball(self, data, ball, pos, vel=None):
        self.pos[ball] = pos
