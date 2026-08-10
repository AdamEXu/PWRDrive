"""Tests for the flow-through mechanism + abstracted shooting (DESIGN §3.6, §3.7, §4;
mechanism rebuild).

The REAL FRC 4765 robot has no hopper and no shoot button: a ball intaked flows through the
"intestine" and AUTO-FIRES out the turret. Balls occasionally jam; intaking another ball
shoves the jammed chain through. This suite covers the rebuilt model:

  * transit auto-fire timing (a preload fires after one transit_time; no shoot input);
  * jam -> shove-through chain (incl. the shover jamming itself);
  * unclog (extake reverse-ejects the frontmost path ball);
  * invalid-position dribble-eject (out of zone -> low+slow out the turret, no foul/flight);
  * path capacity; preload = min(preload, path_capacity);
  * shot-validity matrix (zone x LOS x range) via a single FireRequest;
  * flight-time arrival math + recirculation (unchanged);
  * G407 foul path preserved for policy=miss_eject;
  * INTAKE_IMPACT emission with a staged two-robot hit + cumulative counter;
  * manual_fire (F-trigger gating) vs the default auto-fire;
  * AUTO phase gating / G403 / spawn validation (unchanged);
  * default auton collects-and-scores across seeds; determinism bit-exact; schema V4.
"""

from __future__ import annotations

import numpy as np

from pwrdrive.config.models import (
    Config,
    FuelConfig,
    MatchConfig,
    MechanismConfig,
    RecirculationConfig,
    RobotEntry,
    ShootingConfig,
    ShotPolicy,
)
from pwrdrive.core.fuel import FuelState
from pwrdrive.core.intake import FireRequest, PathState
from pwrdrive.core.match import TICK_DT
from pwrdrive.core.scoring import Alliance, FoulLevel
from pwrdrive.core.shooting import ShotResult
from pwrdrive.core.sim import STATE_SCHEMA_V6, WRIST_CMD_TOP, Controls, Sim

# --------------------------------------------------------------------------------------
# Fixtures / helpers
# --------------------------------------------------------------------------------------


def _blue_cfg(start_pose=(2.5, 4.0, 0.0), shooting=None, mechanism=None, seed=0, control="idle"):
    """A one-robot blue config; robot starts inside the blue ALLIANCE ZONE by default."""
    return Config(
        seed=seed,
        robots=(RobotEntry(name="b0", alliance="blue", control=control, start_pose=start_pose),),
        shooting=shooting or ShootingConfig(),
        mechanism=mechanism or MechanismConfig(),
    )


def _count(state, fuel_state):
    return int((state.fuel_state == int(fuel_state)).sum())


def _fire_front(sim, robot=0, shoot=None, ready=True):
    """Force the front path ball to fire THIS tick by issuing a FireRequest directly to the
    ShootingSystem (bypasses the transit timer so validity can be exercised in one tick).
    Returns the ShotResult reported for ``robot`` (NONE if no request produced an event).

    ``ready`` re-arms the flywheel/turret to the current pose first, so these cases test
    POSITION validity alone; the mechanism gates have their own tests below."""
    if not sim._fuel.hoppers[robot]:
        return ShotResult.NONE
    if ready:
        sim._shooting.arm(sim._robot_pose4(), np.ones(sim._n, dtype=np.int64))
    ball = sim._fuel.hoppers[robot][0]
    n = sim._n
    shoot_arr = np.zeros(n, dtype=bool) if shoot is None else np.asarray(shoot, dtype=bool)
    events = sim._shooting.tick(
        sim._data,
        0,
        sim._robot_pose4(),
        [FireRequest(robot=robot, ball=int(ball))],
        shoot_arr,
        sim._fsm,
        sim._rng_shooting,
    )
    for e in events:
        if e.robot == robot and e.kind in {r.value for r in ShotResult}:
            return ShotResult(e.kind)
    return ShotResult.NONE


# --------------------------------------------------------------------------------------
# Transit auto-fire timing
# --------------------------------------------------------------------------------------


def test_preload_auto_fires_after_transit_no_shoot_input():
    """A preload fires out the turret after ~one transit_time with NO shoot input (there is
    no shoot button — the flow-through mechanism auto-fires). It lands as AUTO fuel."""
    # Spawn moved (2.5 -> 3.5) toward the hub for the CAD field geometry: the HUB
    # shifted ~0.6 m toward field center (blue hub center now x=4.626), lengthening the
    # turret->hub flight so the auto-fired ball no longer ARRIVED (and scored) inside
    # this test's 89-tick window from the old x=2.5. x=3.5 keeps the bumper in-zone
    # (x_max 3.957 < 4.0033) and restores a short enough flight to score within window.
    sim = Sim(_blue_cfg(start_pose=(3.5, 4.0345, 0.0), mechanism=MechanismConfig(transit_time=0.6)))
    s = sim.reset(0)
    sim.start_match()
    start = int(s.robot_hopper[0])
    assert start == sim.config.effective_preload  # clamped preload in the path.
    transit_ticks = max(1, int(round(0.6 / TICK_DT)))
    # Before transit completes, nothing has left the path.
    for _ in range(transit_ticks - 1):
        s = sim.step(Controls.zeros(1))
    assert int(s.robot_hopper[0]) == start, "ball fired before transit completed"
    # After transit completes, the front ball auto-fires (path count drops).
    for _ in range(60):
        s = sim.step(Controls.zeros(1))
    assert int(s.robot_hopper[0]) < start, "front ball did not auto-fire after transit"
    assert int(s.match.auto_fuel[1]) >= 1  # BLUE scored AUTO fuel from the auto-fire.


def test_all_preloads_auto_fire_and_score():
    """All clamped preloads flow through and auto-fire from an in-zone hold, scoring AUTO
    fuel — no shoot control anywhere in the loop."""
    sim = Sim(_blue_cfg())
    sim.reset(0)
    sim.start_match()
    for _ in range(200):
        s = sim.step(Controls.zeros(1))
    assert int(s.robot_hopper[0]) == 0  # path drained.
    assert int(s.match.auto_fuel[1]) == sim.config.effective_preload


# --------------------------------------------------------------------------------------
# Shot-validity matrix (via a forced FireRequest)
# --------------------------------------------------------------------------------------


def test_valid_shot_in_zone_los_clear_fires():
    """In own zone, LOS clear, path non-empty -> a fire request FIRES (ball in flight)."""
    sim = Sim(_blue_cfg())
    sim.reset(0)
    sim.start_match()
    assert _fire_front(sim) is ShotResult.FIRED


def test_out_of_zone_dribbles_by_default():
    """Out of the alliance zone (neutral zone) a ready ball DRIBBLE-EJECTS by default
    (eject_invalid=True) — low+slow out the turret, NO flight, NO foul (the net blocks the
    launch; the driver keeps collecting)."""
    sim = Sim(_blue_cfg(start_pose=(8.0, 4.0, 0.0)))  # field center, neutral zone.
    sim.reset(0)
    sim.start_match()
    pose4 = sim._robot_pose4()
    assert not sim._shooting._bumper_in_alliance_zone(pose4, 0)
    n_in_play0 = _count(sim.state(), FuelState.IN_PLAY)
    assert _fire_front(sim) is ShotResult.DRIBBLE
    # The ball rejoined IN_PLAY (dribbled out), not IN_FLIGHT.
    s = sim.state()
    assert _count(s, FuelState.IN_PLAY) == n_in_play0 + 1
    assert sim._shooting.in_flight_count == 0
    # No foul under the default (refuse) policy.
    assert len(sim._fsm.score.scores[Alliance.RED].foul_credits) == 0


def test_out_of_zone_holds_when_eject_invalid_false():
    """With mechanism.eject_invalid=False an invalid ready ball HOLDS at the path end (waits
    for the shot to become valid) instead of dribbling."""
    sim = Sim(
        _blue_cfg(start_pose=(8.0, 4.0, 0.0), mechanism=MechanismConfig(eject_invalid=False))
    )
    sim.reset(0)
    sim.start_match()
    path0 = int(sim.state().robot_hopper[0])
    assert _fire_front(sim) is ShotResult.HELD
    assert int(sim.state().robot_hopper[0]) == path0  # ball stayed in the path.


def test_out_of_range_dribbles():
    """In-zone but beyond max_range -> invalid -> dribble (default eject_invalid)."""
    # Spawn moved (0.6, 4.0) -> (2.0, 6.0) for the CAD field geometry. The old spawn hugged
    # the blue wall and now overlaps the tower_blue structure (x up to 1.144, y[3.13, 4.37]),
    # which ejected the robot off-field at reset. (2.0, 6.0) is clear of the tower, still
    # in-zone (bumper partially in blue ALLIANCE ZONE), and its turret->hub distance (3.6 m)
    # is still comfortably beyond max_range=1.0 — so the test still exercises the in-zone,
    # out-of-range -> dribble path.
    sim = Sim(_blue_cfg(start_pose=(2.0, 6.0, 0.0), shooting=ShootingConfig(max_range=1.0)))
    sim.reset(0)
    sim.start_match()
    pose4 = sim._robot_pose4()
    assert sim._shooting._bumper_in_alliance_zone(pose4, 0)
    assert sim._shooting._turret_distance_to_hub(pose4, 0) > 1.0
    assert _fire_front(sim) is ShotResult.DRIBBLE


def test_los_blocked_by_other_robot_dribbles():
    """A robot on the turret->hub line blocks LOS -> invalid -> dribble (default policy)."""
    cfg = Config(
        seed=0,
        robots=(
            RobotEntry(name="b0", alliance="blue", control="idle", start_pose=(2.5, 4.0345, 0.0)),
            RobotEntry(name="b1", alliance="blue", control="idle", start_pose=(3.3, 4.0345, 0.0)),
        ),
    )
    sim = Sim(cfg)
    sim.reset(0)
    sim.start_match()
    pose4 = sim._robot_pose4()
    assert not sim._shooting._los_clear(sim._data, pose4, 0)
    assert _fire_front(sim, robot=0) is ShotResult.DRIBBLE


def test_los_clear_when_disabled():
    """LOS check disabled -> a blocking robot no longer matters (real robot code has no LOS
    gate, robot_code.md §9): a fire request FIRES."""
    cfg = Config(
        seed=0,
        robots=(
            RobotEntry(name="b0", alliance="blue", control="idle", start_pose=(2.5, 4.0345, 0.0)),
            RobotEntry(name="b1", alliance="blue", control="idle", start_pose=(3.3, 4.0345, 0.0)),
        ),
        shooting=ShootingConfig(los_check=False),
    )
    sim = Sim(cfg)
    sim.reset(0)
    sim.start_match()
    assert sim._shooting._los_clear(sim._data, sim._robot_pose4(), 0)
    assert _fire_front(sim, robot=0) is ShotResult.FIRED


# --------------------------------------------------------------------------------------
# manual_fire gate
# --------------------------------------------------------------------------------------


def test_manual_fire_holds_until_trigger():
    """With shooting.manual_fire=True a ready ball HOLDS until Controls.shoot is asserted."""
    sim = Sim(_blue_cfg(shooting=ShootingConfig(manual_fire=True)))
    sim.reset(0)
    sim.start_match()
    # No trigger: the ready front ball is held.
    assert _fire_front(sim, shoot=[False]) is ShotResult.HELD
    # Trigger asserted: it fires.
    assert _fire_front(sim, shoot=[True]) is ShotResult.FIRED


def test_manual_fire_full_loop_needs_trigger():
    """End-to-end: with manual_fire, holding no trigger through AUTO scores nothing; the path
    stays full (nothing auto-fired). (Contrast test_all_preloads_auto_fire_and_score.)"""
    sim = Sim(_blue_cfg(shooting=ShootingConfig(manual_fire=True)))
    s = sim.reset(0)
    sim.start_match()
    start = int(s.robot_hopper[0])
    for _ in range(200):
        s = sim.step(Controls.zeros(1))  # shoot flag never set.
    assert int(s.robot_hopper[0]) == start  # nothing fired.
    assert int(s.match.auto_fuel[1]) == 0


# --------------------------------------------------------------------------------------
# Jams + shove-through
# --------------------------------------------------------------------------------------


def test_jam_at_capture_blocks_then_shove_clears():
    """A ball that jams in the intake blocks the path; intaking ANOTHER ball shoves the
    jammed ball through (it fires), with a chance the shover jams itself. Forced with jam
    rates = 1.0 (jam every ball) then a shove path.

    Setup: a robot in its own zone, path forced to jam-at-intake on capture. After two
    captures the front is jammed and the second ball is behind it; the shove releases the
    front (it fires), and the shover jams (jam_shover_rate=1.0)."""
    # Deterministic jams: everything jams at intake; the shover always jams itself too.
    # jam_intake_rate=0 (the second/shover ball stays MOVING so it CAN jam itself on the
    # shove); jam_shover_rate=1.0 so the shover deterministically jams after shoving.
    mech = MechanismConfig(
        path_capacity=3,
        transit_time=0.2,
        jam_intake_rate=0.0,
        jam_end_rate=0.0,
        jam_shover_rate=1.0,
        shove_interval_ticks=1,
    )
    # preload=0 so the path starts empty (we stage the jam chain by hand).
    cfg = Config(
        seed=0,
        robots=(
            RobotEntry(name="b0", alliance="blue", control="idle", start_pose=(2.5, 4.0, 0.0)),
        ),
        fuel=FuelConfig(preload=0),
        mechanism=mech,
    )
    sim = Sim(cfg)
    sim.reset(0)
    sim.start_match()
    fuel = sim.fuel
    intake = sim._intake
    data = sim._data
    enabled = np.ones(1, dtype=bool)
    # Manually stage two captures into the path so we control the jam chain precisely.
    ids = np.flatnonzero(fuel.state == int(FuelState.IN_PLAY))[:2]
    b0, b1 = int(ids[0]), int(ids[1])
    intake._capture_into_path(data, b0, 0, tick=0, rng=sim._rng)
    intake._capture_into_path(data, b1, 0, tick=0, rng=sim._rng)
    assert fuel.hoppers[0] == [b0, b1]
    # Force the FRONT ball to be jammed (as if it jammed at the intestine end), blocking the
    # path — nothing behind it can fire until it clears.
    from pwrdrive.core.intake import PathState as _PS

    intake._path_state[b0] = _PS.JAMMED_END
    intake._ready_tick.pop(b0, None)
    assert intake.jammed_count(0) == 1
    reqs_blocked = intake._collect_fire_requests(1, enabled)
    assert not reqs_blocked, "a jammed front ball must block the path (no fire)"
    # Advance transit once: the shove releases the front jammed ball (-> READY) and the
    # shover (b1, still MOVING) jams itself (jam_shover_rate=1.0).
    intake._advance_transit(0, tick=1, rng=sim._rng)
    assert intake.path_state(b0) is PathState.READY  # front was shoved through.
    assert intake.path_state(b1) is PathState.JAMMED_END  # shover jammed itself.
    # The released front ball fires this tick.
    reqs = intake._collect_fire_requests(2, enabled)
    assert reqs and reqs[0].ball == b0
    assert _fire_front(sim, robot=0) is ShotResult.FIRED


def test_jam_never_permanently_blocks_with_intake():
    """Adam: "nothing intaking another ball doesn't fix". Driving the pile with intake on,
    even with high jam rates, still eventually clears balls out (the path never dead-locks
    forever). Over a long intake run, the robot scores nonzero fuel despite jams."""
    mech = MechanismConfig(
        path_capacity=3,
        transit_time=0.3,
        jam_intake_rate=0.5,
        jam_end_rate=0.5,
        jam_shover_rate=0.3,
    )
    # Robot in its own zone on the near pile so it keeps intaking + shoving through.
    sim = Sim(_blue_cfg(start_pose=(3.6, 4.0345, 0.0), mechanism=mech))
    sim.reset(0)
    sim.start_match()
    c = Controls.zeros(1)
    c.chassis[0] = [0.4, 0.0, 0.0]  # creep forward into the pile edge.
    c.intake_active[0] = True
    for _ in range(400):
        s = sim.step(c)
    # Despite jams, the shove-through mechanism kept fuel moving out the turret.
    assert int(s.match.auto_fuel[1]) + int(s.match.teleop_fuel[1]) >= 1


# --------------------------------------------------------------------------------------
# Unclog (extake) + dribble distinct from extake in the event stream
# --------------------------------------------------------------------------------------


def test_extake_unclogs_front_ball():
    """Extake (X = the real Unclog) reverse-ejects the FRONTMOST path ball out the intake,
    rate-limited. Out of zone so the preloads don't auto-fire away first."""
    sim = Sim(_blue_cfg(start_pose=(8.0, 4.0, 0.0)))
    s = sim.reset(0)
    start = int(s.robot_hopper[0])
    assert start >= 1
    front = sim._fuel.hoppers[0][0]
    c = Controls.zeros(1)
    c.extake[0] = True
    s = sim.step(c)
    assert int(s.robot_hopper[0]) == start - 1
    assert s.fuel_state[front] == int(FuelState.IN_PLAY)
    assert s.fuel_owner[front] == -1


def test_dribble_and_extake_are_distinct_events():
    """A DRIBBLE (invalid auto-fire) and an EXTAKE (driver Unclog) both move a ball
    HOPPERED->IN_PLAY, but the recording stream distinguishes them: an out-of-zone auto-fire
    emits DRIBBLE (not EXTAKE)."""
    sim = Sim(_blue_cfg(start_pose=(8.0, 4.0, 0.0), mechanism=MechanismConfig(transit_time=0.1)))
    sim.reset(0)
    sim.start_match()
    kinds: set[str] = set()
    for _ in range(60):
        sim.step(Controls.zeros(1))
        for e in sim.last_events:
            k = getattr(e, "kind", None)
            if k:
                kinds.add(k)
    assert "DRIBBLE" in kinds, "an out-of-zone auto-fire must emit a DRIBBLE event"
    assert "EXTAKE" not in kinds, "a dribble must not be mis-tagged as an EXTAKE"


# --------------------------------------------------------------------------------------
# Path capacity + preload = min rule
# --------------------------------------------------------------------------------------


def test_preload_clamped_to_path_capacity():
    """preload = min(config preload, path_capacity). A config asking for 8 with capacity 3
    loads 3 into the path; the other 5 stage in the neutral zone (fixed pool)."""
    cfg = _blue_cfg(mechanism=MechanismConfig(path_capacity=3))
    assert cfg.fuel.preload == 8  # default config ceiling.
    assert cfg.effective_preload == 3
    sim = Sim(cfg)
    s = sim.reset(0)
    assert int(s.robot_hopper[0]) == 3
    assert (s.fuel_state == int(FuelState.HOPPERED)).sum() == 3


def test_path_capacity_two():
    """A path_capacity of 2 clamps the preload to 2."""
    cfg = _blue_cfg(mechanism=MechanismConfig(path_capacity=2))
    sim = Sim(cfg)
    s = sim.reset(0)
    assert int(s.robot_hopper[0]) == 2


# --------------------------------------------------------------------------------------
# Flight-time arrival math + recirculation (unchanged)
# --------------------------------------------------------------------------------------


def test_flight_time_arrival_math():
    """A fired ball arrives at t_launch + round((0.295 d + 0.433)/dt) ticks."""
    sc = ShootingConfig()
    sim = Sim(_blue_cfg(shooting=sc))
    sim.reset(0)
    sim.start_match()
    pose4 = sim._robot_pose4()
    d = sim._shooting._turret_distance_to_hub(pose4, 0)
    expected_tick = max(1, int(round((sc.flight_a * d + sc.flight_b) / TICK_DT)))
    _fire_front(sim)
    flights = sim._shooting.pending_flights()
    assert len(flights) == 1
    assert flights[0].arrival_tick == expected_tick


def test_recirculation_returns_ball_in_play_at_hub_exit():
    """After the processing delay, an in-flight ball recirculates to IN_PLAY near a blue hub
    base exit, in the neutral zone."""
    rc = RecirculationConfig(processing_delay=0.2)
    sim = Sim(
        Config(
            seed=0,
            robots=(
                RobotEntry(name="b0", alliance="blue", control="idle", start_pose=(2.5, 4.0, 0.0)),
            ),
            recirculation=rc,
            match=MatchConfig(practice_mode=False),
        )
    )
    s = sim.reset(0)
    n_in_play_0 = _count(s, FuelState.IN_PLAY)
    exits = sim._shooting._hub_exits["blue"]
    seen_flight = False
    for _ in range(120):
        s = sim.step(Controls.zeros(1))
        if _count(s, FuelState.IN_FLIGHT) > 0:
            seen_flight = True
    assert seen_flight
    assert _count(s, FuelState.IN_PLAY) >= n_in_play_0 - 1
    in_play_xy = s.fuel_pos[s.fuel_state == int(FuelState.IN_PLAY)][:, :2]
    dmin = min(float(np.min(np.linalg.norm(in_play_xy - ex[:2], axis=1))) for ex in exits)
    assert dmin < 2.0


def test_missed_shot_still_recirculates():
    """A ball arriving at an INACTIVE hub scores 0 but still recirculates (it physically went
    in). RED leads AUTO -> RED hub inactive in SHIFT1; a RED auto-fire in SHIFT1 misses but
    recirculates."""
    rc = RecirculationConfig(processing_delay=0.2)
    sim = Sim(
        Config(
            seed=0,
            robots=(
                RobotEntry(
                    name="r0", alliance="red", control="idle", start_pose=(14.0, 4.0, 3.14159)
                ),
            ),
            recirculation=rc,
            match=MatchConfig(practice_mode=False),
        )
    )
    sim.reset(0)
    from pwrdrive.core.scoring import Period

    sim._fsm.score.add_fuel(Alliance.RED, Period.AUTO, 5)  # RED leads AUTO -> hub inactive.
    for _ in range(1700):
        s = sim.step(Controls.zeros(1))
    exits = sim._shooting._hub_exits["red"]
    in_play_xy = s.fuel_pos[s.fuel_state == int(FuelState.IN_PLAY)][:, :2]
    dmin = min(float(np.min(np.linalg.norm(in_play_xy - ex[:2], axis=1))) for ex in exits)
    assert dmin < 2.0


# --------------------------------------------------------------------------------------
# G407 foul path preserved for policy=miss_eject
# --------------------------------------------------------------------------------------


def test_g407_foul_in_miss_eject_mode():
    """policy=miss_eject + out-of-zone auto-fire -> the ball dribbles AND a MAJOR foul is
    credited to the OPPONENT of the violator (legacy G407 path preserved, manual Table 6-6)."""
    sim = Sim(
        _blue_cfg(start_pose=(8.0, 4.0, 0.0), shooting=ShootingConfig(policy=ShotPolicy.MISS_EJECT))
    )
    sim.reset(0)
    sim.start_match()
    ball = sim._fuel.hoppers[0][0]
    events = sim._shooting.tick(
        sim._data,
        0,
        sim._robot_pose4(),
        [FireRequest(robot=0, ball=int(ball))],
        np.array([False]),
        sim._fsm,
        sim._rng_shooting,
    )
    kinds = {e.kind for e in events if e.robot == 0}
    assert ShotResult.DRIBBLE.value in kinds
    assert "FOUL_G407" in kinds
    red_fouls = sim._fsm.score.scores[Alliance.RED].foul_credits
    assert len(red_fouls) == 1 and red_fouls[0].level is FoulLevel.MAJOR
    assert len(sim._fsm.score.scores[Alliance.BLUE].foul_credits) == 0


def test_g407_no_foul_in_default_refuse_mode():
    """Under the default (refuse) policy an out-of-zone auto-fire dribbles with NO foul."""
    sim = Sim(_blue_cfg(start_pose=(8.0, 4.0, 0.0)))
    sim.reset(0)
    sim.start_match()
    assert _fire_front(sim) is ShotResult.DRIBBLE
    assert len(sim._fsm.score.scores[Alliance.RED].foul_credits) == 0


# --------------------------------------------------------------------------------------
# INTAKE_IMPACT emission (deliverable 7)
# --------------------------------------------------------------------------------------


def test_intake_impact_emitted_on_two_robot_hit():
    """A robot driving its DEPLOYED intake into another robot emits INTAKE_IMPACT
    (tick, victim, aggressor, impulse) and bumps the victim's cumulative counter. The victim
    is whoever owns the intake collider that was hit; the aggressor is the other robot, or
    -1 for field geometry. The recorded impulse is mass * closing speed, so it is at least
    mass * impact_v_free = 57 * 1.2 = 68 N.s by construction.

    One event per contact EPISODE, not per tick: a robot leaning on what it hit must not
    emit forever."""
    cfg = Config(
        seed=0,
        robots=(
            RobotEntry(name="b0", alliance="blue", control="idle", start_pose=(2.0, 4.0, 0.0)),
            RobotEntry(name="r0", alliance="red", control="idle", start_pose=(4.5, 4.0, 0.0)),
        ),
    )
    sim = Sim(cfg)
    s = sim.reset(0)
    impacts = 0
    pairs: set[tuple[int, int]] = set()
    for _ in range(120):
        c = Controls.zeros(2)
        c.chassis[0] = [3.5, 0.0, 0.0]  # blue rams red (blue's intake is deployed).
        c.intake_active[0] = True
        s = sim.step(c)
        for e in sim.last_events:
            if getattr(e, "kind", None) == "INTAKE_IMPACT":
                impacts += 1
                pairs.add((int(e.data[0]), int(e.data[1])))
                assert int(e.data[2]) >= 68  # mass * impact_v_free, N.s
    assert (0, 1) in pairs, f"blue's intake never registered a hit on red (saw {pairs})"
    assert impacts < 60, "INTAKE_IMPACT fired per tick, not per contact episode"
    assert int(s.robot_intake_impacts[0]) + int(s.robot_intake_impacts[1]) == impacts
    assert float(s.robot_intake_damage[0]) > 0.0  # a 3.5 m/s ram is not free.


def test_no_intake_impact_when_intake_stowed():
    """A retracted intake is a hard defence target: at TOP the roller sits inside the bumper
    footprint (x <= 0.30 m against a 0.457 m bumper half-length) and above the 0.5 m robot
    collision box, so nothing at robot height can reach it. That is the whole point of the
    TOP position, and here it is a geometric fact rather than a flag.

    Retracting costs 2.6 s of real travel: the arm rests on its hard stop at u = 0.005
    whenever it is unpowered, so a robot commanded nothing starts a match deployed."""
    cfg = Config(
        seed=0,
        robots=(
            RobotEntry(name="b0", alliance="blue", control="idle", start_pose=(2.0, 4.0, 0.0)),
            RobotEntry(name="r0", alliance="red", control="idle", start_pose=(4.5, 4.0, 0.0)),
        ),
        fuel=FuelConfig(preload=0),
    )
    sim = Sim(cfg)
    sim.reset(0)
    stow = Controls.zeros(2)
    stow.wrist_cmd[0] = WRIST_CMD_TOP
    for _ in range(160):  # 3.2 s: BOTTOM -> TOP is a 2.6 s transit
        sim.step(stow)
    assert bool(sim.state().robot_intake_down[0]) is False
    seen = 0
    for _ in range(120):
        c = Controls.zeros(2)
        c.wrist_cmd[0] = WRIST_CMD_TOP
        c.chassis[0] = [3.5, 0.0, 0.0]  # ram, but intake stowed.
        s = sim.step(c)
        seen += sum(1 for e in sim.last_events if getattr(e, "kind", None) == "INTAKE_IMPACT")
    assert seen == 0
    assert int(s.robot_intake_impacts[0]) == 0
    assert float(s.robot_intake_damage[0]) == 0.0


# --------------------------------------------------------------------------------------
# Determinism
# --------------------------------------------------------------------------------------


def test_determinism_with_mechanism():
    """Two identical scripted sessions with the flow-through mechanism active (captures,
    jams, shoves, auto-fires, recirculations) are bit-identical (DESIGN §3.1)."""
    from pwrdrive.control.scripted import ScriptedSource, observe_from_state

    def run():
        cfg = Config(
            seed=11,
            robots=(
                RobotEntry(
                    name="b0", alliance="blue", control="scripted", start_pose=(2.8, 4.0, 0.0)
                ),
                RobotEntry(
                    name="r0", alliance="red", control="scripted", start_pose=(13.75, 4.0, 3.14159)
                ),
            ),
            match=MatchConfig(practice_mode=False),
            recirculation=RecirculationConfig(processing_delay=0.5),
            mechanism=MechanismConfig(jam_intake_rate=0.2, jam_end_rate=0.2),
        )
        sim = Sim(cfg)
        s = sim.reset(11)
        srcs = [ScriptedSource(cfg.robot_params, a) for a in ("blue", "red")]
        checkpoints = []
        for t in range(400):
            c = Controls.zeros(2)
            for i, src in enumerate(srcs):
                src.observe(observe_from_state(s, i))
                cmd = src.poll()
                c.chassis[i] = [cmd.vx, cmd.vy, cmd.omega]
                c.intake_active[i] = cmd.intake_active
                c.extake[i] = cmd.extake
                c.shoot[i] = cmd.shoot
            s = sim.step(c)
            if t % 100 == 99:
                checkpoints.append(sim._data.qpos.tobytes() + sim._data.qvel.tobytes())
        return checkpoints, s

    a_cp, a_s = run()
    b_cp, b_s = run()
    assert a_cp == b_cp
    assert a_s.fuel_state.tobytes() == b_s.fuel_state.tobytes()
    assert a_s.robot_intake_impacts.tobytes() == b_s.robot_intake_impacts.tobytes()
    assert a_s.match.match_points.tobytes() == b_s.match.match_points.tobytes()


def test_determinism_root_stream_unperturbed_by_shooting():
    """Spawning the shooting/chute child streams must not change the fuel-staging root draws:
    shooting disabled vs enabled produce the same staged layout at reset."""
    base = Config(
        seed=5,
        robots=(
            RobotEntry(name="b0", alliance="blue", control="idle", start_pose=(2.5, 4.0, 0.0)),
        ),
    )
    s1 = Sim(base).reset(5)
    s2 = Sim(
        Config(seed=5, robots=base.robots, shooting=ShootingConfig(enabled=False))
    ).reset(5)
    assert s1.fuel_pos.tobytes() == s2.fuel_pos.tobytes()


# --------------------------------------------------------------------------------------
# Fire-rate limiting
# --------------------------------------------------------------------------------------


def test_fire_rate_limits_auto_fires_per_second():
    """At the default 4 balls/s, a robot in-zone with a full path auto-fires at ~4/s, not
    every tick. Over ~1 s (50 ticks) the path drops by ~4 (bounded by the preload)."""
    sim = Sim(_blue_cfg(mechanism=MechanismConfig(path_capacity=8, transit_time=0.1)))
    s = sim.reset(0)
    sim.start_match()
    start = int(s.robot_hopper[0])  # up to path_capacity preloads.
    # Let the first ball finish transit, then count fires over 1 s.
    for _ in range(6):
        s = sim.step(Controls.zeros(1))
    mid = int(s.robot_hopper[0])
    for _ in range(50):
        s = sim.step(Controls.zeros(1))
    fired = mid - int(s.robot_hopper[0])
    assert 3 <= fired <= 5, f"auto-fire cadence off: {fired} in 1 s (expected ~4)"
    assert start >= mid  # sanity.


# --------------------------------------------------------------------------------------
# B2: pre-match auto-fire scores nothing
# --------------------------------------------------------------------------------------


def test_prematch_autofire_scores_nothing():
    """B2: a practice-mode robot auto-firing in PRE_MATCH (match never started) accrues NO
    score — the flight + recirculation visuals still run, but ScoreState stays zero."""
    sim = Sim(_blue_cfg(mechanism=MechanismConfig(transit_time=0.2)))  # practice_mode default.
    sim.reset(0)
    for _ in range(200):
        sim.step(Controls.zeros(1))  # never start_match().
    assert not sim.match_running
    blue = sim._fsm.score.scores[Alliance.BLUE]
    assert blue.auto_fuel == 0 and blue.teleop_fuel == 0
    from pwrdrive.core.match import EventType

    scored = [
        e for e in sim._fsm.events if e.type in (EventType.FUEL_SCORED, EventType.FUEL_MISSED)
    ]
    assert scored == []


# --------------------------------------------------------------------------------------
# M2: G403 AUTO center-line auto-foul (unchanged)
# --------------------------------------------------------------------------------------


def _g403_cfg(start_pose):
    return Config(
        seed=0,
        robots=(
            RobotEntry(name="b0", alliance="blue", control="scripted", start_pose=start_pose),
            RobotEntry(name="r0", alliance="red", control="idle", start_pose=(15.0, 1.0, 3.14)),
        ),
        match=MatchConfig(practice_mode=False),
    )


def _count_g403(sim):
    from pwrdrive.core.match import EventType

    return sum(1 for e in sim.last_events if getattr(e, "type", None) is EventType.G403_FOUL)


def test_g403_fully_across_center_in_auto_fouls_once():
    sim = Sim(_g403_cfg((7.0, 4.0345, 0.0)))
    sim.reset(0)
    c = Controls.zeros(2)
    c.chassis[0, 0] = 3.5
    total = 0
    for _ in range(300):
        sim.step(c)
        total += _count_g403(sim)
        if sim._fsm.state.name != "AUTO":
            break
    assert total == 1, f"expected exactly one G403 foul, got {total}"
    assert sim._fsm.score.scores[Alliance.RED].foul_points == 15
    assert sim._fsm.score.scores[Alliance.BLUE].foul_points == 0


def test_g403_partial_center_overlap_no_foul():
    sim = Sim(_g403_cfg((8.2705, 4.0345, 0.0)))
    sim.reset(0)
    c = Controls.zeros(2)
    total = 0
    for _ in range(100):
        sim.step(c)
        total += _count_g403(sim)
    assert total == 0
    assert sim._fsm.score.scores[Alliance.RED].foul_points == 0


# --------------------------------------------------------------------------------------
# M5: spawn validation at reset() (unchanged)
# --------------------------------------------------------------------------------------


def test_spawn_validation_trench_overlap_raises():
    from pwrdrive.config.models import ConfigError

    cfg = Config(
        seed=0,
        robots=(
            RobotEntry(
                name="b0", alliance="blue", control="idle", start_pose=(4.0284, 1.5703, 0.0)
            ),
        ),
    )
    try:
        Sim(cfg).reset(0)
    except ConfigError as e:
        assert "b0" in str(e) and "trench" in str(e)
    else:
        raise AssertionError("expected ConfigError for a trench-overlap start pose")


def test_spawn_validation_legal_pose_ok():
    sim = Sim(_blue_cfg(start_pose=(2.0, 4.0, 0.0)))
    sim.reset(0)
    assert sim.state().tick == 0


# --------------------------------------------------------------------------------------
# Default auton (auton_shoot) — mechanism rebuild deliverable 6
# --------------------------------------------------------------------------------------


def _auton_battleroom_cfg(seed=0):
    return Config(
        seed=seed,
        match=MatchConfig(practice_mode=False),
        robots=(
            RobotEntry(
                name="red0", alliance="red", control="human", start_pose=(14.141, 1.3, 3.14159)
            ),
            RobotEntry(
                name="red1",
                alliance="red",
                control="scripted",
                start_pose=(14.141, 4.0345, 3.14159),
            ),
            RobotEntry(name="blue0", alliance="blue", control="human", start_pose=(2.4, 1.3, 0.0)),
            RobotEntry(
                name="blue1", alliance="blue", control="scripted", start_pose=(2.4, 4.0345, 0.0)
            ),
        ),
    )


def _run_auton(sim, cfg, ticks):
    from pwrdrive.app.cli import _build_auton_sources, _build_sources, _controls_from_sources

    sources = _build_sources(cfg, keyboard=None)
    auton_sources = _build_auton_sources(cfg)
    s = sim.state()
    for _ in range(ticks):
        c = _controls_from_sources(sources, s, cfg.num_robots, auton_sources)
        s = sim.step(c)
    return s


def test_default_auton_scores_auto_fuel_across_seeds():
    """The default auton auto-fires its preloads then collects + returns to score more — a
    healthy AUTO fuel total each side, in every match across seeds (no shoot control)."""
    for seed in range(5):
        cfg = _auton_battleroom_cfg(seed)
        sim = Sim(cfg)
        sim.reset(seed)
        s = _run_auton(sim, cfg, 1050)
        assert int(s.match.auto_fuel[0]) >= 4, f"RED low AUTO fuel at seed {seed}"
        assert int(s.match.auto_fuel[1]) >= 4, f"BLUE low AUTO fuel at seed {seed}"


def test_default_auton_drives_during_auto():
    """Adam wants autons to visibly DRIVE during AUTO: after firing its preloads a scripted
    auton robot leaves its start line to collect from the near pile, then returns."""
    cfg = _auton_battleroom_cfg(seed=0)
    sim = Sim(cfg)
    s = sim.reset(0)
    from pwrdrive.app.cli import _build_auton_sources, _build_sources, _controls_from_sources

    sources = _build_sources(cfg, keyboard=None)
    auton_sources = _build_auton_sources(cfg)
    # Track the scripted blue robot (index 3): its x should move meaningfully during AUTO as
    # it drives out to collect after the preloads fire.
    x0 = float(s.robot_pose[3, 0])
    max_dx = 0.0
    for _ in range(1000):  # through AUTO.
        c = _controls_from_sources(sources, s, cfg.num_robots, auton_sources)
        s = sim.step(c)
        max_dx = max(max_dx, abs(float(s.robot_pose[3, 0]) - x0))
    assert max_dx > 0.5, "auton did not visibly drive to collect during AUTO"


def test_default_auton_never_violates_g403():
    """The default auton stays a safe margin short of the center line while collecting, so it
    triggers no G403 AUTO center-line foul (either alliance)."""
    from pwrdrive.core.match import EventType

    cfg = _auton_battleroom_cfg(seed=0)
    sim = Sim(cfg)
    sim.reset(0)
    from pwrdrive.app.cli import _build_auton_sources, _build_sources, _controls_from_sources

    sources = _build_sources(cfg, keyboard=None)
    auton_sources = _build_auton_sources(cfg)
    s = sim.state()
    g403 = 0
    while int(s.match.match_state) in (0, 1):  # PRE/AUTO only.
        c = _controls_from_sources(sources, s, cfg.num_robots, auton_sources)
        s = sim.step(c)
        g403 += sum(1 for e in sim.last_events if getattr(e, "type", None) is EventType.G403_FOUL)
        if s.tick > 1100:
            break
    assert g403 == 0
    assert sim._fsm.score.scores[Alliance.RED].foul_points == 0
    assert sim._fsm.score.scores[Alliance.BLUE].foul_points == 0


def test_idle_auton_opt_out_scores_nothing():
    """A robot with auton = "idle" does not fire in AUTO — it stands still and scores no AUTO
    fuel (opt-out works end-to-end)."""
    from pwrdrive.app.cli import _build_auton_sources, _build_sources, _controls_from_sources

    cfg = Config(
        seed=0,
        match=MatchConfig(practice_mode=False),
        robots=(
            RobotEntry(
                name="b0", alliance="blue", control="human", auton="idle",
                start_pose=(2.4, 4.0345, 0.0),
            ),
        ),
    )
    sim = Sim(cfg)
    s = sim.reset(0)
    sources = _build_sources(cfg, keyboard=None)
    auton_sources = _build_auton_sources(cfg)
    x0 = float(s.robot_pose[0, 0])
    for _ in range(1000):
        c = _controls_from_sources(sources, s, cfg.num_robots, auton_sources)
        s = sim.step(c)
    assert int(s.match.auto_fuel[1]) == 0
    assert int(s.robot_hopper[0]) == sim.config.effective_preload  # preloads untouched (idle).
    assert abs(float(s.robot_pose[0, 0]) - x0) < 0.05


def test_auton_is_deterministic_pure_function_of_state():
    """The auton is a pure function of the observed state (no RNG): two identical auton
    sessions produce a bit-identical qpos/qvel trajectory + identical AUTO fuel."""
    def run():
        cfg = _auton_battleroom_cfg(seed=7)
        sim = Sim(cfg)
        sim.reset(7)
        s = _run_auton(sim, cfg, 700)
        return sim._data.qpos.tobytes() + sim._data.qvel.tobytes(), int(s.match.auto_fuel[1])

    a_bytes, a_fuel = run()
    b_bytes, b_fuel = run()
    assert a_bytes == b_bytes
    assert a_fuel == b_fuel


# --------------------------------------------------------------------------------------
# Schema V4 fixed-width + recording round-trip
# --------------------------------------------------------------------------------------


def test_schema_v6_and_fixed_width():
    """State reports STATE_SCHEMA_V6, carries robot_intake_impacts (N,), the intake-damage
    fields and the shooter block, and the match block stays fixed-width across phases."""
    sim = Sim(_blue_cfg())
    s0 = sim.reset(0)
    assert s0.schema == STATE_SCHEMA_V6
    assert s0.robot_intake_impacts.shape == (1,)
    assert s0.robot_intake_impacts.dtype == np.int32
    m0 = s0.match
    shapes0 = _match_shapes(m0)
    sim.start_match()
    for _ in range(1600):
        s = sim.step(Controls.zeros(1))
    assert _match_shapes(s.match) == shapes0
    assert s.robot_intake_impacts.shape == (1,)


def _match_shapes(m):
    return (
        m.hub_status.shape,
        m.hub_active.shape,
        m.match_points.shape,
        m.auto_fuel.shape,
        m.rp_flags.shape,
    )


def test_state_copy_deep_copies_impacts():
    """State.copy() deep-copies robot_intake_impacts (recording safety)."""
    sim = Sim(_blue_cfg())
    s = sim.reset(0)
    c = s.copy()
    c.robot_intake_impacts[0] = 999
    assert s.robot_intake_impacts[0] != 999


def test_recording_round_trip_v5(tmp_path):
    """A recorded session round-trips through the writer/reader at STATE_SCHEMA_V6:
    robot_intake_impacts and the new event kinds (DRIBBLE / INTAKE_IMPACT) survive, and the
    reconstructed State matches the recorded State bit-for-bit on the new field."""
    from pwrdrive.record.reader import SessionReader
    from pwrdrive.record.writer import ParquetRecorder

    cfg = Config(
        seed=3,
        match=MatchConfig(practice_mode=False),
        robots=(
            RobotEntry(name="b0", alliance="blue", control="idle", start_pose=(2.0, 4.0, 0.0)),
            RobotEntry(name="r0", alliance="red", control="idle", start_pose=(4.5, 4.0, 0.0)),
        ),
    )
    path = tmp_path / "s.parquet"
    sim = Sim(cfg)
    s = sim.reset(3)
    rec = ParquetRecorder(cfg, path, batch_rows=32)
    recorded_impacts: list[bytes] = []
    for t in range(120):
        c = Controls.zeros(2)
        c.chassis[0] = [3.5, 0.0, 0.0]
        c.intake_active[0] = True
        s = sim.step(c)
        rec.record(t, s, c, sim.last_events)
        recorded_impacts.append(s.robot_intake_impacts.tobytes())
    rec.close()

    reader = SessionReader(path)
    assert reader.header.state_schema == "STATE_SCHEMA_V6"
    for t in range(reader.num_ticks):
        st = reader.state_at(t)
        assert st.robot_intake_impacts.tobytes() == recorded_impacts[t]
    kinds = {e.kind for e in reader.events}
    assert "INTAKE_IMPACT" in kinds, "INTAKE_IMPACT events must survive the round-trip"


# --------------------------------------------------------------------------------------
# Washing-machine loop (cold-start review, deliverable 5)
# --------------------------------------------------------------------------------------


def test_out_of_zone_dribble_does_not_recapture_loop():
    """An out-of-zone robot with the intake running dribble-ejects its ball, and the
    still-running intake must NOT immediately re-capture it (the washing-machine loop:
    capture -> dribble -> recapture, forever). With the per-ball recapture cooldown the
    same ball yields exactly one CAPTURE and one DRIBBLE within any 2 s window, and the
    ball drifts clear of the intake mouth."""
    import mujoco

    cfg = Config(
        seed=1,
        match=MatchConfig(practice_mode=False),  # match running -> auto-fire attempts fire.
        fuel=FuelConfig(pool_size=3, depot_count=0, chute_count=0, preload=0),
        # x=8 is the neutral zone (outside both alliance zones) -> every auto-fire is invalid
        # (G407) -> DRIBBLE. Idle control so only our injected intake flag drives the mechanism.
        robots=(
            RobotEntry(name="b0", alliance="blue", control="idle", start_pose=(8.0, 4.0345, 0.0)),
        ),
        mechanism=MechanismConfig(recapture_cooldown_s=1.5),
    )
    sim = Sim(cfg)
    sim.reset(1)
    # Drop a ball into the intake mouth (robot-frame capture_center x=0.58 ahead of body).
    ball = 0
    q = sim._fuel.qpos_slice(ball)  # noqa: SLF001
    sim._data.qpos[q.start : q.start + 3] = [8.58, 4.0345, 0.075]  # noqa: SLF001
    mujoco.mj_forward(sim._model, sim._data)  # noqa: SLF001

    c = Controls.zeros(1)
    c.intake_active[0] = True
    caps = 0
    dribs = 0
    # Track per-100-tick (2 s) windows so we assert "within ANY 2 s window".
    window_caps: list[int] = []
    window_dribs: list[int] = []
    for t in range(300):  # 6 s
        sim.step(c)
        for e in sim.last_events:
            k = getattr(e, "kind", None)
            if k == "CAPTURE":
                caps += 1
                window_caps.append(t)
            if k == ShotResult.DRIBBLE.value:
                dribs += 1
                window_dribs.append(t)

    # Exactly one capture + one dribble for this ball over the whole run (no loop).
    assert caps == 1, f"expected 1 CAPTURE (washing-machine loop gives many); got {caps}"
    assert dribs == 1, f"expected 1 DRIBBLE (washing-machine loop gives many); got {dribs}"

    # And it holds within any 2 s (100-tick) window (a loop would cluster many per window).
    def _max_in_window(ticks: list[int], w: int = 100) -> int:
        if not ticks:
            return 0
        return max(sum(1 for u in ticks if lo <= u < lo + w) for lo in range(0, 300, 10))

    assert _max_in_window(window_caps) <= 1
    assert _max_in_window(window_dribs) <= 1

    # The ball drifts clear of the mouth (well outside the capture volume).
    ball_xy = sim._fuel.positions(sim._data)[ball][:2]  # noqa: SLF001
    dist = float(np.hypot(ball_xy[0] - 8.58, ball_xy[1] - 4.0345))
    assert dist > 0.5, f"dribbled ball stayed at the mouth ({dist:.2f} m) — recapture loop"


# --------------------------------------------------------------------------------------
# B1: preloads are STAGED in PRE_MATCH (cold-start review)
# --------------------------------------------------------------------------------------


def test_preloads_do_not_self_fire_in_pre_match():
    """B1: preloads are STAGED (held at rest) in PRE_MATCH — they must NOT self-fire before
    the match. At match start they begin transit and fire under the AUTO banner, scoring as
    AUTO fuel. A driver running the intake in PRE_MATCH un-stages them (practice is practice).
    """
    # Blue robot on its starting line (in-zone) so a match-start volley scores.
    cfg = _blue_cfg(start_pose=(2.4, 4.0345, 0.0))
    sim = Sim(cfg)
    s = sim.reset(0)
    n_pre = int(s.robot_hopper[0])
    assert n_pre == sim.config.effective_preload > 0, "no preloads staged"

    # 10 s of PRE_MATCH with NO input: the path must be untouched (no self-fire).
    for _ in range(500):
        s = sim.step(Controls.zeros(1))
    assert int(s.robot_hopper[0]) == n_pre, "preloads self-fired in PRE_MATCH (B1)"
    assert int(s.match.match_state) == 0  # still PRE_MATCH.
    assert int(s.match.auto_fuel[1]) == 0  # blue scored nothing pre-match.

    # Start the match: preloads begin transit and fire under AUTO, scoring as AUTO fuel.
    sim.start_match()
    for _ in range(400):
        s = sim.step(Controls.zeros(1))
        if int(s.match.match_state) != 1:  # left AUTO.
            break
    assert int(s.robot_hopper[0]) == 0, "staged preloads never fired after match start"
    assert int(s.match.auto_fuel[1]) == n_pre, "preloads did not score as AUTO fuel"


def test_pre_match_intake_unstages_preloads():
    """B1: running the intake in PRE_MATCH un-stages the preloads into normal transit
    (practice is practice) — the mechanism feeds + fires so a driver can test it pre-match,
    while it still scores nothing (match not running)."""
    cfg = _blue_cfg(start_pose=(2.4, 4.0345, 0.0))
    sim = Sim(cfg)
    s = sim.reset(0)
    assert sim._intake.has_staged()  # noqa: SLF001

    c = Controls.zeros(1)
    c.intake_active[0] = True  # driver runs the intake in PRE_MATCH.
    fired = False
    for _ in range(120):
        s = sim.step(c)
        if any(getattr(e, "kind", None) in ("FIRED", ShotResult.DRIBBLE.value)
               for e in sim.last_events):
            fired = True
    assert not sim._intake.has_staged()  # noqa: SLF001 — un-staged by the practice intake.
    assert fired, "pre-match practice intake did not feed/fire the mechanism"
    assert int(s.match.match_state) == 0  # still PRE_MATCH.
    assert int(s.match.auto_fuel[1]) == 0  # practice scores nothing.


def test_r_reset_restages_preloads():
    """B1: R reset (sim.reset) re-stages the preloads, so every session and every reset
    starts with a full, held path (not an empty one from a prior self-fire)."""
    cfg = _blue_cfg(start_pose=(2.4, 4.0345, 0.0))
    sim = Sim(cfg)
    sim.reset(0)
    sim.start_match()
    for _ in range(400):
        s = sim.step(Controls.zeros(1))
        if int(s.robot_hopper[0]) == 0:
            break
    # Reset re-stages.
    s = sim.reset(0)
    assert int(s.robot_hopper[0]) == sim.config.effective_preload
    assert sim._intake.has_staged()  # noqa: SLF001


def test_spawn_validation_sees_the_deployed_intake():
    """The intake collider reaches 0.636 m from the robot centre against the bumper's
    0.457 m, so a pose can clear the bumper check and still bury the deployed roller in a
    trench leg -- which reset then "fixed" by shoving the robot off its authored pose.
    x=3.70 at y=6.65 sinks the bumper only 0.128 m into trench_blue_high_leg_lo (inside the
    0.15 m typo tolerance) but the roller 0.307 m."""
    from pwrdrive.config.models import ConfigError

    cfg = Config(
        seed=0,
        robots=(
            RobotEntry(name="b0", alliance="blue", control="idle", start_pose=(3.70, 6.65, 0.0)),
        ),
    )
    try:
        Sim(cfg).reset(0)
    except ConfigError as e:
        assert "b0" in str(e) and "deployed intake" in str(e) and "trench" in str(e)
    else:
        raise AssertionError("expected ConfigError for a buried-intake start pose")

    # 0.10 m further back the roller only grazes the leg; still a legal spawn.
    Sim(cfg.model_copy(update={"robots": (
        RobotEntry(name="b0", alliance="blue", control="idle", start_pose=(3.50, 6.65, 0.0)),
    )})).reset(0)
