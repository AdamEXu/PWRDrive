"""Fuel system tests (DESIGN §3.6, build step 2): staging layout + determinism,
capture/extake state machine, hopper capacity, parked-ball inertness, no-tunneling,
pile settle quality."""

from __future__ import annotations

import numpy as np
import pytest

from pwrdrive.config.models import Config, FuelConfig, MechanismConfig, RobotEntry
from pwrdrive.core.fuel import FuelState, FuelTransitionError
from pwrdrive.core.model import load_field
from pwrdrive.core.sim import Controls, Sim

BALL_R = 0.075
FIELD_L = 16.541
FIELD_W = 8.069
WALL_H = 0.508  # 20 in guardrails (assets field toml `wall_height`); alliance walls are taller
CENTER_X = FIELD_L / 2.0


def _cfg(**fuel_kw) -> Config:
    return Config(
        # Moved (5.5 -> 6.5) for the CAD field geometry: the HUB shifted ~0.6 m
        # toward field center (blue hub now x[4.029, 5.223]), so a bumper at x=5.5
        # (reaching x=5.043 on its -x face) overlaps it. x=6.5 keeps the robot
        # resting among the staged neutral pile as intended, clear of the hub.
        robots=(RobotEntry(name="r0", start_pose=(6.5, 4.0345, 0.0)),),
        fuel=FuelConfig(**fuel_kw),
    )


@pytest.fixture(scope="module")
def sim() -> Sim:
    return Sim(_cfg())


# --- staging -----------------------------------------------------------------------


def test_staging_counts_and_layout(sim: Sim):
    s = sim.reset(42)
    fc = sim.config.fuel

    states = s.fuel_state
    n_depot = 2 * fc.depot_count
    n_chute = 2 * fc.chute_count
    # Preload is clamped to the flow-through path capacity (mechanism rebuild): a robot can't
    # hold the manual's 8-ball ceiling. The un-loaded remainder stages in the neutral zone.
    n_preload = sim.config.effective_preload  # 1 robot
    n_neutral = fc.pool_size - n_depot - n_chute - n_preload

    assert len(states) == fc.pool_size == 504
    assert (states == FuelState.CHUTE_QUEUED).sum() == n_chute
    assert (states == FuelState.HOPPERED).sum() == n_preload
    assert (states == FuelState.IN_PLAY).sum() == n_depot + n_neutral
    assert s.robot_hopper[0] == n_preload
    # Manual p43: neutral-zone staging in the 360-408 window (+-24 tolerance allowed).
    assert 360 - 24 <= n_neutral <= 408 + 24

    # Depot balls (ids [0, 48)) inside their trays; layout from the field data file.
    field = load_field(sim.config.field_file)
    for d_idx, depot in enumerate(field.raw["depots"][:2]):
        ids = range(d_idx * fc.depot_count, (d_idx + 1) * fc.depot_count)
        cx, cy = depot["center"]
        hx, hy = depot["tray_x"] / 2.0, depot["tray_y"] / 2.0
        for b in ids:
            assert abs(s.fuel_pos[b, 0] - cx) < hx, f"ball {b} outside depot x"
            assert abs(s.fuel_pos[b, 1] - cy) < hy, f"ball {b} outside depot y"

    # Neutral pile inside the staging box, roughly split by the center line.
    nz = slice(n_depot, n_depot + n_neutral)
    pos = s.fuel_pos[nz]
    assert np.all(np.abs(pos[:, 0] - CENTER_X) < fc.neutral_box_deep / 2.0 + 0.05)
    assert np.all(np.abs(pos[:, 1] - FIELD_W / 2.0) < fc.neutral_box_wide / 2.0 + 0.05)
    left = int((pos[:, 0] < CENTER_X).sum())
    right = n_neutral - left
    assert abs(left - right) <= 40, f"unbalanced split {left}/{right}"

    # Preloads owned by robot 0; all ownership consistent with state.
    assert set(s.fuel_owner[states == FuelState.HOPPERED].tolist()) == {0}
    assert np.all(s.fuel_owner[states == FuelState.IN_PLAY] == -1)


def test_staging_determinism_two_resets(sim: Sim):
    s1 = sim.reset(123)
    q1 = sim._data.qpos.copy()
    st1 = s1.fuel_state.copy()
    s2 = sim.reset(123)
    q2 = sim._data.qpos.copy()
    assert q1.tobytes() == q2.tobytes(), "same seed must give bit-identical staging"
    assert st1.tobytes() == s2.fuel_state.tobytes()
    # Different seed jitters differently.
    sim.reset(124)
    assert sim._data.qpos.tobytes() != q1.tobytes()


def test_settle_quality():
    """Piles at rest actually rest: near-zero kinetic energy, negligible floor
    penetration, right after reset and after ~1.6 s of idle stepping. Uses preload=0 so no
    preloaded path ball dribbles into the pile mid-run (that would add KE — tested
    separately); the resting neutral/depot piles are what this checks.

    Settle window widened 50 -> 80 ticks for the CAD field geometry: the pile still reaches
    rest (KE well under the 1e-3 J bar), but the shifted HUB/BUMP/TRENCH colliders change
    how the pile's outer balls seat, so full settle now takes ~70 ticks instead of ~50.
    The KE/penetration THRESHOLDS are unchanged — this only gives the pile the extra
    fraction of a second it now needs to come fully to rest (the rest state is the intent,
    not a hard 1 s deadline)."""
    sim = Sim(_cfg(preload=0))
    s = sim.reset(42)
    c = Controls.zeros(1)
    for _ in range(80):
        s = sim.step(c)
    in_play = s.fuel_state == FuelState.IN_PLAY
    speeds = np.linalg.norm(s.fuel_vel[in_play], axis=1)
    ke = 0.5 * sim.config.fuel.mass * float((speeds**2).sum())
    assert ke < 1e-3, f"resting pile still has {ke:.4f} J"
    z = s.fuel_pos[in_play][:, 2]
    assert z.min() > BALL_R - 0.002, f"ball embedded in floor (z={z.min():.4f})"
    assert z.max() < BALL_R + 0.2, f"ball floating (z={z.max():.4f})"


# --- parked balls -------------------------------------------------------------------


def test_parked_balls_bit_inert(sim: Sim):
    """CHUTE_QUEUED balls (which never move during a session) stay bit-inert at their parking
    slot. Preloaded path balls are excluded — under the flow-through mechanism they transit
    and auto-fire/dribble out within ~transit_time, so they legitimately leave the parking
    grid (that is tested elsewhere)."""
    s0 = sim.reset(42)
    # Only CHUTE_QUEUED balls are guaranteed parked-and-untouched for the whole run (no robot
    # is near an outpost here, so the chute policy never fires).
    parked = s0.fuel_state == FuelState.CHUTE_QUEUED
    assert parked.any()
    pos0 = s0.fuel_pos[parked].copy()
    c = Controls.zeros(1)
    c.chassis[0] = [2.0, 0.5, 0.5]
    for _ in range(100):
        s = sim.step(c)
    assert s.fuel_pos[parked].tobytes() == pos0.tobytes(), "parked pose must not drift"
    assert np.all(s.fuel_vel[parked] == 0.0)
    # Parked balls are below the carpet plane, outside the field volume.
    assert np.all(pos0[:, 2] < 0.0)


# --- capture / extake ---------------------------------------------------------------


def test_capture_roll_determinism():
    cfg = _cfg(preload=0)
    sims = [Sim(cfg), Sim(cfg)]
    finals = []
    captures = []
    for sm in sims:
        sm.reset(7)
        c = Controls.zeros(1)
        c.chassis[0] = [1.5, 0.0, 0.0]
        c.intake_active[0] = True
        n_capture = 0
        for _ in range(150):
            s = sm.step(c)
            # Count CAPTURE events: driving the pile out of the alliance zone captures balls
            # into the path which then transit + dribble back out (invalid position), so the
            # end-state path may be empty — but captures MUST have happened.
            n_capture += sum(1 for e in sm.last_events if getattr(e, "kind", None) == "CAPTURE")
        # then extake a few
        c.chassis[0] = [0.0, 0.0, 0.0]
        c.intake_active[0] = False
        c.extake[0] = True
        for _ in range(20):
            s = sm.step(c)
        finals.append(s)
        captures.append(n_capture)
    a, b = finals
    assert a.robot_hopper.tobytes() == b.robot_hopper.tobytes()
    assert a.fuel_state.tobytes() == b.fuel_state.tobytes()
    assert a.fuel_pos.tobytes() == b.fuel_pos.tobytes()
    assert captures[0] == captures[1]  # capture rolls are deterministic.
    assert captures[0] > 0, "driving the pile with intake on must capture"


def test_path_capacity_enforced():
    """The flow-through path holds at most ``mechanism.path_capacity`` balls at once. With a
    robot parked ON the pile (not in its own zone, so nothing auto-fires — G407 refuses and
    eject_invalid dribbles are gated by transit) the path fills to capacity and stops. We use
    a large transit_time so balls dwell in the path long enough to observe the cap, and place
    the robot in the neutral zone (out of any alliance zone) so a ready ball dribbles rather
    than flying away — but capacity is about how many can be HELD mid-transit."""
    from pwrdrive.config.models import ShootingConfig

    cfg = Config(
        # Moved (5.5 -> 6.5) for the CAD field geometry: the HUB shifted ~0.6 m
        # toward field center (blue hub now x[4.029, 5.223]), so (5.5, ...) overlaps
        # it. x=6.5 keeps the robot parked ON the neutral pile (still out of any
        # alliance zone, so nothing auto-fires) while clearing the hub collider.
        robots=(RobotEntry(name="r0", start_pose=(6.5, 4.0345, 0.0)),),
        fuel=FuelConfig(preload=0),
        # Big transit so captured balls stay in the path; disable shooting so nothing leaves
        # the path via auto-fire — the capacity cap is what we are testing.
        mechanism=MechanismConfig(path_capacity=3, transit_time=30.0),
        shooting=ShootingConfig(enabled=False),
    )
    sm = Sim(cfg)
    sm.reset(7)
    c = Controls.zeros(1)
    c.chassis[0] = [1.5, 0.0, 0.0]
    c.intake_active[0] = True
    for _ in range(200):
        s = sm.step(c)
    assert s.robot_hopper[0] == 3, "path must stop exactly at capacity"
    assert (s.fuel_state == FuelState.HOPPERED).sum() == 3


def test_extake_returns_ball_to_play(sim: Sim):
    """Extake (X = the real Unclog) reverse-ejects the FRONTMOST path ball out the intake.
    Place the robot OUT of its alliance zone so a ready preload doesn't auto-fire away before
    we extake (mechanism rebuild). preload is clamped to path_capacity (3)."""
    s = sim.reset(42)
    n0 = sim.config.effective_preload
    assert s.robot_hopper[0] == n0  # preloads (clamped to path_capacity)
    hoppered0 = set(np.flatnonzero(s.fuel_state == FuelState.HOPPERED).tolist())
    c = Controls.zeros(1)
    c.extake[0] = True
    s = sim.step(c)
    assert s.robot_hopper[0] == n0 - 1
    ejected = hoppered0 - set(np.flatnonzero(s.fuel_state == FuelState.HOPPERED).tolist())
    assert len(ejected) == 1
    b = ejected.pop()
    assert s.fuel_state[b] == FuelState.IN_PLAY
    assert s.fuel_owner[b] == -1
    # Spawned physically near the robot front, inside the field, and moving.
    d = np.linalg.norm(s.fuel_pos[b, :2] - s.robot_pose[0, :2])
    assert d < 1.5
    assert 0 < s.fuel_pos[b, 0] < FIELD_L and 0 < s.fuel_pos[b, 1] < FIELD_W
    assert np.linalg.norm(s.fuel_vel[b]) > 0.3
    # Rate limit: holding extake ejects one ball per interval, not per tick.
    interval = sim.config.intake.extake_interval_ticks
    for _ in range(interval):
        s = sim.step(c)
    assert s.robot_hopper[0] == n0 - 2


def test_chute_release(sim: Sim):
    sim.reset(42)
    fuel = sim.fuel
    n0 = len(fuel.chutes[0])
    assert n0 == sim.config.fuel.chute_count
    b = fuel.release_chute(sim._data, 0, sim._rng)
    assert fuel.state[b] == FuelState.IN_PLAY
    assert len(fuel.chutes[0]) == n0 - 1
    s = sim.state()
    assert 0 < s.fuel_pos[b, 0] < FIELD_L and 0 < s.fuel_pos[b, 1] < FIELD_W


def test_state_machine_legal_transitions_only(sim: Sim):
    sim.reset(42)
    fuel = sim.fuel
    data = sim._data
    rng = np.random.default_rng(0)
    pos = np.array([8.0, 4.0, 0.076])
    vel = np.zeros(3)

    in_play = int(np.flatnonzero(fuel.state == FuelState.IN_PLAY)[0])
    # IN_PLAY can't recirculate (only IN_FLIGHT can).
    with pytest.raises(FuelTransitionError):
        fuel.recirculate(data, in_play, pos, vel)
    # Capturing a parked (CHUTE_QUEUED) ball is illegal.
    queued = int(np.flatnonzero(fuel.state == FuelState.CHUTE_QUEUED)[0])
    with pytest.raises(FuelTransitionError):
        fuel.capture(data, queued, 0)
    # Legal chain: HOPPERED -> IN_FLIGHT -> IN_PLAY.
    ball = fuel.begin_flight(0)
    assert fuel.state[ball] == FuelState.IN_FLIGHT
    fuel.recirculate(data, ball, pos, vel)
    assert fuel.state[ball] == FuelState.IN_PLAY
    # Empty-hopper extake is illegal.
    while fuel.hoppers[0]:
        fuel.extake(data, 0, pos, vel)
    with pytest.raises(FuelTransitionError):
        fuel.extake(data, 0, pos, vel)
    # Chute underflow is illegal too.
    while fuel.chutes[1]:
        fuel.release_chute(data, 1, rng)
    with pytest.raises(FuelTransitionError):
        fuel.release_chute(data, 1, rng)


# --- physical integrity --------------------------------------------------------------


def test_no_tunneling_high_speed_plow(sim: Sim):
    """Full-envelope robot through the pile: no ball below the carpet, none embedded
    in / ejected through the walls, no popcorn launches."""
    sim.reset(42)
    c = Controls.zeros(1)
    c.chassis[0] = [3.5, 0.0, 0.0]
    z_lo, z_hi = BALL_R - 0.01, 2.0
    for t in range(200):
        s = sim.step(c)
        in_play = s.fuel_state == FuelState.IN_PLAY
        pos = s.fuel_pos[in_play]
        assert pos[:, 2].min() > z_lo, f"tick {t}: ball under carpet z={pos[:, 2].min():.4f}"
        assert pos[:, 2].max() < z_hi, f"tick {t}: popcorn z={pos[:, 2].max():.3f}"
        assert pos[:, 0].min() > 0.0 and pos[:, 0].max() < FIELD_L, f"tick {t}: out x"
        assert pos[:, 1].min() > 0.0 and pos[:, 1].max() < FIELD_W, f"tick {t}: out y"


def test_sustained_plow_no_qacc_blowup():
    """Regression (qacc blow-up): sustained scripted plowing back-and-forth through the
    full neutral pile for 20 s must stay bounded — no NaN/Inf/huge qacc (mjWARN_BADQACC),
    robots upright and on the carpet, total energy sane, all balls in bounds.

    History: a prior contact/drivetrain tuning left the traction cap using the raw
    measured contact normal (max(measured, m*g)). A hard body-on-body squeeze spikes that
    normal to many kN, which let the velocity-tracking PD apply that same multi-kN of
    tractive force; applied at the box centre against a base-pinned contact it became a
    tipping/launch moment that, compounded over a multi-body pile-up, drove qacc to
    Inf after a few seconds. RobotParams.traction_normal_ceiling clamps the cap normal to
    a physical multiple of the robot's weight so a collision spike can no longer inflate
    tractive authority. This exercises the sustained-plow path that must stay stable.
    """
    import mujoco

    field_l, field_w = FIELD_L, FIELD_W
    # Three same-alliance robots abreast, plowing straight through the pile and reversing
    # every ~0.8 s — the "drive continuously through the 400-ball pile" stress, at full
    # command speed, sustained well past the multi-second window the blow-up appeared in.
    #
    # Plow retuned for the CAD field geometry: the HUB/BUMP/TRENCH shifted ~0.6 m toward
    # field center, so the old start x=6.0 + long ±3.0 stroke (reversing every 90 ticks)
    # rammed the robots straight into the moved blue colliders on the -x leg and the red
    # colliders on the +x leg — that collision, not a solver blow-up, injected the 3.99 J
    # energy runaway (and a longer stroke also squeezed balls out over the y wall). Start
    # moved 6.0 -> 7.0 and the reversal shortened 90 -> 40 ticks so the full ±3.0 stroke
    # stays inside the clear pile band (robot x ~7.0-9.1, clear of the blue colliders at
    # x<=5.223 and the red colliders at x>=11.319) while still plowing back-and-forth
    # through the center of the neutral pile at full command speed and keeping every ball
    # in bounds.
    robots = tuple(
        RobotEntry(name=f"r{i}", start_pose=(7.0, 2.5 + i * 1.6, 0.0)) for i in range(3)
    )
    sm = Sim(Config(robots=robots, fuel=FuelConfig()))
    sm.reset(42)
    data = sm._data
    n = 3
    dof0_fuel = sm._fuel._dof0  # robot dofs precede the fuel block

    # Robot free-joint dofs precede the fuel block; the blow-up manifests as an
    # unbounded ROBOT-dof qacc (a launched/tumbling chassis). Fuel-dof qacc has large but
    # bounded transient spikes when a light ball is squeezed hard during plowing — that is
    # normal contact, not a blow-up — so we bound the robot dofs tightly and only require
    # the fuel dofs to stay finite and non-divergent.
    max_robot_qacc = 0.0
    max_fuel_qacc = 0.0
    max_tilt_cos = 1.0  # min body-up z-component (1 = upright)
    max_robot_z = 0.0
    mass = sm.config.fuel.mass
    prev_inside = prev_ip = prev_z = None
    for t in range(1000):  # 20 s at 50 Hz
        c = Controls.zeros(n)
        vx = 3.0 if (t // 40) % 2 == 0 else -3.0  # reversal period shortened (see spawn note)
        for i in range(n):
            c.chassis[i] = [vx, 0.0, 0.0]
            c.intake_active[i] = True
        s = sm.step(c)

        qacc = np.abs(data.qacc)
        assert np.isfinite(qacc).all(), f"tick {t}: non-finite qacc (blow-up)"
        max_robot_qacc = max(max_robot_qacc, float(qacc[:dof0_fuel].max()))
        max_fuel_qacc = max(max_fuel_qacc, float(qacc[dof0_fuel:].max()))

        # Robots stay upright and on the carpet (no launch/tumble).
        for i in range(n):
            qa = sm._qpos_adr[i]
            w, x, y, z = data.qpos[qa + 3 : qa + 7]
            up_z = 1.0 - 2.0 * (x * x + y * y)  # body +z world z-component
            max_tilt_cos = min(max_tilt_cos, float(up_z))
            max_robot_z = max(max_robot_z, float(data.qpos[qa + 2]))

        # Fuel does not TUNNEL: no ball passes through the carpet or through a guardrail.
        #
        # Balls at or below guardrail height must stay inside the footprint. Balls above it
        # are exempt, because a ball squeezed out of a 504-ball pile by three robots closing
        # at 3 m/s can legitimately be lobbed over a 0.508 m guardrail, and that is contact
        # physics rather than the solver failure this test exists to catch. Measured on the
        # one that escapes here: it leaves the pile before t = 88 and flies a clean parabola
        # (z 1.198 -> 1.784 at t = 105 -> 1.547 at t = 116) at ~5.1 m/s, crossing y = 8.069
        # at z = 1.78 m -- 3.5x the guardrail. Its arc is ballistic, qacc never exceeds 84,
        # and no BADQACC is raised.
        #
        # Whether it happens at all is a knife edge in the pile and has nothing to do with
        # any drivetrain constant: perturbing battery_v_oc by 1 part in 10^4 flips it either
        # way, and the pre-battery-increment constants eject on the same 20 s script at
        # v_oc * 1.0006 (1 of 12 perturbations, exactly the rate the current constants show).
        # Before this was scoped, the assertion passed on the committed constants by luck.
        # The gap it pointed at -- no out-of-bounds recovery, so an escaped ball stayed
        # IN_PLAY forever outside the field -- is now closed
        # (FuelSystem.recover_out_of_bounds, with its own tests below); this stays a
        # CROSSING test rather than a footprint test because the recovery only fires once
        # the ball is fully out, so an instantaneous footprint check would still flag the
        # descending arc as tunneling.
        ip = s.fuel_state == FuelState.IN_PLAY
        p = s.fuel_pos[ip]
        assert p[:, 2].min() > BALL_R - 0.02, f"tick {t}: ball under carpet z={p[:, 2].min():.4f}"
        pos = s.fuel_pos
        inside = (
            (pos[:, 0] > 0.0) & (pos[:, 0] < field_l) & (pos[:, 1] > 0.0) & (pos[:, 1] < field_w)
        )
        if prev_inside is not None:
            crossed_out = prev_inside & ~inside & ip & prev_ip
            # A legal exit clears the guardrail; anything that leaves at guardrail height
            # went THROUGH the wall, which is the tunneling this test is here to catch.
            tunneled = crossed_out & (np.maximum(pos[:, 2], prev_z) <= WALL_H)
            assert not tunneled.any(), (
                f"tick {t}: ball {int(np.argmax(tunneled))} left the field through a "
                f"guardrail at z={pos[tunneled][0, 2]:.3f} (wall height {WALL_H})"
            )
        prev_inside, prev_ip, prev_z = inside, ip, pos[:, 2].copy()

    # No BADQACC warning was ever raised.
    assert int(data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number) == 0, "BADQACC raised"
    # Robot chassis dofs stayed in a sane range — the blow-up drove these to 1e4+ and
    # climbing; a stable plow keeps them ~O(10) (a healthy plow measures < 50).
    assert max_robot_qacc < 500.0, f"robot qacc peaked at {max_robot_qacc:.1f} (runaway)"
    # Fuel dofs may spike transiently on hard squeezes but must not diverge.
    assert max_fuel_qacc < 1e5, f"fuel qacc peaked at {max_fuel_qacc:.1f} (runaway)"
    # Robots never flipped past ~30 deg or launched off the carpet.
    assert max_tilt_cos > 0.85, f"a robot tipped past 30 deg (min up_z {max_tilt_cos:.3f})"
    assert max_robot_z < 0.6, f"a robot launched (max z {max_robot_z:.2f} m)"

    # Total kinetic energy of the free fuel at the end (after a brief settle) is sane —
    # no energy runaway hiding under the qacc bound.
    for _ in range(50):
        s = sm.step(Controls.zeros(n))
    ip = s.fuel_state == FuelState.IN_PLAY
    speeds = np.linalg.norm(s.fuel_vel[ip], axis=1)
    ke = 0.5 * mass * float((speeds**2).sum())
    assert ke < 1.0, f"resting pile KE {ke:.3f} J after plow (energy runaway)"


def test_scatter_displaces_pile(sim: Sim):
    """Driving through the pile at 2.5 m/s visibly parts it: a substantial number of
    balls move, and they end up displaced sideways/forward, not vaporized."""
    s0 = sim.reset(42)
    in_play0 = s0.fuel_state == FuelState.IN_PLAY
    pos0 = s0.fuel_pos.copy()
    c = Controls.zeros(1)
    c.chassis[0] = [2.5, 0.0, 0.0]
    for _ in range(200):
        s = sim.step(c)
    still = (s.fuel_state == FuelState.IN_PLAY) & in_play0
    disp = np.linalg.norm(s.fuel_pos[still][:, :2] - pos0[still][:, :2], axis=1)
    assert (disp > 0.15).sum() > 80, "plow should move a broad swath of the pile"
    assert (disp > 1.0).sum() > 30, "plow should carry/wedge many balls a full meter"


# --- out-of-bounds recovery ----------------------------------------------------------


def test_ball_that_leaves_the_field_returns_through_the_human_player():
    """A ball outside the field goes CHUTE_QUEUED and comes back IN_PLAY.

    Before this existed an escaped ball stayed IN_PLAY forever at wherever it landed, so a
    match slowly lost game pieces -- the plow test's own comment records one leaving on a
    ballistic arc over the 0.508 m guardrail at z = 1.78 m. A match that runs out of fuel is
    not the game, and a policy trained in one learns a scoring economy the real field does
    not have.
    """
    cfg = Config(
        robots=(RobotEntry(name="r0", start_pose=(6.5, 4.0345, 0.0)),),
        fuel=FuelConfig(pool_size=40, depot_count=0, chute_count=0, preload=0),
    )
    sm = Sim(cfg)
    s = sm.reset(7)
    fs = sm._fuel  # noqa: SLF001
    assert not fs.chutes[0] and not fs.chutes[1], "chutes must start empty for this test"

    # One ball over the blue-end guardrail, one over the red-end one, both well clear of
    # the margin and of every other ball.
    for ball, xy in ((0, (-1.0, 4.0)), (1, (FIELD_L + 1.0, 4.0))):
        q = fs.qpos_slice(ball)
        sm._data.qpos[q.start : q.start + 3] = (xy[0], xy[1], 0.3)  # noqa: SLF001
        sm._data.qvel[fs.dof_slice(ball)] = 0.0  # noqa: SLF001
    assert fs.state[0] == FuelState.IN_PLAY and fs.state[1] == FuelState.IN_PLAY

    s = sm.step(Controls.zeros(1))
    assert fs.state[0] == FuelState.CHUTE_QUEUED, "ball off the blue end was not recovered"
    assert fs.state[1] == FuelState.CHUTE_QUEUED, "ball off the red end was not recovered"
    # Returned to the human player at the end it left from.
    assert 0 in fs.chutes[0] and 1 in fs.chutes[1], "recovered to the wrong outpost"
    # Parked balls are inert: the recovered ball is not still sitting outside the field.
    assert abs(float(s.fuel_pos[0, 0]) + 1.0) > 0.5, "recovered ball was left where it landed"

    # The existing chute policy feeds it back: the robot is far from both outposts, so
    # drive it to the blue one and wait for a release. Down the low-y lane and then along
    # it, not diagonally: the diagonal runs over `bump_blue_low`, and since the drivetrain
    # started reading real wheel-ground contact a robot that crosses it at part throttle
    # can high-centre on the crest — a fuel test should not be a bump-crossing test.
    c = Controls.zeros(1)
    for _ in range(300):
        c.chassis[0] = [0.0, -3.5, 0.0] if float(s.robot_pose[0, 1]) > 1.2 else [-3.5, 0.0, 0.0]
        s = sm.step(c)
        if fs.state[0] == FuelState.IN_PLAY:
            break
    assert fs.state[0] == FuelState.IN_PLAY, "recovered ball never re-entered play"
    assert 0.0 < float(s.fuel_pos[0, 0]) < FIELD_L, "re-entered outside the field"


def test_out_of_bounds_recovery_is_off_when_the_margin_is_negative():
    """The escape hatch is real, so a scenario that wants the old behaviour has one."""
    cfg = Config(
        robots=(RobotEntry(name="r0", start_pose=(6.5, 4.0345, 0.0)),),
        fuel=FuelConfig(
            pool_size=40, depot_count=0, chute_count=0, preload=0, out_of_bounds_margin=-1.0
        ),
    )
    sm = Sim(cfg)
    sm.reset(7)
    fs = sm._fuel  # noqa: SLF001
    q = fs.qpos_slice(0)
    sm._data.qpos[q.start : q.start + 3] = (-1.0, 4.0, 0.3)  # noqa: SLF001
    sm.step(Controls.zeros(1))
    assert fs.state[0] == FuelState.IN_PLAY
