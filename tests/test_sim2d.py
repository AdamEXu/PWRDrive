"""Contract tests for the 2D simulator (docs/sim2d.md).

These assert the IDENTIFIED dynamics, not the implementation: every number checked here
came off the real robot's logs, so a failure means the sim stopped being a coarsening of
the 3D sim and started being different physics.
"""

from __future__ import annotations

import ast
import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from pwrdrive.sim2d import dynamics as dyn
from pwrdrive.sim2d import mechanism2d as mech
from pwrdrive.sim2d import obs as obs_mod
from pwrdrive.sim2d.field2d import DEFAULT_FIELD, load_field2d
from pwrdrive.sim2d.params import (
    DR_ORDER,
    DomainRandomizer,
    Range,
    Sim2DParams,
    default_params,
    wrist_params,
)
from pwrdrive.sim2d.world import Sim2D

DT = 0.02
STATIC_N = 57.0 * 9.81 / 4.0


def _bank(batch=(1,), **overrides):
    """A module bank with the transport delays removed, so a test measures the actuator
    and not the latency queue."""
    p = default_params(command_latency_ticks=0, steer_delay_ticks=0, **overrides)
    return p, dyn.ModuleBankState.zeros(batch, p), dyn.ModuleBankOutput.zeros(batch, p)


def _drive(p, st, out, cmd, *, vel=None, ticks=1, normals=None, dt=DT):
    batch = st.azimuth.shape[:-1]
    yaw = np.zeros(batch, np.float32)
    vel = np.zeros((*batch, 3), np.float32) if vel is None else vel
    n = np.full((*batch, 4), STATIC_N, np.float32) if normals is None else normals
    for _ in range(ticks):
        dyn.step_modules(
            st, yaw=yaw, vel_body=vel, cmd_field=cmd, normal_force=n, p=p, dt=dt,
            new_tick=True, out=out,
        )
    return out


def _free_run(p, cmd_xy, ticks, *, dt=DT, v0=(0.0, 0.0, 0.0)):
    """Integrate one robot in free space straight off ``step_modules``, no host involved."""
    st = dyn.ModuleBankState.zeros((1,), p)
    out = dyn.ModuleBankOutput.zeros((1,), p)
    vel = np.array([v0], np.float32)
    yaw = np.zeros(1, np.float32)
    n = dyn.static_normals((1,), p)
    trace = np.empty((ticks, 3), np.float64)
    cmd = np.asarray([cmd_xy], np.float32)
    for i in range(ticks):
        dyn.step_modules(st, yaw=yaw, vel_body=vel, cmd_field=cmd, normal_force=n, p=p,
                         dt=dt, new_tick=True, out=out)
        f, tau = dyn.body_wrench(out)
        vel[:, :2] += f / np.float32(p.mass) * dt
        vel[:, 2] += tau / np.float32(p.moi) * dt
        yaw = yaw + vel[:, 2] * dt
        trace[i] = vel[0]
    return trace, st, out


# --------------------------------------------------------------------- drive law


def test_terminal_velocity_is_finite_and_matches_a0_over_droop():
    """a0/droop = 5.397 m/s, inside the 5.40-5.66 window the physics check brackets
    (6000 rpm / 4.94 * pi * 0.089 = 5.66 free speed). The envelope is opened wide so the
    limit is the motor curve and not the command clamp."""
    p = default_params(max_vel=50.0, command_latency_ticks=0, steer_delay_ticks=0)
    trace, _, _ = _free_run(p, (50.0, 0.0, 0.0), 3000)
    v = float(trace[-1, 0])
    assert math.isfinite(v)
    assert 5.35 <= v <= 5.66, v
    assert abs(v - 7.34 / 1.36) < 1e-3


def test_acceleration_droops_linearly_with_speed():
    """a_max(v) = a0 - c|v| with a0 = 7.34, c = 1.36. Setting c = 0 costs +6.9% pooled
    RMSE on the real logs, so the droop is load-bearing, not decoration.

    The cap now droops on the module's ACTUAL ground speed. That is identical to drooping
    on an internal wheel-speed state during free acceleration (which is where a0 and c were
    fitted) and is the only version that gives a blocked robot its full stall force.
    """
    p = default_params(max_vel=50.0, command_latency_ticks=0, steer_delay_ticks=0)
    v = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    a = []
    for v0 in v:
        _, _, out = _free_run(p, (50.0, 0.0, 0.0), 1, v0=(v0, 0.0, 0.0))
        a.append(float(dyn.body_wrench(out)[0][0, 0]) / 57.0)
    a = np.array(a)
    slope, intercept = np.polyfit(v, a, 1)
    assert abs(intercept - 7.34) < 0.02, intercept
    assert abs(slope + 1.36) < 0.02, slope
    assert np.max(np.abs(a - (7.34 - 1.36 * v))) < 0.02


def test_no_free_energy_on_direction_reversal():
    """The force law is exactly odd under (v, cmd) -> (-v, -cmd). A one-sided clip would
    hand a policy a ~66% free acceleration bonus on reversals."""
    for v0 in (0.0, 1.5, 3.0, 4.41):
        for cmd_v in (-3.5, -1.0, 1.0, 3.5):
            p, st_a, out_a = _bank()
            _, st_b, out_b = _bank()
            st_a.azimuth[...] = 0.0
            st_b.azimuth[...] = 0.0
            vel_a = np.array([[v0, 0.0, 0.0]], np.float32)
            vel_b = -vel_a
            _drive(p, st_a, out_a, np.array([[cmd_v, 0.0, 0.0]], np.float32), vel=vel_a)
            _drive(p, st_b, out_b, np.array([[-cmd_v, 0.0, 0.0]], np.float32), vel=vel_b)
            np.testing.assert_allclose(out_a.force_body, -out_b.force_body, atol=1e-3)
            np.testing.assert_allclose(out_a.wheel_speed, -out_b.wheel_speed, atol=1e-5)


def test_reversal_never_beats_the_traction_ceiling():
    """A full-speed reversal must not exceed mu*g; the friction circle, not the demand,
    is the limit."""
    p = default_params(command_latency_ticks=0, steer_delay_ticks=0)
    trace, _, _ = _free_run(p, (-3.5, 0.0, 0.0), 60, v0=(4.41, 0.0, 0.0))
    peak = float(np.abs(np.diff(trace[:, 0], prepend=4.41)).max() / DT)
    assert peak <= 1.2 * 9.81 + 1e-2, peak


def test_stalled_robot_pushes_at_the_motor_limit_and_the_stick_is_not_inverted():
    """a0 = 7.34 m/s^2 sits BELOW the traction ceiling (mu*g = 11.77), so a robot stalled
    against an immovable obstacle is MOTOR-limited at 57*7.34 = 418 N, never the 671 N
    mu*m*g grip ceiling.

    Push force must be MONOTONE NON-DECREASING in the stick. It was not: an open-loop
    wheel-speed integrator spun up to the commanded speed while the robot stood still, and
    then drooped its own torque on a speed the wheel did not have — full stick pushed at
    138 N and easing off pushed at 402 N. Drooping on the module's ground speed (zero when
    blocked) is what removes the inversion.
    """
    p, _, _ = _bank()
    vel = np.zeros((1, 3), np.float32)
    forces = []
    for cmd_v in (0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 3.5):
        _, st, out = _bank()
        _drive(p, st, out, np.array([[cmd_v, 0.0, 0.0]], np.float32), vel=vel, ticks=300)
        forces.append(float(dyn.body_wrench(out)[0][0, 0]))
    assert np.all(np.diff(forces) >= -1e-3), forces
    assert forces[-1] == pytest.approx(57.0 * 7.34, rel=1e-3), forces[-1]
    assert forces[-1] < 1.2 * 57.0 * 9.81


# --------------------------------------------------------------------- steer law


def test_ninety_degree_reversal_takes_the_measured_time():
    """Measured: t63 260 ms, t90 560 ms, t95 720 ms, end to end 0.77 s [0.34, 1.45].
    K = 4.0 /s reproduces all of it; the response is amplitude-independent, which is the
    first-order signature the identification found."""
    p, st, out = _bank()
    cmd = np.array([[0.0, 2.0, 0.0]], np.float32)  # command +y => azimuth 90 deg
    trace = []
    for _ in range(120):
        _drive(p, st, out, cmd)
        trace.append(math.degrees(float(st.azimuth[0, 0])))
    trace = np.array(trace)
    t = np.arange(1, len(trace) + 1) * DT

    def cross(frac):
        return float(t[np.argmax(trace >= frac * 90.0)])

    assert abs(cross(0.63) - 0.260) <= 0.02, cross(0.63)
    assert abs(cross(0.90) - 0.560) <= 0.03, cross(0.90)
    assert 0.34 <= cross(0.95) <= 1.45, cross(0.95)
    assert abs(cross(0.95) - 0.77) <= 0.05, cross(0.95)


def test_steer_step_response_is_amplitude_independent():
    settle = []
    for angle in (30.0, 60.0, 90.0):
        p, st, out = _bank()
        cmd = np.array([[2.0 * math.cos(math.radians(angle)),
                         2.0 * math.sin(math.radians(angle)), 0.0]], np.float32)
        for k in range(200):
            _drive(p, st, out, cmd)
            if math.degrees(float(st.azimuth[0, 0])) >= 0.95 * angle:
                settle.append((k + 1) * DT)
                break
    assert max(settle) - min(settle) <= 0.02, settle


def test_angle_optimization_caps_excursion_at_ninety_degrees():
    """Verified against ~57k real samples: max |wrap180(requested - current)| = 89.87 deg."""
    rng = np.random.default_rng(0)
    cur = rng.uniform(-np.pi, np.pi, 4096).astype(np.float32)
    tgt = rng.uniform(-np.pi, np.pi, 4096).astype(np.float32)
    setpoint, sign = dyn.optimize_azimuth(tgt, cur)
    excursion = np.abs(dyn.wrap_pi(setpoint - cur))
    assert excursion.max() <= np.pi / 2 + 1e-6, math.degrees(excursion.max())
    forward = np.abs(dyn.wrap_pi(tgt - cur)) <= np.pi / 2
    assert np.all(sign[forward] > 0) and np.all(sign[~forward] < 0)


def test_steer_is_dt_invariant():
    """Exact ZOH means 5 x 4 ms (the 3D substep) equals 1 x 20 ms on the unsaturated path,
    which is what makes 2D and 3D agree for free."""
    p, st_a, out_a = _bank()
    _, st_b, out_b = _bank()
    cmd = np.array([[0.0, 2.0, 0.0]], np.float32)
    for _ in range(25):
        _drive(p, st_a, out_a, cmd, dt=0.02)
        for _ in range(5):
            _drive(p, st_b, out_b, cmd, dt=0.004)
    np.testing.assert_allclose(st_a.azimuth, st_b.azimuth, atol=2e-4)


# --------------------------------------------------------------------- cosine law


@pytest.mark.parametrize(
    "deg,expected", [(2.5, 0.999), (10.0, 0.985), (22.5, 0.924), (45.0, 0.707), (75.0, 0.259)]
)
def test_force_falls_as_cosine_of_azimuth_error(deg, expected):
    """The measured delivered-force table is exactly cos of the bin midpoints. That single
    factor is pure geometry — force along the actual azimuth projected onto the intended
    direction — so the exponent is not a parameter and cannot drift."""
    ref = None
    for err in (0.0, math.radians(deg)):
        p, st, out = _bank(steer_k=0.0)
        st.azimuth[...] = err
        _drive(p, st, out, np.array([[3.5, 0.0, 0.0]], np.float32))
        f, _ = dyn.body_wrench(out)
        if ref is None:
            ref = float(f[0, 0])
        else:
            assert abs(float(f[0, 0]) / ref - expected) < 2e-3, float(f[0, 0]) / ref


# --------------------------------------------------------------------- determinism


def test_same_seed_gives_bit_identical_trajectories():
    def run():
        sim = Sim2D(worlds=8, robots=2, seed=1234)
        rng = np.random.default_rng(7)
        cmds = rng.uniform(-3.0, 3.0, (150, 8, 2, 3)).astype(np.float32)
        for c in cmds:
            sim.step(c)
        s = sim.state
        return np.concatenate(
            [s.pos.ravel(), s.yaw.ravel(), s.vel.ravel(), s.omega.ravel(),
             s.modules.azimuth.ravel(), sim.out.wheel_speed.ravel()]
        )

    a, b = run(), run()
    assert np.array_equal(a, b)


def test_world_zero_is_independent_of_batch_width():
    """Every randomized parameter owns its own child stream and is always drawn as a full
    (W, 1) batch, so world 0 sees the same dynamics at W=1 and W=1000."""
    def run(w):
        sim = Sim2D(worlds=w, robots=1, seed=99)
        cmd = np.zeros((w, 1, 3), np.float32)
        cmd[..., 0] = 2.0
        cmd[..., 2] = 0.7
        for _ in range(120):
            sim.step(cmd)
        return sim.state.pos[0, 0].copy(), sim.state.yaw[0, 0], sim.p.drive_tau[0, 0]

    small, big = run(1), run(1000)
    assert np.array_equal(small[0], big[0])
    assert small[1] == big[1]
    assert small[2] == big[2]


def test_domain_randomization_stays_inside_every_declared_interval():
    """No field may be post-processed out of its own declared range. A battery multiplier
    used to push accel_a0 down to 5.11 against a declared floor of 6.0 (129% of the range)
    and drive_gain to 0.907 against 0.98 (191%), while the docstring claimed every entry
    was a measured interval."""
    dr = DomainRandomizer()
    sim = Sim2D(worlds=4096, robots=1, seed=5, randomizer=dr)
    for name in DR_ORDER:
        spec = getattr(dr, name)
        drawn = np.asarray(getattr(sim.p, name))
        assert drawn.shape == (4096, 1), (name, drawn.shape)
        if isinstance(spec, Range):
            assert spec.lo <= drawn.min(), (name, drawn.min())
            assert drawn.max() <= spec.hi, (name, drawn.max())
            assert (drawn.max() - drawn.min()) > 0.9 * (spec.hi - spec.lo), name
        else:
            assert set(np.unique(drawn)) <= set(spec), name


def test_batched_worlds_with_identical_params_stay_identical():
    sim = Sim2D(worlds=16, robots=1, seed=3, randomizer=None)
    cmd = np.zeros((16, 1, 3), np.float32)
    cmd[..., 0] = 3.0
    cmd[..., 1] = -1.0
    for _ in range(200):
        sim.step(cmd)
    assert np.all(sim.state.pos == sim.state.pos[0])


# --------------------------------------------------------------------- intake


def test_intake_transit_times_match_the_measured_ones():
    """The four routine moves, against the durations `scripts/mechanism/wrist_dynamics.py`
    segmented out of the March revlogs. These are MOTION durations (first movement to last),
    which is what the fitted model integrates -- not the 10-90% rise times the 2D host used
    to be seeded with, which are 1.5-2x shorter and had it raising the intake at twice the
    hardware's rate."""
    p = wrist_params()
    bank = mech.IntakeBank(1, 1, p)
    # (start, command, target, measured motion duration s) -- docs/mechanism_parameters.md §1.2
    cases = [
        (p.u_mid, mech.CMD_BOTTOM, 0.71),
        (p.u_bottom, mech.CMD_MIDDLE, 1.07),
        (p.u_top, mech.CMD_MIDDLE, 0.97),
        (p.u_mid, mech.CMD_TOP, 2.13),
    ]
    for start, cmd, measured in cases:
        st = mech.IntakeState.zeros(1, 1, p)
        st.wrist.u[...] = start
        st.wrist.sp[...] = start
        st.wrist.sp_cmd[...] = start
        st.command[...] = cmd
        moving_since = None
        t = 0.0
        for _ in range(500):
            bank.step(st, DT)
            t += DT
            if abs(float(st.velocity[0, 0])) > 0.02:
                if moving_since is None:
                    moving_since = t
                last_moving = t
        assert moving_since is not None, (start, cmd)
        duration = last_moving - moving_since + DT
        assert abs(duration - measured) / measured < 0.16, (start, cmd, duration, measured)


def test_intake_down_travel_is_faster_than_up_travel_because_gravity_assists():
    """The same displacement takes about twice as long upward: 0.005->0.100 is 1.07 s
    against 0.71 s coming back. Not a fitted asymmetry -- the up-rate carries an explicit
    -w_up1*cos(2*pi*u) gravity term and is clamped by the 20 A limit, while the descent is
    a braked gravity fall. Zero the gravity term and the asymmetry has to collapse."""
    from dataclasses import replace

    from pwrdrive.dynamics.wrist import transit

    p = wrist_params()
    up, _ = transit(p.u_bottom, p.u_mid, p)
    down, _ = transit(p.u_mid, p.u_bottom, p)
    assert up > 1.4 * down, (up, down)

    # Same model with gravity switched off in the rate limit AND the up-rate: what is left
    # is the loop gain, which is nearly symmetric.
    flat = replace(p, w_up1=0.0, a_down1=0.0, w_up0=0.2214, k_down=p.k_up, a_down0=p.a_up)
    up_f, _ = transit(p.u_bottom, p.u_mid, flat)
    down_f, _ = transit(p.u_mid, p.u_bottom, flat)
    assert abs(up_f - down_f) < 0.10 * up_f, (up_f, down_f)


def test_intake_hold_currents_are_the_measured_ones():
    """BOTTOM 0.3 A, MIDDLE 9.5 A, TOP 2.6 A (March revlogs, CAN 34, commanded stationary),
    and every raise is clamped at the 20 A smart limit. BOTTOM and TOP are cheap because
    each rests on a hard stop that carries the gravity torque; MIDDLE hangs in free space
    at 36 deg and pays 9.5 A for it."""
    p = wrist_params()
    bank = mech.IntakeBank(1, 1, p)
    for start, expect in ((p.u_bottom, 0.3), (p.u_mid, 9.5), (p.u_top, 2.6)):
        st = mech.IntakeState.zeros(1, 1, p)
        st.wrist.u[...] = start
        st.wrist.sp[...] = start
        st.wrist.sp_cmd[...] = start
        assert float(bank.current_a(st)[0, 0]) == pytest.approx(expect, abs=0.05)

    st = mech.IntakeState.zeros(1, 1, p)
    st.wrist.u[...] = p.u_bottom
    st.wrist.sp[...] = p.u_bottom
    st.wrist.sp_cmd[...] = p.u_bottom
    st.command[...] = mech.CMD_TOP
    draws = []
    for _ in range(60):
        bank.step(st, DT)
        draws.append(float(bank.current_a(st)[0, 0]))
    assert max(draws) == pytest.approx(p.current_limit_a, abs=1e-6)
    assert sum(d >= p.current_limit_a - 1e-9 for d in draws) > 40


def test_intake_encoder_wrap_boundary_sits_inside_the_bottom_plateau():
    """Unwrapped u = v - 1 if v > 0.5 else v: a raw reading near 1.000 is slightly PAST
    fully-down, not near the top."""
    p = wrist_params()
    bank = mech.IntakeBank(1, 1, p)
    st = mech.IntakeState.zeros(1, 1, p)
    st.position[...] = -0.004
    raw = float(bank.encoder_raw(st)[0, 0])
    assert raw > 0.99
    assert (raw - 1.0 if raw > 0.5 else raw) == pytest.approx(-0.004, abs=1e-6)


def test_intake_is_first_class_state_in_the_sim():
    sim = Sim2D(worlds=4, robots=1, seed=0)
    assert np.all(sim.intake_bank.stowed(sim.state.intake))
    cmd = np.zeros((4, 1, 3), np.float32)
    down = np.full((4, 1), mech.CMD_BOTTOM, np.int8)
    for _ in range(120):
        sim.step(cmd, down)
    assert np.all(sim.intake_bank.deployed(sim.state.intake))
    assert not np.any(sim.intake_bank.stowed(sim.state.intake))


# --------------------------------------------------------------------- field & contact


def test_field_geometry_comes_from_the_toml():
    f = load_field2d()
    with DEFAULT_FIELD.open("rb") as fh:
        raw = tomllib.load(fh)
    assert f.length == raw["field"]["length"]
    assert f.width == raw["field"]["width"]
    hub = next(h for h in raw["hubs"] if h["name"] == "hub_blue")
    k = f.names.index("hub_blue")
    expect = (*hub["center"], hub["half"][0], hub["half"][1])
    np.testing.assert_allclose(f.boxes[k], expect, rtol=1e-6)
    assert f.gates.shape == (len(raw["trenches"]), 4)
    assert f.ceiling_z == raw["trenches"][0]["ceiling_z"]
    assert "alliance_zone_blue" in f.zones


def test_robot_cannot_leave_the_field():
    sim = Sim2D(worlds=1, robots=1, seed=0, randomizer=None)
    f = sim.field
    for direction in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
        sim.reset(0)
        cmd = np.zeros((1, 1, 3), np.float32)
        cmd[0, 0, :2] = direction
        cmd[0, 0, :2] *= 3.5
        for _ in range(400):
            sim.step(cmd)
        x, y = sim.state.pos[0, 0]
        assert -0.01 <= x <= f.length + 0.01, (direction, x)
        assert -0.01 <= y <= f.width + 0.01, (direction, y)


def test_static_geometry_stops_a_robot():
    """Drive straight at the blue HUB from the centre line and stop short of its face."""
    f = load_field2d()
    hub = f.boxes[f.names.index("hub_blue")]
    sim = Sim2D(
        worlds=1, robots=1, seed=0, randomizer=None,
        start_poses=np.array([[float(hub[0]) + 3.0, float(hub[1]), 0.0]], np.float32),
    )
    cmd = np.zeros((1, 1, 3), np.float32)
    cmd[0, 0, 0] = -3.5
    for _ in range(200):
        sim.step(cmd)
    dx = float(sim.state.pos[0, 0, 0]) - float(hub[0])
    assert dx > float(hub[2]) + 0.44, dx


def test_trench_gate_is_a_discrete_boolean_not_physics():
    """A robot whose wrist is at or below u_safe = 0.175 rot passes the clear span; one
    that has raised past it is blocked by the gate box. 2D can never model the 0.5652 m
    ceiling, so the passage is gated on a boolean.

    The polarity is the CAD's, not "stowed passes": sweeping all 474 033 index_wrist.obj
    vertices puts the wrist AABB top at 0.240 m at BOTTOM (clears by 325 mm) and 0.594 m
    at TOP (fouls by 29 mm), so the RETRACTED intake is the one that strikes, and the worst
    pose of the whole sweep is a halted raise at u = 0.282 (fouls by 49 mm).
    """
    f = load_field2d()
    p = wrist_params()
    gate = f.gates[0]
    start = np.array([[float(gate[0]) - 2.0, float(gate[1]), 0.0]], np.float32)
    results = {}
    for name, cmd_idx, u0 in (
        ("safe", mech.CMD_BOTTOM, p.u_bottom),
        ("raised", mech.CMD_TOP, p.u_top),
    ):
        sim = Sim2D(worlds=1, robots=1, seed=0, randomizer=None, start_poses=start)
        sim.state.intake.position[...] = u0
        sim.state.intake.wrist.sp[...] = u0
        sim.state.intake.wrist.sp_cmd[...] = u0
        ic = np.full((1, 1), cmd_idx, np.int8)
        cmd = np.zeros((1, 1, 3), np.float32)
        cmd[0, 0, 0] = 3.0
        for _ in range(200):
            sim.step(cmd, ic)
        results[name] = float(sim.state.pos[0, 0, 0])
    assert results["safe"] > float(gate[0]) + float(gate[2])
    assert results["raised"] < float(gate[0]) - float(gate[2])


def test_a_halted_raise_inside_the_trench_is_the_worst_pose_not_the_safest():
    """u = 0.282 fouls the ceiling by 49 mm -- 20 mm worse than a completed raise to TOP.
    The damage flag has to fire there, which a `stowed` test cannot express."""
    p = wrist_params()
    bank = mech.IntakeBank(1, 1, p)
    st = mech.IntakeState.zeros(1, 1, p)
    st.wrist.u[...] = 0.282
    assert not bank.trench_safe(st)[0, 0]
    assert not bank.stowed(st)[0, 0]


def test_contact_never_injects_energy():
    sim = Sim2D(worlds=32, robots=2, seed=11, randomizer=None)
    rng = np.random.default_rng(2)
    peak = 0.0
    for _ in range(300):
        cmd = rng.uniform(-3.5, 3.5, (32, 2, 3)).astype(np.float32)
        cmd[..., 2] *= 2.0
        sim.step(cmd)
        peak = max(peak, float(np.max(sim.chassis_speed())))
    assert peak < 5.7, peak  # cannot exceed the wheel's own terminal velocity


# --------------------------------------------------------------------- structure


def test_2d_only_observation_dims_are_nan_not_zero():
    sim = Sim2D(worlds=2, robots=1, seed=0)
    sim.step(np.zeros((2, 1, 3), np.float32))
    o = obs_mod.observe(sim)
    for name in obs_mod.DIMS_3D_ONLY:
        assert np.all(np.isnan(o[..., obs_mod.INDEX[name]])), name
    planar = [i for n, i in obs_mod.INDEX.items() if n not in obs_mod.DIMS_3D_ONLY]
    assert not np.any(np.isnan(o[..., planar]))


def test_omega_action_is_a_physical_yaw_rate():
    """The robot-code quirk (executed yaw = omega_command / 0.41309) stays OUT of the sim:
    max_omega already encodes it as pi / L, and re-introducing it would break the
    same-action-space rule the whole design rests on."""
    p = default_params()
    assert p.max_omega == pytest.approx(math.pi / (0.5842 / 2 * math.sqrt(2)), rel=1e-6)
    sim = Sim2D(worlds=1, robots=1, seed=0, randomizer=None,
                sim_params=Sim2DParams(collisions=False))
    cmd = np.zeros((1, 1, 3), np.float32)
    cmd[0, 0, 2] = 2.0
    for _ in range(150):
        sim.step(cmd)
    # Steady state carries the identified drive gain K = 1.034, exactly as translation does.
    assert float(sim.state.omega[0, 0]) == pytest.approx(2.0 * 1.034, abs=0.02)


def test_dynamics_module_imports_nothing_heavy():
    """`pwrdrive/dynamics/swerve.py` is THE shared contract: numpy only, no mujoco, no
    pwrdrive.core, no pwrdrive.config, no 2D-or-3D assumption. `pwrdrive.sim2d.dynamics` is
    a re-export shim, so the check reads the real file."""
    from pwrdrive.dynamics import swerve

    tree = ast.parse(Path(swerve.__file__).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "dynamics.py must not import from its own package"
            imported.add((node.module or "").split(".")[0])
    assert imported <= {"__future__", "dataclasses", "numpy"}, imported


def test_module_order_matches_the_three_d_sim():
    """FL, FR, RL, RR — `pwrdrive/core/drivetrain.py`'s `_r_m` order, which is the order
    `module_state()` exposes and `scripts/sim/replay.py` records. az0..az3 and ws0..ws3 in
    `obs.py` have to name the same physical module in both simulators or a policy sees a
    permuted module vector the moment it moves to 3D."""
    xy = dyn.module_positions(0.5842)
    assert xy.shape == (4, 2)
    off = 0.2921
    expect = np.array([[off, off], [off, -off], [-off, off], [-off, -off]])
    np.testing.assert_allclose(xy, expect, atol=1e-6)
    assert float(np.hypot(*xy[0])) == pytest.approx(0.41309178, abs=1e-7)
    assert dyn.MODULE_CAN_IDS == (7, 13, 9, 11)  # FL, FR, RL, RR on the real bus


def test_quasi_static_normals_give_the_tip_signal():
    """Static tip limit g*a/h = 11.46 m/s^2 sits marginally BELOW mu*g = 11.77, so a
    fully-gripping robot is already at the tipping boundary. 2D cannot tip; it must be
    able to penalize approaching this."""
    p = default_params()
    a = 0.2921
    tip_accel = 9.81 * a / 0.25
    assert tip_accel == pytest.approx(11.462, abs=1e-3)
    assert tip_accel < 1.2 * 9.81
    n = dyn.quasi_static_normals(np.array([[7.34, 0.0]], np.float32), p)
    assert float(n[0, 0]) == pytest.approx(139.79 - 89.5, abs=1.0)  # FL unloads
    assert float(n[0, 2]) == pytest.approx(139.79 + 89.5, abs=1.0)  # RL loads
    n_tip = dyn.quasi_static_normals(np.array([[tip_accel, 0.0]], np.float32), p)
    assert float(n_tip.min()) == pytest.approx(0.0, abs=1e-3)


# --------------------------------------------------------------------- envelope


def _launch_and_stop(ticks_up: int = 200, ticks_down: int = 200) -> np.ndarray:
    sim = Sim2D(worlds=1, robots=1, seed=0, randomizer=None,
                sim_params=Sim2DParams(collisions=False))
    cmd = np.zeros((1, 1, 3), np.float32)
    cmd[0, 0, 0] = 3.5
    v = []
    for i in range(ticks_up + ticks_down):
        if i == ticks_up:
            cmd[...] = 0.0
        sim.step(cmd)
        v.append(float(sim.chassis_speed()[0, 0]))
    return np.array(v)


def test_envelope_p95_reproduces_the_identification():
    """`max_accel` 6.2 and `max_decel` 8.1 are p95 of least-squares slopes over sliding
    100 ms windows on the real logs. Neither is a parameter here — both fall out of a0,
    the droop and the friction circle — so this is the sharpest available check that the
    identified drive law survived implementation."""
    v = _launch_and_stop()
    t = np.arange(len(v)) * DT
    slopes = np.array([np.polyfit(t[i:i + 6], v[i:i + 6], 1)[0] for i in range(len(v) - 5)])
    accel = np.percentile(slopes[slopes > 0.05], 95)
    decel = np.percentile(-slopes[slopes < -0.05], 95)
    assert abs(accel - 6.2) < 0.4, accel
    # A synthetic aligned stop is pure grip-limited braking, so it sits ABOVE the 8.1 p95
    # of real mixed commands. On the real command stream the harness measures 9.34 against
    # the log's own 9.17 (scripts/sim2d_vs_3d.py); do not tune this one against 8.1.
    assert 10.5 < decel <= 1.2 * 9.81, decel
    assert np.max(-np.diff(v) / DT) == pytest.approx(1.2 * 9.81, abs=0.05)


def test_wheel_speeds_stay_together_under_braking():
    """Regression guard. Applying the traction cap to the wheel-speed integration froze the
    load-shed rear wheels at cruise speed while the front spun down, which halved the
    achievable braking. The cap belongs on the force, not on the wheel's acceleration."""
    sim = Sim2D(worlds=1, robots=1, seed=0, randomizer=None,
                sim_params=Sim2DParams(collisions=False))
    cmd = np.zeros((1, 1, 3), np.float32)
    cmd[0, 0, 0] = 3.5
    for _ in range(200):
        sim.step(cmd)
    cmd[...] = 0.0
    spread = 0.0
    for _ in range(30):
        sim.step(cmd)
        ws = sim.out.wheel_speed[0, 0]
        spread = max(spread, float(ws.max() - ws.min()))
    assert spread < 1e-3, spread


def test_load_transfer_does_not_reach_the_friction_cap():
    """cg_height is an estimate, and feeding its front/rear normal split into the per-module
    friction cap makes the two axles saturate at different forces. The residual torque was
    1.94 rad/s of peak yaw and 21 deg of heading drift on a single clean 90 deg strafe with
    omega_cmd identically zero — a policy would learn to rotate by chattering the translate
    axis, which the real robot cannot do."""
    sp = Sim2DParams(collisions=False)
    for cg in (0.0, 0.25, 0.32):
        sim = Sim2D(worlds=1, robots=1, seed=0, randomizer=None,
                    params=default_params(cg_height=cg), sim_params=sp)
        for _ in range(200):
            sim.step(np.array([[(3.5, 0.0, 0.0)]], np.float32))
        peak = 0.0
        for _ in range(100):
            sim.step(np.array([[(0.0, 3.5, 0.0)]], np.float32))
            peak = max(peak, abs(float(sim.state.omega[0, 0])))
        assert peak < 1e-6, (cg, peak)
    # The tip diagnostic still carries it, which is the only thing it is identified enough for.
    assert float(sim.tip_margin()[0, 0]) < 1.0
