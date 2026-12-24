"""The gate that pins sim2d to the 3D sim, and pins the properties a coarsening must have.

`pwrdrive/core/` does not call `dynamics.step_modules` today, so the anti-divergence
argument rests on assertions rather than on a shared call. This file IS that argument:

  * §1 asserts the properties `step_modules` must have to be callable by a 3D host at all
    (dt-invariance, no free direction change, no uncommanded yaw, symmetric limits);
  * §2 asserts the parameter and convention agreements between `pwrdrive/sim2d/params.py`
    and `pwrdrive/config/models.py` field by field — the duplication docs/sim2d.md §9
    records. Every assertion here fails loudly the day one side is edited alone;
  * §3 runs both simulators on the same command windows and bounds their disagreement.

§3 boots MuJoCo and is the only slow test here; the rest is pure numpy.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from pwrdrive.sim2d import dynamics as dyn
from pwrdrive.sim2d.params import FRAME, DomainRandomizer, Sim2DParams, default_params
from pwrdrive.sim2d.world import Sim2D

DT = 0.02


def _rollout(p, cmds, *, dt, substeps, v0=(0.0, 0.0, 0.0)):
    """Integrate `step_modules` directly, in the WORLD frame as `Sim2D.step` does.

    Integrating in the body frame would need the -omega x v_body Coriolis term; carrying
    world velocity and re-deriving the body velocity each substep is both simpler and what
    the host actually does.
    """
    st = dyn.ModuleBankState.zeros((1,), p)
    out = dyn.ModuleBankOutput.zeros((1,), p)
    vel_w = np.array([v0[:2]], np.float32)
    omega = np.array([v0[2]], np.float32)
    yaw = np.zeros(1, np.float32)
    n = dyn.static_normals((1,), p)
    m, moi = np.float32(p.mass), np.float32(p.moi)
    vb = np.zeros((1, 3), np.float32)
    for c in cmds:
        cmd = np.asarray([c], np.float32)
        for k in range(substeps):
            cy, sy = np.cos(yaw), np.sin(yaw)
            vb[:, 0] = cy * vel_w[:, 0] + sy * vel_w[:, 1]
            vb[:, 1] = -sy * vel_w[:, 0] + cy * vel_w[:, 1]
            vb[:, 2] = omega
            dyn.step_modules(st, yaw=yaw, vel_body=vb, cmd_field=cmd, normal_force=n,
                             p=p, dt=dt, new_tick=(k == 0), out=out)
            f, tau = dyn.body_wrench(out)
            vel_w[:, 0] += (cy * f[:, 0] - sy * f[:, 1]) / m * dt
            vel_w[:, 1] += (sy * f[:, 0] + cy * f[:, 1]) / m * dt
            omega = omega + tau / moi * dt
            yaw = dyn.wrap_pi(yaw + omega * dt)
    cy, sy = np.cos(yaw), np.sin(yaw)
    body = np.array([cy[0] * vel_w[0, 0] + sy[0] * vel_w[0, 1],
                     -sy[0] * vel_w[0, 0] + cy[0] * vel_w[0, 1], omega[0]], np.float32)
    return body, st.azimuth[0].copy()


# ------------------------------------------------------- §1 coarsening properties


CASES = {
    "accel": [(3.5, 0.0, 0.0)] * 150,
    "strafe": [(3.5, 0.0, 0.0)] * 80 + [(0.0, 3.5, 0.0)] * 70,
    "unsaturated": [(1.0, 0.0, 0.0)] * 150,
    "yaw": [(0.0, 0.0, 2.0)] * 150,
}


def test_steady_states_are_exactly_dt_invariant_but_for_the_steer_deadband():
    """The identified steady states must not depend on the INTEGRATOR at all: the 3D host
    calling at 4 ms and the 2D host calling at 20 ms have to agree on where the robot ends
    up, or the 2D sim is a different model rather than a coarser one.

    The steer deadband is the one legitimate exception, and it is bounded rather than
    excused. `RobotParams.steer_deadband` is a stiction model, so a settled module's
    azimuth is not a point but a band: whichever substep first carries |err| under 0.026
    rad stops the module there, and a finer step lands closer to the band edge. The gap is
    at most one deadband-sized ZOH increment of azimuth,

        d_theta <= deadband * (1 - exp(-steer_k * dt))  =  0.0020 rad at dt = 20 ms,

    which a chassis carrying |v| shows as |v| * d_theta of cross-axis velocity. Both halves
    run: with the deadband off the agreement is the original exact one, so a regression in
    the integrator cannot hide behind the stiction allowance.
    """
    p = default_params()
    for name, cmds in CASES.items():
        a, _ = _rollout(p, cmds, dt=DT, substeps=1)
        b, _ = _rollout(p, cmds, dt=DT / 5, substeps=5)
        speed = float(np.hypot(a[0], a[1]))
        band = float(p.steer_deadband) * (1.0 - math.exp(-float(p.steer_k) * DT))
        np.testing.assert_allclose(a, b, atol=2e-3 + speed * band, err_msg=name)

    exact = default_params(steer_deadband=0.0)
    for name, cmds in CASES.items():
        a, _ = _rollout(exact, cmds, dt=DT, substeps=1)
        b, _ = _rollout(exact, cmds, dt=DT / 5, substeps=5)
        np.testing.assert_allclose(a, b, atol=2e-3, err_msg=name)


def test_transient_dt_error_converges_instead_of_exploding():
    """On a continuously turning, friction-saturated manoeuvre the two step sizes cannot
    agree exactly — that is ordinary discretization error, and it must SHRINK with dt.

    The law this replaced did the opposite: `dv_body = (twist_des - vel_body)/dt` is
    O(1/dt), and the same blocked-push call gave 147 N at dt=0.02 against 414 N at
    dt=0.004. Free-space velocity was 16% apart in vx and 30% in omega.
    """
    p = default_params()
    cmds = [(3.5 * math.cos(0.05 * i), 3.0 * math.sin(0.03 * i), 2.0 * math.sin(0.02 * i))
            for i in range(200)]
    ref, az_ref = _rollout(p, cmds, dt=DT / 20, substeps=20)
    coarse, az_c = _rollout(p, cmds, dt=DT, substeps=1)
    mid, az_m = _rollout(p, cmds, dt=DT / 5, substeps=5)

    def err(x, ax):
        return float(np.hypot(*(x[:2] - ref[:2]))), abs(float(x[2] - ref[2])), \
            float(np.abs(dyn.wrap_pi(ax - az_ref)).max())

    ev, ew, ea = err(coarse, az_c)
    mv, mw, ma = err(mid, az_m)
    assert ev < 0.25, ev  # 5% of the 3.6 m/s the robot is carrying
    assert ew < 0.05, ew
    assert ea < math.radians(5.0), math.degrees(ea)
    assert mv < 0.4 * ev, (mv, ev)
    assert mw <= ew + 1e-6, (mw, ew)
    assert ma < 0.5 * ea, (ma, ea)


def test_blocked_push_force_is_dt_invariant_and_hits_the_stall_limit():
    p = default_params()
    forces = []
    for dt, substeps in ((DT, 1), (DT / 5, 5), (DT / 20, 20)):
        st = dyn.ModuleBankState.zeros((1,), p)
        out = dyn.ModuleBankOutput.zeros((1,), p)
        n = dyn.static_normals((1,), p)
        vel = np.zeros((1, 3), np.float32)  # pinned: an immovable obstacle
        for _ in range(300):
            for k in range(substeps):
                dyn.step_modules(st, yaw=np.zeros(1, np.float32), vel_body=vel,
                                 cmd_field=np.array([[3.5, 0.0, 0.0]], np.float32),
                                 normal_force=n, p=p, dt=dt, new_tick=(k == 0), out=out)
        forces.append(float(dyn.body_wrench(out)[0][0, 0]))
    assert max(forces) - min(forces) < 0.1, forces
    assert forces[0] == pytest.approx(57.0 * 7.34, rel=1e-3)


def test_direction_change_costs_speed_and_the_azimuth_model_is_on_the_critical_path():
    """The holonomic-point-mass trap in its measurable form. Under the constraint solve the
    velocity vector rotated at CONSTANT magnitude (full 3.62 m/s retained through a 90 deg
    strafe) and the transition took the same time with a near-instant steer as with the
    identified one — the azimuth model was decorative.

    With a slip-proportional law the scrubbing wheel spends its friction budget laterally,
    so the transition time is set by steer_k: 0.38 s at the identified k=4, 0.50 s with an
    effectively instant steer, 0.76 s at k=1.5.
    """
    sp = Sim2DParams(collisions=False)

    def transition(steer_k):
        sim = Sim2D(worlds=1, robots=1, seed=0, randomizer=None, sim_params=sp,
                    params=default_params(steer_k=steer_k))
        for _ in range(200):
            sim.step(np.array([[(3.5, 0.0, 0.0)]], np.float32))
        v0 = float(sim.chassis_speed()[0, 0])
        t, lo = None, v0
        for k in range(200):
            sim.step(np.array([[(0.0, 3.5, 0.0)]], np.float32))
            lo = min(lo, float(sim.chassis_speed()[0, 0]))
            if t is None and float(sim.state.vel[0, 0, 1]) > 3.0:
                t = (k + 1) * DT
        return v0, t, lo

    v0, t_id, lo_id = transition(4.0)
    _, t_fast, lo_fast = transition(400.0)
    _, t_slow, _ = transition(1.5)
    assert t_slow > t_id, (t_slow, t_id)
    assert abs(t_fast - t_id) > 0.05, (t_fast, t_id)
    assert lo_fast < 0.8 * v0, lo_fast
    assert lo_id < v0


def test_pure_translation_generates_no_yaw():
    """A policy must not be able to rotate by chattering the translate axis. The per-module
    load-transfer cap used to sustain -0.218 rad/s of mean yaw and 3.94 rad/s of peak yaw
    under chattered translation with omega_cmd identically zero."""
    sim = Sim2D(worlds=1, robots=1, seed=0, randomizer=None,
                sim_params=Sim2DParams(collisions=False))
    peak = 0.0
    for k in range(1200):
        c = [(3.5, 0.0, 0.0), (0.0, 3.5, 0.0), (-3.5, 0.0, 0.0), (0.0, -3.5, 0.0)][(k // 23) % 4]
        sim.step(np.array([[c]], np.float32))
        peak = max(peak, abs(float(sim.state.omega[0, 0])))
    assert peak < 1e-6, peak
    assert abs(float(sim.state.yaw[0, 0])) < 1e-6


def test_azimuth_error_never_exceeds_ninety_degrees():
    """Angle optimization is ON: max |wrap180(requested - current)| over ~57k real samples
    was 89.87 deg. The reported error used a FRESH setpoint against an ALREADY-INTEGRATED
    azimuth and reached 96.7 deg — a reward reading it saw a state the robot cannot reach."""
    sim = Sim2D(worlds=1, robots=1, seed=0, randomizer=None,
                sim_params=Sim2DParams(collisions=False))
    rng = np.random.default_rng(2)
    worst = 0.0
    for _ in range(5000):
        c = rng.uniform(-1.0, 1.0, 3) * np.array([3.5, 3.5, 7.6])
        sim.step(np.array([[c]], np.float32))
        worst = max(worst, float(np.abs(sim.out.azimuth_error).max()))
    assert worst <= np.pi / 2 + 1e-6, math.degrees(worst)


def test_terminal_velocity_exists_and_no_acceleration_floor_defeats_it():
    p = default_params(max_vel=1e4)
    for cmd in (10.0, 100.0, 1e4):
        vel, _ = _rollout(p, [(cmd, 0.0, 0.0)] * 3000, dt=DT, substeps=1)
        assert float(vel[0]) == pytest.approx(7.34 / 1.36, abs=1e-3), (cmd, vel)


# ------------------------------------- §2 duplicated parameters (docs/sim2d.md §9)


def test_every_duplicated_parameter_still_agrees_with_robot_params():
    """`pwrdrive/config/` is owned by another workflow, so sim2d re-declares these. This is
    the tripwire on that duplication: if either side moves, this fails and docs/sim2d.md §9
    is the list of what to reconcile."""
    from pwrdrive.config.models import RobotParams

    rp = RobotParams()
    p = default_params()
    same = {
        "mass": (rp.mass, p.mass),
        "moi": (rp.moi, p.moi),
        "wheel_cof": (rp.wheel_cof, p.wheel_cof),
        "max_vel": (rp.max_vel, p.max_vel),
        "max_omega": (rp.max_omega, p.max_omega),
        "steer_k": (rp.steer_k, p.steer_k),
        "steer_rate_max": (rp.steer_rate_max, p.steer_rate_cap),
        "steer_delay_ticks": (rp.steer_delay_ticks, p.steer_delay_ticks),
        "command_latency_ticks": (rp.command_latency_ticks, p.command_latency_ticks),
        "module_offset": (rp.module_offset, float(p.module_xy[0, 0])),
        "frame": (2.0 * rp.module_offset, FRAME),
        "module_lever_arm": (rp.module_lever_arm, round(float(np.hypot(*p.module_xy[0])), 3)),
    }
    bad = {k: v for k, v in same.items() if abs(float(v[0]) - float(v[1])) > 2e-3}
    assert not bad, bad


def test_module_order_matches_the_three_d_sim_layout():
    from pwrdrive.config.models import RobotParams

    off = RobotParams().module_offset
    expect = np.array([[off, off], [off, -off], [-off, off], [-off, -off]])
    np.testing.assert_allclose(dyn.module_positions(FRAME), expect, atol=1e-6)


def test_the_three_d_sim_has_no_swerve_model_of_its_own():
    """The inverse of the tripwire this file used to carry. `drivetrain.py` calls
    `step_modules`; what must never come back is a second copy of the actuator chain living
    beside it. Any of these names appearing there again means the divergence has restarted.
    """
    import pwrdrive.core.drivetrain as drivetrain

    src = Path(drivetrain.__file__).read_text()
    assert "step_modules(" in src, "drivetrain.py no longer calls the shared core"
    banned = ("optimizeVector", "np.arctan2(vmy", "_drive_force", "bemf", "steer_rate_max")
    present = [b for b in banned if b in src]
    assert not present, f"a swerve force law is growing back in drivetrain.py: {present}"


def test_domain_randomization_leaves_the_identified_envelope_reachable():
    dr = DomainRandomizer()
    sim = Sim2D(worlds=512, robots=1, seed=7, randomizer=dr,
                sim_params=Sim2DParams(collisions=False))
    cmd = np.zeros((512, 1, 3), np.float32)
    cmd[..., 0] = 3.5
    for _ in range(200):
        sim.step(cmd)
    v = sim.chassis_speed()[:, 0]
    assert v.min() > 3.0, v.min()
    assert v.max() < 5.66, v.max()  # free speed, 6000 rpm / 4.94 * pi * 0.089
    assert v.std() > 0.01


# ---------------------------------------------------- §3 against the running 3D sim


def test_two_simulators_agree_within_their_own_error():
    """Both driven with the same command windows in free space. This is a divergence alarm,
    not an accuracy claim. The accuracy claim is scripts/sim2d_vs_3d.py against the real logs.

    Measured worst window: 0.55 m/s and 0.41 rad/s RMS. The bounds stay under what the slowest
    windows themselves do (0.95 m/s, 0.73 rad/s), so a 2D robot that does not move or does
    not turn cannot pass.
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "sim"))
    from replay import run_sim_window  # type: ignore

    rng = np.random.default_rng(0)
    worst_v = worst_w = 0.0
    for _ in range(6):
        n = 120
        cvx = np.repeat(rng.uniform(-3.5, 3.5, n // 20), 20)
        cvy = np.repeat(rng.uniform(-3.5, 3.5, n // 20), 20)
        cw = np.repeat(rng.uniform(-3.0, 3.0, n // 20), 20)
        out3, truncated_at, _ = run_sim_window(cvx, cvy, cw, 0.0)
        assert truncated_at is None, f"left the open box at tick {truncated_at}"
        k = len(out3["vx"])
        assert np.sqrt(np.mean(out3["vx"] ** 2 + out3["vy"] ** 2)) > 0.9
        assert np.sqrt(np.mean(out3["omega"] ** 2)) > 0.7
        sim = Sim2D(worlds=1, robots=1, seed=0, randomizer=None,
                    sim_params=Sim2DParams(collisions=False))
        v2 = np.empty((k, 3))
        for i in range(k):
            sim.step(np.array([[(cvx[i], cvy[i], cw[i])]], np.float32))
            v2[i] = (*sim.state.vel[0, 0], sim.state.omega[0, 0])
        dv = np.hypot(v2[:, 0] - out3["vx"][:k], v2[:, 1] - out3["vy"][:k])
        worst_v = max(worst_v, float(np.sqrt((dv**2).mean())))
        worst_w = max(worst_w, float(np.sqrt(((v2[:, 2] - out3["omega"][:k]) ** 2).mean())))
    assert worst_v < 0.8, worst_v
    assert worst_w < 0.6, worst_w
