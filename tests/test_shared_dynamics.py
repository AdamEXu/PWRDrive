"""The single-drivetrain gate.

`pwrdrive/dynamics/swerve.py` is the only swerve actuator + traction model in the
repository. Three things have to hold for that to stay true, and each has a section here:

  §1 the constants live in ONE place — `RobotParams` — and nothing downstream re-declares
     them;
  §2 the 3D host really does drive the core, at the right cadence: five 4 ms substeps per
     50 Hz tick with `new_tick` on the first, reproducing a checked-in golden trace that
     the 2D host's cadence must also reproduce at 20 ms;
  §3 the fast `"tracker"` surrogate stays a coarsening of the `"torque"` reference rather
     than drifting into a second model.
"""

from __future__ import annotations

import ast
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from pwrdrive.config.models import Config, DomainRandomization, RobotEntry, RobotParams
from pwrdrive.core.sim import Controls, Sim
from pwrdrive.dynamics import (
    FROM_ROBOT_PARAMS,
    ModuleBankOutput,
    ModuleBankState,
    SwerveParams,
    body_wrench,
    from_robot_params,
    module_positions,
    step_modules,
)
from pwrdrive.dynamics import swerve as core

GOLDEN = Path(__file__).parent / "data" / "swerve_golden_trace.json"
SUBSTEPS = 5
TICK = 0.02

# A command sequence that exercises everything the contract has: a launch, a 90 deg
# direction change at speed (where the azimuth model is load-bearing), a reversal through
# the optimizer's 180 deg flip, a pure spin, and a release.
COMMANDS = [(3.5, 0.0, 0.0)] * 12 + [(0.0, 3.5, 0.0)] * 12 + [(-3.5, -1.0, 2.0)] * 12 + \
           [(0.0, 0.0, 6.0)] * 12 + [(0.0, 0.0, 0.0)] * 12


def _params(law: str) -> SwerveParams:
    return from_robot_params(RobotParams(), drive_law=law, dtype=np.float64)


def _rollout(law: str, dt: float, substeps: int) -> dict:
    """Free-space rollout of the core alone, integrated the way any host integrates it.

    No MuJoCo, no `Sim2D` — just `step_modules` plus semi-implicit Euler, so the trace is a
    property of the CONTRACT and not of either host's integrator.
    """
    p = _params(law)
    st = ModuleBankState.zeros((1,), p, dtype=np.float64)
    out = ModuleBankOutput.zeros((1,), p, np.float64)
    n = core.static_normals((1,), p, np.float64)
    vel_w = np.zeros((1, 2))
    omega = np.zeros(1)
    yaw = np.zeros(1)
    vb = np.zeros((1, 3))
    m, moi = float(p.mass), float(p.moi)
    for c in COMMANDS:
        for k in range(substeps):
            cy, sy = np.cos(yaw), np.sin(yaw)
            vb[:, 0] = cy * vel_w[:, 0] + sy * vel_w[:, 1]
            vb[:, 1] = -sy * vel_w[:, 0] + cy * vel_w[:, 1]
            vb[:, 2] = omega
            step_modules(st, yaw=yaw, vel_body=vb, cmd_field=np.array([c]), normal_force=n,
                         p=p, dt=dt, new_tick=(k == 0), out=out)
            f, tau = body_wrench(out)
            vel_w[:, 0] += (cy * f[:, 0] - sy * f[:, 1]) / m * dt
            vel_w[:, 1] += (sy * f[:, 0] + cy * f[:, 1]) / m * dt
            omega = omega + tau / moi * dt
            yaw = core.wrap_pi(yaw + omega * dt)
    return {
        "vel": vel_w[0].tolist(),
        "omega": float(omega[0]),
        "yaw": float(yaw[0]),
        "azimuth": st.azimuth[0].tolist(),
        "force_body": out.force_body[0].tolist(),
        "vbus": float(st.vbus[0]),
    }


# ------------------------------------------------------------- §1 one home per constant


def test_the_core_defaults_match_robot_params():
    """`swerve.py` may not import `pwrdrive.config`, so its dataclass defaults are a
    literal second copy of every constant. They are allowed to exist only as long as they
    are equal: this is what makes editing `RobotParams` alone safe."""
    rp = RobotParams()
    fallback = SwerveParams(module_xy=module_positions(2.0 * rp.module_offset))
    bad = {}
    for field, source in FROM_ROBOT_PARAMS.items():
        a, b = getattr(fallback, field), getattr(rp, source)
        if abs(float(a) - float(b)) > 1e-9:
            bad[field] = (a, b)
    assert not bad, f"swerve.py defaults have drifted from RobotParams: {bad}"


def test_no_host_redeclares_an_identified_constant():
    """The numbers named in the brief — drive tau, gain, a0, droop, steer k, the rate cap,
    the encoder quantum, the coefficient of friction — must appear as a literal in exactly
    one file. Anywhere else they are a second source that can drift silently."""
    rp = RobotParams()
    values = {
        "drive_tau": rp.drive_tau,
        "drive_gain": rp.drive_gain,
        "accel_a0": rp.accel_a0,
        "accel_droop": rp.accel_droop,
        "steer_k": rp.steer_k,
        "steer_rate_max": rp.steer_rate_max,
        "wheel_cof": rp.wheel_cof,
        "module_lat_kp": rp.module_lat_kp,
    }
    repo = Path(__file__).resolve().parents[1]
    hosts = [
        repo / "pwrdrive" / "core" / "drivetrain.py",
        repo / "pwrdrive" / "sim2d" / "world.py",
        repo / "pwrdrive" / "sim2d" / "params.py",
    ]
    # Only literals BOUND to something count. A bare 4.0 inside `4.0 * a2` is arithmetic;
    # `steer_k = 4.0` or `steer_k=4.0` is a second declaration, and that is the failure
    # mode — the shipped steer gain and mu are round enough to collide with everything.
    offenders = []
    for path in hosts:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.keyword)):
                bound = [node.value]
            elif isinstance(node, ast.arguments):
                bound = [*node.defaults, *(d for d in node.kw_defaults if d is not None)]
            else:
                continue
            for v in bound:
                # Floats only: a physical constant is always written with a decimal point,
                # and integer counts (`_INTAKE_STREAMS = 4`) collide with steer_k = 4.0.
                if not (isinstance(v, ast.Constant) and isinstance(v.value, float)):
                    continue
                for name, value in values.items():
                    if abs(v.value - value) < 1e-12:
                        offenders.append(f"{path.name}:{v.lineno}: {name} = {value}")
    assert not offenders, "identified constants re-declared outside RobotParams:\n" + "\n".join(
        offenders
    )


def test_the_two_dimensional_randomizer_draws_the_configured_ranges():
    """Both simulators randomize the same plant, so both must randomize it over the same
    intervals. `DomainRandomization` owns the provenance of every one of them."""
    from pwrdrive.sim2d.params import DomainRandomizer

    dr, cfg = DomainRandomizer(), DomainRandomization()
    for name in ("drive_tau", "drive_gain", "accel_a0", "accel_droop", "steer_k",
                 "wheel_cof", "mass", "moi", "cg_height"):
        got, want = getattr(dr, name), getattr(cfg, name)
        assert (got.lo, got.hi) == want, f"{name}: sim2d {got} vs config {want}"
    lo, hi = cfg.steer_delay_ticks
    assert dr.steer_delay_ticks == tuple(range(lo, hi + 1))


def test_snapshot_covers_every_field_of_the_shared_state():
    """A white-box force probe calls `apply_substep` out of band and must restore the core
    exactly. A field added to `ModuleBankState` that snapshot does not carry makes the
    probe silently mutate the plant."""
    from pwrdrive.core.drivetrain import _BANK_FIELDS, _OUT_FIELDS

    assert set(_BANK_FIELDS) == set(ModuleBankState.__slots__)
    assert set(_OUT_FIELDS) | {"module_xy"} == set(ModuleBankOutput.__slots__)


# --------------------------------------------------- §2 the tick/substep contract, pinned


def test_golden_trace_is_reproduced_at_both_hosts_step_sizes():
    """The checked-in trace is the contract's own output, and the 3D host's 4 ms x 5
    cadence has to land on it as squarely as the 2D host's single 20 ms step.

    This is the mechanism that catches a `new_tick` scheduling error, which is otherwise
    invisible: firing it every substep deletes the intra-tick staleness of the field->body
    rotation (8.7 deg of chassis yaw per tick at 7.6 rad/s) and firing it never freezes the
    setpoint at zero. Both are small enough to hide inside an accuracy tolerance and large
    enough to break transfer.
    """
    golden = json.loads(GOLDEN.read_text())
    fine = _rollout("torque", TICK / SUBSTEPS, SUBSTEPS)
    coarse = _rollout("torque", TICK, 1)
    for key, ref in golden["substep"].items():
        np.testing.assert_allclose(fine[key], ref, rtol=0, atol=1e-9, err_msg=key)
    for key, ref in golden["tick"].items():
        np.testing.assert_allclose(coarse[key], ref, rtol=0, atol=1e-9, err_msg=key)
    # The two cadences are the same model, not merely two recorded numbers.
    assert abs(fine["omega"] - coarse["omega"]) < 0.05
    np.testing.assert_allclose(fine["vel"], coarse["vel"], atol=0.15)


def test_new_tick_fires_once_per_control_tick_in_the_three_d_host():
    """The 3D sim steps physics at 4 ms with 5 substeps per 50 Hz control tick. Assert the
    schedule at the call site rather than inferring it from a trajectory."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = Sim(Config(robots=(RobotEntry(name="r0", start_pose=(3.0, 4.0, 0.0)),)))
        sim.reset(0)
    flags: list[bool] = []
    real = core.step_modules

    def spy(state, **kw):
        flags.append(kw["new_tick"])
        return real(state, **kw)

    import pwrdrive.core.drivetrain as drivetrain

    drivetrain.step_modules = spy
    try:
        c = Controls.zeros(1)
        c.chassis[0] = [2.0, 1.0, 0.5]
        for _ in range(10):
            sim.step(c)
    finally:
        drivetrain.step_modules = real
    assert len(flags) == 10 * SUBSTEPS, len(flags)
    assert flags == [i % SUBSTEPS == 0 for i in range(len(flags))]


def test_the_three_d_host_applies_exactly_the_cores_wrench():
    """Whatever the core returns is what MuJoCo sees, at the module CONTACT PATCHES.
    Recomputed independently from `module_ground_force` so a sign or frame error in the
    adapter cannot cancel itself out.

    The patch is `cg_height` below the CoM, so all three moments are checked, not just yaw:
    the pitch and roll channels the host used to hard-zero are the whole point. The lever
    arm carries the body's full attitude while the ground force stays horizontal — the yaw
    moment is therefore NOT the flat body-frame `sum(r x f)`, and differs from it by 0.2%
    at the fifth of a degree this manoeuvre tilts the robot."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = Sim(Config(robots=(RobotEntry(name="r0", start_pose=(3.0, 4.0, 0.0)),)))
        sim.reset(0)
    dt = sim._drivetrain  # noqa: SLF001
    bid = sim._body_ids[0]  # noqa: SLF001
    rp = RobotParams()
    r = module_positions(2.0 * rp.module_offset, np.float64)
    patch = np.concatenate([r, np.full((4, 1), -rp.cg_height)], axis=1)
    inner = dt.apply_substep
    checked = [0]

    def check(data, controls, tick_dt):
        inner(data, controls, tick_dt)
        f_ground, _ = dt.module_ground_force()
        theta = dt._bank.azimuth + dt._p.angle_offset  # noqa: SLF001
        ux, uy = np.cos(theta), np.sin(theta)
        fmx = f_ground[..., 0] * ux - f_ground[..., 1] * uy
        fmy = f_ground[..., 0] * uy + f_ground[..., 1] * ux
        cy, sy = float(data.xmat[bid, 0]), float(data.xmat[bid, 3])
        h = math.hypot(cy, sy)
        cy, sy = cy / h, sy / h
        fwx = cy * fmx - sy * fmy
        fwy = sy * fmx + cy * fmy
        arm = (data.xmat[bid].reshape(3, 3) @ patch.T).T
        tau_x = -(arm[:, 2] * fwy).sum(-1)
        tau_y = (arm[:, 2] * fwx).sum(-1)
        tau_z = (arm[:, 0] * fwy - arm[:, 1] * fwx).sum(-1)
        applied = data.xfrc_applied[bid]
        np.testing.assert_allclose(
            [applied[0], applied[1], applied[3], applied[4], applied[5]],
            [fwx.sum(-1)[0], fwy.sum(-1)[0], tau_x[0], tau_y[0], tau_z[0]],
            rtol=2e-3,
            atol=1e-6,
        )
        assert applied[2] == 0.0, "the ground reaction acquired a vertical component"
        checked[0] += 1

    dt.apply_substep = check
    c = Controls.zeros(1)
    for k in range(40):
        c.chassis[0] = [3.5 * math.cos(0.2 * k), 2.0 * math.sin(0.13 * k), 1.5]
        sim.step(c)
    assert checked[0] == 40 * SUBSTEPS


def test_domain_randomization_reaches_the_core_as_shape_not_as_a_second_path():
    """A per-robot draw must arrive inside `step_modules` as an array, so there is exactly
    one code path whether or not randomization is on."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = Sim(Config(robots=tuple(RobotEntry(name=f"r{i}", start_pose=(3.0 + i, 4.0, 0.0))
                                      for i in range(3)),
                         dr=DomainRandomization(enabled=True)))
        sim.reset(1)
    p = sim._drivetrain._p  # noqa: SLF001
    assert np.shape(p.mass) == (3,) and len(set(np.asarray(p.mass).tolist())) == 3
    assert np.shape(p.steer_k) == (3, 4)
    assert np.shape(p.drive_efficiency) == (3, 4)
    assert np.shape(p.angle_offset) == (3, 4)


# ------------------------------------------------- §3 the surrogate is still a coarsening


def test_the_tracker_surrogate_tracks_the_torque_law():
    """`"tracker"` exists for throughput, and it is only legitimate while it stays a
    coarsening of the reference law. This bounds it on what a transfer policy actually
    learns — how fast the robot gets to speed, and where it stops accelerating — at the
    gap MEASURED today, so any further drift fails here.

    The gap is real and is not a tolerance to be widened. On a full-envelope launch from
    rest the two laws cross: the torque law starts at 9.48 m/s^2 (bus at open circuit, no
    back-EMF) and droops hard as the supply limit and pack sag bite, while the surrogate
    starts at the IDENTIFIED a0 = 7.34 and droops linearly. Peak disagreement is
    2.14 m/s^2, at v = 0. They agree on the endpoints — 3.52 vs 3.62 m/s under a 3.5 m/s
    command — but the surrogate reaches 90% of command in 0.66 s against 0.86 s.

    That 0.20 s is the last live divergence between the two simulators and it is recorded
    in docs/sim2d.md §9.4: the identification's a0 and the forward motor model disagree
    about launch, and no held-out log exists to say which is right. Whoever settles it
    should tighten these bounds, not relax them.
    """
    ref = _rollout("torque", TICK, 1)
    sur = _rollout("tracker", TICK, 1)
    assert np.hypot(*(np.array(ref["vel"]) - np.array(sur["vel"]))) < 0.6
    assert abs(ref["omega"] - sur["omega"]) < 0.6

    def profile(law):
        p = _params(law)
        st = ModuleBankState.zeros((1,), p, dtype=np.float64)
        out = ModuleBankOutput.zeros((1,), p, np.float64)
        n = core.static_normals((1,), p, np.float64)
        v, hist = 0.0, []
        for _ in range(400):
            vb = np.array([[v, 0.0, 0.0]])
            step_modules(st, yaw=np.zeros(1), vel_body=vb,
                         cmd_field=np.array([[3.5, 0.0, 0.0]]), normal_force=n, p=p,
                         dt=TICK, new_tick=True, out=out)
            a = float(body_wrench(out)[0][0, 0]) / float(p.mass)
            hist.append((v, a))
            v += a * TICK
        rise = next(i for i, (vv, _) in enumerate(hist) if vv >= 0.9 * 3.5) * TICK
        return v, hist, rise

    v_ref, h_ref, t_ref = profile("torque")
    v_sur, h_sur, t_sur = profile("tracker")
    assert abs(v_ref - v_sur) < 0.15, (v_ref, v_sur)  # steady state
    assert abs(t_ref - t_sur) < 0.25, (t_ref, t_sur)  # rise time
    grid = np.linspace(0.0, min(v_ref, v_sur) * 0.97, 20)
    a_ref = np.interp(grid, [x for x, _ in h_ref], [a for _, a in h_ref])
    a_sur = np.interp(grid, [x for x, _ in h_sur], [a for _, a in h_sur])
    assert float(np.abs(a_ref - a_sur).max()) < 2.3, list(zip(a_ref, a_sur, strict=True))


def test_a_blocked_robot_pushes_the_same_under_both_laws():
    """Pushing honesty is the property the friction circle exists for, and it has to be the
    same physics in both simulators or defense transfers from one and not the other."""
    forces = {}
    for law in ("torque", "tracker"):
        p = _params(law)
        st = ModuleBankState.zeros((1,), p, dtype=np.float64)
        out = ModuleBankOutput.zeros((1,), p, np.float64)
        n = core.static_normals((1,), p, np.float64)
        for _ in range(200):
            step_modules(st, yaw=np.zeros(1), vel_body=np.zeros((1, 3)),
                         cmd_field=np.array([[3.5, 0.0, 0.0]]), normal_force=n, p=p,
                         dt=TICK, new_tick=True, out=out)
        forces[law] = float(body_wrench(out)[0][0, 0])
    assert forces["torque"] == pytest.approx(forces["tracker"], rel=0.15), forces
    # Neither may exceed what four contact patches can hold.
    mu_n = float(RobotParams().wheel_cof * RobotParams().mass * 9.81)
    for law, f in forces.items():
        assert f <= mu_n + 1e-6, (law, f, mu_n)
