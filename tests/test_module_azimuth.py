"""Module azimuth is real simulated state (DESIGN §3.5, drive_model="module").

The dynamic these tests protect is the one a transfer policy would otherwise learn wrong:
in the holonomic model a robot changes direction instantly, and the force always points
wherever the command asks. On hardware each module has to physically turn first, and until
it has, the force points where the WHEEL points.
"""

from __future__ import annotations

import numpy as np
import pytest

from pwrdrive.config.models import Config, FuelConfig, MatchConfig, RobotEntry, RobotParams
from pwrdrive.core.sim import Controls, Sim

TICK = 0.02
OPEN_LANE = (6.4, 1.0, 0.0)
_MINIMAL_FUEL = FuelConfig(pool_size=1, depot_count=0, chute_count=0, preload=0)


def _sim(start_pose=OPEN_LANE, **rp_kwargs) -> Sim:
    cfg = Config(
        seed=0,
        match=MatchConfig(practice_mode=True),
        fuel=_MINIMAL_FUEL,
        robot_params=RobotParams(**rp_kwargs),
        robots=(RobotEntry(name="r0", start_pose=start_pose),),
    )
    sim = Sim(cfg)
    sim.reset(0)
    return sim


def _step_on_carpet(sim: Sim, c: Controls):
    s = sim.step(c)
    wheels = 0
    for contact in sim._data.contact:
        pair = [sim.model.geom(int(g)).name for g in (contact.geom1, contact.geom2)]
        robot = [name for name in pair if name.startswith("robot0_")]
        if len(robot) == 1:
            other = next(name for name in pair if name not in robot)
            tick = round((s.sim_time - TICK) / TICK)
            assert other == "carpet", f"{robot[0]} touched {other} at tick {tick}"
            wheels += robot[0].startswith("robot0_wheel")
    assert wheels, "no wheel on the carpet"
    return s


def _drive(sim: Sim, cmd, ticks: int):
    c = Controls.zeros(1)
    c.chassis[0] = cmd
    out = []
    for _ in range(ticks):
        s = _step_on_carpet(sim, c)
        theta, s_cmd, phi = sim.module_state()
        out.append((s, theta[0].copy(), s_cmd[0].copy(), phi[0].copy()))
    return out


def test_optimization_is_on_and_bounds_the_excursion_at_90_deg():
    """WheelMover.optimizeVector is live, so no module is ever asked for more than a 90 deg
    move — and a 180 deg command reversal costs NO azimuth travel at all, it flips the
    drive sign instead.

    This is worth a tripwire because the opposite is widely asserted from
    WheelMoverTalonFX.java:144-147, which is `drive(Angle, LinearVelocity)` — the
    UNOPTIMIZED overload, and not the entry point. SwerveDrive.drive0 (SwerveDrive.java:79)
    calls `wheel.getMover().drive(Vec2, double)` = WheelMover.java:52-57, which runs
    optimizeVector (WheelMover.java:6-30) first. The logs agree: max
    |wrap180(requestedAngle - currentAngle)| over the four modules of 2026-08-08_16-55-54 is
    89.87 / 89.74 / 89.47 / 89.07 deg with ZERO samples above 90 deg, which a robot that
    commanded 180 deg azimuth moves could not produce.
    """
    sim = _sim()
    rng = np.random.default_rng(0)
    c = Controls.zeros(1)
    worst = 0.0
    for k in range(200):
        if k % 10 == 0:
            c.chassis[0] = [rng.uniform(-3.5, 3.5), rng.uniform(-3.5, 3.5), rng.uniform(-6.0, 6.0)]
        _step_on_carpet(sim, c)
        theta, _, phi = sim.module_state()
        worst = max(worst, float(np.abs((phi - theta + np.pi) % (2 * np.pi) - np.pi).max()))
    assert worst <= np.pi / 2 + 1e-9, f"module asked for a {np.degrees(worst):.1f} deg move"


def test_a_180_deg_reversal_costs_no_azimuth_travel_but_a_90_deg_turn_does():
    """The optimizer's whole point, and the asymmetry a policy must see: reversing is cheap,
    turning 90 deg is not."""
    sim = _sim()
    _drive(sim, [0.0, 3.5, 0.0], 80)
    theta0 = sim.module_state()[0][0].copy()

    rev = _drive(sim, [0.0, -3.5, 0.0], 40)
    travel_rev = max(
        float(np.abs((th - theta0 + np.pi) % (2 * np.pi) - np.pi).max()) for _, th, _, _ in rev
    )
    assert np.degrees(travel_rev) < 15.0, (
        f"a 180 deg reversal slewed the azimuth {np.degrees(travel_rev):.1f} deg — "
        "optimizeVector is not being applied"
    )

    sim = _sim()
    _drive(sim, [0.0, 3.5, 0.0], 80)
    theta0 = sim.module_state()[0][0].copy()
    turn = _drive(sim, [3.5, 0.0, 0.0], 40)
    travel_turn = max(
        float(np.abs((th - theta0 + np.pi) % (2 * np.pi) - np.pi).max()) for _, th, _, _ in turn
    )
    assert np.degrees(travel_turn) > 70.0, (
        f"a 90 deg direction change only moved the azimuth {np.degrees(travel_turn):.1f} deg"
    )


def test_azimuth_rate_never_exceeds_the_identified_ceiling():
    """350 deg/s is 7.0 deg a tick. The identified gain of 4 1/s on an error of at most 90 deg
    peaks at 6.9 deg a tick, below the ceiling, so a tenfold gain is what makes it bind."""
    worst = {}
    for steer_k in (4.0, 40.0):
        sim = _sim(start_pose=(8.3, 4.0, 0.0), steer_k=steer_k)
        c = Controls.zeros(1)
        rng = np.random.default_rng(1)
        prev = sim.module_state()[0][0].copy()
        worst[steer_k] = 0.0
        for k in range(300):
            if k % 7 == 0:
                c.chassis[0] = [
                    rng.uniform(-3.5, 3.5), rng.uniform(-3.5, 3.5), rng.uniform(-7.6, 7.6)
                ]  # fmt: skip
            _step_on_carpet(sim, c)
            th = sim.module_state()[0][0]
            moved = np.degrees(np.abs((th - prev + np.pi) % (2 * np.pi) - np.pi).max())
            worst[steer_k] = max(worst[steer_k], float(moved))
            prev = th.copy()
    assert 6.5 < worst[4.0] < 7.0
    assert worst[40.0] == pytest.approx(7.0, abs=0.01)


def test_azimuth_closes_on_its_command_at_4_per_second():
    """One tick of latency, then a 90 deg step has 90 exp(-4 t) left."""
    hist = _drive(_sim(), [0.0, 3.5, 0.0], 31)
    turned = [np.degrees(theta).mean() for _, theta, _, _ in hist]
    assert turned[0] == 0.0
    assert [turned[10], turned[20], turned[30]] == pytest.approx([49.6, 71.8, 81.8], abs=0.3)


def test_force_follows_the_wheel_not_the_command():
    """From rest with the modules pointing +x, a pure +y command must push the robot +x
    first. This is the identified coupling law: the module delivers force ALONG ITS ACTUAL
    HEADING, so cos(azimuth error) scaling and the sin(error) side force fall out of the
    geometry instead of being fitted. The holonomic model pushes +y immediately and gains a
    sideways launch the real robot does not have."""
    v = {}
    for model in ("chassis", "module"):
        sim = _sim(drive_model=model)
        # 40 -> 110 ticks: under the drive torque law the robot needs ~2 s to converge on
        # 3.5 m/s (it used to ride a 6.2 m/s^2 command envelope and get there in 0.9 s), so
        # 40 ticks no longer reaches the commanded direction. The lurch itself is unchanged.
        hist = _drive(sim, [0.0, 3.5, 0.0], 110)
        v[model] = np.array(
            [[float(s.robot_vel[0, 0]), float(s.robot_vel[0, 1])] for s, *_ in hist]
        )

    vx, vy = v["module"][:, 0], v["module"][:, 1]
    # The lurch: through the first ~9 ticks the robot is moving mostly along the WHEEL (+x)
    # while it was commanded +y.
    assert vx.max() > 0.5, f"no along-wheel lurch (peak vx {vx.max():.3f} m/s)"
    assert np.all(vx[1:9] > vy[1:9]), "robot followed the command instead of the wheel"
    assert vy[-1] > 3.0, f"never reached the commanded direction (vy {vy[-1]:.2f} m/s)"
    # The holonomic model has no such thing: it pushes straight at the command from tick 1.
    assert np.abs(v["chassis"][:, 0]).max() < 0.05, (
        "the holonomic reference lurched too — the comparison is not measuring the azimuth"
    )


def test_aligned_module_force_is_the_torque_law_and_nothing_else():
    """With the azimuth aligned and held, the applied force must be exactly what the drive
    torque law computes from the module's rolling speed — no residual stiffness, no leftover
    holonomic term.

    This replaces a continuity check that asserted the module path and the holonomic tracker
    agree when aligned. That equality was a property of the AZIMUTH increment, where both
    paths shared ``kp_linear``; the drive torque law deliberately destroys it, because a
    velocity-error spring and a current-limited motor are not the same object. The property
    worth keeping is the stronger one: the force the sim applies is reproducible from the
    published constants and the state the debug accessor exposes."""
    rp = RobotParams()
    ke_w = rp.motor_ke * rp.drive_gear_ratio / rp.wheel_radius
    circ = 2 * np.pi * rp.wheel_radius
    kp_w, kv_w = rp.drive_kp / circ, rp.drive_kv / circ

    # Facing field +y and commanded field +y: the modules start at 0 rad and are commanded
    # to 0 rad, so the azimuth never moves and every module is in the same state.
    sim = _sim(start_pose=(3.0, 1.0, np.pi / 2))
    worst = 0.0
    for _ in range(90):
        _step_on_carpet(sim, _cmd([0.0, 3.5, 0.0]))
        theta, s_cmd, _ = sim.module_state()
        v_roll, i_stat, v_bus = sim.module_drive_state()
        assert float(np.abs(theta).max()) < 1e-9, "azimuth moved; the test is not aligned"
        v_cmd = np.clip(
            kv_w * s_cmd[0] + kp_w * (s_cmd[0] - v_roll[0]), -v_bus[0], v_bus[0]
        )
        i_open = np.clip(
            (v_cmd - ke_w * v_roll[0]) / rp.motor_resistance,
            -rp.drive_stator_limit,
            rp.drive_stator_limit,
        )
        v_app = ke_w * v_roll[0] + i_open * rp.motor_resistance
        over = i_open * v_app > rp.drive_supply_limit * v_bus[0]
        root = (
            -ke_w * v_roll[0]
            + np.sqrt(
                (ke_w * v_roll[0]) ** 2
                + 4 * rp.motor_resistance * rp.drive_supply_limit * v_bus[0]
            )
        ) / (2 * rp.motor_resistance)
        expect = np.where(over, np.minimum(root, rp.drive_stator_limit), i_open)
        worst = max(worst, float(np.abs(expect - i_stat[0]).max()))
    assert worst < 1e-9, f"applied stator current differs from the torque law by {worst:.3e} A"


def _cmd(chassis):
    c = Controls.zeros(1)
    c.chassis[0] = chassis
    return c


def test_module_state_resets_with_the_sim():
    """reset() is the only determinism hook (sim.py), so every module array has to zero
    there or two runs of the same seed diverge."""
    sim = _sim()
    _drive(sim, [2.0, 2.0, 3.0], 40)
    assert np.abs(sim.module_state()[0]).max() > 0.1, "azimuth never moved; test is vacuous"
    sim.reset(0)
    theta, s_cmd, phi = sim.module_state()
    assert theta.max() == pytest.approx(0.0) and theta.min() == pytest.approx(0.0)
    assert s_cmd.max() == pytest.approx(0.0) and phi.max() == pytest.approx(0.0)
