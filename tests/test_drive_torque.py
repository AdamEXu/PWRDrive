"""The drive torque law (DESIGN §3.5, RobotParams drive_* / battery_* block).

Every acceleration property of the sim is an OUTCOME of one law -- the robot's own Phoenix
VelocityVoltage loop on the Kraken's torque-speed line, bounded by the two current limits
and by a battery with internal resistance. Nothing here is a fitted acceleration constant,
so these tests are written against quantities derivable from the shipped constants, and the
last one compares the EMERGENT closed-loop response against the values the hardware
identification produced independently.

Lanes: y = 5.7 is clear the whole 15 m length of the field (checked by driving +x from
x = 1.0 and watching for any yaw or y excursion); the torque law needs several seconds and
~14 m to converge on its free speed, so shorter lanes measure acceleration, not envelopes.

Every run here commands the wrist to BOTTOM. The bus gates below are calibrated against
drivetrain-only statistics from the real log, and `pwrdrive/dynamics/power.py` refers its
accessory load to exactly that pose (`PowerParams.standing_a`), so pinning the arm to its
stop is what keeps these tests measuring the drivetrain. Left on AUTO the arm raises to
MIDDLE at the 20 A smart limit for the first second of every launch, which is a real 0.75 V
of extra sag and is gated on its own in `tests/test_power.py`.
"""

from __future__ import annotations

import math

import numpy as np

from pwrdrive.config.models import Config, FuelConfig, MatchConfig, RobotEntry, RobotParams
from pwrdrive.core.sim import WRIST_CMD_BOTTOM, Controls, Sim

TICK = 0.02
_NO_FUEL = FuelConfig(pool_size=0, depot_count=0, chute_count=0, preload=0)
# A lane with nothing in it. y = 5.7 was not one: it runs straight over `bump_blue_high`
# (y 4.552-6.786, x 3.96-5.29), which used to cost a crossing 0.060 s and now costs real
# speed, so a droop measured along it was measuring the terrain. y = 0.8 clears both low
# bumps (y >= 1.283) and the trench legs for the whole x span these tests use.
LANE = (1.0, 0.8, 0.0)


def _sim(start_pose=LANE, **rp_kwargs) -> Sim:
    cfg = Config(
        seed=0,
        match=MatchConfig(practice_mode=True),
        fuel=_NO_FUEL,
        robot_params=RobotParams(**rp_kwargs),
        robots=(RobotEntry(name="r0", start_pose=start_pose),),
    )
    sim = Sim(cfg)
    sim.reset(0)
    return sim


def _controls(cmd) -> Controls:
    c = Controls.zeros(1)
    c.chassis[0] = cmd
    c.wrist_cmd[0] = WRIST_CMD_BOTTOM  # see the module docstring
    return c


def _drive(sim: Sim, cmd, ticks: int):
    c = _controls(cmd)
    return [sim.step(c) for _ in range(ticks)]


def _consts(rp: RobotParams):
    kt_gr = rp.motor_kt * rp.drive_gear_ratio / rp.wheel_radius
    ke_w = rp.motor_ke * rp.drive_gear_ratio / rp.wheel_radius
    return kt_gr, ke_w


def test_terminal_velocity_exists_and_is_the_back_emf_limit():
    """There is a real free speed, and it is set by back-EMF against the bus, not by a
    clamp. Held at a command well above it for 3.8 s the robot converges from below and
    never exceeds V_oc / kE_w.

    This is the property the plan's ``drive_a_min`` floor destroyed: a model that keeps a
    minimum acceleration has no terminal velocity at all and will hand a policy a top speed
    the robot cannot reach."""
    rp = RobotParams(max_vel=8.0)
    _, ke_w = _consts(rp)
    ceiling = rp.battery_v_oc / ke_w
    sim = _sim(max_vel=8.0)
    peak = 0.0
    for st in _drive(sim, [8.0, 0.0, 0.0], 190):
        peak = max(peak, float(st.robot_vel[0, 0]))
        if float(st.robot_pose[0, 0]) > 15.0:
            break
    assert peak <= ceiling + 0.05, (
        f"reached {peak:.3f} m/s against a back-EMF ceiling of {ceiling:.3f} — the bus "
        "cannot push a wheel past its own free speed"
    )
    assert peak > 0.85 * ceiling, (
        f"only reached {peak:.3f} m/s of a {ceiling:.3f} m/s free speed in 3.8 s and 14 m; "
        "the model has lost its top end"
    )


def test_force_authority_is_symmetric_in_wheel_direction():
    """A module reversed by optimizeVector gets exactly the authority of one that is not.

    Plan v1 clipped acceleration on one side only, which handed a 66% free bonus to any
    direction change that flipped a module's sign — a policy finds that immediately. Here
    the only bounds are +-drive_stator_limit and the supply quadratic, both of which act on
    |I|, so the two cases must agree to numerical noise rather than to a tolerance."""
    peaks = {}
    for yaw, label in ((0.0, "flip"), (math.pi, "no flip")):
        # Spawned at heading `yaw` and commanded -x in the FIELD frame: at yaw = 0 the
        # modules sit at 0 rad and the command is 180 deg away, so optimizeVector flips
        # them and drives the wheels backwards; at yaw = pi they are already aligned.
        sim = _sim((8.0, 5.7, yaw))
        v = [0.0] + [abs(float(st.robot_vel[0, 0])) for st in _drive(sim, [-3.5, 0.0, 0.0], 6)]
        peaks[label] = float(np.polyfit(np.arange(len(v)) * TICK, v, 1)[0])
    lo, hi = min(peaks.values()), max(peaks.values())
    assert hi / lo < 1.03, f"reversed modules get {hi / lo:.3f}x the authority: {peaks}"


def test_acceleration_droops_with_speed():
    """Acceleration falls with speed because back-EMF eats the available voltage and the
    supply limit converts the rest into less current. A constant-``max_accel`` model cannot
    express this, and forcing c = 0 in the hardware identification cost +6.9% pooled RMSE.

    The drop is asserted against the LAW, not against a fitted droop: the ratio of the
    supply-limited stator current at 0.5 and 3.0 m/s is computable from the constants."""
    rp = RobotParams()
    kt_gr, ke_w = _consts(rp)

    def ceiling(v: float, v_bus: float) -> float:
        b = ke_w * v
        i = (-b + math.sqrt(b * b + 4 * rp.motor_resistance * rp.drive_supply_limit * v_bus)) / (
            2 * rp.motor_resistance
        )
        return 4.0 * rp.drive_efficiency * kt_gr * min(i, rp.drive_stator_limit) / rp.mass

    # One uninterrupted full-command launch, so every sample is at the ceiling and the bus
    # is in the same (fully loaded) state throughout. Stepping from a settled cruise instead
    # mixes an unsettled starting velocity into the slope.
    sim = _sim(max_vel=8.0)
    v = np.array([0.0] + [float(st.robot_vel[0, 0]) for st in _drive(sim, [8.0, 0.0, 0.0], 110)])
    a = np.diff(v) / TICK
    _, _, v_bus = sim.module_drive_state()
    measured = {}
    for probe in (0.5, 3.0):
        k = int(np.argmin(np.abs(v[1:] - probe)))
        measured[probe] = float(a[k])
    drop = measured[0.5] - measured[3.0]
    predicted = ceiling(0.5, float(v_bus[0])) - ceiling(3.0, float(v_bus[0]))
    assert drop > 2.0, f"only {drop:.2f} m/s^2 of droop between 0.5 and 3.0 m/s: {measured}"
    assert abs(drop - predicted) < 0.35 * predicted, (
        f"measured droop {drop:.2f} m/s^2 vs the law's {predicted:.2f}"
    )


def test_stall_push_is_motor_limited_and_the_bus_sags_to_match():
    """Pinned against a wall the module has no back-EMF, so the battery is what limits it:
    each module draws drive_supply_limit, the pack drops by R_pack times the total, and the
    stator current settles at sqrt(I_supply * V_bus / R). The traction circle never enters."""
    rp = RobotParams()
    kt_gr, _ = _consts(rp)
    sim = _sim((14.6, 6.5, 0.0))
    _drive(sim, [3.5, 0.0, 0.0], 130)
    _, i_stat, v_bus = sim.module_drive_state()

    expect_v = rp.battery_v_oc - rp.battery_r_pack * 4.0 * rp.drive_supply_limit
    expect_i = min(
        rp.drive_stator_limit,
        math.sqrt(rp.drive_supply_limit * expect_v / rp.motor_resistance),
    )
    assert abs(float(v_bus[0]) - expect_v) < 0.05, (
        f"stalled bus {float(v_bus[0]):.3f} V, expected {expect_v:.3f}"
    )
    assert abs(float(np.abs(i_stat).max()) - expect_i) < 1.0, (
        f"stalled stator current {float(np.abs(i_stat).max()):.1f} A, expected {expect_i:.1f}"
    )
    stall = 4.0 * rp.drive_efficiency * kt_gr * expect_i
    assert stall < rp.wheel_cof * rp.mass * 9.81, (
        "this robot is supposed to be motor-limited when pushing, not traction-limited"
    )


def test_braking_beats_acceleration_at_the_same_speed():
    """The one law is deliberately ASYMMETRIC above the speed where the supply limit bites:
    Phoenix's supply limit caps battery DRAW, so regenerative braking sees only the stator
    limit while motoring is power-limited. That asymmetry is not a modelling convenience —
    it is what the log shows. Demand-gated with the same estimator on
    2026-08-08_16-55-54 (scripts/sim/replay.py, ``binned_accel``), the real robot's medians
    in the 1-2 m/s bin are 4.12 m/s^2 accelerating and 9.28 braking."""
    rp = RobotParams()
    out, peak_i = {}, {}
    for target, key in ((8.0, "accel"), (0.0, "brake")):
        sim = _sim(max_vel=8.0)
        _drive(sim, [2.0, 0.0, 0.0], 90)
        v = [float(sim.state().robot_vel[0, 0])]
        worst = 0.0
        for st in _drive(sim, [target, 0.0, 0.0], 6):
            v.append(float(st.robot_vel[0, 0]))
            worst = max(worst, float(np.abs(sim.module_drive_state()[1]).max()))
        out[key] = float(np.polyfit(np.arange(len(v)) * TICK, v, 1)[0])
        peak_i[key] = worst
    assert -out["brake"] > 1.5 * out["accel"], (
        f"braking {-out['brake']:.2f} vs accel {out['accel']:.2f} m/s^2 at 2 m/s — the "
        "supply limit is not biting, so the model has gone symmetric"
    )
    # The mechanism, asserted directly rather than through the chassis (where the modules'
    # lateral forces also contribute): braking runs the stator limit, motoring does not.
    assert peak_i["brake"] > 0.98 * rp.drive_stator_limit, (
        f"braking peaked at {peak_i['brake']:.1f} A — regen should reach the stator limit"
    )
    assert peak_i["accel"] < 0.75 * rp.drive_stator_limit, (
        f"motoring reached {peak_i['accel']:.1f} A at 2 m/s — the supply limit is not binding"
    )


def test_emergent_response_matches_the_hardware_identification():
    """ACCEPTANCE. The identified drive response was fitted on hardware
    (requestedMps -> currentSpeed, 2026-08-08 logs): first-order tau = 78 ms (95% CI 74-81,
    per-module range 55-110), a0 = 7.34 m/s^2 (range 6-9) and droop c = 1.36 1/s (range
    1.0-2.0). None of those three is a parameter of this model -- it is built forward from
    the motor -- so reproducing them is a prediction, and this test is the gate.

    The bands below are the identification's own per-module ranges, not tolerances chosen
    to pass. The strongest single check is the last one: a0 * tau is INDEPENDENT of
    drive_efficiency and of mass (both cancel), so it tests the model's structure rather
    than its one calibrated number.
    """
    rp = RobotParams()
    kt_gr, ke_w = _consts(rp)
    circ = 2 * math.pi * rp.wheel_radius
    kp_w = rp.drive_kp / circ

    # a0 and the droop from one full-throttle launch on a full pack.
    sim = _sim(max_vel=8.0)
    v = [0.0] + [float(st.robot_vel[0, 0]) for st in _drive(sim, [8.0, 0.0, 0.0], 110)]
    v = np.array(v)
    a = np.diff(v) / TICK
    a0 = float(a[1])  # tick 0 is the command-latency tick
    band = (v[1:] > 0.15) & (v[1:] < 3.0)
    slope, intercept = np.polyfit(v[1:][band], a[band], 1)
    assert 6.0 <= a0 <= 9.0, f"emergent a0 = {a0:.2f} m/s^2, identified 7.34 (range 6-9)"
    assert 1.0 <= -slope <= 2.0, f"emergent droop c = {-slope:.2f} 1/s, identified 1.36 (1.0-2.0)"

    # tau: the linearised closed loop is first-order with m*R / (4*eta*kTGr*(kP_w + kE_w)).
    # The measured t63 also carries one tick of command latency and up to one tick of
    # setpoint hold, so it is compared after subtracting that transport.
    tau_pred = rp.mass * rp.motor_resistance / (4 * rp.drive_efficiency * kt_gr * (kp_w + ke_w))
    sim = _sim(max_vel=8.0)
    _drive(sim, [1.0, 0.0, 0.0], 90)
    v0 = float(sim.state().robot_vel[0, 0])
    step = np.array([float(st.robot_vel[0, 0]) for st in _drive(sim, [1.5, 0.0, 0.0], 40)])
    t63 = (int(np.argmax(step - v0 >= 0.632 * (1.5 - v0))) + 1) * TICK
    assert 0.055 <= tau_pred <= 0.110, (
        f"predicted tau {tau_pred * 1000:.0f} ms outside the identified 55-110 ms range"
    )
    assert abs((t63 - 2 * TICK) - tau_pred) < 0.04, (
        f"measured t63 {t63 * 1000:.0f} ms minus 2 ticks of transport does not match the "
        f"{tau_pred * 1000:.0f} ms the linearised loop predicts"
    )

    # a0 * tau is free of drive_efficiency AND of mass: both appear once in each and cancel.
    # Identified: 7.34 * 0.078 = 0.573 m/s.
    product = rp.drive_stator_limit * rp.motor_resistance / (kp_w + ke_w)
    assert abs(product - 0.573) < 0.06, (
        f"a0*tau = {product:.4f} m/s vs the identified 0.573 — this is the model's only "
        "prediction with no free parameter in it at all"
    )


# --------------------------------------------------------------------------- the battery


def _launch_bus(sim: Sim, ticks: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """(bus voltage, module 0 stator current) over a full-command launch from rest."""
    c = _controls([8.0, 0.0, 0.0])
    v_bus, i_stat = [], []
    for _ in range(ticks):
        sim.step(c)
        _, i, vb = sim.module_drive_state()
        v_bus.append(float(vb[0]))
        i_stat.append(float(i[0, 0]))
    return np.array(v_bus), np.array(i_stat)


def test_pack_sag_removes_authority():
    """THE coupling this model exists for: asking for everything at once collapses the bus,
    and a collapsed bus is less torque. A policy that never pays for a launch has learned a
    robot that does not exist.

    Both halves are asserted, because either alone is passable by a broken model: the bus
    must actually fall to what the pack's resistance says (V_oc - R_pack * 4 * I_supply,
    the supply limit binding throughout a launch), AND the fall must cost measurable
    acceleration against an otherwise identical robot with a zero-resistance pack.
    """
    rp = RobotParams()
    sagging, stiff = _sim(max_vel=8.0), _sim(max_vel=8.0, battery_r_pack=0.0)
    v_sag, _ = _launch_bus(sagging)
    v_stiff, _ = _launch_bus(stiff)

    expect = rp.battery_v_oc - rp.battery_r_pack * 4.0 * rp.drive_supply_limit
    assert abs(v_sag.min() - expect) < 0.05, (
        f"launch bus bottomed at {v_sag.min():.3f} V; the pack's own resistance against a "
        f"supply-limited launch says {expect:.3f}"
    )
    assert abs(v_stiff.min() - rp.battery_v_oc) < 1e-9, "a zero-resistance pack must not sag"

    a_sag = float(sagging.state().robot_vel[0, 0])
    a_stiff = float(stiff.state().robot_vel[0, 0])
    assert a_sag < 0.90 * a_stiff, (
        f"after 1.2 s the sagging pack reached {a_sag:.3f} m/s and the stiff one "
        f"{a_stiff:.3f} — a {rp.battery_r_pack:.3f} ohm pack must cost real authority"
    )


def test_launch_bus_reaches_the_measured_depth():
    """The sag is calibrated, so it is gated against the log rather than against itself.

    Reference: 2026-08-08_16-55-54, ``SystemStats/BatteryVoltage`` binned by driving phase
    (scripts/sim/replay.py ``bus_phases``) at 1.5-2.5 m/s of module speed — 11.61 V idle
    and 8.48 V ACCELERATING. The sim's own idle bus is battery_v_oc by construction, so the
    quantity compared is the SAG below idle, which is free of the pack's state of charge
    (the two logs' idle buses differ by 0.38 V over 21 minutes).
    """
    rp = RobotParams()
    v_bus, _ = _launch_bus(_sim(max_vel=8.0))
    sag = rp.battery_v_oc - float(np.median(v_bus[10:]))
    measured = 11.612 - 8.48
    assert abs(sag - measured) < 0.5, (
        f"launch sags {sag:.2f} V below idle; 2026-08-08_16-55-54 sags {measured:.2f} V"
    )


def test_bus_does_not_limit_cycle():
    """The pack is a relaxation, not an instantaneous solve, and this is why.

    Whenever the velocity loop rails at the bus and the supply limit is not binding — every
    full-command run above ~3.5 m/s — a substep's bus error returns with gain
    -4*R_pack/motor_resistance = -6.1, so an instantaneous update diverges into a
    two-substep limit cycle. It did: the bus alternated 8.62 <-> 14.60 V and the stator
    current +20.6 <-> -19.9 A at 250 Hz, capping top speed at 4.38 m/s instead of 4.92.
    Setting battery_tau below the substep makes the update instantaneous again and brings
    the cycle straight back, which is what keeps this test honest.
    """
    sim = _sim(max_vel=8.0)
    c = _controls([8.0, 0.0, 0.0])
    v_bus, i_stat = [], []
    for _ in range(190):
        st = sim.step(c)
        _, i, vb = sim.module_drive_state()
        v_bus.append(float(vb[0]))
        i_stat.append(float(i[0, 0]))
        if float(st.robot_pose[0, 0]) > 15.0:
            break
    v_bus, i_stat = np.array(v_bus), np.array(i_stat)

    # A limit cycle shows up as the bus reversing direction on almost every tick.
    d = np.diff(v_bus)
    reversals = int(np.sum(d[:-1] * d[1:] < -1e-9))
    assert reversals < 0.1 * len(d), (
        f"bus direction reversed on {reversals} of {len(d) - 1} ticks — it is oscillating"
    )
    # And as the drive current changing sign while the robot is only ever accelerating.
    assert i_stat.min() > -1.0, (
        f"stator current reached {i_stat.min():.1f} A during a pure launch — the module is "
        "regenerating on alternate substeps"
    )
