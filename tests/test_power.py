"""The pack above the drivetrain: mechanism draw, bus sag, brownout and recovery.

Every gate here is on the SHARED model (`pwrdrive/dynamics`), plus one A/B through the 3D
Sim that proves the wiring actually reaches `state.vbus` — which is exactly what was missing
before: the numbers existed in config and in `dynamics/wrist.py` and nothing consumed them.
"""

from __future__ import annotations

import numpy as np
import pytest

from pwrdrive.config.models import Config, FuelConfig, MatchConfig, RobotEntry, RobotParams
from pwrdrive.core.sim import WRIST_CMD_BOTTOM, WRIST_CMD_MIDDLE, Controls, Sim
from pwrdrive.dynamics import (
    FlywheelState,
    ModuleBankState,
    PowerParams,
    accessory_current,
    body_wrench,
    from_mechanism_config,
    from_robot_params,
    gross_current,
    static_normals,
    step_flywheel,
    step_modules,
)

SUBSTEP = 0.004
SUBSTEPS = 5


@pytest.fixture
def pp() -> PowerParams:
    return PowerParams()


def _wrist_p():
    from pwrdrive.config.models import MechanismConfig

    return from_mechanism_config(MechanismConfig())


def _draw(u: float, p: PowerParams, **flags) -> float:
    """Gross accessory amps with the wrist parked at ``u`` and nothing else running."""
    st = FlywheelState.idle((1,), p)
    off = np.zeros(1, bool)
    return float(
        gross_current(
            wrist_u=np.array([u]),
            wrist_w=np.zeros(1),
            wrist_p=_wrist_p(),
            roller_on=flags.get("roller", off),
            indexing=flags.get("indexing", off),
            flywheel_i=flags.get("flywheel_i", np.zeros(1)),
            climbing=flags.get("climbing", off),
            state=st,
            p=p,
            dt=0.02,
        )[0]
    )


def _drive(accessory, ticks: int = 200, cmd=(3.5, 0.0, 0.0)):
    """Full-throttle launch from rest under an amps-per-tick accessory load.

    Returns (deepest bus, seconds to 3 m/s or None, brownout trips, substeps browned out).
    """
    p = from_robot_params(RobotParams(), drive_law="torque", dtype=np.float64)
    st = ModuleBankState.zeros((1,), p, dtype=np.float64)
    vel = np.zeros((1, 3))
    yaw = np.zeros(1)
    normal = static_normals((1,), p, np.float64)
    cmd_f = np.array([cmd])
    low, t3, out_substeps = 99.0, None, 0
    for t in range(ticks):
        amps = np.array([accessory(t)])
        for s in range(SUBSTEPS):
            out = step_modules(
                st,
                vel_body=vel,
                yaw=yaw,
                cmd_field=cmd_f,
                normal_force=normal,
                p=p,
                dt=SUBSTEP,
                new_tick=(s == 0),
                accessory_current=amps,
            )
            force, _ = body_wrench(out)
            vel[0, 0] += force[0, 0] / 57.0 * SUBSTEP
            low = min(low, float(st.vbus[0]))
            out_substeps += int(st.browned_out[0])
            if t3 is None and vel[0, 0] >= 3.0:
                t3 = (t * SUBSTEPS + s) * SUBSTEP
    return low, t3, int(st.brownout_count[0]), out_substeps


def test_holding_the_intake_at_middle_costs_measurable_current(pp):
    """MIDDLE is the IDLE pose, and it is the expensive one. 9.5 A of gravity hold against
    0.3 A on the bottom stop is most of a volt of bus at the shipped pack resistance."""
    wp = _wrist_p()
    bottom, mid, top = _draw(wp.u_bottom, pp), _draw(wp.u_mid, pp), _draw(wp.u_top, pp)
    assert mid == pytest.approx(9.5)
    assert bottom == pytest.approx(0.3)
    assert top == pytest.approx(2.6)
    assert mid - bottom > 9.0
    r_pack = RobotParams().battery_r_pack
    assert (mid - bottom) * r_pack > 0.45  # V of bus the idle pose costs


def _net(u: float, pp: PowerParams) -> float:
    st = FlywheelState.idle((1,), pp)
    flywheel_i = step_flywheel(st, np.ones(1, bool), np.zeros(1), pp, 0.02)
    return float(
        accessory_current(
            wrist_u=np.array([u]),
            wrist_w=np.zeros(1),
            wrist_p=_wrist_p(),
            roller_on=np.zeros(1, bool),
            indexing=np.zeros(1, bool),
            flywheel_i=flywheel_i,
            climbing=np.zeros(1, bool),
            state=st,
            p=pp,
            dt=0.02,
        )[0]
    )


def test_the_reset_pose_reproduces_the_identified_bus_and_middle_departs_from_it(pp):
    """`battery_v_oc` is the measured drivetrain-idle bus WITH a standing mechanism load
    inside it, so this model has to net to zero at the state that load was measured at --
    the wrist on its bottom stop, the shooter spinning -- or every existing drivetrain gate
    moves for no physical reason. MIDDLE is a real departure above it, and pays for it."""
    wp, r_pack = _wrist_p(), RobotParams().battery_r_pack
    assert abs(_net(wp.u_bottom, pp)) * r_pack < 0.02  # V
    assert _net(wp.u_mid, pp) * r_pack > 0.4


def test_every_mechanism_reaches_the_accessory_total(pp):
    """The census failure was arithmetic, not physics: nothing but the drive modules was in
    the sum. Each mechanism must move it on its own."""
    wp = _wrist_p()
    base = _draw(wp.u_mid, pp)
    on = np.ones(1, bool)
    assert _draw(wp.u_mid, pp, roller=on) > base + 15.0
    assert _draw(wp.u_mid, pp, indexing=on) == pytest.approx(base + pp.index_i_a)
    assert _draw(wp.u_mid, pp, climbing=on) > base + 2.0
    assert _draw(wp.u_mid, pp, flywheel_i=np.array([60.0])) == pytest.approx(base + 60.0)


def test_the_flywheel_spends_the_current_limit_to_spin_up_and_to_recover_a_shot(pp):
    st = FlywheelState.idle((1,), pp)
    st.rpm[0] = 0.0  # a disabled robot's shooter has coasted to a stop
    spin = np.ones(1, bool)
    none = np.zeros(1)
    i0 = float(step_flywheel(st, spin, none, pp, 0.02)[0])
    assert i0 == pytest.approx(pp.flywheel_i_limit_a)

    for _ in range(300):  # 6 s: past the 0.44 s t95 by a wide margin
        i_hold = float(step_flywheel(st, spin, none, pp, 0.02)[0])
    assert float(st.rpm[0]) == pytest.approx(pp.flywheel_setpoint_rpm, rel=0.02)
    assert 2.0 < i_hold < 8.0  # a hold is viscous drag only

    settled = float(st.rpm[0])
    i_shot = float(step_flywheel(st, spin, np.ones(1), pp, 0.02)[0])
    # The dip is 12.7%, less whatever the loop has already clawed back inside the tick.
    assert 0.08 < (settled - float(st.rpm[0])) / settled < pp.flywheel_shot_loss
    assert i_shot > 5.0 * i_hold

    before_coast = float(st.rpm[0])
    for _ in range(50):  # 1 s released: a free coast, never a braked stop
        step_flywheel(st, np.zeros(1, bool), none, pp, 0.02)
    assert float(st.rpm[0]) == pytest.approx(before_coast * np.exp(-pp.flywheel_decay), rel=0.01)


def test_a_spin_up_plus_full_throttle_sags_the_bus_more_than_driving_alone():
    alone = _drive(lambda t: 0.0)
    spinning = _drive(lambda t: 55.0 if t < 20 else 0.0)  # 0.4 s of flywheel ramp
    assert spinning[0] < alone[0] - 1.0, (alone[0], spinning[0])
    assert alone[2] == 0
    assert spinning[2] > 0
    # And the drivetrain measurably loses authority for it.
    assert spinning[1] > alone[1] * 1.15, (alone[1], spinning[1])


def test_a_deep_enough_sag_browns_out_and_then_recovers():
    """The trip is not a clamp: outputs go away, the unloaded pack climbs back through the
    release voltage, and authority returns. Without the recovery this would be a latch."""
    p = from_robot_params(RobotParams(), drive_law="torque", dtype=np.float64)
    st = ModuleBankState.zeros((1,), p, dtype=np.float64)
    vel = np.zeros((1, 3))
    yaw = np.zeros(1)
    normal = static_normals((1,), p, np.float64)
    cmd = np.array([[3.5, 0.0, 0.0]])

    def substep(amps: float) -> float:
        out = step_modules(
            st,
            vel_body=vel,
            yaw=yaw,
            cmd_field=cmd,
            normal_force=normal,
            p=p,
            dt=SUBSTEP,
            new_tick=True,
            accessory_current=np.array([amps]),
        )
        return float(body_wrench(out)[0][0, 0])

    for _ in range(40):
        substep(200.0)
    assert bool(st.browned_out[0])
    assert int(st.brownout_count[0]) >= 1
    assert float(st.vbus[0]) < p.battery_v_recover
    assert substep(200.0) == pytest.approx(0.0), "a browned-out robot still had drive force"

    for _ in range(200):
        substep(0.0)
        if not st.browned_out[0]:
            break
    assert not bool(st.browned_out[0]), "the pack never recovered"
    assert abs(substep(0.0)) > 100.0, "authority did not come back with the bus"


def test_recovery_waits_out_the_dwell_from_a_healthy_pack():
    """A latch released the instant the bus crosses back would chatter at the substep rate,
    and a policy would learn to ride it. Measured from a healthy pack so the only thing
    keeping the outputs off is the dwell."""
    p = from_robot_params(RobotParams(), drive_law="torque", dtype=np.float64)
    st = ModuleBankState.zeros((1,), p, dtype=np.float64)
    st.browned_out[0] = True
    vel = np.zeros((1, 3))
    normal = static_normals((1,), p, np.float64)
    held = 0
    for _ in range(100):
        step_modules(
            st,
            vel_body=vel,
            yaw=np.zeros(1),
            cmd_field=np.array([[3.5, 0.0, 0.0]]),
            normal_force=normal,
            p=p,
            dt=SUBSTEP,
            new_tick=True,
        )
        held += 1  # this substep ran with the outputs disabled either way
        if not st.browned_out[0]:
            break
    assert held * SUBSTEP == pytest.approx(p.battery_recover_s, abs=0.5 * SUBSTEP)


def test_the_bus_no_longer_bottoms_out_on_the_old_numerical_floor():
    """`battery_v_floor` used to be a clip on the pack voltage, which let a robot asking for
    more than the pack could give keep every amp it asked for. It is a trip now."""
    p = from_robot_params(RobotParams(), drive_law="torque", dtype=np.float64)
    low, _, trips, _ = _drive(lambda t: 400.0, ticks=60)
    assert trips > 0
    assert low < p.battery_v_floor


def _sim() -> Sim:
    cfg = Config(
        seed=0,
        match=MatchConfig(practice_mode=True),
        fuel=FuelConfig(pool_size=1, depot_count=0, chute_count=0, preload=0),
        robots=(RobotEntry(name="r0", start_pose=(5.9, 4.0, 0.0)),),
    )
    sim = Sim(cfg)
    sim.reset(0)
    return sim


def _run(wrist_cmd: int, intake: bool, ticks: int = 120):
    sim = _sim()
    c = Controls.zeros(1)
    c.chassis[0] = (2.0, 0.0, 0.0)
    c.wrist_cmd[0] = wrist_cmd
    c.intake_active[0] = intake
    amps, bus = [], []
    for _ in range(ticks):
        sim.step(c)
        a, _rpm, vb, _bo = sim.power_state()
        amps.append(float(a[0]))
        bus.append(float(vb[0]))
    return np.array(amps), np.array(bus)


def test_the_three_d_sim_bus_moves_when_a_mechanism_runs():
    """The A/B the census asked for: same seed, same chassis command, mechanisms the only
    difference. Before this, both runs produced an identical vbus."""
    quiet_a, quiet_v = _run(WRIST_CMD_MIDDLE, intake=False)
    busy_a, busy_v = _run(WRIST_CMD_BOTTOM, intake=True)
    assert busy_a.mean() > quiet_a.mean() + 5.0, (quiet_a.mean(), busy_a.mean())
    assert busy_v.mean() < quiet_v.mean(), (quiet_v.mean(), busy_v.mean())
    assert busy_v.min() < quiet_v.min()
