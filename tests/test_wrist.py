"""The intake wrist as a simulated mechanism, against the numbers it was fitted to.

Every expected value here is from docs/mechanism_parameters.md §1 and traces to a March
revlog or the CAD sweep; none of them is a property of this code. The model is
`pwrdrive.dynamics.wrist`, shared by both simulators, and `scripts/mechanism/wrist_model.py`
is its standalone reference implementation.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from pwrdrive.config.models import Config, MechanismConfig, RobotEntry
from pwrdrive.core.sim import WRIST_CMD_TOP, Controls, Sim
from pwrdrive.dynamics import from_mechanism_config
from pwrdrive.dynamics.wrist import WristState, hold_current, time_to_cross, transit

# (start u, setpoint u, measured motion duration s, measured peak rot/s), the ten transits
# scripts/mechanism/wrist_dynamics.py segmented out of the March revlogs at 100 Hz.
MEASURED = [
    (0.005, 0.100, 1.07, +0.134),
    (0.0974, 0.005, 0.71, -0.275),
    (0.005, 0.150, 1.43, +0.145),
    (0.147, 0.005, 0.82, -0.378),
    (0.147, 0.338, 1.91, +0.230),
    (0.3376, 0.150, 0.91, -0.542),
    (0.0974, 0.338, 2.13, +0.215),
    (0.3376, 0.100, 0.97, -0.637),
    (0.005, 0.338, 2.61, +0.223),
    (0.3376, 0.005, 1.13, -0.793),
]


@pytest.fixture(scope="module")
def wp():
    return from_mechanism_config(MechanismConfig())


def test_the_ten_measured_transits_are_reproduced(wp):
    """The validation table the model was accepted on: six of ten durations within 3%, seven
    within 6.1%, eight within 8.5%, worst 13.5% (0.147 -> 0.338). docs/mechanism_parameters.md
    §1.2 claims "eight of ten within 6%"; recounted off the table that file itself prints, it
    is seven, and the eighth is 8.4%. A tighter bound would be fitting to noise; a looser one
    would readmit the two withdrawn parameterisations, whose down-rates differ by 2.1x."""
    errs = []
    for u0, sp, dur, peak in MEASURED:
        d, w = transit(u0, sp, wp)
        errs.append(abs(d - dur) / dur)
        assert abs(w - peak) < 0.05, (u0, sp, w, peak)
    assert max(errs) < 0.14, max(errs)
    assert sum(e < 0.03 for e in errs) == 6, sorted(errs)
    assert sorted(errs)[6] < 0.061, sorted(errs)
    assert sorted(errs)[7] < 0.085, sorted(errs)


def test_the_four_routine_moves_land_on_their_measured_times(wp):
    """BOTTOM->MIDDLE 1.07 s, MIDDLE->BOTTOM 0.71 s, MIDDLE->TOP 2.13 s, TOP->MIDDLE 0.97 s.
    These are SETTLE-scale motion durations. The 1.12-1.44 s figure that circulates as "the
    MIDDLE->TOP transit" is a 10-90% RISE time and is 1.5-2x shorter; a sim seeded from it
    raises the intake at roughly twice the hardware's rate."""
    for u0, sp, measured in (
        (wp.u_bottom, wp.u_mid, 1.07),
        (0.0974, wp.u_bottom, 0.71),
        (0.0974, wp.u_top, 2.13),
        (0.3376, wp.u_mid, 0.97),
    ):
        d, _ = transit(u0, sp, wp)
        assert abs(d - measured) / measured < 0.10, (u0, sp, d, measured)
    rise_time_seeded, _ = transit(0.0974, wp.u_top, wp)
    assert rise_time_seeded > 1.5, "the withdrawn 1.12-1.44 s rise-time seeding is back"


def test_up_travel_is_slower_because_gravity_opposes_it_and_the_20_a_limit_binds(wp):
    """The same displacement takes 1.5x longer upward. That is not a fitted asymmetry: the
    up-rate is w_up0 - w_up1*cos(2*pi*u), an explicit gravity term, and the raise is clamped
    by the 20 A smart limit (confirmed active — 48-54% of BOTTOM->MIDDLE samples sit at
    20-22 A on a commanded duty of 0.12-0.13). Remove gravity from the model and the
    asymmetry has to go with it."""
    up, _ = transit(wp.u_bottom, wp.u_mid, wp)
    down, _ = transit(wp.u_mid, wp.u_bottom, wp)
    assert up / down > 1.4, (up, down)

    flat = replace(wp, w_up1=0.0, a_down1=0.0, k_down=wp.k_up, a_down0=wp.a_up)
    up_f, _ = transit(wp.u_bottom, wp.u_mid, flat)
    down_f, _ = transit(wp.u_mid, wp.u_bottom, flat)
    assert abs(up_f - down_f) < 0.10 * up_f, (up_f, down_f)

    # And the descent, not the raise, is the one that saturates its rate cap.
    _, peak_down = transit(wp.u_top, wp.u_bottom, wp)
    _, peak_up = transit(wp.u_bottom, wp.u_top, wp)
    assert abs(peak_down) > 3.0 * peak_up


def test_hold_currents_are_the_measured_ones_and_are_explained_by_gravity(wp):
    """BOTTOM 0.3 A, MIDDLE 9.5 A, TOP 2.6 A. MIDDLE is the only pose where the arm hangs in
    free space, and it is the one that costs 9.5 A; BOTTOM and TOP each rest on a hard stop
    that carries the torque. The gravity term alone would predict 11.7 A at BOTTOM and a
    negative current at TOP (121.7 deg is past vertical), which is exactly why the stops
    have to be in the model rather than a cos() curve alone."""
    a = np.asarray
    zero = a(0.0)
    assert float(hold_current(a(wp.u_bottom), zero, wp)) == pytest.approx(0.3, abs=1e-9)
    assert float(hold_current(a(wp.u_mid), zero, wp)) == pytest.approx(9.5, abs=1e-9)
    assert float(hold_current(a(wp.u_top), zero, wp)) == pytest.approx(2.6, abs=1e-9)

    k = wp.hold_i_mid_a / np.cos(2 * np.pi * wp.u_mid)
    assert k == pytest.approx(11.74, abs=0.01)
    free = float(hold_current(a(0.05), zero, wp))
    assert free == pytest.approx(k * np.cos(2 * np.pi * 0.05), abs=1e-9)

    # A raise is current-limited for essentially its whole travel.
    u, w = np.asarray(wp.u_bottom), np.asarray(0.0)
    from pwrdrive.dynamics.wrist import step as wstep

    draws = []
    for _ in range(1200):
        u, w = wstep(u, w, np.asarray(wp.u_top), 0.002, wp)
        draws.append(float(hold_current(u, w, wp)))
    assert max(draws) == pytest.approx(wp.current_limit_a, abs=1e-9)
    assert sum(d >= wp.current_limit_a - 1e-9 for d in draws) / len(draws) > 0.8


def test_t_down_to_the_trench_ceiling_is_under_the_design_maximum(wp):
    """wrist_t_lower_to_safe = 0.75 s is a DESIGN MAXIMUM. The worst case the model can
    produce is the descent that decelerates into the highest MIDDLE the season ran (0.16),
    and it must fit under it with the margin the doc claims (9-14%)."""
    worst = max(
        time_to_cross(wp.u_top, target, wp.u_trench_safe, wp) for target in (0.0, 0.11, 0.15, 0.16)
    )
    assert worst == pytest.approx(0.690, abs=0.005)
    assert worst < MechanismConfig().wrist_t_lower_to_safe
    assert MechanismConfig().wrist_t_lower_to_safe / worst - 1.0 < 0.15


def test_t_down_depends_on_the_middle_setpoint_so_it_cannot_be_a_constant(wp):
    """The descent decelerates into its target, so the closer MIDDLE sits to u_safe = 0.175
    the later the crossing. The domain randomiser deliberately samples MIDDLE over
    {0.100, 0.150}, so anything trench-related must recompute this per episode."""
    t = [time_to_cross(wp.u_top, target, wp.u_trench_safe, wp) for target in (0.0, 0.10, 0.16)]
    assert t[0] < t[1] < t[2]
    assert t[2] / t[0] > 1.5


def test_the_arm_rests_past_its_commanded_bottom_so_a_u_equals_zero_test_never_fires(wp):
    """Commanded BOTTOM is 0.000; the arm rests on the hard stop at 0.005, inside the
    0.0064 rot deadband, so it never arrives at the setpoint."""
    st = WristState.at((1,), wp.u_top)
    st.command(np.full(1, 0.0), wp)
    for _ in range(400):
        st.advance(0.02, wp)
    assert float(st.u[0]) == pytest.approx(wp.u_bottom, abs=1e-12)
    assert float(st.u[0]) > 0.0
    assert bool(st.deployed(wp)[0])


def test_the_command_dead_time_delays_motion_onset(wp):
    """The applied output steps ~0.06 s before the arm moves. Motion duration is measured
    from onset; a supervisor budgets from the command, and the two differ by exactly this."""
    st = WristState.at((1,), wp.u_bottom)
    st.command(np.full(1, wp.u_top), wp)
    t = 0.0
    while float(abs(st.w[0])) <= 0.02 and t < 1.0:
        st.advance(0.002, wp)
        t += 0.002
    assert wp.deadtime <= t < wp.deadtime + 0.02


def test_both_hosts_integrate_the_same_wrist(wp):
    """The 2D bank and a bare WristState must produce the same trajectory to float32, since
    they are the same `step`. If they diverge, one host has grown a private wrist."""
    from pwrdrive.sim2d import mechanism2d as mech
    from pwrdrive.sim2d.params import wrist_params

    p = wrist_params()
    bank = mech.IntakeBank(1, 1, p)
    st2 = mech.IntakeState.zeros(1, 1, p)
    st2.wrist.u[...] = p.u_bottom
    st2.wrist.sp[...] = p.u_bottom
    st2.wrist.sp_cmd[...] = p.u_bottom
    st2.command[...] = mech.CMD_TOP

    ref = WristState.at((1,), p.u_bottom)
    ref.command(np.full(1, p.u_top), p)
    for _ in range(200):
        bank.step(st2, 0.02)
        ref.advance(0.02, p)
        assert float(st2.position[0, 0]) == pytest.approx(float(ref.u[0]), abs=1e-6)


@pytest.mark.old_intake
def test_the_three_d_host_cannot_intake_with_the_wrist_raised():
    """The hardware cannot: IntakeCommand.execute() sets BOTTOM and runs the roller in the
    same branch, so an action space that decouples them lets a policy learn a capture the
    robot cannot perform. Here the wrist is stowed first — explicitly, via WRIST_CMD_TOP,
    since releasing intake only idles it at MID — then a ball is put in the mouth by hand
    and the intake held. Nothing may be captured until the wrist is down.

    The ball is placed rather than driven into: staging keeps fuel clear of every robot's
    start footprint (fuel.py), and that clear radius is larger than the roller's own reach,
    so a robot that has not moved yet never has a ball in range."""
    import mujoco

    from pwrdrive.config.models import Alliance, FuelConfig

    cfg = Config(
        robots=(
            RobotEntry(
                name="b0",
                alliance=Alliance.BLUE,
                control="idle",
                start_pose=(2.5, 4.0345, 0.0),
            ),
        ),
        fuel=FuelConfig(preload=0),
    )
    sim = Sim(cfg)
    sim.reset(0)
    sim.start_match()
    stow = Controls.zeros(1)
    stow.wrist_cmd[0] = WRIST_CMD_TOP
    for _ in range(200):  # stow: BOTTOM -> TOP is 2.61 s
        sim.step(stow)
    assert not bool(sim.state().robot_intake_down[0])

    p = sim._robot_pose4()[0]  # noqa: SLF001
    q = sim._fuel.qpos_slice(0)  # noqa: SLF001
    sim._data.qpos[q.start : q.start + 3] = [p[0] + 0.51, p[1], 0.075]  # noqa: SLF001
    mujoco.mj_forward(sim._model, sim._data)  # noqa: SLF001

    c = Controls.zeros(1)
    c.intake_active[0] = True
    captured_tick = None
    down_tick = None
    for t in range(200):
        s = sim.step(c)
        if down_tick is None and bool(s.robot_intake_down[0]):
            down_tick = t
        if captured_tick is None and int(s.robot_hopper[0]) > 0:
            captured_tick = t
    assert down_tick is not None, "wrist never came back down"
    assert captured_tick is not None, "nothing was ever captured; pick a fuller spot"
    assert captured_tick >= down_tick, (captured_tick, down_tick)
    # And the descent it had to wait through is real travel: the 0.05 s dead time plus the
    # measured TOP -> BOTTOM fall, whose u_safe crossing alone is 0.396 s.
    assert down_tick * 0.02 > 0.8
