"""Domain randomization + the sensor model (DESIGN §3.5).

The contract these tests defend, in order of how badly a break would hurt:

  1. OFF IS FREE. A config with ``dr.enabled = False`` must produce the pre-DR trajectory
     bit for bit, whatever the ranges say. Everything else here is worthless if the
     validated nominal model moved.
  2. SEEDED. Same seed -> same draw -> same trajectory. A randomized sim that cannot be
     replayed is not a training environment, it is a random-number generator.
  3. IT REACHES THE PHYSICS. Every randomized parameter has to change an OUTCOME, not just
     a field. A range that is sampled and then ignored is the most expensive kind of bug:
     it reads as coverage and provides none.
  4. THE SENSOR MODEL IS INERT ON DYNAMICS. Observations are a view, never an input.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pwrdrive.config.models import (
    Config,
    DomainRandomization,
    ObservationConfig,
    RobotEntry,
    RobotParams,
)
from pwrdrive.core.sim import WRIST_CMD_BOTTOM, Controls, Sim

START = (8.0, 4.0, 0.0)


def _cfg(**top) -> Config:
    base = dict(
        seed=top.pop("seed", 5),
        robots=(RobotEntry(name="r0", control="idle", auton="idle", start_pose=START),),
        fuel=Config().fuel.model_copy(
            update={"pool_size": 0, "depot_count": 0, "chute_count": 0, "preload": 0}
        ),
    )
    base.update(top)
    return Config(**base)


def _run(cfg: Config, ticks: int, cmd=(3.5, 0.0, 0.0), seed: int | None = None):
    """Drive one robot and return its chassis speed per tick.

    The wrist is held on its bottom stop, where the accessory pack load is exactly the one
    ``battery_v_oc`` already contains (`pwrdrive.dynamics.power`). On AUTO the arm raises to
    MIDDLE at the 20 A smart limit on a wall clock of its own, which is a real load and a
    real sag but not one that shifts with a drive-command latency draw -- and these tests
    exist to isolate ONE randomized parameter, so it does not belong in them."""
    sim = Sim(cfg)
    sim.reset(cfg.seed if seed is None else seed)
    c = Controls.zeros(1)
    c.chassis[0] = cmd
    c.wrist_cmd[0] = WRIST_CMD_BOTTOM
    speeds = np.zeros(ticks)
    for t in range(ticks):
        st = sim.step(c)
        speeds[t] = math.hypot(float(st.robot_vel[0, 0]), float(st.robot_vel[0, 1]))
    return sim, speeds


def _fingerprint(cfg: Config, ticks: int = 120, cmd=(3.0, 1.0, 2.0)) -> bytes:
    sim, _ = _run(cfg, ticks, cmd)
    return sim._data.qpos.tobytes() + sim._data.qvel.tobytes()  # noqa: SLF001


# --- 1. off is free ------------------------------------------------------------------


def test_disabled_randomization_ignores_its_own_ranges():
    """The ranges are inert while disabled -- so the checked-in defaults can be widened
    without silently moving the validated nominal model."""
    plain = _fingerprint(_cfg())
    absurd = _fingerprint(
        _cfg(
            dr=DomainRandomization(
                enabled=False,
                mass=(5.0, 500.0),
                moi=(0.1, 90.0),
                wheel_cof=(0.01, 9.0),
                latency_ticks=(0, 12),
                tick_overrun_p=0.9,
            )
        )
    )
    assert plain == absurd


def test_disabled_randomization_leaves_the_compiled_mass_properties_alone():
    sim = Sim(_cfg())
    before = (sim.model.body_mass.copy(), sim.model.body_inertia.copy())
    sim.reset(0)
    assert np.array_equal(sim.model.body_mass, before[0])
    assert np.array_equal(sim.model.body_inertia, before[1])
    rp = RobotParams()
    assert sim.domain.mass[0] == rp.mass and sim.domain.moi[0] == rp.moi


# --- 2. seeded and deterministic ------------------------------------------------------


def test_same_seed_gives_the_same_plant_and_the_same_trajectory():
    cfg = _cfg(seed=11, dr=DomainRandomization(enabled=True))
    a, b = _fingerprint(cfg), _fingerprint(cfg)
    assert a == b
    s1, s2 = Sim(cfg), Sim(cfg)
    s1.reset(11)
    s2.reset(11)
    for f in ("mass", "moi", "wheel_cof", "drive_efficiency", "steer_k", "gyro_bias"):
        assert np.array_equal(getattr(s1.domain, f), getattr(s2.domain, f)), f


def test_different_seeds_give_different_plants():
    cfg = _cfg(dr=DomainRandomization(enabled=True))
    a = Sim(cfg)
    a.reset(1)
    b = Sim(cfg)
    b.reset(2)
    assert a.domain.mass[0] != b.domain.mass[0]
    assert _fingerprint(cfg.model_copy(update={"seed": 1})) != _fingerprint(
        cfg.model_copy(update={"seed": 2})
    )


def test_the_pre_existing_rng_streams_are_untouched_by_the_domain_stream():
    """The domain stream is spawned LAST for exactly this reason: SeedSequence derives
    child i from spawn_key + (i,), so appending a fourth child cannot move the first
    three. If it ever does, every fuel/shooting/chute recording ever made is invalidated."""
    root = np.random.default_rng(1234)
    three = [g.integers(0, 2**62) for g in np.random.default_rng(1234).spawn(3)]
    four = [g.integers(0, 2**62) for g in root.spawn(4)]
    assert three == four[:3]


def test_every_draw_lands_inside_its_declared_range():
    dr = DomainRandomization(enabled=True)
    cfg = _cfg(dr=dr)
    for seed in range(40):
        sim = Sim(cfg)
        sim.reset(seed)
        d = sim.domain
        assert dr.mass[0] <= d.mass[0] <= dr.mass[1]
        assert dr.moi[0] <= d.moi[0] <= dr.moi[1]
        assert dr.wheel_cof[0] <= d.wheel_cof[0] <= dr.wheel_cof[1]
        lo = dr.drive_efficiency[0] - dr.drive_efficiency_module_spread
        hi = dr.drive_efficiency[1] + dr.drive_efficiency_module_spread
        assert np.all((d.drive_efficiency >= lo) & (d.drive_efficiency <= hi))
        assert dr.battery_v_oc[0] <= d.battery_v_oc[0] <= dr.battery_v_oc[1]
        assert dr.battery_r_pack[0] <= d.battery_r_pack[0] <= dr.battery_r_pack[1]
        assert np.all((d.steer_k >= dr.steer_k[0]) & (d.steer_k <= dr.steer_k[1]))
        assert np.all(np.abs(np.rad2deg(d.module_angle_offset)) <= dr.module_angle_deg)
        assert dr.latency_ticks[0] <= d.latency_ticks[0] <= dr.latency_ticks[1]
        assert abs(d.gyro_bias[0]) <= dr.obs_gyro_bias
        assert d.gyro_hold_hz[0] in dr.obs_gyro_hold_hz
        assert dr.obs_pose_scale[0] <= d.pose_scale[0] <= dr.obs_pose_scale[1]


# --- 3. every knob reaches the physics -----------------------------------------------


def _pin(**kw) -> DomainRandomization:
    """A degenerate draw: every range collapsed to one value, so a test measures ONE
    parameter's effect instead of a lottery.

    The collapsed values are READ from RobotParams rather than copied, so that
    ``test_pinned_draw_reproduces_the_nominal_model`` stays a statement about the DR path
    and cannot fail merely because a shipped constant moved."""
    rp = RobotParams()
    base = dict(
        enabled=True,
        mass=(rp.mass, rp.mass),
        moi=(rp.moi, rp.moi),
        wheel_cof=(rp.wheel_cof, rp.wheel_cof),
        drive_efficiency=(rp.drive_efficiency, rp.drive_efficiency),
        drive_efficiency_module_spread=0.0,
        battery_v_oc=(rp.battery_v_oc, rp.battery_v_oc),
        battery_r_pack=(rp.battery_r_pack, rp.battery_r_pack),
        steer_k=(rp.steer_k, rp.steer_k),
        module_angle_deg=0.0,
        latency_ticks=(1, 1),
        tick_overrun_p=0.0,
        obs_gyro_bias=0.0,
        obs_gyro_drift=(0.0, 0.0),
        obs_gyro_noise=(0.0, 0.0),
        obs_gyro_hold_hz=(0.0,),
        obs_vel_noise=(0.0, 0.0),
        obs_pose_noise=(0.0, 0.0),
        obs_pose_scale=(1.0, 1.0),
        obs_latency_ticks=(0, 0),
    )
    base.update(kw)
    return DomainRandomization(**base)


def test_pinned_draw_reproduces_the_nominal_model():
    """The pinned helper is only trustworthy if pinning to the shipped values IS the
    shipped model -- otherwise every comparison below is against a moved baseline."""
    assert _fingerprint(_cfg(dr=_pin())) == _fingerprint(_cfg())


def test_mass_reaches_both_the_solver_and_the_acceleration():
    light = Sim(_cfg(dr=_pin(mass=(50.0, 50.0))))
    light.reset(0)
    assert light.model.body_mass[light._body_ids[0]] == pytest.approx(50.0)  # noqa: SLF001
    _, v_light = _run(_cfg(dr=_pin(mass=(50.0, 50.0))), 30)
    _, v_heavy = _run(_cfg(dr=_pin(mass=(68.0, 68.0))), 30)
    # Same force law, more mass: strictly slower everywhere after the first tick.
    assert np.all(v_light[2:] > v_heavy[2:])
    assert v_light[-1] / v_heavy[-1] > 1.1


def test_moi_reaches_the_yaw_response():
    _, _ = _run(_cfg(dr=_pin(moi=(4.0, 4.0))), 1)
    spins = []
    for moi in (4.0, 8.0):
        sim, _ = _run(_cfg(dr=_pin(moi=(moi, moi))), 25, cmd=(0.0, 0.0, 7.0))
        spins.append(abs(float(sim.state().robot_vel[0, 5])))
    assert spins[0] > spins[1] * 1.25, f"moi did not change the yaw response: {spins}"


def test_wheel_cof_binds_at_the_bottom_of_its_range_and_not_at_the_top():
    """The friction cap is DEAD at the shipped mu = 1.2 -- the motor's 474 N stall push is
    below mu*m*g = 671 N at every speed -- which is exactly why the range reaches 0.85,
    where mu*m*g = 475 N and the cap starts to bind. A randomization that never activates
    the constraint it is randomizing would be decoration."""
    _, slippery = _run(_cfg(dr=_pin(wheel_cof=(0.85, 0.85))), 40)
    _, grippy = _run(_cfg(dr=_pin(wheel_cof=(1.35, 1.35))), 40)
    _, nominal = _run(_cfg(dr=_pin(wheel_cof=(1.2, 1.2))), 40)
    assert slippery[5] < nominal[5], "the cap did not bind at mu = 0.85"
    assert np.allclose(grippy, nominal), "the cap bound at mu = 1.2, so 1.35 should be a no-op"


def test_latency_ticks_delay_the_response_by_whole_ticks():
    _, fast = _run(_cfg(dr=_pin(latency_ticks=(1, 1))), 20)
    _, slow = _run(_cfg(dr=_pin(latency_ticks=(3, 3))), 20)
    moved = lambda v: int(np.argmax(v > 0.01))  # noqa: E731
    assert moved(slow) - moved(fast) == 2
    assert np.allclose(slow[2:], fast[:-2], atol=2e-3)


def test_module_azimuth_offset_steers_the_robot_off_its_command():
    """The offset is an ENCODER zero error: the steer loop still drives theta to the
    setpoint, so the commanded azimuth is unchanged and the WHEEL is the thing that points
    somewhere else. A pure +x command must therefore acquire a lateral drift whose sign is
    the mean offset's."""
    cfg = _cfg(dr=_pin(module_angle_deg=3.0))
    sim, _ = _run(cfg, 60, cmd=(3.0, 0.0, 0.0))
    off = float(sim.domain.module_angle_offset.mean())
    assert abs(off) > 1e-3
    vy = float(sim.state().robot_vel[0, 1])
    assert math.copysign(1.0, vy) == math.copysign(1.0, off)
    assert abs(vy) > 0.01
    theta, _, phi = sim.module_state()
    assert np.abs(((phi - theta + np.pi) % (2 * np.pi)) - np.pi).max() < np.deg2rad(5.0)


def test_battery_draw_reaches_the_bus_and_the_top_speed():
    weak, _ = _run(_cfg(dr=_pin(battery_v_oc=(10.8, 10.8))), 300)
    strong, _ = _run(_cfg(dr=_pin(battery_v_oc=(12.4, 12.4))), 300)
    ke_w = RobotParams().motor_ke * RobotParams().drive_gear_ratio / RobotParams().wheel_radius
    for sim, v_oc in ((weak, 10.8), (strong, 12.4)):
        v_roll, _, _ = sim.module_drive_state()
        assert abs(v_roll).max() <= v_oc / ke_w + 0.05
    assert float(np.abs(strong.module_drive_state()[0]).max()) > float(
        np.abs(weak.module_drive_state()[0]).max()
    )


def test_pack_resistance_range_stays_inside_the_stability_bound():
    """The explicit pack update limit-cycles at 250 Hz above r_pack = (2*tau/dt - 1)*R_m/4;
    a randomized draw that crosses it reads as a plausible speed ceiling, not as an error.
    Config rejects the range, and the shipped ceiling actually runs clean."""
    rp = RobotParams()
    bound = (2 * rp.battery_tau / 0.004 - 1) * rp.motor_resistance / 4.0
    assert DomainRandomization().battery_r_pack[1] < bound
    with pytest.raises(ValueError, match="stability bound"):
        _cfg(dr=DomainRandomization(enabled=True, battery_r_pack=(0.05, bound + 0.01)))
    sim, _ = _run(_cfg(dr=_pin(battery_r_pack=(0.075, 0.075))), 250)
    _, i_stat, _ = sim.module_drive_state()
    assert float(i_stat.min()) > -1.0, "the bus limit-cycled into regen during a launch"


def test_loop_overruns_hold_the_last_setpoint_at_the_measured_rate():
    """Measured on the roboRIO's own loop clock: an overrun STARTS on 0.12% of ticks and
    runs a mean of ~3 ticks, so ~0.36% of ticks are held. Driven through begin_tick
    directly -- 100k physics ticks to measure a 0.1% event would cost minutes and measure
    the contact solver, not the latency model."""
    dr = _pin(tick_overrun_p=0.0012, tick_overrun_mean=3.0, tick_overrun_max=10)
    sim = Sim(_cfg(dr=dr))
    sim.reset(0)
    dt = sim._drivetrain  # noqa: SLF001
    cmd = np.zeros((1, 3))
    held, runs, run = 0, [], 0
    for t in range(100_000):
        cmd[0, 0] = t
        eff = dt.begin_tick(cmd)
        h = bool(dt.held_ticks()[0])
        held += h
        run = run + 1 if h else 0
        if h and run == 1:
            runs.append(0)
        if h:
            runs[-1] += 1
            # A held tick re-applies the last effective command: the DriverStation was
            # never read, so the new one does not exist as far as the robot is concerned.
            assert eff[0, 0] < t
    frac = held / 100_000
    assert 0.0020 < frac < 0.0060, f"held fraction {frac:.5f} is off the measured 0.0036"
    assert max(runs) <= dr.tick_overrun_max
    assert 2.0 < float(np.mean(runs)) < 4.5, f"mean overrun {np.mean(runs):.2f} ticks"


def test_overrun_pattern_is_seeded():
    dr = _pin(tick_overrun_p=0.05)
    fps = []
    for seed in (3, 3, 4):
        sim = Sim(_cfg(dr=dr, seed=seed))
        sim.reset(seed)
        cmd = np.zeros((1, 3))
        pat = []
        for _ in range(2000):
            sim._drivetrain.begin_tick(cmd)  # noqa: SLF001
            pat.append(bool(sim._drivetrain.held_ticks()[0]))  # noqa: SLF001
        fps.append(tuple(pat))
    assert fps[0] == fps[1]
    assert fps[0] != fps[2]
    assert any(fps[0])


# --- 4. the sensor model is a view, never an input ------------------------------------


def test_observation_is_ground_truth_until_the_sensor_model_is_turned_on():
    sim, _ = _run(_cfg(), 40, cmd=(2.0, 1.0, 1.0))
    st, obs = sim.state(), sim.observation()
    assert np.array_equal(st.robot_pose, obs.pose)
    assert np.array_equal(st.robot_vel[:, [0, 1, 5]], obs.vel)


def test_the_sensor_model_never_touches_the_physics():
    noisy = ObservationConfig(
        gyro_bias=0.05,
        gyro_drift=1e-3,
        gyro_noise=0.05,
        gyro_hold_hz=10.0,
        vel_noise=0.5,
        pose_noise=0.3,
        pose_scale=0.8,
        obs_latency_ticks=2,
    )
    assert _fingerprint(_cfg(observation=noisy)) == _fingerprint(_cfg())


def test_gyro_bias_accumulates_into_the_reported_heading():
    bias = 0.05
    sim, _ = _run(_cfg(observation=ObservationConfig(gyro_bias=bias)), 100, cmd=(0.0, 0.0, 0.0))
    st, obs = sim.state(), sim.observation()
    drift = float(obs.pose[0, 2] - st.robot_pose[0, 2])
    assert drift == pytest.approx(bias * 100 * 0.02, rel=0.02)
    assert float(obs.vel[0, 2] - st.robot_vel[0, 5]) == pytest.approx(bias, abs=1e-9)


def test_gyro_drift_is_a_random_walk_that_grows_with_time():
    cfg = _cfg(observation=ObservationConfig(gyro_drift=3e-4))
    # Drift needs an RNG stream, which only exists when the sensor model is non-identity;
    # it is, so the stream is spawned even with dr disabled.
    early, late = [], []
    for seed in range(12):
        sim, _ = _run(cfg, 400, cmd=(0.0, 0.0, 0.0), seed=seed)
        st, obs = sim.state(), sim.observation()
        late.append(abs(float(obs.pose[0, 2] - st.robot_pose[0, 2])))
        sim2, _ = _run(cfg, 100, cmd=(0.0, 0.0, 0.0), seed=seed)
        early.append(abs(float(sim2.observation().pose[0, 2] - sim2.state().robot_pose[0, 2])))
    assert np.mean(late) > np.mean(early) * 2.0


def test_gyro_hold_quantizes_the_reported_yaw_rate_in_time():
    cfg = _cfg(observation=ObservationConfig(gyro_hold_hz=10.0))
    sim = Sim(cfg)
    sim.reset(0)
    c = Controls.zeros(1)
    c.chassis[0] = [0.0, 0.0, 5.0]
    seen = []
    for _ in range(40):
        sim.step(c)
        seen.append(float(sim.observation().vel[0, 2]))
    # 10 Hz against a 50 Hz tick: each value must repeat five times.
    changes = np.flatnonzero(np.diff(seen) != 0.0)
    assert len(changes) > 3
    assert set(np.diff(changes).tolist()) == {5}


def test_odometry_scale_shows_up_as_a_path_length_error():
    for scale in (0.90, 1.05):
        cfg = _cfg(observation=ObservationConfig(pose_scale=scale))
        sim, _ = _run(cfg, 120, cmd=(3.0, 0.0, 0.0))
        st, obs = sim.state(), sim.observation()
        true_d = math.hypot(st.robot_pose[0, 0] - START[0], st.robot_pose[0, 1] - START[1])
        est_d = math.hypot(obs.pose[0, 0] - START[0], obs.pose[0, 1] - START[1])
        assert true_d > 1.0
        assert est_d / true_d == pytest.approx(scale, rel=0.02)


def test_gyro_heading_error_walks_the_position_estimate_sideways():
    """Real odometry projects wheel displacement through the gyro's heading, so a drifting
    gyro drags the position estimate off to one side at a rate proportional to speed. If the
    two errors were independent a policy could learn to trust its position while distrusting
    its heading, which no robot can do."""
    bias = 0.05
    cfg = _cfg(observation=ObservationConfig(gyro_bias=bias))
    sim, _ = _run(cfg, 100, cmd=(3.0, 0.0, 0.0))
    st, obs = sim.state(), sim.observation()
    lateral = float(obs.pose[0, 1] - st.robot_pose[0, 1])
    along = float(obs.pose[0, 0] - st.robot_pose[0, 0])
    assert math.copysign(1.0, lateral) == math.copysign(1.0, bias)
    assert abs(lateral) > 0.1
    assert abs(lateral) > abs(along), "the error should be mostly across the path, not along"


def test_observation_latency_delays_the_whole_vector_by_whole_ticks():
    sim = Sim(_cfg(observation=ObservationConfig(obs_latency_ticks=2)))
    sim.reset(0)
    c = Controls.zeros(1)
    c.chassis[0] = [3.0, 0.0, 0.0]
    truth, seen = [], []
    for _ in range(30):
        st = sim.step(c)
        truth.append(float(st.robot_vel[0, 0]))
        seen.append(float(sim.observation().vel[0, 0]))
    assert seen[2:] == pytest.approx(truth[:-2], abs=1e-12)


def test_state_stays_ground_truth_under_a_noisy_sensor_model():
    noisy = ObservationConfig(pose_noise=0.05, vel_noise=0.2, gyro_noise=0.05)
    sim, _ = _run(_cfg(observation=noisy), 60, cmd=(2.0, 0.0, 0.5))
    clean, _ = _run(_cfg(), 60, cmd=(2.0, 0.0, 0.5))
    assert np.array_equal(sim.state().robot_pose, clean.state().robot_pose)
    assert not np.array_equal(sim.observation().pose, sim.state().robot_pose)
