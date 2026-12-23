"""Wheel-ground support acceptance: traction has to follow the WHEELS, not the box.

The robot collider is one flat-bottomed box (model.py; DESIGN §3.4), so MuJoCo's contact
list cannot distinguish a robot standing on its wheels from one bellied out on the BUMP
crest or one lifted off the carpet and pinned against a wall — all three report contacts.
The drivetrain reconstructs the missing geometry with downward rays under each module
(SwerveDrivetrain._sample_wheel_support), spends the traction budget per module according
to what those rays find, and brakes the share of the load that is riding on the frame
(_add_belly_drag).

Before that, `_normal_force` floored the traction normal at m*g for any contacted, level
robot. Measured on the unmodified drivetrain:

  * a robot parked in mid-air at z = 1.20 m (bottom 0.95 m clear of the carpet) touching
    only `alliance_wall_blue` got the full 559.2 N — mu*N = 671 N, 11.8 m/s^2 of shove
    authority while airborne, and 0.44 m/s of sideways drive inside 0.36 s;
  * a robot settled astride the BUMP crest, dead level (up_z = 0.999994) with every wheel
    off the ground, got the same 559.2 N and drove off at +1.448 m in 1.5 s;
  * over a 140-run crossing grid (5 lanes x 4 start offsets x 7 speeds) nothing ever beached
    (0/140), and 2.00 m across the bump cost +0.060 s against matched flat carpet.

After: 17/140 beach — every one of them a 0.5 m/s approach, the speed a driver uses when
they are trying not to launch the frame. Median minimum speed on the bump at full command
falls 2.861 -> 2.566 m/s, at a 1.6 m/s command 1.452 -> 1.038 m/s. Flat-carpet driving is
bit-identical (below). The 6% of crossings that get launched 3-4 m into the air are a
box-vs-thin-ramp-plate solver blow-up in the field geometry and are unchanged either way.
"""

from __future__ import annotations

import mujoco
import numpy as np

from pwrdrive.config.models import Config, FuelConfig, MatchConfig, RobotEntry
from pwrdrive.core.sim import Controls, Sim

_MINIMAL_FUEL = FuelConfig(pool_size=1, depot_count=0, chute_count=0, preload=0)
# The BUMP crest sits at x = 4.63. y = 2.71 is a clear lane on `bump_blue_low`; y = 2.51 is
# NOT usable here because the launch blow-up above fires in that lane at approach speeds
# around 1 m/s.
_BUMP_LANE_Y = 2.71
_CREST_X = 4.63
_CREST_X_CAD = 4.6256


def _sim(pose) -> Sim:
    cfg = Config(
        seed=0,
        match=MatchConfig(practice_mode=True),
        fuel=_MINIMAL_FUEL,
        robots=(RobotEntry(name="a", start_pose=pose),),
    )
    sim = Sim(cfg)
    sim.reset(0)
    return sim


def _drive(sim: Sim, cmd, ticks: int) -> tuple[np.ndarray, float]:
    """Hold `cmd` for `ticks`; return the final pose and the peak body-z reached."""
    c = Controls.zeros(1)
    c.chassis[0] = cmd
    peak_z = 0.0
    for _ in range(ticks):
        s = sim.step(c)
        peak_z = max(peak_z, float(s.robot_z[0]))
    return sim.state().robot_pose[0].copy(), peak_z


def _support(sim: Sim) -> np.ndarray:
    return sim._drivetrain.wheel_support()[0]  # noqa: SLF001 (white-box diagnostic)


def test_slow_bump_approach_high_centres_and_cannot_drive_across():
    """THE BUG. Crawl onto the BUMP at a 0.5 m/s command and the robot grounds out on the
    crest with its front axle in the air, and full command will not take it any further.

    Pre-fix the same approach crossed, and so did every one of the 140 grid runs."""
    sim = _sim((2.5, _BUMP_LANE_Y, 0.0))
    pose, peak_z = _drive(sim, [0.5, 0.0, 0.0], 500)

    # It is ON the bump, short of the crest, and it got there by driving rather than by
    # being thrown (the crest ride height is 0.4154 m; anything near 1 m is the launch bug).
    assert 4.2 < pose[0] < _CREST_X, f"robot did not beach on the bump (x = {pose[0]:.3f})"
    assert peak_z < 0.6, f"robot was launched, not beached (peak z {peak_z:.2f} m)"

    support = _support(sim)
    assert float(support.min()) < 0.05, f"expected an axle in the air, got {support}"
    assert float(support.mean()) <= 0.55, f"expected half the footprint unsupported: {support}"

    # And it cannot drive out of it: three seconds of full forward command.
    after, _ = _drive(sim, [3.5, 0.0, 0.0], 150)
    advance = float(after[0] - pose[0])
    assert advance < 0.05, f"beached robot drove on across the bump ({advance:.3f} m)"
    assert after[0] < _CREST_X, "robot got over the crest anyway"


def _set_down(sim: Sim, x: float) -> None:
    q, v = sim._qpos_adr[0], sim._qvel_adr[0]  # noqa: SLF001
    sim._data.qpos[q : q + 7] = x, _BUMP_LANE_Y, 0.36, 1.0, 0.0, 0.0, 0.0  # noqa: SLF001
    sim._data.qvel[v : v + 6] = 0.0  # noqa: SLF001
    mujoco.mj_forward(sim.model, sim._data)  # noqa: SLF001
    _drive(sim, [0.0, 0.0, 0.0], 50)


def test_high_centred_robot_can_still_back_off_the_way_it_came():
    """The counterpart: being stuck is a force balance, not a frozen state. 3 cm short of the
    crest's middle the robot leans on its rear wheels enough to pull itself off. On the middle
    nothing presses on the wheels and it stays; there `test_slow_bump_approach` ends."""
    for short, leaves in ((0.03, True), (0.0, False)):
        sim = _sim((2.5, _BUMP_LANE_Y, 0.0))
        _set_down(sim, _CREST_X_CAD - short)
        assert sim._drivetrain.frame_load_share()[0] > 0.8  # noqa: SLF001
        assert float(_support(sim).min()) < 0.05

        pose, _ = _drive(sim, [-3.5, 0.0, 0.0], 150)
        assert (pose[0] < 3.5) == leaves, f"{short} m short of the middle: x = {pose[0]:.3f}"
        if leaves:
            assert float(_support(sim).min()) == 1.0


def test_flat_carpet_drive_is_bit_identical():
    """The carpet case must not move AT ALL. Every module reads full support on flat
    ground, so the per-module split is the flat quarter it always was, the frame carries
    nothing (`frame_load_share` is exactly 0 with no box-ground contact), and the traction
    normal is the same m*g floor.

    RE-PINNED, and the reason matters. The originals — 8.787833 / 6.446734 / 7.914955 —
    were this drivetrain's output BEFORE the pitch/roll/tip merge gave the robot wheel
    colliders. That merge made straight-line driving genuinely different: module forces act
    at the contact patch, the resulting pitch shifts the measured normals, and 60 ticks of
    full command lands 122 mm short of where a robot with no attitude at all did. Every
    number below was read off the merge as it stood, BEFORE the terrain work, and is
    unchanged by it — which is the invariant this test is really for. Terrain must not touch
    the carpet, and it does not."""
    expected = {
        (3.5, 0.0, 0.0): (8.666151, 1.000000, 0.000000),
        (0.0, 2.0, 0.0): (6.434572, 2.866907, 0.000217),
        (2.0, 0.0, 2.0): (7.890569, 1.544262, 1.646838),
    }
    for cmd, want in expected.items():
        sim = _sim((6.0, 1.0, 0.0))
        c = Controls.zeros(1)
        c.chassis[0] = list(cmd)
        for _ in range(60):
            sim.step(c)
            support = _support(sim)
            assert float(support.min()) == 1.0, f"carpet drive lost support: {support}"
            assert float(sim._drivetrain.frame_load_share()[0]) == 0.0, (  # noqa: SLF001
                "the frame took load on flat carpet"
            )
        got = sim.state().robot_pose[0]
        assert np.allclose(got, want, atol=1e-5), f"cmd {cmd}: pose {got} != merged {want}"


def test_airborne_robot_pinned_on_a_wall_has_no_shove_authority():
    """A robot lifted clear of the carpet and held against the alliance wall — the contact
    the old grounded check accepted as ground — cannot drive along it.

    Pre-fix `_normal_force` returned the full 559.2 N here, licensing mu*N = 671 N of
    tractive force out of a robot with nothing under its wheels: the same scenario reached
    0.44 m/s sideways in 0.36 s and was still accelerating when it landed. The command
    drives INTO the wall as well as along it, so the wall contact is live."""
    sim = _sim((2.4, 1.5, 0.0))
    model, data = sim.model, sim._data  # noqa: SLF001
    wall_x = max(
        float(model.geom_pos[g][0] + model.geom_size[g][0])
        for g in range(model.ngeom)
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(
            "alliance_wall_blue"
        )
    )
    adr = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "robot0_free")]
    # Clear of the wall face and nudged into it: a spawn that overlaps a collider is
    # resolved by ejection, which is not the scenario. y = 1.5 keeps the box out of
    # `tower_blue` (y 3.13-4.36), which would eject it the same way.
    data.qpos[adr : adr + 3] = [wall_x + 0.9144 / 2 + 0.02, 1.5, 1.20]
    data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[:] = 0.0
    data.qvel[sim._drivetrain._dof_adr[0]] = -0.6  # noqa: SLF001
    mujoco.mj_forward(model, data)

    c = Controls.zeros(1)
    c.chassis[0] = [-1.0, 3.5, 0.0]
    touched_wall = False
    for t in range(18):  # 0.36 s — the 0.95 m fall to the carpet takes 0.44 s
        s = sim.step(c)
        assert float(s.robot_z[0]) > 0.55, f"robot landed at tick {t}; window too long"
        touched_wall |= any(
            (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or "").startswith(
                "alliance_wall"
            )
            for k in range(data.ncon)
            for g in (data.contact.geom1[k], data.contact.geom2[k])
        )
        along_wall = abs(float(s.robot_vel[0, 1]))
        assert along_wall < 0.02, (
            f"airborne robot drove along the wall at {along_wall:.3f} m/s (tick {t})"
        )
    assert touched_wall, "scenario missed: the robot never reached the wall"


def test_bump_costs_real_time_against_matched_flat_carpet():
    """Crossing the BUMP has to cost something. 2.00 m centred on the crest against 2.00 m
    of clear carpet, same full command and the same 1.65 m of runup.

    Pre-fix: 0.640 s vs 0.580 s — 60 ms, which is why it read as a video game. The minimum
    speed on the bump was 3.291 m/s against a 3.52 m/s steady, a 6% dip. Now 0.680 s and
    2.814 m/s. What is left uncosted is contact dissipation, not traction: the robot shell
    is condim=1 frictionless and the far ramp hands back the whole climb, so a robot with
    the momentum to reach the crest coasts down the other side for free."""
    bump_t, bump_vmin = _timed_run(_BUMP_LANE_Y, 2.0, _CREST_X - 1.0, _CREST_X + 1.0)
    flat_t, flat_vmin = _timed_run(1.0, 6.0, 7.65, 9.65)

    assert bump_t - flat_t > 0.08, (
        f"bump cost only {bump_t - flat_t:.3f} s over matched carpet "
        f"(bump {bump_t:.3f} s, flat {flat_t:.3f} s)"
    )
    assert bump_vmin < 0.92 * flat_vmin, (
        f"bump barely slowed the robot ({bump_vmin:.3f} vs {flat_vmin:.3f} m/s)"
    )


def test_a_medium_speed_crossing_loses_a_third_of_its_speed():
    """The cost is strongly speed-dependent, which is the realistic shape: momentum carries
    a fast robot over, while a 1.6 m/s crossing drops to 1.04 m/s (pre-fix 1.45)."""
    _, bump_vmin = _timed_run(_BUMP_LANE_Y, 2.0, _CREST_X - 1.0, _CREST_X + 1.0, cmd=1.6)
    assert bump_vmin < 1.2, f"1.6 m/s crossing held {bump_vmin:.3f} m/s over the bump"


def _timed_run(y: float, x0: float, x_in: float, x_out: float, cmd: float = 3.5):
    """Seconds and minimum speed between x_in and x_out at `cmd` from x0."""
    sim = _sim((x0, y, 0.0))
    c = Controls.zeros(1)
    c.chassis[0] = [cmd, 0.0, 0.0]
    t_in: int | None = None
    v_min = float("inf")
    for t in range(600):
        s = sim.step(c)
        x = float(s.robot_pose[0, 0])
        if t_in is None:
            if x >= x_in:
                t_in = t
            continue
        v_min = min(v_min, float(np.hypot(s.robot_vel[0, 0], s.robot_vel[0, 1])))
        if x >= x_out:
            return (t - t_in) / 50.0, v_min
    raise AssertionError(f"never reached x = {x_out} (lane y = {y}, cmd = {cmd})")


def test_crest_transition_unloads_half_the_modules():
    """Weight transfer exists at all: going over the crest at full command the robot runs
    on two corners for a stretch, where before every module always had an identical quarter
    of the chassis budget no matter which corners were loaded."""
    sim = _sim((2.0, _BUMP_LANE_Y, 0.0))
    c = Controls.zeros(1)
    c.chassis[0] = [3.5, 0.0, 0.0]
    seen_half = False
    seen_full = False
    for _ in range(300):
        s = sim.step(c)
        grounded = int((_support(sim) > 0.5).sum())
        x = float(s.robot_pose[0, 0])
        if 4.0 < x < 5.4 and grounded <= 2:
            seen_half = True
        if x > 5.6 and grounded == 4:
            seen_full = True
    assert seen_half, "no module ever came off the ground crossing the bump"
    assert seen_full, "robot never regained full support back on the carpet"


def test_the_mg_floor_does_not_license_traction_with_nothing_under_the_wheels():
    """The floor is for the SETTLING case, and the settling case is "all four wheels down".

    Ungated it also fired on the airborne one, which is the opposite situation with the same
    signature — measured zero load. Crossing the crest at full command the two mid contacts
    register geometrically and carry 0.0 N, and the robot was handed the full m*g floor:
    668 N of traction budget, applied at the contact patches of a body in free flight, which
    is a pitch moment as well as a shove. Measured at x = 4.920 on lane y = 2.4: cap
    668.3 -> 0.0 N with the wheels reporting 0.0 N, and 670.4 -> 303.4 N one tick earlier
    where they really do carry 252.9 N.
    """
    sim = _sim((2.5, 2.4, 0.0))
    c = Controls.zeros(1)
    c.chassis[0] = [3.5, 0.0, 0.0]
    dt = sim._drivetrain  # noqa: SLF001

    seen_unloaded = False
    for _ in range(400):
        s = sim.step(c)
        x = float(s.robot_pose[0, 0])
        if not (4.0 < x < 5.4):
            continue
        wheel_n = float(dt.wheel_normals()[0].sum())
        cap = float(dt._f_cap_m[0].sum())  # noqa: SLF001
        # Whatever sits in the budget above mu*N_wheels is the tipped frame-drag surrogate,
        # which is brake-only by construction (the module targets are authority-scaled, so
        # its residual can never propel). Grip is what this test bounds.
        auth = float(dt._m_auth[0])  # noqa: SLF001
        allowance = (1.0 - auth) * float(dt._tipped_drag[0])  # noqa: SLF001
        grip = cap - allowance
        if wheel_n <= 1e-6:
            seen_unloaded = True
            assert grip <= 1e-6, (
                f"grip {grip:.1f} N at x={x:.3f} with 0 N measured on the wheels"
            )
            continue
        # Loaded: the same bound to 2%. It is not exact because the chassis total and the
        # per-wheel sum are two different contact filters — `_normal_force` counts every
        # non-fuel body contact steeper than _MIN_GROUND_NZ, `wheel_normals` only the four
        # wheel colliders — so mid-transit they disagree by about a percent.
        assert grip <= dt._wheel_cof[0] * wheel_n * 1.02 + 1.0, (  # noqa: SLF001
            f"grip {grip:.1f} N at x={x:.3f} exceeds mu*N = "
            f"{dt._wheel_cof[0] * wheel_n:.1f} N on {wheel_n:.1f} N of measured wheel load"  # noqa: SLF001
        )
    assert seen_unloaded, "the crest transit never unloaded the wheels — probe is not testing"
