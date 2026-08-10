"""Rotational drivetrain dynamics: pitch, roll, load transfer, tip-over (DESIGN §3.5).

Before this existed the robot had no rotational degrees of freedom worth the name. The
drivetrain wrote Fx, Fy and Tz into ``xfrc_applied`` with indices 2-4 explicitly zeroed,
and ``xfrc_applied`` acts at the body CoM, so no driving manoeuvre could produce a pitch or
roll moment at all -- measured min up_z over 1500 ticks of aggressive driving: 0.999673, all
of it from field geometry rather than from driving. The robot also stood on its bumper box,
so the polygon resisting an overturning moment was +-0.4572 m rather than the +-0.2921 m
module track a swerve base actually stands on, and every module was handed m*g/4 of normal
force regardless of what the chassis was doing.

Three changes, one mechanism: the module ground forces are applied at their contact
patches (``cg_height`` below the CoM), the robot stands on four wheel colliders at the
module track, and the per-module normal force is read back off those contacts. The
overturning moment then tilts the robot, the tilt shifts the measured normals, and the
shifted normals are the load transfer -- rather than three models that have to agree.

The angles are small and that is the physical answer, not a shortfall: a suspension-free
robot on solid tread pitches a fifth of a degree under maximum braking. What is large is
the LOAD TRANSFER (front/rear 197/82 N about a 140 N static share) and the tip margin,
which the high-cg lane below exercises.

Lane: the open carpet between the blue bump and the red hub, with no collider contact.
Every scenario here asserts its own lane stayed clean, because a robot that clipped a bump
ramp would produce a far larger and entirely meaningless pitch.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from pwrdrive.config.models import Config, FuelConfig, MatchConfig, RobotEntry, RobotParams
from pwrdrive.core.model import BUMPER_CLEARANCE
from pwrdrive.core.sim import Controls, Sim

_MINIMAL_FUEL = FuelConfig(pool_size=1, depot_count=0, chute_count=0, preload=0)
# Open carpet for a 4.3 m +x run followed by a 3.2 m -y snap: (1.5, 7.5) beached the
# corner manoeuvre on bump_blue_high_ramp_hi once the mechanisms' pack draw slowed the
# run-up, and a lane the robot cannot cross tests nothing.
_LANE = (5.8, 5.9, 0.0)
_STATIC_SHARE = 57.0 * 9.81 / 4.0  # N per module at rest


def _attitude(quat: np.ndarray) -> tuple[float, float]:
    """(pitch, roll) in degrees. Pitch is rotation about body +y, POSITIVE = nose down.
    Roll is rotation about body +x, POSITIVE = the +y (left) side rising."""
    w, x, y, z = quat
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -2.0 * (x * z - w * y)))))
    roll = math.degrees(math.asin(max(-1.0, min(1.0, 2.0 * (y * z + w * x)))))
    return pitch, roll


def _drive(cmd_fn, ticks: int, *, cg_height: float | None = None) -> dict:
    """Run ``_LANE`` and return per-tick attitude, speed and measured wheel normals."""
    kw = {} if cg_height is None else {"robot_params": RobotParams(cg_height=cg_height)}
    cfg = Config(
        seed=0,
        match=MatchConfig(practice_mode=True),
        fuel=_MINIMAL_FUEL,
        robots=(RobotEntry(name="r0", start_pose=_LANE),),
        **kw,
    )
    sim = Sim(cfg)
    sim.reset(0)
    c = Controls.zeros(1)
    model, data, bid = sim.model, sim._data, sim._body_ids[0]  # noqa: SLF001
    pitch, roll, speed, normals, up = [], [], [], [], []
    touched: set[str] = set()
    for t in range(ticks):
        cmd_fn(t, c)
        s = sim.step(c)
        p, r = _attitude(s.robot_quat[0])
        pitch.append(p)
        roll.append(r)
        speed.append(float(np.hypot(*s.robot_vel[0, :2])))
        normals.append(sim._drivetrain.wheel_normals()[0])  # noqa: SLF001
        q = s.robot_quat[0]
        up.append(1.0 - 2.0 * (q[1] ** 2 + q[2] ** 2))
        for ci in range(data.ncon):
            pair = (int(data.contact.geom1[ci]), int(data.contact.geom2[ci]))
            for g, other in (pair, pair[::-1]):
                if model.geom_bodyid[g] == bid:
                    touched.add(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other))
    return {
        "pitch": np.array(pitch),
        "roll": np.array(roll),
        "speed": np.array(speed),
        # (T, 4) FL, FR, RL, RR -- the canonical module order.
        "normals": np.array(normals),
        "up": np.array(up),
        "touched": touched,
        "sim": sim,
    }


def _launch_then_brake(t: int, c: Controls) -> None:
    c.chassis[0] = [3.5, 0.0, 0.0] if t < 80 else [0.0, 0.0, 0.0]


def test_hard_braking_pitches_the_nose_down_and_launching_lifts_it():
    r = _drive(_launch_then_brake, 140)
    assert r["touched"] == {"carpet"}, f"lane is not clear: {r['touched']}"
    assert r["speed"].max() > 3.0, "never got up to speed"

    nose_up = -r["pitch"][:80].min()
    nose_down = r["pitch"][80:].max()
    peak_decel = -float(np.diff(r["speed"][79:110]).min()) / 0.02
    assert peak_decel > 8.0, f"the brake was not hard ({peak_decel:.2f} m/s^2)"

    # Pre-fix both of these were identically zero: the drivetrain zeroed xfrc indices 3-4
    # and applied its force at the CoM. Applying it at the patch instead gives 0.12 deg of
    # nose-up under the launch and 0.22 deg of nose-down under the brake, which is 17x what
    # the same manoeuvre produces through the MuJoCo default contact stiffness alone.
    assert nose_down > 0.15, f"hard braking did not pitch the nose down ({nose_down:.4f} deg)"
    assert nose_up > 0.08, f"the launch did not lift the nose ({nose_up:.4f} deg)"
    assert nose_down > nose_up, (
        f"braking ({nose_down:.4f} deg) must out-pitch the launch ({nose_up:.4f} deg): "
        "it is stator-limited where the launch is supply-limited"
    )
    # And it is a rigid robot, not a car: no suspension means the angle stays small. A
    # degree here would mean the wheel compliance had been softened into fiction.
    assert nose_down < 1.0, f"{nose_down:.3f} deg of pitch is suspension travel, not tyre give"
    assert abs(r["roll"]).max() < 0.01, "a straight-line stop rolled the robot"


def test_braking_moves_the_load_onto_the_front_wheels():
    """The friction budget's per-module split is MEASURED, not assumed. This is the half of
    the fix that matters: the angle is a fifth of a degree, the load transfer is 40%."""
    r = _drive(_launch_then_brake, 140)
    assert r["touched"] == {"carpet"}, f"lane is not clear: {r['touched']}"
    n = r["normals"]
    front, rear = n[:, :2].mean(-1), n[:, 2:].mean(-1)

    at_rest = n[0]
    assert np.allclose(at_rest, _STATIC_SHARE, rtol=0.02), f"static share is not m*g/4: {at_rest}"

    launch = int(np.argmax(rear[:80] - front[:80]))
    brake = int(np.argmax(front[80:] - rear[80:])) + 80
    assert rear[launch] > 1.25 * _STATIC_SHARE and front[launch] < 0.75 * _STATIC_SHARE, (
        f"launch did not squat the rear: front {front[launch]:.1f} rear {rear[launch]:.1f}"
    )
    assert front[brake] > 1.35 * _STATIC_SHARE and rear[brake] < 0.65 * _STATIC_SHARE, (
        f"braking did not load the front: front {front[brake]:.1f} rear {rear[brake]:.1f}"
    )
    # The transfer is internal — it moves weight between axles, it does not create any.
    for k in (launch, brake):
        assert abs(n[k].sum() - 4.0 * _STATIC_SHARE) < 0.06 * 4.0 * _STATIC_SHARE, (
            f"tick {k}: the four wheels carry {n[k].sum():.1f} N, not m*g"
        )
    # Left/right stays even through the whole straight-line run: a fore-aft manoeuvre must
    # not manufacture a roll couple out of an asymmetric normal split.
    assert np.abs(n[:, 0] - n[:, 1]).max() < 1.0, "front pair loaded unevenly in a straight line"
    assert np.abs(n[:, 2] - n[:, 3]).max() < 1.0, "rear pair loaded unevenly in a straight line"


def test_a_hard_corner_rolls_the_robot_to_the_outside():
    """A 90 deg snap at speed scrubs the tyres sideways, and that side force acts at the
    carpet — cg_height below the CoM, so it rolls the robot away from the turn."""

    def snap(t: int, c: Controls) -> None:
        c.chassis[0] = [3.5, 0.0, 0.0] if t < 70 else [0.0, -3.5, 0.0]

    r = _drive(snap, 140)
    assert r["touched"] == {"carpet"}, f"lane is not clear: {r['touched']}"
    # Accelerating toward -y leans the robot onto its +y flank, exactly as a car turning
    # left leans onto its right-hand wheels. That flank compresses, so it also drops:
    # roll < 0 under `_attitude`'s convention (+y side up).
    assert r["roll"].min() < -0.2, f"the corner did not roll the robot ({r['roll'].min():.4f} deg)"
    assert r["roll"].max() < 0.01, "rolled INTO the turn"
    k = int(np.argmin(r["roll"]))
    n = r["normals"][k]
    outside, inside = n[[0, 2]].mean(), n[[1, 3]].mean()  # FL/RL are +y, FR/RR are -y
    assert outside > 2.0 * inside, (
        f"the outside pair did not take the load (+y {outside:.1f} N, -y {inside:.1f} N)"
    )
    assert abs(r["pitch"]).max() < abs(r["roll"]).max(), "a corner should roll, not pitch"


def test_the_support_polygon_is_the_module_track_not_the_bumper():
    rp = RobotParams()
    cfg = Config(fuel=_MINIMAL_FUEL, robots=(RobotEntry(name="a", start_pose=_LANE),))
    sim = Sim(cfg)
    s = sim.reset(0)
    m = sim.model
    box_hz = rp.robot_height / 2.0

    corners = set()
    for k in range(4):
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"robot0_wheel{k}")
        assert gid >= 0, f"wheel collider {k} is missing"
        pos, radius = m.geom_pos[gid], float(m.geom_size[gid][0])
        corners.add((round(float(pos[0]), 6), round(float(pos[1]), 6)))
        # Its lowest point is the carpet the body-frame origin sits box_hz above.
        assert abs(float(pos[2]) - radius + box_hz) < 1e-9, f"wheel {k} is not on the carpet datum"
    assert corners == {
        (sx * rp.module_offset, sy * rp.module_offset)
        for sx in (1.0, -1.0)
        for sy in (1.0, -1.0)
    }, f"wheels are not at the module track: {corners}"

    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "robot0_box")
    bottom = float(m.geom_pos[gid][2]) - float(m.geom_size[gid][2]) + box_hz
    assert abs(bottom - BUMPER_CLEARANCE) < 1e-9, f"bumper box bottom at {bottom:.4f} m"
    assert abs(float(m.geom_pos[gid][2]) + float(m.geom_size[gid][2]) - box_hz) < 1e-9, (
        "the box top moved off robot_height — that is the trench clearance datum"
    )

    # And at rest the robot stands on the wheels alone.
    for _ in range(50):
        s = sim.step(Controls.zeros(1))
    assert abs(float(s.robot_z[0]) - box_hz) < 0.005, f"rest height {float(s.robot_z[0]):.4f}"
    carpet = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "carpet")
    wheels = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"robot0_wheel{k}") for k in range(4)}
    data = sim._data  # noqa: SLF001
    bid = sim._body_ids[0]  # noqa: SLF001
    pairs = [(int(data.contact.geom1[i]), int(data.contact.geom2[i])) for i in range(data.ncon)]
    ground = {
        g for a, b in pairs if carpet in (a, b) for g in (a if b == carpet else b,)
        if m.geom_bodyid[g] == bid
    }
    assert ground == wheels, f"the robot is not standing on its wheels: {ground} vs {wheels}"


def test_tractive_force_acts_at_the_contact_patch_not_the_com():
    """White-box: on a level robot the applied moment IS the planar force times cg_height.

    Pre-fix ``xfrc_applied[2:5]`` were assigned 0.0 unconditionally, so this identity read
    0 == 168 N.m at full traction.
    """
    cfg = Config(fuel=_MINIMAL_FUEL, robots=(RobotEntry(name="a", start_pose=_LANE),))
    sim = Sim(cfg)
    sim.reset(0)
    c = Controls.zeros(1)
    c.chassis[0] = [3.5, 1.5, 0.0]
    for _ in range(6):
        sim.step(c)

    saved = sim._drivetrain.snapshot()  # noqa: SLF001
    effective = sim._drivetrain.begin_tick(c.chassis)  # noqa: SLF001
    sim._drivetrain.apply_substep(sim._data, effective, sim._dt)  # noqa: SLF001
    fx, fy, fz, tx, ty, _ = sim._data.xfrc_applied[sim._body_ids[0]]  # noqa: SLF001
    sim._drivetrain.restore(saved)  # noqa: SLF001

    h = RobotParams().cg_height
    assert np.hypot(fx, fy) > 100.0, "the probe caught the drivetrain doing nothing"
    assert fz == 0.0, "the ground reaction acquired a vertical component"
    assert abs(tx - h * fy) < 1e-3 * abs(h * fy) + 1e-6, f"roll moment {tx:.3f} != {h * fy:.3f}"
    assert abs(ty + h * fx) < 1e-3 * abs(h * fx) + 1e-6, f"pitch moment {ty:.3f} != {-h * fx:.3f}"


def test_a_high_cg_robot_tips_over_the_module_track():
    """The tip threshold is g*module_offset/cg_height, and which polygon that is can be read
    straight off the outcome: at cg_height 0.40 the module track gives way at 7.2 m/s^2 and
    the bumper perimeter would not until 11.2, and the brake in this lane peaks at ~10.6.
    A robot whose whole rear axle unloads there is standing on its track.

    The evidence moved from the pitch ANGLE to the axle load. Pitch used to reach 9.4 deg
    here, but only because the wheel-support rays granted every corner 60 mm of reach: the
    rear wheels read fully supported while 60 mm in the air, so all four modules kept
    braking all the way through the rotation. With the reach corrected to the tread (see
    `drivetrain._TREAD_TOUCH`) the rear axle stops making force the moment it leaves the
    ground, the brake halves to two motors, and the nod self-limits at 2.2 deg. That
    negative feedback is real -- lifting an axle costs you its motors -- and it is why this
    robot nods hard and recovers instead of going over. What it does NOT change is which
    polygon gave way, which is what this test is for."""
    rp = RobotParams()
    cg = 0.40
    on_track = 9.81 * rp.module_offset / cg
    on_bumper = 9.81 * (rp.bumper_length / 2.0) / cg

    shipped = _drive(_launch_then_brake, 140)
    tippy = _drive(_launch_then_brake, 140, cg_height=cg)
    assert tippy["touched"] == {"carpet"}, f"lane is not clear: {tippy['touched']}"

    decel = -float(np.diff(tippy["speed"][79:110]).min()) / 0.02
    assert on_track < decel < on_bumper, (
        f"the brake ({decel:.2f} m/s^2) has to land between the two polygons' thresholds "
        f"({on_track:.2f} / {on_bumper:.2f}) for this test to distinguish them"
    )
    # The whole REAR axle (RL, RR — the canonical order's last two) off the ground, not just
    # some wheel somewhere: that is the module track giving way and the bumper perimeter not.
    rear = tippy["normals"][80:, 2:]
    assert float(rear.max(axis=1).min()) <= 0.0, (
        f"a cg {cg} m robot braking at {decel:.2f} m/s^2 never unloaded its rear axle "
        f"(min over the brake {rear.max(axis=1).min():.1f} N) — the support polygon is still "
        "the bumper"
    )
    assert tippy["pitch"][80:].max() > 1.5, (
        f"a cg {cg} m robot braking at {decel:.2f} m/s^2 barely pitched "
        f"({tippy['pitch'][80:].max():.2f} deg)"
    )
    assert float(shipped["normals"][80:, 2:].max(axis=1).min()) > 0.0, (
        "the shipped cg_height also unloads its rear axle — the test no longer separates them"
    )
    assert shipped["pitch"][80:].max() < 0.5, "the shipped cg_height is not the calibrated one"


def _launch_caps(grip: bool) -> tuple[np.ndarray, float]:
    """(per-module friction caps, worst wheel-normal spread) over a full-command launch."""
    cfg = Config(
        fuel=_MINIMAL_FUEL,
        robots=(RobotEntry(name="a", start_pose=_LANE),),
        robot_params=RobotParams(load_transfer_grip=grip),
    )
    sim = Sim(cfg)
    sim.reset(0)
    c = Controls.zeros(1)
    c.chassis[0] = [3.5, 0.0, 0.0]
    caps, spread = None, 0.0
    for _ in range(60):
        sim.step(c)
        dt = sim._drivetrain  # noqa: SLF001
        n = dt.wheel_normals()[0]
        if float(n.max() - n.min()) > spread:
            spread = float(n.max() - n.min())
            caps = dt._f_cap_m[0].copy()  # noqa: SLF001
    return caps, spread


def test_the_friction_circle_reads_the_transfer_only_when_asked_to():
    """``RobotParams.load_transfer_grip`` is the seam, and it is OFF: the per-module CAP
    stays an even quarter of the chassis budget while the measured normals underneath it do
    not. The reason is docs/sim2d.md §2.3's — cg_height is an estimate and the identified
    torque law was fitted through the real robot's load transfer already, so feeding it in a
    second time cost pooled vx RMSE 0.173 -> 0.230 m/s on 2026-08-08_16-55-54. Flip it once
    cg_height is measured; this pins that the wiring behind the flag is real either way.
    """
    assert RobotParams().load_transfer_grip is False

    off, spread = _launch_caps(False)
    assert spread > 50.0, "the wheels never saw a load transfer, so nothing was under test"
    assert np.allclose(off, off[0]), f"the friction circle read the transfer with it off: {off}"

    on, _ = _launch_caps(True)
    assert on[2:].min() > 1.4 * on[:2].max(), (
        f"with the flag on the caps should follow the load, front {on[:2]} rear {on[2:]}"
    )
    # It redistributes the chassis budget, it does not enlarge it — which is what keeps the
    # airborne case, the ceiling and the tipped-drag surrogate arriving through one number.
    assert abs(on.sum() - off.sum()) < 1e-6 * off.sum(), (
        f"the budget changed size: {on.sum():.3f} vs {off.sum():.3f} N"
    )
