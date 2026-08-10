"""Pushing-match acceptance (DESIGN §3.5, build step 4 deliverable 4).

An IDLE robot is a *braked swerve*, not a free-rolling box: its drivetrain still runs the
velocity tracker every substep, commanding zero velocity, so it resists a shove through the
same mu*N traction cap that limits the pusher. The physical consequences under test:

  * A driving robot CAN shove an idle one, but only slowly (both saturate at mu*N, so the
    pushed robot creeps rather than slides freely) — displacement is bounded.
  * Two robots driving head-on at full command stall near-static (a real pushing-match
    stalemate): the contact midpoint barely drifts.
  * No interpenetration: the rigid bumper boxes stay ~a bumper-length apart (only the
    small soft-contact compliance overlap, well under a ball diameter).

These run on a clear lane (y ~1.0, x ~6.5-8.5) away from the neutral fuel pile / hub / bumps so
they measure robot-on-robot contact, not field interactions. A 1-ball fuel pool keeps the
scene cheap and deterministic.

Spawns moved from x~5-6 to x~6.5-7.5 for the CAD field geometry: the BUMP/TRENCH shifted
~0.6 m toward field center and the BUMP widened in y, so blue colliders now reach x=5.223
and a robot at x=5.0, y=1.0 overlapped BUMP/TRENCH blue_low. The pair sits farther +x in
clear neutral space.

Spacing widened 1.0 -> 1.5 m when the intake became collision geometry: a deployed roller
reaches 0.636 m from robot centre, so two robots 1.0 m apart already overlap by 0.27 m
head-on. That is a start pose inside a collider, not a push fixture, and the pushing
physics under test is the same at any clear separation.
"""

from __future__ import annotations

from pwrdrive.config.models import Config, FuelConfig, RobotEntry
from pwrdrive.core.sim import Controls, Sim

_BUMPER = 0.9144  # robot bumper footprint (RobotParams.bumper_length)
# MuJoCo soft contacts allow a small penetration depth under load (the solref/solimp
# compliance). Under a sustained mu*N shove the two bumper boxes settle ~7 mm into each
# other — physically negligible (< 5% of a ball diameter), not a tunneling failure. Allow
# 2 cm of soft overlap before we call it interpenetration.
_CONTACT_SLOP = 0.02
_MINIMAL_FUEL = FuelConfig(pool_size=1, depot_count=0, chute_count=0, preload=0)


def _two_robot_sim(pose_a, pose_b) -> Sim:
    cfg = Config(
        robots=(
            RobotEntry(name="a", start_pose=pose_a),
            RobotEntry(name="b", start_pose=pose_b),
        ),
        fuel=_MINIMAL_FUEL,
    )
    sim = Sim(cfg)
    sim.reset(0)
    return sim


def test_idle_robot_resists_shove_but_can_be_moved_slowly():
    """A pusher at full command shoves an idle robot: it moves, but slowly, and never
    interpenetrates. Idle = zero-velocity tracking through the cap (DESIGN §3.5)."""
    sim = _two_robot_sim((6.5, 1.0, 0.0), (8.0, 1.0, 0.0))
    s = sim.reset(0)
    idle_x0 = float(s.robot_pose[1, 0])

    c = Controls.zeros(2)
    c.chassis[0] = [3.5, 0.0, 0.0]  # pusher: full-command +x into the idle robot
    # robot 1 stays idle (zero command).

    min_gap = float("inf")
    for _ in range(150):  # 3 s at 50 Hz
        s = sim.step(c)
        gap = float(s.robot_pose[1, 0] - s.robot_pose[0, 0])
        min_gap = min(min_gap, gap)

    displacement = float(s.robot_pose[1, 0]) - idle_x0

    # It DID move (the pusher has authority) ...
    assert displacement > 0.3, f"idle robot didn't move at all ({displacement:.3f} m)"
    # ... but SLOWLY: a free-sliding box shoved at 3.5 m/s for 3 s would travel many meters;
    # a braked swerve creeps. Bound it well under the free-slide distance.
    assert displacement < 4.0, (
        f"idle robot slid too freely ({displacement:.3f} m in 3 s) — traction cap not "
        "resisting the shove"
    )
    # No interpenetration at any point: rigid bumpers stay a bumper-length apart.
    assert min_gap >= _BUMPER - _CONTACT_SLOP, f"bumpers interpenetrated (min gap {min_gap:.4f} m)"


def test_head_on_full_command_stalls_near_static():
    """Two robots drive head-on at full command: a real pushing stalemate. The contact
    midpoint barely drifts and the bumpers never interpenetrate."""
    sim = _two_robot_sim((6.5, 1.0, 0.0), (8.0, 1.0, 3.14159))
    s = sim.reset(0)
    mid0 = float((s.robot_pose[0, 0] + s.robot_pose[1, 0]) / 2.0)

    c = Controls.zeros(2)
    c.chassis[0] = [3.5, 0.0, 0.0]  # a drives +x
    c.chassis[1] = [-3.5, 0.0, 0.0]  # b drives -x (field-relative; they collide)

    min_gap = float("inf")
    for _ in range(150):
        s = sim.step(c)
        min_gap = min(min_gap, float(s.robot_pose[1, 0] - s.robot_pose[0, 0]))

    mid1 = float((s.robot_pose[0, 0] + s.robot_pose[1, 0]) / 2.0)
    # Evenly matched -> the pair barely translates as a unit (stalemate).
    assert abs(mid1 - mid0) < 0.25, f"head-on pair drifted {abs(mid1 - mid0):.3f} m (not a stall)"
    assert min_gap >= _BUMPER - _CONTACT_SLOP, f"bumpers interpenetrated (min gap {min_gap:.4f} m)"


def test_idle_drivetrain_actually_applies_force():
    """Regression: idle robots must run the drivetrain tracker (not skip force application),
    else they'd behave like a free box. Verify the drivetrain writes a braking force to an
    idle, contacted robot that a pusher is driving into."""
    sim = _two_robot_sim((6.5, 1.0, 0.0), (8.0, 1.0, 0.0))
    sim.reset(0)
    c = Controls.zeros(2)
    c.chassis[0] = [3.5, 0.0, 0.0]
    # Step until they're in contact, then check the idle robot's applied planar force.
    for _ in range(30):
        sim.step(c)
    # Re-apply one substep's forces and read xfrc_applied before mj_step clears it.
    saved = sim._drivetrain.snapshot()  # noqa: SLF001 (white-box check)
    effective = sim._drivetrain.begin_tick(c.chassis)  # noqa: SLF001
    sim._drivetrain.apply_substep(sim._data, effective, sim._dt)  # noqa: SLF001
    idle_body = sim._body_ids[1]  # noqa: SLF001
    fx = float(sim._data.xfrc_applied[idle_body, 0])  # noqa: SLF001
    sim._drivetrain.restore(saved)  # noqa: SLF001
    # The idle robot, being shoved in +x, commands zero velocity -> the tracker applies a
    # NEGATIVE (braking) x force resisting the push.
    assert fx < -1.0, f"idle robot applied no resisting force (fx={fx:.2f} N)"
