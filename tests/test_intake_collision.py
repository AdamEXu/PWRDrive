"""The intake is collision geometry, not decoration (docs/intake_damage_and_trench.md).

Three scenarios, and they are the whole point of the articulated collider:

  * a DEPLOYED intake driven into a wall stops the robot a roller's reach short of where
    the bumper would have stopped it, and registers damage at speed;
  * a robot with the intake at TOP cannot drive through a TRENCH;
  * the same robot at BOTTOM can.

Plus the calibration Adam asked for by name: intaking against a wall at approach speed is
FREE, and only a full-throttle slam costs anything.
"""

from __future__ import annotations

import numpy as np
import pytest

from pwrdrive.config.models import Alliance, Config, FuelConfig, MatchConfig, RobotEntry
from pwrdrive.core.sim import (
    WRIST_CMD_BOTTOM,
    WRIST_CMD_TOP,
    Controls,
    Sim,
)

_NO_FUEL = FuelConfig(pool_size=1, depot_count=0, chute_count=0, preload=0)
# Red alliance wall inner face; the field is the single source (walls carry a build-time
# outward tunnelling pad, so the face is the authored half, not the collider's).
_WALL_X = 16.541 - 0.05
_BUMPER_HALF_LEN = 0.9144 / 2.0


def _sim(pose: tuple[float, float, float]) -> Sim:
    cfg = Config(
        seed=0,
        match=MatchConfig(practice_mode=True),
        fuel=_NO_FUEL,
        robots=(
            RobotEntry(name="r0", alliance=Alliance.RED, control="idle", start_pose=pose),
        ),
    )
    sim = Sim(cfg)
    sim.reset(0)
    return sim


def _drive(sim: Sim, vx: float, ticks: int, wrist: int, settle: int = 0):
    """Hold `wrist` for `settle` ticks (the arm is a real second-order state, so TOP is
    2.6 s of travel away from rest), then drive at `vx` for `ticks`."""
    c = Controls.zeros(1)
    c.wrist_cmd[0] = wrist
    for _ in range(settle):
        sim.step(c)
    c.chassis[0] = [vx, 0.0, 0.0]
    s = sim.state()
    for _ in range(ticks):
        s = sim.step(c)
    return s


# --------------------------------------------------------------------------------------
# 1. A deployed intake stops the robot; it does not phase through
# --------------------------------------------------------------------------------------


def test_deployed_intake_stops_the_robot_short_of_the_wall():
    """Driven at the red alliance wall, a robot with the intake DOWN stalls with its bumper
    a roller's protrusion (~0.18 m) shy of where a robot with the intake retracted stalls.
    Before the collider existed both stopped in the same place and the intake swept through
    the wall."""
    down = _drive(_sim((15.0, 3.1, 0.0)), 3.0, 120, WRIST_CMD_BOTTOM)
    up = _drive(_sim((15.0, 3.1, 0.0)), 3.0, 120, WRIST_CMD_TOP, settle=160)

    x_down = float(down.robot_pose[0, 0])
    x_up = float(up.robot_pose[0, 0])
    # Both stalled against something rather than sailing on.
    assert abs(float(down.robot_vel[0, 0])) < 0.1, "deployed robot never stalled"
    assert abs(float(up.robot_vel[0, 0])) < 0.1, "retracted robot never stalled"
    # Retracted: the intake tucks inside the bumper footprint, so the BUMPER is what stops.
    assert x_up == pytest.approx(_WALL_X - _BUMPER_HALF_LEN, abs=0.03)
    # Deployed: the ROLLER is what stops, ~0.18 m further out.
    assert x_down < x_up - 0.12, (
        f"deployed intake bought no stand-off (down {x_down:.3f} vs up {x_up:.3f} m) — "
        "the collider is not tracking the wrist"
    )


def test_full_throttle_wall_slam_damages_the_intake():
    sim = _sim((15.0, 3.1, 0.0))
    s = _drive(sim, 4.4, 120, WRIST_CMD_BOTTOM)
    assert float(s.robot_intake_damage[0]) > 0.0, "a 4.4 m/s wall slam cost nothing"
    assert int(s.robot_intake_impacts[0]) >= 1
    kinds = [getattr(e, "kind", None) for e in sim.last_events]
    assert "TRENCH_STRIKE" not in kinds


def test_intaking_against_a_wall_is_free():
    """Adam's requirement, and the calibration that makes it true by construction:
    ``impact_v_free`` = 1.2 m/s sits just above ``IntakeConfig.capture_v_good`` = 1.1 m/s,
    the top of the full-rate capture band, so the entire useful intaking approach is free —
    and it stays free however long the robot leans on the wall afterwards."""
    sim = _sim((15.0, 3.1, 0.0))
    c = Controls.zeros(1)
    c.wrist_cmd[0] = WRIST_CMD_BOTTOM
    c.intake_active[0] = True
    c.chassis[0] = [1.0, 0.0, 0.0]  # under capture_v_good; a working intaking approach
    for _ in range(250):  # 5 s, most of it pressed against the wall
        s = sim.step(c)
    assert float(s.robot_intake_damage[0]) == 0.0
    assert int(s.robot_intake_impacts[0]) == 0


# --------------------------------------------------------------------------------------
# 2 + 3. The trench only admits a lowered intake
# --------------------------------------------------------------------------------------


def _trench_run(wrist: int, settle: int) -> tuple[Sim, float, bool]:
    """Drive along +x through the blue low trench and report (sim, final x, passed)."""
    sim = _sim((2.8, 0.6387, 0.0))
    slab = next(s for s in sim._ceiling_slabs if s[0] == "trench_blue_low_ceiling")  # noqa: SLF001
    s = _drive(sim, 3.0, 160, wrist, settle=settle)
    x = float(s.robot_pose[0, 0])
    return sim, x, x > slab[3] + _BUMPER_HALF_LEN


def test_intake_at_top_cannot_pass_the_trench():
    """The CAD sweep puts the wrist envelope 29 mm above the 0.5652 m ceiling at TOP and
    49 mm above it at the worst point of the sweep — interference is not monotone in u, so
    everything above ``wrist_u_trench_safe`` = 0.175 rot fouls. The robot is arrested at the
    mouth and the intake is written off."""
    sim, x, passed = _trench_run(WRIST_CMD_TOP, settle=160)
    assert not passed, f"robot sailed through the trench with the intake at TOP (x={x:.3f})"
    assert bool(sim.state().robot_intake_destroyed[0])
    assert float(sim._wrist.u[0]) > sim._wrist_p.u_trench_safe  # noqa: SLF001


def test_intake_at_bottom_passes_the_trench():
    sim, x, passed = _trench_run(WRIST_CMD_BOTTOM, settle=0)
    assert passed, f"robot could not drive through the trench with the intake down (x={x:.3f})"
    assert not bool(sim.state().robot_intake_destroyed[0])
    assert float(sim.state().robot_intake_damage[0]) == 0.0


# --------------------------------------------------------------------------------------
# Masks + determinism
# --------------------------------------------------------------------------------------


def test_intake_collider_never_touches_fuel_or_the_carpet():
    """Non-negotiable (§2.1a): the collider sits exactly on top of intake.py's kinematic
    capture volume, and the CAD roller dips 11 mm below the carpet at BOTTOM.

    The BUMP used to be on this list, excluded on the grounds that a deployed intake
    "would make the robot unable to cross one". That was backwards: a deployed intake
    SHOULD foul a bump, and the team lead's account is that they raise to MIDDLE or TOP
    before crossing precisely because BOTTOM damages the arm. It is now on the intake
    layer, and a BOTTOM crossing costs real damage (see the bump tests below)."""
    import mujoco

    cfg = Config(
        seed=0,
        robots=(RobotEntry(name="b0", alliance=Alliance.BLUE, start_pose=(2.0, 4.0, 0.0)),),
    )
    sim = Sim(cfg)
    sim.reset(0)
    model = sim.model
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "robot0_intake")
    ct, ca = int(model.geom_contype[gid]), int(model.geom_conaffinity[gid])
    for other in ("carpet", "fuel0_geom", "trench_blue_low_ceiling"):
        oid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, other)
        assert oid >= 0, other
        oct_, oca = int(model.geom_contype[oid]), int(model.geom_conaffinity[oid])
        assert not ((ct & oca) or (oct_ & ca)), f"intake must not collide with {other}"
    for other in ("alliance_wall_blue", "hub_blue", "bump_blue_low_crest"):
        oid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, other)
        oct_, oca = int(model.geom_contype[oid]), int(model.geom_conaffinity[oid])
        assert (ct & oca) or (oct_ & ca), f"intake must collide with {other}"


def test_intake_damage_is_deterministic():
    def run() -> bytes:
        sim = _sim((15.0, 3.1, 0.0))
        s = _drive(sim, 4.4, 140, WRIST_CMD_BOTTOM)
        return (
            s.robot_intake_damage.tobytes()
            + s.robot_intake_impacts.tobytes()
            + s.robot_pose.tobytes()
        )

    assert run() == run()


def test_wrist_cmd_defaults_to_the_legacy_derived_pose():
    """A caller that never sets ``wrist_cmd`` gets exactly the pre-existing behaviour: the
    arm rests at BOTTOM and idles to MIDDLE."""
    sim = _sim((8.0, 4.0, 0.0))
    assert float(sim._wrist.u[0]) == pytest.approx(sim._wrist_p.u_bottom)  # noqa: SLF001
    for _ in range(200):
        sim.step(Controls.zeros(1))
    assert float(sim._wrist.u[0]) == pytest.approx(sim._wrist_p.u_mid, abs=0.02)  # noqa: SLF001
    assert not np.any(sim.state().robot_intake_destroyed)
