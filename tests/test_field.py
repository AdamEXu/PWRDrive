"""Field-geometry sanity tests (DESIGN §3.3): trench ceiling height, pass-under,
wall containment, BUMP crossing.

The field colliders are now GENERATED FROM CAD (scripts/gen_field_from_cad.py); the
manual's numbers are sanity references with tolerance, not exact sources. Element
positions are read from the field data (load_field) rather than hardcoded, so these
tests follow the CAD without edits when the CAD is re-swapped."""

from __future__ import annotations

import mujoco
import numpy as np

from pwrdrive.config.models import Config, RobotEntry
from pwrdrive.core.model import build_model, load_field
from pwrdrive.core.sim import Controls, Sim

# Manual reference clearance; CAD must land within tolerance (WARN-with-numbers on drift).
TRENCH_CEILING_Z = 0.565
TRENCH_CEILING_TOL = 0.01  # CAD ceiling underside must be within 1 cm of the manual 0.565
REST_Z = 0.25  # robot body-center height at rest (robot_height / 2)
BUMP_H = 0.16537


def _field():
    return load_field(Config().field_file)


def _elem_center(kind: str, name_contains: str) -> tuple[float, float]:
    """(x, y) center of the first field element of `kind` whose name contains the token."""
    for e in _field().raw[kind]:
        if name_contains in e["name"]:
            return tuple(e["center"])
    raise KeyError(f"no {kind} matching {name_contains!r}")


def _single_robot_cfg(x: float, y: float, yaw: float = 0.0) -> Config:
    return Config(robots=(RobotEntry(name="r0", start_pose=(x, y, yaw)),))


def _drive(sim: Sim, vx: float, vy: float, ticks: int):
    """Drive with a constant command; returns (xs, ys, zs) trajectories."""
    c = Controls.zeros(1)
    c.chassis[0] = [vx, vy, 0.0]
    xs, ys, zs = [], [], []
    for _ in range(ticks):
        s = sim.step(c)
        xs.append(float(s.robot_pose[0, 0]))
        ys.append(float(s.robot_pose[0, 1]))
        zs.append(float(s.robot_z[0]))
    return np.array(xs), np.array(ys), np.array(zs)


def test_trench_ceiling_at_exact_clearance():
    cfg = Config()
    model = build_model(cfg)
    names = [t["name"] for t in load_field(cfg.field_file).raw["trenches"]]
    assert len(names) == 4
    for name in names:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{name}_ceiling")
        assert gid >= 0, f"missing ceiling geom for {name}"
        underside = model.geom_pos[gid][2] - model.geom_size[gid][2]
        # CAD-derived clearance must land within tolerance of the manual 0.565 m (a sanity
        # assertion, not an exact pin — the CAD ceiling underside measured 0.5652 m).
        assert abs(underside - TRENCH_CEILING_Z) < TRENCH_CEILING_TOL, (
            f"{name}: CAD ceiling underside {underside:.4f} m deviates > {TRENCH_CEILING_TOL} m "
            f"from the manual reference {TRENCH_CEILING_Z} m — CAD may have changed"
        )


def test_short_robot_passes_under_trench():
    # 0.5 m-tall robot driven along +x through the blue-low trench opening (CAD position).
    tx, ty = _elem_center("trenches", "blue_low")
    sim = Sim(_single_robot_cfg(tx - 3.0, ty))
    sim.reset(0)
    xs, _, zs = _drive(sim, 2.0, 0.0, 260)
    assert xs[-1] > tx + 0.6, (
        f"robot did not pass under the trench (x={xs[-1]:.3f}, trench x={tx:.3f})"
    )
    assert zs.max() < REST_Z + 0.05, f"robot lifted while passing under (z={zs.max():.3f})"


def test_walls_contain_robot_driven_outward_10s():
    field = load_field(Config().field_file)

    # Full speed into the low guardrail for 10 s.
    sim = Sim(_single_robot_cfg(field.length / 2, field.width / 2))
    sim.reset(0)
    _, ys, zs = _drive(sim, 0.0, -3.5, 500)
    assert ys.min() > 0.3, f"robot escaped through the guardrail (y={ys.min():.3f})"
    assert zs.max() < 0.45, f"robot climbed the guardrail (z={zs.max():.3f})"

    # Full speed into the red alliance wall for 10 s.
    sim = Sim(_single_robot_cfg(field.length / 2, field.width / 2))
    sim.reset(0)
    xs, _, zs = _drive(sim, 3.5, 0.0, 500)
    assert xs.max() < field.length - 0.3, (
        f"robot escaped through the alliance wall (x={xs.max():.3f})"
    )
    assert zs.max() < 0.45, f"robot climbed the wall (z={zs.max():.3f})"


def test_bump_crossing_at_2ms():
    # Commanded across the blue-low BUMP (CAD position) at 2 m/s.
    bx, by = _elem_center("bumps", "blue_low")
    far = bx + 1.0  # a full metre past the bump center = cleared the far ramp
    sim = Sim(_single_robot_cfg(bx - 2.4, by))
    sim.reset(0)
    xs, _, zs = _drive(sim, 2.0, 0.0, 320)

    # Ends up on the far side.
    assert xs[-1] > far, f"robot did not cross the BUMP (x={xs[-1]:.3f}, bump x={bx:.3f})"

    # Never airborne > 0.25 m above the highest driving surface (crest).
    assert zs.max() <= REST_Z + BUMP_H + 0.25, f"robot went ballistic (z={zs.max():.3f})"

    # Never stuck: monotonic-ish forward progress in every 1 s window while crossing.
    window = 50  # ticks = 1 s
    for start in range(0, len(xs) - window, window):
        if xs[start] > far:
            break
        dx = xs[start + window] - xs[start]
        assert dx > 0.05, f"robot stalled near x={xs[start]:.3f} (dx={dx:.4f} in 1 s)"
