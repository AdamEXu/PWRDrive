"""Watch a ball get intaked, tick by tick, headless.

Drives one robot into a ball parked on the carpet with the intake running, and reports
what the mechanism did on every control tick: where the wrist is, where the ball is in the
robot frame, its queue coordinate along the intestine, its path substate, and whether the
shooter let it out. Renders an oblique close-up strip with the chassis box drawn
translucent, so the transit through the robot is actually visible.

Run:  uv run scripts/intake_watch.py [--out DIR] [--speed 1.0] [--no-png]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np

from pwrdrive.config.models import Config, FuelConfig, MatchConfig, RenderConfig, RobotEntry
from pwrdrive.core.sim import Controls, Sim

TICK = 0.02
_FUEL = FuelConfig(pool_size=6, depot_count=0, chute_count=0, preload=0)


def build(start: tuple[float, float, float] = (1.6, 4.0, 0.0)) -> Sim:
    cfg = Config(
        seed=0,
        match=MatchConfig(practice_mode=True),
        fuel=_FUEL,
        render=RenderConfig(width=640, height=480),
        robots=(RobotEntry(name="r0", start_pose=start),),
    )
    sim = Sim(cfg)
    sim.reset(0)
    return sim


def park_ball(sim: Sim, ball: int, x: float, y: float) -> None:
    """Put a loose ball on the carpet at (x, y), at rest and awake."""
    q = sim._fuel.qpos_slice(ball)  # noqa: SLF001
    d = sim._fuel.dof_slice(ball)  # noqa: SLF001
    sim._data.qpos[q.start : q.start + 3] = (x, y, sim._config.fuel.diameter / 2.0 + 0.002)
    sim._data.qpos[q.start + 3 : q.start + 7] = (1.0, 0.0, 0.0, 0.0)
    sim._data.qvel[d.start : d.start + 6] = 0.0
    mujoco.mj_forward(sim._model, sim._data)  # noqa: SLF001


class Strip:
    """Oblique close-up frames of one robot, chassis translucent, saved as a PNG strip."""

    def __init__(self, sim: Sim, enabled: bool, w: int = 420, h: int = 320):
        self._frames: list[np.ndarray] = []
        self._sim = sim
        self._r = None
        if not enabled:
            return
        m = sim._model  # noqa: SLF001
        for name, alpha in (("robot0_box", 0.18), ("robot0_nose", 0.18), ("robot0_intake", 0.30)):
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
            if g >= 0:
                m.geom_rgba[g, 3] = alpha
        self._r = mujoco.Renderer(m, height=h, width=w)
        self._cam = mujoco.MjvCamera()
        self._cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._cam.distance = 1.55
        self._cam.azimuth = 105.0
        self._cam.elevation = -9.0

    def snap(self) -> None:
        if self._r is None:
            return
        sim = self._sim
        pose = sim._robot_pose4()[0]  # noqa: SLF001
        self._cam.lookat[:] = (pose[0] + 0.25, pose[1], 0.28)
        self._r.update_scene(sim._data, camera=self._cam)  # noqa: SLF001
        self._frames.append(self._r.render().copy())

    def save(self, path: Path, cols: int = 8) -> None:
        if self._r is None or not self._frames:
            return
        import pygame

        rows = []
        for k in range(0, len(self._frames), cols):
            row = self._frames[k : k + cols]
            while len(row) < cols:
                row.append(np.zeros_like(row[0]))
            rows.append(np.hstack(row))
        grid = np.vstack(rows)
        surf = pygame.surfarray.make_surface(grid.swapaxes(0, 1))
        pygame.image.save(surf, str(path))
        self._r.close()
        print(f"  wrote {path}")


def watch(out: Path, speed: float, png: bool) -> None:
    sim = build()
    ball = 0
    pose0 = sim._robot_pose4()[0]  # noqa: SLF001
    park_ball(sim, ball, pose0[0] + 1.4 * np.cos(pose0[3]), pose0[1] + 1.4 * np.sin(pose0[3]))
    strip = Strip(sim, png)

    c = Controls.zeros(1)
    c.chassis[0] = [speed, 0.0, 0.0]
    c.intake_active[0] = True

    print(f"  path length {sim.intake.path_length:.3f} m, "
          f"transit {sim._config.mechanism.transit_time:.2f} s, "  # noqa: SLF001
          f"feed {sim.intake.path_length / sim._config.mechanism.transit_time:.2f} m/s")  # noqa: SLF001
    print("  tick   wrist_u    ball_x_body   s(m)   state      spun   aim   held")
    prev_state = None
    seen = False
    for t in range(280):
        st = sim.step(c)
        pose = sim._robot_pose4()[0]  # noqa: SLF001
        bp = sim._fuel.positions(sim._data)[ball]  # noqa: SLF001
        cy, sy = np.cos(-pose[3]), np.sin(-pose[3])
        bx = cy * (bp[0] - pose[0]) - sy * (bp[1] - pose[1])
        by = sy * (bp[0] - pose[0]) + cy * (bp[1] - pose[1])
        s = sim.intake.path_s(ball)
        state = sim.intake.path_state(ball)
        shooter = sim._shooting.shooter  # noqa: SLF001
        held = [e.kind for e in sim._last_events if hasattr(e, "kind")]  # noqa: SLF001
        print(
            f"  {t:4d}   {float(sim._wrist.u[0]):+0.4f}   {bx:+7.3f}     "  # noqa: SLF001
            f"{'--' if s is None else f'{s:6.3f}'}  {'' if state is None else state.name:<13}"
            f"{bool(shooter.spun_up()[0]):d}     {bool(shooter.aim_ready()[0]):d}   "
            f"{','.join(str(h) for h in held if h in ('HELD', 'FIRED'))}"
        )
        # Coast to a stop once the outcome is settled — captured, or spat far enough out of
        # the mouth that it is not coming back — so the alliance wall never enters frame.
        settled = state is not None or abs(by) > 0.32
        if settled:
            c.chassis[0] = [0.0, 0.0, 0.0]
        if t % (8 if state is not None else 3) == 0 or state != prev_state:
            strip.snap()
        prev_state = state
        seen = seen or state is not None
        if seen and state is None:
            strip.snap()
            break
        if settled and state is None and t > 90:
            break
    strip.save(out / f"intake_watch_{speed:.1f}.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--no-png", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    watch(a.out, a.speed, not a.no_png)


if __name__ == "__main__":
    main()
