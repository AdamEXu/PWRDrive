"""Drive-feel harness (build: drive-feel fix). Scripted maneuvers + printed metrics +
top-down PNG strips, so "how the robot FEELS to drive" is a number, not a vibe.

Maneuvers (all seed-0 deterministic, practice mode, near-empty fuel pool):
  A release_stop      full-speed cruise, release keys -> stop distance / time.
  B wall_release      full-command ram into the alliance wall, hold to a stall, release
                      -> settle time, residual push force, post-release wall slide.
  C transitions       sprint -> strafe -> diagonal at full command -> per-leg transition
                      time + speed overshoot (rubber-banding check).
  D wall_push_held    full-command shove into the wall held for 3 s -> sustained push
                      force (defense must stay firm) + slide-along-wall drift.

Run:  uv run scripts/feel_check.py [--out DIR] [--no-png]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pwrdrive.config.models import Config, FuelConfig, MatchConfig, RobotEntry
from pwrdrive.core.sim import Controls, Sim

TICK = 0.02  # 50 Hz control tick
_MINIMAL_FUEL = FuelConfig(pool_size=1, depot_count=0, chute_count=0, preload=0)

# Red alliance wall inner face is at x = 16.541; bumper half-extent 0.4572.
WALL_X = 16.541


def _sim(start_pose: tuple[float, float, float]) -> Sim:
    cfg = Config(
        seed=0,
        match=MatchConfig(practice_mode=True),
        fuel=_MINIMAL_FUEL,
        robots=(RobotEntry(name="r0", start_pose=start_pose),),
    )
    s = Sim(cfg)
    s.reset(0)
    return s


def _probe_force(sim: Sim) -> np.ndarray:
    """Planar drivetrain force (N) the tracker would apply RIGHT NOW for the last
    effective command. Side-effect-free: snapshots/restores the envelope integrator and
    clears xfrc afterwards (same white-box pattern as test_pushing)."""
    dt = sim._drivetrain  # noqa: SLF001
    saved = dt.snapshot()
    dt.apply_substep(sim._data, sim._last_controls, sim._dt)  # noqa: SLF001
    f = sim._data.xfrc_applied[sim._body_ids[0], :2].copy()  # noqa: SLF001
    dt.restore(saved)
    sim._data.xfrc_applied[:] = 0.0  # noqa: SLF001
    return f


class _Strip:
    """Collects top-down frames and writes a horizontal PNG strip."""

    def __init__(self, sim: Sim, enabled: bool):
        self._frames: list[np.ndarray] = []
        self._r = None
        if enabled:
            from pwrdrive.render.topdown import TopDownRenderer

            self._r = TopDownRenderer(sim, width=420, height=220)

    def snap(self) -> None:
        if self._r is not None:
            self._frames.append(self._r.render().copy())

    def save(self, path: Path) -> None:
        if self._r is None or not self._frames:
            return
        import pygame

        strip = np.hstack(self._frames)
        surf = pygame.surfarray.make_surface(strip.swapaxes(0, 1))
        pygame.image.save(surf, str(path))
        self._r.close()
        print(f"    strip: {path}")


def maneuver_release_stop(out: Path, png: bool) -> dict:
    """A: cruise +y at full command on the clear x=5.3 lane, release, measure the stop."""
    sim = _sim((5.3, 1.0, 0.0))
    strip = _Strip(sim, png)
    c = Controls.zeros(1)
    c.chassis[0] = [0.0, 3.5, 0.0]
    s = sim.state()
    for _ in range(60):  # 1.2 s: fully up to speed through the 4 m/s^2 envelope
        s = sim.step(c)
    v_rel = float(np.linalg.norm(s.robot_vel[0, :2]))
    rel_pos = s.robot_pose[0, :2].copy()
    strip.snap()

    c.chassis[0] = [0.0, 0.0, 0.0]
    stop_t = stop_d = float("nan")
    for t in range(150):
        s = sim.step(c)
        if t in (5, 15, 30):
            strip.snap()
        if float(np.linalg.norm(s.robot_vel[0, :2])) < 0.05 and np.isnan(stop_t):
            stop_t = (t + 1) * TICK
            stop_d = float(np.linalg.norm(s.robot_pose[0, :2] - rel_pos))
    strip.snap()
    strip.save(out / "feel_release_stop.png")
    return {"release_speed": v_rel, "stop_time_s": stop_t, "stop_dist_m": stop_d}


def maneuver_wall_release(out: Path, png: bool) -> dict:
    """B: full command +x on the y=1.0 lane into the red-corner OUTPOST box (a
    frictionless full-stop barrier, same collision class as the alliance wall), hold
    ~2 s past contact, release. Measure how long the drivetrain keeps shoving
    (residual force), when the robot goes dead, and post-release slide along the
    barrier."""
    sim = _sim((14.6, 1.0, 0.0))
    strip = _Strip(sim, png)
    c = Controls.zeros(1)
    c.chassis[0] = [3.5, 0.0, 0.0]
    s = sim.state()
    for _ in range(130):  # reach the wall (~0.75 s) + 1.8 s stalled shove
        s = sim.step(c)
    strip.snap()
    y_rel = float(s.robot_pose[0, 1])

    c.chassis[0] = [0.0, 0.0, 0.0]
    settle_t = float("nan")
    push_02 = push_03 = float("nan")
    max_force_after_03 = 0.0
    for t in range(100):  # 2 s post-release
        s = sim.step(c)
        if t in (5, 15):
            strip.snap()
        f = float(np.linalg.norm(_probe_force(sim)))
        speed = float(np.linalg.norm(s.robot_vel[0, :2]))
        elapsed = (t + 1) * TICK
        if abs(elapsed - 0.2) < 1e-9:
            push_02 = f
        if abs(elapsed - 0.3) < 1e-9:
            push_03 = f
        if elapsed > 0.3:
            max_force_after_03 = max(max_force_after_03, f)
        if np.isnan(settle_t) and speed < 0.02 and f < 30.0:
            settle_t = elapsed
    slide = abs(float(s.robot_pose[0, 1]) - y_rel)
    strip.snap()
    strip.save(out / "feel_wall_release.png")
    return {
        "settle_time_s": settle_t,
        "push_N_at_0.2s": push_02,
        "push_N_at_0.3s": push_03,
        "max_push_N_after_0.3s": max_force_after_03,
        "wall_slide_m_2s": slide,
    }


def maneuver_transitions(out: Path, png: bool) -> dict:
    """C: sprint +x -> strafe +y -> diagonal (-x,-y), 1.5 s legs at full command on the
    open mid-field lane. Per leg: time to align 90% with the new direction + worst
    speed overshoot over the 3.5 m/s envelope (rubber-banding check)."""
    sim = _sim((5.7, 2.0, 0.0))
    strip = _Strip(sim, png)
    legs = [
        ("sprint+x", np.array([3.5, 0.0])),
        # Turned by exactly 90 degrees the wheels may swing either way round.
        ("strafe+y", np.array([0.06, 3.5])),
        ("diag-x-y", np.array([-2.4749, -2.4749])),
    ]
    c = Controls.zeros(1)
    out_metrics: dict = {}
    overshoot = 0.0
    for name, v in legs:
        c.chassis[0] = [v[0], v[1], 0.0]
        vhat = v / np.linalg.norm(v)
        align_t = float("nan")
        for t in range(75):  # 1.5 s
            s = sim.step(c)
            vel = s.robot_vel[0, :2]
            speed = float(np.linalg.norm(vel))
            overshoot = max(overshoot, speed - 3.5)
            if np.isnan(align_t) and speed > 3.1 and float(vel @ vhat) > 0.9 * speed:
                align_t = (t + 1) * TICK
            if t in (0, 48, 74):
                strip.snap()
        out_metrics[f"{name}_settle_s"] = align_t
    out_metrics["speed_overshoot_mps"] = overshoot
    strip.save(out / "feel_transitions.png")
    return out_metrics


def maneuver_wall_push_held(out: Path, png: bool) -> dict:
    """D: shove the red-corner OUTPOST box (frictionless barrier) at full command and
    HOLD for 3 s. Defense check: the sustained push must stay firm (near the mu*N
    cap), and the robot must not creep sideways along the frictionless surface while
    shoving straight into it."""
    sim = _sim((15.2, 1.0, 0.0))
    strip = _Strip(sim, png)
    c = Controls.zeros(1)
    c.chassis[0] = [3.5, 0.0, 0.0]
    s = sim.state()
    for _ in range(60):  # reach + seat against the wall
        s = sim.step(c)
    y0 = float(s.robot_pose[0, 1])
    strip.snap()
    forces = []
    for t in range(150):  # 3 s held
        s = sim.step(c)
        forces.append(float(_probe_force(sim)[0]))
        if t in (74, 149):
            strip.snap()
    slide = abs(float(s.robot_pose[0, 1]) - y0)
    strip.save(out / "feel_wall_push_held.png")
    return {
        "mean_push_N": float(np.mean(forces)),
        "min_push_N": float(np.min(forces)),
        "held_slide_m_3s": slide,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("."), help="PNG output directory")
    ap.add_argument("--no-png", action="store_true", help="metrics only, skip rendering")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    png = not args.no_png

    print("PWRDrive feel check (seed 0, deterministic)")
    for name, fn in (
        ("A release_stop", maneuver_release_stop),
        ("B wall_release", maneuver_wall_release),
        ("C transitions", maneuver_transitions),
        ("D wall_push_held", maneuver_wall_push_held),
    ):
        m = fn(args.out, png)
        print(f"  {name}:")
        for k, v in m.items():
            print(f"    {k:>24}: {v:.3f}" if isinstance(v, float) else f"    {k:>24}: {v}")


if __name__ == "__main__":
    main()
