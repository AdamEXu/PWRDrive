"""Render one ball's whole journey — approach, capture, transit, launch, arc — to a GIF.

The instrument for "can you actually SEE it happen?". Two defects survived rounds of
verification because everything was checked numerically and nothing was ever rendered and
looked at: the turret hood pointed 90 deg off its own logical angle, and a launched ball
was parked under the floor for its entire flight while a 2-D HUD tracer stood in for it.
Both are obvious in one frame and invisible in any assertion anyone thought to write.

    uv run python scripts/sim/ball_journey.py --out /tmp/journey

Prints the ball's state and world position each tick alongside the frames, so a claim
about the path can be checked against the picture that produced it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
import PIL.Image
import PIL.ImageDraw

from pwrdrive.assets.scene import build_visual_assets
from pwrdrive.config.models import (
    Alliance,
    Config,
    ControlSource,
    FuelConfig,
    RenderConfig,
    RobotEntry,
)
from pwrdrive.core.fuel import FuelState
from pwrdrive.core.sim import Controls, Sim

# Facing -X at the blue DEPOT pile (the nearest fuel to a blue robot at reset: ~18 balls
# around x = 0.6, y = 6.36). The robot's intake is on +X, so it must approach yawed 180.
START_POSE = (2.90, 6.36, np.pi)
DRIVE_TICKS = 110
INTAKE_TICKS = 150


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("Logs/ball_journey"))
    p.add_argument("--ticks", type=int, default=340)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--width", type=int, default=900)
    p.add_argument("--height", type=int, default=560)
    p.add_argument("--every", type=int, default=2, help="keep every Nth frame in the GIF")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    tag = Path("assets/field/2026-rebuilt-welded.json")
    visual = build_visual_assets(tag_json=tag if tag.exists() else None)
    config = Config(
        robots=(
            RobotEntry(
                name="b0",
                alliance=Alliance.BLUE,
                control=ControlSource.IDLE,
                start_pose=START_POSE,
            ),
        ),
        render=RenderConfig(meshes=True),
        fuel=FuelConfig(preload=0),
        seed=args.seed,
    )
    sim = Sim(config, visual=visual)
    sim.reset(args.seed)
    sim.start_match()

    fuel = sim._fuel  # noqa: SLF001  (a diagnostic script, not a core consumer)
    renderer = mujoco.Renderer(sim.model, height=args.height, width=args.width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 6.5
    cam.elevation = -22.0
    options = mujoco.MjvOption()

    frames: list[PIL.Image.Image] = []
    tracked: int | None = None
    seen: dict[str, int] = {}

    for tick in range(args.ticks):
        controls = Controls.zeros(1)
        if tick < DRIVE_TICKS:
            controls.chassis[0] = (-1.1, 0.0, 0.0)
        if tick < INTAKE_TICKS:
            controls.intake_active[0] = True
        sim.step(controls)

        pose = sim._robot_pose4()[0]  # noqa: SLF001
        positions = fuel.positions(sim._data)  # noqa: SLF001
        if tracked is None:
            owned = [b for b in range(len(fuel.state)) if fuel.owner[b] == 0]
            if owned:
                tracked = owned[0]

        state = FuelState(int(fuel.state[tracked])).name if tracked is not None else "-"
        seen.setdefault(state, tick)

        cam.lookat[:] = [pose[0] - 0.8, pose[1], 0.6]
        cam.azimuth = float(np.degrees(pose[3])) - 40.0
        renderer.update_scene(sim._data, cam, options)  # noqa: SLF001
        image = PIL.Image.fromarray(renderer.render())

        turret = float(np.degrees(sim.state().robot_turret[0]))
        caption = f"t={tick:3d}  ball {tracked} {state}  turret {turret:+6.1f} deg"
        if tracked is not None:
            caption += f"  z={positions[tracked][2]:.2f} m"
        draw = PIL.ImageDraw.Draw(image)
        draw.rectangle([0, args.height - 22, args.width, args.height], fill=(20, 20, 24))
        draw.text((8, args.height - 17), caption, fill=(235, 235, 235))
        frames.append(image)

    keep = frames[:: args.every]
    gif = args.out / "ball_journey.gif"
    keep[0].save(gif, save_all=True, append_images=keep[1:], duration=60, loop=0)

    for state, tick in sorted(seen.items(), key=lambda kv: kv[1]):
        print(f"  first {state:10s} at tick {tick}")
    print(f"wrote {gif} ({len(keep)} frames)")

    if "IN_FLIGHT" not in seen:
        raise SystemExit("no ball was ever launched — the journey is incomplete")


if __name__ == "__main__":
    main()
