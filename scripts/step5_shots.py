"""Generate the build-step-5 verification PNGs (mesh field, robot closeup, feed grid)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from pwrdrive.assets.scene import build_visual_assets
from pwrdrive.config.models import Alliance, Config, FuelConfig, RenderConfig, RobotEntry
from pwrdrive.core.sim import Controls, Sim
from pwrdrive.render.cameras import CAMERA_ORDER, FeedRenderer
from pwrdrive.render.topdown import TopDownRenderer

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")


def save_png(rgb: np.ndarray, path: Path) -> None:
    import pygame

    surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
    pygame.image.save(surf, str(path))
    print("saved", path)


def label(rgb: np.ndarray, text: str) -> np.ndarray:
    import pygame

    if not pygame.font.get_init():
        pygame.font.init()
    font = pygame.font.SysFont("monospace", 20, bold=True)
    surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
    img = font.render(text, True, (255, 240, 80))
    surf.blit(img, (8, 6))
    out = pygame.surfarray.array3d(surf)
    return np.transpose(out, (1, 0, 2))


def main() -> int:
    va = build_visual_assets(tag_json="assets/field/2026-rebuilt-welded.json")

    # Mid-match 6-robot scene: robot0 sits in the neutral zone facing the fuel pile with
    # a red robot ahead and the red HUB + AprilTags in view, so its feeds are full.
    robots = tuple(
        RobotEntry(
            name=f"r{i}",
            alliance=Alliance.BLUE if i < 3 else Alliance.RED,
            cameras=(i == 0),
            start_pose=[
                (7.0, 4.0345, 0.0),  # r0: neutral zone, facing red HUB / fuel
                (5.5, 2.2, 0.3),
                (5.5, 6.0, -0.3),
                (10.5, 4.0345, 3.14159),  # r3 red, ahead of r0
                (11.0, 2.2, 3.6),
                (11.0, 6.0, 2.7),
            ][i],
        )
        for i in range(6)
    )
    cfg = Config(robots=robots, render=RenderConfig(meshes=True), fuel=FuelConfig(chute_count=8))
    sim = Sim(cfg, visual=va)
    sim.reset(7)
    sim.start_match()
    # Let the match run into teleop so hubs/fuel are lively; gentle jostling.
    for t in range(120):
        c = Controls.zeros(6)
        c.chassis[0] = [0.6 * np.sin(0.05 * t), 0.3, 0.15 * np.sin(0.03 * t)]
        c.intake_active[0] = True
        for i in (1, 2, 3, 4, 5):
            c.chassis[i] = [0.8 * np.sin(0.05 * t + i), 0.6 * np.cos(0.04 * t + i), 0.15]
        c.intake_active[3] = True
        sim.step(c)

    td = TopDownRenderer(sim)
    save_png(label(td.render(), "step5 field meshes (top-down)"), OUT / "step5_field_meshes.png")

    # Robot closeup: a tight perspective on robot0 via a temporary tracking camera is
    # overkill; instead crop the top-down around robot0 and upscale 2x for the closeup.
    state = sim.state()
    rx, ry = state.robot_pose[0, 0], state.robot_pose[0, 1]
    full = td.render()
    h, w = full.shape[:2]
    # field->pixel: topdown is ortho over the field; map (x,y) to pixel.
    px = int(w * (rx / 16.541))
    py = int(h * (1.0 - ry / 9.144 * (9.144 / 8.069)))  # approx; just center a crop
    py = int(h * (1.0 - (ry / 8.069) * (8.069 / 9.144)))
    half = 150
    x0, x1 = max(px - half * 2, 0), min(px + half * 2, w)
    y0, y1 = max(py - half, 0), min(py + half, h)
    crop = full[y0:y1, x0:x1]
    big = np.repeat(np.repeat(crop, 2, axis=0), 2, axis=1)
    save_png(label(big, "step5 robot closeup (mesh + bumpers)"), OUT / "step5_robot_closeup.png")

    # Feed grid: 2x2 tile of the 4 robot0 feeds.
    fr = FeedRenderer(sim, 0)
    feeds = fr.render_all()
    tiles = [label(feeds[c], c) for c in CAMERA_ORDER]
    top = np.concatenate([tiles[0], tiles[1]], axis=1)
    bot = np.concatenate([tiles[2], tiles[3]], axis=1)
    grid = np.concatenate([top, bot], axis=0)
    save_png(grid, OUT / "step5_feeds_grid.png")

    td.close()
    fr.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
