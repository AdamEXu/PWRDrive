"""Camera-feed side panel compositor (DESIGN §5, build step 5 deliverable 5).

Composites the four robot camera feeds into a vertical side panel that sits next to the
top-down view. The panel renders at a configurable rate (default 24 fps) independent of
the 60 fps top-down; between feed refreshes the last feed frame is reused, so the top-
down stays smooth while the feeds update at their own cadence.

Pure over numpy arrays (like ``HudRenderer``): it labels + stacks the RGB feed frames
with pygame fonts (offscreen, no display) and returns a single panel RGB array the app
blits beside the top-down. Owning the compose here keeps the app loop thin.
"""

from __future__ import annotations

import numpy as np

from pwrdrive.render.cameras import CAMERA_ORDER

_LABEL = {
    "front_left": "FRONT LEFT",
    "front_right": "FRONT RIGHT",
    "rear_left": "REAR LEFT",
    "rear_right": "REAR RIGHT",
}
_BG = (12, 13, 16)
_LABEL_BG = (24, 26, 32)
_LABEL_FG = (235, 235, 240)
_HEADER_BG = (30, 34, 44)
_HEADER_FG = (235, 235, 240)


class FeedsPanel:
    """Stacks the 4 feeds (in CAMERA_ORDER) into one labeled vertical RGB panel.

    ``robot_index`` (for the header caption "robotN cameras — C to hide") tells a first-
    time user which robot they're seeing through and how to dismiss the panel."""

    def __init__(self, panel_width: int = 320, robot_index: int = 0):
        import pygame

        from pwrdrive.render import FONT_LOCK

        if not pygame.font.get_init():
            pygame.font.init()
        self._pygame = pygame
        self._w = panel_width
        self._label_h = 20
        self._header_h = 22
        # Pre-render the (static) label bars + panel header once, under the shared font
        # lock: the decoupled pipeline composes the panel on a worker thread, and keeping
        # font rendering out of the per-frame path sidesteps SDL_ttf thread-safety.
        font = pygame.font.SysFont("monospace", 14, bold=True)
        header_font = pygame.font.SysFont("monospace", 14, bold=True)
        self._label_bars: dict[str, pygame.Surface] = {}
        with FONT_LOCK:
            self._header = pygame.Surface((self._w, self._header_h))
            self._header.fill(_HEADER_BG)
            self._header.blit(
                header_font.render(
                    f"robot{robot_index} cameras - C to hide", True, _HEADER_FG
                ),
                (6, 3),
            )
            for i, cam in enumerate(CAMERA_ORDER):
                bar = pygame.Surface((self._w, self._label_h))
                bar.fill(_LABEL_BG)
                bar.blit(font.render(f"CAM {i} {_LABEL[cam]}", True, _LABEL_FG), (6, 2))
                self._label_bars[cam] = bar

    @property
    def width(self) -> int:
        return self._w

    def panel_height(self, feed_wh: tuple[int, int]) -> int:
        fw, fh = feed_wh
        scaled_h = round(self._w * fh / fw)
        return self._header_h + 4 * (scaled_h + self._label_h)

    def render(
        self, feeds: dict[str, np.ndarray], robot_index: int, height: int | None = None
    ) -> np.ndarray:
        """Compose the 4 feeds into a (H, panel_width, 3) uint8 RGB panel.

        ``feeds`` maps camera name -> (h, w, 3) RGB frame. ``height`` (optional) forces
        the total panel height (letterboxed) so it matches the top-down height exactly."""
        pg = self._pygame
        surf = self.render_surface(feeds, robot_index, height)
        out = pg.surfarray.array3d(surf)
        return np.transpose(out, (1, 0, 2))

    def render_surface(
        self, feeds: dict[str, np.ndarray], robot_index: int, height: int | None = None
    ):
        """Like :meth:`render` but returns the composed pygame ``Surface`` directly —
        the decoupled pipeline's hot path (the app blits it as-is, skipping the
        surface->array->surface round-trip)."""
        pg = self._pygame
        any_feed = next(iter(feeds.values()))
        fh, fw = any_feed.shape[:2]
        scaled_h = round(self._w * fh / fw)
        tile_h = scaled_h + self._label_h
        total_h = self._header_h + 4 * tile_h
        panel = pg.Surface((self._w, total_h))
        panel.fill(_BG)
        panel.blit(self._header, (0, 0))  # "robotN cameras - C to hide"

        for idx, cam in enumerate(CAMERA_ORDER):
            y = self._header_h + idx * tile_h
            panel.blit(self._label_bars[cam], (0, y))  # pre-rendered label bar
            # feed image scaled to panel width
            frame = feeds.get(cam)
            if frame is not None:
                surf = pg.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
                surf = pg.transform.smoothscale(surf, (self._w, scaled_h))
                panel.blit(surf, (0, y + self._label_h))

        if height is not None and height != total_h:
            # Letterbox/crop vertically (top-aligned, dark background) so the panel
            # lines up with the top-down view height.
            fitted = pg.Surface((self._w, height))
            fitted.fill(_BG)
            fitted.blit(panel, (0, 0))
            return fitted
        return panel
