"""HUD overlay composited onto the top-down frame (DESIGN §5, build step 3 deliverable 5).

Draws the match HUD over an RGB frame from the top-down renderer:

  * match clock (mm:ss remaining) + period/shift name.
  * per-alliance score (big) + fuel / tower / foul breakdown (small).
  * hub active/inactive/warning indicators (green / yellow / gray, mirroring
    MatchStatusCalculator's header colors -- robot_code.md §6).
  * per-robot hopper counts.
  * synthesized game-data value once latched.

This lives in ``render/`` (not ``core/``): the headless-purity contract (DESIGN §3.0) is on
``core/`` only. Compositing uses a pygame font surface blitted onto the numpy frame -- the
app already owns pygame; DESIGN §5 explicitly allows pygame font here. Rendering is
offscreen (no display needed): pygame font works without ``pygame.display.init``.

The HUD reads the fixed-width MATCH block of the sim `State` (STATE_SCHEMA_V3) plus the
per-robot hopper counts -- no coupling to the FSM internals.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from pwrdrive.jit_cache import nb

# AUTO ends 20 s into the match (match.AUTO_DURATION). Kept as a local literal so the HUD
# (a render-layer module) does not import core just for a countdown constant.
_AUTO_DURATION = 20.0

# Period code -> label (matches sim._PERIOD_CODE ordering).
_PERIOD_LABEL = {
    -1: "---",
    0: "AUTO",
    1: "TRANSITION",
    2: "SHIFT 1",
    3: "SHIFT 2",
    4: "SHIFT 3",
    5: "SHIFT 4",
    6: "ENDGAME",
}
_MATCH_STATE_LABEL = {0: "PRE-MATCH", 1: "AUTO", 2: "TELEOP", 3: "FINAL"}

# The teleop sub-period label shown under the clock during TELEOP. TRANSITION is a
# sub-period of TELEOP (it is not its own coarse state), so during it the clock line must
# read "TELEOP · TRANSITION" — never a bare "TRANSITION" that reads like a distinct period
# while the "TELEOP — GO!" banner is also flashing (first-run incoherence, fix item 11).
_TELEOP_SUBPERIOD_LABEL = {
    1: "TELEOP · TRANSITION",
    2: "TELEOP · SHIFT 1",
    3: "TELEOP · SHIFT 2",
    4: "TELEOP · SHIFT 3",
    5: "TELEOP · SHIFT 4",
    6: "TELEOP · ENDGAME",
}

# HubStatus code -> (label, RGB). green active/both, yellow warning, gray inactive.
_HUB_INDICATOR = {
    0: ("--", (90, 90, 90)),  # NONE
    1: ("BOTH", (60, 200, 80)),  # BOTH -> green
    2: ("ACTIVE", (60, 200, 80)),  # ACTIVE -> green
    3: ("WARNING", (235, 205, 55)),  # WARNING -> yellow
    4: ("INACTIVE", (130, 130, 130)),  # INACTIVE -> gray
}

# Alliance index (0 RED, 1 BLUE) -> display.
_ALLIANCE_LABEL = ("RED", "BLUE")
_ALLIANCE_COLOR = ((221, 40, 40), (60, 90, 235))

_WHITE = (240, 240, 240)
_DIM = (170, 170, 175)
_PANEL = (18, 20, 26)

# Banner accents (match the alliance/hub palette family).
_ACCENT_GO = (60, 200, 80)  # green — free-drive / TELEOP go
_ACCENT_LOCK = (235, 90, 70)  # red — control locked (AUTO)
_ACCENT_WARN = (235, 205, 55)  # yellow — match over / attention
_BANNER_BG = (10, 11, 15)
_FSD = (80, 220, 255)
_FSD_PANEL_H = 66
_TAG_DY = (20, -40, 42, -62)  # px from a goal to its label, the first that is free

# The keybinding/help overlay text (deliverable 3). One line each; the mechanism-legality
# lines spell out what the real game requires so a first-time driver isn't guessing.
_HELP_LINES: tuple[tuple[str, str], ...] = (
    ("W A S D", "drive (field-relative — direction is world-frame, not robot-frame)"),
    ("Q / E", "rotate CCW / CW"),
    ("SPACE", "intake (pull fuel into the flow-through path via the front mouth)"),
    ("X", "unclog (spit path fuel back out the mouth)"),
    ("", "shooting is AUTOMATIC: intaked fuel fires from YOUR alliance zone;"),
    ("", "no shoot button: a ball leaves as soon as the wheels and turret are ready"),
    ("M", "start / restart the match (free-drive until you press it)"),
    ("R", "full reset — reseed back to PRE-MATCH (re-arms M for a fresh match)"),
    ("C", "toggle the camera-feed side panel (needs meshes built)"),
    ("H / ?", "toggle this help overlay"),
    ("ESC", "quit"),
)
_HELP_FSD = ("T", "self-driving on / off; driving yourself also turns it off")
_HELP_FIRE = "fire while held, with the intake; let go: it shoots what is inside and stops"
_HELP_M_DISABLED = "start / restart the match (your robot is disabled until you press it)"
_HELP_HEADER = "PWRDRIVE — KEYS & RULES"
# AUTO-behavior footer, per match.strict_auto_lockout (DESIGN §4).
_HELP_FOOTER_STRICT = (
    "AUTO (first 20s): your robot runs its auton; you drive at TELEOP. H toggles this."
)
_HELP_FOOTER_SANDBOX = (
    "AUTO (first 20s): YOU keep driving (sandbox). match.strict_auto_lockout=true for FMS parity."
)


def help_lines(
    practice_drive: bool, fsd: bool = False, fire_key: str | None = None
) -> list[tuple[str, str]]:
    lines = [
        (key, _HELP_M_DISABLED if key == "M" and not practice_drive else desc)
        for key, desc in _HELP_LINES
    ]
    if fire_key:
        at = next(i for i, (key, _) in enumerate(lines) if not key)
        lines = [line for line in lines if line[0]]
        lines.insert(at, (fire_key, _HELP_FIRE))
    if fsd:
        lines.insert(next(i for i, (key, _) in enumerate(lines) if key == "M"), _HELP_FSD)
    return lines


def hub_schedule_line(game_data_latched: bool, period: int, game_data: int) -> str | None:
    """The synthesized-game-data HUD line, or None when it should not render.

    Latched at AUTO+3s, but only RELEVANT during TRANSITION..SHIFT4 (period codes 1..5):
    it used to render forever once latched, leaving a stale "BLUE HUB INACTIVE SHIFT 1"
    line under the hub pills through ENDGAME (first-real-session bug). Reworded as the
    full schedule so it is useful for the whole shift phase, not just SHIFT 1."""
    if not game_data_latched or not (1 <= period <= 5):
        return None
    return {
        0: "HUB SCHEDULE — RED off in SHIFTS 1+3 · BLUE off in 2+4",
        1: "HUB SCHEDULE — BLUE off in SHIFTS 1+3 · RED off in 2+4",
    }.get(game_data, "--")


@dataclass(frozen=True)
class HudOverlayState:
    """App-driven UX view-state layered over the match HUD (build UX pass).

    Everything here is owned by the app loop, not the sim: it's presentation state (a
    pulse phase for animated hints, a transient TELEOP flash, whether the help overlay is
    up, whether camera feeds are even available on this build). Kept as a small immutable
    bundle so the HUD signature stays stable and headless/replay can construct one
    directly for deterministic frame tests.
    """

    # 0..1 triangle-wave phase driving the PRE-MATCH / MATCH-OVER hint pulse.
    pulse: float = 0.0
    # True for the brief window right after AUTO->TELEOP: shows the "TELEOP — GO!" flash.
    teleop_flash: bool = False
    # Help / keybinding overlay visible (H toggles, or auto-shown on first launch).
    help_visible: bool = False
    # Whether camera feeds exist on this build (meshes present). Drives the corner hint
    # and the C-unavailable messaging.
    feeds_available: bool = True
    # Transient toasts (C-unavailable notice, mesh-fallback notice) — bottom-right, like
    # the hot-plug toasts. Merged with the controller toasts by the app.
    toasts: tuple[str, ...] = field(default_factory=tuple)
    # The primary (robot0) auton routine name, shown in the AUTO banner so the driver knows
    # their robot is *running* its autonomous routine (not frozen). None -> generic wording.
    auton_name: str | None = None
    # AUTO-period mode (DESIGN §4): strict FMS lockout (True, the parity behavior) vs the
    # sandbox default where a human keeps driving. `auto_human` marks robot0 as human-driven
    # through AUTO (drives the banner wording in sandbox mode).
    strict_auto: bool = True
    auto_human: bool = False
    # False: every robot is disabled until M starts the match (match.practice_drive).
    practice_drive: bool = True
    fire_key: str | None = None  # what the driver fires with; None: balls leave by themselves
    # --- shot feedback (never silent again; app-driven from the shooting event stream) ---
    # A one-line refusal/miss reason shown by the robot status area, or None.
    shot_msg: str | None = None
    # Muzzle flashes: ((world_x, world_y, age01), ...) — age 0 fresh .. 1 expiring.
    muzzle_flashes: tuple = ()
    # In-flight tracers: ((world_x, world_y, arc01), ...) — arc peaks mid-flight.
    tracers: tuple = ()
    # Hub arrival pulses: ((world_x, world_y, intensity01, alliance_idx), ...).
    hub_pulses: tuple = ()
    # Per-alliance [RED, BLUE] score-increment pulse (the score digits flash green).
    score_pulse: tuple = (False, False)
    # "YOU" markers: ((world_x, world_y, alliance_idx), ...) for the human-driven robot(s)
    # (keyboard/pad; in battleroom, the human-source robots). A small bright chevron is drawn
    # just above each so the driver can find their robot at a glance — nothing on the field
    # said which robot was theirs before (reviewer's "which robot is YOU" gap).
    you_markers: tuple = ()
    # Self-driving: the planned path as world points, the current goal and the one after it as
    # (x, y, label), one line of status and the items under it, our zone as (x0, x1, width,
    # alliance_idx), our hub as (x0, y0, x1, y1, on, text) and our robot. While it is off only the
    # stance is drawn, and without `--fsd` not even that.
    fsd_path: tuple = ()
    fsd_goals: tuple = ()
    fsd_status: str | None = None
    fsd_stance: str | None = None
    fsd_detail: tuple = ()
    fsd_zone: tuple = ()
    fsd_hub: tuple = ()
    fsd_robot: tuple = ()


_MASKS = (0xFF0000, 0xFF00, 0xFF, 0)  # of the window
_TEXTS_KEPT = 512


@nb.njit("void(u1[:, :, :], u4[:, ::1])", cache=True, nogil=True)
def _pack(rgb, out):
    for y in range(rgb.shape[0]):
        for x in range(rgb.shape[1]):
            r, g, b = np.uint32(rgb[y, x, 0]), np.uint32(rgb[y, x, 1]), np.uint32(rgb[y, x, 2])
            out[y, x] = (r << np.uint32(16)) | (g << np.uint32(8)) | b


class HudRenderer:
    """Composites the match HUD onto a top-down RGB frame using pygame fonts (offscreen).

    One instance per app session. `render(frame, state, alliance_names)` returns a new RGB
    array with the HUD drawn on top.
    """

    def __init__(
        self,
        field_length: float = 16.541,
        field_width: float = 8.069,
        margin: float = 0.5,
        *,
        world_marks: bool = True,
    ) -> None:
        """``field_length``/``field_width``/``margin`` describe the top-down camera's
        framing (mirroring the MJCF ortho fovy math in core.model.build_mjcf) so the HUD
        can map world coordinates to frame pixels for the shot-feedback marks. The
        defaults are the 2026 REBUILT field with the default render margin.

        ``world_marks=False`` drops the field-space marks (muzzle flashes, tracers, hub
        pulses, YOU chevrons) and keeps the panels/banners — for the driver-station view,
        whose perspective frame that ortho mapping does not describe."""
        import pygame

        if not pygame.font.get_init():
            pygame.font.init()
        self._pygame = pygame
        self._field_len = field_length
        self._field_wid = field_width
        self._margin = margin
        self._world_marks = world_marks
        self._texts: dict[tuple, object] = {}
        self._font_big = pygame.font.SysFont("monospace", 48, bold=True)
        self._font_med = pygame.font.SysFont("monospace", 26, bold=True)
        self._font_small = pygame.font.SysFont("monospace", 18)
        self._font_tiny = pygame.font.SysFont("monospace", 15)

    def _text(self, font, text: str, color):
        from pwrdrive.render import FONT_LOCK

        key = font, text, tuple(color)
        if key not in self._texts:
            if len(self._texts) >= _TEXTS_KEPT:
                self._texts.clear()
            with FONT_LOCK:  # SDL_ttf thread safety: HUD renders on a pipeline worker thread
                self._texts[key] = font.render(text, True, color)
        return self._texts[key]

    def _surface(self, frame: np.ndarray):
        """What `surfarray.make_surface` gives, without holding Python's lock over the pixels."""
        h, w = frame.shape[:2]
        surf = self._pygame.Surface((w, h), 0, 32, _MASKS)
        pixels = np.frombuffer(surf.get_buffer(), np.uint32).reshape(h, -1)
        _pack(frame, pixels)
        return surf

    def _world_to_px(self, w: int, h: int, x: float, y: float) -> tuple[int, int]:
        """World (x, y) -> frame pixel for the top-down ortho camera (core.model fovy
        math: the camera shows ``2*max(half_wid, half_len/aspect)`` metres vertically,
        centered on the field center, +x right / +y up)."""
        half_len = self._field_len / 2.0 + self._margin
        half_wid = self._field_wid / 2.0 + self._margin
        half_h = max(half_wid, half_len / (w / h))
        ppm = h / (2.0 * half_h)
        px = int(round(w / 2.0 + (x - self._field_len / 2.0) * ppm))
        py = int(round(h / 2.0 - (y - self._field_wid / 2.0) * ppm))
        return px, py

    # -- helpers -----------------------------------------------------------------------

    @staticmethod
    def _fmt_clock(seconds: float) -> str:
        s = max(int(round(seconds)), 0)
        return f"{s // 60}:{s % 60:02d}"

    def _blit_text(self, surf, text, font, color, pos, *, right=False, center=False):
        img = self._text(font, text, color)
        rect = img.get_rect()
        if right:
            rect.topright = pos
        elif center:
            rect.midtop = pos
        else:
            rect.topleft = pos
        surf.blit(img, rect)
        return rect

    def _panel(self, surf, rect, alpha=190):
        pg = self._pygame
        overlay = pg.Surface((rect[2], rect[3]), pg.SRCALPHA)
        overlay.fill((*_PANEL, alpha))
        surf.blit(overlay, (rect[0], rect[1]))

    # -- text fitting (no HUD text may clip mid-word; fix items 3 + 5) ------------------

    @staticmethod
    def _text_w(font, text: str) -> int:
        """Pixel width the font would render ``text`` at (SDL_ttf ``size`` is metrics-only,
        no glyph render, so it needs no FONT_LOCK)."""
        return font.size(text)[0]

    def _fit_font(self, text: str, fonts, max_w: int):
        """The first (largest) font in ``fonts`` whose rendered ``text`` fits ``max_w`` px,
        or the smallest as a last resort. ``fonts`` is largest-first. Lets a headline
        shrink a step rather than clip at the field edge."""
        for fnt in fonts:
            if self._text_w(fnt, text) <= max_w:
                return fnt
        return fonts[-1]

    def _wrap(self, text: str, font, max_w: int) -> list[str]:
        """Greedy word-wrap ``text`` to lines no wider than ``max_w`` px for ``font``.
        Never splits a word mid-glyph (fix items 3 + 5: wrap or shrink, never clip). A
        single word wider than ``max_w`` is emitted whole (the caller shrinks the font)."""
        words = text.split(" ")
        lines: list[str] = []
        cur = ""
        for word in words:
            trial = word if not cur else f"{cur} {word}"
            if self._text_w(font, trial) <= max_w or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = word
        if cur:
            lines.append(cur)
        return lines

    # -- main entry --------------------------------------------------------------------

    def render(
        self,
        frame: np.ndarray,
        state,
        alliance_names: list[str],
        source_labels: list[str] | None = None,
        toasts: list[str] | None = None,
        overlay: HudOverlayState | None = None,
    ) -> np.ndarray:
        """Return a copy of `frame` (H, W, 3 uint8) with the match HUD composited on top.

        `source_labels` (optional, len N): per-robot control-source + connection status
        (e.g. "pad0:xbox", "idle (pad0 absent)", "scripted", "keyboard") shown next to the
        hopper counts. `toasts` (optional): transient hot-plug announcements drawn bottom-
        right (controller connect/disconnect). `overlay` (optional): app-driven UX view-
        state (match-phase banners, help overlay, feed availability) — see
        :class:`HudOverlayState`."""
        pg = self._pygame
        surf = self.render_surface(frame, state, alliance_names, source_labels, toasts, overlay)
        out = pg.surfarray.array3d(surf)
        return np.transpose(out, (1, 0, 2))

    def render_surface(
        self,
        frame: np.ndarray,
        state,
        alliance_names: list[str],
        source_labels: list[str] | None = None,
        toasts: list[str] | None = None,
        overlay: HudOverlayState | None = None,
    ):
        """Like :meth:`render` but returns the composited pygame ``Surface`` directly.

        This is the hot path for the decoupled pipeline (render/pipeline.py): the app
        blits the surface as-is, skipping the surface->array->surface round-trip (two
        full-frame copies of a 1600x900 frame, several ms of GIL-holding CPU per frame)."""
        h, w = frame.shape[:2]
        surf = self._surface(frame)

        m = state.match
        ov = overlay or HudOverlayState()

        # --- world-space shot feedback marks (under the HUD panels) --------------------
        # Muzzle flashes / tracers / hub pulses in field coordinates, mapped through the
        # same ortho framing the top-down camera uses. Drawn first so panels sit on top.
        if self._world_marks:
            self._fsd_marks(surf, w, h, ov)
            self._shot_marks(surf, w, h, ov)
            # "YOU" chevron over each human-driven robot (find-your-robot marker). Under the
            # panels (like the shot marks) but over the field, so it sits with the robot.
            self._you_markers(surf, w, h, ov)

        # --- top center: clock + period ------------------------------------------------
        self._panel(surf, (w // 2 - 170, 8, 340, 96))
        clock = self._fmt_clock(m.clock)
        self._blit_text(surf, clock, self._font_big, _WHITE, (w // 2, 12), center=True)
        state_label = _MATCH_STATE_LABEL.get(m.match_state, "?")
        if m.match_state == 1:  # AUTO — the fine period IS "AUTO".
            sub = _PERIOD_LABEL.get(m.period, "?")
        elif m.match_state == 2:  # TELEOP — TRANSITION/SHIFT/ENDGAME are sub-periods of it.
            sub = _TELEOP_SUBPERIOD_LABEL.get(int(m.period), "TELEOP")
        else:
            sub = state_label
        self._blit_text(surf, sub, self._font_med, _DIM, (w // 2, 64), center=True)

        # --- per-alliance score panels, matching the FIELD orientation -----------------
        # The top-down view has +x to the right: BLUE's end (x=0) is the LEFT edge, RED's
        # the right. The panels sit on the matching sides (the first real session had them
        # swapped, which read as "my robot starts on the wrong side").
        self._score_panel(surf, 8, 8, 1, m, w, pulse=bool(ov.score_pulse[1]))  # BLUE
        self._score_panel(surf, w - 268, 8, 0, m, w, pulse=bool(ov.score_pulse[0]))  # RED

        # --- hub indicators (under the clock; BLUE left, RED right — field order) ------
        self._hub_indicators(surf, w // 2, 112, m)

        # --- hub schedule (game data): only meaningful through the SHIFTS --------------
        gd = hub_schedule_line(bool(m.game_data_latched), int(m.period), int(m.game_data))
        if gd is not None:
            self._blit_text(surf, gd, self._font_tiny, _DIM, (w // 2, 150), center=True)

        # --- per-robot hopper counts + control source (bottom-left) --------------------
        self._hopper_panel(surf, 8, h - 12, state, alliance_names, source_labels)

        # --- shot refusal/miss reason (above the hopper panel; never a silent no-op) ---
        if ov.shot_msg:
            over = 0  # in a narrow window the self-driving panels are above the robots panel
            if ov.fsd_status and w - (616 if source_labels else 476) < 560:
                over = _FSD_PANEL_H + 40
            self._shot_msg_panel(surf, 8, h - over, w, state, ov.shot_msg)

        # --- match-phase communication banners (UX pass, deliverable 1) ----------------
        # These are the load-bearing first-run fix: the driver must know what AUTO is
        # doing (lockout countdown or sandbox driving) and WHEN control returns. Keyed off
        # the sim's own match block, so live/replay/headless all agree.
        self._phase_banner(surf, w, h, m, ov)

        if ov.fsd_robot and self._world_marks:
            self._fsd_robot(surf, w, h, ov.fsd_robot)
        beside = 616 if source_labels else 476
        stance_x, stance_y = beside, h - 40
        if ov.fsd_status:
            if w - beside >= 560:
                bottom, room = h - 8, w - 8 - beside
            else:  # above the robots panel
                beside, bottom, room = 8, h - 40 - 18 * len(state.robot_hopper), w - 16
            self._fsd_panel(surf, beside, bottom, room, ov)
            stance_x, stance_y = beside, bottom - _FSD_PANEL_H - 34
        if ov.fsd_stance:
            width = self._text_w(self._font_tiny, ov.fsd_stance) + 24
            self._panel(surf, (stance_x, stance_y, width, 28))
            at = stance_x + 12, stance_y + 6
            self._blit_text(surf, ov.fsd_stance, self._font_tiny, _DIM, at)

        # --- persistent "H = help" corner hint -----------------------------------------
        self._blit_text(
            surf, "H = help", self._font_tiny, _DIM, (w - 10, 8), right=True
        )

        # --- transient toasts (bottom-right): hot-plug + UX notices --------------------
        all_toasts = list(toasts or []) + list(ov.toasts)
        if all_toasts and ov.fsd_status and w - beside >= 560:
            self._toast_panel(surf, w - 8, h - 20 - _FSD_PANEL_H, all_toasts)
            all_toasts = []
        if all_toasts:
            self._toast_panel(surf, w - 8, h - 12, all_toasts)

        # --- help / keybinding overlay (drawn last: on top of everything) --------------
        if ov.help_visible:
            self._help_overlay(surf, w, h, ov)

        return surf

    def _fsd_marks(self, surf, w, h, ov: HudOverlayState) -> None:
        pg = self._pygame
        if ov.fsd_zone:
            x0, x1, width, idx = ov.fsd_zone
            (left, top), (right, bottom) = (
                self._world_to_px(w, h, x0, width), self._world_to_px(w, h, x1, 0.0)
            )  # fmt: skip
            tint = pg.Surface((right - left, bottom - top), pg.SRCALPHA)
            tint.fill((*_ALLIANCE_COLOR[idx], 45))
            surf.blit(tint, (left, top))
            edge = right if x0 == 0.0 else left
            pg.draw.line(surf, _WHITE, (edge, top), (edge, bottom), 3)
            self._tag(surf, "OUR ZONE", _WHITE, ((left + right) // 2, top + 60))
        if ov.fsd_hub:
            x0, y0, x1, y1, on, text = ov.fsd_hub
            a, b = self._world_to_px(w, h, x0, y1), self._world_to_px(w, h, x1, y0)
            color = _ACCENT_GO if on else _DIM
            pg.draw.rect(surf, color, (a[0] - 4, a[1] - 4, b[0] - a[0] + 8, b[1] - a[1] + 8), 6)
            mid, y = (a[0] + b[0]) // 2, (a[1] + b[1]) // 2
            self._tag(surf, "OUR HUB", _WHITE, (mid, y - 22))
            self._tag(surf, text, color, (mid, y + 2))
        if len(ov.fsd_path) > 1:
            px = [self._world_to_px(w, h, float(x), float(y)) for x, y in ov.fsd_path]
            pg.draw.lines(surf, (10, 30, 40), False, px, 9)
            pg.draw.lines(surf, _FSD, False, px, 5)
        goals = [(self._world_to_px(w, h, float(x), float(y)), label, _DIM if k else _FSD)
                 for k, (x, y, label) in enumerate(ov.fsd_goals)]  # fmt: skip
        for at, _, color in goals:
            pg.draw.circle(surf, (10, 30, 40), at, 17, 7)
            pg.draw.circle(surf, color, at, 15, 3)
        taken = []
        for at, label, color in goals:
            spots = [self._tag_rect(surf, label, (at[0], at[1] + dy)) for dy in _TAG_DY]
            rect = next((r for r in spots if r.collidelist(taken) < 0), spots[0])
            taken.append(rect)
            self._tag(surf, label, color, (at[0], rect.y))

    def _fsd_robot(self, surf, w, h, xy) -> None:
        """Rings our robot, over the panels: they cover the trenches."""
        pg = self._pygame
        at = self._world_to_px(w, h, *xy)
        r = self._world_to_px(w, h, xy[0] + 0.75, 0.0)[0] - at[0]
        pg.draw.circle(surf, (10, 30, 40), at, r + 2, 7)
        pg.draw.circle(surf, _FSD, at, r, 3)
        self._tag(surf, "OUR ROBOT", _FSD, (at[0], at[1] - r - 24))

    def _tag(self, surf, text: str, color, at: tuple[int, int]) -> None:
        """Small text on its own backing, centred on `at`, for labels over the field."""
        rect = self._tag_rect(surf, text, at)
        self._panel(surf, tuple(rect), 210)
        self._blit_text(surf, text, self._font_tiny, color, (rect.x + 5, rect.y + 1))

    def _tag_rect(self, surf, text: str, at: tuple[int, int]):
        width = self._text_w(self._font_tiny, text) + 10
        x = min(max(at[0] - width // 2, 0), surf.get_width() - width)
        return self._pygame.Rect(x, at[1], width, 20)

    def _fsd_panel(self, surf, x: int, bottom: int, room: int, ov: HudOverlayState) -> None:
        """What self-driving does and why."""
        y = bottom - _FSD_PANEL_H
        self._panel(surf, (x, y, room, _FSD_PANEL_H), 225)
        self._pygame.draw.rect(surf, _FSD, (x, y, 5, _FSD_PANEL_H))
        fonts = (self._font_med, self._font_small, self._font_tiny)
        font = self._fit_font(ov.fsd_status, fonts, room - 28)
        self._blit_text(surf, ov.fsd_status, font, _FSD, (x + 16, y + 6))
        said = ["SELF-DRIVING", *ov.fsd_detail]
        while len(said) > 1 and self._text_w(fonts[-1], "   ".join(said)) > room - 28:
            said.pop()
        line = "   ".join(said)
        font = self._fit_font(line, fonts[1:], room - 28)
        self._blit_text(surf, line, font, _WHITE, (x + 16, y + 40))

    # -- shot feedback (world marks + reason line) ---------------------------------------

    def _shot_marks(self, surf, w, h, ov: HudOverlayState) -> None:
        """Muzzle flashes, in-flight tracers and hub arrival pulses (world -> px)."""
        pg = self._pygame
        for x, y, age in ov.muzzle_flashes:
            px, py = self._world_to_px(w, h, float(x), float(y))
            r = max(4, int(14 * (1.0 - float(age))))
            pg.draw.circle(surf, (255, 245, 190), (px, py), r, 3)
            pg.draw.circle(surf, (255, 255, 255), (px, py), max(2, r // 3))
        for x, y, arc in ov.tracers:
            px, py = self._world_to_px(w, h, float(x), float(y))
            # The tracer "lifts" mid-flight: raise the dot and grow it a touch so the
            # lob up to the 1.83 m opening reads even in a 2D plan view.
            lift = int(10 * float(arc))
            pg.draw.circle(surf, (60, 60, 60), (px, py), 3)  # ground shadow
            pg.draw.circle(surf, (255, 230, 90), (px, py - lift), 4 + int(3 * float(arc)))
        for x, y, intensity, idx in ov.hub_pulses:
            px, py = self._world_to_px(w, h, float(x), float(y))
            base = _ALLIANCE_COLOR[int(idx)]
            k = float(intensity)
            color = tuple(int(c * k + 255 * (1 - k)) for c in base)
            # Expanding ring: big + faint as it ages (intensity 1 -> fresh, small, loud).
            r = int(28 + 30 * (1.0 - k))
            pg.draw.circle(surf, color, (px, py), r, 4)

    # The refusal/miss line is docked bottom-left and must stay inside the top-down surface
    # (it used to size its panel to the raw text width and run off the right edge / under the
    # feeds panel — item 5). Cap its content to a share of the field width and WRAP, never
    # clip mid-word.
    _SHOT_MSG_MAX_W = 620

    def _you_markers(self, surf, w, h, ov: HudOverlayState) -> None:
        """Draw a small bright chevron + "YOU" tag just above each human-driven robot so the
        driver can find their robot at a glance (nothing on the field said which was theirs).
        Keyed to the human-source robots (in battleroom, the pad/keyboard robots)."""
        pg = self._pygame
        for x, y, idx in ov.you_markers:
            px, py = self._world_to_px(w, h, float(x), float(y))
            # A downward chevron pointing at the robot, a few px above it. White core with a
            # thin alliance-tinted outline so it reads on any carpet without hiding the robot.
            tip = (px, py - 20)
            left = (px - 10, py - 32)
            right = (px + 10, py - 32)
            alliance = _ALLIANCE_COLOR[int(idx)] if 0 <= int(idx) < len(_ALLIANCE_COLOR) else _WHITE
            pg.draw.polygon(surf, alliance, [left, right, tip])
            pg.draw.polygon(surf, (255, 255, 255), [left, right, tip], 2)
            self._blit_text(surf, "YOU", self._font_tiny, (255, 255, 255), (px, py - 50),
                            center=True)

    def _shot_msg_panel(self, surf, x, y, w, state, msg: str) -> None:
        """Shot refusal/miss reason, docked just above the hopper panel so it lands where the
        driver is already looking (robot status area). Wraps to fit inside the field surface
        (bounded width) rather than clipping at the right edge (item 5)."""
        pg = self._pygame
        # Content width: bounded, and never past the right edge of the top-down surface.
        content_w = min(self._SHOT_MSG_MAX_W, max(w - x - 16, 200))
        text_w = content_w - 24
        lines = self._wrap(msg, self._font_small, text_w)
        line_h = self._font_small.get_height() + 2
        panel_h = 8 + line_h * len(lines)
        rows = len(state.robot_hopper)
        panel_y = y - 12 - 24 - 18 * rows - 6 - panel_h  # directly above the hopper panel
        # Size the panel to the WIDEST wrapped line (+ gutter), clamped to content_w.
        widest = max(self._text_w(self._font_small, ln) for ln in lines)
        pw = min(max(widest + 24, 360), content_w)
        self._panel(surf, (x, panel_y, pw, panel_h))
        pg.draw.rect(surf, _ACCENT_LOCK, (x, panel_y, 4, panel_h))
        ty = panel_y + 4
        for ln in lines:
            self._blit_text(surf, ln, self._font_small, (255, 170, 150), (x + 12, ty))
            ty += line_h

    # -- match-phase banners + help overlay (UX pass) ----------------------------------

    # Banner side margin: text must land inside the field surface with a gutter, never at
    # the very edge. Each line's font shrinks a step if it would otherwise clip (item 5).
    _BANNER_MARGIN = 24

    # Phase-banner bar opacity. Kept "dim-under" (not fully opaque) so a robot sitting at the
    # banner's latitude — e.g. the idle robots at the far ROBOT STARTING LINE at spawn — stays
    # visible through the bar rather than being hidden by it (fix items 9/10: banners must
    # never obscure a robot at spawn). Bold text + the bright accent underline keep it legible.
    _BANNER_ALPHA = 170

    def _banner(self, surf, w, y, lines, accent, *, height=None):
        """A centered full-width banner: an accent rule, a big line, and optional sub-
        lines. `lines` is [(text, font, color), ...]; the first is the headline. Each line
        is shrunk one font step if needed so it fits the field width with a gutter — HUD
        text must ellipsize/shrink INSIDE the surface, never clip at the edge (item 5)."""
        pg = self._pygame
        max_w = w - 2 * self._BANNER_MARGIN
        # Pick a fitting font per line first (so the bar height matches the real glyphs).
        fitted: list[tuple[str, object, tuple]] = []
        heights: list[int] = []
        for text, fnt, color in lines:
            use = self._fit_font(text, self._banner_fonts_from(fnt), max_w)
            fitted.append((text, use, color))
            heights.append(use.get_height())
        bh = height if height is not None else (8 + sum(heights) + 2 * len(heights) + 4)
        # Semi-opaque dark bar spanning the width, with a bright accent underline. The bar is
        # dim-under (see _BANNER_ALPHA) so a spawn-latitude robot shows through it.
        overlay = pg.Surface((w, bh), pg.SRCALPHA)
        overlay.fill((*_BANNER_BG, self._BANNER_ALPHA))
        surf.blit(overlay, (0, y))
        pg.draw.rect(surf, accent, (0, y + bh - 4, w, 4))
        cy = y + 8
        for text, fnt, color in fitted:
            r = self._blit_text(surf, text, fnt, color, (w // 2, cy), center=True)
            cy += r.height + 2

    def _banner_fonts_from(self, fnt):
        """A largest-first font ladder starting at ``fnt`` for :meth:`_fit_font`, so a
        headline can shrink a step (or two) rather than clip at the field edge."""
        ladder = [self._font_big, self._font_med, self._font_small, self._font_tiny]
        if fnt in ladder:
            return ladder[ladder.index(fnt):]
        return [fnt, self._font_small, self._font_tiny]

    def _phase_banner(self, surf, w, h, m, ov: HudOverlayState) -> None:
        """Draw the match-phase banner for the current state (top-center strip under the
        clock). PRE-MATCH prompt, AUTO lockout + countdown, TELEOP go-flash, MATCH OVER.

        The banner sits below the clock/score row (which occupies the top ~160 px), so it
        never covers the score."""
        state_code = int(m.match_state)
        y = 168
        pulse = ov.pulse

        if state_code == 0:  # PRE-MATCH
            # Pulsing prompt: brightness eased by the app-driven triangle-wave phase.
            g = int(150 + 90 * pulse)
            headline, until_then, accent = (
                ("PRESS  M  TO START MATCH", "free drive until then", _ACCENT_GO)
                if ov.practice_drive
                else (
                    "ROBOT DISABLED  ·  PRESS  M  TO START MATCH",
                    "it cannot move until then",
                    _ACCENT_LOCK,
                )
            )
            self._banner(
                surf,
                w,
                y,
                [
                    (headline, self._font_med, (g, g, 90)),
                    (f"{until_then}  ·  H for help  ·  R resets", self._font_small, _DIM),
                ],
                accent,
            )
        elif state_code == 1:  # AUTO — lockout (FMS parity) or sandbox driving (DESIGN §4)
            remaining = max(_AUTO_DURATION - float(m.elapsed), 0.0)
            countdown = self._fmt_clock(math.ceil(remaining))
            if not ov.strict_auto and ov.auto_human:
                # Sandbox mode: the human keeps driving through AUTO.
                self._banner(
                    surf,
                    w,
                    y,
                    [
                        ("AUTO  —  YOU DRIVE (sandbox)", self._font_med, _ACCENT_GO),
                        (
                            f"strict FMS lockout off · TELEOP at {countdown}",
                            self._font_small,
                            _WHITE,
                        ),
                    ],
                    _ACCENT_GO,
                )
            else:
                routine = f" ({ov.auton_name})" if ov.auton_name else ""
                self._banner(
                    surf,
                    w,
                    y,
                    [
                        (f"AUTO  —  AUTONOMOUS RUNNING{routine}", self._font_med, _ACCENT_LOCK),
                        (f"driver control at {countdown}", self._font_small, _WHITE),
                    ],
                    _ACCENT_LOCK,
                )
        elif state_code == 2 and ov.teleop_flash:  # TELEOP just began — GO flash
            self._banner(
                surf,
                w,
                y,
                [("TELEOP  —  GO!", self._font_med, _ACCENT_GO)],
                _ACCENT_GO,
                height=54,
            )
        elif state_code == 3:  # POST-MATCH
            g = int(150 + 90 * pulse)
            self._banner(
                surf,
                w,
                y,
                [
                    ("MATCH OVER", self._font_med, (g, g, 90)),
                    ("press  M  to restart  ·  R for a fresh reset", self._font_small, _DIM),
                ],
                _ACCENT_WARN,
            )

    def _help_overlay(self, surf, w, h, ov: HudOverlayState | None = None) -> None:
        """Full-screen dimmed keybinding/help overlay (deliverable 3). Drawn LAST — on top
        of every HUD element — and (item 3) the app suppresses the feeds panel while it is
        up so nothing occludes it. H (or ?) toggles it; it auto-shows for the first few
        seconds of a run. Every description WRAPS to the panel's text column so no line is
        clipped mid-word at the field edge (item 3). The AUTO footer reflects
        match.strict_auto_lockout (DESIGN §4)."""
        pg = self._pygame
        dim = pg.Surface((w, h), pg.SRCALPHA)
        dim.fill((6, 7, 10, 225))
        surf.blit(dim, (0, 0))

        # Panel sized to the field surface with a gutter (never wider than the window).
        pad_x = 24
        panel_w = min(w - 80, 900)
        x = (w - panel_w) // 2
        key_x = x + pad_x
        desc_x = x + min(190, panel_w // 3)  # key column, then the wrapped description column.
        desc_w = x + panel_w - pad_x - desc_x  # available width for wrapped description text.

        # Pre-wrap every description to the description column so we can size the panel to the
        # real (wrapped) height — the overlay grows to fit rather than clipping.
        strict = ov.strict_auto if ov is not None else True
        footer = _HELP_FOOTER_STRICT if strict else _HELP_FOOTER_SANDBOX
        wrapped: list[tuple[str, list[str]]] = [
            (key, self._wrap(desc, self._font_tiny, desc_w) or [""])
            for key, desc in help_lines(
                ov is None or ov.practice_drive,
                ov is not None and ov.fsd_stance is not None,
                None if ov is None else ov.fire_key,
            )
        ]
        line_h = self._font_tiny.get_height() + 2
        row_gap = 8
        header_h = 46
        body_h = sum(max(line_h * len(dl), self._font_small.get_height()) + row_gap
                     for _, dl in wrapped)
        footer_lines = self._wrap(footer, self._font_tiny, panel_w - 2 * pad_x)
        footer_h = line_h * len(footer_lines) + 16
        panel_h = header_h + body_h + footer_h + 16
        y = max((h - panel_h) // 2, 8)

        self._panel(surf, (x, y, panel_w, panel_h), alpha=235)
        pg.draw.rect(surf, _ACCENT_GO, (x, y, panel_w, 3))

        self._blit_text(surf, _HELP_HEADER, self._font_med, _WHITE, (x + pad_x, y + 14))
        ry = y + header_h
        for key, desc_lines in wrapped:
            self._blit_text(surf, key, self._font_small, _ACCENT_GO, (key_x, ry))
            dy = ry
            for dl in desc_lines:
                self._blit_text(surf, dl, self._font_tiny, _WHITE, (desc_x, dy + 2))
                dy += line_h
            ry += max(line_h * len(desc_lines), self._font_small.get_height()) + row_gap
        fy = ry + 4
        for fl in footer_lines:
            self._blit_text(surf, fl, self._font_tiny, _ACCENT_WARN, (x + pad_x, fy))
            fy += line_h

    def _score_panel(self, surf, x, y, idx, m, w, *, pulse: bool = False):
        self._panel(surf, (x, y, 260, 118))
        color = _ALLIANCE_COLOR[idx]
        self._blit_text(surf, _ALLIANCE_LABEL[idx], self._font_small, color, (x + 12, y + 8))
        # Score digits flash green for a beat when this alliance just scored (shot
        # feedback deliverable: a scoring arrival must be visibly acknowledged).
        score_color = _ACCENT_GO if pulse else _WHITE
        self._blit_text(
            surf, str(int(m.match_points[idx])), self._font_big, score_color, (x + 12, y + 26)
        )
        # Breakdown (small).
        fuel = int(m.auto_fuel[idx] + m.teleop_fuel[idx])
        breakdown = f"FUEL {fuel} (A{int(m.auto_fuel[idx])}/T{int(m.teleop_fuel[idx])})"
        self._blit_text(surf, breakdown, self._font_tiny, _DIM, (x + 12, y + 82))
        tower, foul, rp = int(m.tower_points[idx]), int(m.foul_points[idx]), int(m.rp_total[idx])
        # `rp_total` (core/scoring.py) is the PROJECTED ranking-point total if the match ended
        # now: the win/tie RP (3/1) plus any bonus RP already clinched. At match start it is a
        # 0-0 tie, so BOTH alliances show 1 — which read to the first-run driver as an
        # unexplained "RP 1 / RP 1". Labeling it "RP(proj)" makes it honest: this is a live
        # projection, not points banked (fix item 12; final total lands at FINAL).
        line2 = f"TOWER {tower}  FOUL {foul}  RP(proj) {rp}"
        self._blit_text(surf, line2, self._font_tiny, _DIM, (x + 12, y + 98))

    def _hub_indicators(self, surf, cx, y, m):
        # Field order: BLUE hub is at low x (left of the view), RED at high x (right).
        pg = self._pygame
        for pos, idx in enumerate((1, 0)):
            label, rgb = _HUB_INDICATOR.get(int(m.hub_status[idx]), ("--", (90, 90, 90)))
            bx = cx - 165 + pos * 185
            pg.draw.circle(surf, rgb, (bx + 10, y + 10), 8)
            txt = f"{_ALLIANCE_LABEL[idx]} HUB {label}"
            self._blit_text(surf, txt, self._font_tiny, _WHITE, (bx + 24, y + 2))

    def _hopper_panel(self, surf, x, y, state, alliance_names, source_labels=None):
        pg = self._pygame
        n = len(state.robot_hopper)
        rows = n
        # Wider panel when source labels are shown (per-robot control source + status).
        width = 600 if source_labels else 460
        self._panel(surf, (x, y - 20 - 18 * rows, width, 24 + 18 * rows))
        header = "ROBOTS (path / source)" if source_labels else "PATH"
        self._blit_text(surf, header, self._font_tiny, _DIM, (x + 10, y - 16 - 18 * rows))
        # V4 mechanism state: per-robot intake-deployed flag (wrist down). Defensive getattr
        # so pre-V4 replay states and test fakes without the field still render.
        intake_down = getattr(state, "robot_intake_down", None)
        intake_damage = getattr(state, "robot_intake_damage", None)
        intake_dead = getattr(state, "robot_intake_destroyed", None)
        # V6 shooter state. Same defensive getattr: pre-V6 replays and test fakes render
        # without it.
        rpm = getattr(state, "robot_flywheel_rpm", None)
        spun_up = getattr(state, "robot_spun_up", None)
        path_jam = getattr(state, "robot_path_jammed", None)  # V7
        for i in range(n):
            aname = alliance_names[i] if i < len(alliance_names) else "?"
            color = _ALLIANCE_COLOR[0] if aname == "red" else _ALLIANCE_COLOR[1]
            cnt = int(state.robot_hopper[i])
            txt = f"R{i} [{aname[:1].upper()}]  {cnt}"
            row_y = y - 2 - 18 * (rows - i)
            self._blit_text(surf, txt, self._font_small, color, (x + 10, row_y))
            if source_labels and i < len(source_labels):
                self._blit_text(
                    surf, source_labels[i], self._font_tiny, _DIM, (x + 120, row_y + 2)
                )
            # Flow-through path occupancy dots (mechanism rebuild): one filled dot per ball
            # riding the robot's path — the at-a-glance "how loaded am I" the number alone
            # doesn't give at speed. Capped at 8 dots (the preload/manual cap).
            # Jammed balls sit at the front of the path and block everything behind them, so
            # the leading dots go warn-coloured: a jam only clears by intaking another ball
            # into it or hitting Unclog, and the driver has to be told which.
            jam = int(path_jam[i]) if path_jam is not None and i < len(path_jam) else 0
            dot_x = x + (300 if source_labels else 160)
            cy = row_y + 8
            for k in range(min(cnt, 8)):
                pg.draw.circle(
                    surf, _ACCENT_WARN if k < jam else color, (dot_x + k * 11, cy), 4
                )
            # Intake-deployed indicator: a green down-wedge while the wrist is down, so the
            # driver sees the intake state without looking at the robot mesh.
            dead = intake_dead is not None and i < len(intake_dead) and bool(intake_dead[i])
            if intake_down is not None and i < len(intake_down) and bool(intake_down[i]):
                tx = dot_x - 16
                pg.draw.polygon(
                    surf,
                    _ACCENT_WARN if dead else _ACCENT_GO,
                    [(tx - 5, cy - 4), (tx + 5, cy - 4), (tx, cy + 4)],
                )
            # Accumulated intake damage: silent while the intake is intact, so the driver
            # only ever sees it when something has actually cost them.
            if intake_damage is not None and i < len(intake_damage) and intake_damage[i] > 0.0:
                label = "INTAKE X" if dead else f"INTAKE {float(intake_damage[i]):.2f}"
                self._blit_text(
                    surf, label, self._font_tiny, _ACCENT_WARN, (dot_x + 172, row_y + 2)
                )
            # Flywheel readout: mean wheel RPM, green once BOTH wheels are inside the
            # spun-up band. This is the gate that decides whether the next ball feeds.
            if rpm is not None and i < len(rpm):
                ready = spun_up is not None and i < len(spun_up) and bool(spun_up[i])
                self._blit_text(
                    surf,
                    f"{float(np.mean(rpm[i])):.0f} rpm",
                    self._font_tiny,
                    _ACCENT_GO if ready else _DIM,
                    (dot_x + 96, row_y + 2),
                )

    def _toast_panel(self, surf, x, y, toasts):
        """Transient hot-plug + UX announcements, newest at the bottom (bottom-right
        anchor). Panel is sized to the widest line so longer UX notices (the mesh/feeds
        remedy) don't spill past the panel edge."""
        shown = [msg[:64] for msg in toasts[-4:]]
        rows = len(shown)
        # ~8.4 px per tiny monospace glyph; pad both sides. Clamp so it never runs off the
        # left edge on a narrow window.
        pw = min(max((max(len(s) for s in shown)) * 9 + 24, 360), x - 8)
        self._panel(surf, (x - pw, y - 20 - 16 * rows, pw, 22 + 16 * rows))
        for k, msg in enumerate(shown):
            self._blit_text(
                surf, msg, self._font_tiny, _WHITE, (x - pw + 10, y - 14 - 16 * (rows - k))
            )
