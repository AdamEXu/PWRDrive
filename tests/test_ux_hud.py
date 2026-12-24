"""HUD match-phase communication + help overlay (first-run UX pass).

These are the load-bearing fix for "when I start match the controls no longer work":
the HUD must SAY, unmissably, that AUTO locks driver control and WHEN it returns, and a
help overlay must exist. The HUD composites with pygame fonts only (no GL / no display),
so these run headless in CI.

We composite onto a synthetic frame and drive a minimal fake State (only the fields the
HUD reads), so no MuJoCo Renderer is needed. Each phase must produce a visibly different
frame, and the AUTO banner must count down toward TELEOP as elapsed time advances.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from pwrdrive.render.hud import HudOverlayState, HudRenderer

W, H = 1600, 900


def _match(match_state: int, elapsed: float = 0.0, period: int | None = None,
           hub_status=None):
    """A fake MatchStateBlock carrying only the fields HudRenderer reads."""
    z2 = np.zeros(2, dtype=np.int32)
    if period is None:
        period = -1 if match_state in (0, 3) else 0
    hs = np.zeros(2, dtype=np.int8) if hub_status is None else np.asarray(hub_status, dtype=np.int8)
    return SimpleNamespace(
        match_state=match_state,
        period=period,
        clock=max(160.0 - elapsed, 0.0),
        elapsed=elapsed,
        game_data_latched=False,
        game_data=-1,
        hub_status=hs,
        hub_active=np.ones(2, dtype=bool),
        match_points=z2.copy(),
        auto_fuel=z2.copy(),
        teleop_fuel=z2.copy(),
        tower_points=z2.copy(),
        foul_points=z2.copy(),
        rp_total=z2.copy(),
    )


def _state(match_state: int, elapsed: float = 0.0, period: int | None = None,
           hub_status=None):
    return SimpleNamespace(
        match=_match(match_state, elapsed, period, hub_status),
        robot_hopper=np.array([0], dtype=np.int16),
    )


@pytest.fixture(scope="module")
def hud():
    return HudRenderer()


def _render(hud, match_state, elapsed=0.0, overlay=None):
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    return hud.render(frame, _state(match_state, elapsed), ["blue"], overlay=overlay)


def test_each_phase_paints_a_distinct_banner(hud):
    """PRE_MATCH / AUTO / TELEOP-flash / POST_MATCH each yield a distinct frame — the
    driver gets phase-specific feedback, not one static HUD."""
    pre = _render(hud, 0, overlay=HudOverlayState(pulse=1.0))
    auto = _render(hud, 1, 6.0, overlay=HudOverlayState())
    teleop = _render(hud, 2, 21.0, overlay=HudOverlayState(teleop_flash=True))
    post = _render(hud, 3, 160.0, overlay=HudOverlayState(pulse=1.0))
    frames = [pre, auto, teleop, post]
    # The banner strip lives at y in [168, ~230]; every pair must differ there.
    for i in range(len(frames)):
        for j in range(i + 1, len(frames)):
            band_i = frames[i][168:232]
            band_j = frames[j][168:232]
            assert not np.array_equal(band_i, band_j), f"phase {i} and {j} look identical"


def test_auto_banner_counts_down_toward_teleop(hud):
    """The AUTO lockout banner must show a LIVE countdown driven by the FSM clock:
    different elapsed times paint different pixels in the banner strip."""
    early = _render(hud, 1, 2.0, overlay=HudOverlayState())
    late = _render(hud, 1, 17.0, overlay=HudOverlayState())
    assert not np.array_equal(early[168:232], late[168:232])


def test_help_overlay_dims_and_covers_the_field(hud):
    """H brings up the help overlay: it dims the whole frame and paints the keybinding
    panel, so it is unmistakably 'on top' of the HUD."""
    base = _render(hud, 2, 30.0, overlay=HudOverlayState())
    helped = _render(hud, 2, 30.0, overlay=HudOverlayState(help_visible=True))
    assert not np.array_equal(base, helped)
    # A center row is dominated by the dim veil + panel (much brighter text region) —
    # its mean brightness must differ substantially from the un-dimmed field.
    assert abs(int(helped[H // 2].mean()) - int(base[H // 2].mean())) > 5


def test_toast_renders_without_clipping_the_panel(hud):
    """A long UX toast (the mesh/feeds remedy) paints inside the frame — the panel grows
    to fit rather than spilling off the right edge."""
    msg = "no camera feeds: run `make assets` to build CAD meshes"
    plain = _render(hud, 0, overlay=HudOverlayState(pulse=0.5))
    toasted = _render(hud, 0, overlay=HudOverlayState(pulse=0.5, toasts=(msg,)))
    assert not np.array_equal(plain, toasted)
    # The toast is bottom-right; the bottom-right quadrant must gain painted pixels.
    br_plain = plain[H - 60 :, W - 560 :]
    br_toast = toasted[H - 60 :, W - 560 :]
    assert br_toast.sum() > br_plain.sum()


def test_overlay_defaults_are_safe(hud):
    """No overlay arg -> HUD still composites (defaults to an all-off HudOverlayState)."""
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    out = hud.render(frame, _state(0), ["blue"])  # no overlay kwarg
    assert out.shape == (H, W, 3)


# ----------------------------------------------------------------------------------------
# Cold-start review fixes: no truncation, label coherence, RP label, help wrap, YOU marker,
# inactive-hub miss.
# ----------------------------------------------------------------------------------------

# A narrow window (the reviewer's target 1280w, and tighter) is where HUD text used to clip
# at the field edge. All text-fitting assertions run here.
NARROW = (720, 1280)


def _text_pixels_in_columns(arr, x0, x1, y0, y1):
    """Count of clearly-painted (bright) pixels in a sub-band — a proxy for 'is text here'."""
    band = arr[y0:y1, x0:x1]
    return int((band.mean(axis=-1) > 90).sum())


def test_teleop_transition_label_is_coherent_not_bare_transition(hud):
    """Fix item 11: during the TELEOP TRANSITION sub-period the clock line must read
    'TELEOP · TRANSITION' (a sub-period of TELEOP), never a bare 'TRANSITION' that reads
    like its own period while the 'TELEOP — GO!' flash is up. We assert the two labels
    render DIFFERENTLY (period=1 in AUTO-coded state 1 vs the teleop-coded state 2), which
    they cannot if state 2 still printed the raw period name."""
    # AUTO (state 1) with period AUTO(0): the sub label is "AUTO".
    auto = _render(hud, 1, 5.0, overlay=HudOverlayState())
    # TELEOP (state 2) with period TRANSITION(1): must be "TELEOP · TRANSITION", not "TRANSITION".
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    teleop_tr = hud.render(frame, _state(2, 21.0, period=1), ["blue"],
                           overlay=HudOverlayState())
    # The clock sub-label band (y ~ 64..90, centered) must be painted in the teleop-transition
    # case (a real label, wider than a bare word would be) and differ from AUTO's.
    sub_band_auto = auto[62:92, W // 2 - 260 : W // 2 + 260]
    sub_band_tr = teleop_tr[62:92, W // 2 - 260 : W // 2 + 260]
    assert not np.array_equal(sub_band_auto, sub_band_tr)
    # "TELEOP · TRANSITION" is long — it must paint pixels well to BOTH sides of center,
    # which a bare centered "TRANSITION" would not to the same extent.
    left = _text_pixels_in_columns(teleop_tr, W // 2 - 250, W // 2 - 120, 62, 92)
    right = _text_pixels_in_columns(teleop_tr, W // 2 + 120, W // 2 + 250, 62, 92)
    assert left > 15 and right > 15, "TELEOP · TRANSITION did not span the clock line"


def test_auto_banner_text_does_not_clip_at_a_narrow_width(hud):
    """Fix item 5: the AUTO 'AUTONOMOUS RUNNING (auton_shoot)' banner must fit INSIDE the
    field surface at 1280w — no glyphs at the extreme left/right edge columns (which is what
    a clipped headline leaves). We render at 1280 wide and assert the first/last few columns
    of the banner strip are unpainted (a margin), i.e. nothing ran off the edge."""
    h, w = NARROW
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    ov = HudOverlayState(strict_auto=True, auton_name="auton_shoot")
    out = hud.render(frame, _state(1, 4.0), ["blue"], overlay=ov)
    banner = out[168:220]  # the phase-banner strip
    # Edge gutters must be clear of text (banner has a side margin). If the headline clipped,
    # bright glyph pixels would touch the very edge columns.
    left_edge = banner[:, 0:8]
    right_edge = banner[:, w - 8 : w]
    assert (left_edge.mean(axis=-1) > 120).sum() < 5, "banner text clipped at the left edge"
    assert (right_edge.mean(axis=-1) > 120).sum() < 5, "banner text clipped at the right edge"
    # ...and the banner is actually present (text painted somewhere in the middle).
    assert _text_pixels_in_columns(out, w // 2 - 300, w // 2 + 300, 168, 220) > 100


def test_help_overlay_wraps_and_fits_at_a_narrow_width(hud):
    """Fix item 3: every help line WRAPS to the panel column at a narrow width — no glyphs at
    the extreme edge columns (no mid-word clip), and the panel stays inside the window."""
    h, w = NARROW
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    out = hud.render(frame, _state(0, period=-1), ["blue"],
                     overlay=HudOverlayState(help_visible=True))
    # No help text at the very edge columns (the panel is centered with a gutter).
    assert (out[:, 0:6].mean(axis=-1) > 120).sum() < 5
    assert (out[:, w - 6 : w].mean(axis=-1) > 120).sum() < 5
    # The overlay clearly painted a large bright panel (dimmed field + bright text rows).
    assert (out.mean(axis=-1) > 120).sum() > 2000


def test_rp_label_reads_as_projected(hud):
    """Fix item 12: the score panel's RP figure is labeled a PROJECTION ('RP(proj) N'), not a
    bare 'RP N' that reads as banked points. Headless can't OCR, so we pin that the breakdown
    line2 region (which now carries the longer label) is painted — and that the panel renders
    at all with the new label without erroring."""
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    out = hud.render(frame, _state(2, 30.0, period=2), ["blue"], overlay=HudOverlayState())
    # BLUE panel line2 sits at (x+12, y+98). Assert it painted (the label is present).
    line2 = out[100:118, 20:280]
    assert (line2.mean(axis=-1) > 90).sum() > 40, "score-panel breakdown line not painted"


def test_you_marker_paints_over_the_robot(hud):
    """Find-your-robot marker: a YOU chevron paints above the human robot's world position.
    We place a marker mid-field and assert new bright pixels appear there vs no marker."""
    frame = np.full((H, W, 3), 60, dtype=np.uint8)
    plain = hud.render(frame, _state(2, 30.0, period=2), ["blue"], overlay=HudOverlayState())
    marked = hud.render(frame, _state(2, 30.0, period=2), ["blue"],
                        overlay=HudOverlayState(you_markers=((8.27, 4.03, 1),)))
    assert not np.array_equal(plain, marked)
    # The chevron+YOU tag adds bright pixels near field center (world 8.27,4.03 -> ~center).
    cx, cy = W // 2, H // 2
    region_plain = plain[cy - 80 : cy, cx - 40 : cx + 40]
    region_marked = marked[cy - 80 : cy, cx - 40 : cx + 40]
    assert region_marked.sum() > region_plain.sum()


def test_shot_msg_wraps_and_does_not_clip_at_narrow_width(hud):
    """Fix items 5/14: a long refusal/miss reason (the inactive-hub message) WRAPS inside the
    field surface at a narrow width instead of running off the right edge / under the feed
    panel. No painted glyphs at the extreme right edge columns."""
    h, w = NARROW
    msg = "hub inactive — your shift is next (shots don't score until it's active)"
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    out = hud.render(frame, _state(2, 40.0, period=2), ["blue"],
                     overlay=HudOverlayState(shot_msg=msg))
    # The reason panel is bottom-left; it must not paint text at the right edge of the frame.
    assert (out[:, w - 6 : w].mean(axis=-1) > 120).sum() < 5, "reason line ran to the frame edge"
    # ...and it IS painted somewhere bottom-left (the salmon text on the dark panel).
    assert _text_pixels_in_columns(out, 8, 640, h - 140, h - 40) > 60


@pytest.mark.parametrize("apart", [(0.0, 0.0), (0.5, 0.1), (-0.2, 0.4), (0.0, 0.6)])
def test_the_labels_of_two_goals_never_overlap(hud, monkeypatch, apart):
    drawn = {}
    tag = HudRenderer._tag

    def spy(self, surf, text, color, at):
        drawn[text] = self._tag_rect(surf, text, at)
        tag(self, surf, text, color, at)

    monkeypatch.setattr(HudRenderer, "_tag", spy)
    goals = ((8.0, 4.0, "pick up"), (8.0 + apart[0], 4.0 + apart[1], "then pick up"))
    hud.render_surface(np.zeros((H, W, 3), np.uint8), _state(2, 30.0), ["blue"],
                       overlay=HudOverlayState(fsd_goals=goals))  # fmt: skip
    assert not drawn["pick up"].colliderect(drawn["then pick up"])
