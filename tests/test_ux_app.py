"""App-level first-run UX logic (build UX pass): mesh auto-detect + explicit-wins, the
deterministic reset/restart path, and the AppUxState view-state driver.

These are the non-GL slices of the UX fixes — they run headless with no window and no
renderer.
"""

from __future__ import annotations

import numpy as np
import pytest

from pwrdrive.app.cli import (
    _MESH_FALLBACK_TOAST,
    AppUxState,
    _build_cache_present,
    _resolve_meshes,
)
from pwrdrive.config import Config, load_config, render_meshes_explicit
from pwrdrive.config.models import RenderConfig
from pwrdrive.core.match import MatchState
from pwrdrive.core.sim import Controls, Sim

# --------------------------------------------------------------------------------------
# Mesh auto-detect (deliverable 2a): explicit config wins; else detect the build cache.
# --------------------------------------------------------------------------------------


def _cfg(meshes: bool | None):
    render = RenderConfig() if meshes is None else RenderConfig(meshes=meshes)
    return Config(render=render)


def test_render_meshes_explicit_detection(tmp_path):
    """render_meshes_explicit is True only when [render].meshes is actually written."""
    assert render_meshes_explicit(None) is False  # all-defaults
    unset = tmp_path / "unset.toml"
    unset.write_text("[render]\nfeeds_on = true\n")
    assert render_meshes_explicit(unset) is False
    set_true = tmp_path / "set.toml"
    set_true.write_text("[render]\nmeshes = true\n")
    assert render_meshes_explicit(set_true) is True
    set_false = tmp_path / "off.toml"
    set_false.write_text("[render]\nmeshes = false\n")
    assert render_meshes_explicit(set_false) is True


def test_explicit_config_always_wins_over_autodetect():
    """An explicit meshes=False is honored EVEN when the build cache is present (the user
    asked for primitives). An explicit meshes=True is left as-is."""
    off = _cfg(False)
    resolved, _ = _resolve_meshes(off, meshes_explicit=True)
    assert resolved.render.meshes is False  # not flipped on by auto-detect

    on = _cfg(True)
    resolved, notice = _resolve_meshes(on, meshes_explicit=True)
    assert resolved.render.meshes is True
    # If the cache is present the notice is None; if absent it warns — either way the
    # explicit value stands.
    if _build_cache_present():
        assert notice is None


def test_autodetect_enables_meshes_when_cache_present():
    """Unset config on a machine WITH the build cache auto-enables meshes+feeds and emits
    no fallback notice. (This repo ships the cache, so this is the live path.)"""
    if not _build_cache_present():
        # No cache on this machine: auto-detect must fall back with the remedy notice.
        resolved, notice = _resolve_meshes(_cfg(None), meshes_explicit=False)
        assert resolved.render.meshes is False
        assert notice == _MESH_FALLBACK_TOAST
        return
    resolved, notice = _resolve_meshes(_cfg(None), meshes_explicit=False)
    assert resolved.render.meshes is True
    assert notice is None


def test_default_config_unchanged_by_loader():
    """The all-commented default.toml still equals Config() — auto-detect is applied in
    the app, not the loader, so config semantics are untouched (test_polish invariant)."""
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    assert load_config(repo / "configs" / "default.toml") == Config()


# --------------------------------------------------------------------------------------
# Deterministic restart path (deliverable 1): R / post-match M returns to PRE_MATCH.
# --------------------------------------------------------------------------------------


def test_reset_returns_to_pre_match_and_rearms_start():
    """A full reset(seed) drops back to PRE_MATCH with the match idle, and start_match()
    re-arms afterward — the mechanism behind the R key and post-match M restart."""
    sim = Sim(Config())
    sim.reset(0)
    sim.start_match()
    for _ in range(50):
        sim.step(Controls.zeros(1))
    assert sim.match_running
    assert sim.fsm is not None and sim.fsm.state is MatchState.AUTO

    # R: full reset back to PRE_MATCH.
    state = sim.reset(0)
    assert state.match.match_state == 0  # PRE_MATCH code
    assert not sim.match_running
    assert sim.fsm is not None and sim.fsm.tick < 0

    # M re-arms: the match starts again from the fresh reset.
    sim.start_match()
    sim.step(Controls.zeros(1))
    assert sim.match_running


def test_restart_is_deterministic():
    """reset(seed) -> N steps produces bit-identical robot poses across two runs on one
    Sim, so R gives a reproducible fresh match (DESIGN §3.1)."""
    sim = Sim(Config())

    def run():
        sim.reset(7)
        sim.start_match()
        for _ in range(80):
            st = sim.step(Controls.zeros(1))
        return st.robot_pose.copy(), st.fuel_pos.copy()

    a_pose, a_fuel = run()
    b_pose, b_fuel = run()  # a second reset+run on the SAME sim
    assert np.array_equal(a_pose, b_pose)
    assert np.array_equal(a_fuel, b_fuel)


# --------------------------------------------------------------------------------------
# AppUxState: the app-side view-state driver (deliverable 1 + 3 timing behavior).
# --------------------------------------------------------------------------------------


def test_teleop_flash_arms_on_auto_to_teleop_edge():
    """The TELEOP go-flash fires only on the AUTO(1)->TELEOP(2) transition, and expires
    after its window."""
    ux = AppUxState(feeds_available=True)
    ux.observe(1, now=10.0)  # AUTO
    assert not ux.overlay(now=10.0).teleop_flash
    ux.observe(2, now=20.0)  # AUTO -> TELEOP edge
    assert ux.overlay(now=20.5).teleop_flash  # within the flash window
    assert not ux.overlay(now=25.0).teleop_flash  # expired


def test_first_run_help_auto_shows_then_hides():
    """Help is up on launch and auto-hides after the first-run window (no key needed)."""
    ux = AppUxState(feeds_available=True, first_run_secs=5.0)
    assert ux.overlay(now=1.0).help_visible  # first seconds: shown
    ux.observe(0, now=6.0)  # past the window
    assert not ux.overlay(now=6.0).help_visible


def test_help_key_toggles_and_dismisses_autoshow():
    """H toggles help; any OTHER key dismisses the auto-shown help immediately and stops
    the auto-show from reappearing."""
    ux = AppUxState(feeds_available=True, first_run_secs=5.0)
    assert ux.overlay(now=1.0).help_visible  # auto-shown at launch
    # A non-help key during the auto-show window dismisses it right away.
    ux.on_key(now=1.0, toggle_help=False)
    assert not ux.overlay(now=1.0).help_visible
    ux.observe(0, now=6.0)
    assert not ux.overlay(now=6.0).help_visible  # stays hidden (user-controlled now)
    ux.on_key(now=7.0, toggle_help=True)  # H -> on
    assert ux.overlay(now=7.0).help_visible
    ux.on_key(now=8.0, toggle_help=True)  # H -> off
    assert not ux.overlay(now=8.0).help_visible


def test_toast_expires_and_dedups():
    """UX toasts age out after their window and don't stack duplicates."""
    ux = AppUxState(feeds_available=False)
    ux.toast(_MESH_FALLBACK_TOAST, now=0.0)
    ux.toast(_MESH_FALLBACK_TOAST, now=0.1)  # duplicate -> not re-added
    assert ux.overlay(now=1.0).toasts == (_MESH_FALLBACK_TOAST,)
    assert ux.overlay(now=99.0).toasts == ()  # expired


def test_pulse_is_bounded():
    """The hint pulse stays in [0, 1] for any wall time (drives the brightness ease)."""
    ux = AppUxState(feeds_available=True)
    for t in (0.0, 0.25, 0.5, 0.75, 1.0, 3.14, 100.9):
        p = ux.overlay(now=t).pulse
        assert 0.0 <= p <= 1.0


# --------------------------------------------------------------------------------------
# Shot feedback: an INACTIVE-hub miss is never silent (fix item 14).
# --------------------------------------------------------------------------------------

from types import SimpleNamespace  # noqa: E402

from pwrdrive.app.cli import ShotFeedback  # noqa: E402


def _shot_events(kind, robot, data):
    return [SimpleNamespace(kind=kind, robot=robot, data=data)]


def _fake_field():
    """A tiny stand-in for load_field: only ``hub(alliance)['center']`` is read."""
    return SimpleNamespace(
        hub=lambda a: {"center": (1.0, 4.0) if a == "blue" else (15.0, 4.0)}
    )


def _shot_state(hub_status):
    # hub_status lives in the State MATCH block (state.match.hub_status) — the gate-2
    # review caught the app reading a nonexistent top-level field while this fake
    # carried the same wrong shape, so the test passed against broken code. The fake
    # now mirrors the real State layout; keep it that way.
    return SimpleNamespace(
        robot_pose=np.array([[2.0, 4.0, 0.0]]),
        tick=100,
        match=SimpleNamespace(hub_status=np.asarray(hub_status, dtype=np.int8)),
    )


def test_inactive_hub_miss_surfaces_a_reason_toast():
    """A LEGAL auto-fired shot (it FIRED, so zone/LOS/range were fine) that arrives at the
    driver's own INACTIVE hub used to be silent. Now the ShotFeedback surfaces a reason line
    ('hub inactive — your shift is next') keyed off the ARRIVAL-not-scored + inactive hub."""
    sf = ShotFeedback(_fake_field(), ["blue"], feedback_robots=[0])
    state = _shot_state([2, 4])  # blue hub INACTIVE (code 4)
    sf.consume(_shot_events("FIRED", 0, (7, 110)), state, now=1.0)
    sf.consume(_shot_events("ARRIVAL", 0, (7, "B", False)), state, now=2.0)
    msg = sf.snapshot(now=2.2, tick=111)["shot_msg"]
    assert msg is not None and "hub inactive" in msg
    assert "shift is next" in msg


def test_active_hub_miss_stays_silent_no_false_toast():
    """A non-scoring arrival at an ACTIVE hub (e.g. a post-match/grace miss) must NOT raise the
    inactive-hub toast — the reason only applies when the hub is actually off."""
    sf = ShotFeedback(_fake_field(), ["blue"], feedback_robots=[0])
    state = _shot_state([2, 2])  # blue hub ACTIVE
    sf.consume(_shot_events("FIRED", 0, (7, 110)), state, now=1.0)
    sf.consume(_shot_events("ARRIVAL", 0, (7, "B", False)), state, now=2.0)
    assert sf.snapshot(now=2.2, tick=111)["shot_msg"] is None


def test_inactive_hub_miss_only_for_feedback_robots():
    """The toast is for the HUMAN driver only — a scripted/opponent robot's inactive-hub miss
    does not hijack the driver's reason line (robot 1 is not a feedback robot here)."""
    sf = ShotFeedback(_fake_field(), ["blue", "blue"], feedback_robots=[0])
    state = SimpleNamespace(
        robot_pose=np.array([[2.0, 4.0, 0.0], [3.0, 4.0, 0.0]]),
        tick=100,
        match=SimpleNamespace(hub_status=np.array([2, 4], dtype=np.int8)),
    )
    # Robot 1 (not a feedback robot) fires + misses at the inactive hub -> no driver toast.
    sf.consume(_shot_events("FIRED", 1, (9, 110)), state, now=1.0)
    sf.consume(_shot_events("ARRIVAL", 1, (9, "B", False)), state, now=2.0)
    assert sf.snapshot(now=2.2, tick=111)["shot_msg"] is None


def test_first_run_help_hides_at_exactly_the_default_duration():
    ux = AppUxState(feeds_available=True)
    for now in (0.0, 2.5, 4.9, 4.98):
        ux.observe(0, now=now)
        assert ux.overlay(now=now).help_visible, f"gone at {now} s"
    for now in (5.0, 5.1):
        ux.observe(0, now=now)
        assert not ux.overlay(now=now).help_visible, f"still up at {now} s"


@pytest.mark.build("box")
def test_the_running_app_shows_the_help_for_its_first_five_seconds():
    from tests.app_rig import App, box_config

    app, started_ms = App(), 3000.0
    app.clock.now = started_ms

    def no_key(app):
        yield 260

    app.run(box_config(), no_key)
    up = {round((t.at_ms - started_ms) / 1000.0, 2): t.overlay.help_visible for t in app.ticks}
    assert max(up) > 5.1
    assert [now for now, shown in up.items() if shown][-1] == 4.98
    assert [now for now, shown in up.items() if not shown][0] == 5.0
