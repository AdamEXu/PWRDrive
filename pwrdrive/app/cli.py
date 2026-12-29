"""PWRDrive CLI (DESIGN §5, §8 step 1).

`pwrdrive run [--config path]` — realtime 50 Hz loop: poll keyboard, sim.step, render
the top-down view, blit via a pygame window. ESC quits. Minimal HUD (sim time, robot
speed).

`pwrdrive run --frames N --headless [--out DIR]` — dry-run: same loop with a scripted
command, no window, saves 3 top-down PNG frames to DIR. Lets CI / non-GUI hosts verify
the app path end-to-end.

`pwrdrive run --view driver` — same loop, but the main view is the fixed driver-station
perspective from the centre of the driven robot's alliance wall instead of the top-down
field (render/driver_view.py). Works headless too.
"""

from __future__ import annotations

import os
import sys

if any(a.startswith("--strategist") for a in sys.argv[1:]):
    # As v4 was tested. Read when numpy is loaded; the rest of the app keeps its own threads.
    for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[_name] = "1"

import argparse
import math
import tempfile
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from pwrdrive.app import collector
from pwrdrive.app.pacing import Pacer
from pwrdrive.config import Config, load_config, render_meshes_explicit
from pwrdrive.config.models import ControlSource as ControlSourceKind
from pwrdrive.config.models import OthersConfig
from pwrdrive.control.flightstick import FlightstickSource, control_map_lines
from pwrdrive.control.hid import ControllerManager, HidSource
from pwrdrive.control.scripted import (
    AutonShootSource,
    ScriptedSource,
    build_auton_source,
    observe_from_state,
)
from pwrdrive.control.source import ControlSource, IdleSource, RobotCommand
from pwrdrive.control.stick import HidApi, StickReader
from pwrdrive.control.trigger import Trigger
from pwrdrive.core.sim import WRIST_CMD_TOP, Controls, Sim
from pwrdrive.others.crew import Crew, OtherDriver

# MatchState code (State.match.match_state) for AUTO -- the app runs each robot's auton
# source during this window, then hands off to its teleop source (DESIGN §4).
_MATCH_STATE_AUTO = 1

TICK_HZ = 50

# DESIGN §4: up to 5 simultaneous pads (+ the keyboard for a 6th driver).
_MAX_PADS = 5

# Wall-clock cadence (s) of the --perception status line (frames/s, tags/s, poses/s, ...).
_PERCEPTION_STATUS_SECS = 5.0


V4_FILES = Path.home() / ".local/share/pwrdrive/strategist/v4"
_REPO_ROOT = Path(__file__).resolve().parents[2]

# On-screen toast shown when meshes/feeds were requested (or auto-detected) but the CAD
# build cache isn't present. Kept short so it fits the bottom-right toast panel; the
# console note (below) carries the fuller phrasing.
_MESH_FALLBACK_TOAST = "no camera feeds: run `make assets` to build CAD meshes"
# The driver view has no feed panel at all — a driver sees the field, not the robot's
# cameras. Say that rather than the mesh remedy, which is not the reason here.
_DRIVER_NO_FEEDS_TOAST = "no feed panel in the driver view (run with --view topdown)"
_STICK_LOST_TOAST = "FLIGHTSTICK LOST: robot stopped until it is back"
_REFUSED_TOAST = "hold {} too: intake needs fire"
# Fuller console line (not width-constrained like the on-screen toast).
_MESH_FALLBACK_CONSOLE = (
    "meshes not built — running primitives (no camera feeds). "
    "Run `make assets` for CAD visuals + feeds."
)


def _build_cache_present() -> bool:
    """Whether the converted CAD build cache (robot + field OBJ manifests) exists — the
    prerequisite for meshes and, in turn, camera feeds. Cheap manifest-existence check."""
    from pwrdrive.assets.meshes import DEFAULT_BUILD_DIR

    return all(
        (DEFAULT_BUILD_DIR / asset / "manifest.json").exists() for asset in ("robot", "field")
    )


def _resolve_meshes(config: Config, meshes_explicit: bool) -> tuple[Config, str | None]:
    """Decide the effective ``render.meshes`` for ``pwrdrive run`` (UX deliverable 2a).

    Policy:
      * An EXPLICIT config value (true OR false) always wins — the user is in control.
      * Otherwise (the default config never mentions meshes) auto-detect: enable meshes
        +feeds when the CAD build cache is present, else fall back to primitives.

    Returns ``(config, notice)`` where ``config`` may be a mesh-enabled copy and
    ``notice`` is a one-line message to print + toast when a mesh request can't be met
    (or None). Never raises."""
    if meshes_explicit:
        # User pinned it. If they asked for meshes but the cache is missing, warn.
        if config.render.meshes and not _build_cache_present():
            return config, _MESH_FALLBACK_TOAST
        return config, None
    # Unset -> auto-detect.
    if _build_cache_present():
        if not config.render.meshes:
            config = config.model_copy(
                update={"render": config.render.model_copy(update={"meshes": True})}
            )
        return config, None
    # No cache: keep primitives, but tell the user how to get feeds.
    return config, _MESH_FALLBACK_TOAST


def _try_build_visual(config: Config):
    """Prepare the step-5 visual assets (real meshes + tags + camera mounts) if the
    build cache is present and the config asks for meshes. Returns the VisualAssets
    bundle or None (falling back to the primitive-visual path). Never raises on missing
    assets — the app still runs with primitives on a machine without the CAD build."""
    if not config.render.meshes:
        return None
    try:
        from pwrdrive.assets.meshes import DEFAULT_BUILD_DIR
        from pwrdrive.assets.scene import build_visual_assets

        # Only proceed if the converted OBJ manifests exist (pipeline was run).
        for asset in ("robot", "field"):
            if not (DEFAULT_BUILD_DIR / asset / "manifest.json").exists():
                print(f"note: {asset} build assets missing; running with primitive visuals")
                return None
        tag_json = _REPO_ROOT / "assets" / "field" / "2026-rebuilt-welded.json"
        return build_visual_assets(tag_json=tag_json if tag_json.exists() else None)
    except Exception as exc:  # noqa: BLE001 (visuals are optional; never crash the app)
        print(f"note: visual-asset prep failed ({exc}); running with primitive visuals")
        return None


# Window chrome allowance when fitting the window to the display (title bar + macOS
# menu bar / dock margin). Conservative; the goal is "the whole field is on screen".
_FIT_MARGIN_W = 16
_FIT_MARGIN_H = 96


def _fit_window_to_display(config: Config, panel_w: int) -> tuple[Config, str | None]:
    """Scale ``render.width/height`` (aspect preserved) so the window — top-down view plus
    the ``panel_w`` feed column — fits the desktop. The first real session opened a
    1920x900 window on a smaller laptop display and macOS cropped the field's left/right
    edges. Called AFTER ``pygame.display.init()`` and BEFORE the Sim is built (the render size is
    compiled into the MJCF offscreen buffer). Returns ``(config, notice)``; never raises —
    if the desktop size is unavailable the config is returned unchanged."""
    import pygame

    try:
        desk_w, desk_h = pygame.display.get_desktop_sizes()[0]
    except Exception:  # noqa: BLE001 (no display info -> leave the window alone)
        return config, None
    if desk_w <= 0 or desk_h <= 0:
        return config, None
    avail_w = desk_w - _FIT_MARGIN_W - panel_w
    avail_h = desk_h - _FIT_MARGIN_H
    td_w, td_h = config.render.width, config.render.height
    scale = min(avail_w / td_w, avail_h / td_h, 1.0)
    if scale >= 1.0:
        return config, None
    new_w = max(int(td_w * scale) // 2 * 2, 320)
    new_h = max(int(td_h * scale) // 2 * 2, 180)
    config = config.model_copy(
        update={"render": config.render.model_copy(update={"width": new_w, "height": new_h})}
    )
    notice = (
        f"window scaled to fit the display: top-down {td_w}x{td_h} -> {new_w}x{new_h} "
        f"(desktop {desk_w}x{desk_h}, feed panel {panel_w}px)"
    )
    return config, notice


def _pad_slot_map(config: Config, *, auto_bind: bool | None = None) -> dict[int, int]:
    """{pad slot: robot_index} — which robot each `human:pad<n>` slot drives.

    Explicit `pad = "pad<n>"` bindings always win. Unless `controls.auto_bind_pads` is off,
    every remaining human robot also gets a slot (the lowest free one), so a plugged-in
    controller drives the robot with no config edit; a slot with no controller behind it
    costs nothing (:func:`_build_sources` falls that robot back to the keyboard)."""
    slots: dict[int, int] = {}
    for i, entry in enumerate(config.robots):
        if entry.control == ControlSourceKind.HUMAN and entry.pad_slot is not None:
            slots[entry.pad_slot] = i
    if auto_bind is None:
        auto_bind = config.controls.auto_bind_pads
    if not auto_bind:
        return slots
    free = 0
    for i, entry in enumerate(config.robots):
        if entry.control != ControlSourceKind.HUMAN or i in slots.values():
            continue
        while free in slots:
            free += 1
        if free >= _MAX_PADS:
            break
        slots[free] = i
    return slots


def _print_control_map(manager: ControllerManager) -> None:
    """Print the pad's control map once at startup, for the pad that is actually connected
    (falling back to the generic labels when none is) — the buttons should never require
    reading control/hid.py."""
    from pwrdrive.control.hid import PadType, control_map_lines

    pad_type = next(
        (s.source.pad_type for s in manager.slots if s.instance_id is not None), PadType.GENERIC
    )
    for line in control_map_lines(pad_type, manager.stick_layout):
        print(line)


def _print_control_summary(
    config: Config,
    sources: list[ControlSource],
    manager: ControllerManager | None,
) -> None:
    """State plainly, once, which source is driving each robot — the thing that used to be
    guessable only from the HUD."""
    labels = _source_labels(config, sources, manager)
    names = {
        s.robot_index: s.source.pad_name
        for s in (manager.slots if manager is not None else [])
        if s.instance_id is not None and s.source.pad_name
    }
    print("control sources:")
    for i, entry in enumerate(config.robots):
        detail = f"  '{names[i]}'" if i in names else ""
        print(f"  R{i} {entry.name} [{entry.alliance.value}] <- {labels[i]}{detail}")
    if manager is not None and not manager.any_pad_connected():
        print("  (no controller detected — plug one in and it takes over live)")


def _driver_alliance(config: Config) -> str:
    """Whose driver station ``--view driver`` stands in: the first human-driven robot's
    alliance (that is the robot being driven), else robot 0's."""
    for entry in config.robots:
        if entry.control == ControlSourceKind.HUMAN:
            return str(entry.alliance.value)
    return str(config.robots[0].alliance.value) if config.robots else "blue"


def _make_view_renderer(sim, config: Config, view: str):
    """The main-view renderer for ``view`` — the top-down ortho camera or the fixed
    driver-station perspective. Constructed on the calling thread (GL contexts are
    thread-bound), so headless and the first-paint path share it."""
    if view == "driver":
        from pwrdrive.render.driver_view import DriverViewRenderer

        return DriverViewRenderer(sim, _driver_alliance(config))
    from pwrdrive.render.topdown import TopDownRenderer

    return TopDownRenderer(sim)


def _build_sources(
    config: Config,
    keyboard: ControlSource | None,
    manager: ControllerManager | None = None,
    seed: int | None = None,
) -> list[ControlSource]:
    """One control source per robot (DESIGN §4).

    Resolution per robot:
      * ``human`` whose pad slot has a controller CONNECTED -> that slot's HidSource.
      * any other ``human`` -> the keyboard, first such robot only (so the sim is drivable
        at a desk whether or not hardware is plugged in); the rest idle.
      * not ``human``, with ``others.strength`` above 0 -> a driver of ``pwrdrive.others``, dealt
        from ``seed`` (the config's, unless the sim is reset to another).
      * ``scripted`` -> the placeholder policy.
      * else -> idle.

    Called again whenever the manager's connection set changes, so a pad appearing takes the
    robot over and a pad disappearing hands it back to the keyboard.
    """
    sources: list[ControlSource] = []
    crew = Crew(config, config.seed if seed is None else seed) if config.others.strength else None
    keyboard_assigned = False
    for i, entry in enumerate(config.robots):
        if entry.control == ControlSourceKind.HUMAN:
            hid = manager.source_for_robot(i) if manager is not None else None
            if hid is not None and hid.connected:
                sources.append(hid)
            elif keyboard is not None and not keyboard_assigned:
                sources.append(keyboard)
                keyboard_assigned = True
            else:
                sources.append(IdleSource())
        elif crew is not None:
            sources.append(crew.source(i))
        elif entry.control == ControlSourceKind.SCRIPTED:
            alliance = str(entry.alliance.value)
            sources.append(ScriptedSource(config.robot_params, alliance, config.field_file))
        else:
            sources.append(IdleSource())
    return sources


def _build_auton_sources(config: Config) -> list[ControlSource | None]:
    """One AUTO-period source per robot (DESIGN §4). Every robot runs an auton during AUTO
    regardless of its teleop ``control``: ``auton = "scripted:<name>"`` -> that routine,
    ``auton = "idle"`` -> None (the sim zeroes it, so the robot stands still). The app
    swaps to these during AUTO and back to the teleop sources at TELEOP."""
    out: list[ControlSource | None] = []
    for entry in config.robots:
        routine = entry.auton_routine
        if routine is None:
            out.append(None)  # idle auton -> sim gates it to a standstill.
        else:
            alliance = str(entry.alliance.value)
            out.append(
                build_auton_source(routine, config.robot_params, alliance, config.field_file)
            )
    return out


def _primary_auton_name(config: Config) -> str | None:
    """The robot0 auton routine name for the AUTO banner (DESIGN §4 UX), or None if robot0
    opts out (auton = "idle") or there are no robots."""
    if not config.robots:
        return None
    return config.robots[0].auton_routine


def _reset_scripts(sources: list[ControlSource | None]) -> None:
    """Re-arm every scripted source (called when the sim resets, so nudge/stall state is
    cleared and the routine is a fresh, deterministic function of the new run)."""
    for src in sources:
        if isinstance(src, (AutonShootSource, ScriptedSource)):
            src.reset()


def _source_labels(
    config: Config,
    sources: list[ControlSource],
    manager: ControllerManager | None,
) -> list[str]:
    """Per-robot control-source + connection status for the HUD (DESIGN §4). Labels the
    source that is ACTUALLY bound, not what the config asked for."""
    from pwrdrive.control.keyboard import KeyboardSource

    status = manager.connection_status() if manager is not None else {}
    labels: list[str] = []
    for i in range(len(config.robots)):
        src = sources[i]
        if isinstance(src, HidSource):
            labels.append(status.get(i, "pad ?"))
        elif isinstance(src, KeyboardSource):
            labels.append("keyboard")
        elif isinstance(src, FlightstickSource):
            labels.append(src.label)
        elif isinstance(src, ScriptedSource):
            labels.append("scripted")
        elif isinstance(src, OtherDriver):
            labels.append(src.role)
        else:
            labels.append("idle")
    return labels


def _auto_human_drive_mask(config: Config, sources: list[ControlSource]) -> list[bool]:
    """Per-robot: does a HUMAN keep driving through AUTO? (DESIGN §4 sandbox lockout.)

    True only when the sandbox lockout is off (``match.strict_auto_lockout = false``),
    the robot's teleop source is human, AND an actual input device source is bound
    (keyboard or a HID pad) — a pad-configured robot whose pad is unplugged (IdleSource)
    falls back to its auton so it is not dead through AUTO. With strict lockout on, the
    mask is all-False and every robot runs its auton (FMS parity)."""
    if config.match.strict_auto_lockout:
        return [False] * len(sources)
    from pwrdrive.control.keyboard import KeyboardSource

    return [
        entry.control == ControlSourceKind.HUMAN
        and isinstance(sources[i], (KeyboardSource, HidSource, FlightstickSource))
        for i, entry in enumerate(config.robots)
    ]


def _controls_from_sources(
    sources: list[ControlSource],
    state,
    n: int,
    auton_sources: list[ControlSource | None] | None = None,
    auto_human_drive: list[bool] | None = None,
) -> Controls:
    """Poll every robot's ACTIVE source for this period into a Controls (DESIGN §4).

    During AUTO (``state.match.match_state == 1``) each robot runs its auton source (from
    ``auton_sources``); at every other phase it runs its teleop ``sources`` entry. An
    ``auton_sources`` entry of None (auton = "idle") means the robot stands still in AUTO —
    we poll nothing and leave zeros (the sim also gates it, so this is belt-and-braces).
    ``auto_human_drive`` (per-robot, from :func:`_auto_human_drive_mask`) marks robots whose
    HUMAN input replaces their auton during AUTO (sandbox mode,
    ``match.strict_auto_lockout = false``): those poll their teleop source even in AUTO.
    Scripted / auton sources first observe the sim state (state-dependent policies)."""
    controls = Controls.zeros(n)
    in_auto = auton_sources is not None and int(state.match.match_state) == _MATCH_STATE_AUTO
    for i, teleop_src in enumerate(sources):
        if in_auto and not (auto_human_drive is not None and auto_human_drive[i]):
            src = auton_sources[i]
            if src is None:
                continue  # idle auton: leave zeros (robot stands still in AUTO).
            if isinstance(teleop_src, OtherDriver):
                src = teleop_src
        else:
            src = teleop_src
        if isinstance(src, (ScriptedSource, AutonShootSource)):
            src.observe(observe_from_state(state, i))
        elif isinstance(src, OtherDriver):
            src.observe(state)
        cmd = src.poll()
        controls.chassis[i, 0] = cmd.vx
        controls.chassis[i, 1] = cmd.vy
        controls.chassis[i, 2] = cmd.omega
        controls.intake_active[i] = cmd.intake_active
        controls.extake[i] = cmd.extake
        controls.shoot[i] = cmd.shoot
        if cmd.stow:
            controls.wrist_cmd[i] = WRIST_CMD_TOP
        if cmd.aim is not None:
            if controls.aim is None:
                controls.aim, controls.fires = np.full((n, 2), np.nan), np.zeros(n, dtype=bool)
            controls.aim[i], controls.fires[i] = cmd.aim, True
    return controls


def _fire_key(source: ControlSource) -> str:
    if isinstance(source, HidSource):
        return "LT"
    by_stick = isinstance(source, FlightstickSource) and not source.on_fallback
    return "A (stick)" if by_stick else "F"


def _save_png(rgb: np.ndarray, path: Path) -> None:
    """Save an (H, W, 3) uint8 RGB array as PNG via pygame (no display needed)."""
    import pygame

    surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
    pygame.image.save(surf, str(path))


class _ScriptedArc:
    """Fixed scripted command for the headless dry-run fallback: a gentle arc so
    successive frames visibly differ (used only if no robot is scripted/human)."""

    def poll(self) -> RobotCommand:
        return RobotCommand(vx=2.0, vy=0.5, omega=0.6)


def run_headless(
    config: Config,
    frames: int,
    out_dir: Path,
    *,
    auto_start: bool = True,
    hud: bool = True,
    save_ticks: list[int] | None = None,
    record_path: Path | None = None,
    nt: bool = False,
    nt_port: int | None = None,
    view: str = "topdown",
    dash: bool = False,
    robots_truth: bool = False,
) -> list[Path]:
    """Run the app loop without a window; save HUD-composited PNG frames of ``view``
    (top-down or driver-station) to out_dir. Returns the saved paths. `auto_start` begins
    the match at tick 0 (headless has no keyboard); `save_ticks` overrides the default
    first/middle/last frames. `nt` starts the fake-robot NT4 server (headless-friendly
    observability, deliverable 2)."""
    from pwrdrive.render.hud import HudRenderer

    # Headless used to build the Sim with no visual bundle, so it always rendered the
    # primitive path — which meant no --headless frame could ever show a mesh-only defect
    # (the turret hood, for one). Same resolution the windowed path uses.
    config, _ = _resolve_meshes(config, meshes_explicit=False)
    sim = Sim(config, visual=_try_build_visual(config))
    state = sim.reset(config.seed)
    renderer = _make_view_renderer(sim, config, view)
    hud_renderer = HudRenderer(world_marks=view != "driver") if hud else None
    alliance_names = sim.robot_alliance_names

    sources = _build_sources(config, keyboard=None)
    auton_sources = _build_auton_sources(config)
    # If nothing is scripted/human, drive the first robot with the arc so motion shows.
    if sources and all(isinstance(s, IdleSource) for s in sources):
        sources[0] = _ScriptedArc()
    labels = _source_labels(config, sources, manager=None)

    if auto_start:
        sim.start_match()

    out_dir.mkdir(parents=True, exist_ok=True)
    save_at = (
        sorted(set(save_ticks))
        if save_ticks
        else sorted({0, max(frames // 2, 0), max(frames - 1, 0)})
    )
    saved: list[Path] = []
    recorder = _make_recorder(config, record_path)
    nt_server = _make_nt_server(sim, enabled=nt, port=nt_port, dash=dash,
                                robots_truth=robots_truth)

    try:
        for tick in range(frames):
            controls = _controls_from_sources(
                sources, state, config.num_robots, auton_sources
            )
            state = sim.step(controls)
            recorder.record(tick, state, controls, sim.last_events)
            if nt_server is not None:
                nt_server.publish(state)
            if tick in save_at:
                rgb = renderer.render()
                if hud_renderer is not None:
                    rgb = hud_renderer.render(rgb, state, alliance_names, labels)
                path = out_dir / f"frame_{tick:05d}.png"
                _save_png(rgb, path)
                saved.append(path)
    finally:
        recorder.close()
        if nt_server is not None:
            nt_server.close()

    renderer.close()
    for p in saved:
        print(f"saved {p}")
    return saved


class ShotFeedback:
    """Per-tick consumer of the sim's shot events -> HUD shot-feedback overlay state.

    The first real session's core UX failure was a SILENT shot: nothing on screen told the
    driver why a ball didn't score. There is no shoot button: a ball that transits the
    flow-through path leaves the muzzle as soon as
    the indexer feeds. This class keys off that EVENT STREAM (not a shoot-button result):

      * FIRED    -> a muzzle flash at the robot. No tracer: the ball itself is now a real
        object flying a real arc, and the top-down view draws it.
      * HELD     -> the indexer didn't feed; the two real reasons are the two mechanism
        gates in ContinuousShooter.java (wheels not spun up, turret not there yet).
      * MISSED   -> the ball came down without going in, with WHERE it crossed the opening
        plane relative to the opening ("0.6 m short", "0.4 m left").
      * FOUL_G407-> the ball went in from outside the alliance zone, so it doesn't count.
      * ARRIVAL  -> a hub pulse (color ring) and, when it scored, a score-pulse flag the HUD
        uses to flash the alliance score.

    App-space and display-free (unit-testable headless); world coordinates go into the
    overlay and the HUD worker maps them to pixels."""

    _MSG_SECS = 2.5
    _FLASH_SECS = 0.35
    _HUB_SECS = 0.7
    _SCORE_SECS = 0.8

    def __init__(self, field, alliance_names: list[str], feedback_robots) -> None:
        self._alliance_names = list(alliance_names)
        self._hub_xy = {a: tuple(field.hub(a)["center"]) for a in ("red", "blue")}
        self._feedback_robots = set(feedback_robots)
        self._opening = field.opening_flats
        self.fire_key: str | None = None  # what the driver fires with, if balls wait for it
        self.told = None  # a `ShooterLine`, which says all the time what the shooter does
        self.reset()

    def reset(self) -> None:
        self._msg: str | None = None
        self._msg_until = -1.0
        self._miss: str | None = None
        self._line: str | None = None
        if self.told is not None:
            self.told.reset()
        self._flashes: list[tuple[float, float, float]] = []  # (x, y, expiry)
        self._tracers: dict[int, tuple[float, float, float, float, int, int]] = {}
        self._hub_until = [-1.0, -1.0]  # per alliance idx [RED, BLUE]
        self._score_until = [-1.0, -1.0]
        # ball id -> firing robot, for feedback robots only. Lets an ARRIVAL (which carries
        # the ball + alliance, not the robot) be attributed back to a human driver so a
        # silent miss (a LEGAL shot that didn't score — e.g. own hub inactive) surfaces a
        # reason toast, not silence (fix item 14).
        self._fired_by: dict[int, int] = {}

    @staticmethod
    def _inactive_hub_msg() -> str:
        """The miss reason for a shot that went in your OWN INACTIVE hub: the shot was fine,
        the hub just isn't scoring this shift (manual p44). Phrased as an action ("your shift
        is next") so the driver keeps shooting rather than thinking the shot was refused."""
        return "hub inactive — your shift is next (shots don't score until it's active)"

    def _reason_msg(self, robot: int, reason: str) -> str:
        """Why the INDEXER didn't feed. There are exactly two of these on the real robot
        (ContinuousShooter.java:115-120) plus the sim-only manual-fire seam; anything else
        arriving here is a bug, and says so rather than borrowing another reason's copy."""
        if reason == "spinup":
            return "holding fire — shooter still spinning up; give it a moment"
        if reason == "aim":
            return "holding fire — turret still slewing; stop whipping the chassis to let it settle"
        if reason == "manual" and self.fire_key:
            return f"ball ready at the shooter: hold {self.fire_key} to fire"
        if reason == "manual":
            return "ball ready at the shooter — press the trigger (manual_fire is on)"
        return f"holding fire — {reason}"

    def _miss_msg(self, long_m: float, left_m: float) -> str:
        """Where the ball actually crossed the hub opening's plane, in plain words.

        These report the MEASUREMENT and nothing else: the numbers come off the ball's own
        trajectory, so the driver is told what the shot did rather than a cause someone
        guessed at afterwards. The only one that names a cause is the ball that never
        climbed to the opening at all, where low exit speed is the only thing that can do
        it."""
        if not math.isfinite(long_m):
            return "the ball never got up to the hub opening — the wheels were short of speed"
        if math.hypot(long_m, left_m) < self._opening:
            return "the ball hit the hub on the way in: it came in too low"
        if abs(long_m) >= abs(left_m):
            return f"missed {abs(long_m):.1f} m {'long' if long_m > 0 else 'short'} of the hub"
        return f"missed {abs(left_m):.1f} m {'left' if left_m > 0 else 'right'} of the hub"

    def _zone_msg(self, robot: int) -> str:
        """G407 (manual p65): the ball went in, but the bumpers weren't in the alliance zone,
        so it doesn't count. The robot did NOT refuse the shot — the real one never does."""
        a = self._alliance_names[robot] if robot < len(self._alliance_names) else "blue"
        side = "LEFT" if a == "blue" else "RIGHT"
        return f"that one doesn't count (G407) — shoot from inside YOUR {a.upper()} zone, {side}"

    @staticmethod
    def _hub_inactive(state, alliance_idx: int) -> bool:
        """Whether ``alliance_idx``'s hub is INACTIVE right now: the reason a legal shot didn't
        score. Reads the MATCH block's hub_active, or its hub_status (4 INACTIVE); a state with
        neither counts as active."""
        match_block = getattr(state, "match", None)
        active = getattr(match_block, "hub_active", None)
        if active is not None and alliance_idx < len(active):
            return not bool(active[alliance_idx])
        status = getattr(match_block, "hub_status", None)
        if status is None or alliance_idx >= len(status):
            return False
        return int(status[alliance_idx]) == 4

    def consume(self, events, state, now: float) -> None:
        """Digest this tick's sim events (call once per tick, after ``sim.step``)."""
        for ev in events:
            kind = getattr(ev, "kind", None)
            mine = int(getattr(ev, "robot", -1)) in self._feedback_robots
            # HELD: the indexer didn't feed this tick. data is (reason,).
            if kind == "HELD":
                if mine and ev.data and (self.told is None or ev.data[0] == "manual"):
                    self._msg = self._reason_msg(int(ev.robot), str(ev.data[0]))
                    self._msg_until = now + self._MSG_SECS
            elif kind == "MISSED":
                # The ball came down without going in. data is (ball, long_m, left_m).
                self._tracers.pop(int(ev.data[0]), None)
                self._fired_by.pop(int(ev.data[0]), None)
                if mine and len(ev.data) >= 3:
                    self._msg = self._miss = self._miss_msg(float(ev.data[1]), float(ev.data[2]))
                    self._msg_until = now + self._MSG_SECS
            elif kind == "FOUL_G407":
                if mine:
                    self._msg = self._zone_msg(int(ev.robot))
                    self._msg_until = now + self._MSG_SECS
            elif kind == "FIRED":
                x = float(state.robot_pose[ev.robot, 0])
                y = float(state.robot_pose[ev.robot, 1])
                self._flashes.append((x, y, now + self._FLASH_SECS))
                # No tracer: the ball is a real object on a real arc now, and the top-down
                # view draws it. A synthetic dot sliding robot->hub in a straight line was
                # the thing that made shots look like they floated.
                if ev.data and int(ev.robot) in self._feedback_robots:
                    self._fired_by[int(ev.data[0])] = int(ev.robot)
            elif kind == "ARRIVAL" and len(ev.data) >= 3:  # (ball, "R"/"B", scored)
                ball = int(ev.data[0])
                self._tracers.pop(ball, None)
                idx = 0 if str(ev.data[1]) == "R" else 1
                self._hub_until[idx] = now + self._HUB_SECS
                if bool(ev.data[2]):
                    self._score_until[idx] = now + self._SCORE_SECS
                else:
                    # The ball WENT IN and still didn't score. Only two things do that: the
                    # hub isn't active this shift (manual p44), or G407 — and G407 already
                    # gets its own message off the foul event, so this is the hub case.
                    robot = self._fired_by.pop(ball, None)
                    dead = self.told is None and self._hub_inactive(state, idx)
                    if robot is not None and dead:
                        self._msg = self._inactive_hub_msg()
                        self._msg_until = now + self._MSG_SECS
                self._fired_by.pop(ball, None)

    def tell(self, state, pulled: bool, running: bool) -> None:
        self._line = self.told.line(state, pulled, running)
        if self._msg == self._miss and (self._line or "").startswith("HOLDING"):
            self._msg_until = -1.0

    def snapshot(self, now: float, tick: int) -> dict:
        """The shot-feedback fields for this frame's HudOverlayState (all world-space)."""
        self._flashes = [f for f in self._flashes if f[2] > now]
        flashes = tuple(
            (x, y, 1.0 - max(exp - now, 0.0) / self._FLASH_SECS) for (x, y, exp) in self._flashes
        )
        tracers = []
        for (x0, y0, x1, y1, t0, t1) in self._tracers.values():
            frac = min(max((tick - t0) / max(t1 - t0, 1), 0.0), 1.0)
            tracers.append(
                (x0 + (x1 - x0) * frac, y0 + (y1 - y0) * frac, 4.0 * frac * (1.0 - frac))
            )
        hub_pulses = []
        for idx, name in ((0, "red"), (1, "blue")):
            if self._hub_until[idx] > now:
                hx, hy = self._hub_xy[name]
                hub_pulses.append((hx, hy, (self._hub_until[idx] - now) / self._HUB_SECS, idx))
        return {
            "shot_msg": self._msg if self._msg_until > now else self._line,
            "muzzle_flashes": flashes,
            "tracers": tuple(tracers),
            "hub_pulses": tuple(hub_pulses),
            "score_pulse": (self._score_until[0] > now, self._score_until[1] > now),
        }


class AppUxState:
    """App-side UX view-state driver (build UX pass). Turns wall-clock time + key toggles
    into the immutable :class:`~pwrdrive.render.hud.HudOverlayState` the HUD draws.

    Owns, in app-space (never in the sim):
      * the PRE-MATCH / MATCH-OVER hint *pulse* (a 1 Hz triangle wave),
      * the TELEOP go-*flash* (shown ~2 s after AUTO->TELEOP is first seen),
      * the *help* overlay toggle + the first-launch auto-show (first ``first_run_secs``),
      * a small stack of transient UX *toasts* (C-unavailable, mesh-fallback) that age out.

    Kept display-free of pygame so it's unit-testable headless (see tests/test_ux_app.py).
    """

    _FLASH_SECS = 2.0
    _TOAST_SECS = 4.0

    def __init__(
        self,
        *,
        feeds_available: bool,
        first_run_secs: float = 5.0,
        auton_name: str | None = None,
        strict_auto: bool = True,
        auto_human: bool = False,
        practice_drive: bool = True,
    ) -> None:
        self.feeds_available = feeds_available
        self._practice_drive = practice_drive
        self._auton_name = auton_name  # robot0's auton routine (shown in the AUTO banner).
        self._strict_auto = strict_auto  # FMS-parity AUTO lockout vs sandbox driving.
        self._auto_human = auto_human  # robot0 is human-driven through AUTO (sandbox).
        self._first_run_secs = first_run_secs
        self.help_visible = True  # first launch: overlay up until a key or the timeout.
        self._help_forced_off = False  # user pressed a key -> stop auto-showing.
        self._prev_match_state = 0
        self._teleop_flash_until = 0.0
        self._toasts: list[tuple[str, float]] = []  # (msg, expiry_wall_time)
        self.standing: str | None = None  # shown under the toasts for as long as it is set
        self.fire_key: str | None = None

    def toast(self, msg: str, now: float) -> None:
        """Push a transient UX toast (deduped against the current tail)."""
        if not self._toasts or self._toasts[-1][0] != msg:
            self._toasts.append((msg, now + self._TOAST_SECS))

    def on_key(self, now: float, *, toggle_help: bool) -> None:
        """Register a keypress this tick. H/? toggles the overlay explicitly; any OTHER
        key dismisses the first-launch auto-help (so the first thing you do gets you into
        the sim). Once a key is seen, the auto-show timer no longer governs the overlay —
        it's user-controlled from here on."""
        self._help_forced_off = True
        if toggle_help:
            self.help_visible = not self.help_visible
        else:
            # A non-help keypress dismisses the (auto-shown) help immediately.
            self.help_visible = False

    def observe(self, match_state: int, now: float) -> None:
        """Advance time-based state: detect the AUTO->TELEOP edge (arming the go-flash)
        and expire the first-launch auto-help window."""
        if self._prev_match_state == 1 and match_state == 2:
            self._teleop_flash_until = now + self._FLASH_SECS
        self._prev_match_state = match_state
        if not self._help_forced_off and now >= self._first_run_secs:
            self.help_visible = False

    def overlay(self, now: float, shots: dict | None = None, you_markers: tuple = ()):
        """Build the immutable HudOverlayState for this frame. ``shots`` (optional) is a
        :meth:`ShotFeedback.snapshot` dict merged into the overlay's shot-feedback fields.
        ``you_markers`` is ((x, y, alliance_idx), ...) for the human-driven robot(s), drawn
        as find-your-robot chevrons."""
        from pwrdrive.render.hud import HudOverlayState

        # 1 Hz triangle wave in [0, 1] for the hint pulse (no easing lib needed).
        pulse = abs(((now % 1.0) * 2.0) - 1.0)
        self._toasts = [(m, exp) for (m, exp) in self._toasts if exp > now]
        return HudOverlayState(
            pulse=pulse,
            teleop_flash=now < self._teleop_flash_until,
            help_visible=self.help_visible,
            feeds_available=self.feeds_available,
            toasts=(
                *(m for (m, _) in self._toasts[-4:]),
                *([self.standing] if self.standing else []),
            ),
            auton_name=self._auton_name,
            strict_auto=self._strict_auto,
            auto_human=self._auto_human,
            practice_drive=self._practice_drive,
            fire_key=self.fire_key,
            you_markers=tuple(you_markers),
            **(shots or {}),
        )


def _paint_first_frame(
    sim, config, screen, *, alliance_names, labels, toasts, ux, td_w, view="topdown"
) -> None:
    """Render one main-view + HUD frame synchronously and blit+flip it, so the window shows
    the field immediately instead of a black hole while the render pipeline warms up (fix
    item 13). Uses the same renderers as the headless path, constructed + used + closed on
    THIS (main) thread. Never raises — a first-paint failure must not crash the app; the
    pipeline's frames take over within a couple of ticks regardless."""
    import pygame

    try:
        from pwrdrive.core.model import load_field
        from pwrdrive.render.hud import HudRenderer

        renderer = _make_view_renderer(sim, config, view)
        try:
            fd = load_field(config.field_file)
            hud = HudRenderer(field_length=fd.length, field_width=fd.width,
                              margin=config.render.margin, world_marks=view != "driver")
            rgb = renderer.render()
            overlay = ux.overlay(0.0)
            surf = hud.render_surface(
                rgb, sim.state(), alliance_names, list(labels), list(toasts), overlay
            )
        finally:
            renderer.close()
        screen.blit(surf, (0, 0))
        # Dark the feed-panel column (if any) so it isn't left uninitialized on first paint.
        win_w = screen.get_size()[0]
        if win_w > td_w:
            screen.fill((6, 7, 10), (td_w, 0, win_w - td_w, screen.get_size()[1]))
        pygame.display.flip()
    except Exception as exc:  # noqa: BLE001 (first paint is best-effort; never crash)
        print(f"note: first-frame paint skipped ({exc})")


def _make_frame_export(sim, config: Config, *, out_dir, feed_robot: int | None):
    """Build a perception FrameExport + LocalDirSink for ``--cameras-export`` (Wave C), or
    None if the flag was absent or no camera-configured robot exists.

    Additive + observation-only: the returned export attaches a paced worker onto the
    render pipeline's snapshot bus (the same qpos snapshots the display feeds consume), so
    it never touches the physics loop or determinism. ``out_dir`` None -> the flag was not
    passed. Never crashes the app on a setup failure — perception export is optional."""
    if out_dir is None or feed_robot is None:
        return None, None
    try:
        import tempfile as _tempfile

        from pwrdrive.perception import FrameExport, FrameExportConfig, LocalDirSink

        dest = Path(out_dir) if out_dir else Path(_tempfile.mkdtemp(prefix="pwrdrive_cams_"))
        sink = LocalDirSink(dest, jpeg_quality=90)
        export = FrameExport(
            sim=sim,
            sink=sink,
            config=FrameExportConfig(rate_hz=30.0, robot=feed_robot, jpeg_quality=90),
        )
        print(f"note: camera export -> {dest} (4 cams @30fps, real distortion)")
        return export, dest
    except Exception as exc:  # noqa: BLE001 (perception export is optional; never crash)
        print(f"note: camera export failed to start ({exc}); continuing without it")
        return None, None


def _make_perception_stack(sim, *, nt_port: int | None):
    """Build + start the full perception-in-the-loop stack for ``--perception`` (plan §5).

    Wires the frame bridge (FrameExport → TCP → in-VM receivers → the REAL april-server),
    the ~50 Hz ``robot/odometry`` publisher (the DRIFTING fake-robot estimate, never sim
    truth), the ``pos-extrapolator/robot-position`` subscriber, and the fake-robot NT4
    server with ``Global/pose`` fed by the real EKF. Returns the started stack, or None
    with a note when the emulated Pi network is unreachable — perception is optional and
    must never take down the sandbox."""
    try:
        from pwrdrive.perception.orchestrator import PerceptionStack, PerceptionStackConfig

        stack = PerceptionStack(sim, PerceptionStackConfig(nt_port=nt_port))
        stack.start()
        print(
            "note: perception loop up — frames → emulated Pis (april-server), odometry → "
            "pi-main EKF, Global/pose ← pos-extrapolator (watch it in AdvantageScope)"
        )
        return stack
    except Exception as exc:  # noqa: BLE001 (perception is optional; never crash the app)
        print(f"note: perception stack failed to start ({exc}); continuing without it")
        return None


def run_windowed(
    config: Config,
    *,
    auto_start: bool = False,
    record_path: Path | None = None,
    mesh_notice: str | None = None,
    nt: bool = False,
    nt_port: int | None = None,
    cameras_export: str | None = None,
    perception: bool = False,
    view: str = "topdown",
    pads: bool = True,
    stick: StickReader | None = None,
    dash: bool = False,
    fsd: bool = False,
    strategist: Path | None = None,
    robots_truth: bool = False,
) -> None:
    """Realtime 50 Hz loop with a pygame window: poll input, step physics, publish a
    state snapshot, blit the newest rendered frames.

    Rendering is OUT of the physics hot path (DESIGN §5): the top-down view (+HUD) and
    the four camera feeds render on worker threads from immutable qpos snapshots
    (``pwrdrive.render.pipeline``), each pacing itself to a best-effort target rate
    (``render.fps`` / ``render.feed_fps``). This loop never waits on a renderer — it
    steps physics on the 50 Hz clock, publishes the snapshot (an O(qpos) copy), and
    blits whatever finished frames are newest (keeping the previous frame when a
    renderer hasn't caught up). A slow or stalled renderer costs display freshness,
    never physics cadence or determinism.

    Keys: WASD translate, Q/E rotate, SPACE intake, X extake, F shoot, M start match,
    ESC quits; with a flightstick or `fsd` the driver's balls wait for its A or for F; with `fsd`
    T self-driving on / off, which starts on if practice driving is
    allowed before the match. HID game controllers
    hot-plug live (DESIGN §4): the app owns pygame video;
    the ControllerManager owns the joystick subsystem and assigns pads to `human:pad<n>`
    robot slots, falling a robot back to idle while its pad is unplugged and back to the
    pad when it returns. Full-field top-down view is the default framing; ``view="driver"``
    swaps it for the fixed driver-station perspective (and drops the camera-feed panel — a
    driver has no such panel). If `auto_start`, the match begins immediately."""
    import pygame

    from pwrdrive.control.hid import PygameJoystickBackend
    from pwrdrive.control.keyboard import KeyboardSource
    from pwrdrive.core.model import load_field
    from pwrdrive.render.pipeline import RenderPipeline

    by_trigger = fsd or stick is not None
    if by_trigger:
        ours = next((i for i, e in enumerate(config.robots)
                     if e.control == ControlSourceKind.HUMAN), None)  # fmt: skip
        shooting = config.shooting.model_copy(update={"manual_fire": True, "legal_robot": ours})
        config = config.model_copy(update={"shooting": shooting})
    visual = _try_build_visual(config)

    # Camera feeds (build step 5): rendered by the pipeline's feed workers for the first
    # camera-configured robot. Only available when meshes/cameras are present. The driver
    # view has no feed panel (a driver sees the field, not the robot's cameras), but
    # `feed_robot` still drives the perception export, which is independent of the panel.
    feed_robots = list(config.camera_robots) if visual is not None else []
    feed_robot = feed_robots[0] if feed_robots else None
    panel_robot = None if view == "driver" else feed_robot
    panel_w = config.render.feed_panel_width if panel_robot is not None else 0
    show_feeds = panel_robot is not None and config.render.feeds_on

    # Video + fonts ONLY. pygame.init() also brings up SDL's joystick subsystem, whose
    # macOS HIDAPI driver enumerates devices through IOKit and blocks indefinitely when
    # nothing is pumping the Cocoa run loop — which at this point nothing is. Pads come up
    # in PygameJoystickBackend.init() below, once set_mode has given SDL a real window.
    pygame.display.init()  # app owns video/display init (DESIGN §3.0)
    pygame.font.init()
    # Fit the window to the ACTUAL display BEFORE the model is compiled (the render size
    # feeds the MJCF offscreen buffer + ortho camera). The default 1600x900 + 320 feed
    # panel = 1920 px wide — wider than a MacBook display, so macOS cropped the field's
    # left/right edges in the first real session. The feed panel column is reserved
    # whenever feeds are AVAILABLE (C can open it mid-run).
    config, fit_notice = _fit_window_to_display(config, panel_w)
    sim = Sim(config, visual=visual)
    state = sim.reset(config.seed)
    td_w, td_h = config.render.width, config.render.height

    human_robots = [i for i, e in enumerate(config.robots) if e.control == ControlSourceKind.HUMAN]
    # What there is to compile, on the first run ever, is compiled before there is a window.
    import pwrdrive.render.hud  # noqa: F401

    self_driving = None
    if fsd and human_robots:
        from pwrdrive.fsd.switch import Switch

        if strategist is None:
            self_driving = Switch(sim, human_robots[0])
        else:
            from pwrdrive.fsd.strategist import Strategist

            print("strategist v4: loading; the first start compiles for minutes", flush=True)
            v4 = Strategist(strategist)
            self_driving = Switch(sim, human_robots[0], v4)
            self_driving.said += v4.said
        self_driving.warm_up(state)
    if config.others.strength:
        Crew(config, config.seed)

    screen = pygame.display.set_mode((td_w + (panel_w if show_feeds else 0), td_h))
    pygame.display.set_caption("PWRDrive")

    # Turn the run loop once before ANY joystick call. Constructing the ControllerManager
    # below calls backend.init() -> pygame.joystick.init(), which is this process's first
    # IOKit HID enumeration; on macOS that blocks forever unless the Cocoa run loop is
    # turning. The window exists now, so this pump is a real run-loop turn.
    pygame.event.pump()

    # HID controller manager (joystick subsystem only). Built even with no pads present:
    # it services hot-plug so pads plugged in mid-session get picked up.
    # The flightstick is a joystick to SDL too, so with it no pad code may start.
    slot_map = _pad_slot_map(config) if pads and stick is None else {}
    backend = PygameJoystickBackend()
    manager = (
        ControllerManager(
            config.robot_params,
            slot_map,
            backend,
            stick_layout=str(config.controls.stick_layout.value),
        )
        if slot_map
        else None
    )
    if manager is not None:
        # Bind the pads that were already plugged in at launch. SDL posts their
        # JOYDEVICEADDED during joystick init, so pump once more to let those reach us;
        # bind_present_pads() (inside process_events) covers the case where they do not,
        # which is the case that used to leave a plugged-in pad unbound.
        pygame.event.pump()
        backend.ingest_pygame_events(
            pygame.event.get([pygame.JOYDEVICEADDED, pygame.JOYDEVICEREMOVED])
        )
        manager.process_events()

    keyboard = KeyboardSource(config.robot_params)
    red = _driver_alliance(config) == "red"
    flightstick = (
        FlightstickSource(config.robot_params, stick, red=red, fallback=keyboard)
        if stick is not None
        else None
    )
    sources = _build_sources(config, keyboard=flightstick or keyboard, manager=manager)
    auton_sources = _build_auton_sources(config)
    # Sandbox AUTO driving (DESIGN §4): with strict_auto_lockout off, human-driven robots
    # keep their input through AUTO; others still run their auton. Recomputed when
    # hot-plug rebuilds the source list.
    auto_human = _auto_human_drive_mask(config, sources)
    toasts: list[str] = []
    if manager is not None:
        toasts.extend(manager.drain_messages())

    # App-side UX view-state (phase banners, help overlay, toasts). All HUD text is drawn
    # by the HUD worker under FONT_LOCK; the main thread renders none itself.
    ux = AppUxState(
        feeds_available=panel_robot is not None,
        auton_name=_primary_auton_name(config),
        strict_auto=config.match.strict_auto_lockout,
        auto_human=bool(auto_human and auto_human[0]),
        practice_drive=config.match.practice_drive,
    )
    # Human-driven robot indices (keyboard/pad). Used for the shot-feedback attribution AND
    # the "YOU" find-your-robot chevron drawn over each of them (reviewer: nothing said which
    # robot was yours). Alliance index per robot for the chevron tint.
    alliance_names = sim.robot_alliance_names
    you_idx = [(i, 0 if alliance_names[i] == "red" else 1) for i in human_robots]

    # Shot feedback (never silent again): refusal reasons, muzzle flashes, tracers, hub
    # pulses — sourced from the sim's shooting event stream each tick.
    shots = ShotFeedback(
        load_field(config.field_file),
        sim.robot_alliance_names,
        human_robots,
    )
    trigger = None
    if self_driving is not None:
        trigger = self_driving.trigger
    elif by_trigger and human_robots:
        from pwrdrive.fakerobot.dash_feed import drive_state

        trigger = Trigger(config, human_robots[0])
    if trigger is not None:
        from pwrdrive.app.shooter_line import ShooterLine

        shots.told = ShooterLine(sim, trigger.robot)
    t_start = pygame.time.get_ticks() / 1000.0
    _print_control_summary(config, sources, manager)
    if manager is not None:
        _print_control_map(manager)
    elif flightstick is not None:
        print("\n".join(control_map_lines(red, fsd=self_driving is not None)))
    elif not pads:
        print("note: controllers disabled (--no-pad); the keyboard drives")
    if mesh_notice is not None:
        print(f"note: {_MESH_FALLBACK_CONSOLE}")
        ux.toast(mesh_notice, 0.0)
    if fit_notice is not None:
        print(f"note: {fit_notice}")

    def _resize_window():
        pw = panel_w if show_feeds else 0
        return pygame.display.set_mode((td_w + pw, td_h))

    if auto_start:
        sim.start_match()

    if self_driving is not None and config.match.practice_drive:
        self_driving.toggle()

    labels = _source_labels(config, sources, manager)
    # Decoupled render pipeline: top-down + HUD worker, 2 feed workers, panel compositor.
    # Started before the first step; the model copy it takes predates any fuel parking.
    pipeline = RenderPipeline(
        sim,
        feed_robot=panel_robot,
        labels=labels,
        view=view,
        driver_alliance=_driver_alliance(config),
    )
    pipeline.set_feeds_enabled(show_feeds)

    # Perception-in-the-loop (plan §5, `--perception`): the FULL stack — frame bridge to
    # the emulated Pis' REAL april-servers, odometry publisher, extrapolator pose
    # subscriber, NT server with Global/pose live. Its export worker rides this pipeline's
    # snapshot bus exactly like --cameras-export; observation-only either way.
    perception_stack = (
        _make_perception_stack(sim, nt_port=nt_port)
        if (perception and feed_robot is not None)
        else None
    )
    if perception and feed_robot is None:
        print("note: --perception needs camera meshes (run `make assets`); skipping")

    # Perception frame export (Wave C): a paced worker on the pipeline's snapshot bus that
    # renders robot0's 4 cameras at the REAL distortion and hands them to a FrameSink.
    # Attached BEFORE start() so it comes up with the other workers; observation-only.
    if perception_stack is not None:
        export_worker = perception_stack.attach(pipeline)
    else:
        frame_export, _cams_dir = _make_frame_export(
            sim, config, out_dir=cameras_export, feed_robot=feed_robot
        )
        export_worker = frame_export.attach(pipeline) if frame_export is not None else None

    pipeline.start()
    if export_worker is not None:
        export_worker.start()

    recorder = _make_recorder(config, record_path)
    # Fake-robot NT4 server (observability half): publishes Sim state as a fake 4765 robot
    # for AdvantageScope / the dashboard. Off the hot path; determinism-neutral. When the
    # perception stack is up IT owns the NT server (so Global/pose is fed by the real EKF).
    nt_server = _make_nt_server(
        sim, enabled=nt and perception_stack is None, port=nt_port, dash=dash,
        driver=self_driving, robots_truth=robots_truth,
    )
    next_status = _PERCEPTION_STATUS_SECS  # wall-clock status-line cadence (--perception)

    # Immediate first paint (fix item 13): the window is black for the ~1-2 s the render
    # pipeline takes to spin up its worker threads + GL contexts and land the first frame.
    # Paint one top-down + HUD frame SYNCHRONOUSLY on the main thread right now (the same
    # renderers the headless path uses on the main thread — GL contexts are thread-bound at
    # creation, so this transient renderer is created and used here, then closed) so the
    # driver sees the field (with the auto-shown help overlay) from frame 0, never a black
    # hole. Best-effort: any failure just leaves the pre-loop black frame (never crashes).
    _paint_first_frame(sim, config, screen, alliance_names=sim.robot_alliance_names,
                       labels=labels, toasts=toasts, ux=ux, td_w=td_w, view=view)

    td_surf = None  # last blitted frames, kept while renderers catch up
    panel_surf = None
    running = True
    frame_i = 0
    collector.settle()
    pacer = Pacer()
    try:
        while running:
            now = pygame.time.get_ticks() / 1000.0 - t_start
            events = pygame.event.get()
            for event in events:
                if event.type == pygame.QUIT or (
                    event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                ):
                    running = False
                elif event.type == pygame.KEYDOWN:
                    key = event.key
                    # Any keypress dismisses the first-launch auto-help; H/? toggles it.
                    ux.on_key(
                        now,
                        toggle_help=key in (pygame.K_h, pygame.K_QUESTION, pygame.K_SLASH),
                    )
                    if key == pygame.K_m:
                        # Start the match, or — once it's over — reset+restart in one press
                        # (start_match no-ops post-match, so re-arm via a fresh reset first).
                        if state.match.match_state == 3:  # POST-MATCH
                            state = sim.reset(config.seed)
                            _reset_scripts([*sources, *auton_sources])
                            shots.reset()
                            if self_driving is not None:
                                self_driving.reset()
                            elif trigger is not None:
                                trigger.reset()
                            collector.settle()
                        sim.start_match()
                    elif key == pygame.K_r:
                        # Full reset: reseed back to PRE-MATCH (re-arms M). Deterministic —
                        # same seed+config reproduces the run bit-for-bit (DESIGN §3.1).
                        state = sim.reset(config.seed)
                        _reset_scripts([*sources, *auton_sources])
                        shots.reset()
                        if self_driving is not None:
                            self_driving.reset()
                        elif trigger is not None:
                            trigger.reset()
                        collector.settle()
                    elif key == pygame.K_t and self_driving is not None:
                        self_driving.toggle()
                    elif key == pygame.K_c:
                        if panel_robot is not None:
                            # Toggle the camera-feed side panel (step 5 deliverable 5); the
                            # window shrinks/grows to fit and the idle feed workers return
                            # their GL budget to the top-down view.
                            show_feeds = not show_feeds
                            pipeline.set_feeds_enabled(show_feeds)
                            screen = _resize_window()
                        else:
                            # Feeds unavailable — explain WHY + the remedy instead of a
                            # silent no-op (UX deliverable 2b). In the driver view that
                            # reason is the view itself, not missing meshes.
                            ux.toast(
                                _DRIVER_NO_FEEDS_TOAST if view == "driver"
                                else _MESH_FALLBACK_TOAST,
                                now,
                            )

            # Hot-plug: hand joystick add/remove events to the manager, then rebuild the
            # source list if the connection set changed (a pad appearing/disappearing swaps
            # a robot between its HidSource and idle/keyboard-fallback). Cheap: rebuild
            # only on change.
            if manager is not None:
                backend.ingest_pygame_events(events)
                before = manager.connection_status()
                manager.process_events()
                new_msgs = manager.drain_messages()
                if new_msgs:
                    toasts.extend(new_msgs)
                    if manager.connection_status() != before:
                        sources = _build_sources(config, keyboard=keyboard, manager=manager)
                        auto_human = _auto_human_drive_mask(config, sources)
            labels = _source_labels(config, sources, manager)
            if flightstick is not None:
                ux.standing = _STICK_LOST_TOAST if flightstick.lost else None

            controls = _controls_from_sources(
                sources, state, config.num_robots, auton_sources, auto_human
            )
            if self_driving is not None:
                self_driving.apply(controls, state, sources[self_driving.robot])
                for line in self_driving.said:
                    print(line, flush=True)
                    ux.toast(line, now)
                self_driving.said.clear()
            elif trigger is not None:
                base = drive_state(
                    int(state.match.match_state),
                    auto_human[trigger.robot],
                    config.match.practice_drive,
                )
                trigger.apply(controls, state, base)
            if trigger is not None:
                ux.fire_key = shots.fire_key = _fire_key(sources[trigger.robot])
                if ux.standing != _STICK_LOST_TOAST:
                    hint = _REFUSED_TOAST.format(ux.fire_key)
                    ux.standing = hint if trigger.refused else None
            state = sim.step(controls)
            if self_driving is not None:
                self_driving.settle(state)
            recorder.record(frame_i, state, controls, sim.last_events)
            if nt_server is not None:
                nt_server.publish(state, human_in_auto=auto_human)
            if perception_stack is not None:
                perception_stack.on_tick(state)  # odometry publish + NT (O(1), never blocks)
                if now >= next_status:
                    print(perception_stack.status_line(), flush=True)
                    next_status = now + _PERCEPTION_STATUS_SECS

            # Advance the UX view-state (TELEOP-flash edge, help auto-hide) + digest this
            # tick's shot events, then build the overlay for this frame.
            ux.observe(int(state.match.match_state), now)
            shot_events = sim.last_events
            if self_driving is not None and self_driving.engaged:
                shot_events = [e for e in shot_events if tuple(e.data) != ("manual",)]
            shots.consume(shot_events, state, now)
            if trigger is not None:
                driven = self_driving is not None and self_driving.engaged
                pulled = bool(controls.intake_active[trigger.robot] if driven
                              else controls.shoot[trigger.robot])  # fmt: skip
                shots.tell(state, pulled, driven or trigger.running)
            you_markers = tuple(
                (float(state.robot_pose[i, 0]), float(state.robot_pose[i, 1]), a)
                for i, a in you_idx
            )
            marks = shots.snapshot(now, state.tick)
            if self_driving is not None:
                marks |= self_driving.overlay(state)
            you_markers = marks.pop("you_markers", you_markers)
            overlay = ux.overlay(now, shots=marks, you_markers=you_markers)

            # Publish this tick's snapshot; the workers render it (or skip it) on their
            # own clocks. Never blocks. A dead worker fails loud, not black.
            pipeline.publish(state, labels=labels, toasts=toasts, overlay=overlay)
            pipeline.check_health()

            # Frames arrive as pygame Surfaces; one that is not in the window's format is converted
            # once per NEW frame, which makes the 50 Hz re-blits of a cached frame cheap.
            pkt = pipeline.topdown_frames.take()
            if pkt is not None:
                td_surf = _for_window(pkt.payload, screen)
            if td_surf is not None:
                screen.blit(td_surf, (0, 0))

            # The help overlay is modal: it dims the whole field and must be the topmost
            # thing on screen. The top-down worker draws it over the td_w x td_h surface, but
            # the feeds panel is a separate blit to the RIGHT of it — so while help is up we
            # suppress the panel (and paint its column dark) instead of letting it occlude the
            # overlay (fix item 3). We still drain the panel mailbox so it doesn't back up.
            help_up = overlay is not None and overlay.help_visible
            if show_feeds:
                ppkt = pipeline.panel_frames.take()
                if ppkt is not None:
                    panel_surf = _for_window(ppkt.payload, screen)
                if help_up:
                    screen.fill((6, 7, 10), (td_w, 0, panel_w, td_h))
                elif panel_surf is not None:
                    screen.blit(panel_surf, (td_w, 0))

            # (Match-phase prompts, help overlay, and the "H = help" corner hint are drawn
            # by the HUD worker via the overlay — no main-thread SDL_ttf here.)

            pygame.display.flip()
            pacer.tick(TICK_HZ)
            frame_i += 1
    finally:
        collector.release()
        recorder.close()
        if nt_server is not None:
            nt_server.close()
        if export_worker is not None:
            export_worker.stop()
        if perception_stack is not None:
            perception_stack.close()
        pipeline.close()
        pygame.quit()


def _for_window(surf, screen):
    same = surf.get_bitsize() == screen.get_bitsize() and surf.get_masks() == screen.get_masks()
    return surf if same and not surf.get_flags() else surf.convert()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pwrdrive", description="PWRDrive FRC simulator")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="run the sandbox")
    run_p.add_argument("--config", type=Path, default=None, help="config TOML path")
    run_p.add_argument("--frames", type=int, default=None, help="dry-run: step N ticks then exit")
    run_p.add_argument(
        "--headless", action="store_true", help="no window; save PNG frames (with --frames)"
    )
    run_p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output dir for headless frames (default: a temp dir)",
    )
    run_p.add_argument(
        "--view",
        choices=("topdown", "driver"),
        default="topdown",
        help="main view: full-field top-down (default), or the fixed driver-station "
        "perspective from the centre of your alliance wall (no feed panel)",
    )
    run_p.add_argument(
        "--no-pad",
        action="store_true",
        help="ignore game controllers; drive from the keyboard (PWRDRIVE_NO_JOYSTICK=1 "
        "goes further and skips SDL joystick init entirely)",
    )
    run_p.add_argument(
        "--flightstick",
        action="store_true",
        help="drive with the flightstick (10f5:7055, PC mode), read only and shared; the "
        "keyboard drives until it is found, and game controllers are ignored",
    )
    run_p.add_argument(
        "--fsd",
        action="store_true",
        help="our robot can drive itself: T, or two presses of the flightstick's trim wheel, "
        "turn it on, T or one press off, and driving takes over. With no --config the match "
        "starts at once with it on, among five other robots (configs/fsd.toml); a config with "
        "match.practice_drive = false waits for M and for you",
    )
    run_p.add_argument(
        "--strategist",
        choices=("v4",),
        help="with --fsd, the learned strategist drives instead of the hand-written planner. "
        "configs/battleroom-v4.toml is the field and robot it was tested with",
    )
    run_p.add_argument(
        "--strategist-files",
        type=Path,
        metavar="DIR",
        help="the folder with its policy.npz and driver.npz, which are not published "
        "(default: ~/.local/share/pwrdrive/strategist/v4)",
    )
    run_p.add_argument(
        "--others",
        type=float,
        metavar="STRENGTH",
        help="how well the other robots play, from 0 (nearly idle) to 1 (strong), instead of "
        "the config's others.strength",
    )
    run_p.add_argument(
        "--auto-start",
        action="store_true",
        help="start the match immediately at reset (skip the M-key PRE_MATCH gate)",
    )
    run_p.add_argument(
        "--practice",
        action="store_true",
        help="drive freely before the match, also with a config that says "
        "match.practice_drive = false",
    )
    run_p.add_argument(
        "--record",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help="record the session to a Parquet trio (DESIGN §6); optional PATH, else "
        "sessions/<timestamp>_<seed>.parquet",
    )
    # --nt: start the fake-robot NT4 server (pwrdrive/fakerobot) so AdvantageScope / the
    # dashboard can connect to localhost and see live match+robot telemetry as if from a
    # real 4765 robot. Additive + off the physics hot path (determinism unaffected).
    run_p.add_argument(
        "--nt",
        action="store_true",
        help="start the fake-robot NT4 server (localhost:5810) publishing Sim state as a "
        "fake 4765 robot for AdvantageScope / the dashboard",
    )
    run_p.add_argument(
        "--nt-port",
        type=int,
        default=None,
        metavar="PORT",
        help="NT4 server port for --nt (default 5810)",
    )
    run_p.add_argument(
        "--dash",
        action="store_true",
        help="also publish the team dashboard's /dash topics (dash/1.2) on that server: our "
        "robot's true pose and drive state, the match clock and the other robots as our cameras "
        "and tracker see them (implies --nt)",
    )
    run_p.add_argument(
        "--robots-truth",
        action="store_true",
        help="debug: with --dash, list the other robots exactly where they are",
    )
    # --cameras-export: start the perception-in-the-loop sim-side camera export
    # (pwrdrive/perception, Wave C). Renders robot0's 4 cameras at the REAL intrinsics +
    # lens distortion and writes distorted JPEGs to a debug dir (the infra feeder adapts
    # onto the same FrameSink for the live transport). Additive + observation-only: the
    # export consumes render-pipeline qpos snapshots on its own worker thread, so sim
    # determinism is unaffected whether it runs or not.
    run_p.add_argument(
        "--cameras-export",
        nargs="?",
        const="",
        default=None,
        metavar="DIR",
        help="export robot0's 4 cameras (real distortion, 30 fps) to DIR as JPEGs for the "
        "perception feeder; optional DIR, else a temp dir",
    )
    # --perception: the FULL perception-in-the-loop stack (perception_plan.md §5): --nt +
    # camera export bridged to the emulated Pis' REAL april-servers + robot/odometry
    # publisher (drifting estimate) + pos-extrapolator pose subscriber -> Global/pose.
    # Requires the emulated Pi network (infra/pis) to be up. With --headless --frames N it
    # runs the scripted real-time session instead (tests / CI).
    run_p.add_argument(
        "--perception",
        action="store_true",
        help="close the perception loop against the emulated Pi network: stream the 4 "
        "cameras to the REAL april-servers, publish robot/odometry (drifting estimate), "
        "subscribe the real pos-extrapolator pose onto NT Global/pose (implies --nt)",
    )

    # `pwrdrive replay <file>` — scrub a recorded session (DESIGN §6 deliverable 4).
    replay_p = sub.add_parser("replay", help="scrub a recorded session (top-down + HUD)")
    replay_p.add_argument("file", type=Path, help="the <stem>.parquet tick file to replay")

    args = parser.parse_args(argv)

    if args.command == "replay":
        from pwrdrive.app.replay import run_replay

        if not args.file.exists():
            print(f"error: replay file not found: {args.file}", file=sys.stderr)
            return 2
        return run_replay(args.file)

    # A missing --config path is a user typo, not a bug: fail with a clean one-line error and
    # exit 2 (no traceback).
    if args.config is not None and not args.config.exists():
        print(f"error: config file not found: {args.config}", file=sys.stderr)
        return 2
    if args.fsd and args.headless:
        parser.error("--fsd needs the window; without one use scripts.fsd_measure")
    if args.strategist and not args.fsd:
        parser.error("--strategist needs --fsd")
    if args.strategist_files and not args.strategist:
        parser.error("--strategist-files needs --strategist")
    if args.fsd and args.config is None:
        args.config = _REPO_ROOT / "configs" / "fsd.toml"
    try:
        config = load_config(args.config)
    except ValidationError as exc:
        print(f"error: {args.config}: {exc}", file=sys.stderr)
        return 1
    if args.others is not None:
        if not 0.0 <= args.others <= 1.0:
            parser.error("--others takes a number from 0 to 1")
        config = config.model_copy(update={"others": OthersConfig(strength=args.others)})
    if args.practice:
        match = config.match.model_copy(update={"practice_drive": True})
        config = config.model_copy(update={"match": match})
    record_path = _resolve_record_path(config, args.record)
    if args.robots_truth and not args.dash:
        parser.error("--robots-truth needs --dash")
    if args.dash and args.perception:
        parser.error("--dash cannot be combined with --perception, which runs its own NT server")

    if args.headless:
        if args.flightstick:
            parser.error("--flightstick needs the window (no --headless)")
        if args.frames is None:
            parser.error("--headless requires --frames")
        if args.perception:
            # Headless perception session (tests / CI): scripted weave, real-time paced
            # (the Pis' detectors + EKF run on wall clock), full loop, status lines.
            from pwrdrive.fakerobot.odometry import TICK_DT as _DT
            from pwrdrive.perception.orchestrator import (
                PerceptionStackConfig,
                run_perception_headless,
            )

            run_perception_headless(
                config,
                duration_s=args.frames * _DT,
                stack_config=PerceptionStackConfig(nt_port=args.nt_port),
            )
            return 0
        out = args.out or Path(tempfile.mkdtemp(prefix="pwrdrive_frames_"))
        # Headless has no keyboard, so it auto-starts by default (the flag is redundant but
        # honored for symmetry). Headless keeps whatever meshes the config asks for (no
        # auto-detect: CI/proof paths run primitives by default).
        run_headless(
            config,
            args.frames,
            out,
            auto_start=True,
            record_path=record_path,
            nt=args.nt or args.dash,
            nt_port=args.nt_port,
            view=args.view,
            dash=args.dash,
            robots_truth=args.robots_truth,
        )
        return 0

    # Windowed: auto-detect meshes+feeds from the CAD build cache when the config didn't
    # pin `render.meshes` (UX deliverable 2a). Explicit config values always win.
    config, mesh_notice = _resolve_meshes(config, render_meshes_explicit(args.config))
    stick = StickReader(HidApi()).start() if args.flightstick else None
    try:
        run_windowed(
            config,
            auto_start=args.auto_start or (args.fsd and config.match.practice_drive),
            record_path=record_path,
            mesh_notice=mesh_notice,
            nt=args.nt or args.dash or args.perception,
            nt_port=args.nt_port,
            cameras_export=args.cameras_export,
            perception=args.perception,
            view=args.view,
            pads=not args.no_pad,
            stick=stick,
            dash=args.dash,
            fsd=args.fsd,
            strategist=(args.strategist_files or V4_FILES) if args.strategist else None,
            robots_truth=args.robots_truth,
        )
    finally:
        if stick is not None:
            stick.close()
    return 0


def _resolve_record_path(config: Config, record_arg):
    """Resolve the --record flag into a tick-table path or None (recording disabled).

    ``None`` -> off; ``""`` (bare --record) -> default sessions/<ts>_<seed>.parquet; a
    given path -> that path (DESIGN §6 file naming)."""
    if record_arg is None:
        return None
    from pwrdrive.record.writer import default_session_path

    if record_arg == "":
        return default_session_path(config)
    return Path(record_arg)


def _make_recorder(config: Config, record_path):
    """A ParquetRecorder for ``record_path`` (or a NullRecorder when recording is off)."""
    from pwrdrive.record.writer import NullRecorder, ParquetRecorder

    if record_path is None:
        return NullRecorder()
    rec = ParquetRecorder(config, record_path)
    print(f"recording session -> {record_path}")
    return rec


def _make_nt_server(
    sim, *, enabled: bool, port: int | None, dash: bool = False, driver=None,
    robots_truth: bool = False,
):
    """Start the fake-robot NT4 server if ``--nt`` was passed, else return None.

    Additive + off the physics hot path: the server consumes ``State`` snapshots on its own
    thread (like the render pipeline), so sim determinism is unaffected whether it runs or
    not. Prints the connect string for AdvantageScope. Never crashes the app on a startup
    failure — a broken observability layer must not take down the sandbox."""
    if not enabled:
        return None
    try:
        from pwrdrive.fakerobot.nt_server import NT4_DEFAULT_PORT, FakeRobotNTServer

        server = FakeRobotNTServer(sim, port=port or NT4_DEFAULT_PORT, dash=dash,
                                   dash_driver=driver, robots_truth=robots_truth)
        server.start()
        print(f"note: {server.connect_string}")
        if dash:
            print("note: publishing the dashboard's /dash topics (dash/1.2)")
        return server
    except Exception as exc:  # noqa: BLE001 (observability is optional; never crash the app)
        print(f"note: fake-robot NT server failed to start ({exc}); continuing without --nt")
        return None


if __name__ == "__main__":
    sys.exit(main())
