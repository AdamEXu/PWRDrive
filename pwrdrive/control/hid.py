"""HID game-controller control sources (DESIGN §4, build step 4).

SDL game controllers via pygame-ce's **joystick subsystem only** — nothing on the control
path initializes SDL video (DESIGN §3.0: the app owns display; ``control/`` touches
joystick only; the standalone ``--probe`` diagnostic is the sole exception and forces the
DUMMY driver). Supports hot-plug: controllers may be absent at launch and appear/disappear
mid-session via pygame ``JOYDEVICEADDED`` / ``JOYDEVICEREMOVED`` events.

Architecture
------------
The pygame joystick calls live behind a thin :class:`JoystickBackend` interface so the
whole assignment/hot-plug/mapping stack is testable with a stub SDL layer and **no
hardware** (see ``tests/test_hid.py``). Production code uses :class:`PygameJoystickBackend`.

  * :class:`JoystickBackend` — opens/closes joystick instances, reads axis/button/hat
    state, and drains device add/remove events. One method per SDL touch-point.
  * :class:`HidSource` — a :class:`~pwrdrive.control.source.ControlSource` bound to ONE
    joystick handle; maps its axes/buttons to a field-relative :class:`RobotCommand`
    (deadband + expo). Falls back to a zero command when its pad is absent.
  * :class:`ControllerManager` — owns the backend, assigns physical controllers to robot
    slots ``pad0``..``pad4`` (config binds ``human:pad0`` etc.), processes hot-plug events,
    and emits human-readable announcements (app log / HUD toast) when a slot's pad appears
    or disappears. A slot whose pad is unplugged reports a zero command → the app falls
    the robot back to ``idle`` until its pad returns.

The control map (what the driver actually presses)
--------------------------------------------------
Sticks follow the standard twin-stick layout by default
(``controls.stick_layout = "standard"``): LEFT stick translates (field-relative), RIGHT
stick X rotates. ``"4765"`` flips it (RIGHT translate, LEFT rotate) — the FlightModule
flight-stick convention the real team's drivers use. Translate: stick +X = world -y,
stick -Y = world +x; rotate left = +omega CCW.

Mechanisms are the three flags a robot command actually carries (core/intake.py,
core/shooting.py) — there is no separate deploy/retract command: intake ON deploys the
wrist and runs the rollers, intake OFF returns it to the idle setpoint, and shooting is
AUTOMATIC from a legal firing position:

                            Xbox            Switch Pro
    intake (toggle)         RT  or  RB      ZR  or  R
    extake / unclog         X   or  B       Y   or  A
    manual fire             LT  or  LB      ZL  or  L    (shooting.manual_fire only)

Intake LATCHES: one press turns it on, the next turns it off, mirroring the physical
flip switch on the real driver station rather than a hold-to-run button.

:func:`control_map_lines` renders this for the pad that is actually connected; the app
prints it once at startup so nobody has to read this file.

What SDL reports (Switch Pro on macOS, measured — pygame-ce 2.5.7 / SDL 2.32.10)
--------------------------------------------------------------------------------
This module uses ``pygame.joystick`` — the SDL_Joystick API — so it sees the driver's RAW
indices, not the SDL_GameController canonical ones, and those differ per pad AND per
driver. Read off the connected pad with ``--probe`` (below):

    name 'Nintendo Switch Pro Controller'  guid 0300d71f7e0500000920000001006803
    6 axes, 20 buttons, 0 hats   (guid byte 14 = 'h' -> SDL's HIDAPI driver)
    leftx:a0 lefty:a1 rightx:a2 righty:a3 lefttrigger:a4 righttrigger:a5
    a:b0 b:b1 x:b2 y:b3  leftshoulder:b9 rightshoulder:b10  dpad:b11..b14

That is SDL's canonical HIDAPI order and it is NOT the XInput-style order the Xbox table
uses (rx:a3 ry:a4 lt:a2, shoulders b4/b5) — a Pro Controller driven by the Xbox indices
would translate off the WRONG stick axes. ``a4``/``a5`` rest at -1.00 and ZL/ZR are digital
switches, so they read rest-or-pressed, which the trigger threshold handles.

Face buttons: SDL's HIDAPI Switch driver maps by LABEL (``SDL_HINT_GAMECONTROLLER_
USE_BUTTON_LABELS``, default on), so raw ``b0`` is the button labelled **A** (east/right),
``b1`` = **B** (south), ``b2`` = **X** (north), ``b3`` = **Y** (west) — physically swapped
against an Xbox pad's b0=A(south), b1=B(east), b2=X(west), b3=Y(north). Extake is bound to
the EAST + WEST buttons on both, which is X/B on an Xbox and A/Y on a Pro. INFERRED, not
measured: reading an index needs a thumb on the button. If it turns out inverted, the fix
is ``_SWITCH_MAP.buttons_extake`` and its label.

The static tables are only the fallback. :meth:`ControllerManager._on_added` asks the
backend for SDL's own mapping row for the connected device and takes the stick / trigger /
shoulder indices from THAT (:func:`mapping_from_sdl`), so a pad that comes up on a
different driver (the non-HIDAPI HID path reports triggers as buttons b6/b7) still maps
correctly without a code change.

``uv run python -m pwrdrive.control.hid --probe`` prints the connected pad's name, GUID,
SDL mapping, resolved map and live axis/button values — the ten-second way to check or
correct any of this against the hardware in hand.

Deadband + expo are tunables (config-independent defaults here; the manager accepts
overrides). Expo: ``out = (1-e)*x + e*x^3`` after radial deadband, preserving sign.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Protocol

from pwrdrive.config.models import RobotParams
from pwrdrive.control.source import RobotCommand

# ---------------------------------------------------------------------------------------
# Pad-type detection + button/axis maps
# ---------------------------------------------------------------------------------------


class PadType:
    """Detected controller family. Values are stable strings for logging/HUD."""

    XBOX = "xbox"
    SWITCH_PRO = "switch_pro"
    GENERIC = "generic"


def detect_pad_type(name: str) -> str:
    """Classify a controller by its SDL-reported name (case-insensitive substrings)."""
    n = (name or "").lower()
    if "xbox" in n or "x-box" in n:
        return PadType.XBOX
    if "switch" in n or "nintendo" in n or "pro controller" in n or "joy-con" in n:
        return PadType.SWITCH_PRO
    return PadType.GENERIC


@dataclass(frozen=True)
class PadMapping:
    """Raw SDL_Joystick axis/button indices for one pad family, plus the button LABELS to
    print for it (see the module docstring for where every index comes from).

    An action may be bound to several inputs at once — the source ORs an analog trigger
    with its bumper — and a trigger reported as a button instead of an axis is covered by
    ``buttons_lt`` / ``buttons_rt`` (``axis_lt``/``axis_rt`` = -1 then).
    """

    axis_lx: int = 0  # left stick X
    axis_ly: int = 1  # left stick Y
    axis_rx: int = 3  # right stick X
    axis_ry: int = 4  # right stick Y
    axis_lt: int = 2  # left trigger (analog, -1 rest .. +1 pressed); -1 = not an axis
    axis_rt: int = 5  # right trigger
    buttons_lt: tuple[int, ...] = ()  # digital left trigger, when the driver reports one
    buttons_rt: tuple[int, ...] = ()
    button_lb: int = 4  # left bumper
    button_rb: int = 5  # right bumper
    buttons_extake: tuple[int, ...] = (1, 2)  # east + west face buttons
    button_stow: int = 3  # north face button: hold to stow the wrist to TOP
    trigger_threshold: float = 0.2  # analog trigger "pressed" cutoff (from -1..1 axis)
    label_intake: str = "RT / RB"
    label_extake: str = "B / X"
    label_shoot: str = "LT / LB"
    label_stow: str = "Y"


_XBOX_MAP = PadMapping()
# Switch Pro on SDL's HIDAPI driver — MEASURED off the pad on this machine, not assumed
# (module docstring). Nothing here matches the Xbox defaults except the two left-stick axes.
_SWITCH_MAP = PadMapping(
    axis_rx=2,
    axis_ry=3,
    axis_lt=4,
    axis_rt=5,
    button_lb=9,
    button_rb=10,
    buttons_extake=(0, 3),
    button_stow=2,  # north face button is X on a Pro (SDL maps Switch buttons by LABEL)
    label_intake="ZR / R",
    label_extake="A / Y",
    label_shoot="ZL / L",
    label_stow="X",
)
_GENERIC_MAP = PadMapping()

_PAD_MAPS = {
    PadType.XBOX: _XBOX_MAP,
    PadType.SWITCH_PRO: _SWITCH_MAP,
    PadType.GENERIC: _GENERIC_MAP,
}


def mapping_for(pad_type: str) -> PadMapping:
    return _PAD_MAPS.get(pad_type, _GENERIC_MAP)


# SDL mapping-row key -> the PadMapping field it fills. Face buttons are deliberately
# absent: SDL_HINT_GAMECONTROLLER_USE_BUTTON_LABELS decides whether a Nintendo pad's "a"
# row means the button labelled A or the one in the Xbox A *position*, so a mapping row
# cannot tell us which physical button an index is. Sticks, triggers and shoulders have no
# such ambiguity.
_SDL_AXIS_KEYS = {
    "leftx": "axis_lx",
    "lefty": "axis_ly",
    "rightx": "axis_rx",
    "righty": "axis_ry",
}
_SDL_TRIGGER_KEYS = {
    "lefttrigger": ("axis_lt", "buttons_lt"),
    "righttrigger": ("axis_rt", "buttons_rt"),
}
_SDL_BUTTON_KEYS = {"leftshoulder": "button_lb", "rightshoulder": "button_rb"}


def mapping_from_sdl(sdl_mapping, base: PadMapping) -> PadMapping:
    """Override ``base``'s stick / trigger / shoulder indices with SDL's own mapping row
    for the connected device, so we use what the active driver really reports instead of
    the family default. ``sdl_mapping`` is pygame's mapping dict or the raw mapping string;
    anything unparseable leaves ``base`` untouched (this is a refinement, not a
    requirement)."""
    entries = _sdl_mapping_entries(sdl_mapping)
    if not entries:
        return base
    fields: dict[str, object] = {}
    for key, field in _SDL_AXIS_KEYS.items():
        value = entries.get(key, "")
        if value.startswith("a") and value[1:].isdigit():
            fields[field] = int(value[1:])
    for key, (axis_field, button_field) in _SDL_TRIGGER_KEYS.items():
        value = entries.get(key, "")
        if value.startswith("a") and value[1:].isdigit():
            fields[axis_field] = int(value[1:])
            fields[button_field] = ()
        elif value.startswith("b") and value[1:].isdigit():
            fields[axis_field] = -1
            fields[button_field] = (int(value[1:]),)
    for key, field in _SDL_BUTTON_KEYS.items():
        value = entries.get(key, "")
        if value.startswith("b") and value[1:].isdigit():
            fields[field] = int(value[1:])
    return replace(base, **fields) if fields else base


def _sdl_mapping_entries(sdl_mapping) -> dict[str, str]:
    """``{'leftx': 'a0', ...}`` from either pygame's mapping dict or an SDL mapping
    string (``guid,name,a:b0,leftx:a0,...``). Values keep their ``a``/``b``/``h`` prefix
    with SDL's inversion/sign modifiers (``+``/``-``/``~``) stripped."""
    if isinstance(sdl_mapping, dict):
        pairs = sdl_mapping.items()
    elif isinstance(sdl_mapping, str):
        pairs = (
            tuple(part.split(":", 1))
            for part in sdl_mapping.split(",")
            if ":" in part
        )
    else:
        return {}
    return {str(k).strip(): str(v).strip().lstrip("+-").rstrip("~") for k, v in pairs}


def control_map_lines(
    pad_type: str = PadType.GENERIC, stick_layout: str = "standard"
) -> list[str]:
    """The driver-facing control map for a connected pad — printed at startup so the
    buttons are never a source-reading exercise."""
    m = mapping_for(pad_type)
    if stick_layout == "4765":
        sticks = [
            "  RIGHT stick    drive (field-relative)",
            "  LEFT stick X   rotate   [4765 layout — the real robot's]",
        ]
    else:
        sticks = ["  LEFT stick     drive (field-relative)", "  RIGHT stick X  rotate"]
    return [
        f"controller ({pad_type}):",
        *sticks,
        f"  {m.label_intake:<14} intake — TOGGLE on/off (latches, like the DS switch)",
        f"  {m.label_extake:<14} extake / unclog",
        f"  {m.label_stow:<14} hold to stow the intake fully (idles at MID otherwise)",
        f"  {m.label_shoot:<14} manual fire (only with shooting.manual_fire; "
        "shooting is otherwise automatic)",
    ]


# ---------------------------------------------------------------------------------------
# Deadband + expo math (pure, unit-tested directly)
# ---------------------------------------------------------------------------------------


def apply_deadband(x: float, deadband: float) -> float:
    """Scalar radial deadband, rescaled so output ramps 0..1 just past the deadband
    (no dead 'step' at the edge). Returns 0 inside |x| <= deadband."""
    ax = abs(x)
    if ax <= deadband:
        return 0.0
    sign = 1.0 if x >= 0.0 else -1.0
    return sign * (ax - deadband) / (1.0 - deadband)


def apply_expo(x: float, expo: float) -> float:
    """Cubic expo blend, sign-preserving: out = (1-e)*x + e*x^3, e in [0, 1]."""
    return (1.0 - expo) * x + expo * x * x * x


def shape_axis(x: float, deadband: float, expo: float) -> float:
    """Deadband then expo — the standard driver-input conditioning."""
    return apply_expo(apply_deadband(x, deadband), expo)


def shape_stick(sx: float, sy: float, deadband: float, expo: float) -> tuple[float, float]:
    """Condition a 2D stick with a *radial* deadband (so diagonals aren't clipped by a
    per-axis deadband) then per-component expo, preserving direction.

    This keeps a gamepad on a disc of radius 1, which is deliberately NOT the robot's
    square per-axis envelope (RobotParams.max_vel): a gamepad stick is mechanically
    circle-gated and cannot reach (1, 1), whereas the driver's flight sticks are
    square-gated and do, which is how the real robot reached 4.31 m/s. The keyboard source,
    whose keys are full-deflection digital axes, is on the square."""
    mag = (sx * sx + sy * sy) ** 0.5
    if mag <= deadband:
        return 0.0, 0.0
    # Radial rescale: magnitude ramps 0..1 past the deadband, direction preserved.
    scaled = (mag - deadband) / (1.0 - deadband)
    scaled = min(scaled, 1.0)
    ux, uy = sx / mag, sy / mag
    shaped_mag = apply_expo(scaled, expo)
    return ux * shaped_mag, uy * shaped_mag


# ---------------------------------------------------------------------------------------
# Backend interface (the thin SDL seam)
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DeviceEvent:
    """A hot-plug event drained from the backend. ``kind`` is "added" or "removed"."""

    kind: str  # "added" | "removed"
    # For "added": the SDL device index (to open). For "removed": the instance id.
    device_index: int = -1
    instance_id: int = -1


class JoystickHandle(Protocol):
    """A live joystick. Mirrors the pygame Joystick surface we use (kept minimal so a
    stub is trivial)."""

    def get_instance_id(self) -> int: ...
    def get_name(self) -> str: ...
    def get_guid(self) -> str: ...
    def get_numaxes(self) -> int: ...
    def get_numbuttons(self) -> int: ...
    def get_axis(self, axis: int) -> float: ...
    def get_button(self, button: int) -> int: ...


class JoystickBackend(Protocol):
    """The thin SDL seam. Production impl wraps pygame.joystick; tests inject a stub.

    Contract:
      * ``init`` initializes ONLY the joystick subsystem (no video).
      * ``open(device_index)`` returns a live :class:`JoystickHandle`.
      * ``poll_events`` returns and clears the pending hot-plug events (add/remove).
    """

    def init(self) -> None: ...
    def open(self, device_index: int) -> JoystickHandle: ...
    def poll_events(self) -> list[DeviceEvent]: ...


class PygameJoystickBackend:
    """Production backend: pygame-ce joystick subsystem only (DESIGN §3.0 — no video).

    Hot-plug: pygame posts ``JOYDEVICEADDED`` / ``JOYDEVICEREMOVED`` onto the shared event
    queue. The app's event loop pumps ``pygame.event.get()`` each tick; it hands device
    events here via :meth:`ingest_pygame_events`, OR (headless / test) callers can drain
    the joystick subsystem directly. We keep our own event buffer so the manager's
    ``poll_events`` stays backend-agnostic.
    """

    def __init__(self) -> None:
        import pygame  # local import: keep module import cheap + video-free

        self._pygame = pygame
        self._pending: list[DeviceEvent] = []
        self._initialized = False

    def init(self) -> None:
        pg = self._pygame
        if os.environ.get("PWRDRIVE_NO_JOYSTICK"):
            self._disabled = True
            self._initialized = True
            return
        # Initialize ONLY the joystick subsystem — never pygame.display / video.
        if not pg.get_init():
            # pygame.init() would pull in video; init joystick alone instead.
            pg.joystick.init()
        elif not pg.joystick.get_init():
            pg.joystick.init()
        self._initialized = True

    def get_count(self) -> int:
        """Pads present right now, so the manager can bind pads that were already plugged
        in at launch without depending on SDL's start-up JOYDEVICEADDED events surviving to
        the app's first pump. ``PWRDRIVE_NO_JOYSTICK=1`` reports none, which is the escape
        hatch that keeps a wedged pad from taking the whole app down with it."""
        if getattr(self, "_disabled", False):
            return 0
        return int(self._pygame.joystick.get_count())

    def open(self, device_index: int) -> JoystickHandle:
        js = self._pygame.joystick.Joystick(device_index)
        js.init()
        return js

    def sdl_mapping(self, device_index: int) -> dict | None:
        """SDL's own game-controller mapping row for this device, if SDL has one (see
        :func:`mapping_from_sdl`). Opening the SDL_GameController wrapper is independent of
        the SDL_Joystick handle we drive with; it is closed again immediately."""
        try:
            from pygame._sdl2 import controller

            controller.init()
            if not controller.is_controller(device_index):
                return None
            pad = controller.Controller(device_index)
            try:
                return pad.get_mapping()
            finally:
                pad.quit()
        except Exception:  # noqa: BLE001 (diagnostic refinement only)
            return None

    def ingest_pygame_events(self, events) -> None:
        """Translate pygame JOYDEVICE* events into our buffer. Called by the app loop with
        the events it already pumped (so we never double-drain the shared queue)."""
        pg = self._pygame
        for e in events:
            if e.type == pg.JOYDEVICEADDED:
                self._pending.append(DeviceEvent(kind="added", device_index=int(e.device_index)))
            elif e.type == pg.JOYDEVICEREMOVED:
                self._pending.append(DeviceEvent(kind="removed", instance_id=int(e.instance_id)))

    def poll_events(self) -> list[DeviceEvent]:
        out = self._pending
        self._pending = []
        return out


# ---------------------------------------------------------------------------------------
# HidSource — one joystick -> one robot command
# ---------------------------------------------------------------------------------------


class HidSource:
    """Field-relative swerve mapping from ONE joystick handle to a :class:`RobotCommand`.

    Field-relative (WPILib blue-origin frame): the left stick commands world-frame
    translation regardless of heading (matching KeyboardSource + the holonomic swerve):
      * stick +X (right)  -> -y world  (toward the scoring table)
      * stick -Y (up)     -> +x world  (toward the red wall)
    Right-stick X rotates (left = +omega CCW). Triggers/bumpers intake/shoot, X/B extake.

    If the handle is ``None`` (pad unplugged) :meth:`poll` returns a zero command so the
    robot idles — the ControllerManager swaps the handle back in when the pad returns.
    """

    def __init__(
        self,
        robot_params: RobotParams,
        handle: JoystickHandle | None,
        pad_type: str = PadType.GENERIC,
        *,
        deadband: float = 0.12,
        expo: float = 0.35,
        stick_layout: str = "standard",
    ):
        self._rp = robot_params
        self._handle = handle
        self._pad_type = pad_type
        self._map = mapping_for(pad_type)
        self._deadband = deadband
        self._expo = expo
        # Stick layout: "standard" (default) = LEFT stick translate, RIGHT stick X rotate;
        # "4765" = RIGHT stick translate, LEFT stick X rotate (the real robot's FlightModule
        # convention).
        self._stick_layout = stick_layout
        # Intake is a LATCHING toggle, mirroring the real driver station's physical
        # flip switch: the press EDGE flips it, and it stays flipped when released.
        self._intake_latched = False
        self._intake_was_pressed = False

    @property
    def connected(self) -> bool:
        return self._handle is not None

    @property
    def pad_type(self) -> str:
        return self._pad_type

    @property
    def pad_name(self) -> str | None:
        """SDL's name for the attached pad, for the startup summary — with two controllers
        plugged in, the family ('switch_pro') does not say WHICH one this slot got."""
        h = self._handle
        return h.get_name() if h is not None else None

    def attach(
        self, handle: JoystickHandle, pad_type: str, mapping: PadMapping | None = None
    ) -> None:
        """Bind a pad. ``mapping`` overrides the family default — the manager passes the
        one refined from SDL's own mapping row for this device."""
        self._handle = handle
        self._pad_type = pad_type
        self._map = mapping or mapping_for(pad_type)

    def detach(self) -> None:
        self._handle = None
        # Drop the intake latch with the pad: a robot whose driver unplugged must idle,
        # and must not resume running its intake the instant the pad comes back.
        self._intake_latched = False
        self._intake_was_pressed = False

    def _axis(self, idx: int) -> float:
        h = self._handle
        if h is None or idx < 0 or idx >= h.get_numaxes():
            return 0.0
        return float(h.get_axis(idx))

    def _button(self, idx: int) -> bool:
        h = self._handle
        if h is None or idx < 0 or idx >= h.get_numbuttons():
            return False
        return bool(h.get_button(idx))

    def _trigger_pressed(self, axis_idx: int, buttons: tuple[int, ...] = ()) -> bool:
        """Analog trigger rests near -1 and reads ~+1 pressed; threshold in 0..1 space.
        Drivers that report the trigger as a switch instead give button indices."""
        if any(self._button(b) for b in buttons):
            return True
        if axis_idx < 0:
            return False
        raw = self._axis(axis_idx)
        return ((raw + 1.0) * 0.5) >= self._map.trigger_threshold

    def poll(self) -> RobotCommand:
        if self._handle is None:
            return RobotCommand()
        m = self._map

        # Select which stick translates and which axis rotates by layout:
        #   "standard" (default): LEFT  stick translate, RIGHT stick X rotate.
        #   "4765":               RIGHT stick translate, LEFT  stick X rotate.
        if self._stick_layout == "4765":
            tx_axis, ty_axis, rot_axis = m.axis_rx, m.axis_ry, m.axis_lx
        else:  # "standard"
            tx_axis, ty_axis, rot_axis = m.axis_lx, m.axis_ly, m.axis_rx

        # Translate stick -> field-relative translate (radial deadband + expo).
        sx, sy = shape_stick(self._axis(tx_axis), self._axis(ty_axis), self._deadband, self._expo)
        # Map stick axes to the world frame (see class docstring):
        #   world +x = up = -stick_y ; world +y = "left" = -stick_x
        vx = -sy * self._rp.max_vel
        vy = -sx * self._rp.max_vel

        # Rotate stick X -> rotate (left = +omega CCW). Scalar deadband + expo.
        rot = shape_axis(self._axis(rot_axis), self._deadband, self._expo)
        omega = -rot * self._rp.max_omega

        pressed = self._trigger_pressed(m.axis_rt, m.buttons_rt) or self._button(m.button_rb)
        if pressed and not self._intake_was_pressed:
            self._intake_latched = not self._intake_latched
        self._intake_was_pressed = pressed
        intake = self._intake_latched
        shoot = self._trigger_pressed(m.axis_lt, m.buttons_lt) or self._button(m.button_lb)
        extake = any(self._button(b) for b in m.buttons_extake)
        # Stow is a HOLD, not a latch: TOP is the pose that fouls the trench, so a driver
        # must never be able to leave the robot parked there by mistoggling.
        stow = self._button(m.button_stow)

        return RobotCommand(
            vx=vx,
            vy=vy,
            omega=omega,
            intake_active=intake,
            extake=extake,
            shoot=shoot,
            stow=stow,
        )


# ---------------------------------------------------------------------------------------
# ControllerManager — assign physical pads to robot slots + hot-plug
# ---------------------------------------------------------------------------------------


@dataclass
class _Slot:
    """One human robot slot (``pad0``..``padN``)."""

    slot_index: int  # the N in padN
    robot_index: int  # which robot in the config this slot drives
    source: HidSource
    instance_id: int | None = None  # SDL instance id of the assigned pad, if connected


class ControllerManager:
    """Assigns physical controllers to human robot slots and services hot-plug.

    Config binds each human robot to ``human:pad<slot>``; the manager owns one
    :class:`HidSource` per slot and a :class:`JoystickBackend`. The first
    :meth:`process_events` call binds whatever pads are already present (slot i <- the i-th
    connected pad, in discovery order); every call after that reacts to add/remove events:
    a newly added
    pad fills the lowest-numbered empty slot; a removed pad frees its slot (source detaches
    → that robot idles). Announcements accumulate in :attr:`messages` for the app to log /
    toast; :meth:`drain_messages` returns and clears them.
    """

    def __init__(
        self,
        robot_params: RobotParams,
        slot_to_robot: dict[int, int],
        backend: JoystickBackend,
        *,
        deadband: float = 0.12,
        expo: float = 0.35,
        max_slots: int = 5,
        stick_layout: str = "standard",
    ):
        self._backend = backend
        self._rp = robot_params
        self._deadband = deadband
        self._expo = expo
        self._stick_layout = stick_layout
        self.messages: list[str] = []

        backend.init()

        # One slot per bound human pad, ordered by slot index (pad0 first). Cap at 5
        # physical pads (DESIGN §4: up to 5 simultaneous + keyboard for a 6th).
        self._slots: list[_Slot] = []
        for slot_index in sorted(slot_to_robot):
            if slot_index >= max_slots:
                self.messages.append(
                    f"pad{slot_index} exceeds the {max_slots}-controller limit; robot "
                    f"{slot_to_robot[slot_index]} will idle (use the keyboard fallback)"
                )
                continue
            self._slots.append(
                _Slot(
                    slot_index=slot_index,
                    robot_index=slot_to_robot[slot_index],
                    source=HidSource(
                        robot_params,
                        None,
                        deadband=deadband,
                        expo=expo,
                        stick_layout=stick_layout,
                    ),
                )
            )

        # Construction opens NO pad — see bind_present_pads().
        self._bound_present = False

    # -- public API --------------------------------------------------------------------

    def bind_present_pads(self) -> None:
        """Bind the pads that were already plugged in when the app launched. Idempotent.

        Deliberately not done in ``__init__``: opening a pad enumerates SDL's HID devices,
        which on macOS goes through IOKit and wants the Cocoa run loop, and the manager is
        constructed before its owner has pumped a single event. Call this — or just
        :meth:`process_events`, which does it once on its first call — from inside the
        event loop, where a pump is guaranteed to be running.
        """
        if self._bound_present:
            return
        self._bound_present = True
        get_count = getattr(self._backend, "get_count", None)
        if get_count is None:
            return
        for device_index in range(int(get_count())):
            self._on_added(device_index)

    @property
    def slots(self) -> list[_Slot]:
        return list(self._slots)

    @property
    def stick_layout(self) -> str:
        return self._stick_layout

    def source_for_robot(self, robot_index: int) -> HidSource | None:
        for s in self._slots:
            if s.robot_index == robot_index:
                return s.source
        return None

    def any_pad_connected(self) -> bool:
        return any(s.instance_id is not None for s in self._slots)

    def connection_status(self) -> dict[int, str]:
        """robot_index -> 'pad<slot>:<type>' when connected, else 'idle (pad<slot> absent)'."""
        out: dict[int, str] = {}
        for s in self._slots:
            if s.instance_id is not None:
                out[s.robot_index] = f"pad{s.slot_index}:{s.source.pad_type}"
            else:
                out[s.robot_index] = f"idle (pad{s.slot_index} absent)"
        return out

    def process_events(self) -> None:
        """Drain hot-plug events from the backend and (dis)connect slots. The first call
        also binds pads present at launch (:meth:`bind_present_pads`)."""
        self.bind_present_pads()
        for ev in self._backend.poll_events():
            if ev.kind == "added":
                self._on_added(ev.device_index)
            elif ev.kind == "removed":
                self._on_removed(ev.instance_id)

    def drain_messages(self) -> list[str]:
        out = self.messages
        self.messages = []
        return out

    # -- internals ---------------------------------------------------------------------

    def _mapping_for_device(self, device_index: int, pad_type: str) -> PadMapping:
        """The family map, refined with SDL's own mapping row for this device when the
        backend can supply one (see :func:`mapping_from_sdl`)."""
        base = mapping_for(pad_type)
        sdl_mapping = getattr(self._backend, "sdl_mapping", None)
        if sdl_mapping is None:
            return base
        try:
            return mapping_from_sdl(sdl_mapping(device_index), base)
        except Exception:  # noqa: BLE001 (a refinement; never block a pad over it)
            return base

    def _empty_slot(self) -> _Slot | None:
        for s in self._slots:
            if s.instance_id is None:
                return s
        return None

    def _slot_by_instance(self, instance_id: int) -> _Slot | None:
        for s in self._slots:
            if s.instance_id == instance_id:
                return s
        return None

    def _on_added(self, device_index: int) -> None:
        slot = self._empty_slot()
        try:
            handle = self._backend.open(device_index)
        except Exception as exc:  # noqa: BLE001 — surface the failure, keep running
            self.messages.append(f"controller open failed (device {device_index}): {exc}")
            return
        instance_id = handle.get_instance_id()
        # Ignore a device we already track (some backends re-post ADDED on init).
        if self._slot_by_instance(instance_id) is not None:
            return
        if slot is None:
            self.messages.append(
                f"controller '{handle.get_name()}' connected but all "
                f"{len(self._slots)} pad slots are filled; ignoring"
            )
            return
        pad_type = detect_pad_type(handle.get_name())
        slot.source.attach(handle, pad_type, self._mapping_for_device(device_index, pad_type))
        slot.instance_id = instance_id
        self.messages.append(
            f"pad{slot.slot_index} connected: '{handle.get_name()}' ({pad_type}) "
            f"-> robot {slot.robot_index}"
        )

    def _on_removed(self, instance_id: int) -> None:
        slot = self._slot_by_instance(instance_id)
        if slot is None:
            return
        slot.source.detach()
        slot.instance_id = None
        self.messages.append(
            f"pad{slot.slot_index} disconnected -> robot {slot.robot_index} idles until it returns"
        )


# ---------------------------------------------------------------------------------------
# Probe — `uv run python -m pwrdrive.control.hid --probe`
# ---------------------------------------------------------------------------------------


def probe(poll_hz: float = 20.0) -> int:
    """Print every connected pad's identity + resolved mapping, then stream its live axis
    and button state until Ctrl-C. This is the ground truth to correct the tables above
    against: press a button, read its index, fix the map.

    Hot-plug is live here too — plug or unplug a pad and the listing reprints."""
    import os
    import time

    # SDL only refreshes joystick state inside its event pump, and pygame's event module
    # needs a video driver to run one. Force the DUMMY driver: no window, no GL context —
    # the app still owns real video (DESIGN §3.0), and this is a standalone diagnostic.
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    import pygame

    pygame.display.init()
    pygame.joystick.init()
    backend = PygameJoystickBackend()
    backend.init()
    sdl_version = ".".join(str(v) for v in pygame.get_sdl_version())
    print(f"pygame-ce {pygame.version.ver}, SDL {sdl_version}")

    pads: dict[int, object] = {}

    def describe() -> None:
        count = pygame.joystick.get_count()
        print(f"\n{count} controller(s) connected")
        for index in range(count):
            js = pads.get(index)
            if js is None:
                js = pygame.joystick.Joystick(index)
                pads[index] = js
            pad_type = detect_pad_type(js.get_name())
            mapping = mapping_for(pad_type)
            sdl = backend.sdl_mapping(index)
            refined = mapping_from_sdl(sdl, mapping) if sdl else mapping
            print(f"  [{index}] {js.get_name()!r}  guid={js.get_guid()}  detected={pad_type}")
            print(
                f"      axes={js.get_numaxes()} buttons={js.get_numbuttons()} "
                f"hats={js.get_numhats()}"
            )
            print(f"      sdl mapping: {sdl if sdl else '(none — SDL has no row for this pad)'}")
            print(f"      using: {refined}")
            for line in control_map_lines(pad_type):
                print(f"      {line}")

    describe()
    print("\nlive state (Ctrl-C to stop) — move sticks / press buttons:")
    period = 1.0 / poll_hz
    try:
        while True:
            events = pygame.event.get()
            if any(e.type in (pygame.JOYDEVICEADDED, pygame.JOYDEVICEREMOVED) for e in events):
                pads.clear()
                describe()
            for index, js in sorted(pads.items()):
                axes = " ".join(f"a{i}:{js.get_axis(i):+.2f}" for i in range(js.get_numaxes()))
                pressed = [i for i in range(js.get_numbuttons()) if js.get_button(i)]
                hats = " ".join(f"h{i}:{js.get_hat(i)}" for i in range(js.get_numhats()))
                print(f"\r[{index}] {axes} {hats} buttons={pressed}    ", end="", flush=True)
            time.sleep(period)
    except KeyboardInterrupt:
        print()
    return 0


if __name__ == "__main__":  # pragma: no cover - interactive diagnostic
    import sys

    if "--probe" not in sys.argv[1:]:
        print("usage: python -m pwrdrive.control.hid --probe", file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(probe())
