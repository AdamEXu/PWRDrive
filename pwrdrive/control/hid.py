"""HID game-controller control sources (DESIGN §4, build step 4).

SDL game controllers via pygame-ce's **joystick subsystem only** — this module NEVER
initializes SDL video (DESIGN §3.0: the app owns display; ``control/`` touches joystick
only). Supports hot-plug: controllers may be absent at launch and appear/disappear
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

Pad-type mappings (field-relative swerve). The DEFAULT stick layout matches the REAL FRC
4765 robot (``controls.stick_layout = "4765"``): LEFT stick = rotation, RIGHT stick =
translation (the FlightModule flight-stick convention). ``"standard"`` flips this (LEFT
translate, RIGHT rotate) for drivers who prefer the common sim/game layout.
------------------------------------------------------------------------------------
The SDL *game-controller* axis layout is consistent across the common pads once we key
off the reported GUID/name; we detect Xbox / Nintendo Switch Pro / generic and pick
sensible per-pad button mappings:

  axis 0 = left stick X, axis 1 = left stick Y, axis 3 = right stick X, axis 4 = right
  stick Y; triggers: axis 2 (LT) / axis 5 (RT) on Xbox-style (SDL GameController layout).

  * "4765" (default): RIGHT stick -> field-relative translate; LEFT stick X -> rotate.
  * "standard":       LEFT  stick -> field-relative translate; RIGHT stick X -> rotate.
    (translate: X = +y world "left", -Y = +x world "up"; rotate left = +omega CCW.)
  * Right trigger / right bumper -> intake (the one mechanism control; auto-fire handles
    shooting, mechanism rebuild). Left trigger / left bumper -> manual-fire trigger (only
    consulted with shooting.manual_fire). X / B face buttons -> extake / Unclog.

Deadband + expo are tunables (config-independent defaults here; the manager accepts
overrides). Expo: ``out = (1-e)*x + e*x^3`` after radial deadband, preserving sign.
"""

from __future__ import annotations

from dataclasses import dataclass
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
    """Axis/button indices for one pad family (SDL GameController-style layout).

    Buttons are given as *tuples* so either of a pair (e.g. trigger axis OR bumper
    button) can fire the action; the source ORs a bumper button with an analog trigger.
    """

    axis_lx: int = 0  # left stick X
    axis_ly: int = 1  # left stick Y
    axis_rx: int = 3  # right stick X
    axis_ry: int = 4  # right stick Y (SDL GameController layout)
    axis_lt: int = 2  # left trigger (analog, -1 rest .. +1 pressed)
    axis_rt: int = 5  # right trigger
    button_lb: int = 4  # left bumper
    button_rb: int = 5  # right bumper
    # Extake face buttons (X / B). SDL default: A0 B1 X2 Y3.
    buttons_extake: tuple[int, ...] = (1, 2)  # B, X
    trigger_threshold: float = 0.2  # analog trigger "pressed" cutoff (from -1..1 axis)


# Per-family maps. The SDL *GameController* axis order is uniform; families differ mainly
# in face-button labels and trigger axis indices, so we tweak per type.
_XBOX_MAP = PadMapping(axis_lt=2, axis_rt=5, button_lb=4, button_rb=5, buttons_extake=(1, 2))
# Switch Pro via SDL: sticks/triggers map the same under the GameController layout; face
# buttons are physically swapped (B/A, Y/X) but SDL normalizes to the same indices, so we
# keep X(2)/B(1) for extake. Triggers (ZL/ZR) are digital on the Pro but SDL still exposes
# them as axes 2/5 under the GameController mapping.
_SWITCH_MAP = PadMapping(axis_lt=2, axis_rt=5, button_lb=4, button_rb=5, buttons_extake=(1, 2))
_GENERIC_MAP = PadMapping()

_PAD_MAPS = {
    PadType.XBOX: _XBOX_MAP,
    PadType.SWITCH_PRO: _SWITCH_MAP,
    PadType.GENERIC: _GENERIC_MAP,
}


def mapping_for(pad_type: str) -> PadMapping:
    return _PAD_MAPS.get(pad_type, _GENERIC_MAP)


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
        # Initialize ONLY the joystick subsystem — never pygame.display / video.
        if not pg.get_init():
            # pygame.init() would pull in video; init joystick alone instead.
            pg.joystick.init()
        elif not pg.joystick.get_init():
            pg.joystick.init()
        self._initialized = True

    def open(self, device_index: int) -> JoystickHandle:
        js = self._pygame.joystick.Joystick(device_index)
        js.init()
        return js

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
        stick_layout: str = "4765",
    ):
        self._rp = robot_params
        self._handle = handle
        self._pad_type = pad_type
        self._map = mapping_for(pad_type)
        self._deadband = deadband
        self._expo = expo
        # Stick layout: "4765" (default, the REAL robot) = RIGHT stick translate, LEFT
        # stick X rotate; "standard" = LEFT stick translate, RIGHT stick X rotate.
        self._stick_layout = stick_layout

    @property
    def connected(self) -> bool:
        return self._handle is not None

    @property
    def pad_type(self) -> str:
        return self._pad_type

    def attach(self, handle: JoystickHandle, pad_type: str) -> None:
        self._handle = handle
        self._pad_type = pad_type
        self._map = mapping_for(pad_type)

    def detach(self) -> None:
        self._handle = None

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

    def _trigger_pressed(self, axis_idx: int) -> bool:
        """Analog trigger rests near -1 and reads ~+1 pressed; threshold in 0..1 space."""
        raw = self._axis(axis_idx)
        return ((raw + 1.0) * 0.5) >= self._map.trigger_threshold

    def poll(self) -> RobotCommand:
        if self._handle is None:
            return RobotCommand()
        m = self._map

        # Select which stick translates and which axis rotates by layout:
        #   "4765" (default, the REAL robot): RIGHT stick translate, LEFT stick X rotate.
        #   "standard":                       LEFT  stick translate, RIGHT stick X rotate.
        if self._stick_layout == "standard":
            tx_axis, ty_axis, rot_axis = m.axis_lx, m.axis_ly, m.axis_rx
        else:  # "4765"
            tx_axis, ty_axis, rot_axis = m.axis_rx, m.axis_ry, m.axis_lx

        # Translate stick -> field-relative translate (radial deadband + expo).
        sx, sy = shape_stick(self._axis(tx_axis), self._axis(ty_axis), self._deadband, self._expo)
        # Map stick axes to the world frame (see class docstring):
        #   world +x = up = -stick_y ; world +y = "left" = -stick_x
        vx = -sy * self._rp.max_vel
        vy = -sx * self._rp.max_vel

        # Rotate stick X -> rotate (left = +omega CCW). Scalar deadband + expo.
        rot = shape_axis(self._axis(rot_axis), self._deadband, self._expo)
        omega = -rot * self._rp.max_omega

        intake = self._trigger_pressed(m.axis_rt) or self._button(m.button_rb)
        shoot = self._trigger_pressed(m.axis_lt) or self._button(m.button_lb)
        extake = any(self._button(b) for b in m.buttons_extake)

        return RobotCommand(
            vx=vx,
            vy=vy,
            omega=omega,
            intake_active=intake,
            extake=extake,
            shoot=shoot,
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
    :class:`HidSource` per slot and a :class:`JoystickBackend`. On construction it opens
    whatever pads are already present (slot i <- the i-th connected pad, in discovery
    order). Thereafter :meth:`process_events` reacts to add/remove events: a newly added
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
        stick_layout: str = "4765",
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

        # Open pads already present at launch. pygame exposes get_count(); a generic
        # backend may not, so probe defensively via poll after init in tests. Here we try
        # the pygame path if available.
        self._open_initial_pads()

    # -- public API --------------------------------------------------------------------

    @property
    def slots(self) -> list[_Slot]:
        return list(self._slots)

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
        """Drain hot-plug events from the backend and (dis)connect slots."""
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

    def _open_initial_pads(self) -> None:
        get_count = getattr(self._backend, "get_count", None)
        if get_count is None:
            return
        for device_index in range(int(get_count())):
            self._on_added(device_index)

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
        slot.source.attach(handle, pad_type)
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
