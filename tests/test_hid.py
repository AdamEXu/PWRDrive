"""HID controller tests (DESIGN §4, build step 4 deliverable 6).

Everything runs against a FAKE SDL layer (``StubBackend`` / ``StubJoystick``) — no
hardware, no pygame video. Covers: ControllerManager assignment + fallback, hot-plug
add/remove event handling, deadband/expo math, and the field-relative swerve mapping.
"""

from __future__ import annotations

import math

import pytest

from pwrdrive.config.models import RobotParams
from pwrdrive.control.hid import (
    ControllerManager,
    DeviceEvent,
    HidSource,
    PadType,
    apply_deadband,
    apply_expo,
    detect_pad_type,
    mapping_for,
    shape_stick,
)

RP = RobotParams()


# ---------------------------------------------------------------------------------------
# Fake SDL layer
# ---------------------------------------------------------------------------------------


class StubJoystick:
    """A fake pygame Joystick. Axes/buttons are mutable so tests can drive input."""

    def __init__(self, instance_id: int, name: str, naxes: int = 6, nbuttons: int = 12):
        self._iid = instance_id
        self._name = name
        self._naxes = naxes
        self._nbuttons = nbuttons
        # Axes default to rest: sticks 0.0, triggers -1.0 (SDL rest). Triggers are 2 & 5.
        self.axes = [0.0] * naxes
        for t in (2, 5):
            if t < naxes:
                self.axes[t] = -1.0
        self.buttons = [0] * nbuttons

    def get_instance_id(self) -> int:
        return self._iid

    def get_name(self) -> str:
        return self._name

    def get_guid(self) -> str:
        return f"guid-{self._iid}"

    def get_numaxes(self) -> int:
        return self._naxes

    def get_numbuttons(self) -> int:
        return self._nbuttons

    def get_axis(self, axis: int) -> float:
        return self.axes[axis]

    def get_button(self, button: int) -> int:
        return self.buttons[button]


class StubBackend:
    """A fake JoystickBackend. Tests push DeviceEvents and register StubJoysticks by
    device index; ``open`` returns them. Mirrors the real backend's contract."""

    def __init__(self, present: list[StubJoystick] | None = None):
        self.initialized = False
        self._pending: list[DeviceEvent] = []
        # device_index -> StubJoystick (the "physical" pads currently plugged in).
        self._devices: dict[int, StubJoystick] = {}
        self._present_at_init = present or []

    # -- backend API --
    def init(self) -> None:
        self.initialized = True

    def get_count(self) -> int:
        # Pads present at construction, registered on first init.
        for i, js in enumerate(self._present_at_init):
            self._devices.setdefault(i, js)
        return len(self._devices)

    def open(self, device_index: int):
        return self._devices[device_index]

    def poll_events(self) -> list[DeviceEvent]:
        out = self._pending
        self._pending = []
        return out

    # -- test helpers --
    def plug(self, device_index: int, js: StubJoystick) -> None:
        self._devices[device_index] = js
        self._pending.append(DeviceEvent(kind="added", device_index=device_index))

    def unplug(self, instance_id: int) -> None:
        self._pending.append(DeviceEvent(kind="removed", instance_id=instance_id))


# ---------------------------------------------------------------------------------------
# Deadband / expo math
# ---------------------------------------------------------------------------------------


def test_deadband_zeroes_inside_and_rescales_outside():
    assert apply_deadband(0.05, 0.1) == 0.0
    assert apply_deadband(-0.1, 0.1) == 0.0
    # Just past the deadband -> near 0; at full -> full.
    assert apply_deadband(1.0, 0.1) == pytest.approx(1.0)
    assert apply_deadband(-1.0, 0.1) == pytest.approx(-1.0)
    # Midpoint rescale: input 0.55 with db 0.1 -> (0.55-0.1)/0.9 = 0.5.
    assert apply_deadband(0.55, 0.1) == pytest.approx(0.5)


def test_expo_is_sign_preserving_and_softens_center():
    # expo=0 is identity.
    assert apply_expo(0.5, 0.0) == pytest.approx(0.5)
    # expo>0 softens mid-range but preserves endpoints and sign.
    assert apply_expo(1.0, 0.5) == pytest.approx(1.0)
    assert apply_expo(-1.0, 0.5) == pytest.approx(-1.0)
    assert abs(apply_expo(0.5, 0.5)) < 0.5
    assert apply_expo(-0.5, 0.5) == pytest.approx(-apply_expo(0.5, 0.5))


def test_shape_stick_radial_deadband_preserves_direction():
    # Inside the radial deadband -> zeroed.
    assert shape_stick(0.05, 0.05, 0.12, 0.0) == (0.0, 0.0)
    # A diagonal outside the deadband keeps its 45-degree direction.
    ox, oy = shape_stick(0.7, 0.7, 0.1, 0.0)
    assert ox == pytest.approx(oy)
    assert ox > 0.0
    # Magnitude never exceeds 1.
    ox, oy = shape_stick(1.0, 1.0, 0.1, 0.5)
    assert math.hypot(ox, oy) <= 1.0 + 1e-9


# ---------------------------------------------------------------------------------------
# Pad-type detection + mapping
# ---------------------------------------------------------------------------------------


def test_detect_pad_type():
    assert detect_pad_type("Xbox Series X Controller") == PadType.XBOX
    assert detect_pad_type("Nintendo Switch Pro Controller") == PadType.SWITCH_PRO
    assert detect_pad_type("Some Generic Gamepad") == PadType.GENERIC
    assert detect_pad_type("") == PadType.GENERIC


def test_mapping_lookup_falls_back_to_generic():
    assert mapping_for(PadType.XBOX).axis_lx == 0
    assert mapping_for("unknown-type").axis_lx == 0


# ---------------------------------------------------------------------------------------
# HidSource mapping (field-relative swerve)
# ---------------------------------------------------------------------------------------


def test_hidsource_absent_pad_emits_zero_command():
    src = HidSource(RP, handle=None)
    cmd = src.poll()
    assert (cmd.vx, cmd.vy, cmd.omega) == (0.0, 0.0, 0.0)
    assert not cmd.intake_active and not cmd.shoot and not cmd.extake
    assert not src.connected


def test_hidsource_4765_layout_right_stick_translates():
    """Default (4765) layout: RIGHT stick translates, LEFT stick X rotates (the real robot).
    Right stick axes are 3 (X) / 4 (Y)."""
    js = StubJoystick(1, "Xbox Controller")
    src = HidSource(RP, js, PadType.XBOX, deadband=0.1, expo=0.0)  # default stick_layout="4765"
    # Push RIGHT stick fully "up" (axis 4 = -1) -> world +x at max_vel.
    js.axes[3] = 0.0
    js.axes[4] = -1.0
    cmd = src.poll()
    assert cmd.vx == pytest.approx(RP.max_vel, rel=1e-6)
    assert abs(cmd.vy) < 1e-9
    # Push RIGHT stick fully right (axis 3 = +1) -> world -y.
    js.axes[3] = 1.0
    js.axes[4] = 0.0
    cmd = src.poll()
    assert cmd.vy == pytest.approx(-RP.max_vel, rel=1e-6)
    assert abs(cmd.vx) < 1e-9


def test_hidsource_4765_layout_left_stick_x_rotates():
    """Default (4765) layout: LEFT stick X (axis 0) rotates (left = +omega CCW)."""
    js = StubJoystick(1, "Xbox Controller")
    src = HidSource(RP, js, PadType.XBOX, deadband=0.1, expo=0.0)
    js.axes[0] = -1.0  # left stick left -> +omega (CCW)
    cmd = src.poll()
    assert cmd.omega == pytest.approx(RP.max_omega, rel=1e-6)


def test_hidsource_standard_layout_left_stick_translates():
    """"standard" layout: LEFT stick translates, RIGHT stick X rotates (the flip)."""
    js = StubJoystick(1, "Xbox Controller")
    src = HidSource(RP, js, PadType.XBOX, deadband=0.1, expo=0.0, stick_layout="standard")
    js.axes[0] = 0.0
    js.axes[1] = -1.0  # left stick up -> world +x.
    cmd = src.poll()
    assert cmd.vx == pytest.approx(RP.max_vel, rel=1e-6)
    assert abs(cmd.vy) < 1e-9
    js.axes[1] = 0.0
    js.axes[3] = -1.0  # right stick left -> +omega.
    cmd = src.poll()
    assert cmd.omega == pytest.approx(RP.max_omega, rel=1e-6)


def test_hidsource_triggers_and_buttons():
    js = StubJoystick(1, "Xbox Controller")
    src = HidSource(RP, js, PadType.XBOX)
    m = mapping_for(PadType.XBOX)
    # Right trigger pressed (axis -> +1) => intake.
    js.axes[m.axis_rt] = 1.0
    assert src.poll().intake_active
    # Left trigger pressed => shoot.
    js.axes[m.axis_lt] = 1.0
    assert src.poll().shoot
    # Reset triggers, press an extake button.
    js.axes[m.axis_rt] = -1.0
    js.axes[m.axis_lt] = -1.0
    js.buttons[m.buttons_extake[0]] = 1
    assert src.poll().extake
    # Right bumper also fires intake (button OR trigger).
    js.buttons[m.buttons_extake[0]] = 0
    js.buttons[m.button_rb] = 1
    assert src.poll().intake_active


def test_hidsource_deadband_swallows_stick_drift():
    js = StubJoystick(1, "Generic")
    src = HidSource(RP, js, deadband=0.12, expo=0.0)
    js.axes[0] = 0.05  # small drift inside deadband
    js.axes[1] = 0.05
    cmd = src.poll()
    assert (cmd.vx, cmd.vy) == (0.0, 0.0)


# ---------------------------------------------------------------------------------------
# ControllerManager: assignment, fallback, hot-plug
# ---------------------------------------------------------------------------------------


def test_manager_assigns_present_pads_to_slots_in_order():
    pads = [StubJoystick(10, "Xbox Controller"), StubJoystick(11, "Switch Pro Controller")]
    backend = StubBackend(present=pads)
    # pad0 -> robot0, pad1 -> robot3.
    mgr = ControllerManager(RP, {0: 0, 1: 3}, backend)
    assert backend.initialized
    assert mgr.any_pad_connected()
    status = mgr.connection_status()
    assert status[0] == "pad0:xbox"
    assert status[3] == "pad1:switch_pro"
    # Sources are connected HidSources.
    assert mgr.source_for_robot(0).connected
    assert mgr.source_for_robot(3).connected


def test_manager_no_pads_present_all_slots_idle():
    backend = StubBackend(present=[])
    mgr = ControllerManager(RP, {0: 0}, backend)
    assert not mgr.any_pad_connected()
    assert mgr.connection_status()[0] == "idle (pad0 absent)"
    assert not mgr.source_for_robot(0).connected
    # The unplugged source polls a zero command (robot idles).
    assert mgr.source_for_robot(0).poll().vx == 0.0


def test_manager_hotplug_add_then_remove():
    backend = StubBackend(present=[])
    mgr = ControllerManager(RP, {0: 0}, backend)
    assert not mgr.any_pad_connected()

    # Plug a pad in mid-session.
    js = StubJoystick(42, "Xbox Controller")
    backend.plug(0, js)
    mgr.process_events()
    assert mgr.any_pad_connected()
    assert mgr.connection_status()[0] == "pad0:xbox"
    src = mgr.source_for_robot(0)
    assert src.connected
    # Default (4765) layout: RIGHT stick translates -> push right-Y (axis 4) up for +x.
    js.axes[4] = -1.0
    assert src.poll().vx == pytest.approx(RP.max_vel, rel=1e-6)
    msgs = mgr.drain_messages()
    assert any("connected" in m for m in msgs)

    # Unplug it -> robot falls back to idle, same source object detaches.
    backend.unplug(42)
    mgr.process_events()
    assert not mgr.any_pad_connected()
    assert mgr.connection_status()[0] == "idle (pad0 absent)"
    assert not src.connected
    assert src.poll().vx == 0.0
    assert any("disconnected" in m for m in mgr.drain_messages())


def test_manager_add_fills_lowest_empty_slot_and_survives_reconnect():
    backend = StubBackend(present=[])
    mgr = ControllerManager(RP, {0: 0, 1: 5}, backend)
    # Plug two pads: first fills pad0, second fills pad1.
    backend.plug(0, StubJoystick(1, "Xbox Controller"))
    backend.plug(1, StubJoystick(2, "Generic Gamepad"))
    mgr.process_events()
    assert mgr.connection_status()[0] == "pad0:xbox"
    assert mgr.connection_status()[5] == "pad1:generic"

    # Remove pad0's controller, then plug a new one -> it refills pad0 (lowest empty).
    backend.unplug(1)
    mgr.process_events()
    assert mgr.connection_status()[0] == "idle (pad0 absent)"
    backend.plug(2, StubJoystick(3, "Nintendo Switch Pro Controller"))
    mgr.process_events()
    assert mgr.connection_status()[0] == "pad0:switch_pro"


def test_manager_extra_pad_beyond_slots_is_ignored_with_message():
    backend = StubBackend(present=[StubJoystick(1, "Xbox"), StubJoystick(2, "Xbox")])
    mgr = ControllerManager(RP, {0: 0}, backend)  # only one slot
    assert mgr.connection_status()[0] == "pad0:xbox"
    assert any("all" in m and "filled" in m for m in mgr.drain_messages())


def test_manager_respects_max_slots_cap():
    backend = StubBackend(present=[])
    # 6 pad bindings but the cap is 5 (DESIGN §4: up to 5 pads + keyboard for the 6th).
    slot_map = {i: i for i in range(6)}
    mgr = ControllerManager(RP, slot_map, backend, max_slots=5)
    assert len(mgr.slots) == 5
    assert any("exceeds" in m for m in mgr.drain_messages())
