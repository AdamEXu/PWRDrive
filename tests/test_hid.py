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
    control_map_lines,
    detect_pad_type,
    mapping_for,
    mapping_from_sdl,
    shape_stick,
)

RP = RobotParams()


# ---------------------------------------------------------------------------------------
# Fake SDL layer
# ---------------------------------------------------------------------------------------


class StubJoystick:
    """A fake pygame Joystick. Axes/buttons are mutable so tests can drive input."""

    def __init__(
        self,
        instance_id: int,
        name: str,
        naxes: int = 6,
        nbuttons: int = 12,
        trigger_axes: tuple[int, ...] = (2, 5),
    ):
        self._iid = instance_id
        self._name = name
        self._naxes = naxes
        self._nbuttons = nbuttons
        # Axes default to rest: sticks 0.0, triggers -1.0 (SDL rest). Which axes ARE the
        # triggers is per-pad: 2 & 5 on an Xbox, 4 & 5 on a Switch Pro.
        self.axes = [0.0] * naxes
        for t in trigger_axes:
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


@pytest.mark.parametrize("pad_type", [PadType.XBOX, PadType.SWITCH_PRO, PadType.GENERIC])
def test_pad_map_is_self_consistent(pad_type):
    """No input may be claimed twice, and every index must exist on the pad we assume."""
    m = mapping_for(pad_type)
    axes = [m.axis_lx, m.axis_ly, m.axis_rx, m.axis_ry, m.axis_lt, m.axis_rt]
    assert len(set(axes)) == len(axes), "two controls read the same axis"
    assert all(0 <= a < 6 for a in axes if a >= 0)
    # A trigger is an axis OR a button, never both, and always one of them.
    for axis, buttons in ((m.axis_lt, m.buttons_lt), (m.axis_rt, m.buttons_rt)):
        assert (axis >= 0) != bool(buttons)
    buttons = [m.button_lb, m.button_rb, *m.buttons_extake, *m.buttons_lt, *m.buttons_rt]
    assert len(set(buttons)) == len(buttons), "two actions share a button"
    assert all(b >= 0 for b in buttons)
    assert 0.0 < m.trigger_threshold < 1.0
    assert m.label_intake and m.label_extake and m.label_shoot


def test_switch_map_matches_the_measured_pro_controller():
    """Locks the layout read off a real Pro Controller (SDL 2.32.10 HIDAPI, macOS):
    lx a0, ly a1, rx a2, ry a3, ZL a4, ZR a5, L b9, R b10 — see hid.py's docstring. The
    Xbox table's XInput order would translate off the wrong axes."""
    m = mapping_for(PadType.SWITCH_PRO)
    assert (m.axis_lx, m.axis_ly, m.axis_rx, m.axis_ry) == (0, 1, 2, 3)
    assert (m.axis_lt, m.axis_rt) == (4, 5)
    assert (m.button_lb, m.button_rb) == (9, 10)
    assert m.buttons_extake == (0, 3)  # A (east) + Y (west)
    assert mapping_for(PadType.XBOX).axis_rx != m.axis_rx


def test_mapping_from_sdl_uses_the_pads_own_row():
    """The exact mapping SDL reported for the connected Pro Controller."""
    sdl = {
        "a": "b0", "b": "b1", "x": "b2", "y": "b3",
        "leftx": "a0", "lefty": "a1", "rightx": "a2", "righty": "a3",
        "lefttrigger": "a4", "righttrigger": "a5",
        "leftshoulder": "b9", "rightshoulder": "b10",
        "dpup": "b11", "platform": "Mac OS X",
    }
    m = mapping_from_sdl(sdl, mapping_for(PadType.XBOX))
    assert (m.axis_rx, m.axis_ry, m.axis_lt, m.axis_rt) == (2, 3, 4, 5)
    assert (m.button_lb, m.button_rb) == (9, 10)
    # Face buttons stay with the family table: a mapping row cannot say which physical
    # button an index is (SDL_GAMECONTROLLER_USE_BUTTON_LABELS).
    assert m.buttons_extake == mapping_for(PadType.XBOX).buttons_extake


def test_mapping_from_sdl_handles_digital_triggers_and_junk():
    row = (
        "030000007e0500000920000000000000,Nintendo Switch Pro Controller,"
        "a:b0,leftx:a0,lefty:a1,rightx:a2,righty:a3,lefttrigger:b6,righttrigger:b7,"
        "leftshoulder:b4,rightshoulder:b5,"
    )
    m = mapping_from_sdl(row, mapping_for(PadType.SWITCH_PRO))
    assert (m.axis_lt, m.buttons_lt) == (-1, (6,))
    assert (m.axis_rt, m.buttons_rt) == (-1, (7,))
    assert (m.button_lb, m.button_rb) == (4, 5)
    base = mapping_for(PadType.SWITCH_PRO)
    assert mapping_from_sdl(None, base) is base
    assert mapping_from_sdl({"leftx": "nonsense"}, base) is base


def test_digital_trigger_buttons_fire_intake_and_shoot():
    js = StubJoystick(1, "Nintendo Switch Pro Controller", nbuttons=16, trigger_axes=())
    m = mapping_from_sdl(
        {"lefttrigger": "b6", "righttrigger": "b7"}, mapping_for(PadType.SWITCH_PRO)
    )
    src = HidSource(RP, None)
    src.attach(js, PadType.SWITCH_PRO, m)
    assert not src.poll().intake_active
    js.buttons[7] = 1
    assert src.poll().intake_active
    js.buttons[6] = 1
    assert src.poll().shoot


def test_switch_pad_translates_off_its_own_right_stick():
    """A Pro Controller in the 4765 layout: right stick = axes 2/3, not the Xbox 3/4."""
    js = StubJoystick(1, "Nintendo Switch Pro Controller", trigger_axes=(4, 5))
    src = HidSource(RP, js, PadType.SWITCH_PRO, deadband=0.0, expo=0.0, stick_layout="4765")
    js.axes[3] = -1.0  # right stick UP -> +x (down the field)
    cmd = src.poll()
    assert cmd.vx == pytest.approx(RP.max_vel)
    assert cmd.vy == pytest.approx(0.0)
    js.axes[3] = 0.0
    js.axes[0] = -1.0  # left stick LEFT -> +omega (CCW)
    assert src.poll().omega == pytest.approx(RP.max_omega)


def test_manager_refines_the_mapping_from_the_backends_sdl_row():
    js = StubJoystick(7, "Nintendo Switch Pro Controller", trigger_axes=(4, 5))
    backend = StubBackend(present=[js])
    backend.sdl_mapping = lambda index: {"rightx": "a2", "righty": "a3", "rightshoulder": "b10"}
    manager = ControllerManager(RP, {0: 0}, backend, stick_layout="4765")
    manager.bind_present_pads()
    source = manager.source_for_robot(0)
    js.axes[3] = -1.0
    assert source.poll().vx == pytest.approx(RP.max_vel)


def test_control_map_lines_name_the_pads_own_buttons():
    switch = "\n".join(control_map_lines(PadType.SWITCH_PRO))
    assert "ZR" in switch and "A / Y" in switch and "RIGHT stick" in switch
    xbox = "\n".join(control_map_lines(PadType.XBOX, "standard"))
    assert "RT" in xbox and "B / X" in xbox and "LEFT stick" in xbox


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
    """4765 layout: RIGHT stick translates, LEFT stick X rotates (the real robot).
    Right stick axes are 3 (X) / 4 (Y)."""
    js = StubJoystick(1, "Xbox Controller")
    src = HidSource(RP, js, PadType.XBOX, deadband=0.1, expo=0.0, stick_layout="4765")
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
    """4765 layout: LEFT stick X (axis 0) rotates (left = +omega CCW)."""
    js = StubJoystick(1, "Xbox Controller")
    src = HidSource(RP, js, PadType.XBOX, deadband=0.1, expo=0.0, stick_layout="4765")
    js.axes[0] = -1.0  # left stick left -> +omega (CCW)
    cmd = src.poll()
    assert cmd.omega == pytest.approx(RP.max_omega, rel=1e-6)


def test_hidsource_standard_layout_left_stick_translates():
    """Default ("standard") layout: LEFT stick translates, RIGHT stick X rotates."""
    js = StubJoystick(1, "Xbox Controller")
    src = HidSource(RP, js, PadType.XBOX, deadband=0.1, expo=0.0)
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
    # Intake LATCHES on the press edge and STAYS on when the trigger is released, the way
    # the real driver station's flip switch does — it is not a hold-to-run button.
    js.axes[m.axis_rt] = 1.0
    assert src.poll().intake_active
    js.axes[m.axis_rt] = -1.0
    assert src.poll().intake_active, "intake must stay latched after release"
    # Left trigger pressed => shoot (an ordinary momentary press).
    js.axes[m.axis_lt] = 1.0
    assert src.poll().shoot
    js.axes[m.axis_lt] = -1.0
    # Press an extake button.
    js.buttons[m.buttons_extake[0]] = 1
    assert src.poll().extake
    js.buttons[m.buttons_extake[0]] = 0
    # The right bumper is the same toggle: pressing it now latches intake back OFF.
    js.buttons[m.button_rb] = 1
    assert not src.poll().intake_active
    js.buttons[m.button_rb] = 0
    src.poll()  # the release has to be SEEN before the next press is a new edge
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
    # Nothing is opened until the owner is inside a pumped event loop.
    assert not mgr.any_pad_connected()
    mgr.process_events()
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
    # Default ("standard") layout: LEFT stick translates -> push left-Y (axis 1) up for +x.
    js.axes[1] = -1.0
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
    mgr.bind_present_pads()
    assert mgr.connection_status()[0] == "pad0:xbox"
    assert any("all" in m and "filled" in m for m in mgr.drain_messages())


def test_manager_respects_max_slots_cap():
    backend = StubBackend(present=[])
    # 6 pad bindings but the cap is 5 (DESIGN §4: up to 5 pads + keyboard for the 6th).
    slot_map = {i: i for i in range(6)}
    mgr = ControllerManager(RP, slot_map, backend, max_slots=5)
    assert len(mgr.slots) == 5
    assert any("exceeds" in m for m in mgr.drain_messages())


def test_bind_present_pads_is_idempotent():
    backend = StubBackend(present=[StubJoystick(4, "Xbox Controller")])
    mgr = ControllerManager(RP, {0: 0}, backend)
    for _ in range(3):
        mgr.bind_present_pads()
        mgr.process_events()
    assert mgr.connection_status()[0] == "pad0:xbox"
    assert len([m for m in mgr.drain_messages() if "connected" in m]) == 1


# ---------------------------------------------------------------------------------------
# App wiring: a connected pad drives the human robot with no config edit
# ---------------------------------------------------------------------------------------


def _human_config(**controls):
    from pwrdrive.config.models import Config, ControlsConfig

    return Config(controls=ControlsConfig(**controls))


def test_default_config_gives_the_human_robot_a_pad_slot():
    """The default config declares no `pad`, and used to get the keyboard whatever was
    plugged in. Every human robot now gets a slot so a connected pad simply drives."""
    from pwrdrive.app.cli import _pad_slot_map

    assert _pad_slot_map(_human_config()) == {0: 0}
    assert _pad_slot_map(_human_config(auto_bind_pads=False)) == {}


def test_explicit_pad_bindings_keep_their_slots():
    from pwrdrive.app.cli import _pad_slot_map
    from pwrdrive.config.models import Alliance, Config, ControlSource, RobotEntry

    config = Config(
        robots=(
            RobotEntry(name="a", control=ControlSource.HUMAN),
            RobotEntry(name="b", alliance=Alliance.RED, control=ControlSource.HUMAN, pad="pad0"),
            RobotEntry(name="c", control=ControlSource.SCRIPTED),
        )
    )
    # b keeps pad0; a takes the lowest slot left over; c is not a driver.
    assert _pad_slot_map(config) == {0: 1, 1: 0}


@pytest.mark.parametrize(("layout", "translate_y_axis"), [("standard", 1), ("4765", 3)])
def test_connected_pad_drives_the_human_robot_the_way_the_app_wires_it(
    layout, translate_y_axis
):
    """The whole app path with a fake SDL layer: slot map -> manager -> sources, wired from
    the config the way ``run_windowed`` wires it. A translate-stick deflection must reach the
    robot's RobotCommand, and unplugging must hand the robot back to the keyboard.

    Both layouts are covered so this stays a test of BINDING, not of whichever stick
    assignment happens to be the default."""
    from pwrdrive.app.cli import _build_sources, _pad_slot_map
    from pwrdrive.control.keyboard import KeyboardSource

    config = _human_config(stick_layout=layout)
    js = StubJoystick(9, "Nintendo Switch Pro Controller", trigger_axes=(4, 5))
    backend = StubBackend(present=[js])
    manager = ControllerManager(
        RP,
        _pad_slot_map(config),
        backend,
        stick_layout=str(config.controls.stick_layout.value),
    )
    manager.process_events()

    keyboard = KeyboardSource(config.robot_params)
    sources = _build_sources(config, keyboard=keyboard, manager=manager)
    assert isinstance(sources[0], HidSource)

    js.axes[translate_y_axis] = -1.0  # translate stick UP -> +x at max speed
    cmd = sources[0].poll()
    assert cmd.vx == pytest.approx(config.robot_params.max_vel, rel=1e-6)

    backend.unplug(9)
    manager.process_events()
    assert _build_sources(config, keyboard=keyboard, manager=manager)[0] is keyboard


def test_no_pad_connected_falls_back_to_the_keyboard():
    from pwrdrive.app.cli import _build_sources, _pad_slot_map
    from pwrdrive.control.keyboard import KeyboardSource

    config = _human_config()
    manager = ControllerManager(RP, _pad_slot_map(config), StubBackend(present=[]))
    manager.process_events()
    keyboard = KeyboardSource(config.robot_params)
    assert _build_sources(config, keyboard=keyboard, manager=manager)[0] is keyboard
    # --no-pad / PWRDRIVE_NO_JOYSTICK build no manager at all; the keyboard still drives.
    assert _build_sources(config, keyboard=keyboard, manager=None)[0] is keyboard


# SDL's row for a Pro Controller calls the north button "x", for an Xbox pad "y".
@pytest.mark.build("box")
@pytest.mark.parametrize(
    ("name", "north", "sdl_row"),
    [
        ("Xbox Series X Controller", 3, None),
        ("Nintendo Switch Pro Controller", 2, {"a": "b0", "b": "b1", "x": "b2", "y": "b3",
                                               "leftshoulder": "b9", "rightshoulder": "b10"}),
        ("Some Generic Gamepad", 3, None),
    ],
)  # fmt: skip
def test_north_face_button_held_stows_to_top(name, north, sdl_row):
    from pwrdrive.app.cli import _controls_from_sources
    from pwrdrive.config.models import Config, FuelConfig, RobotEntry
    from pwrdrive.core.sim import Sim

    def plugged_in():
        js = StubJoystick(1, name, trigger_axes=(4, 5) if "Switch" in name else (2, 5))
        backend = StubBackend(present=[js])
        backend.sdl_mapping = lambda index: sdl_row
        manager = ControllerManager(RP, {0: 0}, backend)
        manager.process_events()
        return js, manager.source_for_robot(0)

    js, pad = plugged_in()
    for button in range(12):
        js.buttons[button] = 1
        assert pad.poll().stow is (button == north), f"button {button}"
        js.buttons[button] = 0
        assert pad.poll().stow is False, f"button {button} released"

    js, pad = plugged_in()
    no_fuel = FuelConfig(pool_size=0, depot_count=0, chute_count=0, preload=0)
    sim = Sim(Config(fuel=no_fuel, robots=(RobotEntry(name="r0", control="human"),)))
    state = sim.reset(0)

    def arm_after(ticks: int) -> float:
        nonlocal state
        for _ in range(ticks):
            state = sim.step(_controls_from_sources([pad], state, 1))
        return float(sim._wrist.u[0])

    middle, top = 0.100, 0.338
    assert arm_after(150) == pytest.approx(middle, abs=0.01)
    js.buttons[north] = 1
    assert arm_after(150) == pytest.approx(top, abs=0.02)
    assert arm_after(50) == pytest.approx(top, abs=0.02), "it does not stay there while held"
    js.buttons[north] = 0
    assert arm_after(150) == pytest.approx(middle, abs=0.02)


def _two_intaking_pads():
    backend = StubBackend(
        present=[StubJoystick(1, "Xbox Controller"), StubJoystick(2, "Xbox Controller")]
    )
    manager = ControllerManager(RP, {0: 0, 1: 1}, backend)
    manager.process_events()
    sources = [manager.source_for_robot(i) for i in (0, 1)]
    for js, source in zip(backend._present_at_init, sources, strict=True):
        js.axes[5] = 1.0
        assert source.poll().intake_active
        js.axes[5] = -1.0
        assert source.poll().intake_active, "the intake is not latched"
    return backend, manager, sources


def test_unplug_clears_the_intake_latch():
    backend, manager, (ours, other) = _two_intaking_pads()
    backend.unplug(1)
    manager.process_events()
    assert not ours.connected and other.connected
    assert [ours.poll().intake_active for _ in range(3)] == [False] * 3

    back = StubJoystick(7, "Xbox Controller")
    backend.plug(2, back)
    manager.process_events()
    assert ours.connected and manager.source_for_robot(0) is ours
    assert [ours.poll().intake_active for _ in range(3)] == [False] * 3
    assert other.poll().intake_active, "another driver's intake stopped"

    back.axes[5] = 1.0
    assert ours.poll().intake_active, "one press has to start it again"


def test_a_trigger_already_held_when_the_pad_returns_counts_as_a_press():
    backend, manager, (ours, _) = _two_intaking_pads()
    backend._present_at_init[0].axes[5] = 1.0
    assert not ours.poll().intake_active
    backend.unplug(1)
    manager.process_events()
    back = StubJoystick(7, "Xbox Controller")
    back.axes[5] = 1.0
    backend.plug(2, back)
    manager.process_events()
    assert ours.poll().intake_active
