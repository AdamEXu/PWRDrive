from __future__ import annotations

import re
from pathlib import Path

import pytest
from flightstick_rig import MS, TWIST, FakeDevice, FakeHid, Rig, X, Y, report, wait_for

from pwrdrive.control import flightstick, stick
from pwrdrive.control.flightstick import EXTAKE, INTAKE, SHOOT, STOW
from pwrdrive.control.source import ControlSource, RobotCommand
from pwrdrive.control.stick import Binding, HidApi, ReadOnly, StickReader, deadband, decode

ALL = dict(axes={X: 1.0, Y: -1.0, TWIST: -1.0}, buttons=(INTAKE, EXTAKE, STOW, SHOOT))


class Keyboard:
    COMMAND = RobotCommand(vx=1.25, intake_active=True)

    def poll(self):
        return self.COMMAND


def test_a_report_decodes_to_wpilib_axes_and_0_based_buttons():
    s = decode(report({X: -1.0, Y: 1.0, TWIST: 0.25}, buttons=(4, 31)), 7)
    assert s.t == 7 and s.axes[:3] == (-1.0, 1.0, pytest.approx(0.25, abs=1e-4))
    assert s.buttons == 1 << 4 | 1 << 31
    assert decode(report()[:50], 0) is None
    assert decode([0x03] + report()[1:], 0) is None


def test_a_centred_stick_commands_nothing():
    with Rig() as rig:
        assert isinstance(rig.source, ControlSource)
        assert rig.poll() == RobotCommand()


@pytest.mark.parametrize(
    "axis, value, vx, vy, omega",
    [
        (Y, -1.0, 1, 0, 0),
        (Y, 1.0, -1, 0, 0),
        (X, -1.0, 0, 1, 0),
        (X, 1.0, 0, -1, 0),
        (TWIST, -1.0, 0, 0, 1),
        (TWIST, 1.0, 0, 0, -1),
    ],
)
def test_full_deflection_each_way_is_the_full_envelope_on_that_axis_alone(
    axis, value, vx, vy, omega
):
    with Rig() as rig:
        cmd = rig.poll({axis: value})
        top, turn = rig.params.max_vel, rig.params.max_omega
        assert cmd == RobotCommand(vx=vx * top, vy=vy * top, omega=omega * turn)


def test_a_corner_reaches_the_per_axis_envelope_on_both_axes():
    with Rig() as rig:
        cmd = rig.poll({X: -1.0, Y: -1.0, TWIST: 1.0})
        assert (cmd.vx, cmd.vy) == (rig.params.max_vel, rig.params.max_vel)
        assert cmd.omega == -rig.params.max_omega


@pytest.mark.parametrize("v", [0.03, 0.049, 0.06, 0.25, 0.5, 0.9])
def test_the_response_is_the_robots_5_percent_deadband_and_linear_after_it(v):
    want = 0.0 if v <= 0.05 else (v - 0.05) / 0.95
    assert deadband(v) == pytest.approx(want) and deadband(-v) == pytest.approx(-want)
    with Rig() as rig:
        cmd = rig.poll({X: v, Y: -v, TWIST: v})
        assert cmd.vx == pytest.approx(want * rig.params.max_vel, abs=2e-4)
        assert cmd.vy == pytest.approx(-want * rig.params.max_vel, abs=2e-4)
        assert cmd.omega == pytest.approx(-want * rig.params.max_omega, abs=4e-4)


def test_red_turns_translation_around_and_leaves_twist():
    with Rig(red=True) as rig:
        cmd = rig.poll({X: 1.0, Y: -1.0, TWIST: -1.0})
        top, turn = rig.params.max_vel, rig.params.max_omega
        assert (cmd.vx, cmd.vy, cmd.omega) == (-top, top, turn)


def test_only_the_three_driving_axes_drive():
    with Rig() as rig:
        assert rig.poll({3: 1.0, 4: -1.0, 5: 1.0, 6: -1.0, 7: 1.0}) == RobotCommand()
    with pytest.raises(ValueError):
        Binding(twist=8)


@pytest.mark.parametrize("button", range(32))
def test_each_button_does_its_one_thing_and_the_rest_do_nothing(button):
    field = {17: "intake_active", 16: "extake", 3: "stow", 0: "shoot"}.get(button)
    want = RobotCommand(**{field: True}) if field else RobotCommand()
    with Rig() as rig:
        assert rig.poll(buttons=(button,)) == want


def test_a_press_acts_in_its_own_tick_and_a_release_within_40_ms():
    with Rig() as rig:
        assert not rig.poll().intake_active
        assert rig.poll(buttons=(INTAKE,)).intake_active
        for _ in range(50):
            assert rig.poll(buttons=(INTAKE,)).intake_active
        for _ in range(5):
            assert rig.poll().intake_active
        assert not rig.poll().intake_active
        assert not rig.poll().intake_active


@pytest.mark.parametrize("bounce_ms", [2, 5, 10, 20, 25])
def test_a_bouncing_button_reads_as_one_press(bounce_ms):
    with Rig() as rig:
        seen = []
        for down in (True, False, True, False, True, False, True):
            rig.put(buttons=(INTAKE,) if down else (), after_ms=bounce_ms)
            seen.append(rig.source.poll().intake_active)
        assert all(seen)
        rig.put(after_ms=30)
        assert not rig.source.poll().intake_active


def test_a_tap_between_two_ticks_counts():
    with Rig() as rig:
        rig.poll()
        rig.put(buttons=(INTAKE,))
        rig.put()
        rig.put()
        assert rig.source.poll().intake_active


def test_a_stick_silent_for_over_100_ms_commands_nothing_until_it_reports():
    with Rig() as rig:
        assert rig.poll(**ALL).vx == rig.params.max_vel
        rig.now += 100 * MS
        assert rig.source.poll().vx == rig.params.max_vel and not rig.source.lost
        rig.now += 1
        assert rig.source.poll() == RobotCommand() and rig.source.lost
        assert rig.poll(**ALL).vx == rig.params.max_vel and not rig.source.lost


@pytest.mark.parametrize(
    "error", [OSError("read error"), ValueError("not open"), RuntimeError("already open")]
)
@pytest.mark.parametrize("unplug", [True, False])
def test_a_read_error_stops_the_robot_says_so_and_the_stick_comes_back(unplug, error):
    with Rig(fallback=Keyboard()) as rig:
        cmd = rig.poll(**ALL)
        assert cmd.vx == rig.params.max_vel and cmd.intake_active and cmd.extake
        assert rig.source.label == "flightstick"

        rig.bus.error = error
        if unplug:
            rig.bus.plugged = False
        else:
            rig.bus.broken = True
        rig.lose()
        assert rig.source.poll() == RobotCommand()
        assert rig.source.lost and rig.source.label == "FLIGHTSTICK LOST"
        searches = rig.bus.darwin.restarts
        assert wait_for(lambda: rig.bus.darwin.restarts > searches + 5)
        assert rig.source.poll() == RobotCommand()
        assert len(rig.said) == 2 and "LOST" in rig.said[1] and "zero motion" in rig.said[1]

        rig.bus.replug()
        cmd = rig.poll({Y: -1.0})
        assert cmd == RobotCommand(vx=rig.params.max_vel)
        assert not rig.source.lost and rig.source.label == "flightstick"
        assert len(rig.said) == 3 and rig.said[2].startswith("back")


def test_the_stick_can_come_and_go_many_times():
    with Rig() as rig:
        for _ in range(10):
            assert rig.poll({TWIST: -1.0}).omega == rig.params.max_omega
            rig.bus.plugged = False
            rig.lose()
            assert rig.source.poll() == RobotCommand()
            rig.bus.replug()
        assert rig.poll({TWIST: -1.0}).omega == rig.params.max_omega
        assert rig.bus.opened == 11 and rig.bus.closed == 10


def test_a_stick_that_opens_but_never_reports_is_reopened():
    with Rig() as rig:
        rig.poll()
        opened = rig.bus.opened
        rig.now += 1001 * MS
        assert wait_for(lambda: rig.bus.opened > opened)
        assert any("no input report" in s for s in rig.said)
        assert rig.source.poll() == RobotCommand()
        assert rig.poll({Y: -1.0}).vx == rig.params.max_vel


def test_the_keyboard_drives_until_the_first_report_and_never_after_it():
    with Rig(fallback=Keyboard()) as rig:
        assert rig.source.poll() == Keyboard.COMMAND
        assert rig.source.label == "keyboard (no flightstick)" and not rig.source.lost
        assert rig.poll() == RobotCommand()
        rig.bus.plugged = False
        rig.lose()
        assert rig.source.poll() == RobotCommand()


def test_the_stick_is_opened_shared_after_a_fresh_start_of_hidapi():
    bus = FakeHid()
    api = HidApi(bus, bus.darwin)
    assert bus.darwin.restarts == 1
    found = api.find()
    assert bus.darwin.restarts == 2 and found["usage"] == 0x04
    api.open(found)
    assert bus.darwin.shared and bus.opened == 1
    api.find()
    bus.darwin.can_share = False
    with pytest.raises(OSError, match="exclusively"):
        api.open(found)
    assert bus.opened == 1


def test_the_real_hidapi_restarts_and_shares():
    hid = pytest.importorskip("hid")
    api = HidApi(hid)
    if api.darwin is not None:
        api.darwin.restart()
        api.hid.enumerate(1, 1)
        assert api.darwin._get() == 1
        assert api.darwin.share() and api.darwin._get() == 0


def test_an_opened_stick_offers_nothing_but_read_and_close():
    bus = FakeHid()
    api = HidApi(bus, bus.darwin)
    device = api.open(api.find())
    assert isinstance(device, ReadOnly) and not hasattr(device, "__dict__")
    assert {n for n in dir(device) if not n.startswith("_")} == {"read", "close"}
    for name in ("write", "send_feature_report", "send_output_report", "get_feature_report"):
        with pytest.raises(AttributeError):
            getattr(device, name)
        with pytest.raises(AssertionError, match="read only"):
            getattr(FakeDevice(bus), name)([0])
    assert len(bus.forbidden) == 4


def test_the_stick_code_names_no_hidapi_call_that_sends():
    sends = re.compile(r"\.write\b|send_|get_feature|hid_write|set_nonblocking")
    for module in (stick, flightstick):
        assert not sends.search(Path(module.__file__).read_text())


def test_the_live_check_prints_axes_commands_and_buttons(capsys, monkeypatch):
    bus = FakeHid()
    for _ in range(3):
        bus.reports.put(report({Y: -1.0}, buttons=(INTAKE,)))
    monkeypatch.setattr(flightstick, "SHOW_S", 0.0)
    flightstick.watch(HidApi(bus, bus.darwin), 0.3)
    out = capsys.readouterr().out
    assert "forward +3.50 m/s" in out and "axes +0.00 -1.00" in out
    assert re.search(r"button 17 TRIGGER +PRESSED +intake while held", out)
    assert "3 reports read" in out and bus.forbidden == []


def test_a_reader_that_never_finds_a_stick_says_so_once():
    bus, said = FakeHid(), []
    bus.plugged = False
    reader = StickReader(HidApi(bus, bus.darwin), report=said.append, reopen_s=0.002).start()
    assert wait_for(lambda: bus.darwin.restarts > 10)
    reader.close()
    assert len(said) == 1 and said[0].startswith("not found")
