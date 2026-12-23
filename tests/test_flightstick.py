from __future__ import annotations

import importlib
import random
import re
import subprocess
import threading
from pathlib import Path

import pytest
from flightstick_rig import (
    MS,
    TWIST,
    FakeDevice,
    FakeHid,
    Rig,
    X,
    Y,
    joystick,
    report,
    wait_for,
)

from pwrdrive.config.models import RobotParams
from pwrdrive.control import flightstick, stick
from pwrdrive.control.flightstick import (
    EXTAKE,
    INTAKE,
    SHOOT,
    STOW,
    Buttons,
    FlightstickSource,
    control_map_lines,
)
from pwrdrive.control.source import ControlSource, RobotCommand
from pwrdrive.control.stick import (
    Binding,
    HidApi,
    ReadOnly,
    Sample,
    StickReader,
    deadband,
    decode,
)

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


def test_a_release_followed_by_a_report_gap_acts_within_30_ms():
    with Rig() as rig:
        assert rig.poll(buttons=(INTAKE, EXTAKE)).intake_active
        rig.put()
        rig.now += 24 * MS
        cmd = rig.source.poll()
        assert cmd.intake_active and cmd.extake
        rig.now += 1 * MS
        assert rig.source.poll() == RobotCommand() and not rig.source.lost


def test_a_button_held_down_stays_held_through_a_report_gap():
    with Rig() as rig:
        assert rig.poll(buttons=(INTAKE,)).intake_active
        for _ in range(10):
            rig.now += 10 * MS
            assert rig.source.poll().intake_active
        assert rig.poll(buttons=(INTAKE,)).intake_active


def test_a_long_backlog_costs_a_few_reports_and_changes_nothing(monkeypatch):
    rng = random.Random(4765)
    followed = []
    follow = Buttons.follow
    monkeypatch.setattr(Buttons, "follow", lambda b, s: (followed.append(s), follow(b, s))[1])
    for _ in range(300):
        quick, slow = Buttons(), Buttons()
        t = 10_000 * MS
        for _ in range(3):
            reports = []
            for _ in range(rng.choice((0, 1, 3, 20, 400))):
                t += rng.choice((1, 5, 5, 5, 29, 30, 31, 60)) * MS
                bits = rng.getrandbits(32) & rng.getrandbits(32) & rng.getrandbits(32)
                reports.append(None if rng.random() < 0.03 else Sample(t, (0.0,) * 8, bits))
            now = t + rng.choice((0, 1, 10, 29, 30, 31, 80)) * MS
            for s in reports:
                follow(slow, s)
            followed.clear()
            quick.catch_up(reports, now)
            assert len(followed) <= 32 and followed[-1:] == reports[-1:]
            assert quick.held(now) == slow.held(now)
            t = now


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
        searches = rig.bus.lib.restarts
        assert wait_for(lambda: rig.bus.lib.restarts > searches + 5)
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


def test_a_stick_that_opens_but_never_reports_is_reopened_and_leaves_the_keyboard_driving():
    with Rig(fallback=Keyboard()) as rig:
        assert wait_for(lambda: rig.bus.opened == 1)
        for opened in (1, 2):
            assert wait_for(lambda opened=opened: rig.bus.opened > opened or rig.advance(1001))
            assert rig.source.poll() == Keyboard.COMMAND and not rig.source.lost
        assert rig.bus.closed >= 2 and rig.reader.reports == 0
        assert len(rig.said) == 1 and "no input report for 1.0 s" in rig.said[0]
        assert "zero motion" not in rig.said[0] and "keyboard fallback still" in rig.said[0]
        assert rig.poll({Y: -1.0}).vx == rig.params.max_vel
        assert rig.said[1].startswith("opened")


def test_a_stick_that_goes_silent_is_reopened():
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


@pytest.mark.parametrize(
    "before",
    [
        lambda bus, api: None,
        lambda bus, api: api.find(),
        lambda bus, api: api.darwin.share(),
        lambda bus, api: (api.find(), api.darwin.share(), api.darwin.restart()),
        lambda bus, api: (api.find(), bus.api()),
        lambda bus, api: (api.find(), bus.api().find()),
    ],
    ids=["nothing", "find", "share", "restart", "another api", "another search"],
)
def test_the_stick_is_opened_shared_whatever_came_before(before):
    bus = FakeHid()
    api = bus.api()
    before(bus, api)
    api.open(joystick(bus.path))
    assert bus.exclusive == [False]


def test_every_search_starts_hidapi_afresh():
    bus = FakeHid()
    api = bus.api()
    assert bus.lib.restarts == 1
    assert api.find()["usage"] == 0x04 and bus.lib.restarts == 2


def test_hidapi_that_cannot_share_opens_nothing():
    bus = FakeHid()
    api = bus.api()
    bus.lib.can_share = False
    with pytest.raises(OSError, match="exclusively"):
        api.open(api.find())
    bus.lib.can_share, bus.lib.hid_init = True, lambda: -1
    api = bus.api()
    with pytest.raises(OSError, match="exclusively"):
        api.open(joystick(bus.path))
    assert bus.opened == 0


def test_a_stick_that_opened_exclusively_is_closed_at_once():
    bus = FakeHid()
    api = bus.api()
    bus.during_open = lambda: bus.lib.hid_darwin_set_open_exclusive(1)
    with pytest.raises(OSError, match="closed it again"):
        api.open(api.find())
    assert bus.exclusive == [True] and bus.closed == 1


def test_a_search_on_another_thread_cannot_turn_an_open_exclusive():
    bus = FakeHid()
    api, other = bus.api(), bus.api()
    found = api.find()
    searches = []

    def search():
        bus.during_open = None
        searches.append(threading.Thread(target=other.find))
        searches[0].start()
        searches[0].join(0.1)

    bus.during_open = search
    api.open(found)
    searches[0].join(3.0)
    assert bus.exclusive == [False] and not searches[0].is_alive()


def test_the_real_hidapi_searches_afresh_and_keeps_shared_mode_through_an_open():
    api = HidApi(pytest.importorskip("hid"))
    nowhere = joystick(b"no such device")
    if api.darwin is None:
        pytest.skip("only macOS has an exclusive mode")
    assert api.darwin.share()
    api.find()
    assert not api.darwin.shared(), "find did not restart hidapi"
    for restarted in (False, True):
        if restarted:
            api.darwin.restart()
        with pytest.raises(OSError, match="open failed"):
            api.open(nowhere)
        assert api.darwin.shared()


def test_the_lowest_interface_and_then_the_lowest_path_is_found():
    bus = FakeHid()
    bus.plugged = False
    bus.others = [
        joystick(b"a", interface=-1),
        joystick(b"b", interface=2),
        joystick(b"d", interface=1),
        joystick(b"c", interface=1),
        {**joystick(b"0", interface=0), "usage_page": 0xFF00},
        {**joystick(b"0", interface=0), "usage": 0x06},
    ]
    order = []
    while (found := bus.api().find()) is not None:
        order.append(found["path"])
        bus.others.remove(found)
    assert order == [b"c", b"d", b"b", b"a"]


@pytest.mark.parametrize("serials", [("L", "R"), ("", ""), ("same", "same")])
def test_the_stick_chosen_first_is_kept_with_a_second_one_plugged_in(serials):
    bus = FakeHid()
    bus.serial = serials[0]
    bus.others = [joystick(b"DevSrvsID:2", serials[1])]
    with Rig(bus) as rig:
        rig.poll()
        chosen = rig.bus.opened_path
        assert chosen == b"DevSrvsID:1" and "DevSrvsID:1" in rig.said[0]

        rig.bus.plugged = False
        rig.lose()
        opened, searches = rig.bus.opened, rig.bus.lib.restarts
        assert wait_for(lambda: rig.bus.lib.restarts > searches + 5)
        assert rig.bus.opened == opened and rig.source.poll() == RobotCommand()

        rig.bus.replug(b"DevSrvsID:9")
        assert rig.poll({Y: -1.0}).vx == rig.params.max_vel
        assert rig.bus.opened_path == b"DevSrvsID:9"


def test_the_chosen_stick_is_kept_when_a_lower_path_appears_beside_it():
    bus = FakeHid()
    bus.path = b"DevSrvsID:5"
    api = bus.api()
    api.open(api.find())
    bus.others = [joystick(b"DevSrvsID:2")]
    assert api.find()["path"] == b"DevSrvsID:5"


def test_a_stick_with_another_serial_number_never_takes_the_chosen_ones_place():
    bus = FakeHid()
    bus.serial = "L"
    api = bus.api()
    api.open(api.find())
    bus.plugged = False
    bus.others = [joystick(b"DevSrvsID:7", "R")]
    assert api.find() is None
    bus.others.append(joystick(b"DevSrvsID:8", "L"))
    assert api.find()["path"] == b"DevSrvsID:8"


def test_the_start_up_line_says_which_stick():
    bus = FakeHid()
    bus.serial = "F2-0042"
    with Rig(bus) as rig:
        rig.poll()
        assert "serial F2-0042, path DevSrvsID:1" in rig.said[0]


def test_the_reader_ends_quietly_when_the_stick_will_not_close(monkeypatch):
    crashes = []
    monkeypatch.setattr(threading, "excepthook", crashes.append)
    with Rig() as rig:
        rig.poll()
        rig.bus.close_error = OSError("close failed")
    assert rig.bus.closed == 1 and crashes == [] and not rig.reader._thread.is_alive()


@pytest.mark.parametrize("plugged", [True, False])
def test_the_readers_thread_lets_go_of_hidapi_before_it_ends(plugged):
    bus = FakeHid()
    bus.plugged = plugged
    reader = StickReader(bus.api(), report=lambda _: None).start()
    assert wait_for(
        lambda: bus.opened == 1 if plugged else bus.lib.restarts == 2 and bus.lib.running
    )
    reader.close()
    assert bus.closed == bus.opened and not bus.lib.running
    bus.lib.hid_exit()


def test_the_readers_thread_lets_go_of_the_real_hidapi(monkeypatch):
    monkeypatch.setattr(stick, "PID", 0x0001)
    api = HidApi(pytest.importorskip("hid"))
    if api.darwin is None:
        pytest.skip("only macOS ties hidapi to a thread")
    said = []
    reader = StickReader(api, report=said.append).start()
    assert wait_for(lambda: said)
    assert api.darwin.share()
    reader.close()
    api.darwin._init()
    assert not api.darwin.shared(), "hidapi was still running after the reader's thread ended"


def test_the_report_count_is_read_under_the_readers_lock():
    reader, got = StickReader(FakeHid().api()), []
    with reader._lock:
        t = threading.Thread(target=lambda: got.append(reader.reports), daemon=True)
        t.start()
        t.join(0.05)
        assert got == []
    t.join(3.0)
    assert got == [0]


def test_the_control_map_says_which_way_forward_is():
    blue, red = "\n".join(control_map_lines()), "\n".join(control_map_lines(red=True))
    assert "push = +x" in blue and "push = -x" not in blue
    assert "push = -x" in red and "W = +x" in red and "flip when the stick takes over" in red


DASH_SIM = "8e3ade5"


@pytest.fixture
def dash_sim(tmp_path, monkeypatch):
    """`pwrdrive/dash_sim/stick.py` of feat/dash-sim-stick, from this repository's history."""
    package = tmp_path / "dash_sim_reference"
    package.mkdir()
    for name in ("__init__", "stick", "fsd", "contract", "commands"):
        try:
            source = subprocess.run(
                ["git", "show", f"{DASH_SIM}:pwrdrive/dash_sim/{name}.py"],
                cwd=Path(__file__).parent,
                capture_output=True,
                check=True,
            ).stdout
        except (OSError, subprocess.CalledProcessError):
            pytest.skip(f"commit {DASH_SIM} (dash_sim's stick code) is not in this checkout")
        (package / f"{name}.py").write_bytes(source)
    monkeypatch.syspath_prepend(tmp_path)
    return importlib.import_module("dash_sim_reference.stick")


class Feed:
    """A `StickReader` without the thread, for both programs' sources."""

    def __init__(self, decode):
        self.now, self.decode, self.reports, self.new = 10**12, decode, 1, []

    def clock(self):
        return self.now

    def put(self, data):
        self.new.append(None if data is None else self.decode(data, self.now))

    def take(self):
        out, self.new = self.new, []
        return out


def test_the_drive_commands_are_dash_sims_bit_for_bit(dash_sim):
    rng, params = random.Random(8), RobotParams()
    ours, theirs = Feed(decode), Feed(dash_sim.decode)
    source = FlightstickSource(params, ours)
    live = dash_sim.LiveStick(theirs, dash_sim.Binding(), theirs.clock)
    scale = (params.max_vel, params.max_vel, params.max_omega)
    moving = 0
    for _ in range(20_000):
        for _ in range(rng.choice((0, 1, 4, 4, 4, 5))):
            values = [rng.choice((-1.0, 1.0, 0.0, rng.uniform(-0.06, 0.06), rng.uniform(-1, 1)))
                      for _ in range(8)]  # fmt: skip
            data = report(dict(enumerate(values)), [b for b in range(32) if rng.random() < 0.1])
            data = None if rng.random() < 0.005 else data
            step = rng.choice((1, 5, 5, 5, 50)) * MS
            for feed in (ours, theirs):
                feed.now += step
                feed.put(data)
        wait = rng.choice((0, 0, 1, 100 * MS, 100 * MS + 1))
        ours.now += wait
        theirs.now += wait
        cmd, k = source.poll(), live()
        want = [dash_sim.deadband(v, live.deadband) * s
                for v, s in zip((k.x, k.y, k.r), scale, strict=True)]  # fmt: skip
        assert [cmd.vx, cmd.vy, cmd.omega] == want
        moving += any(want)
    assert 5_000 < moving < 19_000


def test_an_opened_stick_offers_nothing_but_read_and_close():
    bus = FakeHid()
    api = bus.api()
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
    flightstick.watch(bus.api(), 0.3)
    out = capsys.readouterr().out
    assert "forward +3.50 m/s" in out and "axes +0.00 -1.00" in out
    assert re.search(r"button 17 TRIGGER +PRESSED +intake while held", out)
    assert "3 reports read" in out and bus.forbidden == []


def test_a_reader_that_never_finds_a_stick_says_so_once():
    bus, said = FakeHid(), []
    bus.plugged = False
    reader = StickReader(bus.api(), report=said.append, reopen_s=0.002).start()
    assert wait_for(lambda: bus.lib.restarts > 10)
    reader.close()
    assert len(said) == 1 and said[0].startswith("not found")
