"""`/dash/game/fuel`: the bytes of its golden value, and when the feed sends which map."""

import hashlib
import math
from types import SimpleNamespace

import ntcore
import numpy as np
import pytest

from pwrdrive.config.models import ControlSource
from pwrdrive.core.model import load_field
from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim import record
from pwrdrive.dash_sim.fsd import Step
from pwrdrive.fakerobot.dash_feed import AUTO, FSD_CAPS, PRE_MATCH, TELEOP, DashFeed
from pwrdrive.fakerobot.fuel_display import SETTLE_S, hub_cells
from pwrdrive.sim2d.field2d import DEFAULT_FIELD

SHAPE = c.FUEL_ROWS, c.FUEL_COLS
START, TICK_US = 1_000_000_000, 20_000
CELLS = {  # (row, col): amount, seen
    (3, 5): (0.0, 1.0),
    (5, 50): (0.125, math.exp(-1.0)),
    (10, 20): (1.0, 0.5),
    (20, 10): (14.0, 1.0),
    (32, 66): (2.3, 0.2),
}
GOLDEN = {
    0: 0x01, 1: 0x43, 2: 0x21, 3: 0xFA, 390: 0x03, 695: 0x14, 1355: 0xFF, 2215: 0x2E,
    2422: 0xFF, 2601: 0x5E, 2906: 0x80, 3566: 0xFF, 4426: 0x33,
}  # fmt: skip
SHA256 = "ae285a337a49dc7f1b024be5ec5f9e7c8e9362570487a12a1f9a8dae13fa5ed6"


def test_golden_value():
    amount, seen = np.zeros((2, *SHAPE), np.float32)
    for at, (balls, share) in CELLS.items():
        amount[at], seen[at] = balls, share
    value = c.pack_fuel(amount, seen)
    assert len(value) == c.DASH_FUEL.size == 4427
    assert {k: b for k, b in enumerate(value) if b} == GOLDEN
    assert hashlib.sha256(value).hexdigest() == SHA256


def test_unpacks_the_golden_value():
    source, cell_mm, balls, conf = c.unpack_fuel(bytes(GOLDEN.get(k, 0) for k in range(4427)))
    assert (source, cell_mm) == (c.FuelSource.SIM_CAMERAS, 250)
    assert balls.shape == conf.shape == SHAPE
    got = {at: (int(balls[at]), int(conf[at])) for at in zip(*np.nonzero(conf), strict=True)}
    assert got == {(3, 5): (0, 255), (5, 50): (3, 94), (10, 20): (20, 128), (20, 10): (255, 255),
                   (32, 66): (46, 51)}  # fmt: skip


def test_ties_go_up_and_the_most_is_255():
    amount = np.zeros(SHAPE, np.float32)
    amount[0, :5] = 0.125, 0.375, 12.75, 12.8, 300.0
    assert list(c.unpack_fuel(c.pack_fuel(amount, amount))[2][0, :5]) == [3, 8, 255, 255, 255]


def test_another_shape_is_refused():
    with pytest.raises(ValueError, match="cells"):
        c.pack_fuel(np.zeros(SHAPE).T, np.zeros(SHAPE).T)


class Pilot:
    def __init__(self, maps_fuel: bool):
        self.maps_fuel, self.found = maps_fuel, None

    def fuel_map(self):
        return self.found

    def look(self, sim_time: float, balls=3.0, seen=1.0) -> None:
        amount, seen = (np.array(np.broadcast_to(x, SHAPE), np.float32) for x in (balls, seen))
        self.found = sim_time, amount, seen


class Feed:
    def __init__(self, maps_fuel: bool = True, record=None):
        self.inst = ntcore.NetworkTableInstance.create()
        match = SimpleNamespace(practice_drive=False)
        robots = [SimpleNamespace(control=ControlSource.HUMAN)]
        sim = SimpleNamespace(
            robot_alliance_names=["blue"],
            config=SimpleNamespace(robots=robots, match=match, seed=0, field_file=DEFAULT_FIELD),
        )
        self.pilot = Pilot(maps_fuel)
        self.driver = SimpleNamespace(
            pilot=self.pilot, engaged=False, field=SimpleNamespace(length=16.54, width=8.07),
            rules=SimpleNamespace(value=lambda: c.START_FSD), take_step=Step, path=lambda _s: None,
        )  # fmt: skip
        self.now = START
        self.sub = self.inst.getRawTopic(c.FUEL).subscribe(
            c.DASH_FUEL.type_string, b"",
            ntcore.PubSubOptions(sendAll=True, keepDuplicates=True, pollStorage=1000),
        )  # fmt: skip
        self.feed = DashFeed(self.inst, sim, now=lambda: self.now, boot=1, driver=self.driver,
                             robots_truth=True, record=record)  # fmt: skip

    def tick(self, sim_time: float, match_state: int = TELEOP) -> None:
        running = match_state in (AUTO, TELEOP)
        match = SimpleNamespace(match_state=match_state, elapsed=30.0, clock=100.0, running=running)
        state = SimpleNamespace(
            sim_time=sim_time, match=match, robot_pose=np.zeros((1, 3)),
            robot_vel=np.zeros((1, 6)), robot_quat=np.array([[1.0, 0.0, 0.0, 0.0]]),
        )  # fmt: skip
        self.feed.publish(state)
        self.now += TICK_US

    def sent(self) -> list[tuple[int, bytes]]:
        return [((v.time - START) // TICK_US, bytes(v.value)) for v in self.sub.readQueue()]


@pytest.fixture
def feed():
    made = []

    def make(*args) -> Feed:
        made.append(Feed(*args))
        return made[-1]

    yield make
    for f in made:
        f.sub.close()
        f.feed.close()
        ntcore.NetworkTableInstance.destroy(f.inst)


@pytest.mark.parametrize("who", [(TELEOP, False), (TELEOP, True), (AUTO, False)])
def test_five_a_second_of_the_tick_the_map_is_of(feed, who):
    match_state, engaged = who
    f = feed()
    f.driver.engaged = engaged
    for k in range(500):
        if k % 4 == 3:
            f.pilot.look(k * c.LOOP_S)
        f.tick(k * c.LOOP_S, match_state)
    sent = f.sent()
    ticks = [k for k, _ in sent]
    assert len(sent) == 50
    assert set(np.diff(ticks)) == {8, 12}
    assert all(k % 4 == 3 for k in ticks)


def test_a_look_before_the_step_has_the_timestamp_of_the_tick_before(feed):
    f = feed()
    f.tick(0.0)
    f.pilot.look(0.0)
    f.tick(c.LOOP_S)
    assert [k for k, _ in f.sent()] == [0]


def test_no_map_is_sent_twice_or_before_the_first_look(feed):
    f = feed()
    for k in range(30):
        f.tick(k * c.LOOP_S)
    assert f.sent() == []
    f.pilot.look(30 * c.LOOP_S)
    for k in range(30, 80):
        f.tick(k * c.LOOP_S)
    assert [k for k, _ in f.sent()] == [30]


def test_it_goes_on_after_a_reset(feed):
    f = feed()
    for k in range(40):
        f.pilot.look(k * c.LOOP_S)
        f.tick(k * c.LOOP_S)
    f.pilot.found = None
    f.tick(c.LOOP_S)
    for k in range(2, 42):
        f.pilot.look(k * c.LOOP_S)
        f.tick(k * c.LOOP_S)
    assert [k for k, _ in f.sent()] == [0, 10, 20, 30, 41, 50, 60, 70, 80]


def test_a_recording_longer_than_the_logs_buffer_has_every_value(feed, tmp_path):
    path = tmp_path / "long.wpilog"
    f = feed(True, path)
    for k in range(4000):
        if k % 4 == 0:
            f.pilot.look(k * c.LOOP_S)
        f.tick(k * c.LOOP_S)
        if k == 100:
            assert path.stat().st_size > 5 * c.DASH_FUEL.size
    f.feed.close()
    logged = record.read(path)["NT:" + c.FUEL].records
    assert [((t - START) // TICK_US, v) for t, v in logged] == f.sent()
    assert len(logged) == 400 and path.stat().st_size > 2**20


@pytest.mark.parametrize("maps_fuel", [False, True])
def test_the_capability_goes_with_the_driver(feed, maps_fuel):
    f = feed(maps_fuel)
    f.pilot.look(0.0)
    f.tick(0.0)
    assert f.feed.caps == FSD_CAPS | (c.CAP_FUEL if maps_fuel else 0)
    assert f.inst.getTopic(c.FUEL).exists() == maps_fuel
    assert len(f.sent()) == maps_fuel


HUBS = hub_cells(load_field(DEFAULT_FIELD).raw["hubs"])
OPEN, HUB = (3, 30), (16, 18)


def shown(f: Feed) -> tuple[np.ndarray, np.ndarray]:
    return c.unpack_fuel(f.sent()[-1][1])[2:]


def run(f: Feed, start: int, looks, match_state: int = TELEOP) -> None:
    """A look of (balls, seen) every fourth tick from tick `start` on."""
    for n, look in enumerate(looks):
        for k in range(start + 4 * n, start + 4 * n + 4):
            if k % 4 == 0:
                f.pilot.look(k * c.LOOP_S, *look)
            f.tick(k * c.LOOP_S, match_state)


def test_the_hubs_are_known_to_be_empty(feed):
    f = feed()
    assert HUBS.sum() == 50 and HUBS[HUB]
    run(f, 0, [(5.0, 0.0)])
    balls, conf = shown(f)
    assert (balls[HUBS] == 0).all() and (conf[HUBS] == 255).all()
    assert (balls[~HUBS] == 100).all() and (conf[~HUBS] == 0).all()


def test_a_cell_that_jumps_up_and_down_is_steady(feed):
    f = feed()
    run(f, 0, [(5.0 * (n % 2), 1.0) for n in range(100)])
    balls = [c.unpack_fuel(v)[2][OPEN] / 20 for k, v in f.sent() if k > 200]
    assert min(balls) > 2.0 and max(balls) < 3.0


@pytest.mark.parametrize("ticks", [2, 4, 10])
def test_it_settles_in_simulation_time_however_many_looks(feed, ticks):
    f = feed()
    f.pilot.look(0.0, 0.0)
    f.tick(0.0)
    for k in range(ticks, 61, ticks):
        f.now += 7 * TICK_US
        f.pilot.look(k * c.LOOP_S, 10.0)
        f.tick(k * c.LOOP_S)
    want = 10.0 * (1 - math.exp(-60 * c.LOOP_S / SETTLE_S))
    assert f.feed.display.shown()[0][OPEN] == pytest.approx(want)


def test_an_unknown_cell_stays_unknown_and_is_shown_at_once_when_seen(feed):
    f = feed()
    run(f, 0, [(0.0, 0.0)] * 20)
    assert (shown(f)[1][~HUBS] == 0).all()
    run(f, 80, [(6.0, 1.0)] * 3)
    balls, conf = shown(f)
    assert (balls[OPEN], conf[OPEN]) == (120, 255)


def test_how_recently_a_cell_was_seen_is_not_smoothed(feed):
    f = feed()
    run(f, 0, [(6.0, 1.0)] * 20)
    run(f, 80, [(6.0, 0.2)] * 3)
    assert shown(f)[1][OPEN] == 51


@pytest.mark.parametrize("how", ["reset", "clock", "match start"])
def test_nothing_of_one_match_is_left_in_the_next(feed, how):
    f = feed()
    run(f, 0, [(8.0, 1.0)] * 20, PRE_MATCH if how == "match start" else TELEOP)
    if how == "reset":
        f.pilot.found = None
        f.tick(0.0)
    run(f, 80 if how == "match start" else 0, [(1.0, 1.0)] * 3)
    assert shown(f)[0][OPEN] == 20


def test_the_drivers_own_map_is_only_read(feed):
    f = feed()
    for n in range(20):
        f.pilot.look(4 * n * c.LOOP_S, n % 5, 0.5)
        _, amount, seen = f.pilot.found
        amount.flags.writeable = seen.flags.writeable = False
        f.tick(4 * n * c.LOOP_S)
        assert (amount == n % 5).all() and (seen == 0.5).all()
        assert not any(np.shares_memory(a, b) for a in (amount, seen)
                       for b in (f.feed.display.balls, f.feed.display.known))  # fmt: skip
