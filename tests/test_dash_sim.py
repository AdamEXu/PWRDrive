import math
import subprocess
import sys
import tomllib

import ntcore
import numpy as np
import pytest

from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim import field_2026, kernel
from pwrdrive.dash_sim.commands import CommandHandler
from pwrdrive.dash_sim.contract import Ack, Drive
from pwrdrive.dash_sim.paths import disagreement
from pwrdrive.dash_sim.server import GAVE_UP, Options, SimRobot, mode_at, parse_cycle
from pwrdrive.dash_sim.world import DEFAULT_DRIVER, FRONT_X, STARTING_LINE_X, Mode, SimWorld
from pwrdrive.learned_driving.config import TICK
from pwrdrive.learned_driving.shield import PARTNER_HARD_MPS, Intervention

BOOT = 12345
OPTIONS = ["Left", "Right"]


def hexbytes(text: str) -> bytes:
    return bytes.fromhex(text.replace(" ", ""))


def test_golden_bytes():
    assert c.pack_state(Drive.HUMAN, c.Alliance.RED) == hexbytes("03 01")
    assert c.pack_clock(c.Period.TELEOP, True, 135) == hexbytes("02 01 87 00")
    assert c.pack_clock(c.Period.NONE, False, c.NO_CLOCK) == hexbytes("00 00 ff ff")
    motion = hexbytes("0000803F 00000040 0000003F" + "00" * 12 + "01")
    assert c.pack_motion(1.0, 2.0, 0.5, 0, 0, 0, True) == motion
    assert c.unpack_motion(motion) == (1.0, 2.0, 0.5, 0.0, 0.0, 0.0, True)
    assert c.pack_path([(1.0, 2.0)]) == hexbytes("0000803F 00000040")
    assert c.hello(123456789, c.CAP_FSD) == [1, 3, 2027, 0, 123456789, 1]


def test_struct_types_and_sizes():
    sizes = {s.type_string: s.size for s in c.STRUCTS}
    assert sizes == {
        "struct:DashState": 2,
        "struct:DashClock": 4,
        "struct:DashMotion": 25,
        "struct:DashPathPoint": 8,
        "struct:DashPathMeta": 9,
        "struct:DashRobot": 12,
        "struct:DashFsd": 9,
        "struct:DashFsdRefusal": 3,
        "struct:DashFuel": 4427,
    }
    assert c.TOPICS[c.PATH].type_string == "struct:DashPathPoint[]"
    keep = {name for name, t in c.TOPICS.items() if t.keep_duplicates}
    assert keep == {c.MOTION, c.PATH, c.PATH_META, c.ROBOTS, c.ACK, c.FSD_REFUSAL, c.FUEL}


def test_non_finite_motion_is_never_sent():
    x, *_, localized = c.unpack_motion(c.pack_motion(math.nan, 1, 2, 3, 4, 5, True))
    assert (x, localized) == (0.0, False)
    x, *_, localized = c.unpack_motion(c.pack_motion(1e39, 1, 2, 3, 4, 5, True))
    assert (x, localized) == (0.0, False)


class Commands:
    def __init__(self):
        self.handler = CommandHandler(BOOT)
        self.selected = None

    def send(self, drive, *cmd):
        def select(name):
            self.selected = name

        return self.handler.handle(list(cmd), drive, OPTIONS, select)


def test_selects_an_offered_auto_or_none_while_parked():
    h = Commands()
    assert h.send(Drive.PARKED, "12345", "7", "auto.select", "Left") == [7, Ack.APPLIED]
    assert h.selected == "Left"
    assert h.send(Drive.PARKED, "12345", "8", "auto.select", "") == [8, Ack.APPLIED]
    assert h.selected == ""


def test_refuses_while_not_parked():
    h = Commands()
    for k, drive in enumerate((Drive.HOLD, Drive.HUMAN, Drive.FSD, Drive.AUTO, Drive.FAULT, None)):
        assert h.send(drive, "12345", str(9 + k), "auto.select", "Left") == [9 + k, 1]
    assert h.selected is None


def test_wrong_boot_unknown_command_and_bad_arguments():
    h = Commands()
    assert h.send(Drive.PARKED, "999", "10", "auto.select", "Left") == [10, Ack.WRONG_BOOT_ID]
    assert h.send(Drive.PARKED, "12345", "11", "intake.speed", "1") == [11, 3]
    assert h.send(Drive.PARKED, "12345", "12", "auto.select", "Middle") == [12, 2]
    assert h.send(Drive.PARKED, "12345", "13", "auto.select") == [13, 2]
    assert h.selected is None


@pytest.mark.parametrize(
    "cmd, ack",
    [
        ((), [-1, 5]),
        (("12345",), [-1, 5]),
        (("12345", "50"), [50, 5]),
        (("boot", "50", "auto.select", "Left"), [50, 5]),
        (("", "50", "auto.select", "Left"), [50, 5]),
        (("12345", "x", "auto.select", "Left"), [-1, 5]),
        (("12345", "", "auto.select", "Left"), [-1, 5]),
        (("12345", " 50", "auto.select", "Left"), [-1, 5]),
        (("12345", "5_0", "auto.select", "Left"), [-1, 5]),
        (("12345", "0", "auto.select", "Left"), [-1, 5]),
        (("12345", "-7", "auto.select", "Left"), [-1, 5]),
        (("12345", str(2**31), "auto.select", "Left"), [-1, 5]),
        (("12345", "+9", "auto.select", "Left"), [-1, 5]),
        (("+12345", "9", "auto.select", "Left"), [9, 5]),
    ],
)
def test_a_malformed_command_is_answered_and_uses_nothing_up(cmd, ack):
    h = Commands()
    assert h.send(Drive.PARKED, *cmd) == ack
    assert ack[1] == Ack.MALFORMED
    assert h.selected is None
    assert h.handler.seen == set()


def test_a_malformed_nonce_can_then_be_sent_well_formed():
    h = Commands()
    assert h.send(Drive.PARKED, "12345", "60") == [60, Ack.MALFORMED]
    assert h.send(Drive.PARKED, "boot", "60", "auto.select", "Left") == [60, Ack.MALFORMED]
    assert h.selected is None
    assert h.send(Drive.PARKED, "12345", "60", "auto.select", "Left") == [60, Ack.APPLIED]
    assert h.selected == "Left"


def test_nonce_range_edges():
    h = Commands()
    for nonce in ("1", str(2**31 - 1)):
        assert h.send(Drive.PARKED, "12345", nonce, "auto.select", "Left") == [int(nonce), 0]


def test_a_nonce_is_used_up_whatever_the_answer():
    h = Commands()
    assert h.send(Drive.HUMAN, "12345", "20", "auto.select", "Left") == [20, Ack.NOT_ALLOWED]
    assert h.send(Drive.PARKED, "12345", "20", "auto.select", "Left") == [20, Ack.NOT_ALLOWED]
    assert h.send(Drive.PARKED, "12345", "21", "auto.select", "Middle") == [21, 2]
    assert h.send(Drive.PARKED, "12345", "21", "auto.select", "Left") == [21, 1]
    assert h.selected is None


def test_a_wrong_boot_does_not_use_up_the_nonce():
    h = Commands()
    assert h.send(Drive.PARKED, "999", "30", "auto.select", "Left") == [30, 4]
    assert h.send(Drive.PARKED, "12345", "30", "auto.select", "Left") == [30, 0]
    assert h.selected == "Left"


def test_nonces_need_not_increase():
    h = Commands()
    for nonce in ("900", "5", "77", "1234567890"):
        assert h.send(Drive.PARKED, "12345", nonce, "auto.select", "Right") == [int(nonce), 0]


def test_a_republished_command_is_not_applied_again():
    h = Commands()
    assert h.send(Drive.PARKED, "12345", "40", "auto.select", "Left") == [40, 0]
    h.send(Drive.PARKED, "12345", "41", "auto.select", "Right")
    assert h.send(Drive.PARKED, "12345", "40", "auto.select", "Left") == [40, 1]
    assert h.selected == "Right"


def test_nonces_are_remembered_for_the_whole_boot():
    h = Commands()
    h.send(Drive.PARKED, "12345", "1", "auto.select", "Left")
    for n in range(2, 200):
        h.send(Drive.PARKED, "12345", str(n), "auto.select", "Right")
    assert h.send(Drive.PARKED, "12345", "1", "auto.select", "Left") == [1, 1]
    assert h.selected == "Right"


def test_cycle():
    cycle = parse_cycle("parked:2,HUMAN:3,FSD:5")
    assert [mode_at(cycle, t) for t in (0, 1.99, 2, 4.99, 5, 9.99, 10)] == [
        Mode.PARKED, Mode.PARKED, Mode.HUMAN, Mode.HUMAN, Mode.FSD, Mode.FSD, Mode.PARKED,
    ]  # fmt: skip


def test_plan_field_is_up_to_date():
    text = field_2026.render(tomllib.loads(field_2026.SOURCE.read_text()))
    assert field_2026.PLAN.read_text() == text


needs_driver = pytest.mark.skipif(not DEFAULT_DRIVER.exists(), reason="driver.npz is missing")


class FakeClock:
    def __init__(self):
        self.us = 1_000_000_000

    def __call__(self) -> int:
        return self.us


@pytest.fixture(scope="module")
def run():
    """12 s of a simulated robot on a local NT instance, read back through local subscribers."""
    inst = ntcore.NetworkTableInstance.create()
    opts = ntcore.PubSubOptions(sendAll=True, pollStorage=2000, keepDuplicates=True)
    subs = {
        name: inst.getRawTopic(name).subscribe(c.TOPICS[name].type_string, b"", opts)
        for name in (c.STATE, c.CLOCK, c.MOTION, c.PATH)
    }
    subs[c.AUTO_SELECTED] = inst.getStringTopic(c.AUTO_SELECTED).subscribe("", opts)
    ack = inst.getIntegerArrayTopic(c.ACK).subscribe([], opts)
    cmd = inst.getStringArrayTopic(c.CMD).publish()
    clock = FakeClock()
    world = SimWorld("2026", seed=0)
    options = Options(cycle=parse_cycle("PARKED:2,FSD:6,HUMAN:4"), teleop_clock_s=140.0)
    robot = SimRobot(world, options, inst, now=clock)
    hello = inst.getIntegerArrayTopic(c.HELLO).subscribe([]).get()
    got = {name: [] for name in subs} | {c.ACK: []}
    sent = [
        (1.0, [str(robot.boot), "5", "auto.select", "Left"]),
        (1.5, [str(robot.boot), "5", "auto.select", "Right"]),
        (1.6, [str(robot.boot + 1), "6", "auto.select", "Right"]),
        (3.0, [str(robot.boot), "7", "auto.select", "Right"]),
        (3.2, [str(robot.boot), "0", "auto.select", "Right"]),
        (3.4, [str(robot.boot), "x", "auto.select", "Right"]),
    ]
    for _ in range(600):
        for at, value in sent:
            if robot.loops == round(at / c.LOOP_S):
                cmd.set(value)
        robot.loop()
        for name, sub in subs.items():
            got[name] += [(v.time, v.value) for v in sub.readQueue()]
        got[c.ACK] += [(v.time, list(v.value)) for v in ack.readQueue()]
        clock.us += 20_000
    robot.close()
    ntcore.NetworkTableInstance.destroy(inst)
    return {"got": got, "hello": list(hello), "boot": robot.boot, "start": 1_000_000_000}


@needs_driver
def test_hello(run):
    assert run["hello"] == [1, 3, 2027, 0, run["boot"], 127]
    assert 0 <= run["boot"] < 2**31


@needs_driver
def test_state_goes_out_on_change_from_the_first_loop(run):
    states = [(t, c.unpack_state(v)) for t, v in run["got"][c.STATE]]
    assert states[0][0] == run["start"]
    assert [s for _, s in states] == [(1, 2), (5, 2), (3, 2)]
    assert [t - run["start"] for t, _ in states[1:]] == [2_000_000, 8_000_000]


@needs_driver
def test_motion_rates(run):
    times = np.array([t for t, _ in run["got"][c.MOTION]]) - run["start"]
    parked = times[times < 2_000_000]
    enabled = times[times >= 2_000_000]
    assert len(enabled) == 500
    assert set(np.diff(enabled)) == {20_000}
    assert set(np.diff(parked)) == {200_000}


@needs_driver
def test_clock_ticks_once_a_second_while_enabled(run):
    clocks = [(t - run["start"], c.unpack_clock(v)) for t, v in run["got"][c.CLOCK]]
    assert clocks[0] == (0, (0, False, 65535))
    running = [(t, v) for t, v in clocks if v[0] == c.Period.TELEOP]
    assert running[0] == (2_000_000, (2, True, 140))
    assert [v[2] for _, v in running] == list(range(140, 130, -1))
    assert set(np.diff([t for t, _ in running])) == {1_000_000}


@needs_driver
def test_path_rate_spacing_and_timestamps(run):
    motion = {t: c.unpack_motion(v) for t, v in run["got"][c.MOTION]}
    paths = [(t, c.unpack_path(v)) for t, v in run["got"][c.PATH]]
    times = np.array([t for t, _ in paths]) - run["start"]
    assert times[0] == 2_000_000
    assert set(np.diff(times)) == {100_000}
    assert all(len(p) == 16 for _, p in paths)
    errors = []
    for t, p in paths:
        assert p[0] == pytest.approx(motion[t][:2], abs=1e-6)
        if t + 3_000_000 < run["start"] + 8_000_000:
            for k in range(16):
                real = motion[t + k * 200_000][:2]
                errors.append(math.dist(p[k], real))
    assert np.percentile(errors, 90) < 0.25


@needs_driver
def test_acks(run):
    assert [v for _, v in run["got"][c.ACK]] == [[5, 0], [5, 1], [6, 4], [7, 1], [-1, 5], [-1, 5]]
    assert [v for _, v in run["got"][c.AUTO_SELECTED]] == ["", "Left"]


@needs_driver
def test_the_practice_clock_holds_while_disabled():
    world = SimWorld("2026", seed=5)
    options = Options(cycle=parse_cycle("PARKED:1,HUMAN:3,PARKED:2,HUMAN:2"), teleop_clock_s=140)
    robot = SimRobot(world, options, ntcore.NetworkTableInstance.create(), now=FakeClock())
    clocks = []
    for _ in range(400):
        robot.loop()
        clocks.append(c.unpack_clock(robot._clock()))
    robot.close()
    assert set(clocks[:50]) == {(c.Period.NONE, False, c.NO_CLOCK)}
    assert clocks[50] == (c.Period.TELEOP, True, 140)
    assert clocks[199] == (c.Period.TELEOP, True, 138)
    assert set(clocks[200:300]) == {(c.Period.TELEOP, False, 138)}
    assert clocks[300] == (c.Period.TELEOP, True, 137)
    assert clocks[-1] == (c.Period.TELEOP, True, 136)


@needs_driver
def test_our_robot_starts_on_its_starting_line_by_seed():
    starts = {}
    for seed in range(8):
        world = SimWorld("2026", seed=seed)
        x, y, yaw, vx, vy, omega = world.pose()
        assert x + world.w["half"][0] == pytest.approx(FRONT_X)
        assert STARTING_LINE_X - 0.0254 <= x + world.w["half"][0] <= STARTING_LINE_X + 0.0254
        assert (yaw, vx, vy, omega) == (0.0, 0.0, 0.0, 0.0)
        assert SimWorld("2026", seed=seed).pose()[:2] == (x, y)
        starts[seed] = (x, y)
        for _ in range(round(2 / TICK)):
            world.step()
        world.set_mode(Mode.AUTO)
        assert world.pose()[:2] in [p[:2] for p in world.start_poses()]
    assert len(set(starts.values())) >= 3


@needs_driver
def test_a_red_robot_starts_on_the_mirror_of_the_blue_poses():
    world = SimWorld("2026", seed=3)
    blue = world.start_poses()
    world.w["team"][0] = 1
    red = world.start_poses()
    L, W = world.F.length, world.F.width
    for (bx, by, byaw), (rx, ry, ryaw) in zip(blue, red, strict=True):
        assert (rx, ry, ryaw) == pytest.approx((L - bx, W - by, byaw + math.pi))


@needs_driver
def test_our_human_driver_drives_at_our_top_speed():
    for seed in (1, 2, 3):
        world = SimWorld("2026", seed=seed)
        assert world.w["speed"][0] == world.w["max_speed"][0] > 2.0
        travelled, (x0, y0, *_) = 0.0, world.pose()
        for _ in range(round(12 / TICK)):
            world.step()
            x, y, *_ = world.pose()
            travelled, x0, y0 = travelled + math.hypot(x - x0, y - y0), x, y
        assert travelled > 5.0, seed


@needs_driver
def test_our_human_driver_leaves_the_others_random_numbers_alone():
    world = SimWorld("2026", seed=7)
    for _ in range(40):
        world.step()
    human, driver = world.state.copy(), world.state.copy()
    kernel.to_driver(driver, world.K)
    own = world.own.copy()
    kernel.begin(human, world.F, world.K, np.zeros(3, np.float32), own)
    kernel.begin(driver, world.F, world.K, np.zeros(3, np.float32), world.own.copy())
    assert own[0] != world.own[0]
    assert human["rng"][0] == driver["rng"][0]


@needs_driver
@pytest.mark.parametrize("mode", [Mode.HUMAN, Mode.FSD])
def test_a_prediction_is_repeatable_and_changes_nothing(mode):
    world = SimWorld("2026", seed=3)
    world.set_mode(mode)
    for _ in range(23):
        world.step()
    before = world.state.copy()
    first = world.predict()
    assert np.array_equal(first, world.predict())
    assert world.state.tobytes() == before.tobytes()


@needs_driver
def test_warm_up_leaves_the_world_as_it_was():
    warm, cold = SimWorld("2026", seed=9), SimWorld("2026", seed=9)
    warm.warm_up()
    for mode in (Mode.HUMAN, Mode.FSD):
        warm.set_mode(mode)
        cold.set_mode(mode)
        for _ in range(100):
            warm.step()
            cold.step()
    assert warm.state.tobytes() == cold.state.tobytes()
    assert warm.target == cold.target


NO_COMPILING_AFTER_WARM_UP = """
import sys
import numba
import numpy as np
from pwrdrive.dash_sim.world import Mode, SimWorld

def compiled():
    return {(m, k): len(f.overloads) for m, mod in list(sys.modules.items())
            if m.startswith("pwrdrive") for k, f in vars(mod).items()
            if isinstance(f, numba.core.registry.CPUDispatcher)}

world = SimWorld("2026", seed=2)
world.warm_up()
before = compiled()
for mode in (Mode.HUMAN, Mode.PARKED, Mode.FSD, Mode.HUMAN, Mode.FSD):
    world.set_mode(mode)
    for k in range(150):
        world.step()
        if k % 5 == 0:
            world.predict()
world.set_target(3, 4, 1)
world.step()
world.set_mode(Mode.AUTO)
for k in range(30):
    world.step()
world.predict()
world.set_mode(Mode.FSD)
x, y, *_ = world.pose()
world.trip_to(x + 1.0, y, None)
for k in range(60):
    world.step()
    if k % 5 == 0:
        world.predict()
        world.predict(filtered=False)
world.hold = True
world.circle_m = 0.08
for k in range(20):
    world.step()
world.set_mode(Mode.HUMAN)
world.mask = np.array([0.0, 1.0, 0.0, 0.3, 0.0, 0.0])
for k in range(20):
    world.step()
world.live = True
for k in range(20):
    world.step()
world.live = False
world.engage_check((8.0, 4.0, None), True)
world.engage_check(None, False)
grown = {k: v for k, v in compiled().items() if v != before.get(k, 0)}
print(grown)
sys.exit(1 if grown else 0)
"""


@needs_driver
def test_nothing_compiles_after_warm_up():
    done = subprocess.run([sys.executable, "-c", NO_COMPILING_AFTER_WARM_UP], capture_output=True,
                          text=True, timeout=600)  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr


@needs_driver
def test_the_raw_plan_is_the_plan_without_the_filter():
    bare, shielded = SimWorld("2026", seed=6, shield=False), SimWorld("2026", seed=6)
    for world in (bare, shielded):
        world.set_mode(Mode.FSD)
    assert np.array_equal(bare.predict(), shielded.predict(filtered=False))


class Sent:
    def __init__(self, publisher, name, log):
        self.publisher, self.name, self.log = publisher, name, log

    def set(self, value, *time):
        self.log.append((self.name, value, *time))
        self.publisher.set(value, *time)

    def close(self):
        self.publisher.close()


def published(cycle: str, **hooks) -> tuple[list, int]:
    world = SimWorld("2026", seed=3)
    predict, unfiltered = world.predict, []

    def counted(filtered=True, plan=None):
        if not filtered:
            unfiltered.append(world.mode)
        return predict(filtered, plan)

    world.predict = counted
    inst, clock, sent = ntcore.NetworkTableInstance.create(), FakeClock(), []
    phases = parse_cycle(cycle)
    robot = SimRobot(world, Options(cycle=phases), inst, now=clock, boot=BOOT, **hooks)
    for name in ("state", "clock", "motion", "path", "meta", "robots", "fsd"):
        setattr(robot.pub, name, Sent(getattr(robot.pub, name), name, sent))
    for _ in range(round(sum(s for _, s in phases) / c.LOOP_S)):
        robot.loop()
        clock.us += 20_000
    robot.close()
    ntcore.NetworkTableInstance.destroy(inst)
    return sent, len(unfiltered)


@needs_driver
def test_the_raw_plan_is_made_only_for_a_listener_and_changes_nothing_published():
    cycle, raw = "HUMAN:3,FSD:3,PARKED:1,AUTO:2", []
    alone, unfiltered_alone = published(cycle)
    heard, unfiltered_heard = published(cycle, on_raw_path=lambda t, xy: raw.append((t, len(xy))))
    assert unfiltered_alone == 0 < unfiltered_heard
    assert alone == heard
    paths = [(t, len(v) // 8) for name, v, t in heard if name == "path"]
    assert raw == paths and len(paths) > 50


@needs_driver
def test_fsd_follows_the_filtered_plan_and_notes_each_intervention():
    world = SimWorld("2026", seed=8)
    world.set_mode(Mode.FSD)
    for _ in range(50 * 20):
        world.step()
    assert sum(world.interventions.values()) == 50 * 20 // world.dt_ticks
    assert world.steps_in and all(e.kind in Intervention.__members__ for e in world.steps_in)
    assert world.counts[Mode.FSD, "crashed"] == 0


@needs_driver
def test_a_safety_filter_that_gives_up_hands_fsd_back_until_fsd_comes_round_again():
    heard = []
    world = SimWorld("2026", seed=5)
    options = Options(cycle=parse_cycle("FSD:2,HUMAN:1"))
    robot = SimRobot(world, options, ntcore.NetworkTableInstance.create(), now=FakeClock(),
                     on_intervention=lambda t, name: heard.append(name))  # fmt: skip
    for _ in range(10):
        robot.loop()
    world.shield.states["gave_up"] = 1
    for _ in range(4):
        robot.loop()
    assert world.mode == Mode.HUMAN and GAVE_UP in heard
    while robot.t < 2.0:
        robot.loop()
        assert world.mode == Mode.HUMAN
    while robot.t < 3.1:
        robot.loop()
    assert world.mode == Mode.FSD
    robot.close()


def test_plans_that_agree_do_not_disagree():
    line = np.stack([np.arange(16) * 0.2, np.zeros(16)], 1)
    assert disagreement(line, line + [0.1, 0.0], 0.1, 0.2) == pytest.approx(0.0)
    assert disagreement(line, line + [0.1, 0.3], 0.1, 0.2) == pytest.approx(0.3)


@needs_driver
@pytest.mark.parametrize(("speed", "hard"), [(0.99, False), (1.01, True)])
def test_a_plan_that_runs_into_a_partner_counts_only_a_hard_hit(speed, hard):
    world = SimWorld("2026", seed=4)
    w = world.state[0]
    j = next(j for j in range(1, int(w["n"])) if w["team"][j] == w["team"][0])
    w["x"][0], w["y"][0], w["yaw"][0] = 5.0, 4.0, 0.0
    w["x"][j], w["y"][j], w["yaw"][j] = 5.0 + w["half"][0] + w["half"][j] + 0.01, 4.0, 0.0
    w["vx"][0], w["vy"][0], w["vx"][j], w["vy"][j] = speed + 0.2, 0.0, 0.2, 0.0
    closing = kernel.partner_hit(world.state[0])
    assert closing == pytest.approx(speed)
    assert (closing > PARTNER_HARD_MPS) == hard
