import ntcore
import pytest
from test_dash_fsd import Bench as GotoBench
from test_dash_stick_trim import Bench as WheelBench
from test_dash_stick_trim import Robot as WheelRobot

from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim import record
from pwrdrive.dash_sim.contract import Ack, Drive, FsdValue, Source
from pwrdrive.dash_sim.fsd import Stick
from pwrdrive.dash_sim.scenarios import At, Scenario, engage, send, send_as
from pwrdrive.dash_sim.server import DashPublisher, Options, SimRobot, parse_cycle
from pwrdrive.dash_sim.world import DEFAULT_DRIVER, SimWorld

needs_driver = pytest.mark.skipif(not DEFAULT_DRIVER.exists(), reason="driver.npz is missing")
START = 1_000_000_000
OWN_1, OWN_6 = (Ack.NOT_ALLOWED, Source.OWN_CONTROL), (Ack.ENGAGE_REFUSED, Source.OWN_CONTROL)
CMD_1, CMD_6 = (Ack.NOT_ALLOWED, Source.CMD), (Ack.ENGAGE_REFUSED, Source.CMD)
GOTO = ("fsd.goto", 600, 400)


def test_golden_bytes_and_schema():
    assert c.pack_refusal(3, Ack.ENGAGE_REFUSED, Source.OWN_CONTROL) == bytes.fromhex("030600")
    assert c.pack_refusal(0, Ack.NOT_ALLOWED, Source.CMD) == bytes.fromhex("000101")
    assert c.unpack_refusal(bytes.fromhex("030600")) == (3, 6, 0)
    assert c.DASH_FSD_REFUSAL.schema == "uint8 seq;uint8 reason;uint8 source"
    assert c.DASH_FSD_REFUSAL.type_string == "struct:DashFsdRefusal"
    assert c.DASH_FSD_REFUSAL.size == 3
    topic = c.TOPICS["/dash/fsd/refusal"]
    assert topic.type_string == "struct:DashFsdRefusal" and topic.keep_duplicates
    assert c.CAP_REFUSALS == 16


class Reader:
    def __init__(self, inst):
        opts = ntcore.PubSubOptions(sendAll=True, pollStorage=1000, keepDuplicates=True)
        topic = inst.getRawTopic(c.FSD_REFUSAL)
        self.topic = topic
        self.sub = topic.subscribe(c.TOPICS[c.FSD_REFUSAL].type_string, b"", opts)

    def new(self):
        return [(v.time, c.unpack_refusal(v.value)) for v in self.sub.readQueue()]


@pytest.fixture
def inst():
    inst = ntcore.NetworkTableInstance.create()
    yield inst
    ntcore.NetworkTableInstance.destroy(inst)


@pytest.fixture
def read(inst):
    """Closed before its instance goes: a handle released later can hit a new instance's."""
    read = Reader(inst)
    yield read
    read.sub.close()


def test_seq_starts_at_1_wraps_to_0_and_starts_again_after_a_restart(inst, read):
    pub = DashPublisher(inst, [])
    assert not read.topic.exists()
    for k in range(258):
        pub.refuse(Ack.ENGAGE_REFUSED, Source.OWN_CONTROL, START + k)
    got = read.new()
    assert [t for t, _ in got] == [START + k for k in range(258)]
    assert [v[0] for _, v in got] == [*range(1, 256), 0, 1, 2]
    pub.forget_refusals()
    assert not read.topic.exists() and read.new() == []
    pub.refuse(Ack.NOT_ALLOWED, Source.CMD, START + 300)
    assert read.new() == [(START + 300, (1, 1, 1))]
    pub.close()


def test_two_refusals_in_one_loop_are_two_values_with_one_timestamp(inst, read):
    pub = DashPublisher(inst, [])
    pub.refuse(Ack.NOT_ALLOWED, Source.CMD, START)
    pub.refuse(Ack.NOT_ALLOWED, Source.OWN_CONTROL, START)
    assert read.new() == [(START, (1, 1, 1)), (START, (2, 1, 0))]
    pub.close()


def refused(steps):
    return [r for s in steps for r in s.refusals]


def test_own_control_refused_with_1_for_each_condition_in_human():
    b = WheelBench()
    before = b.ctl.value()
    assert b.loop(stick=Stick(0.2, 0.0, 0.0), engage=True).refusals == [OWN_1]
    assert b.loop(stick=Stick(button=True), engage=True).refusals == [OWN_1]
    assert b.loop(engage=True, inputs_ok=False).refusals == [OWN_1]
    assert b.ctl.value() == before and b.ctl.drive == Drive.HUMAN


def test_own_control_refused_with_6_by_the_check_or_without_a_plan():
    b = WheelBench()
    b.planner.refuse = "contact kind 1 in 0.40 s"
    b.loop(engage=True)
    steps = b.run(5)
    assert [s.refusals for s in steps] == [[], [], [], [], [OWN_6]]
    assert b.ctl.value() == FsdValue() and b.ctl.drive == Drive.HUMAN
    b = WheelBench()
    b.ctl.check_latency_s = 0.4
    pressed = b.loops
    b.loop(engage=True)
    b.run(20)
    at = [k for k, s in enumerate(b.steps) if s.refusals]
    assert refused(b.steps) == [OWN_6]
    assert (at[0] - pressed) * c.LOOP_S == pytest.approx(c.ENGAGE_CHECK_S, abs=0.011)


def test_own_control_publishes_nothing_when_it_engages_or_outside_human():
    b = WheelBench()
    b.loop(engage=True)
    b.run(5)
    assert b.ctl.engaged
    b.loop(engage=True)
    assert refused(b.steps) == []
    for base in Drive:
        if base not in (Drive.HUMAN, Drive.FSD):
            b = WheelBench(base)
            b.loop(engage=True)
            b.loop(engage=True, inputs_ok=False)
            b.run(20)
            assert refused(b.steps) == [], base


@pytest.mark.parametrize("cancel", ["takeover input", "cancel press", "leaves human", "press"])
def test_a_cancelled_own_check_publishes_nothing(cancel):
    b = WheelBench()
    b.run(1)
    b.loop(engage=True)
    if cancel == "takeover input":
        b.loop(stick=Stick(0.0, 0.2, 0.0))
    elif cancel == "cancel press":
        b.loop(cancel=True)
    elif cancel == "leaves human":
        b.base = Drive.HOLD
        b.loop()
    else:
        b.loop(engage=True)
    b.run(10)
    assert refused(b.steps) == [] and b.ctl.engaged == (cancel == "press")


def test_the_scripted_drivers_control_is_own_control_too():
    b = GotoBench()
    b.inputs_ok = False
    assert b.loop(engage=True).refusals == [OWN_1]
    b.inputs_ok = True
    b.planner.refuse = "safety STOPPED"
    assert b.loop(engage=True).refusals == [OWN_6]
    b.planner.refuse = ""
    assert b.loop(engage=True).refusals == [] and b.ctl.engaged
    b.base = Drive.PARKED
    b.loop()
    assert b.loop(engage=True).refusals == []


def test_goto_from_human_answered_1_or_6_publishes_with_its_ack():
    b = GotoBench()
    b.loop()
    step = b.loop(cmds=[GOTO], stick=Stick(0.4, 0.0))
    assert step.acks == [[81, 1]] and step.refusals == [CMD_1]
    b.inputs_ok = False
    step = b.loop(cmds=[GOTO, GOTO])
    assert step.acks == [[82, 1], [83, 1]] and step.refusals == [CMD_1, CMD_1]
    b.inputs_ok = True
    b.planner.refuse = "contact kind 2 in 0.60 s"
    steps = [b.loop(cmds=[GOTO]), *(b.loop() for _ in range(10))]
    (step,) = [s for s in steps if s.acks]
    assert step.acks == [[84, 6]] and step.refusals == [CMD_6] and refused(steps) == [CMD_6]
    b = GotoBench(latency=0.4)
    steps = [b.loop(cmds=[GOTO]), *(b.loop() for _ in range(20))]
    (step,) = [s for s in steps if s.acks]
    assert step.acks == [[81, 6]] and step.refusals == [CMD_6] and refused(steps) == [CMD_6]


@pytest.mark.parametrize(
    "cancel", ["leaves human", "takeover input", "newer goto", "clear", "own control"]
)
def test_a_cancelled_goto_check_publishes_nothing(cancel):
    b = GotoBench(latency=0.2)
    steps = [b.loop(cmds=[GOTO]), b.loop()]
    if cancel == "leaves human":
        b.base = Drive.HOLD
        steps.append(b.loop())
    elif cancel == "takeover input":
        steps.append(b.loop(stick=Stick(button=True)))
    elif cancel == "own control":
        steps.append(b.loop(engage=True))
    else:
        steps.append(b.loop(cmds=[GOTO if cancel == "newer goto" else ("fsd.clear",)]))
    steps += [b.loop() for _ in range(20)]
    assert [81, 1] in [a for _, a in b.acks] and refused(steps) == []


def test_goto_outside_human_publishes_nothing():
    for base in Drive:
        if base not in (Drive.HUMAN, Drive.FSD):
            b = GotoBench(base)
            step = b.loop(cmds=[GOTO])
            assert step.acks == [[81, 1]] and step.refusals == [], base
    b = GotoBench()
    b.loop(engage=True)
    b.planner.route = False
    step = b.loop(cmds=[GOTO])
    assert step.acks == [[81, 0]] and step.refusals == []


class Sim:
    def __init__(self, inst, read, cycle, steps=(), record_to=None, **options):
        self.recorder = None
        if record_to is not None:
            self.recorder = record.Recorder(inst, record_to, record.info(1, 0, {}, []))
        self.read = read
        opts = ntcore.PubSubOptions(sendAll=True, pollStorage=1000, keepDuplicates=True)
        self.ack = inst.getIntegerArrayTopic(c.ACK).subscribe([], opts)
        self.us = START
        self.script = Scenario("test", cycle, list(steps))
        options = Options(cycle=parse_cycle(cycle), **options)
        self.robot = SimRobot(SimWorld("2026", seed=1), options, inst, now=lambda: self.us,
                              scenario=self.script)  # fmt: skip

    def run(self, seconds):
        for _ in range(round(seconds / c.LOOP_S)):
            self.robot.loop()
            self.us += 20_000
        self.acks = [(v.time, list(v.value)) for v in self.ack.readQueue()]
        out = self.read.new()
        self.ack.close()
        if self.script.publisher is not None:
            self.script.publisher.close()
        self.robot.close()
        if self.recorder is not None:
            self.recorder.close()
        return out


def at(t):
    return START + round(t * 1e6)


@needs_driver
def test_goto_answers_2_to_5_and_a_replay_publish_nothing(inst, read):
    sim = Sim(inst, read, "REST:60", [
        At(0.2, send(c.FSD_GOTO, 4000, 305)),
        At(0.6, send("fsd.warp")),
        At(0.8, send_as(0, 0, *GOTO)),
        At(1.0, send(c.FSD_GOTO, 462, 403)),
        At(1.4, send_as(1, None, c.FSD_GOTO, 462, 403)),
        At(1.6, send_as(0, None, c.FSD_GOTO, 462, 403)),
    ])  # fmt: skip
    got = sim.run(2.0)
    n = sim.script.nonce
    codes = [a[1] for _, a in sim.acks]
    assert sorted(codes) == [1, 2, 3, 4, 5, 6] and codes[-1] == 1
    (sent,) = [t for t, a in sim.acks if a == [n, 6]]
    assert got == [(sent, (1, 6, 1))]


@needs_driver
def test_refusals_with_the_inputs_missing_are_recorded(inst, read, tmp_path):
    path = tmp_path / "run.wpilog"
    sim = Sim(inst, read, "REST:60", [At(1.0, engage()), At(1.0, send(*GOTO)), At(2.0, engage())],
              record_to=path, faults=frozenset({"planner-stops"}))  # fmt: skip
    got = sim.run(2.5)
    assert got == [(at(1.0), (1, 1, 1)), (at(1.0), (2, 1, 0)), (at(2.0), (3, 1, 0))]
    assert [t for t, _ in sim.acks] == [at(1.0)]
    entry = record.read(path)["NT:" + c.FSD_REFUSAL]
    assert entry.type == "struct:DashFsdRefusal"
    assert entry.records == [(t, c.pack_refusal(*v)) for t, v in got]


@needs_driver
def test_a_robot_without_refusals_never_publishes_the_topic(inst, read):
    sim = Sim(inst, read, "REST:60", [At(1.0, engage()), At(1.0, send(*GOTO))], fsd_caps=False,
              faults=frozenset({"planner-stops"}))  # fmt: skip
    exists = sim.read.topic.exists
    assert sim.robot.caps == c.CAP_ROBOTS | c.CAP_PATH_META
    assert sim.run(1.5) == [] and not exists()
    assert [a[1] for _, a in sim.acks] == [Ack.UNKNOWN_COMMAND]


@needs_driver
def test_a_new_boot_id_starts_the_counter_again(inst, read):
    faults = frozenset({"planner-stops", "boot-id-change"})
    sim = Sim(inst, read, "REST:60", [At(1.0, engage()), At(2.0, engage()), At(30.5, engage())],
              faults=faults)  # fmt: skip
    assert sim.run(31.0) == [
        (at(1.0), (1, 1, 0)), (at(2.0), (2, 1, 0)), (at(30.5), (1, 1, 0)),
    ]  # fmt: skip


@needs_driver
def test_a_refused_double_press_of_the_trim_wheel():
    r = WheelRobot()
    read = Reader(r.inst)
    try:
        r.robot.fsd.planner.engage_check = lambda target, trip: "safety STOPPED in 1.5 s"
        r.loop(10)
        assert not read.topic.exists()
        r.values()
        r.loop(1, press=True)
        r.loop(5)
        r.loop(1, press=True)
        r.loop(20)
        assert [v for _, v in read.new()] == [(1, 6, 0)]
        r.loop(1, press=True, y=-0.3)
        r.loop(5, y=-0.3)
        r.loop(1, press=True, y=-0.3)
        r.loop(20)
        assert [v for _, v in read.new()] == [(2, 1, 0)]
        assert r.values() == [] and r.robot.drive == Drive.HUMAN
    finally:
        read.sub.close()
        r.close()
