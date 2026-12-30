"""`--fsd` with v4: the learned strategist behind the app's self-driving switch."""

import hashlib

import ntcore
import numpy as np
import pytest
from test_fsd_drive import BOOT, Bench

from pwrdrive.app import cli
from pwrdrive.config import load_config
from pwrdrive.core.match import AUTO_DURATION, FULL_MATCH_DURATION
from pwrdrive.core.shooting import Aiming, ShotResult
from pwrdrive.core.sim import Sim
from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim.contract import Ack, Drive, Ended
from pwrdrive.fsd.pilot import Drive as Go
from pwrdrive.fsd.pilot import Pilot
from pwrdrive.fsd.strategist import Strategist, StrategistPilot
from pwrdrive.fsd.switch import Switch, hand_written
from pwrdrive.fsd.v4_files import FILES, V4_FILES
from pwrdrive.fuel_map import fast
from pwrdrive.learned_driving import pose_error as pe
from pwrdrive.sim2d import match_game as mg
from pwrdrive.sim2d import match_physics as mp
from pwrdrive.strategist import heat, steady, steer, watch
from pwrdrive.strategist import kernel as sk
from pwrdrive.strategist.live import CHANGING
from scripts.record_fsd_feed import Match

CONFIG = cli._REPO_ROOT / "configs" / "battleroom-v4.toml"
HERE = all((V4_FILES / f).exists() for f in FILES)
pytestmark = pytest.mark.build("box")
needs_files = pytest.mark.skipif(not HERE, reason="the strategist's files are not here")


class V4(Bench):
    def __init__(self, make_pilot=None):
        super().__init__()
        self.m.feed.close()
        make_pilot = make_pilot or Strategist(V4_FILES)
        self.m = Match(load_config(CONFIG), self.inst, boot=BOOT, make_pilot=make_pilot)
        self.dial()

    @property
    def live(self):
        return self.m.switch.pilot.live

    def fresh(self):
        self.m.stick.axes[:3] = [0.0] * 3
        self.m.reset()
        self.run()
        return self.teleop()

    def path(self) -> np.ndarray:
        return c.unpack_path(self.log[c.PATH][-1][1])

    def state(self) -> str:
        d = self.m.sim._data
        return hashlib.sha256(d.qpos.tobytes() + d.qvel.tobytes()).hexdigest()

    def drive_by_hand(self, ticks: int):
        self.m.stick.axes[1], self.m.stick.axes[0] = -0.7, 0.3
        self.run(ticks)


@pytest.fixture(scope="module")
def shared():
    if not HERE:
        pytest.skip("the strategist's files are not here")
    b = V4()
    yield b
    b.close()


@pytest.fixture
def b(shared):
    return shared.fresh()


def moved(b, ticks: int = 100) -> float:
    was = b.m.state.robot_pose[0, :2].copy()
    b.run(ticks)
    return float(np.hypot(*(b.m.state.robot_pose[0, :2] - was)))


def test_it_drives_from_a_standstill_and_shows_its_goal_and_path(b):
    b.engage()
    assert b.drive == Drive.FSD and moved(b) > 0.5
    path = b.path()
    assert len(path) == c.PATH_POINTS and np.isfinite(path).all()
    assert np.hypot(*(np.array(path[0]) - b.m.state.robot_pose[0, :2])) < 0.5
    shown = b.m.switch.overlay(b.m.state)
    assert len(shown["fsd_goals"]) == 1 and shown["fsd_status"].startswith("v4: ")


def test_the_dashboard_gets_its_fuel_map_whoever_drives(b):
    assert b.m.feed.caps & c.CAP_FUEL
    sub = b.inst.getRawTopic(c.FUEL).subscribe(
        c.DASH_FUEL.type_string, b"",
        ntcore.PubSubOptions(sendAll=True, keepDuplicates=True, pollStorage=100),
    )  # fmt: skip
    b.run(1)
    sub.readQueue()
    for engaged in (False, True):
        if engaged:
            b.m.stick.axes[:3] = [0.0] * 3
            b.run(30)
            b.engage()
        else:
            b.drive_by_hand(1)
        sub.readQueue()
        sent = 0
        for _ in range(100):
            now = b.m.now
            b.run(1)
            for v in sub.readQueue():
                heat, display = b.live.play.heat, b.m.feed.display
                own = c.unpack_fuel(c.pack_fuel(heat.amount[0, 0], heat.seen[0, 0]))[3]
                assert v.time == now
                assert bytes(v.value) == c.pack_fuel(*display.shown())
                assert (c.unpack_fuel(v.value)[3] == np.where(display.hubs, 255, own)).all()
                sent += 1
        assert sent in (9, 10, 11) and (b.drive == Drive.FSD) == engaged
    sub.close()


def test_it_takes_over_under_way_from_the_drivers_last_commands(b):
    b.place(10.9, 1.5, np.pi)  # from its start the trench's leg stops it at about tick 45
    b.drive_by_hand(50)
    assert np.hypot(*b.m.state.robot_vel[0, :2]) > 1.0
    b.m.stick.axes[:3] = [0.0] * 3
    b.run(12)
    b.live.recent.clear()
    b.drive_by_hand(20)
    b.m.switch.pilot.engage(b.m.state)
    b.live.command(b.m.state)
    sent, past = b.live.brain.sent[0, 0], b.live.view["past"][0]
    assert np.hypot(*sent[1, :2]) > 1.0 and np.abs(past).max() > 0.2


@pytest.mark.parametrize("how", ["stick", "wheel", "fsd.cancel", "T"])
def test_the_robot_is_handed_back_at_once_and_can_be_taken_again(b, how):
    b.engage()
    b.run(60)
    if how == "stick":
        b.m.stick.axes[1] = -0.7
        b.run(1)
    elif how == "wheel":
        b.press()
    elif how == "T":
        b.m.switch.toggle()
        b.run(1)
    else:
        assert b.send("fsd.cancel") == [Ack.APPLIED]
    shooting = b.m.sim.shooting
    assert not b.engaged and b.drive == Drive.HUMAN and b.fsd.ended == Ended.DRIVER_TAKEOVER
    assert not b.live.driving and not shooting.trusted
    assert shooting.aiming.home or not np.isnan(shooting._aim[0]).any()
    assert shooting.readied[0] == mg.BY_BALL and not shooting.believed[0].any()
    assert not shooting.gauged.any()
    b.m.stick.axes[1] = 0.0
    b.run(40)
    assert b.send("fsd.engage") == [Ack.APPLIED]
    assert b.engaged and b.live.driving and moved(b) > 0.3


def test_its_shooter_is_given_no_true_speed_or_height(b, monkeypatch):
    shooting = b.m.sim.shooting
    aim_inputs, driven, by_hand, turning = shooting._aim_inputs, [], [], []

    def both(pose4, counts, vel):
        high = pose4 + (0.0, 0.0, 0.2, 0.0)
        others = np.column_stack(aim_inputs(high, counts, vel + (1.0, -1.0, 0.5)))
        given = aim_inputs(pose4, counts, vel)
        differ = (np.column_stack(given)[:, :2] != others[:, :2]).any(1)
        (driven if b.live.driving else by_hand).append(differ)
        turning.append(np.abs(shooting.gauge[0, 1:]).max())
        return given

    monkeypatch.setattr(shooting, "_aim_inputs", both)
    b.engage()
    b.run(150)
    game = b.live.match.game
    assert shooting.gauged.tolist() == [True] + [False] * 5
    assert game.gauge[0, 0, 0] == heat.REST_Z and max(turning) > 0.2
    b.m.stick.axes[1] = -0.7
    b.run(20)
    driven, by_hand = np.array(driven), np.array(by_hand)
    assert len(driven) >= 150 and not driven[:, 0].any() and driven[:, 1:].all()
    assert by_hand[-20:].all()


@pytest.mark.parametrize("driver", ["v4", "stick"])
def test_no_ball_goes_at_the_hub_from_the_neutral_zone(b, monkeypatch, driver):
    at_the_hub = Go(0.0, 0.0, 0.0, False, True, aim=(np.nan, np.nan))
    shooting, F, fired = b.m.sim.shooting, b.live.play.F, []
    fire = shooting._fire_request

    def noted(*args):
        out = fire(*args)
        if args[3] == 0 and out[0] == ShotResult.FIRED:
            fired.append(shooting._flights[-1].at_hub)
        return out

    monkeypatch.setattr(shooting, "_fire_request", noted)
    monkeypatch.setattr(b.m.switch.pilot, "drive", lambda s: b.live.command(s) and at_the_hub)
    monkeypatch.setattr(b.live, "_own_part", lambda: None)
    b.live.match.game.readied[0, 0] = mg.READIED
    b.place(10.5, 2.5, np.pi)
    b.engage()
    if driver == "stick":
        b.m.stick.axes[2] = 0.5
        b.run(1)
        b.m.stick.axes[2] = 0.0
    b.run(150)
    assert shooting.trusted == (driver == "v4") and True not in fired
    if driver == "stick":
        assert fired
    else:
        assert b.m.state.robot_hopper[0] > 0
        b.place(F.length - 2.4, 2.5, np.pi)
        b.run(100)
        assert True in fired


@pytest.mark.parametrize("off, held", [(0.0, True), (0.56, True), (0.9, False)])
def test_a_pass_that_would_drop_into_our_hub_is_held_back(b, off, held):
    shooting = b.m.sim.shooting
    hub = np.array(shooting._field.hub_opening_center("red", shooting._sc.hub_opening_z))
    p0, v0 = np.array([10.0, hub[1], 0.6]), np.array([0.0, 0.0, 7.0])
    t = (v0[2] + np.sqrt(v0[2] ** 2 - 2 * 9.81 * (hub[2] - p0[2]))) / 9.81
    v0[:2] = (hub[:2] + (off, 0.0) - p0[:2]) / t
    pose4 = np.tile((10.0, hub[1], 0.25, 0.0), (6, 1))
    shooting.trusted, shooting.aiming = True, Aiming(False)
    shooting._aim[0] = 14.0, 2.0
    assert shooting._fouls(0, pose4, p0, v0, hub) == held


def test_it_ends_with_the_match_and_is_refused_while_disabled(b):
    b.engage()
    b.skip_to(FULL_MATCH_DURATION)
    b.run(10)
    assert not b.engaged and b.drive == Drive.PARKED and b.fsd.ended == Ended.DISABLED
    assert not b.live.driving and not b.m.sim.shooting.trusted
    assert b.send("fsd.engage") == [Ack.NOT_ALLOWED]
    b.m.reset()
    b.run()
    assert b.send("fsd.engage") == [Ack.NOT_ALLOWED]
    b.m.sim.start_match()
    b.run(20)
    assert b.send("fsd.engage") == [Ack.NOT_ALLOWED] and b.drive == Drive.AUTO
    b.skip_to(AUTO_DURATION)
    b.run(10)
    assert b.send("fsd.engage") == [Ack.APPLIED]


def test_a_trip_to_a_point_is_the_planners_and_own_play_v4s(b):
    x, y = (float(v) for v in b.m.state.robot_pose[0, :2])
    assert b.send("fsd.goto", round(100 * x) - 150, round(100 * y)) == [Ack.APPLIED]
    b.run(20)
    assert b.engaged and not b.live.driving and not b.m.sim.shooting.trusted
    b.m.switch.pilot.own_play()
    b.m.switch.pilot.drive(b.m.state)
    assert b.live.driving


def test_a_match_plays_the_same_again_after_a_reset(b):
    def played():
        b.engage()
        b.run(200)
        return b.state(), b.live.goal

    first = played()
    b.fresh()
    assert played() == first


def test_its_first_choice_does_not_depend_on_what_it_chose_before_the_match(b):
    def first_choice(cap):
        b.live.brain.cap[:] = cap
        b.fresh().m.switch.toggle()
        b.run()
        assert b.live.driving
        return b.live.goal, b.live.brain.cap[0, 0]

    assert len({first_choice(cap) for cap in sk.CAPS}) == 1


def test_it_starts_from_the_nominal_layout_wherever_the_balls_lie(b, monkeypatch):
    live, sim, starts = b.live, b.m.sim, []
    start = live.watch.start

    def noted():
        start()
        m, F, lying = live.match, live.play.F, np.zeros(sk.CELLS)
        for x, y, _ in m.balls.pos[0][m.balls.state[0] == mp.FIELD]:
            lying[sk.cell_of(F, *sk._turned(live.side, F, x, y))] += 1.0
        starts.append((live.watch.memory.believed[0, 0].copy(), lying))

    monkeypatch.setattr(live.watch, "start", noted)
    for moved_m in (0.0, 0.9):
        b.m.reset()
        at = sim.fuel.positions(sim._data)
        middle = np.flatnonzero((sim.fuel.state == mp.FIELD) & (np.abs(at[:, 0] - 8.27) < 1.5))
        at[middle[::2], 0] += moved_m
        b.m.state = sim.state()
        b.run()
        sim.start_match()
        b.run(2)
    assert len(starts) == 4  # after each reset, and at each start of AUTO
    nominal = watch.laid_out(live.match.config, live.play.F)[live.side]
    for believed, lying in starts:
        np.testing.assert_array_equal(believed, nominal)
        assert np.abs(believed - lying).sum() > 10
    assert np.abs(starts[0][1] - starts[2][1]).sum() > 100


def knows_its_place(b):
    v = b.live.view
    for error in ("e_err", "e_errs", "e_bias"):
        v[error][0] = 0.0
    kept = [pe.LAG, pe.V_LAG, pe.V_PERIOD]
    v["e_par"][0, np.setdiff1d(np.arange(len(pe.FIELDS)), kept)] = 0.0
    v["e_par"][0, pe.SCALE] = 1.0


def test_the_learned_driver_alone_brings_the_intake_slowly_to_a_wall(b, monkeypatch):
    """Without the safety filter and the room left to others, which slow it by themselves, and
    without errors of its place: being put somewhere counts as having driven there, so they grow."""

    class AtTheWall:
        def act(self, obs, who=None):
            return np.tile(np.array((-1.0, 0.0, 0.0), np.float32), (len(obs), 1))

    def fastest_near_it():
        A, F = b.live.brain, b.live.play.F
        b.place(F.length - 2.6, F.width - 2.65)
        knows_its_place(b)
        b.engage()
        sent = []
        for _ in range(100):
            b.run()
            x, _, yaw = b.m.state.robot_pose[0]
            left = F.length - x - steer._reach(1.0, 0.0, yaw, True)
            if left < 0.25:
                assert A.mix[0, 0] == 0.0
                sent.append(b.m.state.robot_last_controls[0, 0])
            if left < 0.1:
                return max(sent)
        raise AssertionError("it did not get to the wall")

    monkeypatch.setattr(b.live.play, "policy", AtTheWall())
    monkeypatch.setattr(b.live.play, "shield", False)
    A = b.live.brain
    was = A.near.copy(), A.room.copy(), A.slow.copy()
    try:
        A.near[:] = A.room[:] = False
        capped = fastest_near_it()
        b.fresh()
        A.slow[:] = False
        assert capped <= steer.WALL_SPEED + 0.01 < 0.95 < fastest_near_it()
    finally:
        A.near[:], A.room[:], A.slow[:] = was


@pytest.mark.parametrize("yaw", [0.0, np.pi / 2, -np.pi / 2])
def test_sent_to_a_wall_it_gets_the_intake_there(b, monkeypatch, yaw):
    F, at_the_wall = b.live.play.F, 10 * sk.CELLS_Y
    choice = zip((sk.CELLS, sk.FUELS, len(sk.CAPS)), (at_the_wall, sk.HUB, -1), strict=True)
    scores = [np.eye(n)[[k]] for n, k in choice]
    monkeypatch.setattr(b.live.chooser.player, "scores", lambda *_: scores)
    b.place(F.length - 6.7, F.width - 2.6, yaw)
    knows_its_place(b)
    b.engage()
    left = []
    for _ in range(400):
        b.run()
        _, y, now = b.m.state.robot_pose[0]
        left.append(F.width - y - steer._reach(0.0, 1.0, now, True))
        if left[-1] < 0.1:
            return
    raise AssertionError(f"it stayed {min(left):.2f} m from the wall")


def arrays(live) -> dict[str, np.ndarray]:
    parts = {k: getattr(live.play, k) for k in CHANGING} | {"memory": live.watch.memory}
    out = {f"{p}.{k}": x for p, t in parts.items() for k, x in t._asdict().items()}
    out |= {k: getattr(live.play, k) for k in ("V", "cells", "fuels")}
    return {k: x for k, x in out.items() if isinstance(x, np.ndarray)}


def memory(live) -> dict[str, str]:
    """Everything that a choice changes."""
    out = {k: hashlib.sha256(x.tobytes()).hexdigest() for k, x in arrays(live).items()}
    draws = [r.bit_generator.state for r in (live.chooser.rng, live.play.rng)]
    return out | {"draws": str((draws, live.chooser.count, live.phase))}


def test_watching_changes_nothing_while_a_person_drives(b, monkeypatch):
    pilot, looks = b.m.switch.pilot, []
    plan = pilot.preview

    def checked(state):
        was = memory(b.live)
        plan(state)
        assert memory(b.live) == was
        looks.append(len(pilot.path.xy))

    monkeypatch.setattr(pilot, "preview", checked)
    monkeypatch.setattr(pilot, "refresh", checked)
    b.drive_by_hand(100)
    assert len(looks) == 100 // c.PATH_LOOPS
    with_v4 = b.state()
    plain = V4(hand_written)
    try:
        plain.fresh().drive_by_hand(100)
        assert plain.state() == with_v4
    finally:
        plain.close()


def test_the_match_is_the_same_with_and_without_previews(b, monkeypatch):
    # A reset leaves some that are written before they are read as the last match had them.
    start = {k: x.copy() for k, x in arrays(b.live).items()}

    def played():
        for k, x in arrays(b.live).items():
            x[...] = start[k]
        b.fresh()
        seen = []
        for hand, ticks in ((True, 90), (False, 150), (True, 60), (False, 100)):
            if hand:
                b.m.stick.axes[1], b.m.stick.axes[0] = -0.7, 0.3
            else:
                b.m.stick.axes[:3] = [0.0] * 3
                b.m.switch.toggle()
            for _ in range(ticks):
                b.run()
                now = {"state": b.state(), "engaged": b.engaged, "goal": b.live.goal}
                seen.append(now | memory(b.live))
        return seen

    with_previews = played()
    assert {now["engaged"] for now in with_previews} == {True, False}
    for name in ("preview", "refresh"):
        monkeypatch.setattr(b.m.switch.pilot, name, lambda _: None)
    without = played()
    differs = {k for a, b in zip(with_previews, without, strict=True) for k in a if a[k] != b[k]}
    assert not differs


@pytest.mark.parametrize("ticks", [40, 41, 42, 43])
def test_what_is_shown_while_a_person_drives_is_what_it_does_if_engaged_now(b, ticks):
    b.drive_by_hand(ticks)
    path = b.path()
    assert b.drive == Drive.HUMAN and len(path) == c.PATH_POINTS and np.isfinite(path).all()
    pilot = b.m.switch.pilot
    pilot.shown.forget()
    pilot.preview(b.m.state)
    would, planned = b.live.preview().goal, pilot.path
    pilot.engage(b.m.state)
    pilot.drive(b.m.state)
    assert b.live.goal == would
    np.testing.assert_array_equal(pilot.path.xy, planned.xy)
    np.testing.assert_array_equal(pilot.path.v, planned.v)


def test_engaged_it_starts_on_its_own_choice_whatever_was_shown(b, monkeypatch):
    pilot = b.m.switch.pilot
    b.drive_by_hand(40)
    kept = pilot.shown.kept
    kept["plan"]["goal"][:] = kept["plan"]["goal"][0] - 3.0, kept["plan"]["goal"][1]
    kept["plan"]["ball"][...] = -1
    kept["cell"] = int(pilot.live.preview().chooser.scores[0].argmax())
    pilot.preview(b.m.state)
    shown, would = pilot.path.xy[-1].copy(), b.live.preview().goal
    assert np.hypot(*(shown - would)) > steady.SAME
    pilot.engage(b.m.state)
    pilot.drive(b.m.state)
    assert b.live.goal == would and pilot.shown.kept is None
    np.testing.assert_allclose(pilot.path.xy[-1], would, atol=1e-6)


def test_there_is_no_plan_while_nobody_can_drive(b):
    b.m.reset()
    b.run(20)
    assert b.drive == Drive.PARKED and not len(b.path())
    b.m.sim.start_match()
    b.run(20)
    assert b.drive == Drive.AUTO and not len(b.path())


def falls_back(folder, config=None, version="v4.1") -> str:
    made = Strategist(folder, version)
    m = Match(config or load_config(CONFIG), make_pilot=made)
    assert type(m.switch.pilot) is Pilot and not m.sim.shooting.trusted
    (said,) = made.said
    assert said.startswith("strategist v4 is OFF: ") and "hand-written planner drives" in said
    return said


def test_without_its_files_the_planner_drives_and_says_which_is_missing(tmp_path):
    made = Strategist(tmp_path)
    b = V4(made)
    try:
        assert not b.m.feed.caps & c.CAP_FUEL and not b.inst.getTopic(c.FUEL).exists()
        assert type(b.m.switch.pilot) is Pilot
        assert str(tmp_path / "policy.npz") in made.said[0]
        b.teleop().engage()
        assert moved(b) > 0.5
        b.drive_by_hand(20)
        assert b.drive == Drive.HUMAN and len(b.path()) == c.PATH_POINTS
        assert b.m.switch.pilot.goal is not None
    finally:
        b.close()


def test_other_files_are_not_used(tmp_path):
    for name in FILES:
        (tmp_path / name).write_bytes(b"something else")
    assert "policy.npz is not the tested file" in falls_back(tmp_path)


@needs_files
def test_a_missing_driver_alone_is_enough_to_fall_back(tmp_path):
    (tmp_path / "policy.npz").write_bytes((V4_FILES / "policy.npz").read_bytes())
    assert "driver.npz is missing" in falls_back(tmp_path)


@needs_files
def test_files_made_with_other_sensors_are_refused(monkeypatch):
    from pwrdrive.strategist import net

    monkeypatch.setattr(net, "stamp_of", lambda path: {"field": "rebuilt_2026_v2"})
    assert "refused" in falls_back(V4_FILES)


@needs_files
@pytest.mark.parametrize(("version", "gain"), [("v4.1", 0.25), ("v4.0", 0.5)])
def test_both_versions_drive_each_with_its_own_ball_map(capsys, version, gain):
    made = Strategist(V4_FILES, *([] if version == "v4.1" else [version]))
    pilot = Switch(Sim(load_config(CONFIG)), 0, made).pilot
    assert type(pilot) is StrategistPilot and not made.said
    assert pilot.live.play.heat.k[fast.K_GAIN] == gain
    assert pilot.live.play.stamp["sensors"]["gain"] == gain
    assert f"strategist {version}: loading" in capsys.readouterr().out


@needs_files
@pytest.mark.parametrize("version", ["v4.1", "v4.0"])
def test_any_other_change_of_the_sensors_is_refused(monkeypatch, version):
    monkeypatch.setattr(heat, "PER_SHOT", 0.5)
    assert "refused" in falls_back(V4_FILES, version=version)


def test_a_match_it_does_not_know_is_the_planners():
    config = load_config(CONFIG)
    fewer = config.model_copy(update={"robots": config.robots[:4]})
    assert "6 robots, not 4" in falls_back(V4_FILES, fewer)


@needs_files
def test_a_robot_without_our_shooter_is_the_planners():
    config = load_config(CONFIG)
    old = config.our_shooter.model_copy(update={"enabled": False})
    said = falls_back(V4_FILES, config.model_copy(update={"our_shooter": old}))
    assert "our_shooter.enabled" in said


@needs_files
def test_on_the_other_field_it_drives_and_says_so():
    config = load_config(cli._REPO_ROOT / "configs" / "battleroom-boxes.toml")
    made = Strategist(V4_FILES)
    switch = Switch(Sim(config), 0, made)
    assert type(switch.pilot) is not Pilot and "was trained on" in made.said[0]


@needs_files
@pytest.mark.parametrize("version", ["v4.1", "v4.0"])
def test_the_app_plays_the_runners_match(version):
    from scripts.strategist_live_check import check

    out = check(1002100, ticks=1600, version=version)
    assert out["driven"] > 400 and out["first difference"] is None
    assert all(equal for _, equal in out["events equal"].values())
