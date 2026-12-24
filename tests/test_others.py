"""The other robots' drivers: seeded, legal, cheap, and off unless a config asks for them."""

from __future__ import annotations

import time

import numpy as np
import pytest

from pwrdrive.app.cli import _build_sources, main
from pwrdrive.config import Config, load_config
from pwrdrive.config.models import OthersConfig
from pwrdrive.control.scripted import ScriptedSource
from pwrdrive.control.source import IdleSource
from pwrdrive.core.sim import Sim
from pwrdrive.fsd.rig import CONFIG, Rig
from pwrdrive.others.crew import Crew, OtherDriver
from pwrdrive.others.drive import AUTO, BLUE, _pays
from pwrdrive.others.field import field_map
from pwrdrive.others.mind import DEFENDER, FEEDER, SCORER
from pwrdrive.record.reader import SessionReader
from pwrdrive.record.writer import ParquetRecorder

SECONDS = 36  # AUTO, the ten seconds after it and the start of SHIFT 1


def config(strength: float) -> Config:
    return load_config(CONFIG).model_copy(update={"others": OthersConfig(strength=strength)})


def play(rig: Rig, seconds: float) -> dict:
    out = {k: [] for k in ("pose", "chassis", "shoot", "aim", "held", "dark", "elapsed", "state")}
    for _ in range(round(seconds * 50)):
        s = rig.state
        out["pose"].append(s.robot_pose[1:].copy())
        out["held"].append(s.robot_hopper[1:].copy())
        out["dark"].append(int(s.match.game_data))
        out["elapsed"].append(float(s.match.elapsed))
        out["state"].append(int(s.match.match_state))
        rig.step()
        c = rig.sources[1].crew.command
        out["chassis"].append(c.chassis[0, 1:].copy())
        out["shoot"].append(c.shoot[0, 1:].copy())
        out["aim"].append(c.aim[0, 1:].copy())
    return {k: np.array(v) for k, v in out.items()}


@pytest.fixture(scope="module")
def match():
    rig = Rig(4, config(0.5))
    return rig, play(rig, SECONDS)


def test_every_robot_leaves_its_start_and_takes_balls_in(match):
    rig, m = match
    far = np.linalg.norm(m["pose"][:, :, :2] - m["pose"][0, :, :2], axis=2).max(0)
    assert (far > 1.0).all()
    gains = (np.diff(m["held"], axis=0) > 0).sum(0)
    assert (gains > 0).sum() >= 4 and gains.sum() >= 15


def test_the_same_seed_plays_the_same_match(match):
    _, m = match
    again = play(Rig(4, config(0.5)), 12)
    for key in ("pose", "chassis", "shoot"):
        assert np.array_equal(again[key], m[key][: len(again[key])])


def test_going_back_to_the_start_plays_the_same_match(match):
    rig, m = match
    crew = rig.sources[1].crew
    fresh = Crew(crew.config, crew.seed)
    crew.reset()
    for a, b in zip(crew.mind, fresh.mind, strict=True):
        assert np.array_equal(a, b)


def test_a_ball_for_the_hub_leaves_only_from_the_own_zone_and_when_it_counts(match):
    rig, m = match
    crew = rig.sources[1].crew
    field, blue = crew.map, crew.view.alliance[0, 1:] == BLUE
    x = np.where(blue, m["pose"][:, :, 0], field.length - m["pose"][:, :, 0])
    aim = np.where(blue, m["aim"][:, :, 0], field.length - m["aim"][:, :, 0])
    at_hub = m["shoot"] & (aim > field.hub[0])
    assert at_hub.any() and (x[at_hub] < field.zone).all()
    assert not (m["shoot"] & (x > field.zone) & (aim > field.zone)).any()
    assert not (m["shoot"] & (m["state"] == AUTO)[:, None] & (x > field.zone)).any()
    for tick, robot in np.argwhere(at_hub):
        late = m["elapsed"][tick] + 1.6
        side = int(crew.view.alliance[0, robot + 1])
        assert any(_pays(field, m["dark"][tick], side, t) for t in (m["elapsed"][tick] + 0.6, late))


def test_the_hub_counts_for_both_until_the_shifts_and_then_in_turn():
    field = field_map(config(0.5))
    counts = [[_pays(field, 0, side, t) for t in (25.0, 45.0, 70.0, 95.0, 120.0, 140.0)]
              for side in (0, 1)]  # fmt: skip
    assert counts == [
        [True, False, True, False, True, True],
        [True, True, False, True, False, True],
    ]


def test_roles_vary_with_the_seed_and_both_alliances_have_a_scorer():
    c, seen = config(0.5), set()
    crew = Crew(c, 0)
    for crew.seed in range(40):
        crew.reset()
        role, side = crew.mind.role[0], crew.view.alliance[0]
        assert crew.mind.role[0, 0] == SCORER
        for alliance in (0, 1):
            assert (role[side == alliance] == SCORER).any()
        seen.add(tuple(role))
    assert len(seen) > 5
    assert {SCORER, FEEDER, DEFENDER} == {int(r) for row in seen for r in row[1:]}


def test_the_strength_changes_the_drivers():
    weak, strong = Crew(config(0.1), 3), Crew(config(0.9), 3)
    assert (weak.mind.top[0, 1:] < strong.mind.top[0, 1:]).all()
    assert (weak.mind.react[0, 1:] > strong.mind.react[0, 1:]).all()


def test_they_do_not_know_where_our_robot_is_told_to_go():
    a, b = Rig(1, config(0.5)), Rig(1, config(0.5))
    for rig, vx in ((a, 0.0), (b, 3.0)):
        for _ in range(25):
            rig.step()
        rig.state.robot_last_controls[0, 0] = vx
        rig.sources[1].observe(rig.state)
    assert np.array_equal(a.sources[1].crew.command.chassis, b.sources[1].crew.command.chassis)


def test_without_the_setting_the_old_drivers_play_and_a_header_does_not_change():
    c = config(0.0)
    assert "others" not in c.model_dump() and "others" not in Config().model_dump()
    assert config(0.5).model_dump()["others"] == {"strength": 0.5}
    old, new = Rig(0, c).sources[1:], Rig(0, config(0.5)).sources[1:]
    assert {type(s) for s in old} == {ScriptedSource}
    assert {type(s) for s in new} == {OtherDriver}


def test_the_owners_parked_robots_play_unless_the_strength_is_0():
    c = load_config("configs/battleroom-boxes.toml")
    assert [type(s) for s in _build_sources(c, None)[1:]] == [OtherDriver] * 5
    c = c.model_copy(update={"others": OthersConfig(strength=0.0)})
    assert [type(s) for s in _build_sources(c, None)[1:]] == [
        ScriptedSource, IdleSource, ScriptedSource, ScriptedSource, IdleSource
    ]  # fmt: skip


def test_a_recorded_match_runs_again_from_its_controls(tmp_path):
    c = config(0.5)
    rig, path = Rig(4, c), tmp_path / "others.parquet"
    rec, poses = ParquetRecorder(c, path, batch_rows=64), []
    controls = []
    step = rig.sim.step
    rig.sim.step = lambda sent: controls.append(sent) or step(sent)
    first = rig.state.tick
    for _ in range(600):
        rig.step()
        rec.record(rig.state.tick, rig.state, controls[-1], rig.sim.last_events)
        poses.append(np.vstack([rig.state.robot_pose, rig.state.fuel_pos[:, :3]]))
    rec.close()
    reader = SessionReader(path)
    assert reader.rebuild_config() == c and first == 0
    sim = Sim(reader.rebuild_config())
    sim.reset(4)
    sim.start_match()
    for t, seen in enumerate(poses):
        s = sim.step(reader.controls_at(t))
        assert np.array_equal(np.vstack([s.robot_pose, s.fuel_pos[:, :3]]), seen), t
    assert sum(s.match.match_points) > 5


def test_the_flag_takes_only_a_strength(capsys):
    with pytest.raises(SystemExit):
        main(["run", "--others", "1.5", "--headless", "--frames", "1"])
    assert "0 to 1" in capsys.readouterr().err


def test_all_five_cost_well_under_a_millisecond_a_tick(match):
    rig, _ = match
    crew, spent = rig.sources[1].crew, []
    for _ in range(400):
        rig.state.tick += 1
        t = time.perf_counter()
        crew.observe(rig.state)
        spent.append(time.perf_counter() - t)
    assert np.median(spent) < 0.5e-3
