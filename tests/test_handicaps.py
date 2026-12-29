"""`[handicaps]`: how a real robot falls short of the simulated one, set in the config."""

import re

import numpy as np
import pytest
from pydantic import ValidationError

from pwrdrive.app import cli
from pwrdrive.config import load_config
from pwrdrive.config.models import Config, HandicapsConfig
from pwrdrive.core.sim import Controls, Sim
from pwrdrive.strategist import setup

CONFIGS = cli._REPO_ROOT / "configs"
V4 = "battleroom-v4.toml"


def without(config):
    return config.model_copy(update={"handicaps": HandicapsConfig()})


@pytest.fixture(scope="module")
def config():
    return load_config(CONFIGS / V4)


@pytest.fixture(scope="module")
def sim(config):
    return Sim(config)


def test_only_the_config_of_v4_has_them_and_a_dump_shows_no_unused_ones():
    others = [p for p in sorted(CONFIGS.glob("*.toml")) if p.name != V4]
    assert len(others) >= 5
    for path in others:
        assert "handicaps" not in load_config(path).model_dump(), path.name
    assert "handicaps" not in Config().model_dump()


def test_the_config_of_v4_has_the_robot_it_was_tested_with(config):
    h, real = config.handicaps, setup.REAL
    assert (h.scatter, h.scatter) == real.scatter and (h.refuse, h.refuse) == real.refuse
    assert (h.delay_ticks, h.delay_ticks) == real.delay
    assert config.our_intake.turret_feed == setup.SHOTS_PER_S * config.fuel.diameter


@pytest.mark.build("box")
def test_every_reset_sets_them_again(sim):
    def drawn():
        sim.reset(5)
        shooting, intake, drive = sim.shooting, sim.intake, sim._drivetrain
        assert (shooting.scatter == 0.7).all() and intake.refuse.tolist() == [0.1] + [0.0] * 5
        assert [len(q) for q in drive._cmd_queue] == [3, 1, 1, 1, 1, 1]
        assert not np.any(drive._cmd_queue[0])
        return shooting.scatter_rng.random(4)

    first = drawn()
    sim.start_match()
    c = Controls.zeros(6)
    c.chassis[:] = 1.0
    sim.step(c)
    sim.shooting.scatter[:] = sim.intake.refuse[:] = 0.0
    sim._drivetrain._lat_depth[:] = 1
    np.testing.assert_array_equal(drawn(), first)


@pytest.mark.build("box")
def test_our_wheels_answer_40_ms_later_and_the_others_as_before(config):
    def first_moves(config):
        sim = Sim(config.model_copy(update={
            "match": config.match.model_copy(update={"practice_drive": True})}))  # fmt: skip
        sim.reset(0)
        c = Controls.zeros(6)
        c.chassis[:, 0] = 1.0
        speeds = np.array([np.abs(sim.step(c).robot_vel[:, 0]) for _ in range(8)])
        return (speeds > 0.02).argmax(0)

    later = first_moves(config) - first_moves(without(config))
    assert later.tolist() == [2, 0, 0, 0, 0, 0]


@pytest.mark.parametrize(
    "line, said",
    [
        ("scatter = -0.1", "greater than or equal to 0"),
        ("scatter = 70", "less than or equal to 5"),
        ("scatter = nan", "handicaps.scatter"),
        ("refuse = 10", "less than or equal to 1"),
        ("delay_ticks = 0", "greater than or equal to 1"),
        ("delay_ticks = 60", "less than or equal to 15"),
        ("delay_ticks = 2.5", "valid integer"),
        ("delay_ms = 60", "Extra inputs are not permitted"),
    ],
)
def test_bad_values_are_refused_and_named(tmp_path, capsys, line, said):
    path = tmp_path / "bad.toml"
    path.write_text(f"[handicaps]\n{line}\n")
    with pytest.raises(ValidationError, match=re.escape(said)):
        load_config(path)
    assert cli.main(["run", "--headless", "--frames", "1", "--config", str(path)]) == 1
    err = capsys.readouterr().err
    assert str(path) in err and f"handicaps.{line.split()[0]}" in err and said in err


@pytest.mark.parametrize("line", ["refuse = 0.1", "delay_ticks = 3"])
def test_they_are_refused_where_no_robot_is_ours(tmp_path, line):
    path = tmp_path / "bad.toml"
    path.write_text(f"[our_intake]\nenabled = false\n[handicaps]\n{line}\n")
    with pytest.raises(ValidationError, match="no robot has it"):
        load_config(path)


def test_a_robot_of_ours_that_stores_balls_can_have_them(config):
    ours = config.robots[0].model_copy(update={"stores_balls": True})
    dump = {"robots": (ours,), "handicaps": {"refuse": 0.1, "delay_ticks": 3}}
    assert Config(**dump).handicaps == HandicapsConfig(refuse=0.1, delay_ticks=3)
