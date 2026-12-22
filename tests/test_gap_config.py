from __future__ import annotations

import re

import pytest
from pydantic import ValidationError

from pwrdrive.config import load_config
from pwrdrive.config.models import Config, FuelConfig, MechanismConfig, RobotEntry


def _from_file(tmp_path, robot: str) -> Config:
    path = tmp_path / "robots.toml"
    path.write_text(f'[[robots]]\nname = "ada"\n{robot}\n')
    return load_config(path)


# pydantic turns every validator's ValueError into a ValidationError, so ConfigError never shows.
def test_bad_pad_and_auton_strings_are_rejected(tmp_path):
    for pad in ("pad", "stick0", "pad-1", "padx", "pad1.5", "0", ""):
        text = re.escape(f"invalid pad binding {pad!r}")
        with pytest.raises(ValidationError, match=text):
            RobotEntry(name="ada", control="human", pad=pad)
        with pytest.raises(ValidationError, match=text):
            _from_file(tmp_path, f'control = "human"\npad = "{pad}"')
    for control in ("idle", "scripted"):
        with pytest.raises(ValidationError, match=f"'ada' binds 'pad0' but control is '{control}'"):
            _from_file(tmp_path, f'control = "{control}"\npad = "pad0"')
    for auton in ("auton_shoot", "scriptd:auton_shoot", "scripted", "human", ""):
        text = re.escape(f"robot 'ada' has invalid auton {auton!r}")
        with pytest.raises(ValidationError, match=text):
            RobotEntry(name="ada", auton=auton)
        with pytest.raises(ValidationError, match=text):
            _from_file(tmp_path, f'auton = "{auton}"')

    good = _from_file(tmp_path, 'control = "human"\npad = "pad3"\nauton = "idle"').robots[0]
    assert good.pad_slot == 3 and good.auton_is_idle and good.auton_routine is None
    good = _from_file(tmp_path, 'auton = "scripted:auton_shoot"').robots[0]
    assert good.pad_slot is None
    assert not good.auton_is_idle and good.auton_routine == "auton_shoot"


def _objection(robots: int = 1, **fuel) -> str:
    """What the config says against these ball numbers, "" if it takes them."""
    try:
        Config(
            fuel=FuelConfig(**fuel),
            mechanism=MechanismConfig(path_capacity=3),
            robots=tuple(RobotEntry(name=f"r{i}") for i in range(robots)),
        )
    except ValidationError as e:
        return str(e)
    return ""


def test_ball_budget_and_stage_jitter_are_validated():
    # Two depots of 10, two chutes of 5, and what each robot can hold of its preload: at most 3.
    for robots, preload, needed in ((2, 2, 34), (1, 2, 32), (2, 8, 36)):
        balls = {"depot_count": 10, "chute_count": 5, "preload": preload}
        assert _objection(robots, pool_size=needed, **balls) == ""
        assert f"staged fuel ({needed}) exceeds pool_size ({needed - 1})" in _objection(
            robots, pool_size=needed - 1, **balls
        )

    # Sizes that are exact in binary: neighbours are 0.0625 m apart, so each may move 0.03125 m.
    room = {"diameter": 0.125, "stage_pitch": 0.1875}
    assert _objection(**room, stage_jitter=0.0312) == ""
    for jitter in (0.03125, 0.04):
        assert "stage_jitter must be <" in _objection(**room, stage_jitter=jitter)


def _sections(value, path="config"):
    yield path, value
    for name in type(value).model_fields:
        child = getattr(value, name)
        for i, part in enumerate(child if isinstance(child, tuple) else (child,)):
            if hasattr(type(part), "model_fields"):
                yield from _sections(part, f"{path}.{name}[{i}]")


def test_every_config_section_is_frozen_and_refuses_an_unknown_key():
    sections = dict(_sections(Config()))
    assert len(sections) >= 15
    for path, section in sections.items():
        name = next(iter(type(section).model_fields))
        with pytest.raises(ValidationError, match="frozen"):
            setattr(section, name, getattr(section, name))
            pytest.fail(f"{path}.{name} can be changed")
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            type(section)(**{f: getattr(section, f) for f in type(section).model_fields}, typo=1)
            pytest.fail(f"{path} takes an unknown key")
