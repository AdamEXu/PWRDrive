"""The 2026 field with its official sizes, and the old one, which is the default."""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pytest

from pwrdrive.config.models import Config
from pwrdrive.control.scripted import ScriptedSource
from pwrdrive.core.bump_shape import bump_shape
from pwrdrive.learned_driving.bumper_tick import OLD_BUMP, bumper_record
from pwrdrive.learned_driving.field import load_field as load_plan
from pwrdrive.learned_driving.field_mix import jittered_game
from pwrdrive.learned_driving.human_config import game
from pwrdrive.sim2d.bumpers import BumperSim, load_bump, load_field
from pwrdrive.sim2d.match_drivers import plan as script_plan

FIELDS = Path(__file__).resolve().parents[1] / "assets" / "field"
OLD, NEW = FIELDS / "rebuilt_2026.toml", FIELDS / "rebuilt_2026_v2.toml"
IN = 0.0254
# Field drawings, GE-26100: 44.40 in deep, 6.51 in tall, 15.0 degrees, .61 in lip.
OFFICIAL = {"half_depth": 22.2 * IN, "height": 6.51 * IN, "lip": 0.61 * IN}


def test_the_old_field_is_the_default():
    assert Config().field_file == OLD
    assert not Config().robot_params.belly_drag_at_contact


def test_the_bump_has_the_official_drawings_size():
    for b in tomllib.loads(NEW.read_text())["bumps"]:
        shape = bump_shape(b)
        assert b["ramp_angle_deg"] == 15.0
        for name, value in OFFICIAL.items():
            assert getattr(shape, name) == pytest.approx(value, abs=0.005 * IN), name


def test_hub_bump_and_trench_base_stand_73_inches_apart():
    raw = tomllib.loads(NEW.read_text())
    hubs = {h["name"].split("_")[1]: h for h in raw["hubs"]}
    bumps = {b["name"].removeprefix("bump_"): b for b in raw["bumps"]}
    for t in raw["trenches"]:
        place = t["name"].removeprefix("trench_")
        side, end = place.split("_")
        hub, bump = hubs[side], bumps[place]
        way = -1 if end == "low" else 1
        face = hub["center"][1] + way * hub["half"][1]
        opening = t["center"][1] - way * t["clear_span"] / 2
        base = t["arm_hi"] if end == "low" else t["arm_lo"]
        assert abs(base - face) == pytest.approx(73.0 * IN, abs=0.002)
        assert abs(base - opening) == pytest.approx(12.0 * IN, abs=0.002)
        ends = [bump["center"][1] - way * bump["width_y"] / 2,
                bump["center"][1] + way * bump["width_y"] / 2]  # fmt: skip
        assert ends == pytest.approx([face, base], abs=0.003)


def test_a_simulator_takes_the_fit_of_the_bump_it_has():
    assert not np.array_equal(load_bump(0.0154), load_bump(0.0))
    for path, half_depth in ((NEW, 0.5638), (OLD, 0.6674)):
        field = load_field(path)
        assert field.bumps[:, 2] == pytest.approx([half_depth] * 4, abs=1e-4)
        assert (BumperSim(1, 1, field=field).bump == load_bump(field.lip)).all()


def test_a_driver_named_for_the_old_map_gets_it_and_its_bump():
    old, new = game("2026"), game("2026_v2")
    assert old.field_path.name == "rebuilt_2026_plan.toml"
    assert new.field_path.name == "rebuilt_2026_v2_plan.toml"
    assert old.name == new.name and (old.places == new.places).all()
    r = {k: bumper_record(True, False, field=str(g.field_path))[0] for k, g in
         (("old", old), ("new", new))}  # fmt: skip
    assert tuple(r["old"]["bump_shape"]) == OLD_BUMP
    assert r["new"]["bump_shape"] == pytest.approx([0.16542, 0.00408, 0.01544], abs=1e-5)
    assert (r["old"]["bump"] == load_bump(0.0)).all()
    assert (r["new"]["bump"] == load_bump(0.0154)).all()


def test_a_jittered_field_keeps_the_bumps_shape(tmp_path):
    path = game(jittered_game("2026_v2", np.random.default_rng(0), tmp_path, "t")).field_path
    r = bumper_record(True, False, field=str(path))[0]
    assert r["bump_shape"] == pytest.approx([0.16542, 0.00408, 0.01544], abs=1e-5)


def test_an_old_recording_is_simulated_on_its_own_field_with_its_own_drag():
    from types import SimpleNamespace

    from pwrdrive.record import reader

    raw = Config(field_file=OLD).model_dump(mode="json")
    del raw["robot_params"]["belly_drag_at_contact"]
    kind = next(c for c in vars(reader).values() if hasattr(c, "rebuild_config"))
    config = kind.rebuild_config(SimpleNamespace(header=SimpleNamespace(config=raw)))
    assert config.field_file == OLD and not config.robot_params.belly_drag_at_contact


@pytest.mark.parametrize(("path", "red", "blue"), [(OLD, 12.5377, 4.0033), (NEW, 12.5126, 4.0284)])
def test_the_scripted_drivers_use_the_lines_of_the_field_they_play_on(path, red, blue):
    config = Config(field_file=path)
    both = script_plan(config)
    np.testing.assert_allclose(both.zone, [red, blue], atol=1e-4)
    for i, (side, line) in enumerate((("red", red + 1.2), ("blue", blue - 1.2))):
        spot = ScriptedSource(config.robot_params, side, path)._spot
        np.testing.assert_allclose(spot, (line, 8.069 / 2.0), atol=1e-4)
        assert spot == (both.spot_x[i], both.spot_y[i])


@pytest.mark.parametrize("bump_mps", [0.0, 1.5])
@pytest.mark.parametrize("plan", ["rebuilt_2026_plan.toml", "rebuilt_2026_v2_plan.toml"])
def test_drivers_can_load_both_maps_whether_or_not_they_cross_bumps(plan, bump_mps):
    arrays = load_plan(FIELDS / plan, bump_mps=bump_mps).arrays
    assert np.isfinite(arrays.nav_d).all()
