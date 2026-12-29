"""A pass aimed by `passing.keep_in` comes down on the field from wherever our robot shoots it."""

from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from pwrdrive.config.models import Config
from pwrdrive.core import aiming
from pwrdrive.core import passing as ps
from pwrdrive.core.fouls import G405
from pwrdrive.core.model import load_field
from pwrdrive.sim2d.match import MatchSim
from pwrdrive.strategist import kernel as sk
from pwrdrive.strategist.interface import Interface
from pwrdrive.strategist.setup import config_for

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "sim"))
import shoot_on_the_move as measure  # noqa: E402

CONFIG = Config()
GUN = ps.gun_of(CONFIG, 0)
SLOWEST_RPM, FASTEST_RPM = GUN.per_m * GUN.near + GUN.base, 3000.0
REST = (0.0, 0.0)


def passes_on(field_file, red):
    f = load_field(field_file)
    hubs = np.array([(*np.subtract(h["center"], h["half"][:2]), *np.add(h["center"], h["half"][:2]))
                     for h in map(f.hub, ("blue", "red"))])  # fmt: skip
    return ps.Passes((f.length, f.width), f.alliance_zone("red" if red else "blue"), red, hubs)


@pytest.fixture(scope="module", params=("rebuilt_2026.toml", "rebuilt_2026_v2.toml"))
def both(request):
    path = CONFIG.field_file.with_name(request.param)
    return passes_on(path, False), passes_on(path, True)


def spots(p, step, edge=0.6):
    xs = np.linspace(edge, p.length - edge, round((p.length - 2 * edge) / step) + 1)
    ys = np.linspace(edge, p.width - edge, round((p.width - 2 * edge) / step) + 1)
    for x, y in itertools.product(map(float, xs), map(float, ys)):
        if not any(a - 0.5 < x < c + 0.5 and b - 0.5 < y < d + 0.5 for a, b, c, d in p.hubs):
            yield x, y


def room(p, x, y):
    return min(x, p.length - x, y, p.width - y)


def test_the_predicted_landing_is_that_of_the_shooters_own_aim():
    rng = np.random.default_rng(0)
    for _ in range(500):
        x, y, tx, ty = rng.uniform(0.5, 7.5, 4)
        vx, vy = rng.uniform(-2.0, 2.0, 2)
        shot = aiming.shot(CONFIG, (x, y, 0.25, 0.0), (vx, vy, 0.0), (tx, ty, 0.075))
        lands = ps.comes_down(GUN, x, y, vx, vy, 0.0, tx, ty)
        assert math.dist(lands, (tx, ty)) == pytest.approx(shot.miss, abs=0.04)


@pytest.mark.parametrize("pace", (0.0, 1.8, 3.5))
def test_from_every_spot_at_any_wheel_speed_the_pass_lands_on_the_field(both, pace):
    out = total = 0
    for p in both:
        for (x, y), rpm, k in itertools.product(
            spots(p, 0.4), (SLOWEST_RPM, 2500.0, FASTEST_RPM), range(8 if pace else 1)
        ):
            vel = pace * math.cos(k * math.pi / 4), pace * math.sin(k * math.pi / 4)
            plain = p.aside(x, y)
            to = p.kept_in(GUN, x, y, vel, rpm, plain)
            before = room(p, *ps.comes_down(GUN, x, y, *vel, rpm, *plain))
            after = room(p, *ps.comes_down(GUN, x, y, *vel, rpm, *to))
            assert after >= ps.RAIL_KEEP - 0.02, (p.red, x, y, vel, rpm)
            assert before < ps.RAIL_KEEP or to == pytest.approx(plain, abs=1e-9)
            out, total = out + (before < 0.0), total + 1
    assert 0.05 * total < out


def test_in_mujoco_passes_from_a_grid_of_spots_land_on_the_field(monkeypatch):
    monkeypatch.setattr(measure, "WAIT", 150)
    p = passes_on(CONFIG.field_file, False)
    rig = measure.Rig()
    plain_out = 0
    for n, (x, y) in enumerate(spots(p, 1.4)):
        plain = p.aside(x, y)
        for to in (plain, p.kept_in(GUN, x, y, REST, 0.0, plain)):
            rig.start(n, (x, y, 0.0), (0.0, 0.0, 0.0))
            (row,) = rig.fly(lambda _t: (0.0, 0.0, 0.0), [measure.GIVE], to)
            assert row is not None
            way = np.subtract(to, (x, y))
            u = way / np.hypot(*way)
            lands = np.add(to, row["long"] * u + row["left"] * np.array((-u[1], u[0])))
            if to is plain:
                plain_out += room(p, *lands) < 0.0
            else:
                assert room(p, *lands) >= ps.RAIL_KEEP, (x, y, lands)
    assert plain_out >= 40


def test_a_robot_with_another_shooter_is_refused():
    with pytest.raises(ValueError, match="robot 1"):
        ps.gun_of(CONFIG, 1)


def test_a_pass_that_lands_inside_keeps_its_aim(both):
    assert both[0].kept_in(GUN, 9.0, 1.7, REST, 2900.0, (2.9, 1.7)) == (2.9, 1.7)


def test_leaving_our_trench_a_ball_goes_back_into_our_zone(both):
    p, vel = both[0], (1.8, 0.0)
    aside = p.aside(3.6, 0.7)
    assert ps.comes_down(GUN, 3.6, 0.7, *vel, SLOWEST_RPM, *aside)[1] < 0.3
    to = p.kept_in(GUN, 3.6, 0.7, vel, SLOWEST_RPM, aside)
    x, y = ps.comes_down(GUN, 3.6, 0.7, *vel, SLOWEST_RPM, *to)
    assert ps.RAIL_KEEP < x < p.line and ps.RAIL_KEEP < y < p.width - ps.RAIL_KEEP


def test_both_alliances_aim_alike(both):
    blue, red = both
    rng, (L, W) = np.random.default_rng(2), (red.length, red.width)
    for _ in range(500):
        x, y = rng.uniform(0.5, (L - 0.5, W - 0.5))
        tx, ty = rng.uniform(ps.LANDS, (L - ps.LANDS, W - ps.LANDS))
        vx, vy = rng.uniform(-1.3, 1.3, 2)
        rpm = rng.uniform(SLOWEST_RPM, FASTEST_RPM)
        a = blue.kept_in(GUN, x, y, (vx, vy), rpm, (tx, ty))
        b = red.kept_in(GUN, L - x, W - y, (-vx, -vy), rpm, (L - tx, W - ty))
        assert (L - b[0], W - b[1]) == pytest.approx(a, abs=1e-6)


def test_no_choice_sends_a_ball_off_the_field():
    config, poses = config_for((0, 4), field="2026_v2")
    sim = MatchSim(config, 4)
    learners = np.isin(np.arange(6), (0, 4))
    play = Interface(sim, learners, seed=3)
    sim.reset(poses, np.arange(4, dtype=np.uint64))
    sim.start()
    play.reset()
    rng, r = np.random.default_rng(4), (4, 6)
    for _ in range(700):
        play.brain.held[..., :2] = rng.uniform(-2.5, 2.5, (*r, 2))
        play.brain.held[..., 2] = rng.uniform(-3.0, 3.0, r)
        play.choose(np.ones(r, bool), rng.integers(0, sk.CELLS, r), rng.integers(1, sk.FUELS, r),
                    3.0)  # fmt: skip
        play.play(int(rng.integers(5, 20)))
    assert play.stats.passed[:, learners].sum() > 50
    assert sim.fouls.count[:, learners, G405].sum() == 0
