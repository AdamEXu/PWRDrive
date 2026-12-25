"""Points in full matches, stops that a shove interrupts, and the hand-written defender."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from pwrdrive.learned_driving import arena_kernel as ak
from pwrdrive.learned_driving import defense
from pwrdrive.learned_driving import defense_eval as de
from pwrdrive.learned_driving import human_kernel as hk
from pwrdrive.learned_driving.arena_config import MAX_ROBOTS, ArenaConfig, arena_kernel_config
from pwrdrive.learned_driving.config import TICK
from pwrdrive.learned_driving.human_config import SCORING_AT, game, human_arrays, scoring
from pwrdrive.learned_driving.human_sim import BRAINS, play

# The judge's matches of 2022-2024 (runs/learned_driving/human_sim/judge) must stay as they were:
# with scoring off, nothing of it may change what the robots draw or do.
FROZEN = {"2022": "3083e46b57e9aab5", "2023": "d54f61d410cb2da6", "2024": "6ec7a3ab654a27de"}


@pytest.mark.parametrize("name", sorted(FROZEN))
def test_without_scoring_matches_play_as_before(name):
    p = play(name, 6, 918273, threads=4)
    assert not p["points"].any()
    assert (
        hashlib.sha256(p["pose"].tobytes() + p["mode"].tobytes()).hexdigest()[:16] == FROZEN[name]
    )


@pytest.mark.parametrize("name", ["2022", "2023", "2024", "2025", "2026"])
def test_every_game_has_a_scoring_model(name):
    g = game(name)
    values = scoring(g)
    assert values[SCORING_AT["on"]] == 1.0 and (values[SCORING_AT["points"] :][:3] > 0).all()
    assert len(g.scoring.place_points) == len(g.places) and g.scoring.fouls[1] > g.scoring.fouls[0]
    assert not human_arrays(g).scoring.any()


def test_scored_matches_pay_more_to_better_robots():
    for name in ("2023", "2026"):
        p = play(name, 60, 3, threads=4, scored=True)
        by_level = [p["points"][p["level"] == k].mean() for k in range(3)]
        assert 0 < by_level[0] < by_level[1] < by_level[2]


def world(name, left=100.0):
    g = game(name)
    K = arena_kernel_config(
        ArenaConfig(field_path=g.field_path), BRAINS, human_arrays(g, scored=True)
    )
    S = np.zeros(1, ak.WORLD)
    w = S[0]
    w["n"], w["team"][3:], w["team"][:3], w["half"][:] = MAX_ROBOTS, 0, 1, 0.45
    w["x"][:], w["y"][:] = np.linspace(7.0, 9.0, MAX_ROBOTS), 7.0
    w["ends"], w["tick"] = round(left / TICK), 0
    w["touch"][:] = ak.LONG_AGO
    return S, g.field.arrays, K


@hk.njit
def _stand(S, F, K, j, dt, steps):
    w = S[0]
    for _ in range(steps):
        hk._watch(w, F, K, j, dt)
        w.tick += 5


def standing(name, j=3, at=(2.6, 4.0)):
    S, F, K = world(name)
    w = S[0]
    w["x"][j], w["y"][j] = at
    w["tx"][j], w["ty"][j] = at
    hm, ht = w["hm"][j], w["ht"][j]
    hm[hk.M_MODE], hm[hk.M_FINAL], hm[hk.M_KIND] = hk.STAND, 1.0, hk.SCORE
    hm[hk.M_TIMER], hm[hk.M_LOAD] = 2.0, 1.0
    ht[hk.T_POINTS], ht[hk.T_CAPACITY], ht[hk.T_FIRE] = 3.0, 1.0, 1e9
    ht[hk.T_SETTLE], ht[hk.T_PATIENCE], ht[hk.T_ITINERARY] = 1.0, 9.0, -1.0
    return S, F, K


def test_a_stop_counts_only_while_nobody_touches_it():
    S, F, K = standing("2023")
    _stand(S, F, K, 3, 0.125, 4)
    assert S[0]["hm"][3, hk.M_TIMER] == 1.5
    S[0]["touch"][3, 0] = S[0]["touch"][0, 3] = 0.0
    _stand(S, F, K, 3, 0.125, 10)
    assert S[0]["hm"][3, hk.M_TIMER] == 1.5
    S[0]["touch"][3, 0] = S[0]["touch"][0, 3] = ak.LONG_AGO
    _stand(S, F, K, 3, 0.125, 8)
    assert S[0]["hm"][3, hk.M_TIMER] == 1.5
    _stand(S, F, K, 3, 0.125, 8)
    assert S[0]["hm"][3, hk.M_TIMER] == 0.5


def test_a_shoved_robot_drives_back_and_scores_once_it_has_stood_its_time():
    S, F, K = standing("2023")
    S[0]["x"][3] += 1.5
    _stand(S, F, K, 3, 0.1, 1)
    assert S[0]["hm"][3, hk.M_MODE] == hk.DRIVE and S[0]["hm"][3, hk.M_STOPS] == 1.0
    S, F, K = standing("2023")
    _stand(S, F, K, 3, 0.125, 16)
    assert S[0]["hm"][3, hk.M_BANKED] == pytest.approx(3.0)
    assert S[0]["hm"][3, hk.M_LOAD] == 0.0


def test_the_amp_pays_less_than_the_speaker():
    S, F, K = standing("2024", at=(2.2, 7.45))
    _stand(S, F, K, 3, 0.125, 16)
    assert S[0]["hm"][3, hk.M_BANKED] == pytest.approx(0.4 * 3.0)


@hk.njit
def _active(S, K, team, ticks):
    out = np.empty(len(ticks), np.bool_)
    for k in range(len(ticks)):
        S[0].tick = ticks[k]
        out[k] = hk.hub_active(S[0], K, team)
    return out


def test_2026_hubs_take_turns_between_the_first_10_s_and_the_last_30():
    S, F, K = world("2026", left=140.0)
    left = np.array([135.0, 120.0, 95.0, 70.0, 45.0, 20.0])
    ticks = np.round((140.0 - left) / TICK).astype(np.int64)
    blue, red = _active(S, K, 0, ticks), _active(S, K, 1, ticks)
    assert blue[0] and red[0] and blue[-1] and red[-1]
    assert (blue[1:5] != red[1:5]).all() and (blue[1:4] != blue[2:5]).all()


@pytest.fixture(scope="module")
def arms():
    return {
        name: {arm: de.play_arm(name, arm, 60, 77) for arm in ("none", "shadow")}
        for name in ("2025", "2026")
    }


def test_the_same_seed_draws_the_same_opponents_in_every_arm(arms):
    again = de.play_arm("2026", "none", 60, 77, threads=1)
    np.testing.assert_array_equal(again, arms["2026"]["none"])


def test_the_shadow_denies_points_and_keeps_out_of_protected_zones(arms):
    for name, played in arms.items():
        result = de.summary(name, played)["shadow"]
        assert result["denied"].mean > 0
        assert result["zone fouls"].mean < 1.5
        assert result["defending s"].mean > 100


def test_the_human_like_defender_defends_all_match():
    out = de.play_arm("2025", "human", 20, 5)
    assert np.median(out[:, de.O_DEFENDING]) > 60


@hk.njit
def _closes(S, F, K, table, x, y):
    return defense._closes_both(S[0], F, K, 0, table, x, y)


def test_g419_a_second_passage_of_a_pair_is_not_closed():
    S, F, K = world("2026")
    table = defense.passage_table(game("2026"))
    S[0]["x"][1], S[0]["y"][1] = 4.6, 0.6
    assert _closes(S, F, K, table, 4.6, 7.4)
    assert not _closes(S, F, K, table, 4.6, 5.5)
    assert not _closes(S, F, K, table, 2.0, 7.4)
