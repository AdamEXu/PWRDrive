"""The strategist: the value comparison, the slider, commitment, errands and the rules' gates."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pwrdrive.learned_driving import defense_eval as de
from pwrdrive.learned_driving import human_kernel as hk
from pwrdrive.learned_driving import strategist as sg
from tests.test_defense import world


class Match:
    """Our red robot at (13, 4) and three blue opponents, all scoring at the strategist's prior
    rate, which nothing they score here changes."""

    def __init__(self, name="2026", left=100.0, first_off=-1.0, **opp):
        self.C = sg.params(name, sg.config(name, prior_s=1e9))
        self.st = np.zeros(sg.STATE)
        sg.reset(self.st)
        self.out = np.zeros(sg.OUT_SIZE)
        self.me = np.zeros(len(sg.ME))
        self.opp = np.zeros((sg.N_OPP, len(sg.OPP)))
        me = self.me
        me[sg.I_LEFT], me[sg.I_FIRST_OFF], me[sg.I_TEAM] = left, first_off, 1.0
        me[sg.I_X], me[sg.I_Y], me[sg.I_ETA] = 13.0, 4.0, math.inf
        me[sg.I_HOME_X], me[sg.I_HOME_Y] = 13.5, 4.0
        for k in range(sg.N_OPP):
            p = self.opp[k]
            p[sg.P_ROBOT], p[sg.P_X], p[sg.P_Y] = 3 + k, 4.0, 2.0 + 2.0 * k
            p[sg.P_DENY_X], p[sg.P_DENY_Y] = 3.0, 4.0
            for name_, value in opp.items():
                p[sg.OPP.index(name_)] = value

    def run(self, seconds, offense=0.0, dt=0.1, **me):
        """Steps of `dt` for `seconds`; the modes seen, one per step."""
        for name, value in me.items():
            self.me[sg.ME.index(name)] = value
        modes = []
        for _ in range(round(seconds / dt)):
            self.me[sg.I_OFFENSE] = offense
            sg.step(self.C, self.me, self.opp, self.st, self.out)
            self.me[sg.I_T] += dt
            self.me[sg.I_LEFT] -= dt
            modes.append(int(self.out[sg.O_MODE]))
        return modes

    @property
    def mode(self):
        return int(self.out[sg.O_MODE])

    @property
    def mark(self):
        return int(self.opp[int(self.out[sg.O_MARK]), sg.P_ROBOT])

    def why(self):
        return sg.explain(self.out, self.opp)


def busy(**changes):
    """2026 with our hub off for the next 24 s and theirs on, us holding a full load and the
    opponents near us, 4 s from our scoring place."""
    m = Match(left=129.0, first_off=1.0, x=12.0, deny_x=4.0, **changes)
    m.me[sg.I_LOAD] = 1.0
    return m


def test_hub_shifts_are_those_of_the_match_kernel():
    S, F, K = world("2026", left=140.0)
    C = sg.params("2026")
    first = float((S[0]["seed"] >> 11) & 1)
    for tick in range(0, 7000, 50):
        S[0]["tick"] = tick
        left = (S[0]["ends"] - tick) * 0.02
        for team in (0, 1):
            assert sg.hub_on(C, team, first, left) == _active(S, K, team)


@hk.njit
def _active(S, K, team):
    return hk.hub_active(S[0], K, team)


def test_defends_while_our_hub_is_off_and_scores_when_it_comes_on():
    m = busy()
    m.run(3.0)
    assert m.mode == sg.DEFENSE and "worth more" in m.why()
    modes = m.run(25.0)
    back = modes.index(sg.OFFENSE) * 0.1 + 3.0
    assert 15.0 < back < 24.0


def test_plus_100_never_defends_and_minus_100_always_does():
    m = busy()
    assert set(m.run(30.0, offense=100.0)) == {sg.OFFENSE}
    assert "the slider" in m.why()
    m = Match(left=120.0)
    m.me[sg.I_LOAD] = 0.0
    modes = m.run(30.0, offense=-100.0)
    assert modes[0] == sg.DEFENSE and set(modes) == {sg.DEFENSE}


def near():
    """Both hubs always active and the opponents next to us: offense is worth about four times
    as much as defense."""
    return Match(left=120.0, x=12.0, deny_x=13.0)


def test_the_slider_biases_the_comparison():
    shares = [np.mean(np.array(near().run(20.0, offense=s)) == sg.DEFENSE) for s in (-80, 0, 50)]
    assert shares[0] > 0.9 and shares[1] == shares[2] == 0.0
    assert set(busy().run(20.0, offense=50.0)[10:30]) == {sg.DEFENSE}


def test_a_switch_needs_two_wins_in_a_row():
    m = busy()
    m.run(0.45)
    assert m.mode == sg.OFFENSE and "twice" in m.why()
    m.run(0.5)
    assert m.mode == sg.DEFENSE


def test_a_slider_move_of_20_decides_at_once():
    m = near()
    m.run(1.0, offense=0.0)
    assert m.mode == sg.OFFENSE
    m.run(0.1, offense=-80.0)
    assert m.mode == sg.DEFENSE


def test_a_leg_near_its_end_is_finished_first():
    m = busy()
    m.run(2.0, eta=2.0)
    assert m.mode == sg.OFFENSE and "finishing the leg" in m.why()
    m.run(1.0, eta=math.inf)
    assert m.mode == sg.DEFENSE


def test_spells_last_4_to_12_s_and_a_mark_left_waits_3_s():
    m = Match(left=120.0)
    modes, marks = [], []
    for _ in range(400):
        modes += m.run(0.1, offense=-100.0)
        marks.append(m.mark)
    assert set(modes) == {sg.DEFENSE}
    changes = [k for k in range(1, len(marks)) if marks[k] != marks[k - 1]]
    spells = np.diff([0, *changes]) * 0.1
    assert spells.max() <= 12.0 + 1e-6 and spells[:-1].min() >= 4.0 - 1e-6
    for a, b in zip(changes, changes[1:], strict=False):
        assert b - a >= 30 or marks[b] != marks[a - 1]


def test_an_errand_outranks_everything():
    m = Match(left=120.0)
    m.run(1.0, offense=-100.0)
    m.run(0.1, offense=-100.0, errand=1.0)
    assert m.mode == sg.ERRAND
    m.run(0.1, offense=-100.0, errand=0.0)
    assert m.mode == sg.DEFENSE


def test_the_2025_cap_holds_a_post_on_our_side_and_says_why():
    m = Match(name="2025", left=120.0)
    m.run(1.0, offense=-100.0, beyond=1.0)
    assert m.mode == sg.POST and "cap" in m.why()
    assert m.out[sg.O_POST_X] > 0.5 * m.C[sg.C_LENGTH]
    m.run(0.5, offense=-100.0, beyond=0.0)
    assert m.mode == sg.DEFENSE


def test_a_mark_in_its_protected_zone_is_not_chosen():
    m = Match(left=120.0)
    m.opp[0, sg.P_PROTECTED] = m.opp[1, sg.P_PROTECTED] = 1.0
    m.run(1.0, offense=-100.0)
    assert m.mode == sg.DEFENSE and m.mark == 5
    m.opp[2, sg.P_PROTECTED] = 1.0
    m.run(0.5, offense=-100.0)
    assert m.mode == sg.POST and "protects" in m.why()


def test_a_safe_lead_stops_defending():
    m = busy()
    m.run(3.0)
    assert m.mode == sg.DEFENSE
    m.run(0.5, margin=500.0)
    assert m.mode == sg.OFFENSE and "lead" in m.why()


@pytest.fixture(scope="module")
def played():
    return {
        arm: de.play_arm("2026", arm.split()[0], 40, 11, offense=float(arm.split()[1]))
        for arm in ("none 0", "strategist 100", "strategist 0")
    }


def test_plus_100_plays_exactly_as_offense_alone(played):
    np.testing.assert_array_equal(
        played["none 0"][:, : de.O_SCORES], played["strategist 100"][:, : de.O_SCORES]
    )
    assert not played["strategist 100"][:, de.O_DEFENDING].any()


def test_in_2026_it_defends_mostly_while_our_hub_is_off(played):
    o = played["strategist 0"]
    assert o[:, de.O_DEF_OFF].mean() > 3.0 * o[:, de.O_DEF_ON].mean()
    assert o[:, de.O_SWITCHES].mean() < 140.0 / 8.0
