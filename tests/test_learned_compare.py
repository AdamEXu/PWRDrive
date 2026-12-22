from dataclasses import replace

import numpy as np
import pytest

from pwrdrive.learned_driving import arena_compare as ac
from pwrdrive.learned_driving.arena_config import Lineup
from pwrdrive.learned_driving.arena_eval import run_worlds
from pwrdrive.learned_driving.config import seeds_for


def test_compare_counts_what_the_arena_evaluation_counts():
    c = ac.Condition(Lineup.DEFENDED, episodes=12, skip=3)
    ours = ac.run_arena("baseline", c, "validation", threads=2)
    theirs = run_worlds("baseline", Lineup.DEFENDED, seeds_for("validation", Lineup.DEFENDED, 15)[3:], threads=2)  # noqa: E501 # fmt: skip
    e = ours["episodes"]
    for k in ("seed", "outcome", "tick"):
        np.testing.assert_array_equal(e[k], theirs[k])
    np.testing.assert_array_equal(e["contact_s"], theirs["contact_s"][:, 0])
    np.testing.assert_array_equal(ours["trace/outcome"][-1], e["outcome"])
    np.testing.assert_array_equal(ours["trace/tick"][-1], e["tick"])
    called = theirs["fouls"][:, 1:].sum(1)
    assert np.all(e["pin_fouls"] + e["camp_fouls"] >= 0)
    assert np.all((called > 0) >= (e["camp_fouls"] > 0))


def test_compare_refuses_to_pair_different_episodes():
    e = np.zeros(4, ac.EXTRA)
    other = e.copy()
    other["seed"] += 1
    with pytest.raises(RuntimeError, match="same episodes"):
        ac.against(e, other)


def test_every_condition_is_reported_under_the_rules_it_ran():
    for name, c in ac.conditions().items():
        assert c.old_rules == name.startswith("old_")
        assert (c.defender is not None) == (c.kind in (Lineup.DUEL, Lineup.MATCH) and not c.old_rules)  # noqa: E501 # fmt: skip
    ramming, defended = ac.conditions()["ramming"], ac.conditions()["defended"]
    assert ramming.skip >= defended.skip + defended.episodes
    assert replace(ramming, skip=0, config=None) == defended
