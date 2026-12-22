"""The fixed test of version 3: seeds, robots and the rule that decides."""

from __future__ import annotations

import numpy as np

from pwrdrive.learned_driving import arena_compare as ac
from pwrdrive.learned_driving import human_compare as hc
from pwrdrive.learned_driving.arena_config import HUMAN_MATCH
from pwrdrive.learned_driving.config import Outcome


def test_conditions_cover_version_twos_and_share_no_episodes():
    table = hc.conditions()
    assert {*ac.conditions()} <= {*table} and {*hc.KEPT} <= {*table}
    taken: dict[int, list] = {}
    for name, c in table.items():
        if not (name.startswith("delay") and c.kind != HUMAN_MATCH):
            world = "old" if c.old_rules else "new"
            taken.setdefault((int(c.kind), world), []).append((c.skip, c.skip + 2 * c.episodes))
    for spans in taken.values():
        spans.sort()
        assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:], strict=False))
    assert all(a >= 10_000 for k, v in taken.items() if k[0] != HUMAN_MATCH for a, _ in v)


def test_human_conditions_run_and_record_contacts(tmp_path, monkeypatch):
    monkeypatch.setitem(hc.CONTROLLERS, "v3", "baseline")
    c = ac.replace(hc.conditions()["human_defended"], episodes=12)
    e = ac.run_arena("baseline", c, "validation", 2)["episodes"]
    assert e["bumps"].shape == (12, 4) and (e["travel"] > 0).all()
    assert ((e["role"] == 1).sum(1) >= 1).mean() > 0.5
    told = hc.tell(e)
    assert 0 <= told["needless_contact"]["rate"] <= 1 and told["idle_seconds"]["mean"] >= 0


def test_circling_counts_full_turns():
    n = 80
    angle = np.linspace(0, 2 * np.pi * 1.5, n)
    turned, course = np.zeros((2, 1, 6))
    most = 0.0
    for a in angle:
        s = {k: np.zeros((1, 6)) for k in ("x", "y", "vx", "vy", "role", "mark")}
        s["role"][0, 4], s["vx"][0, 4], s["vy"][0, 4] = 1, 2 * np.cos(a), 2 * np.sin(a)
        most = max(most, ac._circling(s, np.ones(1, bool), turned, course)[0])
    assert 1.45 < most < 1.55


def fake(n, arrive, bump, rng, *, seconds=4.0, idle=0.0):
    e = np.zeros(n, ac.EXTRA)
    e["seed"] = np.arange(n)
    u, v = np.random.default_rng(0).random((2, n))
    e["outcome"] = np.where(u < arrive, Outcome.ARRIVED, Outcome.TIMED_OUT)
    e["tick"], e["idle_s"] = seconds / 0.02 + rng.integers(0, 5, n), idle
    e["bumps"][:, 0] = v < bump
    return e


def world(new: dict, odd: dict | None = None):
    """Every row the same, except the rows in `odd`."""
    rng = np.random.default_rng(1)
    names = ("all_human", "all_scripted", *hc.KEPT)
    names += tuple(f"delay{ms:03d}{t}" for ms in hc.DELAYS_MS for t in ("", "_human"))
    old = {"arrive": 0.95, "bump": 0.2}
    return {
        k: {
            "v3": fake(2000, **(new | (odd or {}).get(k, {})), rng=rng),
            "v2": fake(2000, **old, rng=rng),
        }
        for k in names
    }


def test_the_rule_wants_a_gain_without_losses_elsewhere():
    gentle = {"arrive": 0.95, "bump": 0.1}
    assert hc.verdict(world(gentle))["keep"]
    assert not hc.verdict(world({"arrive": 0.95, "bump": 0.18}))["checks"]["gain"]
    assert hc.verdict(world({"arrive": 0.97, "bump": 0.2}))["checks"]["gain"]
    worse = hc.verdict(world(gentle, {"duel_strong": {"arrive": 0.90}}))
    assert not worse["keep"] and list(worse["drops_over_3_points"]) == ["duel_strong"]
    assert hc.verdict(world(gentle, {"duel_strong": {"arrive": 0.93}}))["keep"]
    for lazy in ({"seconds": 4.6}, {"idle": 0.5}):
        assert hc.verdict(world(gentle, {"all_human": lazy}))["frozen_in"] == ["all_human"]
