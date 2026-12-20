"""Populations of human-like robots for training and testing a driver.

    uv run python -m pwrdrive.learned_driving.human_population    # human_play/profiles_test.json

`people.toml` holds one best guess at how people drive. Much of it is a guess, so a driver trained
against only that would learn its quirks. `population` draws whole other sets of habits around it:
more or less swerving, slower reactions, rougher defending, worse manners. The fitted robots also
cross the field too slowly, so there are `fast` populations: the faster half of the measured robots,
using their speed. Training gets a new population every few seconds of play. Tests use fixed ones
from a stream of their own, and robots measured at events that neither the training profiles nor the
tuned habits came from.
"""

from __future__ import annotations

import json
from dataclasses import fields, replace

import numpy as np

from .field import REPO_ROOT
from .human_config import (
    AT,
    LEVELS,
    PLAY,
    HumanArrays,
    HumanConfig,
    game,
    human_arrays,
    profile_table,
)

V3 = REPO_ROOT / "runs" / "learned_driving" / "v3"
TEST_PROFILES = PLAY / "profiles_test.json"
TRAIN, VALIDATION, TEST = 0, 1, 2
_STREAM = 20261220
TOP_SPEED = 5.2  # m/s; one measured robot-match in a hundred is faster

# Factors for a setting as a whole. The fitted robots swerve half as much as people do, so what
# makes them swerve reaches further up than down.
_SCALED = {
    "speed_gain": (0.9, 1.15),
    "accel_gain": (0.8, 1.5),
    "brake_gain": (0.7, 1.2),
    "side_gain": (0.8, 1.4),
    "effort": (0.8, 1.5),
    "dwell_gain": (0.5, 1.5),
    "wobble": (0.5, 1.8),
    "headway": (0.5, 3.0),
    "bend_cost": (0.25, 1.4),
    "wait_cost": (0.5, 2.5),
    "care": (0.4, 2.0),
    "room_team": (0.65, 1.3),
    "room_opponent": (0.7, 1.6),
    "horizon": (0.6, 1.4),
    "near": (0.15, 1.0),
    "defenders": (1.0, 4.0),
    "keen": (0.7, 1.6),
    "defend_s": (0.5, 1.8),
    "defend_gap": (0.9, 1.2),
    "defend_angle": (0.2, 1.8),
    "lane": (0.5, 1.6),
    "detours": (0.5, 1.6),
}
# Ranges that a population's own (low, high) lies in, or its single value.
_DRAWN = {
    "reaction": (0.08, 0.60),
    "look": (0.10, 0.90),
    "judge_pos": (0.0, 0.30),
    "judge_vel": (0.0, 0.80),
    "misjudge": (0.6, 1.4),
    "patience": (0.5, 8.0),
    "stuck_s": (0.5, 4.0),
    "pin_patience": (0.1, 1.3),
    "obey": (0.5, 1.0),
    "notice_team": (0.4, 1.0),
    "notice_opponent": (0.3, 1.0),
    "push_on": (0.1, 1.0),
    "turns": (0.1, 1.0),
    "turn_speed": (0.8, 6.0),
    "loyalty": (0.2, 1.0),
}
_SHARES = {"defenders", "keen", "effort"}
# Factors instead of the above in a fast population.
_FAST = {
    "speed_gain": (1.1, 1.4),
    "accel_gain": (1.2, 1.9),
    "effort": (1.5, 2.4),
    "flat_out": (0.3, 0.8),
    "errand": (0.2, 0.8),
    "lane": (0.3, 0.9),
}


def population(base: HumanConfig, split: int, index: int, *, fast: bool = False) -> HumanConfig:
    """The `index`th set of habits of a split, around `base`."""
    rng = np.random.default_rng((_STREAM, split, index, int(fast)))
    changed = {}
    for name, (lo, hi) in (_SCALED | _FAST if fast else _SCALED).items():
        by = np.exp(rng.uniform(np.log(lo), np.log(hi)))
        was = np.atleast_1d(getattr(base, name))
        value = np.minimum(was * by, 0.95) if name in _SHARES else was * by
        changed[name] = tuple(value.tolist()) if len(was) > 1 else float(value[0])
    for name, (lo, hi) in _DRAWN.items():
        a, b = np.sort(rng.uniform(lo, hi, 2)).tolist()
        changed[name] = (a, b) if np.size(getattr(base, name)) > 1 else a
    return replace(base, **changed)


def humans(
    name: str = "2025",
    habits: HumanConfig | None = None,
    *,
    fast: bool = False,
    tested: bool = False,
) -> HumanArrays:
    """Robots of a game with other habits, only the `fast` ones of them, or, if `tested`, with the
    profiles kept for tests."""
    g = game(name)
    arrays = human_arrays(g, habits)
    if tested:
        arrays = arrays._replace(profiles=profile_table(g.seasons, TEST_PROFILES))
    profiles = arrays.profiles.copy()
    if fast:
        order = np.argsort(profiles[..., 0], axis=1)[:, profiles.shape[1] // 2 :]
        profiles = np.take_along_axis(profiles, order[..., None], axis=1)
    most = TOP_SPEED / arrays.habits[AT["speed_gain"]]
    profiles[..., 0] = np.minimum(profiles[..., 0], most)
    return arrays._replace(profiles=profiles)


def build_test_profiles() -> None:
    from .human_fit import PROFILE_COLUMNS, SEASONS, profile_rows, split_events

    out: dict = {"check_events": split_events()["check"], "columns": PROFILE_COLUMNS}
    for year in SEASONS:
        out[str(year)] = profile_rows(year, "check", np.random.default_rng(_STREAM))
    TEST_PROFILES.write_text(json.dumps(out) + "\n")
    print({y: [len(out[str(y)][k]) for k in LEVELS] for y in SEASONS})


assert {*_SCALED, *_DRAWN, *_FAST} <= {f.name for f in fields(HumanConfig)}

if __name__ == "__main__":
    build_test_profiles()
