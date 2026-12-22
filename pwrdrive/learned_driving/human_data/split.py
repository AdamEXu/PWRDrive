"""Which events are for developing opponents and which are kept for testing them.

    uv run python -m pwrdrive.learned_driving.human_data.split

Writes split.json, which is committed. It was drawn before anyone looked at behaviour, from
match counts and missing-sample fractions only. Do not redraw it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .download import RAW

SPLIT = Path(__file__).with_name("split.json")
SEED = 4765
HELD_OUT_PER_SEASON = {2022: 4, 2023: 3, 2024: 2}
EXCLUDED = {"2024waahs": "x coordinates are squeezed and the sides are mixed up"}
# Their coordinates need a correction fitted by hand, so they cannot be unseen data.
DEVELOPMENT_ONLY = {"2022wasno": "y is mirrored", "2023orwil": "qm1-15 have a suspect frame"}
MIN_MATCHES = 20
MAX_MISSING = 0.3


def draw(events: dict[str, dict], seed: int = SEED) -> list[str]:
    """Held-out events; `events` maps a key to its inventory entry."""
    rng = np.random.default_rng(seed)
    held_out = []
    for year, count in HELD_OUT_PER_SEASON.items():
        eligible = sorted(
            key
            for key, e in events.items()
            if key.startswith(str(year))
            and key not in EXCLUDED
            and key not in DEVELOPMENT_ONLY
            and e["matches"] >= MIN_MATCHES
            and e["missing_fraction"] <= MAX_MISSING
        )
        held_out += sorted(rng.choice(eligible, count, replace=False).tolist())
    return held_out


def teams_by_event(raw: Path = RAW) -> dict[str, set[str]]:
    teams: dict[str, set[str]] = {}
    for path in sorted((raw / "metadata").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            meta = json.loads(line)
            for side in meta["alliances"].values():
                teams.setdefault(meta["event_key"], set()).update(side["team_keys"])
    return teams


def build(events: dict[str, dict], teams: dict[str, set[str]]) -> dict:
    held_out = draw(events)
    development = sorted(set(events) - set(held_out) - set(EXCLUDED))
    number = lambda team: int("".join(c for c in team if c.isdigit()))  # noqa: E731
    seen = {
        year: (
            set().union(*(teams[e] for e in development if e.startswith(str(year)))),
            set().union(*(teams[e] for e in held_out if e.startswith(str(year)))),
        )
        for year in HELD_OUT_PER_SEASON
    }
    ever = set().union(*(dev for dev, _ in seen.values()))
    tested = set().union(*(held for _, held in seen.values()))
    return {
        "rule": (
            f"numpy default_rng({SEED}), {HELD_OUT_PER_SEASON} events per season, among events "
            f"with at least {MIN_MATCHES} matches and at most {MAX_MISSING:.0%} missing samples"
        ),
        "excluded": EXCLUDED,
        "development_only": DEVELOPMENT_ONLY,
        "development": development,
        "held_out": held_out,
        "teams_on_both_sides_same_season": {
            year: sorted(dev & held, key=number) for year, (dev, held) in seen.items()
        },
        "teams_on_both_sides_any_season": sorted(ever & tested, key=number),
        "teams_only_held_out": sorted(tested - ever, key=number),
    }


def load(name: str) -> list[str]:
    """Event keys of "development" or "held_out"."""
    return json.loads(SPLIT.read_text())[name]


def main() -> None:
    events = json.loads((RAW.parent / "inventory.json").read_text())["events"]
    result = build(events, teams_by_event())
    SPLIT.write_text(json.dumps(result, indent=1) + "\n")
    for name in ("development", "held_out"):
        count = sum(events[e]["matches"] for e in result[name])
        print(f"{name}: {len(result[name])} events, {count} matches")
    print("held out:", *result["held_out"])
    for year, both in result["teams_on_both_sides_same_season"].items():
        print(f"{year}: {len(both)} teams on both sides")
    print(
        f"any season: {len(result['teams_on_both_sides_any_season'])} on both sides, "
        f"{len(result['teams_only_held_out'])} only held out"
    )


if __name__ == "__main__":
    main()
