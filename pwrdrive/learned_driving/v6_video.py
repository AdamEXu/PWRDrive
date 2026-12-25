"""Films of version 6 behind the light filter on the 2026 field, bumps closed and trenches open,
among human-like robots, seen from above, with version 5 on the same seeds where a robot holds
the trench lane on the route. Needs ffmpeg.

    uv run python -m pwrdrive.learned_driving.v6_video

`v6_2026.mp4` has four chapters of episodes chosen by seed and not by result: the first
episodes of a seed block; the first with a robot standing in or at the mouth of the passage on
the route, version 6 above and version 5 below on the same seeds; the first with targets in and
past the trenches; and the trips of version 6 that went wrong among the first `SEARCH` of the
block, in seed order. Closed bumps are outlined. Seeds are from the "held_out_v6" block, past
the ones `eval_v6` reports on.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .arena import ArenaEnv
from .arena_compare import CONSTANT, MOVING, TRACE_PRIMARY
from .arena_config import HUMAN_MATCH, MAX_ROBOTS
from .config import seeds_for
from .eval_v5 import config
from .eval_v6 import SPLIT, V6
from .human_retrain_video import NAMES, TITLES, film
from .shield_eval import make
from .v5_video import Panel2026, went_wrong

FIRST = 100_000
SEARCH = 300
SHOWN = 6
HELD = 3
CONDITIONS = {"2026": {}, "2026_held": {"lane_loiter": 1.0}, "2026_trench": {"trench_targets": 1.0}}
TITLES |= {
    "2026": "2026, bumps closed", "2026_held": "2026, a robot holds the trench lane",
    "2026_trench": "2026, target in or past a trench", "2026_failed": "2026, went wrong",
}  # fmt: skip
NAMES |= {"v6+shield": "version 6 with the filter", "v5+shield": "version 5 with the filter"}


def record(who: str, condition: str, seeds: np.ndarray, threads: int) -> dict[str, np.ndarray]:
    cfg = config("2026", **CONDITIONS[condition])
    env = ArenaEnv(len(seeds), cfg, split=SPLIT, autoreset=False, threads=threads)
    mine = make(who, None, "2026")(env.spec)
    obs = env.reset(seeds=seeds, lineups=HUMAN_MATCH)
    s = env.state
    trace = []

    def keep():
        row = {k: s[k].astype(np.float32) for k in MOVING}
        row |= {k: s[k][:, 0].astype(np.float32) for k in TRACE_PRIMARY}
        trace.append(row)

    constant = {f"world/{k}": s[k].copy() for k in CONSTANT}
    keep()
    actions = np.zeros((len(seeds), MAX_ROBOTS, 3), np.float32)
    active = np.ones(len(seeds), bool)
    while active.any():
        actions[:, 0] = mine.act(obs[:, 0], active)
        obs, *_ = env.step(actions)
        active = s["outcome"] == 0
        keep()
    moving = {f"trace/{k}": np.stack([row[k] for row in trace]) for k in trace[0]}
    return {**constant, **moving, "records": env.records()}


def main() -> None:
    import pwrdrive.learned_driving.human_retrain_video as hv

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=V6 / "video")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    hv.HumanPanel = Panel2026
    new, old = "v6+shield", "v5+shield"
    block = seeds_for(SPLIT, HUMAN_MATCH, FIRST + SEARCH)[FIRST:]
    runs = {(c, new): record(new, c, block[:SHOWN], args.threads) for c in ("2026", "2026_trench")}
    held = record(new, "2026_held", block[:SEARCH], args.threads)
    put = np.flatnonzero(held.pop("records")["loiterer"] > 0)[:HELD]
    print(f"held-lane seeds {block[put].tolist()}")
    for who in (new, old):
        runs["2026_held", who] = record(who, "2026_held", block[put], args.threads)
    search = record(new, "2026", block, args.threads)
    bad = np.flatnonzero(went_wrong(search.pop("records")))
    wrong = bad[:SHOWN]
    print(f"{len(bad)} of {SEARCH} trips went wrong; showing seeds {block[wrong].tolist()}")
    runs["2026_failed", new] = record(new, "2026", block[wrong], args.threads)
    for r in runs.values():
        r.pop("records", None)
    picks = lambda c, who, k: [(c, who, i) for i in range(k)]  # noqa: E731
    chapters = [
        ("Version 6 with the light safety filter among human-like robots",
         "The first episodes of a seed block, in seed order and not chosen by result.",
         picks("2026", new, SHOWN)),
        ("A robot holds the trench lane on the route",
         "Version 6 above, version 5 below, on the same seeds: the first such episodes of the "
         "block.", picks("2026_held", new, len(put)) + picks("2026_held", old, len(put))),
        ("Targets in and past the trenches",
         "The first such episodes of the block, in seed order.", picks("2026_trench", new, SHOWN)),
        ("Trips that went wrong",
         f"In seed order, among the first {SEARCH} of the block: no arrival, a crash, a likely "
         "foul, a hard partner hit or a trench-leg touch.", picks("2026_failed", new, len(wrong))),
    ]  # fmt: skip
    film(args.out / "v6_2026.mp4", runs, chapters, named=True)


if __name__ == "__main__":
    main()
