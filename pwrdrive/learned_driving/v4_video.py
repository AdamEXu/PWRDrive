"""Films of version 4 on the 2026 field among human-like robots, seen from above. Needs ffmpeg.

    uv run python -m pwrdrive.learned_driving.v4_video

`v4_2026.mp4` shows version 4 in the first episodes of a seed block, not chosen by result: plain
matches, then matches whose robot is handed over under way. `v3_and_v4_2026.mp4` shows the same
episodes driven by version 3 above and version 4 below.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .arena import ArenaEnv
from .arena_compare import CONSTANT, MOVING, TRACE_PRIMARY
from .arena_config import HUMAN_MATCH, MAX_ROBOTS
from .arena_eval import factory
from .arena_video import CAPTION
from .config import seeds_for
from .eval_2026 import DRIVERS, SPLIT, V4, match_config
from .field import load_field
from .human_retrain_video import NAMES, TITLES, HumanPanel, film

FIRST = 100_000
CONDITIONS = {"2026": {}, "2026_moving": {"moving_start": 1.0}}
TITLES |= {"2026": "2026 field", "2026_moving": "2026, handed over under way"}
NAMES |= {"v4": "version 4"}
FIELD = load_field(match_config("2026").field_path).arrays


def record(who: str, condition: str, count: int, threads: int) -> dict[str, np.ndarray]:
    config = match_config("2026", **CONDITIONS[condition])
    seeds = seeds_for(SPLIT, HUMAN_MATCH, FIRST + count)[FIRST:]
    env = ArenaEnv(count, config, split=SPLIT, autoreset=False, threads=threads)
    mine = factory(DRIVERS[who])(env.spec)
    obs = env.reset(seeds=seeds, lineups=HUMAN_MATCH)
    s = env.state
    trace = []

    def keep():
        row = {k: s[k].astype(np.float32) for k in MOVING}
        row |= {k: s[k][:, 0].astype(np.float32) for k in TRACE_PRIMARY}
        trace.append(row)

    constant = {f"world/{k}": s[k].copy() for k in CONSTANT}
    keep()
    actions = np.zeros((count, MAX_ROBOTS, 3), np.float32)
    active = np.ones(count, bool)
    while active.any():
        actions[:, 0] = mine.act(obs[:, 0], active)
        obs, *_ = env.step(actions)
        active = s["outcome"] == 0
        keep()
    moving = {f"trace/{k}": np.stack([row[k] for row in trace]) for k in trace[0]}
    return {**constant, **moving}


class Panel2026(HumanPanel):
    def __init__(self, box, data: dict, title: str, index: int):
        super().__init__(box, data, title, index)
        self.F = FIELD
        x0, y0, x1, y1 = box
        self.scale = min((x1 - x0 - 16) / self.F.length, (y1 - y0 - CAPTION - 8) / self.F.width)
        self.ox = (x0 + x1 - self.scale * self.F.length) / 2
        self.oy = y0 + CAPTION + self.scale * self.F.width


def main() -> None:
    import pwrdrive.learned_driving.human_retrain_video as hv

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=V4 / "video")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    hv.HumanPanel = Panel2026
    runs = {(c, who): record(who, c, 6, args.threads) for c in CONDITIONS for who in ("v3", "v4")}
    note = "The first episodes of a seed block, in seed order and not chosen by result."
    chapters = [
        (f"Version 4 among human-like robots: {TITLES[c]}", note, [(c, "v4", i) for i in range(6)])
        for c in CONDITIONS
    ]
    film(args.out / "v4_2026.mp4", runs, chapters, named=False)
    chapters = [
        (f"The same three episodes: {TITLES[c]}", note,
         [(c, who, i) for who in ("v3", "v4") for i in range(3)])
        for c in CONDITIONS
    ]  # fmt: skip
    film(args.out / "v3_and_v4_2026.mp4", runs, chapters, named=True)


if __name__ == "__main__":
    main()
