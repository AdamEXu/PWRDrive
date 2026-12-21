"""Films of version 5 behind the safety filter on the 2026 field, bumps closed and trenches open,
among human-like robots, seen from above. Needs ffmpeg.

    uv run python -m pwrdrive.learned_driving.v5_video

`v5_2026.mp4` has three chapters, each of episodes chosen by seed and not by result: the first
episodes of a seed block, the first with targets in and past the trenches, and the trips that
went wrong among the first `SEARCH` of the block (did not arrive, crashed, fouled, ran into a
teammate hard or touched a trench leg), in seed order. Closed bumps are outlined.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import ImageDraw

from .arena import ArenaEnv
from .arena_compare import CONSTANT, MOVING, TRACE_PRIMARY
from .arena_config import HUMAN_MATCH, MAX_ROBOTS
from .arena_video import CAPTION, SS
from .config import seeds_for
from .eval_v5 import SPLIT, V5, config, flags
from .field import load_field
from .human_retrain_video import NAMES, TITLES, HumanPanel, film
from .shield_eval import make

FIRST = 100_000
SEARCH = 300
SHOWN = 6
BUMP = (150, 120, 70)
CONDITIONS = {"2026": {}, "2026_trench": {"trench_targets": 1.0}}
TITLES |= {"2026": "2026, bumps closed", "2026_trench": "2026, target in or past a trench",
           "2026_failed": "2026, went wrong"}  # fmt: skip
NAMES |= {"v5+shield": "version 5 with the filter"}
FIELD = load_field(config("2026").field_path, **config("2026").field_options).arrays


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


def went_wrong(e: np.ndarray) -> np.ndarray:
    f = flags(e)
    return ~f["arrived"] | f["crashed"] | f["lane_touch"]


class Panel2026(HumanPanel):
    def __init__(self, box, data: dict, title: str, index: int):
        super().__init__(box, data, title, index)
        self.F = FIELD
        x0, y0, x1, y1 = box
        self.scale = min((x1 - x0 - 16) / self.F.length, (y1 - y0 - CAPTION - 8) / self.F.width)
        self.ox = (x0 + x1 - self.scale * self.F.length) / 2
        self.oy = y0 + CAPTION + self.scale * self.F.width

    def draw(self, d: ImageDraw.ImageDraw, t: float) -> None:
        super().draw(d, t)
        for v, count in zip(self.F.zone_v, self.F.zone_n, strict=True):
            pts = self.px(v[:count])
            d.line([*pts, pts[0]], fill=BUMP, width=2 * SS)


def main() -> None:
    import pwrdrive.learned_driving.human_retrain_video as hv

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=V5 / "video")
    p.add_argument("--who", default="v5+shield")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    hv.HumanPanel = Panel2026
    block = seeds_for(SPLIT, HUMAN_MATCH, FIRST + SEARCH)[FIRST:]
    runs = {(c, args.who): record(args.who, c, block[:SHOWN], args.threads) for c in CONDITIONS}
    search = record(args.who, "2026", block, args.threads)
    bad = np.flatnonzero(went_wrong(search.pop("records")))
    wrong = bad[:SHOWN]
    print(f"{len(bad)} of {SEARCH} trips went wrong; showing seeds {block[wrong].tolist()}")
    runs["2026_failed", args.who] = record(args.who, "2026", block[wrong], args.threads)
    for r in runs.values():
        r.pop("records", None)
    picks = lambda c, k: [(c, args.who, i) for i in range(k)]  # noqa: E731
    chapters = [
        ("Version 5 with the safety filter among human-like robots",
         "The first episodes of a seed block, in seed order and not chosen by result.",
         picks("2026", SHOWN)),
        ("Targets in and past the trenches",
         "The first such episodes of the block, in seed order.", picks("2026_trench", SHOWN)),
        ("Trips that went wrong",
         f"In seed order, among the first {SEARCH} of the block: no arrival, a crash, a likely "
         "foul, a hard partner hit or a trench-leg touch.", picks("2026_failed", len(wrong))),
    ]  # fmt: skip
    film(args.out / "v5_2026.mp4", runs, chapters, named=False)


if __name__ == "__main__":
    main()
