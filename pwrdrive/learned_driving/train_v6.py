"""Train version 5's driver further into version 6: through trench lanes other robots hold, faster,
and to a stop at the target.

    P=pwrdrive.learned_driving.train_v6
    nice -n 15 caffeinate -i uv run python -m $P train --run main --minutes 240 --threads 6
    uv run python -m $P pick --run main --to runs/learned_driving/v6/driver.npz

Behind the light filter version 5 missed 3.8% of reachable 2026 targets, two thirds of them with
a robot standing in the trench lane on its route, often turning back and forth at its mouth, and
on the trips it made it lost most of its time slowing near the target and near robots. Version 6
also sees the first passage on its route, who holds it and for how long they are likely to, and
the route with that wait priced in, which goes round by the other trench when that is quicker
(`arena_kernel.write_route`); its network starts as version 5's with those inputs ignored. Its
progress is paid along that priced route, and falling back along it past half a metre costs
once per metre. On 2026 a robot stands in or at the mouth of the passage on the route in about a
quarter of the worlds, for a few seconds or for good; a share of trips begin under way 0.5-2 m
from the target; more matches have a defender on it. Time costs 1.5/s, a crash 40, and an arrival
pays 10 plus 10 times the share of the time limit left. The costs for what the safety filter
would step in for are priced at the light filter's margins (`shield.LIGHT`).

Training and validation use the physics measured against MuJoCo and the estimated pose
(`NEW_PHYSICS`, `docs/sim2d_from_mujoco.md`), so their numbers do not compare with version 5's log.

It resumes, keeps its laptop copy and waits for the machine as `train_2026` describes.
"""

from __future__ import annotations

if __name__ == "__main__":
    from . import gpu_lock

    gpu_lock.require()

import argparse
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from . import arena_policy as ap
from . import mirror
from .arena_config import HUMAN_MATCH, ArenaConfig, ArenaRandomization, Lineup
from .arena_eval import run_worlds
from .arena_train import (
    Frozen,
)
from .config import seeds_for
from .env import DEFAULT_THREADS
from .field import REPO_ROOT
from .human_config import game
from .human_population import VALIDATION, humans, population
from .human_train import DEFENDERS, REST
from .human_train import pick as pick_v3
from .shield import LIGHT
from .shield_eval import make
from .train import SELECTION_OFFSET
from .train_2026 import resume_option
from .train_v5 import LAPTOP as V5_LAPTOP
from .train_v5 import (
    PARTNER_HARD_MPS,
    PARTS,
    TRENCH_TARGETS,
    V5,
    V5_REWARD,
    TrainerV5,
    layer_cost,
    trip_stats,
)

V6 = REPO_ROOT / "runs" / "learned_driving" / "v6"
LAPTOP = V5_LAPTOP.with_name("pwrdrive-v6")
NEW_PHYSICS = {
    "physics": "mujoco",
    "pose_error": True,
    # MuJoCo's contacts have no friction: a third of the worlds have none either.
    "randomization": ArenaRandomization(bumper_friction=(-0.3, 0.6)),
}
LANE_LOITER = 0.35  # of worlds whose route runs through a passage: about a quarter of 2026's
NEAR_START = 0.12
DEFENDED = 0.7
# Per decision of 0.08 s. Waiting out the clock (15 s at 1.5/s, then the timeout's 8) still costs
# less than a crash.
V6_REWARD = replace(
    V5_REWARD, time=-0.12, crash=-40.0, arrive_left=10.0, reverse=-1.0, reverse_dead=0.5
)
VALIDATION_GAMES = ("2026", "2025", "2024")


def mixed(game_name: str, **kw) -> ArenaConfig:
    g = game(game_name)
    return ArenaConfig(
        field_path=g.field_path, human_game=game_name, human_defended=0.5, human_parked=0.1,
        **NEW_PHYSICS, **kw
    )


def validation_scores(
    driver: Path, episodes: int, threads: int, *, skip: int = SELECTION_OFFSET,
    defenders: tuple[Path, ...] = DEFENDERS,
) -> dict[str, dict[str, float]]:  # fmt: skip
    """`train_v5.validation_scores` with the light filter, and 2026 with every passage on the
    route held."""
    me = partial(lambda f, _: Frozen.load(f), driver)
    foes = [partial(lambda f, _: Frozen.load(f), d) for d in defenders]
    guard = make(f"{driver}+shield", LIGHT, "2026")

    def seeds(lineup, at):
        return seeds_for("validation", lineup, skip + at + episodes)[skip + at :]

    def play(name, lineup, config, at=0, **kw):
        e = run_worlds(me, lineup, seeds(lineup, at), config=config, threads=threads, **kw)
        return trip_stats(e)

    out = {}
    plain = run_worlds(me, HUMAN_MATCH, seeds(HUMAN_MATCH, 0), config=mixed("2026"),
                       threads=threads)  # fmt: skip
    guarded = run_worlds(guard, HUMAN_MATCH, seeds(HUMAN_MATCH, 0), config=mixed("2026"),
                         threads=threads)  # fmt: skip
    out["2026_human"] = trip_stats(plain)
    out["2026_layer"] = trip_stats(guarded) | layer_cost(plain, guarded)
    held = run_worlds(guard, HUMAN_MATCH, seeds(HUMAN_MATCH, 8 * episodes),
                      config=mixed("2026", lane_loiter=1.0), threads=threads)  # fmt: skip
    out["2026_held"] = trip_stats(held)
    for k, g in enumerate(VALIDATION_GAMES):
        if k:
            out[f"{g}_human"] = play(g, HUMAN_MATCH, mixed(g), at=k * episodes)
        varied = humans(g, population(game(g).habits, VALIDATION, k, fast=k % 2 == 1))
        out[f"{g}_varied"] = play(g, HUMAN_MATCH, mixed(g), at=(k + 3) * episodes, humans=varied)
    out["2026_trench"] = play("2026", HUMAN_MATCH, mixed("2026", trench_targets=1.0),
                              at=6 * episodes)  # fmt: skip
    out["2026_moving"] = play("2026", HUMAN_MATCH, mixed("2026", moving_start=1.0), at=7 * episodes)
    out["2025_moving"] = play("2025", HUMAN_MATCH, mixed("2025", moving_start=1.0), at=7 * episodes)
    out["2025_defended"] = play("2025", Lineup.DEFENDED, ArenaConfig(**NEW_PHYSICS))
    out["2025_mixed"] = play("2025", Lineup.MIXED, ArenaConfig(**NEW_PHYSICS))
    out["2025_duel"] = play("2025", Lineup.DUEL, ArenaConfig(**NEW_PHYSICS), defenders=foes[:1])
    out["2026_defended"] = play("2026", Lineup.DEFENDED, mixed("2026"))
    return out


def score(stats: dict[str, dict[str, float]]) -> float:
    """`train_v5.score` with a fifth of the time ratio instead of a tenth."""
    worth = {
        k: s["arrived"]
        - 2.0 * s["crashed"]
        - 0.5 * s["touched"]
        - 0.2 * s["ratio"]
        - 0.5 * max(s.get("layer_s", 0.0), 0.0)
        - 2.0 * max(s.get("layer_timeouts", 0.0), 0.0)
        for k, s in stats.items()
    }
    groups = [[v for k, v in worth.items() if k.startswith("2026") == h] for h in (True, False)]
    return float(np.mean([np.mean(g) for g in groups]))


class TrainerV6(TrainerV5):
    version = "v6"
    parts = PARTS
    laptop = LAPTOP
    known_inputs = ap.V5_EGO_SIZE

    def config(self) -> ArenaConfig:
        a = self.args
        return ArenaConfig(
            reward=V6_REWARD, human_share=a.human_share, human_defended=a.defended,
            human_parked=0.1, lineup_weights=REST, moving_start=a.moving,
            trench_targets=a.trench_targets, partner_hard_mps=PARTNER_HARD_MPS,
            lane_loiter=a.lane_loiter, near_start=a.near_start, lane_price=True, **NEW_PHYSICS,
        )  # fmt: skip

    def validate(self) -> dict:
        path = self.snapshot()["driver"]
        stats = validation_scores(
            path, self.args.eval_episodes, self.args.threads, defenders=self.defenders
        )
        result = {"file": path.name, "score": score(stats), "stats": stats}
        best = self.meta["best"]["driver"]
        if best is None or result["score"] > best["score"]:
            self.meta["best"]["driver"] = {"score": result["score"], "file": path.name}
        return result


def pick(args: argparse.Namespace) -> None:
    """`human_train.pick` among the checkpoints validated behind the light filter."""
    import pwrdrive.learned_driving.human_train as ht

    ht.validation_scores, ht.score = validation_scores, score
    pick_v3(args, keep=lambda r: "2026_held" in r["stats"])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    t, c = (sub.add_parser(name, allow_abbrev=False) for name in ("train", "pick"))
    for q in (t, c):
        q.add_argument("--run", type=mirror.run_name, default="main", help="folder name")
        q.add_argument("--out", type=Path, default=V6 / "train")
        q.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    c.add_argument("--to", type=Path, required=True)
    c.add_argument("--candidates", type=int, default=5)
    c.add_argument("--episodes", type=int, default=1000, help="per condition")
    resume_option(t)
    t.add_argument("--driver", type=Path, default=V5 / "driver.npz", help="policy to start from")
    t.add_argument("--init", type=Path, default=V5 / "train" / "main" / "last.npz",
                   help="trainer state whose critic and input scales to take")  # fmt: skip
    t.add_argument("--minutes", type=float, default=240.0, help="of training, in all")
    t.add_argument("--free-disk-gb", type=float, default=8.0, help="laptop disk to keep free")
    t.add_argument("--unguarded", action="store_true", help="never wait for the machine")
    t.add_argument("--seed", type=int, default=6)
    t.add_argument("--worlds", type=int, default=2560)
    t.add_argument("--horizon", type=int, default=32)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--batch", type=int, default=16384)
    t.add_argument("--gamma", type=float, default=0.995)
    t.add_argument("--lam", type=float, default=0.95)
    t.add_argument("--lr", type=float, default=5e-5)
    t.add_argument("--lr-max", type=float, default=1e-3)
    t.add_argument("--start-std", type=float, default=0.12)
    t.add_argument("--human-share", type=float, default=0.8, help="of the worlds")
    t.add_argument("--defended", type=float, default=DEFENDED,
                   help="share of human-like matches with a defender on the primary")  # fmt: skip
    t.add_argument("--moving", type=float, default=0.4, help="share of worlds handed over moving")
    t.add_argument("--near-start", type=float, default=NEAR_START,
                   help="share of worlds handed over moving 0.5-2 m from the target")  # fmt: skip
    t.add_argument("--lane-loiter", type=float, default=LANE_LOITER,
                   help="share of worlds through a passage that a robot then holds")  # fmt: skip
    t.add_argument("--trench-targets", type=float, default=TRENCH_TARGETS,
                   help="share of 2026 targets in and past the trenches")  # fmt: skip
    t.add_argument("--rejitter", type=int, default=25, help="iterations between new 2026 fields")
    t.add_argument("--critic-warmup", type=int, default=60, help="iterations before it changes")
    t.add_argument("--pool-every", type=int, default=20)
    t.add_argument("--eval-minutes", type=float, default=10.0)
    t.add_argument("--eval-episodes", type=int, default=300, help="per condition")
    a = p.parse_args(argv)
    if a.command == "train":
        if a.batch > 16384:
            p.error("batches above 16384 have locked up the GPU")
        a.batch, a.freeze = {"driver": a.batch}, None
    return a


def main() -> None:
    args = parse_args()
    if args.command == "pick":
        pick(args)
    else:
        TrainerV6(args).run()


if __name__ == "__main__":
    main()
