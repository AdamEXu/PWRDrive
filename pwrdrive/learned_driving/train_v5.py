"""Train version 4's driver further into version 5, for the 2026 field with the trenches open and
the bumps closed to our robot.

    P=pwrdrive.learned_driving.train_v5
    nice -n 15 caffeinate -i uv run python -m $P train --run main --minutes 240 --threads 6
    uv run python -m $P pick --run main --to runs/learned_driving/v5/driver.npz

Version 4 learned the 2026 field with every bump crossable and no lanes; our robot cannot cross a
bump, and its routes now run through the trenches. Version 5 also sees how far its bumper can
slide before it meets a closed bump, and where the nearest trench lane is and how square it
stands to it (`arena_kernel.write_lane`); its network starts as version 4's with those inputs
ignored. Worlds: the 2026 field as built and jittered (the bumps and trench openings moving with
their structures), 2025, and 2022-2024 so that nothing is forgotten, among human-like robots and
version 2's line-ups, a share handed over under way, and on 2026 a share of targets in and past
the trenches (`ArenaConfig.trench_targets`). Rewards are in time: route seconds removed at the
robot's own top speed less a cost per second, an arrival, and costs for touching structures,
likely fouls, running into teammates and turning away from a command it could still follow.
Contact with opponents is free.

A run resumes where it stopped and keeps a copy of its last state on the laptop. It waits while
the machine is under heavy thermal pressure, swapping, short of disk, or the T9 is gone.
"""

from __future__ import annotations

import argparse
import shutil
from dataclasses import replace
from functools import partial
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import arena_policy as ap
from .arena_config import HUMAN_MATCH, ArenaConfig, Lineup
from .arena_eval import run_worlds
from .arena_train import Frozen, Learner, critic_features, read_state, widen_to_casts
from .config import TICK, Outcome, seeds_for
from .env import DEFAULT_THREADS
from .field import REPO_ROOT
from .human_config import game
from .human_population import VALIDATION, humans, population
from .human_train import DEFENDERS, REST
from .human_train import pick as pick_v3
from .shield_eval import make
from .train import SELECTION_OFFSET, STD_FLOOR
from .train_2026 import LAPTOP as V4_LAPTOP
from .train_2026 import V4, V4_REWARD, Trainer2026

V5 = REPO_ROOT / "runs" / "learned_driving" / "v5"
LAPTOP = V4_LAPTOP.with_name("pwrdrive-v5")
NEW_INPUTS = ap.EGO_SIZE - ap.V4_EGO_SIZE
PARTS = (
    ("2026", 0.2),
    ("2026~", 0.14),
    ("2026~", 0.14),
    ("2026~", 0.14),
    ("2025", 0.18),
    ("2022", 0.06),
    ("2023", 0.07),
    ("2024", 0.07),
)
TRENCH_TARGETS = 0.3
PARTNER_HARD_MPS = 1.0
# Per decision of 0.08 s: the time cost is 1/s against 4 per route second at top speed. A crash
# still costs more than running out the clock (15 s, then the timeout). A touch of a structure was
# -1.5 for the first 32 minutes of the main run, which kept touching on 57% of 2026 trips; the
# costs of what the filter would step in for began at 70 minutes, when the filter added 0.66 s
# to the median trip, at -1.5 per metre of a command's full speed; by 90 minutes that had made it
# slow (2026 arrivals 81%, time ratio 2.1), and from then on it is -0.4 per metre of the speed
# the command can reach.
V5_REWARD = replace(
    V4_REWARD,
    progress=0.0,
    progress_s=4.0,
    time=-0.08,
    crash=-30.0,
    scrape=-0.1,
    touch=-4.0,
    protected=-4.0,
    team_hit=2.0,
    partner_hard=-4.0,
    margin=-0.4,
    square=-0.5,
)
VALIDATION_GAMES = ("2026", "2025", "2024")
# Time over the straight route at top speed plus this, a stand-in for speeding up and stopping.
RAMP_S = 0.8


def mixed(game_name: str, **kw) -> ArenaConfig:
    g = game(game_name)
    return ArenaConfig(
        field_path=g.field_path, human_game=game_name, human_defended=0.5, human_parked=0.1, **kw
    )


def trip_stats(e: np.ndarray) -> dict[str, float]:
    """Per trip of the primary: arrivals of reachable targets, crashes as the evaluation counts
    them (a structure, a likely foul, or a teammate run into faster than PARTNER_HARD_MPS),
    structure touches it was not pushed into, and time over a quick bound."""
    out = e["outcome"]
    reach = e["path0"][:, 0] < 1e8
    arrived = out == Outcome.ARRIVED
    crashed = (
        (out == Outcome.HIT_STRUCTURE)
        | (e["fouls"][:, 0] > 0)
        | (e["protected"][:, 0] > 0)
        | (e["partner_own"][:, 0] > PARTNER_HARD_MPS)
    )
    bound = e["path0"][:, 0] / e["max_speed"][:, 0] + RAMP_S
    ratio = e["tick"] * TICK / bound
    done = arrived & reach
    return {
        "episodes": len(e),
        "arrived": float(done.sum() / max(reach.sum(), 1)),
        "crashed": float(crashed.mean()),
        "structure": float((out == Outcome.HIT_STRUCTURE).mean()),
        "timed_out": float((out == Outcome.TIMED_OUT).mean()),
        "touched": float((e["touches"][:, 0] > 0).mean()),
        "ratio": float(np.median(ratio[done])) if done.any() else 3.0,
    }


def validation_scores(
    driver: Path, episodes: int, threads: int, *, skip: int = SELECTION_OFFSET
) -> dict[str, dict[str, float]]:
    me = partial(lambda f, _: Frozen.load(f), driver)
    foes = [partial(lambda f, _: Frozen.load(f), d) for d in DEFENDERS]

    def seeds(lineup, at):
        return seeds_for("validation", lineup, skip + at + episodes)[skip + at :]

    def play(name, lineup, config, at=0, **kw):
        e = run_worlds(me, lineup, seeds(lineup, at), config=config, threads=threads, **kw)
        return trip_stats(e)

    out = {}
    plain = run_worlds(me, HUMAN_MATCH, seeds(HUMAN_MATCH, 0), config=mixed("2026"),
                       threads=threads)  # fmt: skip
    guarded = run_worlds(make(f"{driver}+shield", None, "2026"), HUMAN_MATCH,
                         seeds(HUMAN_MATCH, 0), config=mixed("2026"), threads=threads)  # fmt: skip
    out["2026_human"] = trip_stats(plain)
    out["2026_layer"] = trip_stats(guarded) | layer_cost(plain, guarded)
    for k, g in enumerate(VALIDATION_GAMES):
        if k:
            out[f"{g}_human"] = play(g, HUMAN_MATCH, mixed(g), at=k * episodes)
        varied = humans(g, population(game(g).habits, VALIDATION, k, fast=k % 2 == 1))
        out[f"{g}_varied"] = play(g, HUMAN_MATCH, mixed(g), at=(k + 3) * episodes, humans=varied)
    out["2026_trench"] = play("2026", HUMAN_MATCH, mixed("2026", trench_targets=1.0),
                              at=6 * episodes)  # fmt: skip
    out["2026_moving"] = play("2026", HUMAN_MATCH, mixed("2026", moving_start=1.0), at=7 * episodes)
    out["2025_moving"] = play("2025", HUMAN_MATCH, mixed("2025", moving_start=1.0), at=7 * episodes)
    out["2025_defended"] = play("2025", Lineup.DEFENDED, None)
    out["2025_mixed"] = play("2025", Lineup.MIXED, None)
    out["2025_duel"] = play("2025", Lineup.DUEL, None, defenders=foes[:1])
    out["2026_defended"] = play("2026", Lineup.DEFENDED, mixed("2026"))
    return out


def layer_cost(plain: np.ndarray, guarded: np.ndarray) -> dict[str, float]:
    """The filter's median added seconds on trips both arrived, and the timeouts it adds net of
    those it removes, as a share of trips."""
    a = plain["outcome"] == Outcome.ARRIVED
    b = guarded["outcome"] == Outcome.ARRIVED
    both = a & b
    added = (guarded["tick"][both] - plain["tick"][both]) * TICK
    out_a, out_b = plain["outcome"] == Outcome.TIMED_OUT, guarded["outcome"] == Outcome.TIMED_OUT
    return {
        "layer_s": float(np.median(added)) if both.any() else 1.0,
        "layer_timeouts": float(((out_b & ~out_a).sum() - (out_a & ~out_b).sum()) / len(plain)),
    }


def score(stats: dict[str, dict[str, float]]) -> float:
    """Arrivals of reachable targets less twice the crashes, half the structure touches and a
    tenth of the time ratio, and behind the filter half its median added seconds and twice its
    net added timeouts; the 2026 conditions weigh as much as the rest together."""
    worth = {
        k: s["arrived"]
        - 2.0 * s["crashed"]
        - 0.5 * s["touched"]
        - 0.1 * s["ratio"]
        - 0.5 * max(s.get("layer_s", 0.0), 0.0)
        - 2.0 * max(s.get("layer_timeouts", 0.0), 0.0)
        for k, s in stats.items()
    }
    groups = [[v for k, v in worth.items() if k.startswith("2026") == h] for h in (True, False)]
    return float(np.mean([np.mean(g) for g in groups]))


def calibrate_new(learner: Learner, obs: np.ndarray, priv: np.ndarray) -> None:
    ego = np.array(critic_features(mx.array(obs), mx.array(priv))[0])
    mean, std = np.array(learner.norm[0]), np.array(learner.norm[1])
    new = slice(ap.V4_EGO_SIZE, ap.EGO_SIZE)
    mean[new] = ego.mean(0)[new]
    std[new] = np.sqrt(ego.var(0)[new] + STD_FLOOR**2)
    learner.norm = (mx.array(mean), mx.array(std))


class TrainerV5(Trainer2026):
    parts = PARTS

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.dir = args.out / args.run
        self.dir.mkdir(parents=True, exist_ok=True)
        last, spare = self.dir / "last.npz", LAPTOP / args.run / "last.npz"
        if not last.exists() and spare.exists():
            shutil.copy(spare, last)
        fresh = not last.exists()
        if fresh:
            self.meta = {
                "iteration": 0, "steps": 0, "seconds": 0.0, "pool": {"driver": []},
                "best": {"driver": None},
            }  # fmt: skip
            learner = widen_to_casts(args.init, args.driver, args.lr, args.start_std,
                                     at=ap.V4_EGO_SIZE, count=NEW_INPUTS)  # fmt: skip
            self.learners = {"driver": learner}
        else:
            tree, self.meta = read_state(last)
            self.learners = {
                "driver": Learner.restore(tree["driver"], **self.meta["optimizer"]["driver"])
            }
        self.start_env()
        if fresh:
            mine = (self.env.brain >= 0) & (self.env.role == 0)
            calibrate_new(self.learners["driver"], self.env._obs[mine], self.env.privileged()[mine])
        self.draw_pool()

    def config(self) -> ArenaConfig:
        a = self.args
        return ArenaConfig(
            reward=V5_REWARD, human_share=a.human_share, human_defended=0.5, human_parked=0.1,
            lineup_weights=REST, moving_start=a.moving, trench_targets=a.trench_targets,
            partner_hard_mps=PARTNER_HARD_MPS,
        )  # fmt: skip

    def validate(self) -> dict:
        path = self.snapshot()["driver"]
        stats = validation_scores(path, self.args.eval_episodes, self.args.threads)
        result = {"file": path.name, "score": score(stats), "stats": stats}
        best = self.meta["best"]["driver"]
        if best is None or result["score"] > best["score"]:
            self.meta["best"]["driver"] = {"score": result["score"], "file": path.name}
        return result

    def save(self) -> None:
        super(Trainer2026, self).save()
        spare = LAPTOP / self.args.run / "last.npz"
        spare.parent.mkdir(parents=True, exist_ok=True)
        tmp = spare.with_suffix(".tmp")
        shutil.copy(self.dir / "last.npz", tmp)
        tmp.replace(spare)

    def show(self, recent: list[dict], result: dict) -> None:
        line = f"{self.meta['seconds'] / 60:6.1f} min {self.meta['steps'] / 1e6:6.1f}M"
        if recent:
            last = recent[-1]["driver"]
            line += f" it {np.mean([r['iter_s'] for r in recent]):.2f}s kl {last['kl']:.4f}"
            line += f" lr {last['lr']:.1e} ev {last['explained']:.2f} std {last['std']:.2f}"
            mix = [r["mix"] for r in recent if r.get("mix")]
            if mix:
                line += f" train crash {np.mean([m['crashed'] for m in mix]):.3f}"
        print(f"{line} score {result['score']:.4f}")
        for name in ("arrived", "crashed", "touched", "ratio"):
            cells = " ".join(f"{k} {s[name]:.3f}" for k, s in result["stats"].items())
            print(f"   {name:9s}{cells}", flush=True)
        layer = result["stats"]["2026_layer"]
        print(
            f"   layer adds {layer['layer_s']:.2f} s median, "
            f"{100 * layer['layer_timeouts']:+.1f}% timeouts",
            flush=True,
        )


def pick(args: argparse.Namespace) -> None:
    """`human_train.pick` among the checkpoints validated behind the filter too."""
    import pwrdrive.learned_driving.human_train as ht

    ht.validation_scores, ht.score = validation_scores, score
    pick_v3(args, keep=lambda r: "2026_layer" in r["stats"])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    t, c = sub.add_parser("train"), sub.add_parser("pick")
    for q in (t, c):
        q.add_argument("--run", default="main", help="folder name; an existing run resumes")
        q.add_argument("--out", type=Path, default=V5 / "train")
        q.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    c.add_argument("--to", type=Path, required=True)
    c.add_argument("--candidates", type=int, default=5)
    c.add_argument("--episodes", type=int, default=1000, help="per condition")
    t.add_argument("--driver", type=Path, default=V4 / "driver.npz", help="policy to start from")
    t.add_argument("--init", type=Path, default=V4 / "train" / "main" / "last.npz",
                   help="trainer state whose critic and input scales to take")  # fmt: skip
    t.add_argument("--minutes", type=float, default=240.0, help="of training, in all")
    t.add_argument("--free-disk-gb", type=float, default=8.0, help="laptop disk to keep free")
    t.add_argument("--unguarded", action="store_true", help="never wait for the machine")
    t.add_argument("--seed", type=int, default=5)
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
    t.add_argument("--moving", type=float, default=0.4, help="share of worlds handed over moving")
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
        TrainerV5(args).run()


if __name__ == "__main__":
    main()
