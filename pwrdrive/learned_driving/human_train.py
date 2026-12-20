"""Train version 2's driver further, mostly among human-like robots.

    P=pwrdrive.learned_driving.human_train
    nice -n 15 caffeinate -i uv run python -m $P train --run humans --minutes 175
    nice -n 15 caffeinate -i uv run python -m $P train --run control --human-share 0 --minutes 175
    uv run python -m $P pick --run humans --to runs/learned_driving/v3/driver.npz

Only a driver learns. Its opponents and teammates are the robots of `human_kernel`, with a new
`population` every iteration, and in the rest of the worlds version 2's line-ups with its scripted
and frozen learned defenders. On top of version 2's rewards it pays for running into robots, most
for ones that stand still and for teammates, and nothing for being run into. The control run
differs from it in one thing: it meets no human-like robots.

A run resumes where it stopped. It waits while the machine is short of memory or disk, runs on
battery, is hot, or renders with Blender; that time does not count.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_map

from .arena import ArenaEnv
from .arena_config import HUMAN_MATCH, ArenaConfig, ArenaReward, Lineup
from .arena_eval import run_worlds, summarize
from .arena_policy import CHECKPOINTS as V2
from .arena_train import SWAP_LIMIT_MB, Frozen, Learner, Trainer, read_state, swap_used_mb
from .config import seeds_for
from .env import DEFAULT_THREADS
from .field import REPO_ROOT
from .human_config import game
from .human_population import TRAIN, VALIDATION, humans, population
from .train import SELECTION_OFFSET

V3 = REPO_ROOT / "runs" / "learned_driving" / "v3"
GAME = "2025"
DEFENDERS = (V2 / "defender.npz", V2 / "defender_lawful.npz")
THERMAL = "com.apple.system.thermalpressurelevel"
# Iterations take turns: the fitted robots themselves, a population, a fast one, a population.
TURNS = ("fitted", "varied", "fast", "varied")
VALIDATION_POPULATIONS = 4  # every other one fast
SCRIPTED = tuple(Lineup)[: Lineup.DEFENDED + 1]
# With human-like robots the rest of the worlds leans toward what they cannot teach.
REST = (0.05, 0.09, 0.03, 0.06, 0.05, 0.16, 0.22, 0.20, 0.14, 0.0)
V2_LINEUPS = (0.05, 0.11, 0.05, 0.06, 0.04, 0.11, 0.20, 0.22, 0.16, 0.0)
# With version 2's timeout of -2 and bumps at -3, the first try stopped bumping but began to run
# out of time in mixed traffic.
REWARD = ArenaReward(
    timeout=-8.0,
    hit=0.8,
    proximity=-0.05,
    foul=-18.0,
    victim_share=0.0,
    bump_still=-3.0,
    bump_team=-2.5,
    bump_opponent=-1.0,
    rub=-1.0,
    protected=-2.0,
)
# (share of the run, KL target, least std, entropy bonus)
PHASES = ((0.55, 0.006, 0.10, 0.001), (1.0, 0.004, 0.06, 0.0005))


def troubles(free_disk_gb: float) -> list[str]:
    def out(*command: str) -> str:
        return subprocess.run(command, capture_output=True, text=True).stdout

    found = []
    if (used := swap_used_mb()) > SWAP_LIMIT_MB:
        found.append(f"{used:.0f} MB of swap in use")
    if (free := shutil.disk_usage(V2).free / 1e9) < free_disk_gb:
        found.append(f"{free:.1f} GB of disk left")
    if "AC Power" not in out("pmset", "-g", "batt"):
        found.append("on battery")
    if out("notifyutil", "-g", THERMAL).split()[-1:] not in ([], ["0"]):
        found.append("hot")
    if out("pgrep", "-x", "Blender"):
        found.append("Blender is running")
    return found


def validation_scores(
    driver: Path, episodes: int, threads: int, *, skip: int = SELECTION_OFFSET
) -> dict[str, dict[str, float]]:
    """Statistics per condition on validation seeds after the first `skip` of every block."""
    me = partial(lambda f, _: Frozen.load(f), driver)
    friend = partial(lambda f, _: Frozen.load(f), V2 / "driver.npz")
    foes = [partial(lambda f, _: Frozen.load(f), d) for d in DEFENDERS]

    def play(lineup, count=episodes, at=0, **kw):
        first = skip + at
        seeds = seeds_for("validation", lineup, first + count)[first:]
        return run_worlds(me, lineup, seeds, threads=threads, **kw)

    habits = game(GAME).habits
    mixed = ArenaConfig(human_game=GAME, human_defended=0.5, human_parked=0.1)
    out = {"human_fitted": play(HUMAN_MATCH, config=mixed)}
    per = episodes // 2
    out["human_varied"] = np.concatenate(
        [
            play(
                HUMAN_MATCH,
                per,
                episodes + k * per,
                config=mixed,
                humans=humans(
                    GAME, population(habits, VALIDATION, k, fast=k % 2 == 1), fast=k % 2 == 1
                ),
            )
            for k in range(VALIDATION_POPULATIONS)
        ]
    )
    out |= {k.name.lower(): play(k) for k in SCRIPTED}
    out["duel_strong"] = play(Lineup.DUEL, defenders=foes[:1])
    out["duel_lawful"] = play(Lineup.DUEL, defenders=foes[1:])
    out["match"] = play(Lineup.MATCH, opponents=[friend], defenders=foes)
    return {k: summarize(e) for k, e in out.items()}


def score(stats: dict[str, dict[str, float]]) -> float:
    """What checkpoints are chosen by: arrivals less half of the needless contacts, human-like
    worlds and version 2's line-ups weighing the same."""
    worth = {k: s["arrived"] - 0.5 * s["needless"] for k, s in stats.items()}
    groups = [[v for k, v in worth.items() if k.startswith("human") == h] for h in (True, False)]
    return float(np.mean([np.mean(g) for g in groups]))


class HumanTrainer(Trainer):
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.dir = args.out / args.run
        self.dir.mkdir(parents=True, exist_ok=True)
        last = self.dir / "last.npz"
        if last.exists():
            tree, self.meta = read_state(last)
            self.learners = {
                "driver": Learner.restore(tree["driver"], **self.meta["optimizer"]["driver"])
            }
        else:
            self.meta = {
                "iteration": 0, "steps": 0, "seconds": 0.0, "pool": {"driver": []},
                "best": {"driver": None},
            }  # fmt: skip
            self.learners = {"driver": self.start_from_v2()}
        self.habits = game(GAME).habits
        self.start_env()
        self.draw_pool()

    def start_from_v2(self) -> Learner:
        tree, _ = read_state(self.args.init)
        learner = Learner.restore(tree["driver"], self.args.lr, 0)
        with np.load(self.args.driver) as f:
            learner.params["pi"] = {k: mx.array(f[f"pi/{k}"]) for k in learner.params["pi"]}
        learner.m = tree_map(mx.zeros_like, learner.params)
        learner.v = tree_map(mx.zeros_like, learner.params)
        return learner

    def start_env(self) -> None:
        a = self.args
        cfg = ArenaConfig(
            reward=REWARD,
            human_game=GAME,
            human_share=a.human_share,
            human_defended=0.5,
            human_parked=0.1,
            lineup_weights=REST if a.human_share > 0 else V2_LINEUPS,
        )
        self.env = ArenaEnv(a.worlds, cfg, threads=a.threads)
        self.env.set_brains(driver=(0.5, 0.25, 0.25), defender=(0.0, 0.5, 0.5))
        self.new_population()
        self.env.reset(a.seed * 1_000_003 + self.meta["iteration"] + 500_009)

    def new_population(self) -> None:
        k = self.meta["iteration"]
        turn = TURNS[k % len(TURNS)]
        fast, habits = turn == "fast", self.habits
        if turn != "fitted":
            habits = population(self.habits, TRAIN, k, fast=fast)
        self.env.set_humans(humans(GAME, habits, fast=fast))

    def draw_pool(self) -> None:
        """Teammates with a brain are version 2 or a recent state of the learner."""
        names = self.meta["pool"]["driver"]
        mate = self.dir / "snapshots" / names[-1] if names else self.args.driver
        self.pool = {
            "driver": [Frozen.load(self.args.driver), Frozen.load(mate)],
            "defender": [Frozen.load(d) for d in DEFENDERS],
        }

    def rollout(self):
        self.new_population()
        out = super().rollout()
        self.played = np.concatenate(out[2])
        return out

    def iterate(self) -> dict:
        a = self.args
        done = self.meta["seconds"] / (60 * a.minutes) if a.minutes else 1.0
        _, a.kl, a.min_std, a.entropy = next((p for p in PHASES if done < p[0]), PHASES[-1])
        record = super().iterate()
        groups = {"human": self.played["lineup"] == HUMAN_MATCH}
        groups["rest"] = ~groups["human"]
        keys = ("episodes", "arrived", "timed_out", "needless", "bumped_still", "idle_s")
        for name, mine in groups.items():
            if mine.any():
                stats = summarize(self.played[mine])
                record[name] = {k: stats[k] for k in keys}
        return record

    def validate(self) -> dict:
        path = self.snapshot()["driver"]
        stats = validation_scores(path, self.args.eval_episodes, self.args.threads)
        result = {"file": path.name, "score": score(stats), "stats": stats}
        best = self.meta["best"]["driver"]
        if best is None or result["score"] > best["score"]:
            self.meta["best"]["driver"] = {"score": result["score"], "file": path.name}
        return result

    def wait_for_machine(self) -> None:
        while found := troubles(self.args.free_disk_gb):
            print(f"{time.strftime('%T')} paused: {', '.join(found)}", flush=True)
            self.save()
            time.sleep(20)

    def run(self) -> None:
        a = self.args
        self.log({"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}})
        since_eval, since_save, recent = np.inf, 0.0, []
        checked = -np.inf
        while True:
            if not a.unguarded and time.perf_counter() - checked > 20:
                self.wait_for_machine()
                checked = time.perf_counter()
            mark = time.perf_counter()
            finished = self.meta["seconds"] >= 60 * a.minutes
            if not finished:
                record = self.iterate()
                record["iter_s"] = time.perf_counter() - mark
                self.meta["seconds"] += record["iter_s"]
                since_eval += record["iter_s"]
                since_save += record["iter_s"]
                self.log(record)
                recent.append(record)
                if self.meta["iteration"] % a.pool_every == 0:
                    self.draw_pool()
            if since_eval >= 60 * a.eval_minutes or finished:
                result = self.validate()
                self.log({"validation": result})
                self.show(recent, result)
                since_eval, recent = 0.0, []
            if since_save >= 60 or finished:
                self.save()
                since_save = 0.0
            if finished:
                break

    def show(self, recent: list[dict], result: dict) -> None:
        line = f"{self.meta['seconds'] / 60:6.1f} min {self.meta['steps'] / 1e6:6.1f}M"
        if recent:
            last = recent[-1]["driver"]
            line += f" it {np.mean([r['iter_s'] for r in recent]):.2f}s kl {last['kl']:.4f}"
            line += f" lr {last['lr']:.1e} ev {last['explained']:.2f} std {last['std']:.2f}"
        print(f"{line} score {result['score']:.4f}")
        for name in ("arrived", "needless", "bumped_still", "idle_s"):
            cells = " ".join(f"{k} {s[name]:.3f}" for k, s in result["stats"].items())
            print(f"   {name:13s}{cells}", flush=True)


def pick(args: argparse.Namespace) -> None:
    """Validate the best few checkpoints again on many more, other validation seeds."""
    folder = args.out / args.run
    with (folder / "log.jsonl").open() as fh:
        runs = [r["validation"] for r in map(json.loads, fh) if "validation" in r]
    best = {r["file"]: r["score"] for r in runs}
    table = {}
    for name in sorted(best, key=best.get, reverse=True)[: args.candidates]:
        stats = validation_scores(
            folder / "snapshots" / name, args.episodes, args.threads, skip=2 * SELECTION_OFFSET
        )
        table[name] = {"score": score(stats), "first_score": best[name], "stats": stats}
        print(f"{name} {best[name]:.4f} -> {table[name]['score']:.4f}", flush=True)
    chosen = max(table, key=lambda k: table[k]["score"])
    args.to.parent.mkdir(parents=True, exist_ok=True)
    if args.to.exists():
        raise SystemExit(f"{args.to} exists already")
    shutil.copy(folder / "snapshots" / chosen, args.to)
    report = {"chosen": chosen, "candidates": table}
    args.to.with_suffix(".pick.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"{chosen} -> {args.to}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    t, c = sub.add_parser("train"), sub.add_parser("pick")
    for q in (t, c):
        q.add_argument("--run", default="humans", help="folder name; an existing run resumes")
        q.add_argument("--out", type=Path, default=V3 / "train")
        q.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    c.add_argument("--to", type=Path, required=True)
    c.add_argument("--candidates", type=int, default=5)
    c.add_argument("--episodes", type=int, default=1500, help="per condition")
    t.add_argument("--driver", type=Path, default=V2 / "driver.npz", help="policy to start from")
    t.add_argument("--init", type=Path, default=V2 / "train" / "anneal" / "last.npz",
                   help="trainer state whose critic and input scales to take")  # fmt: skip
    t.add_argument("--human-share", type=float, default=0.85, help="of the worlds")
    t.add_argument("--minutes", type=float, default=175.0, help="of training, in all")
    t.add_argument("--free-disk-gb", type=float, default=25.0, help="wait while there is less")
    t.add_argument("--unguarded", action="store_true", help="never wait for the machine")
    t.add_argument("--seed", type=int, default=3)
    t.add_argument("--worlds", type=int, default=2560)
    t.add_argument("--horizon", type=int, default=32)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--batch", type=int, default=16384)
    t.add_argument("--gamma", type=float, default=0.995)
    t.add_argument("--lam", type=float, default=0.95)
    t.add_argument("--lr", type=float, default=5e-5)
    t.add_argument("--lr-max", type=float, default=1e-3)
    t.add_argument("--critic-warmup", type=int, default=40, help="iterations before it changes")
    t.add_argument("--pool-every", type=int, default=20)
    t.add_argument("--eval-minutes", type=float, default=8.0)
    t.add_argument("--eval-episodes", type=int, default=400, help="per condition")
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
        HumanTrainer(args).run()


if __name__ == "__main__":
    main()
