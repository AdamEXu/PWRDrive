"""Train version 3's driver further, mostly on the 2026 field, into version 4.

    P=pwrdrive.learned_driving.train_2026
    nice -n 15 caffeinate -i uv run python -m $P train --run main --minutes 180
    uv run python -m $P pick --run main --to runs/learned_driving/v4/driver.npz

Version 3 never saw a structure thinner than a reef, and on the 2026 field it clips the ends of the
trench legs, which its rays from the centre miss: the observation now also says how far the whole
bumper can slide in each direction (`arena_kernel.write_casts`). Its network starts as version 3's
with those inputs ignored. Worlds: the 2026 field, as built and with every structure moved and
resized a little (redrawn every `--rejitter` iterations), 2025 as version 3 played it, and
2022-2024 so that nothing is forgotten; in each, `HUMAN_SHARE` of worlds are among human-like
robots and the rest version 2's line-ups, and `--moving` of them begin with the robot handed
over under way. On top of version 3's rewards a driver pays a little for turning away from a
command it could still have followed (`ArenaReward.switch`).

A run resumes where it stopped and keeps a copy of its last state on the laptop. It waits while the
machine is hot, swapping, short of disk, or the T9 is gone; that time does not count.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_map

from . import arena_policy as ap
from .arena_config import HUMAN_MATCH, ArenaConfig, Lineup
from .arena_eval import run_worlds, summarize
from .arena_kernel import N_CASTS
from .arena_train import SWAP_LIMIT_MB, Frozen, Learner, critic_features, read_state
from .config import seeds_for
from .env import DEFAULT_THREADS
from .field import REPO_ROOT
from .field_mix import FieldMix, jittered_game, part
from .human_config import game
from .human_population import TRAIN, VALIDATION, humans, population
from .human_train import DEFENDERS, REST, REWARD, TURNS, HumanTrainer
from .human_train import pick as pick_v3
from .train import SELECTION_OFFSET, STD_FLOOR

V3 = REPO_ROOT / "runs" / "learned_driving" / "v3"
V4 = REPO_ROOT / "runs" / "learned_driving" / "v4"
LAPTOP = Path.home() / "Library" / "Caches" / "pwrdrive-v4"
DRIVE = Path("/Volumes/T9")
THERMAL = "com.apple.system.thermalpressurelevel"
HEAVY = 2
NEW_INPUTS = N_CASTS + 2
# (game, share of the worlds); the first 2026 part keeps the field as built.
PARTS = (
    ("2026", 0.18),
    ("2026~", 0.14),
    ("2026~", 0.14),
    ("2026~", 0.14),
    ("2025", 0.2),
    ("2022", 0.06),
    ("2023", 0.07),
    ("2024", 0.07),
)
HUMAN_SHARE = 0.8
# Contact with opponents and defenders is ordinary in FRC: only parked robots and teammates cost.
V4_REWARD = replace(REWARD, switch=-0.1, switch_dead=0.15, bump_opponent=0.0, rub_opponent=0.0)
PHASES = ((0.5, 0.006, 0.12, 0.001), (1.0, 0.004, 0.06, 0.0005))
VALIDATION_GAMES = ("2026", "2025", "2024")


def troubles(free_disk_gb: float) -> list[str]:
    def out(*command: str) -> str:
        return subprocess.run(command, capture_output=True, text=True).stdout

    from .arena_train import swap_used_mb

    found = []
    if (used := swap_used_mb()) > SWAP_LIMIT_MB:
        found.append(f"{used:.0f} MB of swap in use")
    if (free := shutil.disk_usage("/").free / 1e9) < free_disk_gb:
        found.append(f"{free:.1f} GB of laptop disk left")
    if not os.path.ismount(DRIVE):
        found.append(f"{DRIVE} is missing")
    level = out("notifyutil", "-g", THERMAL).split()[-1:]
    if level and level[0].isdigit() and int(level[0]) >= HEAVY:
        found.append(f"thermal pressure {level[0]}")
    return found


def mixed(game_name: str, **kw) -> ArenaConfig:
    """Matches as version 3's test plays them: half with a defender on the driver, a tenth of the
    others broken down."""
    g = game(game_name)
    return ArenaConfig(
        field_path=g.field_path, human_game=game_name, human_defended=0.5, human_parked=0.1, **kw
    )


def validation_scores(
    driver: Path, episodes: int, threads: int, *, skip: int = SELECTION_OFFSET
) -> dict[str, dict[str, float]]:
    me = partial(lambda f, _: Frozen.load(f), driver)
    foes = [partial(lambda f, _: Frozen.load(f), d) for d in DEFENDERS]

    def play(name, lineup, config, at=0, **kw):
        first = skip + at
        seeds = seeds_for("validation", lineup, first + episodes)[first:]
        return summarize(run_worlds(me, lineup, seeds, config=config, threads=threads, **kw))

    out = {}
    for k, g in enumerate(VALIDATION_GAMES):
        out[f"{g}_human"] = play(g, HUMAN_MATCH, mixed(g), at=k * episodes)
        varied = humans(g, population(game(g).habits, VALIDATION, k, fast=k % 2 == 1))
        out[f"{g}_varied"] = play(g, HUMAN_MATCH, mixed(g), at=(k + 3) * episodes, humans=varied)
    out["2026_moving"] = play("2026", HUMAN_MATCH, mixed("2026", moving_start=1.0), at=7 * episodes)
    out["2025_moving"] = play("2025", HUMAN_MATCH, mixed("2025", moving_start=1.0), at=7 * episodes)
    out["2025_defended"] = play("2025", Lineup.DEFENDED, None)
    out["2025_mixed"] = play("2025", Lineup.MIXED, None)
    out["2025_duel"] = play("2025", Lineup.DUEL, None, defenders=foes[:1])
    out["2026_defended"] = play("2026", Lineup.DEFENDED, mixed("2026"))
    return out


def score(stats: dict[str, dict[str, float]]) -> float:
    """Arrivals less half of the needless contacts; the 2026 conditions weigh as much as the
    rest together."""
    worth = {k: s["arrived"] - 0.5 * s["needless"] for k, s in stats.items()}
    groups = [[v for k, v in worth.items() if k.startswith("2026") == h] for h in (True, False)]
    return float(np.mean([np.mean(g) for g in groups]))


def widen_v3(state: Path, driver: Path, lr: float, std: float) -> Learner:
    """Version 3 as a learner whose policy and critic take the new inputs, ignoring them."""
    tree, _ = read_state(state)
    old = tree["driver"]
    at = ap.V3_EGO_SIZE
    with np.load(driver) as f:
        pi = {k[3:]: f[k] for k in f.files if k.startswith("pi/")}
    vf = {k: np.array(v) for k, v in old["vf"].items()}
    mean, dev = (np.array(old["norm"][k]) for k in ("mean", "std"))
    params = {
        "pi": ap.add_casts(pi, at, NEW_INPUTS),
        "vf": ap.add_casts(vf, at, NEW_INPUTS),
        "log_std": np.full(3, np.log(std), np.float32),
    }
    norm = (np.insert(mean, [at] * NEW_INPUTS, 0.5), np.insert(dev, [at] * NEW_INPUTS, 0.25))
    learner = Learner(tree_map(mx.array, params), tuple(map(mx.array, norm)), lr)
    learner.m = tree_map(mx.zeros_like, learner.params)
    learner.v = tree_map(mx.zeros_like, learner.params)
    return learner


def calibrate_casts(learner: Learner, obs: np.ndarray, priv: np.ndarray) -> None:
    ego = np.array(critic_features(mx.array(obs), mx.array(priv))[0])
    mean, std = np.array(learner.norm[0]), np.array(learner.norm[1])
    new = slice(ap.V3_EGO_SIZE, ap.V3_EGO_SIZE + NEW_INPUTS)
    mean[new] = ego.mean(0)[new]
    std[new] = np.sqrt(ego.var(0)[new] + STD_FLOOR**2)
    learner.norm = (mx.array(mean), mx.array(std))


class Trainer2026(HumanTrainer):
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
            self.learners = {"driver": widen_v3(args.init, args.driver, args.lr, args.start_std)}
        else:
            tree, self.meta = read_state(last)
            self.learners = {
                "driver": Learner.restore(tree["driver"], **self.meta["optimizer"]["driver"])
            }
        self.start_env()
        if fresh:
            mine = (self.env.brain >= 0) & (self.env.role == 0)
            calibrate_casts(
                self.learners["driver"], self.env._obs[mine], self.env.privileged()[mine]
            )
        self.draw_pool()

    def config(self) -> ArenaConfig:
        a = self.args
        return ArenaConfig(
            reward=V4_REWARD, human_share=HUMAN_SHARE, human_defended=0.5, human_parked=0.1,
            lineup_weights=REST, moving_start=a.moving,
        )  # fmt: skip

    def game_file(self, k: int) -> str:
        name = PARTS[k][0]
        if not name.endswith("~"):
            return name
        rng = np.random.default_rng((self.args.seed, k, self.meta["iteration"]))
        return jittered_game(name[:-1], rng, self.dir / "fields", f"{k}_{self.meta['iteration']}")

    def start_env(self) -> None:
        a = self.args
        shares = np.array([s for _, s in PARTS])
        sizes = np.floor(shares / shares.sum() * a.worlds).astype(int)
        sizes[0] += a.worlds - sizes.sum()
        self.games = [self.game_file(k) for k in range(len(PARTS))]
        parts = [
            part(g, int(n), self.config(), a.threads, None)
            for g, n in zip(self.games, sizes, strict=True)
        ]
        self.env = FieldMix(parts)
        self.env.set_brains(driver=(0.5, 0.25, 0.25), defender=(0.0, 0.5, 0.5))
        self.new_population()
        self.env.reset(a.seed * 1_000_003 + self.meta["iteration"] + 500_009)

    def rejitter(self) -> None:
        jittered = [k for k, (name, _) in enumerate(PARTS) if name.endswith("~")]
        if not jittered:
            return
        k = jittered[(self.meta["iteration"] // self.args.rejitter) % len(jittered)]
        self.games[k] = self.game_file(k)
        env = part(self.games[k], self.env.sizes[k], self.config(), self.args.threads, None)
        env.set_brains(driver=(0.5, 0.25, 0.25), defender=(0.0, 0.5, 0.5))
        env.set_humans(self.humans_for(self.games[k]))
        self.env.replace_part(k, env, self.args.seed * 7_919 + self.meta["iteration"])
        for old in sorted((self.dir / "fields").glob(f"*_{k}_*.toml"))[:-2]:
            old.unlink()

    def humans_for(self, game_file: str):
        k = self.meta["iteration"]
        turn = TURNS[k % len(TURNS)]
        fast, habits = turn == "fast", game(game_file).habits
        if turn != "fitted":
            habits = population(habits, TRAIN, k, fast=fast)
        return humans(game_file, habits, fast=fast)

    def new_population(self) -> None:
        for env, g in zip(self.env.parts, self.games, strict=True):
            env.set_humans(self.humans_for(g))

    def draw_pool(self) -> None:
        names = self.meta["pool"]["driver"]
        mate = self.dir / "snapshots" / names[-1] if names else self.args.driver
        self.pool = {
            "driver": [Frozen.load(self.args.driver), Frozen.load(mate)],
            "defender": [Frozen.load(d) for d in DEFENDERS],
        }

    def iterate(self) -> dict:
        a = self.args
        done = self.meta["seconds"] / (60 * a.minutes) if a.minutes else 1.0
        _, a.kl, a.min_std, a.entropy = next((p for p in PHASES if done < p[0]), PHASES[-1])
        if self.meta["iteration"] and self.meta["iteration"] % a.rejitter == 0:
            self.rejitter()
        record = super(HumanTrainer, self).iterate()
        e = self.played
        keys = ("episodes", "arrived", "crashed", "timed_out", "needless")
        record["mix"] = {k: v for k, v in summarize(e).items() if k in keys} if len(e) else {}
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
            if os.path.ismount(DRIVE):
                self.save()
            time.sleep(20)

    def save(self) -> None:
        super().save()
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
        for name in ("arrived", "crashed", "needless"):
            cells = " ".join(f"{k} {s[name]:.3f}" for k, s in result["stats"].items())
            print(f"   {name:9s}{cells}", flush=True)


def pick(args: argparse.Namespace) -> None:
    import pwrdrive.learned_driving.human_train as ht

    ht.validation_scores, ht.score = validation_scores, score
    pick_v3(args)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    t, c = sub.add_parser("train"), sub.add_parser("pick")
    for q in (t, c):
        q.add_argument("--run", default="main", help="folder name; an existing run resumes")
        q.add_argument("--out", type=Path, default=V4 / "train")
        q.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    c.add_argument("--to", type=Path, required=True)
    c.add_argument("--candidates", type=int, default=5)
    c.add_argument("--episodes", type=int, default=1000, help="per condition")
    t.add_argument("--driver", type=Path, default=V3 / "driver.npz", help="policy to start from")
    t.add_argument("--init", type=Path, default=V3 / "train" / "humans" / "last.npz",
                   help="trainer state whose critic and input scales to take")  # fmt: skip
    t.add_argument("--minutes", type=float, default=180.0, help="of training, in all")
    t.add_argument("--free-disk-gb", type=float, default=8.0, help="laptop disk to keep free")
    t.add_argument("--unguarded", action="store_true", help="never wait for the machine")
    t.add_argument("--seed", type=int, default=4)
    t.add_argument("--worlds", type=int, default=2560)
    t.add_argument("--horizon", type=int, default=32)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--batch", type=int, default=16384)
    t.add_argument("--gamma", type=float, default=0.995)
    t.add_argument("--lam", type=float, default=0.95)
    t.add_argument("--lr", type=float, default=5e-5)
    t.add_argument("--lr-max", type=float, default=1e-3)
    t.add_argument("--start-std", type=float, default=0.15)
    t.add_argument("--moving", type=float, default=0.4, help="share of worlds handed over moving")
    t.add_argument("--rejitter", type=int, default=25, help="iterations between new 2026 fields")
    t.add_argument("--critic-warmup", type=int, default=40, help="iterations before it changes")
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
        Trainer2026(args).run()


if __name__ == "__main__":
    main()
