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

A run continues where it stopped only when started again with `--resume`; without it, a run
that already has a checkpoint, on the T9 or on the laptop, refuses to start (`mirror.STALE_EXIT`).
Every save also keeps on the laptop, in ~/Library/Caches/pwrdrive-v6/RUN, everything a resume
loads: the last state, the snapshot it drives beside, version 5's driver and version 2's two
defenders, with their SHA-256s in `manifest.json` (`mirror`). With the T9 gone, `--resume --out
FOLDER` on the laptop checks those hashes and resumes from them. Every resume checks the driver,
the defenders and the snapshot, and takes the laptop's where the original is gone or changed. Of
the run folder's state and the laptop copy it resumes the one trained on from the other; if
neither was, or a save would replace such a state, the trainer stops (`mirror.CONFLICT_EXIT`).

The trainer waits while the machine is under heavy thermal pressure, swapping past its limit,
short of disk, or, for a run on the T9, the T9 is gone. Swap already in use when the run first
starts, beyond the 4 GB limit, raises the limit to that plus `SWAP_SLACK_MB` for the run.
"""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from uuid import uuid4

import mlx.core as mx
import numpy as np

from . import arena_policy as ap
from . import mirror
from .arena_config import HUMAN_MATCH, ArenaConfig, Lineup
from .arena_eval import run_worlds
from .arena_train import (
    SWAP_LIMIT_MB,
    Frozen,
    Learner,
    critic_features,
    read_state,
    swap_used_mb,
    widen_to_casts,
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
from .train import SELECTION_OFFSET, STD_FLOOR
from .train_2026 import DRIVE, troubles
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
NEW_INPUTS = ap.EGO_SIZE - ap.V5_EGO_SIZE
LANE_LOITER = 0.35  # of worlds whose route runs through a passage: about a quarter of 2026's
NEAR_START = 0.12
DEFENDED = 0.7
SWAP_SLACK_MB = 512
# Per decision of 0.08 s. Waiting out the clock (15 s at 1.5/s, then the timeout's 8) still costs
# less than a crash.
V6_REWARD = replace(
    V5_REWARD, time=-0.12, crash=-40.0, arrive_left=10.0, reverse=-1.0, reverse_dead=0.5
)
VALIDATION_GAMES = ("2026", "2025", "2024")


def mixed(game_name: str, **kw) -> ArenaConfig:
    g = game(game_name)
    return ArenaConfig(
        field_path=g.field_path, human_game=game_name, human_defended=0.5, human_parked=0.1, **kw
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
    out["2025_defended"] = play("2025", Lineup.DEFENDED, None)
    out["2025_mixed"] = play("2025", Lineup.MIXED, None)
    out["2025_duel"] = play("2025", Lineup.DUEL, None, defenders=foes[:1])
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


def calibrate_new(learner: Learner, obs: np.ndarray, priv: np.ndarray) -> None:
    ego = np.array(critic_features(mx.array(obs), mx.array(priv))[0])
    mean, std = np.array(learner.norm[0]), np.array(learner.norm[1])
    new = slice(ap.V5_EGO_SIZE, ap.EGO_SIZE)
    mean[new] = ego.mean(0)[new]
    std[new] = np.sqrt(ego.var(0)[new] + STD_FLOOR**2)
    learner.norm = (mx.array(mean), mx.array(std))


class TrainerV6(TrainerV5):
    parts = PARTS
    laptop = LAPTOP

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.dir = mirror.run_folder(args.out, args.run)
        self.resumed = None
        last, spare = self.dir / "last.npz", mirror.run_folder(self.laptop, args.run)
        if not args.resume:
            found = [p for p in (last, spare / mirror.MANIFEST, spare / "last.npz") if p.exists()]
            if found:
                mirror.refuse(mirror.STALE_EXIT, (
                    f"run {args.run!r} already has a checkpoint: {', '.join(map(str, found))}. "
                    "Pass --resume to continue it, or start under another --run."
                ))  # fmt: skip
        self.dir.mkdir(parents=True, exist_ok=True)
        tree = self.resume(spare) if args.resume else None
        fresh = tree is None
        if fresh:
            if args.resume:
                print(f"nothing to resume in {self.dir} or {spare}; starting fresh", flush=True)
            self.meta = {
                "iteration": 0, "steps": 0, "seconds": 0.0, "pool": {"driver": []},
                "best": {"driver": None}, "frozen": self.hash_frozen(), "run_id": uuid4().hex,
                "swap_limit_mb": max(SWAP_LIMIT_MB, swap_used_mb() + SWAP_SLACK_MB),
            }  # fmt: skip
            self.meta["sessions"] = [mirror.session(self.meta)]
            learner = widen_to_casts(args.init, args.driver, args.lr, args.start_std,
                                     at=ap.V5_EGO_SIZE, count=NEW_INPUTS)  # fmt: skip
            self.learners = {"driver": learner}
        else:
            self.learners = {
                "driver": Learner.restore(tree["driver"], **self.meta["optimizer"]["driver"])
            }
        self.start_env()
        if fresh:
            mine = (self.env.brain >= 0) & (self.env.role == 0)
            calibrate_new(self.learners["driver"], self.env._obs[mine], self.env.privileged()[mine])
        self.draw_pool()

    def frozen(self) -> dict[str, Path]:
        return {"driver": self.args.driver} | {
            f"defender{k}": d for k, d in enumerate(self.defenders)
        }

    def hash_frozen(self) -> dict[str, str]:
        return {k: mirror.sha256(f) for k, f in self.frozen().items()}

    def resume(self, spare: Path) -> dict | None:
        """The state to go on from, and its meta in `self.meta`; None if there is none."""
        last = self.dir / "last.npz"
        with self.refusing("resume"), mirror.locked(spare):
            meta = self.recover(spare)
            if meta is None:
                return None
            digest = mirror.sha256(last)
            tree, _ = read_state(last)
        self.meta = meta
        self.resumed = {"file": str(last), "sha256": digest} | {
            k: meta[k] for k in ("iteration", "steps", "seconds")
        }
        print(
            f"resuming {last} (sha256 {digest}) at iteration {meta['iteration']}, "
            f"{meta['seconds'] / 60:.1f} min",
            flush=True,
        )
        meta["sessions"].append(mirror.session(meta))
        return tree

    @contextmanager
    def refusing(self, what: str) -> Iterator[None]:
        try:
            yield
        except mirror.ConflictError as e:
            mirror.refuse(mirror.CONFLICT_EXIT, (
                f"cannot {what} {self.dir}: {e}. Neither is overwritten: move the one to give up "
                "elsewhere, then start again with --resume."
            ))  # fmt: skip
        except mirror.MirrorError as e:
            mirror.refuse(mirror.UNVERIFIED_EXIT, f"cannot {what} {self.dir}: {e}")

    def recover(self, spare: Path) -> dict | None:
        """Put the newer of the run folder's state and the laptop copy's in the run folder, and
        make sure that a resume finds all it loads as it was saved: the snapshot it drives beside,
        version 5's driver and the defenders, each from the laptop copy where the original is gone
        or changed. Returns the state's meta, or None if there is nothing to resume."""
        last, old = self.dir / "last.npz", spare / "last.npz"
        manifest = mirror.read_manifest(spare) if (spare / mirror.MANIFEST).exists() else None
        meta = mirror.read_meta(last) if last.exists() else None
        if manifest is None and old.exists():
            self.check_old_copy(old, last, meta)
        ahead = manifest is not None and (
            meta is None or not mirror.continues(meta, manifest["meta"])
        )
        if ahead:
            if meta is not None:
                mirror.check_replaces(manifest["meta"], meta, last)
            manifest, files = mirror.check(spare)
            meta = manifest["meta"]
        if meta is None:
            return None
        kept = manifest["files"] if manifest else {}
        self.recover_mate(spare, meta, kept.get("mate"))
        frozen = meta.get("frozen") or (manifest["meta"]["frozen"] if manifest else None)
        meta["frozen"] = self.recover_frozen(spare, frozen, kept)
        if ahead:
            mirror.restore(files["state"], kept["state"]["sha256"], last)
            print(f"recovered {last} from {spare}, at iteration {meta['iteration']}", flush=True)
        return meta

    def check_old_copy(self, old: Path, last: Path, meta: dict | None) -> None:
        if meta is None:
            raise mirror.MirrorError(
                f"{old} has no {mirror.MANIFEST} to check it against; copy it into the run folder "
                "by hand if it is the state to resume"
            )
        copy = mirror.read_meta(old)
        if mirror.progress(copy) > mirror.progress(meta):
            raise mirror.ConflictError(
                f"{old}, from before laptop copies had a {mirror.MANIFEST}, is at iteration "
                f"{copy['iteration']}, ahead of {last} at {meta['iteration']}"
            )

    def recover_mate(self, spare: Path, meta: dict, kept: dict | None) -> None:
        if not (names := meta["pool"]["driver"]):
            return
        mate = self.dir / "snapshots" / names[-1]
        if kept and Path(kept["source"]).name == mate.name:
            if not mirror.matches(mate, kept["sha256"]):
                mirror.restore(spare / kept["file"], kept["sha256"], mate)
        elif not mate.is_file():
            raise mirror.MirrorError(f"{mate}, which the state drives beside, is missing")

    def recover_frozen(self, spare: Path, frozen: dict | None, kept: dict) -> dict[str, str]:
        if frozen is None:
            try:
                return self.hash_frozen()
            except OSError as e:
                raise mirror.MirrorError(f"the driver or a defender cannot be read: {e}") from e
        found = {}
        for role, named in self.frozen().items():
            sources = [named]
            if role in kept:
                sources.append(Path(kept[role]["source"]))
            found[role] = mirror.find(spare, role, sources, frozen[role])
        self.args.driver = found.pop("driver")
        self.defenders = tuple(found.values())
        return frozen

    def run(self) -> None:
        if self.resumed:
            self.log({"resumed": self.resumed})
        super().run()

    def config(self) -> ArenaConfig:
        a = self.args
        return ArenaConfig(
            reward=V6_REWARD, human_share=a.human_share, human_defended=a.defended,
            human_parked=0.1, lineup_weights=REST, moving_start=a.moving,
            trench_targets=a.trench_targets, partner_hard_mps=PARTNER_HARD_MPS,
            lane_loiter=a.lane_loiter, near_start=a.near_start, lane_price=True,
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

    def on_drive(self) -> bool:
        return self.dir.resolve().is_relative_to(DRIVE)

    def machine_troubles(self) -> list[str]:
        gone = f"{DRIVE} is missing"
        found = [
            t for t in troubles(self.args.free_disk_gb)
            if "swap" not in t and (t != gone or self.on_drive())
        ]  # fmt: skip
        if (used := swap_used_mb()) > self.meta.get("swap_limit_mb", SWAP_LIMIT_MB):
            found.append(f"{used:.0f} MB of swap in use")
        return found

    def wait_for_machine(self) -> None:
        while found := self.machine_troubles():
            print(f"{time.strftime('%T')} paused: {', '.join(found)}", flush=True)
            if os.path.ismount(DRIVE) or not self.on_drive():
                self.save()
            time.sleep(20)

    def save(self) -> None:
        last = self.dir / "last.npz"
        with self.refusing("save"), mirror.locked(mirror.run_folder(self.laptop, self.args.run)):
            if last.exists():
                mirror.check_replaces(self.meta, mirror.read_meta(last), last)
            super().save()

    def mirror(self) -> None:
        files = {"state": self.dir / "last.npz"} | self.frozen()
        if names := self.meta["pool"]["driver"]:
            files["mate"] = self.dir / "snapshots" / names[-1]
        mirror.publish(mirror.run_folder(self.laptop, self.args.run), files)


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
    t.add_argument("--resume", action="store_true",
                   help="continue the run's checkpoint, or its laptop copy; without it a run "
                   "that has one refuses to start")  # fmt: skip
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
