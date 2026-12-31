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

A run, of this version and of the later ones that train the same way, continues where it stopped
only when started again with `--resume`; without it, a run that already has a checkpoint, on the T9
or on the laptop, refuses to start (`mirror.STALE_EXIT`). Every save also keeps on the laptop, in
~/Library/Caches/pwrdrive-VERSION/RUN, everything a resume loads: the last state, the snapshot it
drives beside, the driver it started from and version 2's two defenders, with their SHA-256s in
`manifest.json` (`mirror`). With the T9 gone, `--resume --out FOLDER` on the laptop checks those
hashes and resumes from them. Every resume checks the driver, the defenders and the snapshot, and
takes the laptop's where the original is gone or changed. Of the run folder's state and the laptop
copy it resumes the one trained on from the other; if neither was, or a save would replace such a
state, the trainer stops (`mirror.CONFLICT_EXIT`). It refuses a damaged state, and one of another
version or with other inputs (`mirror.UNVERIFIED_EXIT`). All refusals come before anything is
written.

The trainer waits while the machine is under heavy thermal pressure, swapping past its limit,
short of disk, or, for a run on the T9, the T9 is gone; that time does not count. The swap limit is
2 GB, or PWRDRIVE_MAX_SWAP_GB. `--swap-slack-mb` raises it for the run, to that much more than is
in use when the run first starts.
"""

from __future__ import annotations

if __name__ == "__main__":
    from . import gpu_lock

    gpu_lock.require()

import argparse
import os
import shutil
import subprocess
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
from .arena_eval import run_worlds, summarize
from .arena_train import (
    CRITIC_EGO,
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


def troubles(free_disk_gb: float, swap_limit_mb: float) -> list[str]:
    found = []
    if (used := swap_used_mb()) > swap_limit_mb:
        found.append(f"{used:.0f} MB of swap in use")
    if (free := shutil.disk_usage("/").free / 1e9) < free_disk_gb:
        found.append(f"{free:.1f} GB of laptop disk left")
    level = subprocess.run(
        ["notifyutil", "-g", THERMAL], capture_output=True, text=True
    ).stdout.split()[-1:]  # fmt: skip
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
    driver: Path, episodes: int, threads: int, *, skip: int = SELECTION_OFFSET,
    defenders: tuple[Path, ...] = DEFENDERS,
) -> dict[str, dict[str, float]]:  # fmt: skip
    me = partial(lambda f, _: Frozen.load(f), driver)
    foes = [partial(lambda f, _: Frozen.load(f), d) for d in defenders]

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


class Trainer2026(HumanTrainer):
    version = "v4"
    parts = PARTS
    laptop = LAPTOP
    defenders = DEFENDERS
    known_inputs = ap.V3_EGO_SIZE  # of the driver it starts from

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
                "version": self.version, "iteration": 0, "steps": 0, "seconds": 0.0,
                "pool": {"driver": []}, "best": {"driver": None}, "frozen": self.hash_frozen(),
                "run_id": uuid4().hex,
                "swap_limit_mb": SWAP_LIMIT_MB if args.swap_slack_mb is None
                else max(SWAP_LIMIT_MB, swap_used_mb() + args.swap_slack_mb),
            }  # fmt: skip
            self.meta["sessions"] = [mirror.session(self.meta)]
            learner = widen_to_casts(args.init, args.driver, args.lr, args.start_std,
                                     at=self.known_inputs)  # fmt: skip
            self.learners = {"driver": learner}
        else:
            self.learners = {
                "driver": Learner.restore(tree["driver"], **self.meta["optimizer"]["driver"])
            }
        self.start_env()
        if fresh:
            mine = (self.env.brain >= 0) & (self.env.role == 0)
            self.calibrate(self.env._obs[mine], self.env.privileged()[mine])
        self.draw_pool()

    def calibrate(self, obs: np.ndarray, priv: np.ndarray) -> None:
        """Set the scale of the inputs the driver it starts from did not have."""
        learner = self.learners["driver"]
        ego = np.array(critic_features(mx.array(obs), mx.array(priv))[0])
        mean, std = np.array(learner.norm[0]), np.array(learner.norm[1])
        new = slice(self.known_inputs, ap.EGO_SIZE)
        mean[new] = ego.mean(0)[new]
        std[new] = np.sqrt(ego.var(0)[new] + STD_FLOOR**2)
        learner.norm = (mx.array(mean), mx.array(std))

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
        the driver it started from and the defenders, each from the laptop copy where the original
        is gone or changed. Returns the state's meta, or None if there is nothing to resume."""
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
        if not ahead:
            self.check_state(last, meta, manifest)
        self.check_fits(files["state"] if ahead else last, meta)
        kept = manifest["files"] if manifest else {}
        frozen = meta.get("frozen") or (manifest["meta"]["frozen"] if manifest else None)
        meta["frozen"] = self.recover_frozen(spare, frozen, kept)
        meta["version"] = self.version
        if "mate" not in meta and "mate" in kept:
            source, digest = Path(kept["mate"]["source"]), kept["mate"]["sha256"]
            if [source.name] == meta["pool"]["driver"][-1:]:
                meta["mate"] = {"file": source.name, "sha256": digest}
        self.recover_mate(spare, meta)
        if ahead:
            mirror.restore(files["state"], kept["state"]["sha256"], last)
            print(f"recovered {last} from {spare}, at iteration {meta['iteration']}", flush=True)
        return meta

    def check_state(self, last: Path, meta: dict, manifest: dict | None) -> None:
        if manifest and manifest["meta"] == meta:
            digest = manifest["files"]["state"]["sha256"]
            mirror.need(mirror.matches(last, digest), (
                f"{last} is not the state saved with sha256 {digest}; move it elsewhere to resume "
                "from the laptop copy"
            ))  # fmt: skip
        else:
            mirror.check_whole(last)

    def check_fits(self, state: Path, meta: dict) -> None:
        made = meta.get("version", self.version)
        mirror.need(made == self.version, f"{state} is a run of {made}, not of {self.version}")
        with np.load(state) as f:
            size = f["driver/norm/mean"].shape if "driver/norm/mean" in f else None
        mirror.need(size == (CRITIC_EGO,),
                    f"{state} was trained on other inputs: {size}, not {CRITIC_EGO}")  # fmt: skip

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

    def recover_mate(self, spare: Path, meta: dict) -> dict[str, Path]:
        """Make sure the snapshot the state drives beside is the one its meta names, putting it back
        from the laptop copy if need be."""
        if not (names := meta["pool"]["driver"]):
            return {}
        mate = self.dir / "snapshots" / names[-1]
        if meta.get("mate", {}).get("file") != mate.name:
            mirror.check_whole(mate)
            meta["mate"] = {"file": mate.name, "sha256": mirror.sha256(mate)}
        digest = meta["mate"]["sha256"]
        if (found := mirror.find(spare, "mate", [mate], digest)) != mate:
            mirror.restore(found, digest, mate)
        return {"mate": mate}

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
            reward=V4_REWARD, human_share=HUMAN_SHARE, human_defended=0.5, human_parked=0.1,
            lineup_weights=REST, moving_start=a.moving,
        )  # fmt: skip

    def game_file(self, k: int) -> str:
        name = self.parts[k][0]
        if not name.endswith("~"):
            return name
        rng = np.random.default_rng((self.args.seed, k, self.meta["iteration"]))
        return jittered_game(name[:-1], rng, self.dir / "fields", f"{k}_{self.meta['iteration']}")

    def start_env(self) -> None:
        a = self.args
        shares = np.array([s for _, s in self.parts])
        sizes = np.floor(shares / shares.sum() * a.worlds).astype(int)
        sizes[0] += a.worlds - sizes.sum()
        self.games = [self.game_file(k) for k in range(len(self.parts))]
        parts = [
            part(g, int(n), self.config(), a.threads, None)
            for g, n in zip(self.games, sizes, strict=True)
        ]
        self.env = FieldMix(parts)
        self.env.set_brains(driver=(0.5, 0.25, 0.25), defender=(0.0, 0.5, 0.5))
        self.new_population()
        self.env.reset(a.seed * 1_000_003 + self.meta["iteration"] + 500_009)

    def rejitter(self) -> None:
        jittered = [k for k, (name, _) in enumerate(self.parts) if name.endswith("~")]
        if not jittered:
            return
        k = jittered[(self.meta["iteration"] // self.args.rejitter) % len(jittered)]
        self.games[k] = self.game_file(k)
        env = part(self.games[k], self.env.sizes[k], self.config(), self.args.threads, None)
        env.set_brains(driver=(0.5, 0.25, 0.25), defender=(0.0, 0.5, 0.5))
        env.set_humans(self.humans_for(self.games[k]))
        self.env.replace_part(k, env, self.args.seed * 7_919 + self.meta["iteration"])
        for kind in ("field", "game"):
            made = (self.dir / "fields").glob(f"{kind}_{k}_*.toml")
            for old in sorted(made, key=lambda f: int(f.stem.rsplit("_", 1)[1]))[:-2]:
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
            "defender": [Frozen.load(d) for d in self.defenders],
        }

    def iterate(self) -> dict:
        a = self.args
        done = self.meta["seconds"] / (60 * a.minutes) if a.minutes else 1.0
        _, a.kl, a.min_std, a.entropy = next((p for p in PHASES if done < p[0]), PHASES[-1])
        if self.meta["iteration"] and self.meta["iteration"] % a.rejitter == 0:
            self.rejitter()
        record = super(HumanTrainer, self).iterate()
        e = self.played[self.played["s_on"] == 0]
        keys = ("episodes", "arrived", "crashed", "timed_out", "needless")
        record["mix"] = {k: v for k, v in summarize(e).items() if k in keys} if len(e) else {}
        return record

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
        limit = self.meta.get("swap_limit_mb", SWAP_LIMIT_MB)
        found = troubles(self.args.free_disk_gb, limit)
        if self.on_drive() and not os.path.ismount(DRIVE):
            found.append(f"{DRIVE} is missing")
        return found

    def wait_for_machine(self) -> None:
        while found := self.machine_troubles():
            print(f"{time.strftime('%T')} paused: {', '.join(found)}", flush=True)
            if os.path.ismount(DRIVE) or not self.on_drive():
                self.save()
            time.sleep(20)

    def save(self) -> None:
        last, spare = self.dir / "last.npz", mirror.run_folder(self.laptop, self.args.run)
        with self.refusing("save"), mirror.locked(spare):
            # Check all that the save needs before writing any of it: a refused save must leave
            # both copies as they were.
            if last.exists():
                mirror.check_replaces(self.meta, mirror.read_meta(last), last)
            mirror.check_save(spare, self.meta)
            frozen = self.meta["frozen"]
            files = {
                role: mirror.find(spare, role, [f], frozen[role])
                for role, f in self.frozen().items()
            }
            files |= self.recover_mate(spare, self.meta)
            super().save()
            mirror.publish(spare, {"state": last} | files)

    def snapshot(self) -> dict[str, Path]:
        made = super().snapshot()
        path = made["driver"]
        self.meta["mate"] = {"file": path.name, "sha256": mirror.sha256(path)}
        return made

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


def resume_option(p: argparse.ArgumentParser) -> None:
    p.add_argument("--resume", action="store_true",
                   help="continue the run's checkpoint, or its laptop copy; without it a run "
                   "that has one refuses to start")  # fmt: skip
    p.add_argument("--swap-slack-mb", type=float,
                   help="allow this much more swap than is in use at the start")  # fmt: skip


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    t, c = (sub.add_parser(name, allow_abbrev=False) for name in ("train", "pick"))
    for q in (t, c):
        q.add_argument("--run", type=mirror.run_name, default="main", help="folder name")
        q.add_argument("--out", type=Path, default=V4 / "train")
        q.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    c.add_argument("--to", type=Path, required=True)
    c.add_argument("--candidates", type=int, default=5)
    c.add_argument("--episodes", type=int, default=1000, help="per condition")
    resume_option(t)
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
