"""Train a driver and a defender together in the arena, resuming where the last run stopped.

    nice -n 15 caffeinate -i uv run python -m pwrdrive.learned_driving.arena_train --minutes 30

Both start from version 1's policy, the defender because driving at a mark is driving at a target.
Each world mixes learners, frozen earlier checkpoints of both, version 1 and scripts, so neither
can settle on beating one opponent. The critics see the simulator's hidden state, the policies only
observations. Checkpoints are chosen on validation seeds beyond the ones `arena_eval` reports.

The run pauses itself while the machine is swapping heavily.
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from . import arena_policy as ap
from . import gpu_lock, mirror
from . import policy as v1
from .arena import ArenaEnv
from .arena_config import MAX_ROBOTS, ArenaConfig, ArenaReward, Lineup, Role
from .arena_eval import BUILT_IN, run_worlds, summarize
from .arena_kernel import (
    ARENA_OBS_SIZE,
    OBS_CAST,
    OBS_ROLE,
    OBS_TRACKS,
    PRIV_OTHER,
    PRIV_SELF,
    PRIV_SIZE,
    TRACK_SIZE,
)
from .config import Outcome, seeds_for
from .env import DEFAULT_THREADS
from .field import REPO_ROOT
from .kernel import TARGET_SCALE, VEL_SCALE
from .train import REWARD_SCALE, SELECTION_OFFSET, STD_FLOOR, log_prob

RUNS = REPO_ROOT / "runs" / "learned_driving" / "v2" / "train"
ROLES = {"driver": int(Role.DRIVER), "defender": int(Role.DEFENDER)}
FOUL_COUNTS = 2
CRITIC_EGO = ap.EGO_SIZE + PRIV_SELF + FOUL_COUNTS
CRITIC_OTHER = PRIV_OTHER + 9
POOL = 3  # frozen checkpoints in play at a time
BUCKET = 512
SWAP_LIMIT_MB = 4096
REWARD_LIMIT = 100.0  # well above any real step; guards the critic against a broken route
DRIVER_LINEUPS = [k for k in Lineup if k != Lineup.UNSEEN]


def critic_features(obs, priv):
    ego, _ = ap.features(mx, obs)
    tracks = obs[:, OBS_TRACKS:OBS_CAST].reshape(-1, MAX_ROBOTS - 1, TRACK_SIZE)
    # The true state carries the robots but not the referee's counts, which the tracks do.
    ego = mx.concatenate([ego, priv[:, :PRIV_SELF], tracks[:, :, -FOUL_COUNTS:].max(1)], 1)
    o = priv[:, PRIV_SELF:].reshape(-1, MAX_ROBOTS - 1, PRIV_OTHER)
    close = ap.encounter(
        mx, o[..., 1] * TARGET_SCALE, o[..., 2] * TARGET_SCALE, o[..., 3] * VEL_SCALE, o[..., 4] * VEL_SCALE,  # noqa: E501
    )  # fmt: skip
    return ego, mx.concatenate([o, close * o[..., :1]], -1)


def value_of(params, norm, obs, priv):
    ego, others = critic_features(obs, priv)
    return v1.forward(mx, params["vf"], v1.normalize(mx, ego, *norm), others)[:, 0]


def mean_of(net, norm, obs):
    return ap.mean_action(mx, net, norm[0][: ap.EGO_SIZE], norm[1][: ap.EGO_SIZE], obs)


act_frozen = mx.compile(mean_of)


@mx.compile
def act_and_value(params, norm, obs, priv):
    return mean_of(params["pi"], norm, obs), value_of(params, norm, obs, priv)


def losses(params, norm, batch, entropy):
    obs, priv, action, old_logp, adv, ret = batch
    mean = mean_of(params["pi"], norm, obs)
    log_ratio = log_prob(mean, params["log_std"], action) - old_logp
    ratio = mx.exp(log_ratio)
    surrogate = mx.minimum(ratio * adv, mx.clip(ratio, 0.8, 1.2) * adv).mean()
    value_loss = mx.square(value_of(params, norm, obs, priv) - ret).mean()
    # Actions are clipped by the environment, so a mean beyond 1 has no gradient of its own.
    beyond = mx.square(mx.maximum(mx.abs(mean) - 1.0, 0.0)).sum(-1).mean()
    loss = -surrogate + value_loss + 0.01 * beyond - entropy * params["log_std"].sum()
    return loss, (value_loss, (ratio - 1.0 - log_ratio).mean())


@mx.compile
def update(params, m, v, t, lr, policy_lr, entropy, min_log_std, norm, batch):
    (_, stats), g = mx.value_and_grad(losses)(params, norm, batch, entropy)
    size = mx.sqrt(sum(mx.square(x).sum() for _, x in tree_flatten(g)))
    scale = mx.minimum(1.0, 1.0 / (size + 1e-6))
    m = tree_map(lambda a, b: 0.9 * a + 0.1 * scale * b, m, g)
    v = tree_map(lambda a, b: 0.999 * a + 0.001 * mx.square(scale * b), v, g)
    c1, c2 = 1 - 0.9**t, 1 - 0.999**t

    def step(rate):
        return lambda p, a, b: p - rate * (a / c1) / (mx.sqrt(b / c2) + 1e-5)

    params = {
        k: tree_map(step(lr if k == "vf" else policy_lr), params[k], m[k], v[k]) for k in params
    }
    params["log_std"] = mx.clip(params["log_std"], min_log_std, 0.0)
    return params, m, v, stats


def advantages(reward, value, terminated, truncated, bootstrap, gamma, lam):
    """GAE over (T, slots); `value` has one more row, `bootstrap` the values at truncations."""
    adv = np.zeros_like(reward)
    run = np.zeros_like(reward[0])
    for t in range(len(reward) - 1, -1, -1):
        nxt = np.where(truncated[t], bootstrap[t], np.where(terminated[t], 0.0, value[t + 1]))
        live = ~(terminated[t] | truncated[t])
        run = reward[t] + gamma * nxt - value[t] + gamma * lam * live * run
        adv[t] = run
    return adv


def padded(rows: np.ndarray) -> np.ndarray:
    """Rows repeated up to a multiple of BUCKET, so that compiled functions see few shapes."""
    size = -(-len(rows) // BUCKET) * BUCKET
    return np.resize(rows, size)


def swap_used_mb() -> float:
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(out.split("used = ")[1].split("M")[0]) if "used = " in out else 0.0


class Frozen:
    """A checkpoint's policy on the GPU; also a controller for `run_worlds`."""

    def __init__(self, net: dict, norm: tuple):
        self.net, self.norm = net, norm

    @classmethod
    def load(cls, path: str | Path) -> Frozen:
        with np.load(path) as f:
            net = {k[3:]: mx.array(f[k]) for k in f.files if k.startswith("pi/")}
            return cls(net, (mx.array(f["norm/mean"]), mx.array(f["norm/std"])))

    def act(self, obs: np.ndarray, active: np.ndarray) -> np.ndarray:
        out = np.zeros((len(obs), 3), np.float32)
        rows = np.flatnonzero(active)
        if len(rows):
            mu = act_frozen(self.net, self.norm, mx.array(obs[padded(rows)]))
            out[rows] = np.clip(np.array(mu)[: len(rows)], -1.0, 1.0)
        return out


class Learner:
    def __init__(self, params: dict, norm: tuple, lr: float):
        self.params, self.norm = params, norm
        self.m, self.v = tree_map(mx.zeros_like, params), tree_map(mx.zeros_like, params)
        self.lr, self.updates = lr, 0

    @classmethod
    def fresh(cls, start: Path, role: str, seed: int, std: float, lr: float) -> Learner:
        rng = np.random.default_rng((seed, ROLES[role]))
        with np.load(start) as f:
            old = {k[3:]: f[k] for k in f.files if k.startswith("pi/")}
            mean, dev = f["norm/mean"][: v1.EGO_SIZE], f["norm/std"][: v1.EGO_SIZE]
        net = ap.widen(old, rng)
        norm_mean, norm_std = np.zeros(CRITIC_EGO, np.float32), np.ones(CRITIC_EGO, np.float32)
        norm_mean[: len(mean)], norm_std[: len(dev)] = mean, dev
        params = {
            "pi": net,
            "vf": ap.init_net(rng, CRITIC_EGO, CRITIC_OTHER, 1, 1.0),
            "log_std": np.full(3, np.log(std), np.float32),
        }
        return cls(tree_map(mx.array, params), (mx.array(norm_mean), mx.array(norm_std)), lr)

    def calibrate(self, obs: np.ndarray, priv: np.ndarray) -> None:
        """Set the scale of inputs version 1 did not have. Nothing reads them yet, and the scales
        stay fixed afterwards, so frozen checkpoints and learners see the same inputs."""
        ego = np.array(critic_features(mx.array(obs), mx.array(priv))[0])
        mean, std = np.array(self.norm[0]), np.array(self.norm[1])
        new = slice(v1.EGO_SIZE, None)
        mean[new] = ego.mean(0)[new]
        std[new] = np.sqrt(ego.var(0)[new] + STD_FLOOR**2)
        self.norm = (mx.array(mean), mx.array(std))

    def forget(self, seed: int, std: float, lr: float) -> None:
        """Replace the policy by an untrained one; the critic stays."""
        rng = np.random.default_rng((seed, 99))
        net = ap.init_net(rng, ap.EGO_SIZE, ap.TRACK_FEATURES, 3, 0.01)
        fresh = {"pi": net, "log_std": np.full(3, np.log(std), np.float32)}
        self.params = {**self.params, **tree_map(mx.array, fresh)}
        self.m, self.v = tree_map(mx.zeros_like, self.params), tree_map(mx.zeros_like, self.params)
        self.lr, self.updates = lr, 0

    def state(self) -> dict:
        mean, std = self.norm
        return {**self.params, "m": self.m, "v": self.v, "norm": {"mean": mean, "std": std}}

    @classmethod
    def restore(cls, tree: dict, lr: float, updates: int) -> Learner:
        params = {k: tree[k] for k in ("pi", "vf", "log_std")}
        self = cls(params, (tree["norm"]["mean"], tree["norm"]["std"]), lr)
        self.m, self.v, self.updates = tree["m"], tree["v"], updates
        return self

    def export(self, path: Path, **meta) -> None:
        net = {f"pi/{k}": np.array(w) for k, w in self.params["pi"].items()}
        mean, std = (np.array(a)[: ap.EGO_SIZE] for a in self.norm)
        write_npz(path, {**net, "norm/mean": mean, "norm/std": std, "meta": json.dumps(meta)})


def write_npz(path: Path, arrays: dict) -> None:
    data = io.BytesIO()
    np.savez(data, **arrays)
    mirror.put(path, data.getvalue())


def read_state(path: Path) -> tuple[dict, dict]:
    with np.load(path) as f:
        meta = json.loads(str(f["meta"]))
        names = [k for k in f.files if k != "meta"]
        return tree_unflatten([(k.replace("/", "."), mx.array(f[k])) for k in names]), meta


def widen_to_casts(
    state: Path, driver: Path, lr: float, std: float | None = None, *, at: int = ap.V3_EGO_SIZE,
    count: int | None = None,
) -> Learner:  # fmt: skip
    """A driver with `at` ego inputs, with the critic and input scales of a trainer state, as a
    learner whose policy and critic take `count` more (all there are, by default) but ignore
    them. `std` replaces the state's action noise."""
    count = ap.EGO_SIZE - at if count is None else count
    tree, _ = read_state(state)
    old = tree["driver"]
    with np.load(driver) as f:
        pi = {k[3:]: f[k] for k in f.files if k.startswith("pi/")}
    vf = {k: np.array(v) for k, v in old["vf"].items()}
    mean, dev = (np.array(old["norm"][k]) for k in ("mean", "std"))
    params = {
        "pi": ap.add_casts(pi, at, count),
        "vf": ap.add_casts(vf, at, count),
        "log_std": np.array(old["log_std"]) if std is None else np.full(3, np.log(std), np.float32),
    }
    norm = (np.insert(mean, [at] * count, 0.5), np.insert(dev, [at] * count, 0.25))
    learner = Learner(tree_map(mx.array, params), tuple(map(mx.array, norm)), lr)
    learner.m = tree_map(mx.zeros_like, learner.params)
    learner.v = tree_map(mx.zeros_like, learner.params)
    return learner


class Rollout:
    """What one learner lived through: padded blocks on the GPU and which rows of them count."""

    def __init__(self, steps: int, slots: int):
        self.blocks: list[tuple] = []
        self.rows: list[np.ndarray] = []
        self.at: list[np.ndarray] = []
        self.size = 0
        self.value = np.zeros((steps + 1, slots), np.float32)
        self.bootstrap = np.zeros((steps, slots), np.float32)
        self.cut: list[tuple] = []

    def add(self, t: int, rows: np.ndarray, block: tuple) -> None:
        self.blocks.append(block)
        self.rows.append(rows + t * self.value.shape[1])
        self.at.append(self.size + np.arange(len(rows)))
        self.size += len(block[0])


class Trainer:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.dir = RUNS / args.run
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta = {
            "iteration": 0, "steps": 0, "seconds": 0.0, "pool": {r: [] for r in ROLES},
            "best": {r: None for r in ROLES},
        }  # fmt: skip
        last = self.dir / "last.npz"
        source = last if last.exists() else args.init
        if source:
            self.load(source)
            for r, names in self.meta["pool"].items():
                origin = args.defender_init if r == "defender" and args.defender_init else source
                for n in names:
                    copy = self.dir / "snapshots" / n
                    if not copy.exists():
                        copy.parent.mkdir(exist_ok=True)
                        copy.hardlink_to(origin.parent / "snapshots" / n)
        else:
            self.learners = {
                r: Learner.fresh(args.start, r, args.seed, args.std[r], args.lr) for r in ROLES
            }
        self.start_env()
        if not source:
            brain, role = self.env.brain, self.env.role
            obs, priv = self.env._obs, self.env.privileged()
            for r, k in ROLES.items():
                mine = (brain >= 0) & (role == k)
                self.learners[r].calibrate(obs[mine], priv[mine])
            self.snapshot()
        self.draw_pool()

    def start_env(self) -> None:
        a = self.args
        reward = ArenaReward(
            defend_time=a.defend_time,
            defend_approach=a.defend_approach,
            foul=a.foul,
            hit=a.hit,
            proximity=a.proximity,
        )
        cfg = ArenaConfig(
            lineup_weights=tuple(a.lineups), defender_knows_goal=a.knows_goal, reward=reward
        )
        self.env = ArenaEnv(a.worlds, cfg, threads=a.threads)
        share = lambda mine: (mine, *((1.0 - mine) / POOL,) * POOL)  # noqa: E731
        self.env.set_brains(
            primary=share(a.primary_share),
            driver=share(a.driver_share),
            defender=share(a.defender_share),
        )
        self.env.reset(a.seed * 1_000_003 + self.meta["iteration"])

    # --- checkpoints

    def load(self, path: Path) -> None:
        tree, self.meta = read_state(path)
        opt = self.meta["optimizer"]
        branching = path.parent != self.dir
        if branching:
            self.meta["best"] = dict.fromkeys(ROLES)
            if self.args.defender_init:
                other, meta = read_state(self.args.defender_init)
                tree["defender"], opt["defender"] = other["defender"], meta["optimizer"]["defender"]
                self.meta["pool"]["defender"] = meta["pool"]["defender"]
        self.learners = {r: Learner.restore(tree[r], **opt[r]) for r in ROLES}
        if branching and (r := self.args.restart):
            self.learners[r].forget(self.args.seed, self.args.std[r], self.args.lr)
            self.meta["pool"][r] = self.meta["pool"][r][:1]

    def save(self) -> None:
        self.meta["optimizer"] = {
            r: {"lr": k.lr, "updates": k.updates} for r, k in self.learners.items()
        }
        flat = tree_flatten({r: k.state() for r, k in self.learners.items()})
        arrays = {k.replace(".", "/"): np.array(v) for k, v in flat}
        write_npz(self.dir / "last.npz", {**arrays, "meta": json.dumps(self.meta)})

    def snapshot(self) -> dict[str, Path]:
        """Freeze both learners: pool members from now on, and candidates for the final pick."""
        out = {}
        for r, learner in self.learners.items():
            path = self.dir / "snapshots" / f"{r}_{self.meta['iteration']:05d}.npz"
            learner.export(path, iteration=self.meta["iteration"], steps=self.meta["steps"])
            pool = self.meta["pool"][r]
            if path.name not in pool and not (pool and r == self.args.freeze):
                pool.append(path.name)
            out[r] = path
        return out

    def draw_pool(self) -> None:
        """One recent checkpoint, the rest from anywhere in the history (the first is version 1)."""
        rng = np.random.default_rng((self.args.seed, self.meta["iteration"], 7))
        self.pool = {}
        for r in ROLES:
            names = self.meta["pool"][r]
            picks = [names[-1], *rng.choice(names, POOL - 1)]
            self.pool[r] = [Frozen.load(self.dir / "snapshots" / n) for n in picks]

    # --- one iteration

    def rollout(self) -> tuple[dict[str, Rollout], tuple, list, float]:
        a, T = self.args, self.args.horizon
        slots = a.worlds * MAX_ROBOTS
        rng = np.random.default_rng((a.seed, self.meta["iteration"]))
        rolls = {r: Rollout(T, slots) for r in ROLES}
        reward = np.zeros((T, slots), np.float32)
        terminated, truncated = np.zeros((T, slots), bool), np.zeros((T, slots), bool)
        episodes = []
        sim_s = 0.0
        env = self.env
        for t in range(T + 1):
            started = time.perf_counter()
            priv = env.privileged().reshape(slots, PRIV_SIZE)
            sim_s += time.perf_counter() - started
            obs = env._obs.reshape(slots, ARENA_OBS_SIZE)
            brain, role = env.brain.reshape(-1).copy(), env.role.reshape(-1)
            actions = np.zeros((slots, 3), np.float32)
            jobs = []
            for r, k in ROLES.items():
                mine = np.flatnonzero((brain == 0) & (role == k))
                if len(mine):
                    learner, p = self.learners[r], padded(mine)
                    o, h = mx.array(obs[p]), mx.array(priv[p])
                    mu, value = act_and_value(learner.params, learner.norm, o, h)
                    noise = mx.array(rng.standard_normal((len(p), 3), np.float32))
                    action = mu + noise * mx.exp(learner.params["log_std"])
                    jobs.append((r, mine, action, value))
                    if t < T:
                        rolls[r].add(t, mine, (o, h, action, mu))
                if t == T:
                    continue
                for b, member in enumerate(self.pool[r], start=1):
                    theirs = np.flatnonzero((brain == b) & (role == k))
                    if len(theirs):
                        q = mx.array(obs[padded(theirs)])
                        jobs.append((None, theirs, act_frozen(member.net, member.norm, q), None))
            mx.eval([j[2:] for j in jobs if j[3] is not None], [j[2] for j in jobs])
            for r, rows, action, value in jobs:
                actions[rows] = np.array(action)[: len(rows)]
                if r:
                    rolls[r].value[t, rows] = np.array(value)[: len(rows)]
            if t == T:
                break
            started = time.perf_counter()
            _, rew, term, trunc, info = env.step(actions.reshape(a.worlds, MAX_ROBOTS, 3))
            sim_s += time.perf_counter() - started
            reward[t] = np.clip(rew.reshape(-1), -REWARD_LIMIT, REWARD_LIMIT) * REWARD_SCALE
            terminated[t], truncated[t] = term.reshape(-1), trunc.reshape(-1)
            episodes.append(info["episodes"].copy())
            cut = np.flatnonzero(truncated[t] & (brain == 0))
            if len(cut):
                final = info["final_obs"].reshape(slots, -1)
                hidden = info["final_privileged"].reshape(slots, -1)
                was_defender = final[cut, OBS_ROLE + 1] > 0.5
                for r, k in ROLES.items():
                    rows = cut[was_defender == bool(k)]
                    if len(rows):
                        rolls[r].cut.append((np.full(len(rows), t), rows, final[rows], hidden[rows]))  # noqa: E501 # fmt: skip
        for r, roll in rolls.items():
            if roll.cut:
                ts, rows, final, hidden = (np.concatenate(c) for c in zip(*roll.cut, strict=True))
                p = padded(np.arange(len(rows)))
                learner = self.learners[r]
                _, v = act_and_value(
                    learner.params, learner.norm, mx.array(final[p]), mx.array(hidden[p])
                )
                roll.bootstrap[ts, rows] = np.array(v)[: len(rows)]
        return rolls, (reward, terminated, truncated), episodes, sim_s

    def learn(self, r: str, roll: Rollout, outcome: tuple) -> dict:
        a, learner = self.args, self.learners[r]
        adv = advantages(outcome[0], roll.value, *outcome[1:], roll.bootstrap, a.gamma, a.lam)
        rows, at = np.concatenate(roll.rows), np.concatenate(roll.at)
        adv, value = adv.reshape(-1)[rows], roll.value[:-1].reshape(-1)[rows]
        ret = adv + value
        scaled = np.zeros((2, roll.size), np.float32)
        scaled[0, at] = (adv - adv.mean()) / (adv.std() + 1e-6)
        scaled[1, at] = ret
        obs, priv, action, mu = (mx.concatenate(c) for c in zip(*roll.blocks, strict=True))
        logp = log_prob(mu, learner.params["log_std"], action)
        data = (obs, priv, action, logp, mx.array(scaled[0]), mx.array(scaled[1]))
        mx.eval(data)
        rng = np.random.default_rng((a.seed, self.meta["iteration"], ROLES[r], 1))
        size = min(a.batch[r], len(at))
        warm = self.meta["iteration"] < a.critic_warmup
        rates = (mx.array(3e-4 if warm else learner.lr), mx.array(0.0 if warm else learner.lr))
        floor, entropy = mx.array(float(np.log(a.min_std))), mx.array(a.entropy)
        kls, vls = [], []
        for _ in range(a.epochs):
            order = rng.permutation(at)
            kls.append([])
            for b in range(len(at) // size):
                pick = mx.array(order[b * size : (b + 1) * size].astype(np.uint32))
                learner.updates += 1
                learner.params, learner.m, learner.v, (vl, kl) = update(
                    learner.params, learner.m, learner.v, mx.array(float(learner.updates)),
                    *rates, entropy, floor, learner.norm, tuple(d[pick] for d in data),
                )  # fmt: skip
                mx.eval(learner.params, learner.m, learner.v, vl, kl)
                kls[-1].append(kl.item())
                vls.append(vl.item())
        kl = float(np.mean(kls[-1]))
        if not warm:
            if kl > 1.5 * a.kl:
                learner.lr = max(learner.lr / 1.3, 1e-5)
            elif kl < a.kl / 1.5:
                learner.lr = min(learner.lr * 1.3, a.lr_max)
        return {
            "n": len(at), "kl": kl, "lr": learner.lr, "value_loss": float(np.mean(vls)),
            "explained": float(1.0 - np.var(ret - value) / max(np.var(ret), 1e-9)),
            "std": float(np.exp(np.array(learner.params["log_std"])).mean()),
        }  # fmt: skip

    def iterate(self) -> dict:
        rolls, outcome, episodes, sim_s = self.rollout()
        rolled = time.perf_counter()
        record = {
            r: self.learn(r, roll, outcome)
            for r, roll in rolls.items()
            if roll.size and r != self.args.freeze
        }
        record["learn_s"] = time.perf_counter() - rolled
        record["sim_s"] = sim_s
        self.meta["steps"] += sum(len(x) for k in rolls.values() for x in k.rows)
        self.meta["iteration"] += 1
        e = np.concatenate(episodes)
        e = e[e["brain"][:, 0] == 0]
        ok = e["outcome"] == Outcome.ARRIVED
        record["episodes"] = len(e)
        record["arrived"] = {
            k.name.lower(): [int(ok[e["lineup"] == k].sum()), int((e["lineup"] == k).sum())]
            for k in Lineup
            if (e["lineup"] == k).any()
        }
        d = (e["role"] == Role.DEFENDER) & (e["brain"] == 0)
        if d.any():
            duel = (e["lineup"] == Lineup.DUEL) & (e["brain"][:, 1] == 0)
            record["duel_vs_learner"] = [int(ok[duel].sum()), int(duel.sum())]
            record["defence"] = {
                k: float(e[k][d].mean()) for k in ("ret", "fouls", "hit_cost", "crashes", "travel")
            }
        return record

    # --- validation

    def validate(self) -> dict:
        a = self.args
        paths = self.snapshot()
        first = self.dir / "snapshots"
        me, foe = (partial(lambda f, _: Frozen.load(f), paths[r]) for r in ROLES)
        old_driver, old_defender = (
            partial(lambda f, _: Frozen.load(f), first / self.meta["pool"][r][0]) for r in ROLES
        )
        n = a.eval_episodes

        def play(driver, lineup, opponents=(), count=n):
            seeds = seeds_for("validation", lineup, SELECTION_OFFSET + count)[-count:]
            return run_worlds(driver, lineup, seeds, opponents=opponents, threads=a.threads)

        fixed = (BUILT_IN["baseline"], old_defender)
        arrived, rows = {}, []
        for k in DRIVER_LINEUPS:
            e = play(me, k, fixed)
            arrived[k.name.lower()] = float((e["outcome"] == Outcome.ARRIVED).mean())
            rows.append(e)
        total = summarize(np.concatenate(rows))
        result = {
            "driver": {
                **arrived,
                "score": float(np.mean(list(arrived.values()))),
                **{k: total[k] for k in ("crashed", "timed_out", "hard_hit", "hit_cost")},
            }
        }
        duels = {
            "self": play(me, Lineup.DUEL, (foe,)),
            "baseline": play(BUILT_IN["baseline"], Lineup.DUEL, (foe,)),
            "v1": play(old_driver, Lineup.DUEL, (foe,)),
        }
        result["defender"] = {
            **{f"{k}_arrives": float((e["outcome"] == 1).mean()) for k, e in duels.items()},
            "fouls": float(np.mean([e["fouls"][:, 1].mean() for e in duels.values()])),
            "score": float(np.mean([duels[k]["ret"][:, 1].mean() for k in ("baseline", "v1")])),
        }
        if a.sparring:
            fixed_defender = partial(lambda f, _: Frozen.load(f), a.sparring)
            e = play(me, Lineup.DUEL, (fixed_defender,))
            result["driver"]["sparring"] = float((e["outcome"] == Outcome.ARRIVED).mean())
        for r in ROLES:
            best = self.meta["best"][r]
            if best is None or result[r]["score"] > best["score"]:
                self.meta["best"][r] = {"score": result[r]["score"], "file": paths[r].name}
        return result

    def log(self, record: dict) -> None:
        keys = ("iteration", "steps", "seconds")
        with (self.dir / "log.jsonl").open("a") as fh:
            fh.write(json.dumps({**{k: self.meta[k] for k in keys}, **record}) + "\n")

    def run(self) -> None:
        a = self.args
        begin = mark = time.perf_counter()
        stop = begin + 60 * a.minutes
        next_eval, next_save = begin + 60 * a.eval_minutes, begin + 60
        self.log({"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}})
        pooled: list[dict] = []
        while True:
            record = self.iterate()
            now = time.perf_counter()
            self.meta["seconds"] += now - mark
            record["iter_s"], mark = now - mark, now
            self.log(record)
            pooled.append(record)
            if self.meta["iteration"] % a.pool_every == 0:
                self.draw_pool()
            finished = now >= stop
            if now >= next_eval or finished:
                result = self.validate()
                now = time.perf_counter()
                self.meta["seconds"] += now - mark
                mark = now
                next_eval = now + 60 * a.eval_minutes
                self.log({"validation": result})
                self.report(pooled, result)
                pooled = []
            if now >= next_save or finished:
                self.save()
                next_save = now + 60
                while (used := swap_used_mb()) > SWAP_LIMIT_MB and not finished:
                    print(f"paused: {used:.0f} MB of swap in use", flush=True)
                    time.sleep(30)
                    mark = time.perf_counter()
            if finished:
                break
        with (RUNS / "wall_clock.jsonl").open("a") as fh:
            entry = {"run": a.run, "seconds": time.perf_counter() - begin, "args": vars(a)}
            fh.write(json.dumps(entry, default=str) + "\n")

    def report(self, pooled: list[dict], result: dict) -> None:
        def rate(pairs):
            got, n = np.sum([p for p in pairs if p], 0) if any(pairs) else (0, 0)
            return f"{100 * got / max(n, 1):.0f}"

        names = [k.name.lower() for k in DRIVER_LINEUPS]
        last = pooled[-1]
        print(
            f"{self.meta['seconds'] / 60:5.1f} min {self.meta['steps'] / 1e6:6.1f}M it "
            f"{np.mean([r['iter_s'] for r in pooled]):.2f}s sim {last['sim_s']:.2f} "
            f"learn {last['learn_s']:.2f} | train "
            + " ".join(f"{k[:4]} {rate([r['arrived'].get(k) for r in pooled])}" for k in names)
            + f" learner-duel {rate([r.get('duel_vs_learner') for r in pooled])}",
        )
        for r in ROLES:
            if r in last:
                s = last[r]
                print(
                    f"   {r:8s} n {s['n']} kl {s['kl']:.4f} lr {s['lr']:.1e} ev "
                    f"{s['explained']:.2f} std {s['std']:.2f} | val "
                    + " ".join(f"{k[:8]} {v:.3f}" for k, v in result[r].items())
                )
        defence = [r["defence"] for r in pooled if "defence" in r]
        if defence:
            mean = {k: np.mean([d[k] for d in defence]) for k in defence[0]}
            print("   defence " + " ".join(f"{k} {v:.2f}" for k, v in mean.items()), flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", default="main", help="folder name; an existing run resumes")
    p.add_argument("--start", type=Path, default=v1.DEFAULT_CHECKPOINT, help="version 1 policy")
    p.add_argument("--init", type=Path, help="last.npz of another run that a new run continues")
    p.add_argument("--defender-init", type=Path, help="with --init: take the defender from here")
    p.add_argument(
        "--restart", choices=tuple(ROLES), help="with --init: begin this policy again from nothing"
    )
    p.add_argument("--freeze", choices=tuple(ROLES), help="do not train this one")
    p.add_argument("--minutes", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--worlds", type=int, default=2560)
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument(
        "--driver-batch",
        type=int,
        default=16384,
        help="an M3 Max logged two GPU lockups within 12 minutes at 32768 and none in two hours "
        "at 16384",
    )
    p.add_argument("--defender-batch", type=int, default=8192)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lr-max", type=float, default=1e-3)
    p.add_argument("--kl", type=float, default=0.012)
    p.add_argument("--entropy", type=float, default=0.002)
    p.add_argument("--start-std", type=float, default=0.25)
    p.add_argument("--defender-start-std", type=float, default=0.5)
    p.add_argument("--min-std", type=float, default=0.2)
    p.add_argument("--critic-warmup", type=int, default=30, help="iterations before policies move")
    p.add_argument(
        "--lineups",
        type=float,
        nargs=len(Lineup),
        default=(0.06, 0.10, 0.07, 0.08, 0.06, 0.12, 0.20, 0.16, 0.15, 0.0),
        help="sampling weight per line-up",
    )
    p.add_argument("--primary-share", type=float, default=0.94, help="rest goes to checkpoints")
    p.add_argument("--driver-share", type=float, default=0.75)
    p.add_argument("--defender-share", type=float, default=0.6)
    p.add_argument(
        "--defend-time",
        type=float,
        default=0.15,
        help="what delaying the mark earns a defender per decision. At the arena's own 0.05 an "
        "idle defender earns more than one that tries, and learners settle on idling",
    )
    p.add_argument("--defend-approach", type=float, default=0.3, help="per metre")
    p.add_argument("--hit", type=float, default=0.8, help="per (m/s)^2")
    p.add_argument(
        "--proximity",
        type=float,
        default=-0.05,
        help="per decision in touch. At the arena's 0.5 and -0.02 a driver brushes past one parked "
        "robot in five",
    )
    p.add_argument(
        "--foul",
        type=float,
        default=-18.0,
        help="each. At -14 the defender fouled 1.6 times in the average episode it won; "
        "at -25 it gave up defending",
    )
    p.add_argument(
        "--knows-goal",
        type=float,
        default=0.3,
        help="share of brain defenders told their mark's target; validation never tells them",
    )
    p.add_argument("--pool-every", type=int, default=20, help="iterations between pool draws")
    p.add_argument("--eval-minutes", type=float, default=6.0)
    p.add_argument("--eval-episodes", type=int, default=300, help="per line-up")
    p.add_argument("--sparring", type=Path, help="a defender to measure every driver against")
    p.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    a = p.parse_args(argv)
    a.batch = {"driver": a.driver_batch, "defender": a.defender_batch}
    a.std = {"driver": a.start_std, "defender": a.defender_start_std}
    return a


def main() -> None:
    Trainer(parse_args()).run()


if __name__ == "__main__":
    gpu_lock.require()
    main()
