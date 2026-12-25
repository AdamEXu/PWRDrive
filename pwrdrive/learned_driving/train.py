"""Train the tap-to-drive policy with PPO, in chunks that resume where the last one stopped.

    uv run python -m pwrdrive.learned_driving.train --run main --minutes 9

Simulation runs on the CPU (numba), the network on the GPU (MLX, so macOS only). The critic
sees the simulator's true state, which only exists in training; the policy sees nothing but
observations. Curriculum stages end on an arrival rate or a step cap. Checkpoints are chosen
on validation seeds that start beyond those the evaluation command uses by default.
"""

from __future__ import annotations

if __name__ == "__main__":
    from . import gpu_lock

    gpu_lock.require()

import argparse
import io
import json
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from . import mirror
from .config import MAX_OTHERS, TRAIN_RUNS, EnvConfig, Outcome, Scenario, seeds_for
from .env import DEFAULT_THREADS, DriveEnv
from .evaluate import run_episodes, summarize
from .field import DEFAULT_FIELD
from .policy import (
    EGO_SIZE,
    OTHER_SIZE,
    LearnedPolicy,
    Memory,
    encounter,
    forward,
    init_net,
    normalize,
)

RUNS = TRAIN_RUNS
OPEN_FIELD = DEFAULT_FIELD.with_name("open.toml")
REWARD_SCALE = 0.1
# Inputs that never vary in an early stage, such as obstacle vectors on the open field, must
# not turn into huge values when a later stage moves them.
STD_FLOOR = 0.1
SELECTION_OFFSET = 10_000  # past the seeds `evaluate` reports on


@dataclass(frozen=True, slots=True)
class Stage:
    name: str
    field: Path
    weights: tuple[float, ...]  # per Scenario
    until: float  # arrival rate that ends the stage
    max_steps: float


STAGES = (
    Stage("open", OPEN_FIELD, (1, 0, 0, 0, 0, 0), 0.95, 20e6),
    Stage("structures", DEFAULT_FIELD, (1, 0, 0, 0, 0, 0), 0.90, 30e6),
    Stage("robots", DEFAULT_FIELD, (0.2, 0.3, 0.3, 0.2, 0, 0), 0.80, 80e6),
    Stage("full", DEFAULT_FIELD, (0.06, 0.12, 0.17, 0.22, 0.21, 0.22), 2.0, np.inf),
)

PRIV_EGO = 19
PRIV_OTHER = 28


def privileged(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The critic's extra inputs: (N, PRIV_EGO) and (N, MAX_OTHERS, PRIV_OTHER)."""
    ego = np.column_stack(
        [
            s["path"] / 5,
            (s["wx"] - s["x"]) / 5,
            (s["wy"] - s["y"]) / 5,
            np.cos(s["az"] + s["yaw"][:, None]),
            np.sin(s["az"] + s["yaw"][:, None]),
            s["tau"],
            s["steer_k"],
            s["delay"],
            s["cof"],
            s["droop"],
            s["gain"],
            s["pos_sigma"],
            s["drop_p"],
        ]
    )
    col = lambda name: s[name][:, None]  # noqa: E731
    kind = s["okind"]
    other = np.stack(
        [
            np.arange(MAX_OTHERS) < col("n"),
            (s["ox"] - col("x")) / 5,
            (s["oy"] - col("y")) / 5,
            (s["ovx"] - col("vx")) / 4,
            (s["ovy"] - col("vy")) / 4,
            s["ovx"] / 4,
            s["ovy"] / 4,
            (s["ogx"] - col("x")) / 5,
            (s["ogy"] - col("y")) / 5,
            (s["owx"] - s["ox"]) / 5,
            (s["owy"] - s["oy"]) / 5,
            *(kind == k for k in range(4)),
            s["oyields"],
            s["ohalf"],
            s["ospeed"] / 4,
            s["owait"],
        ],
        -1,
    )
    close = encounter(
        s["ox"] - col("x"), s["oy"] - col("y"), s["ovx"] - col("vx"), s["ovy"] - col("vy")
    )
    other = np.concatenate((other, close), -1) * other[:, :, :1]
    return ego.astype(np.float32), other.astype(np.float32)


def gae(reward, value, done, last_value, gamma, lam):
    adv = np.zeros_like(reward)
    run = np.zeros_like(last_value)
    nxt = last_value
    for t in range(len(reward) - 1, -1, -1):
        live = 1.0 - done[t]
        run = reward[t] + gamma * nxt * live - value[t] + gamma * lam * live * run
        adv[t] = run
        nxt = value[t]
    return adv


def losses(params, batch, entropy):
    ego, others, priv_others, action, old_logp, adv, ret = batch
    pi, vf = params["pi"], params["vf"]
    mean = forward(mx, pi, ego[:, :EGO_SIZE], others)
    logp = log_prob(mean, params["log_std"], action)
    log_ratio = logp - old_logp
    ratio = mx.exp(log_ratio)
    surrogate = mx.minimum(ratio * adv, mx.clip(ratio, 0.8, 1.2) * adv).mean()
    value = forward(mx, vf, ego, priv_others)[:, 0]
    value_loss = mx.square(value - ret).mean()
    # Actions are clipped by the environment, so a mean beyond 1 has no gradient of its own.
    beyond = mx.square(mx.maximum(mx.abs(mean) - 1.0, 0.0)).sum(-1).mean()
    loss = -surrogate + value_loss + 0.01 * beyond - entropy * params["log_std"].sum()
    return loss, (value_loss, (ratio - 1.0 - log_ratio).mean())


def log_prob(mean, log_std, action):
    return (-0.5 * mx.square((action - mean) * mx.exp(-log_std)) - log_std).sum(-1)


@mx.compile
def update(params, m, v, t, lr, entropy, min_log_std, batch):
    (_, stats), g = mx.value_and_grad(losses)(params, batch, entropy)
    norm = mx.sqrt(sum(mx.square(x).sum() for _, x in tree_flatten(g)))
    scale = mx.minimum(1.0, 1.0 / (norm + 1e-6))
    m = tree_map(lambda a, b: 0.9 * a + 0.1 * scale * b, m, g)
    v = tree_map(lambda a, b: 0.999 * a + 0.001 * mx.square(scale * b), v, g)
    c1, c2 = 1 - 0.9**t, 1 - 0.999**t
    params = tree_map(lambda p, a, b: p - lr * (a / c1) / (mx.sqrt(b / c2) + 1e-5), params, m, v)
    params["log_std"] = mx.clip(params["log_std"], min_log_std, 0.0)
    return params, m, v, stats


@mx.compile
def act_and_value(params, ego, others, priv_others):
    return (
        forward(mx, params["pi"], ego[:, :EGO_SIZE], others),
        forward(mx, params["vf"], ego, priv_others)[:, 0],
    )


class Normalizer:
    def __init__(self, size: int):
        self.count, self.mean, self.var = 1.0, np.zeros(size), np.ones(size)

    def add(self, x: np.ndarray) -> None:
        n, mean, var = len(x), x.mean(0, dtype=np.float64), x.var(0, dtype=np.float64)
        total = self.count + n
        d = mean - self.mean
        self.var = (self.var * self.count + var * n + d * d * self.count * n / total) / total
        self.mean += d * n / total
        # Capped so the statistics follow the curriculum instead of freezing on stage one.
        self.count = min(total, 2e7)

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        return self.mean.astype(np.float32), np.sqrt(self.var + STD_FLOOR**2).astype(np.float32)


class Trainer:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.dir = RUNS / args.run
        self.dir.mkdir(parents=True, exist_ok=True)
        self.norm = Normalizer(EGO_SIZE + PRIV_EGO)
        self.meta = {
            "iteration": 0, "steps": 0, "stage": 0, "stage_steps": 0, "updates": 0,
            "seconds": 0.0, "lr": args.lr, "best": -1.0, "arrival": 0.0,
        }  # fmt: skip
        last = self.dir / "last.npz"
        source = last if last.exists() else args.init
        if source:
            self.load(source, resume=source == last)
        else:
            rng = np.random.default_rng(args.seed)
            self.params = tree_map(
                mx.array,
                {
                    "pi": init_net(rng, EGO_SIZE, OTHER_SIZE, 3, 0.01),
                    "vf": init_net(rng, EGO_SIZE + PRIV_EGO, PRIV_OTHER, 1, 1.0),
                    "log_std": np.full(3, -0.5, np.float32),
                },
            )
            self.m = tree_map(mx.zeros_like, self.params)
            self.v = tree_map(mx.zeros_like, self.params)
        self.start_env()

    def load(self, path: Path, resume: bool) -> None:
        with np.load(path) as f:
            meta = json.loads(str(f["meta"]))
            tree = tree_unflatten(
                [(k.replace("/", "."), mx.array(f[k])) for k in f.files if k[:4] != "meta"]
            )
        self.params = {k: tree[k] for k in ("pi", "vf", "log_std")}
        self.m, self.v = tree["m"], tree["v"]
        self.norm.mean = np.array(tree["norm"]["mean"], np.float64)
        self.norm.var = np.array(tree["norm"]["std"], np.float64) ** 2 - STD_FLOOR**2
        self.norm.count = meta["norm_count"]
        self.meta = meta if resume else {**meta, "best": -1.0}

    def save(self, name: str) -> None:
        mean, std = self.norm.arrays()
        tree = {**self.params, "m": self.m, "v": self.v, "norm": {"mean": mean, "std": std}}
        flat = {k.replace(".", "/"): np.asarray(v) for k, v in tree_flatten(tree)}
        meta = json.dumps({**self.meta, "norm_count": self.norm.count})
        data = io.BytesIO()
        np.savez(data, meta=meta, **flat)
        mirror.put(self.dir / f"{name}.npz", data.getvalue())

    @property
    def stage(self) -> Stage:
        return STAGES[self.meta["stage"]]

    def start_env(self) -> None:
        a = self.args
        cfg = EnvConfig(field_path=self.stage.field, scenario_weights=self.stage.weights)
        self.env = DriveEnv(a.envs, cfg, threads=a.threads)
        self.obs = self.env.reset(a.seed * 1_000_003 + self.meta["iteration"])
        self.memory = Memory(a.envs)
        self.seen = self.observe()

    def observe(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ego, others = self.memory(self.obs)
        priv, priv_others = privileged(self.env.state)
        return np.concatenate((ego, priv), 1), others, priv_others

    def iterate(self) -> dict:
        a, T, N = self.args, self.args.horizon, self.args.envs
        mean, std = self.norm.arrays()
        mean, std = mx.array(mean), mx.array(std)
        rng = np.random.default_rng((a.seed, self.meta["iteration"]))
        sigma = np.exp(np.array(self.params["log_std"]))
        noise = rng.standard_normal((T, N, 3), np.float32) * sigma
        store: list[list] = []
        raw_ego = []
        reward, done = np.zeros((T, N), np.float32), np.zeros((T, N), np.float32)
        episodes = []
        started = time.perf_counter()
        for t in range(T):
            ego, others, priv_others = self.seen
            x = normalize(mx, mx.array(ego), mean, std)
            o, po = mx.array(others), mx.array(priv_others)
            mu, value = act_and_value(self.params, x, o, po)
            action = mu + mx.array(noise[t])
            mx.eval(action, value)
            self.obs, r, term, _, info = self.env.step(np.array(action))
            self.seen = self.observe()
            reward[t], done[t] = r * REWARD_SCALE, term
            episodes.append(info["episodes"][["scenario", "outcome", "ret", "tick"]].copy())
            store.append([x, o, po, action, value, mu])
            if t % 8 == 0:
                raw_ego.append(ego)
        ego, others, priv_others = self.seen
        x = normalize(mx, mx.array(ego), mean, std)
        _, last = act_and_value(self.params, x, mx.array(others), mx.array(priv_others))
        last_value = np.array(last)
        sim_s = time.perf_counter() - started

        x, o, po, action, value, mu = (mx.concatenate(c) for c in zip(*store, strict=True))
        logp = log_prob(mu, self.params["log_std"], action)
        val = np.array(value).reshape(T, N)
        adv = gae(reward, val, done, last_value, a.gamma, a.lam)
        ret = mx.array((adv + val).reshape(-1))
        adv = mx.array(((adv - adv.mean()) / (adv.std() + 1e-6)).reshape(-1))
        data = (x, o, po, action, logp, adv, ret)
        mx.eval(data)
        kls, vls = [], []
        size = T * N // a.minibatches
        lr, entropy = mx.array(self.meta["lr"]), mx.array(a.entropy)
        min_log_std = mx.array(float(np.log(a.min_std)))
        for _ in range(a.epochs):
            order = mx.array(rng.permutation(T * N).astype(np.uint32))
            for b in range(a.minibatches):
                pick = order[b * size : (b + 1) * size]
                self.meta["updates"] += 1
                self.params, self.m, self.v, (vl, kl) = update(
                    self.params, self.m, self.v, mx.array(float(self.meta["updates"])),
                    lr, entropy, min_log_std, tuple(d[pick] for d in data),
                )  # fmt: skip
                mx.eval(self.params, self.m, self.v, vl, kl)
                kls.append(kl.item())
                vls.append(vl.item())
        self.norm.add(np.concatenate(raw_ego))

        kl = float(np.mean(kls[-a.minibatches :]))
        if kl > 1.5 * a.kl:
            self.meta["lr"] = max(self.meta["lr"] / 1.3, 1e-5)
        elif kl < a.kl / 1.5:
            self.meta["lr"] = min(self.meta["lr"] * 1.3, a.lr_max)
        eps = np.concatenate(episodes)
        out = eps["outcome"]
        for key in ("steps", "stage_steps"):
            self.meta[key] += T * N
        self.meta["iteration"] += 1
        return {
            "stage": self.stage.name,
            "episodes": len(eps),
            "arrived": float((out == Outcome.ARRIVED).mean()),
            "timed_out": float((out == Outcome.TIMED_OUT).mean()),
            "return": float(eps["ret"].mean()),
            "kl": kl,
            "lr": self.meta["lr"],
            "value_loss": float(np.mean(vls)),
            "std": [round(float(s), 3) for s in sigma],
            "sim_s": sim_s,
        }

    def advance_stage(self, arrived: float) -> None:
        m = self.meta
        m["arrival"] += 0.1 * (arrived - m["arrival"])
        if m["arrival"] >= self.stage.until or m["stage_steps"] >= self.stage.max_steps:
            print(f"stage {self.stage.name} done: arrival {m['arrival']:.3f}", flush=True)
            m.update(stage=m["stage"] + 1, stage_steps=0, arrival=0.0)
            self.start_env()

    def validate(self) -> dict[str, float]:
        self.save("last")
        n = self.args.eval_episodes
        kinds = np.repeat(np.array(Scenario), n)
        seeds = np.concatenate(
            [seeds_for("validation", s, SELECTION_OFFSET + n)[-n:] for s in Scenario]
        )
        s = run_episodes(
            lambda _: LearnedPolicy(self.dir / "last.npz"), kinds, seeds, threads=self.args.threads
        )
        result = {k.name.lower(): float((s["outcome"][kinds == k] == 1).mean()) for k in Scenario}
        total = summarize(s)
        for k in ("arrived", "hit_structure", "hit_robot", "timed_out", "return_mean"):
            result["all" if k == "arrived" else k] = total[k]
        if result["all"] > self.meta["best"]:
            self.meta["best"] = result["all"]
            self.save("best")
        return result

    def log(self, record: dict) -> None:
        keys = ("iteration", "steps", "seconds")
        with (self.dir / "log.jsonl").open("a") as fh:
            fh.write(json.dumps({**{k: self.meta[k] for k in keys}, **record}) + "\n")

    def run(self) -> None:
        a = self.args
        begin = mark = time.perf_counter()
        next_eval = begin + 60 * a.eval_minutes
        stop = begin + 60 * a.minutes
        while True:
            record = self.iterate()
            now = time.perf_counter()
            self.meta["seconds"] += now - mark
            record["iter_s"], mark = now - mark, now
            self.log(record)
            stage = self.meta["stage"]
            self.advance_stage(record["arrived"])
            finished = now >= stop
            if now >= next_eval or finished or self.meta["stage"] != stage:
                result = self.validate()
                now = time.perf_counter()
                self.meta["seconds"] += now - mark
                mark = now
                next_eval = now + 60 * a.eval_minutes
                self.log({"stage": record["stage"], "validation": result})
                self.save("last")
                print(
                    f"{self.meta['seconds'] / 60:5.1f} min {self.meta['steps'] / 1e6:6.1f}M "
                    f"{record['stage']:10s} train {record['arrived']:.3f} "
                    f"ret {record['return']:6.2f} std {record['std']} lr {record['lr']:.1e} "
                    f"kl {record['kl']:.4f} vl {record['value_loss']:.4f} "
                    f"it {record['iter_s']:.2f}s sim {record['sim_s']:.2f}s | val "
                    + " ".join(f"{k[:8]} {v:.3f}" for k, v in result.items()),
                    flush=True,
                )
            if finished:
                break
        with (RUNS / "wall_clock.jsonl").open("a") as fh:
            entry = {"run": a.run, "seconds": time.perf_counter() - begin, "args": vars(a)}
            fh.write(json.dumps(entry, default=str) + "\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", default="main", help="folder name; an existing run resumes")
    p.add_argument("--init", type=Path, help="checkpoint a new run starts from")
    p.add_argument("--minutes", type=float, default=9.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--lr-max", type=float, default=2e-3)
    p.add_argument("--kl", type=float, default=0.015)
    p.add_argument("--entropy", type=float, default=0.002)
    p.add_argument(
        "--min-std",
        type=float,
        default=0.25,
        help="floor on exploration noise; without it the easy stages use it all up and the "
        "policy barely learns to avoid robots",
    )
    p.add_argument("--eval-minutes", type=float, default=1.5)
    p.add_argument("--eval-episodes", type=int, default=400, help="per scenario")
    p.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    return p.parse_args()


def main() -> None:
    Trainer(parse_args()).run()


if __name__ == "__main__":
    main()
