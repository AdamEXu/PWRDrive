"""Why the safety filter turns trips of a driver into timeouts: plays the driver alone and
behind the filter on the same seeds, logs what the filter did at every decision, and sorts each
trip the filter turned into a timeout by what held it up.

    uv run python -m pwrdrive.learned_driving.handoff_audit --episodes 1000
    uv run python -m pwrdrive.learned_driving.handoff_audit --set clear_s=0.5 --tag clear05

Seeds come from the "validation" block from `--first-seed` on, which no eval reports on.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from dataclasses import fields, replace
from pathlib import Path

import numpy as np

from .arena import ArenaEnv
from .arena_config import HUMAN_MATCH, MAX_ROBOTS
from .arena_kernel import OBS_HINT
from .config import TICK, Outcome, seeds_for
from .eval_v5 import config as eval_config
from .eval_v5 import flags
from .field import REPO_ROOT
from .geometry import in_lane_box
from .kernel import OBS_TARGET_YAW
from .shield import FALLBACK, LIGHT, NONE, STOPPED, ShieldConfig
from .shield_eval import make

OUT = REPO_ROOT / "runs" / "learned_driving" / "shield_handoff"
FIRST_SEED = 600_000
PRESETS = {"default": ShieldConfig(), "light": LIGHT}
LOG = ("kind", "escalated", "fallback", "unsafe", "cause", "gap", "path", "x", "y", "speed",
       "foe_gap", "mate_gap", "mate_target", "yaw_err", "omega", "dev", "dev_w")  # fmt: skip


def play(controller: str, game_name: str, cfg, seeds, threads: int, shield: ShieldConfig | None):
    env = ArenaEnv(len(seeds), cfg, split="validation", autoreset=False, threads=threads)
    c = make(controller, shield, game_name)(env.spec)
    seen = {}
    if hasattr(c, "shield"):
        inner = c.inner

        class Capture:
            def act(self, obs, active):
                seen["raw"] = inner.act(obs, active)
                return seen["raw"]

        c.inner = Capture()
    obs = env.reset(seeds=seeds, lineups=HUMAN_MATCH)
    n = len(seeds)
    steps = int(math.ceil(cfg.timeout_s / cfg.decision_dt)) + 2
    log = {k: np.full((n, steps), np.nan) for k in LOG}
    actions = np.zeros((n, MAX_ROBOTS, 3), np.float32)
    active = np.ones(n, bool)
    t = 0
    S = env.state
    while active.any():
        o = obs[:, 0]
        actions[:, 0] = c.act(o, active)
        rows = np.flatnonzero(active)
        if "raw" in seen and t < steps:
            d = actions[rows, 0] - seen["raw"][rows]
            log["dev"][rows, t] = np.hypot(d[:, 0], d[:, 1])
            log["dev_w"][rows, t] = np.abs(d[:, 2])
        st = getattr(getattr(c, "shield", None), "states", None)
        if st is not None and len(st) == n and t < steps:
            log["kind"][rows, t] = st["kind"][rows]
            log["escalated"][rows, t] = st["escalated"][rows] > 0
            log["fallback"][rows, t] = st["fallback"][rows] > 0
            log["unsafe"][rows, t] = st["unsafe"][rows]
            log["cause"][rows, t] = st["cause"][rows]
            log["gap"][rows, t] = st["gap"][rows]
        if t < steps:
            log["path"][rows, t] = o[rows, OBS_HINT + 3] * 10.0
            log["yaw_err"][rows, t] = np.degrees(
                np.arctan2(o[rows, OBS_TARGET_YAW + 1], o[rows, OBS_TARGET_YAW])
            )
            log["omega"][rows, t] = S["w"][rows, 0]
            log["x"][rows, t] = S["x"][rows, 0]
            log["y"][rows, t] = S["y"][rows, 0]
            log["speed"][rows, t] = np.hypot(S["vx"][rows, 0], S["vy"][rows, 0])
            d = np.hypot(S["x"][rows, 1:] - S["x"][rows, :1], S["y"][rows, 1:] - S["y"][rows, :1])
            d = d - S["half"][rows, :1] - S["half"][rows, 1:]
            live = np.arange(1, MAX_ROBOTS)[None, :] <= S["n"][rows, None] - 1
            foe = (S["team"][rows, 1:] != S["team"][rows, :1]) & live
            mate = (S["team"][rows, 1:] == S["team"][rows, :1]) & live
            log["foe_gap"][rows, t] = np.where(foe, d, np.inf).min(1)
            log["mate_gap"][rows, t] = np.where(mate, d, np.inf).min(1)
            tx, ty = S["tx"][rows, 0], S["ty"][rows, 0]
            dm = np.hypot(S["x"][rows, 1:] - tx[:, None], S["y"][rows, 1:] - ty[:, None])
            log["mate_target"][rows, t] = np.where(mate, dm, np.inf).min(1)
        obs, *_ = env.step(actions)
        t += 1
        active = env.state["outcome"] == 0
    return env.records(), c, log, env.field.arrays


def _runs(mask: np.ndarray) -> int:
    m = np.nan_to_num(mask).astype(bool)
    return int((m[1:] & ~m[:-1]).sum() + m[0])


def classify(F, log: dict, i: int, dt: float) -> dict:
    """What held trip `i` up: the share of it the planner drove, how often it was handed over,
    where it ended and what was near it then."""
    T = int(np.sum(np.isfinite(log["path"][i])))
    esc = np.nan_to_num(log["escalated"][i, :T]) > 0
    fb = np.nan_to_num(log["fallback"][i, :T]) > 0
    kind = np.nan_to_num(log["kind"][i, :T])
    path = log["path"][i, :T]
    least = np.minimum.accumulate(path)
    stalled_at = int(np.argmax(path <= least[-1] + 0.3))
    tail = slice(stalled_at, T)
    x, y = log["x"][i, :T], log["y"][i, :T]
    in_trench = np.array([any(in_lane_box(F, k, a, b) for k in range(F.lane.shape[0]))
                          for a, b in zip(x, y, strict=True)])  # fmt: skip
    near_trench = np.zeros(T, bool)
    for k in range(F.lane.shape[0]):
        b = F.lane[k]
        near_trench |= (x > b[4] - 1.0) & (x < b[6] + 1.0) & (y > b[5] - 1.0) & (y < b[7] + 1.0)
    foe = log["foe_gap"][i, :T]
    mate_target = log["mate_target"][i, :T]
    r = {
        "seconds": T * dt,
        "path_left": float(path[-1]),
        "stalled_s": (T - stalled_at) * dt,
        "planner_share": float(np.mean(esc | fb)) if T else 0.0,
        "planner_tail_share": float(np.mean((esc | fb)[tail])) if stalled_at < T else 0.0,
        "escalations": _runs(esc),
        "stopped_tail_share": float(np.mean(kind[tail] == STOPPED)) if stalled_at < T else 0.0,
        "overridden_tail_share": float(np.mean((kind[tail] != NONE) & (kind[tail] != FALLBACK)))
        if stalled_at < T
        else 0.0,
        "trench_tail_share": float(np.mean(in_trench[tail] | near_trench[tail])),
        "in_trench_tail_share": float(np.mean(in_trench[tail])),
        "foe_contact_tail_share": float(np.mean(foe[tail] < 0.05)),
        "mate_on_target": bool(np.nanmin(mate_target[tail]) < 0.7) if stalled_at < T else False,
        "speed_tail": float(np.nanmean(log["speed"][i, tail])),
        "unsafe_tail_share": float(np.mean(np.nan_to_num(log["unsafe"][i, tail]))),
    }
    return r


def cause_of(r: dict) -> str:
    if r["mate_on_target"]:
        return "teammate on target"
    if r["foe_contact_tail_share"] > 0.5:
        return "pinned by opponent"
    where = "trench" if r["trench_tail_share"] > 0.5 else "open"
    if r["planner_tail_share"] > 0.5:
        return f"planner drove, {where}"
    if r["stopped_tail_share"] > 0.3:
        return f"stopped, {where}"
    if r["overridden_tail_share"] > 0.3:
        return f"overridden, {where}"
    if r["stalled_s"] < 2.0:
        return f"slow, still moving, {where}"
    return f"driver stalled, {where}"


def rates(e: np.ndarray) -> dict:
    f = flags(e)
    return {k: float(f[k].mean()) for k in ("foul", "partner_hard", "crashed")} | {
        "trench_touch": float(f["lane_touch"][f["trench"]].mean()) if f["trench"].any() else 0.0
    }


def overrides(items: list[str]) -> dict:
    out = {}
    types = {f.name: f.type for f in fields(ShieldConfig)}
    for item in items:
        k, _, v = item.partition("=")
        if k not in types:
            raise SystemExit(f"no ShieldConfig field {k!r}")
        out[k] = v.lower() in ("1", "true", "yes") if types[k] in (bool, "bool") else float(v)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--game", default="2026")
    p.add_argument("--driver", default="v5")
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--first-seed", type=int, default=FIRST_SEED)
    p.add_argument("--trench-targets", type=float, default=None)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--config", choices=tuple(PRESETS), default="default")
    p.add_argument("--set", nargs="*", default=[], help="ShieldConfig field=value")
    p.add_argument("--tag", default="base")
    p.add_argument("--out", type=Path, default=OUT / "audit")
    args = p.parse_args()
    kw = {} if args.trench_targets is None else {"trench_targets": args.trench_targets}
    cfg = eval_config(args.game, **kw)
    seeds = seeds_for("validation", HUMAN_MATCH, args.first_seed + args.episodes)[args.first_seed :]
    shield = replace(PRESETS[args.config], **overrides(args.set))
    args.out.mkdir(parents=True, exist_ok=True)
    base_file = args.out / f"plain_{args.driver}_{args.game}_{args.first_seed}_{args.episodes}.npz"
    started = time.perf_counter()
    if base_file.exists():
        plain = np.load(base_file)["e"]
    else:
        plain, _, plain_log, _ = play(args.driver, args.game, cfg, seeds, args.threads, None)
        np.savez_compressed(base_file, e=plain, **plain_log)
    e, c, log, F = play(f"{args.driver}+shield", args.game, cfg, seeds, args.threads, shield)
    np.savez_compressed(args.out / f"{args.tag}_log.npz", e=e, **log)
    dt = cfg.decision_dt
    reach = plain["path0"][:, 0] < 1e8
    a_to = plain["outcome"] == Outcome.TIMED_OUT
    b_to = e["outcome"] == Outcome.TIMED_OUT
    added = np.flatnonzero(b_to & ~a_to & reach)
    removed = np.flatnonzero(a_to & ~b_to & reach)
    rows = {int(i): classify(F, log, i, dt) for i in added}
    causes = Counter(cause_of(r) for r in rows.values())
    both = (plain["outcome"] == Outcome.ARRIVED) & (e["outcome"] == Outcome.ARRIVED)
    d = (e["tick"][both] - plain["tick"][both]) * TICK
    summary = {
        "tag": args.tag,
        "config": args.config,
        "set": args.set,
        "game": args.game,
        "episodes": len(seeds),
        "arrived_plain": float((plain["outcome"][reach] == Outcome.ARRIVED).mean()),
        "arrived": float((e["outcome"][reach] == Outcome.ARRIVED).mean()),
        "timed_out": float(b_to.mean()),
        "structure": float((e["outcome"] == Outcome.HIT_STRUCTURE).mean()),
        "structure_plain": float((plain["outcome"] == Outcome.HIT_STRUCTURE).mean()),
        **{f"{k}_plain": v for k, v in rates(plain).items()},
        **rates(e),
        "touched": float((np.nan_to_num(log["kind"]) > 0).any(1).mean()),
        "stepped": float(np.nanmean(np.where(np.isfinite(log["kind"]), log["kind"] > 0, np.nan))),
        "added": len(added),
        "removed": len(removed),
        "time_added_median": float(np.median(d)) if len(d) else math.nan,
        "time_added_mean": float(np.mean(d)) if len(d) else math.nan,
        "causes": dict(causes.most_common()),
        "seconds": time.perf_counter() - started,
    }
    print(json.dumps(summary, indent=1))
    (args.out / f"{args.tag}.json").write_text(json.dumps(
        {"summary": summary, "trips": rows, "seeds": [int(seeds[0]), len(seeds)]}, indent=1
    ) + "\n")  # fmt: skip


if __name__ == "__main__":
    main()
