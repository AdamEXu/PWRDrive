"""What simple changes to version 5's command would gain, behind the light filter, against the
same driver unchanged on the same seeds: bounds on what a v6 could gain and what it would cost
in safety, without training one.

    uv run python -m pwrdrive.learned_driving.speed_probe --game 2026 --episodes 8000

"clear" stretches its command to full speed while no robot is within ROBOT_M, the target is
ROBOT_M away or more, the command runs along the route and the bumpers are OBS_GAP_M or more from
every structure; "any" leaves structures to the filter. "dock" hands the last DOCK_FROM_M to a
time-optimal approach once the route's next point is the target and no robot is within
DOCK_CLEAR_M: brake at DOCK_BRAKE of the launch acceleration allowing for the command delay, and
turn to the target heading. Seeds are `miss_audit`'s.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .arena import ArenaEnv
from .arena_config import HUMAN_MATCH, MAX_ROBOTS
from .arena_kernel import OBS_HINT
from .compare import paired
from .config import TICK, seeds_for
from .eval_v5 import config as eval_config
from .eval_v5 import flags
from .kernel import OBS_GAP, OBS_TARGET, OBS_TARGET_YAW, TARGET_SCALE
from .miss_audit import FIRST_SEED, OUT, SPLIT
from .route_eval import median_ci, references
from .shield import NONE
from .shield_eval import make

ROBOT_M = 1.5
OBS_GAP_M = 0.6
ALIGNED = 0.8
MOVING = 0.3
DOCK_FROM_M = 1.5
DOCK_CLEAR_M = 0.5
DOCK_BRAKE = 0.7
DOCK_TURN = 3.0
DOCK_CREEP = 3.0
CLOSE_M = 0.3
STEER_LAG_S = 0.25


class Stretch:
    def __init__(self, inner, state, mode: str):
        self.inner, self.S, self.mode = inner, state, mode
        self.stretched = 0
        self.decisions = 0

    def act(self, obs: np.ndarray, active: np.ndarray) -> np.ndarray:
        a = np.array(self.inner.act(obs, active), np.float32)
        S = self.S
        size = np.hypot(a[:, 0], a[:, 1])
        gap = np.hypot(S["x"][:, 1:] - S["x"][:, :1], S["y"][:, 1:] - S["y"][:, :1])
        gap = gap - S["half"][:, 1:] - S["half"][:, :1]
        live = np.arange(1, MAX_ROBOTS)[None, :] < S["n"][:, None]
        robot = np.where(live, gap, np.inf).min(1)
        target = np.hypot(obs[:, OBS_TARGET], obs[:, OBS_TARGET + 1]) * TARGET_SCALE
        hint = obs[:, OBS_HINT : OBS_HINT + 2]
        along = (a[:, 0] * hint[:, 0] + a[:, 1] * hint[:, 1]) / np.maximum(size, 1e-6)
        ok = active & (size > MOVING) & (robot >= ROBOT_M) & (target >= ROBOT_M)
        ok &= along >= ALIGNED
        if self.mode == "clear":
            ok &= obs[:, OBS_GAP] >= OBS_GAP_M
        a[ok, :2] /= size[ok, None]
        self.stretched += int(ok.sum())
        self.decisions += int(active.sum())
        return a


class Dock:
    def __init__(self, inner, state, max_omega: float):
        self.inner, self.S, self.max_omega = inner, state, max_omega
        self.stretched = 0
        self.decisions = 0
        self.on = np.zeros(0, bool)

    def act(self, obs: np.ndarray, active: np.ndarray) -> np.ndarray:
        a = np.array(self.inner.act(obs, active), np.float32)
        S = self.S
        if len(self.on) != len(obs):
            self.on = np.zeros(len(obs), bool)
        gap = np.hypot(S["x"][:, 1:] - S["x"][:, :1], S["y"][:, 1:] - S["y"][:, :1])
        gap = gap - S["half"][:, 1:] - S["half"][:, :1]
        live = np.arange(1, MAX_ROBOTS)[None, :] < S["n"][:, None]
        robot = np.where(live, gap, np.inf).min(1)
        dx = obs[:, OBS_TARGET] * TARGET_SCALE
        dy = obs[:, OBS_TARGET + 1] * TARGET_SCALE
        d = np.hypot(dx, dy)
        lag = (S["delay"][:, 0] + 0.5 * S["jitter"][:, 0]) * TICK + STEER_LAG_S
        px, py = dx - S["vx"][:, 0] * lag, dy - S["vy"][:, 0] * lag
        ahead = np.hypot(px, py)
        start = (d < DOCK_FROM_M) & (robot >= DOCK_CLEAR_M) & (obs[:, OBS_HINT + 6] > 0.5)
        ok = active & (start | (self.on & (d < DOCK_FROM_M + 0.3) & (robot >= CLOSE_M)))
        self.on = ok
        if ok.any():
            vmax = S["max_speed"][:, 0]
            brake = DOCK_BRAKE * S["plant"][:, 0, 2]
            v = brake * np.sqrt(2.0 * np.maximum(ahead - 0.02, 0.0) / brake)
            v = np.minimum(np.minimum(v, DOCK_CREEP * ahead), vmax)
            ux, uy = px / np.maximum(ahead, 1e-6), py / np.maximum(ahead, 1e-6)
            err = np.arctan2(obs[:, OBS_TARGET_YAW + 1], obs[:, OBS_TARGET_YAW])
            w = np.clip(DOCK_TURN * err, -self.max_omega, self.max_omega) / self.max_omega
            a[ok, 0] = (v * ux / vmax)[ok]
            a[ok, 1] = (v * uy / vmax)[ok]
            a[ok, 2] = w[ok]
        self.stretched += int(ok.sum())
        self.decisions += int(active.sum())
        return a


def play(game_name: str, seeds: np.ndarray, threads: int, mode: str | None):
    cfg = eval_config(game_name)
    env = ArenaEnv(len(seeds), cfg, split=SPLIT, autoreset=False, threads=threads)
    c = make("v5+shield", None, game_name)(env.spec)
    if mode == "dock":
        c.inner = Dock(c.inner, env.state, cfg.max_omega)
    elif mode:
        c.inner = Stretch(c.inner, env.state, mode)
    obs = env.reset(seeds=seeds, lineups=HUMAN_MATCH)
    actions = np.zeros((len(seeds), MAX_ROBOTS, 3), np.float32)
    active = np.ones(len(seeds), bool)
    while active.any():
        actions[:, 0] = c.act(obs[:, 0], active)
        obs, *_ = env.step(actions)
        active = env.state["outcome"] == 0
    stepped = c.counts[:, NONE + 1 :].sum() / max(c.counts.sum(), 1)
    share = c.inner.stretched / max(c.inner.decisions, 1) if mode else 0.0
    return env.records(), float(stepped), share, env.field.arrays


def summary(e, best, stepped, share) -> dict:
    f = flags(e)
    reach = f["reachable"]
    t = e["tick"] * TICK
    done = f["arrived"] & reach
    return {
        "arrived": float(f["arrived"][reach].mean()),
        "structure": float(f["structure"].mean()),
        "crashed": float(f["crashed"].mean()),
        "touched": float(f["touched"].mean()),
        "partner_hard": float(f["partner_hard"].mean()),
        "trench_touch": float(f["lane_touch"][f["trench"]].mean()),
        "ratio_median": median_ci(t[done] / np.maximum(best[done], 1e-3)),
        "time_median": median_ci(t[done]),
        "filter_stepped": stepped,
        "stretched": share,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--game", default="2026")
    p.add_argument("--episodes", type=int, default=8000)
    p.add_argument("--first-seed", type=int, default=FIRST_SEED)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--modes", nargs="+", default=["clear", "any"])
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    seeds = seeds_for(SPLIT, HUMAN_MATCH, args.first_seed + args.episodes)[args.first_seed :]
    started = time.perf_counter()
    base, stepped, _, F = play(args.game, seeds, args.threads, None)
    best = references(F, base)
    out = {"game": args.game, "episodes": len(seeds), "v5+shield": summary(base, best, stepped, 0)}
    for mode in args.modes:
        e, stepped, share = play(args.game, seeds, args.threads, mode)[:3]
        s = summary(e, best, stepped, share)
        a, b = flags(base), flags(e)
        both = a["arrived"] & b["arrived"]
        s["paired_time"] = paired(e["tick"][both] * TICK, base["tick"][both] * TICK)
        s["paired_arrived"] = paired(b["arrived"], a["arrived"])
        s["paired_structure"] = paired(b["structure"], a["structure"])
        s["paired_crashed"] = paired(b["crashed"], a["crashed"])
        out[f"stretched {mode}"] = s
        print(f"{mode}: {time.perf_counter() - started:.0f} s", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"speed_probe_{args.game}_{args.first_seed}_{args.episodes}.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    for k, s in out.items():
        if not isinstance(s, dict):
            continue
        line = (f"{k:18s} arrived {100 * s['arrived']:.2f}% structure {100 * s['structure']:.2f}% "
                f"crashed {100 * s['crashed']:.2f}% touched {100 * s['touched']:.1f}% "
                f"trench touch {100 * s['trench_touch']:.1f}% ratio "
                f"{s['ratio_median'][0]:.3f} [{s['ratio_median'][1]:.3f}, "
                f"{s['ratio_median'][2]:.3f}] filter {100 * s['filter_stepped']:.1f}% "
                f"stretched {100 * s['stretched']:.0f}%")  # fmt: skip
        for name in ("paired_time", "paired_arrived", "paired_structure"):
            if name in s:
                v = s[name]
                line += f" {name} {v['diff']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]"
        print(line)


if __name__ == "__main__":
    main()
