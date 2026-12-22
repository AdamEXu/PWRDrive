"""Play full matches between six human-like robots and write them like the real recordings.

    uv run python -m pwrdrive.learned_driving.human_sim --game 2023 --matches 200 --seed 1 \\
        --out runs/learned_driving/human_sim/judge

Writes <out>/tracks/<year>sim.npz, which `human_data.clean.load_tracks("2023sim", out.name,
root=out.parent)` reads like a real event, and <out>/tracks/<year>sim.levels.json with each
robot's skill level by its made-up team name. The same arguments give the same file.

The tracks are seen through what is known of the real recorder: a tag somewhere on the robot, a
position every 0.1 s that jitters by a centimetre or two and is rounded to 0.01 ft, and short
gaps. They then go through the same cleaning. --exact leaves the recorder out.

Robots stand still before driver control starts, because autonomous driving is not modelled.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numba as nb
import numpy as np

from . import arena_kernel as ak
from .arena_config import MAX_ROBOTS, ArenaConfig, Behaviour, arena_kernel_config
from .config import TICK
from .contact import CONTACT, MAX_CONTACTS
from .env import thread_limit
from .field import REPO_ROOT
from .geometry import clip, njit, robot_gap, structure_gap
from .human_config import LEVELS, NO_ITINERARIES, HumanConfig, game, human_arrays
from .human_data.clean import DT, drop_jumps, smooth
from .human_kernel import (
    M_BANKED,
    M_SCORES,
    START,
    T_LEVEL,
    _pick_place,
    go_climb,
    human_setup,
    point_in,
)
from .kernel import _mix, _uni

OUT = REPO_ROOT / "runs" / "learned_driving" / "human_sim"
SAMPLE_TICKS = round(DT / TICK)
DECISION_TICKS = ArenaConfig().decision_ticks
SETTLE_TICKS = 25  # driver control starts this long after the simulation does
HUMAN = int(Behaviour.HUMAN)
BRAINS = {"primary": (1.0,), "driver": (1.0,), "defender": (1.0,)}


@dataclass(frozen=True, slots=True)
class Recorder:
    """What a real recording does to a track; see `human_data.clean`."""

    tag_offset: float = 0.3  # m, the farthest a tag sits from the robot's middle
    jitter: float = 0.010  # m per axis from one sample to the next
    drift: float = 0.010  # m per axis, over about a second
    survey: float = 0.10  # m per axis, how far off the field's frame is; drawn per match
    gaps: float = 0.3  # per robot and match
    gap_samples: tuple[float, float] = (9.0, 0.8)  # median and log spread


@njit
def _start(w, F, K, levels, itineraries):
    w.touch[:] = ak.LONG_AGO
    w.stouch[:] = ak.LONG_AGO
    w.brain[:] = -1
    w.mark[:] = -1
    w.friction = ak._draw(w, K, ak.R_FRICTION)
    for j in range(MAX_ROBOTS):
        ak._equip(w, K, j)
        w.half[j] = _uni(w, K.other_half_size[0], K.other_half_size[1])
        w.behaviour[j], w.team[j] = HUMAN, 1 if j < 3 else 0
        for attempt in range(500):
            if attempt < 300:
                x, y = point_in(w, F, K, j, _pick_place(w, K, j, START))
            else:
                x, y = _uni(w, 0.0, F.length), _uni(w, 0.0, F.width)
            free = structure_gap(F, x, y, w.yaw[j], w.half[j]) > 0.03
            for i in range(j):
                gap = robot_gap(x, y, w.yaw[j], w.half[j], w.x[i], w.y[i], w.yaw[i], w.half[i])
                free = free and gap > 0.1
            if free:
                break
        w.x[j], w.y[j] = x, y
        w.n += 1
    for j in range(MAX_ROBOTS):
        human_setup(w, F, K, j, levels[j], itineraries[j])


@nb.njit(parallel=True, cache=True, error_model="numpy")
def _play(S, F, K, seeds, levels, itineraries, climb_ticks, pose, mode):
    """Fill pose (match, robot, sample, 3) with x, y, yaw and mode with what each robot is up to."""
    for q in nb.prange(S.shape[0]):
        w = S[q]
        S[q] = ak._BLANK[0]
        w.rng = _mix(np.uint64(seeds[q]) ^ np.uint64(0x9FB21C651E98DF25))
        w.seed = seeds[q]
        _start(w, F, K, levels[q], itineraries[q])
        cs = np.empty(MAX_CONTACTS, CONTACT)
        V, H = np.empty((MAX_ROBOTS, 4, 2)), np.empty((MAX_ROBOTS, 4, 3))
        work = np.empty((5, 4))
        samples = pose.shape[2]
        total = (samples - 1) * SAMPLE_TICKS
        leaves = np.empty(MAX_ROBOTS)
        for j in range(MAX_ROBOTS):
            leaves[j] = total - _uni(w, climb_ticks[0], climb_ticks[1])
        w.ends = total
        for tick in range(total + 1):
            if tick % SAMPLE_TICKS == 0:
                k = tick // SAMPLE_TICKS
                for j in range(MAX_ROBOTS):
                    pose[q, j, k, 0], pose[q, j, k, 1] = w.x[j], w.y[j]
                    pose[q, j, k, 2] = w.yaw[j]
                    mode[q, j, k] = int(w.hm[j, 0])
            if tick % K.decision_ticks == 0:
                for j in range(MAX_ROBOTS):
                    cx = cy = cw = 0.0
                    if tick >= SETTLE_TICKS:
                        if tick > leaves[j]:
                            leaves[j] = 1e18
                            go_climb(w, F, K, j)
                        cx, cy, cw = human_decide(w, F, K, j)
                    ak._send(w, K, j, cx, cy, clip(cw, -K.max_omega, K.max_omega))
            ak.physics_tick(w, F, K, cs, V, H, work)


@njit
def human_decide(w, F, K, j):
    return ak.decide(w, F, K, j)


def play(
    name: str | Path,
    matches: int,
    seed: int,
    *,
    habits: HumanConfig | None = None,
    itineraries: np.ndarray = NO_ITINERARIES,
    threads: int = 4,
    scored: bool = False,
    trench_capable: bool = True,
) -> dict[str, np.ndarray]:
    """Full matches of the named game: pose (match, robot, sample, 3) on the real match clock,
    mode (see `human_kernel`), level (match, robot) and the robots' half sizes. Red is 0-2.
    With `scored`, robots play by the game's [scoring] and each one's points are returned; without
    `trench_capable`, none of them fits under a trench."""
    g = game(name)
    F = g.field.arrays
    K = arena_kernel_config(
        ArenaConfig(
            field_path=g.field_path,
            pin_limit_s=float(g.rules.pin[0]),
            pin_distance=float(g.rules.pin[1]),
            pin_clear_s=float(g.rules.pin[2]),
            trench_capable=trench_capable,
            other_trench_capable=trench_capable,
        ),
        BRAINS,
        human_arrays(g, habits, itineraries, scored),
    )
    rng = np.random.default_rng([seed, 7])
    seeds = rng.integers(0, 2**63, matches, np.uint64)
    levels = rng.integers(0, 3, (matches, MAX_ROBOTS))
    which = np.full((matches, MAX_ROBOTS), -1)
    if len(itineraries):
        which = rng.integers(0, len(itineraries), (matches, MAX_ROBOTS))
    samples = round(g.teleop[1] / DT) + 1
    before = round(g.teleop[0] / DT) - SETTLE_TICKS // SAMPLE_TICKS
    pose = np.zeros((matches, MAX_ROBOTS, samples - before, 3))
    mode = np.zeros((matches, MAX_ROBOTS, samples - before), np.int8)
    S = np.zeros(matches, ak.WORLD)
    climb = np.array([8.0, 24.0]) / TICK
    with thread_limit(threads):
        _play(S, F, K, seeds, levels, which, climb, pose, mode)
    still = [(0, 0), (0, 0), (before, 0)]
    return {
        "pose": np.pad(pose, [*still, (0, 0)], "edge"),
        "mode": np.pad(mode, still),
        "level": S["ht"][:, :, T_LEVEL].astype(int),
        "half": S["half"],
        "fouls": S["fouls"],
        "itinerary": which,
        "points": S["hm"][:, :, M_BANKED],
        "scores": S["hm"][:, :, M_SCORES],
    }


def record(pose: np.ndarray, rng, recorder: Recorder | None, shift: np.ndarray):
    """One robot's (position, velocity, acceleration, state) as `clean` would give them."""
    n = len(pose)
    xy, ok = pose[:, :2], np.ones(n, bool)
    if recorder is not None:
        away, at = recorder.tag_offset * np.sqrt(rng.random()), rng.uniform(0, 2 * np.pi)
        angle = pose[:, 2] + at
        xy = xy + shift * recorder.survey + away * np.stack((np.cos(angle), np.sin(angle)), -1)
        drift = rng.normal(0, recorder.drift, (n // 10 + 2, 2))
        when = np.arange(n) / 10
        xy = xy + np.stack([np.interp(when, np.arange(len(drift)), d) for d in drift.T], -1)
        xy = xy + rng.normal(0, recorder.jitter / np.sqrt(2), (n, 2))
        xy = np.round(xy / 0.003048) * 0.003048
        median, spread = recorder.gap_samples
        for _ in range(rng.poisson(recorder.gaps)):
            a = rng.integers(0, n)
            ok[a : a + int(median * np.exp(spread * rng.normal()))] = False
    good, cut = drop_jumps(xy, ok)
    return smooth(xy, good, cut)


RECORDERS = {"2024": Recorder(gaps=3.5, gap_samples=(18.0, 0.8))}


def write(name: str, played: dict, seed: int, out: Path, exact: bool = False) -> Path:
    """Save played matches as an event `<year>sim` in the format of `clean`."""
    year = game(name).name[:4]
    event = f"{year}sim"
    recorder = None if exact else RECORDERS.get(year, Recorder())
    pose = played["pose"]
    count, robots, length, _ = pose.shape
    motion = np.zeros((3, count, robots, length, 2), np.int16)
    state = np.zeros((count, robots, length), np.uint8)
    for i in range(count):
        rng = np.random.default_rng([seed, i, 11])
        shift = rng.normal(0, 1, 2)
        for r in range(robots):
            *track, state[i, r] = record(pose[i, r], rng, recorder, shift)
            motion[:, i, r] = np.nan_to_num(np.clip(np.array(track) * 1000, -32000, 32000)).round()
    teams = np.array([[f"sim{6 * i + r}" for r in range(robots)] for i in range(count)])
    path = out / "tracks" / f"{event}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, keys=np.array([f"{event}_qm{i + 1}" for i in range(count)]), teams=teams,
        usable=np.ones((count, robots), bool), state=state, pos_mm=motion[0],
        vel_mmps=motion[1], acc_mmps2=motion[2], registration="{}",
        yaw=pose[..., 2].astype(np.float32), mode=played["mode"], half=played["half"],
    )  # fmt: skip
    levels = {t: LEVELS[k] for t, k in zip(teams.flat, played["level"].flat, strict=True)}
    path.with_suffix(".levels.json").write_text(json.dumps(levels))
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--game", required=True, help="2022, 2023, 2024, 2025 or a game file")
    p.add_argument("--matches", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=OUT / "matches")
    p.add_argument("--exact", action="store_true", help="true positions, no recorder")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--scored", action="store_true", help="play by the game's [scoring]")
    args = p.parse_args()
    played = play(args.game, args.matches, args.seed, threads=args.threads, scored=args.scored)
    print(write(args.game, played, args.seed, args.out, args.exact).resolve())


if __name__ == "__main__":
    main()
