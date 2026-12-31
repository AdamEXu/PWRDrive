"""Turn raw recordings into smooth tracks in the simulator's frame that say what is not known.

    uv run python -m pwrdrive.learned_driving.human_data.clean --split development

Writes processed/<split>/tracks/<event>.npz (read it with `load_tracks`) and one row per match in
processed/<split>/matches.csv. Finished events are skipped on a rerun; --force redoes them.

A recording hides lost tags in three ways besides leaving gaps: it repeats the last position
exactly, it draws a dead straight line to where the tag came back, and it jumps. All three become
"unknown", and so do two robots that were given the same recording. A robot that really stands
still never repeats a position exactly for long, because the recorded positions of parked robots
jitter by 1 to 2 cm.
"""

from __future__ import annotations

import argparse
import csv
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import binary_dilation, binary_erosion, median_filter
from scipy.signal import savgol_filter

from ...workers import WorkerPool, add_memory_options
from . import register
from .download import RAW
from .fields import Season, blocked, season
from .inventory import parse_tracks
from .split import load

PROCESSED = RAW.parent / "processed"
DT = 0.1
UNKNOWN, MEASURED, FILLED = 0, 1, 2

HOLD_SAMPLES = 3  # exact repeats
LINE_SAMPLES = 6
LINE_FT = 0.0211  # second difference left by rounding a straight line to 0.01 ft
MAX_SPEED = 7.0  # m/s between samples; the fastest robots reach about 5.5
SPIKE = 0.25  # m from the median of five samples
ISLAND = 5  # samples; shorter pieces next to a jump are dropped
MAX_FILL = 4  # samples, so gaps of up to half a second
WINDOW = 7  # samples of the local quadratic fit
OUTSIDE = 0.5  # m beyond the field edge

MOVING = 0.5  # m/s
# Share of robots moving, by seconds from the start of teleop, over the 2022 and 2023
# development events, whose recordings begin with the match.
PROFILE_S = (-40, -18.1, -18, -15, -12, -8, -5, -2, 0, 1, 2, 3, 100, 110, 120, 130, 135, 138)
PROFILE = (0.03, 0.03, 0.13, 0.30, 0.32, 0.23, 0.14, 0.07, 0.15, 0.48, 0.59, 0.61, 0.58, 0.52,
           0.38, 0.22, 0.18, 0.10)  # fmt: skip
LIKELY_BONUS = 10.0  # nats for starting with the recording, or ending with it
LIKELY_WITHIN = 20  # samples
MIN_MARGIN = 12.0  # nats by which the start found must beat any other more than 5 s away
MIN_KNOWN = 0.5  # share of teleop a robot must be tracked for
MIN_ROBOTS = 4
MAX_INSIDE = 0.05  # share of samples inside solid structures


def runs(mask: np.ndarray) -> np.ndarray:
    """(first, one past last) of every stretch of True."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    return edges.reshape(-1, 2)


def held(feet: np.ndarray) -> np.ndarray:
    """Samples that repeat the one before, in stretches of HOLD_SAMPLES equal positions or more."""
    out = np.zeros(len(feet), bool)
    for a, b in runs((feet[1:] == feet[:-1]).all(1)):
        if b - a + 1 >= HOLD_SAMPLES:
            out[a + 1 : b + 1] = True
    return out


def drawn(feet: np.ndarray) -> np.ndarray:
    """Samples inside a dead straight, constant-speed stretch: filled in by the recorder."""
    out = np.zeros(len(feet), bool)
    step = np.diff(feet, axis=0)
    straight = (np.abs(np.diff(step, axis=0)) <= LINE_FT).all(1) & (np.abs(step[1:]) > 0).any(1)
    for a, b in runs(straight):
        length = np.hypot(*(feet[b + 1] - feet[a]))
        # A parked robot's jitter is also "straight" now and then, but goes nowhere.
        if b - a + 2 >= LINE_SAMPLES and length > 0.03 * (b - a + 1):
            out[a + 1 : b + 1] = True
    return out


def drop_jumps(xy: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(kept samples, samples right after a jump, across which nothing may be joined)."""
    ok = ok.copy()
    while True:
        at = np.flatnonzero(ok)
        cut = np.zeros(len(ok), bool)
        if len(at) < WINDOW:
            return np.zeros_like(ok), cut
        step, dt = np.hypot(*np.diff(xy[at], axis=0).T), np.diff(at) * DT
        jump = step > MAX_SPEED * np.minimum(dt, 1.0)
        cut[at[1:][jump]] = True
        bounds = np.r_[0, np.flatnonzero(jump) + 1, len(at)]
        sizes = np.diff(bounds)
        if len(sizes) == 1 or sizes.min() >= ISLAND:
            break
        worst = sizes.argmin()
        ok[at[bounds[worst] : bounds[worst + 1]]] = False

    middle = median_filter(xy[at], size=(5, 1), mode="nearest")
    n = np.arange(len(at))
    reach = at[np.minimum(n + 2, len(at) - 1)] - at[np.maximum(n - 2, 0)]
    spike = (np.abs(xy[at] - middle).max(1) > SPIKE) & (reach <= 4)
    ok[at[spike & ~binary_dilation(cut, np.ones(5))[at]]] = False
    return ok, cut


def smooth(xy: np.ndarray, ok: np.ndarray, cut: np.ndarray):
    """(position, velocity, acceleration, state) with short gaps filled."""
    n = len(xy)
    out = np.full((3, n, 2), np.nan)
    state = np.zeros(n, np.uint8)
    at = np.flatnonzero(ok)
    if not len(at):
        return *out, state
    breaks = (np.diff(at) > MAX_FILL + 1) | cut[at[1:]]
    for piece in np.split(at, np.flatnonzero(breaks) + 1):
        a, b = piece[0], piece[-1] + 1
        if b - a < WINDOW or len(piece) < 4:
            continue
        line = np.arange(a, b)
        joined = PchipInterpolator(piece, xy[piece])(line)
        for order in range(3):
            out[order, a:b] = savgol_filter(joined, WINDOW, 2, deriv=order, delta=DT, axis=0)
        state[a:b] = FILLED
        state[piece] = MEASURED
    return *out, state


def moving_counts(xy: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(robots moving, robots known) per sample, from motion over half a second."""
    n = xy.shape[1]
    speed = np.full((len(xy), n), np.nan)
    if n > 5:
        speed[:, 2 : n - 3] = np.hypot(*np.moveaxis(xy[:, 5:] - xy[:, :-5], 2, 0)) / (5 * DT)
        speed[:, 2 : n - 3][~(ok[:, 5:] & ok[:, :-5])] = np.nan
    speed[speed > MAX_SPEED] = np.nan
    return np.nansum(speed > MOVING, 0), np.isfinite(speed).sum(0)


def find_start(
    moving: np.ndarray, known: np.ndarray, teleop_start: float, ends: tuple[float, ...] = ()
) -> tuple[int, float]:
    """(sample at which the match starts, how much better it fits than any other start).

    Compares how many robots move in each second with how many do in a normal match.
    `ends` are the usual seconds from the start of the match to the end of the recording."""
    grid = np.arange(-20, teleop_start + 138, 1.0) - teleop_start
    p = np.interp(grid, PROFILE_S, PROFILE)
    gain_move, gain_still = np.log(p / 0.4), np.log((1 - p) / 0.6)
    n = len(moving)
    pad = 200
    size = n + 2 * pad
    m, k = np.zeros(size), np.zeros(size)
    m[pad : pad + n], k[pad : pad + n] = moving, known
    box = lambda v: np.convolve(v, np.ones(10) / 10, "full")[9:]  # noqa: E731
    m, k = box(m), box(k)
    starts = np.arange(-150, max(n - 900, 1))
    score = np.zeros(len(starts))
    for j, (gm, gs) in enumerate(zip(gain_move, gain_still, strict=True)):
        at = starts + pad - 200 + 10 * j
        inside = (at >= 0) & (at < size)
        score[inside] += m[at[inside]] * gm + (k - m)[at[inside]] * gs
    likely = [0, *(n - 1 - end / DT for end in ends)]
    near = np.any([np.abs(starts - s) <= LIKELY_WITHIN for s in likely], axis=0)
    score += LIKELY_BONUS * near
    best = int(score.argmax())
    far = np.abs(starts - starts[best]) > 50
    margin = float(score[best] - score[far].max()) if far.any() else float("inf")
    return int(starts[best]), margin


def frame_checks(pos: np.ndarray, known: np.ndarray, rules: Season) -> tuple[bool, float, float]:
    """(blue starts on blue's side, share of samples inside solid structures, spread in x)."""
    start = [np.nanmedian(pos[r, :50, 0]) for r in range(6)]
    red, blue = np.nanmean(start[:3]), np.nanmean(start[3:])
    solid = tuple(
        n for n in rules.field.obstacle_names
        if n not in rules.crossable and "post" not in n and "leg" not in n
    )  # fmt: skip
    if not known.any():
        return False, 0.0, 0.0
    inside = blocked(rules, pos[known], 0.0, solid)
    spread = np.ptp(np.percentile(pos[known][:, 0], (10, 90)))
    return not red < blue, float(inside.mean()), float(spread)


@dataclass
class Tracks:
    """One event on a common clock: sample i is i * DT seconds after the match starts.

    Arrays are (match, robot, sample[, 2]) in metres; robots 0-2 are red, 3-5 blue. `state` is
    UNKNOWN, MEASURED or FILLED, and the rest is NaN where it is UNKNOWN."""

    event: str
    keys: np.ndarray
    teams: np.ndarray  # (match, robot)
    usable: np.ndarray  # (match, robot)
    state: np.ndarray
    pos: np.ndarray
    vel: np.ndarray
    acc: np.ndarray

    @property
    def known(self) -> np.ndarray:
        return self.state > 0

    @property
    def acc_ok(self) -> np.ndarray:
        """Where acceleration rests on samples from both sides."""
        half = WINDOW // 2
        return binary_erosion(self.known, np.ones((1, 1, 2 * half + 1)))


def load_tracks(event: str, split: str = "development", root: Path = PROCESSED) -> Tracks:
    with np.load(root / split / "tracks" / f"{event}.npz") as f:
        state = f["state"]
        motion = [np.where(state[..., None] > 0, f[k] / 1000.0, np.nan).astype(np.float32)
                  for k in ("pos_mm", "vel_mmps", "acc_mmps2")]  # fmt: skip
        return Tracks(event, f["keys"], f["teams"], f["usable"], state, *motion)


def trusted(feet: np.ndarray) -> np.ndarray:
    return np.isfinite(feet[:, 0]) & ~held(feet) & ~drawn(feet)


def copied(feet: np.ndarray) -> np.ndarray:
    """Robots whose recording is also another robot's. Whose it really is cannot be told."""
    out = np.zeros(len(feet), bool)
    for i in range(len(feet)):
        for j in range(i):
            seen = np.isfinite(feet[[i, j], :, 0]).all(0)
            if seen.sum() >= 50 and (feet[i, seen] == feet[j, seen]).all(1).mean() > 0.5:
                out[[i, j]] = True
    return out


def clean_event(event: str, split: str, raw: Path = RAW, root: Path = PROCESSED) -> list[dict]:
    warnings.filterwarnings("ignore", "(Mean of empty|All-NaN) slice")
    year = int(event[:4])
    rules = season(year)
    metas = [
        json.loads(line)
        for line in (raw / "metadata" / f"{year}.jsonl").read_text().splitlines()
        if f'"event_key": "{event}"' in line
    ]
    recordings = []
    for meta in metas:
        zebra = json.loads((raw / "zebra" / event / f"{meta['key']}.json").read_bytes())
        times, _, feet = parse_tracks(zebra)
        at = np.round(times / DT).astype(int)
        grid = np.full((6, at[-1] + 1 if len(at) else 1, 2), np.nan)
        grid[: len(feet), at] = feet
        ok = np.stack([trusted(track) for track in grid]) & ~copied(grid)[:, None]
        recordings.append((grid, ok))

    first = [g[r][ok[r].argmax()] for g, ok in recordings for r in (3, 4, 5) if ok[r].any()]
    points = np.concatenate([g[ok] for g, ok in recordings])
    fitted = register.fit(points, np.array(first), rules)

    length = int(round(rules.teleop[1] / DT)) + 1
    low = rules.teleop[0] + 1.0
    play = slice(int(low / DT), int(rules.teleop[1] / DT))
    count = len(metas)
    motion = np.zeros((3, count, 6, length, 2), np.int16)
    state = np.zeros((count, 6, length), np.uint8)
    usable = np.zeros((count, 6), bool)
    rows = []
    for i, (meta, (grid, ok)) in enumerate(zip(metas, recordings, strict=True)):
        xy = register.apply(grid, fitted, rules)
        size = np.array(rules.size)
        ok &= np.nan_to_num(((xy > -OUTSIDE) & (xy < size + OUTSIDE)).all(-1), nan=False)
        start, margin = find_start(*moving_counts(xy, ok), rules.teleop[0], rules.recording_end)
        shifted = np.full((6, length, 2), np.nan)
        kept = np.zeros((6, length), bool)
        a, b = max(start, 0), min(start + length, grid.shape[1])
        shifted[:, a - start : b - start], kept[:, a - start : b - start] = xy[:, a:b], ok[:, a:b]
        jumps = 0
        for r in range(6):
            good, cut = drop_jumps(shifted[r], kept[r])
            jumps += int(cut.sum())
            *track, state[i, r] = smooth(shifted[r], good, cut)
            motion[:, i, r] = np.nan_to_num(np.clip(np.array(track) * 1000, -32000, 32000)).round()
        known = (state[i][:, play] > 0).mean(1)
        seen = np.where((state[i] > 0)[..., None], motion[0, i] / 1000, np.nan)
        sides, inside, spread = frame_checks(seen, state[i] > 0, rules)
        timed = margin >= MIN_MARGIN and b - start >= (rules.teleop[1] - 35) / DT
        sound = sides and inside <= MAX_INSIDE and spread >= rules.min_spread
        usable[i] = timed & sound & (known >= MIN_KNOWN)
        rows.append(
            {
                "key": meta["key"],
                "event": event,
                "year": year,
                "comp_level": meta["comp_level"],
                "start_s": round(start * DT, 1),
                "start_margin": round(min(margin, 999.0), 1),
                "timed": bool(timed),
                "sides_ok": bool(sides),
                "inside_structures": round(inside, 4),
                "spread_x_m": round(spread, 2),
                "recorded_s": round((grid.shape[1] - 1) * DT, 1),
                "usable_robots": int(usable[i].sum()),
                "kept": bool(usable[i].sum() >= MIN_ROBOTS),
                "known_in_teleop": round(float(known.mean()), 4),
                "held_samples": sum(int(held(t).sum()) for t in grid),
                "drawn_samples": sum(int(drawn(t).sum()) for t in grid),
                "unjoined_jumps": jumps,
                **{f"known_{r}": round(float(known[r]), 3) for r in range(6)},
            }
        )
    out = root / split / "tracks" / f"{event}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".part.npz")
    np.savez_compressed(
        partial,
        keys=np.array([m["key"] for m in metas]),
        teams=np.array([m["alliances"]["red"]["team_keys"][:3] + m["alliances"]["blue"]
                        ["team_keys"][:3] for m in metas]),
        usable=usable, state=state, pos_mm=motion[0], vel_mmps=motion[1], acc_mmps2=motion[2],
        registration=json.dumps(fitted),
    )  # fmt: skip
    out.with_suffix(".rows.json").write_text(json.dumps(rows))
    partial.replace(out)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("development", "held_out"), required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    add_memory_options(parser)
    args = parser.parse_args()
    folder = PROCESSED / args.split / "tracks"
    events = load(args.split)
    todo = [e for e in events if args.force or not (folder / f"{e}.npz").exists()]
    with WorkerPool(args.jobs) as pool:
        for event, rows in zip(todo, pool.map(clean_event, todo, [args.split] * len(todo)),
                               strict=True):  # fmt: skip
            kept = sum(r["kept"] for r in rows)
            known = np.mean([r["known_in_teleop"] for r in rows])
            print(f"{event}: kept {kept} of {len(rows)} matches, known {known:.1%}", flush=True)
    rows = [r for e in events for r in json.loads((folder / f"{e}.rows.json").read_text())]
    with (folder.parent / "matches.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
