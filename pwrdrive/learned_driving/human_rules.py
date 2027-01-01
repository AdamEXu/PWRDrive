"""Close approaches that a game's defence rules forbid, counted in tracks.

    uv run python -m pwrdrive.learned_driving.human_rules

Positions cannot prove contact, let alone a foul. Counted is a "close approach": centres within
`CLOSE` of each other while one of the game's protected zones applies to the pair. Touching robots
have centres 0.75 to 1.2 m apart. "Out of step" is the same count for drives replayed out of step
with each other: what would happen if nobody reacted to anybody.
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from ..workers import WorkerPool, add_memory_options
from .human_config import WHO, game
from .human_data.clean import DT, MIN_ROBOTS, PROCESSED, load_tracks, runs
from .human_data.segments import SHIFTS, Match, label, match_of
from .human_data.split import load

CLOSE = 1.1  # m
REACH = 0.45  # m from a robot's centre to its bumpers
MIN_SAMPLES = 3


def inside(m: Match, g, z: int, owner_red: bool) -> np.ndarray:
    """(robot, sample): whose bumpers are in zone `z` of one alliance."""
    row = g.rules.zones[z]
    sides = row[4 : 4 + 3 * int(row[3])].reshape(-1, 3)
    p = m.pos
    if owner_red:
        length, width = g.field.arrays.length, g.field.arrays.width
        p = np.stack((length - p[..., 0], p[..., 1] if g.mirrored else width - p[..., 1]), -1)
    with np.errstate(invalid="ignore"):
        return (p @ sides[:, :2].T <= sides[:, 2] + REACH).all(-1)


def forbidden(m: Match, g) -> tuple[np.ndarray, np.ndarray]:
    """(red, blue, sample): pairs that must not touch because a zone protects one of them, and by
    zone (zone, red, blue, sample)."""
    n = m.pos.shape[1]
    left = g.teleop[1] - np.arange(n) * DT
    by_zone = np.zeros((len(g.rules.zones), 3, 3, n), bool)
    for z, row in enumerate(g.rules.zones):
        when = (left >= row[1]) & (left < row[2])
        who = WHO[int(row[0])]
        for red in (False, True):
            there = inside(m, g, z, red)
            r, b = there[:3, None], there[None, 3:]
            mine, other = (r, b) if red else (b, r)
            hit = {"target": mine, "visitor": other, "either": mine | other}[who]
            by_zone[z] |= np.broadcast_to(hit, (3, 3, n)) & when
    return by_zone.any(0), by_zone


def at_home(m: Match, g) -> np.ndarray:
    """(robot, sample): in a zone of its own alliance that protects it at that time."""
    n = m.pos.shape[1]
    left = g.teleop[1] - np.arange(n) * DT
    out = np.zeros((6, n), bool)
    for z, row in enumerate(g.rules.zones):
        when = (left >= row[1]) & (left < row[2])
        for red, mine in ((True, slice(0, 3)), (False, slice(3, 6))):
            out[mine] |= inside(m, g, z, red)[mine] & when
    return out


def close(m: Match) -> np.ndarray:
    """(red, blue, sample): opponents at touching distance."""
    with np.errstate(invalid="ignore"):
        gap = np.hypot(*np.moveaxis(m.pos[:3, None] - m.pos[None, 3:], -1, 0))
    out = gap < CLOSE
    out[..., : m.first] = out[..., m.last :] = False
    return out


def count(where: np.ndarray) -> tuple[float, float]:
    """(stretches, seconds)."""
    found = [b - a for pair in where.reshape(-1, where.shape[-1]) for a, b in runs(pair)]
    found = [k for k in found if k >= MIN_SAMPLES]
    return len(found), sum(found) * DT


def event_counts(event: str, split: str = "development", root: str = str(PROCESSED)) -> dict:
    tracks = load_tracks(event, split, Path(root))
    g = game(event[:4])
    names = ("near", "near_zone", "near_chance", "near_zone_chance", *g.rules.names)
    total = {name: np.zeros(2) for name in names}
    defend, matches, exposed = np.zeros(2), 0, np.zeros(2)
    for i in np.flatnonzero(tracks.usable.sum(1) >= MIN_ROBOTS):
        matches += 1
        for shift in (0, *SHIFTS):
            m = match_of(tracks, i, shift)
            near = close(m)
            barred, by_zone = forbidden(m, g)
            tag = "_chance" if shift else ""
            share = 1 / len(SHIFTS) if shift else 1
            total["near" + tag] += share * np.array(count(near))
            total["near_zone" + tag] += share * np.array(count(near & barred))
            if shift:
                continue
            for name, zone in zip(g.rules.names, by_zone, strict=True):
                total[name] += count(near & zone)
            safe = at_home(m, g)
            exposed += safe[:, m.first : m.last].sum(), m.known[:, m.first : m.last].sum()
            for row in label(m)["defend"]:
                span = slice(row["start"], row["end"])
                defend += safe[row["other"], span].sum(), row["end"] - row["start"]
    return {"matches": matches, "total": total, "defend": defend, "exposed": exposed}


def season_counts(results: list[dict]) -> dict[str, float]:
    matches = sum(r["matches"] for r in results)
    add = lambda name: sum(r["total"][name] for r in results) / matches  # noqa: E731
    defend, exposed = (sum(r[k] for r in results) for k in ("defend", "exposed"))
    zones = {n: add(n)[0] for n in results[0]["total"] if not n.startswith("near")}
    return {
        "matches": matches,
        "close approaches per match": add("near")[0],
        "in protected places": add("near_zone")[0],
        "in protected places, out of step": add("near_zone_chance")[0],
        "seconds in protected places": add("near_zone")[1],
        "share of close seconds": add("near_zone")[1] / add("near")[1],
        "share of close seconds, out of step": add("near_zone_chance")[1] / add("near_chance")[1],
        "robots' time in own protected places": exposed[0] / exposed[1],
        "the same while being defended": defend[0] / max(defend[1], 1),
        **{f"  {k}": v for k, v in zones.items()},
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--simulated", type=Path, help="folder written by `human_sim --out`")
    p.add_argument("--jobs", type=int, default=3)
    add_memory_options(p)
    args = p.parse_args()
    with WorkerPool(args.jobs) as pool:
        for year in ("2022", "2023", "2024"):
            events = [e for e in load("development") if e.startswith(year)]
            columns = {"real": season_counts(list(pool.map(event_counts, events)))}
            if args.simulated and (args.simulated / "tracks" / f"{year}sim.npz").exists():
                measure = partial(
                    event_counts, split=args.simulated.name, root=str(args.simulated.parent)
                )
                columns["simulated"] = season_counts(list(pool.map(measure, [f"{year}sim"])))
            print(f"{year:40}" + "".join(f"{c:>12}" for c in columns))
            for k in columns["real"]:
                print(f"  {k:38}" + "".join(f"{c[k]:12.3f}" for c in columns.values()))


if __name__ == "__main__":
    main()
