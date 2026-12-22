"""How often the learned driver crashes on a field, among human-like robots.

    uv run python -m pwrdrive.dash_sim.measure --game 2026 --episodes 1000

Plays matches as version 3's test does (`human_compare`'s mixed condition: half of them with a
robot defending the driver, a tenth of the others broken down) on "validation" seeds.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace

from pwrdrive.learned_driving.arena_config import HUMAN_MATCH, ArenaConfig, ArenaRandomization
from pwrdrive.learned_driving.arena_eval import run_worlds, summarize
from pwrdrive.learned_driving.config import seeds_for
from pwrdrive.learned_driving.human_config import game

from .world import DEFAULT_DRIVER

FIRST_SEED = 50_000


def measure(
    game_name: str, episodes: int, controller: str, threads: int, quiet: bool = True
) -> dict[str, float]:
    """`quiet` as in the live simulator: the driver sees without noise, commands come on time."""
    g = game(game_name)
    rand = ArenaRandomization()
    if quiet:
        rand = replace(
            rand,
            other_pos_sigma=(0.0, 0.0),
            other_vel_sigma=(0.0, 0.0),
            dropout_start=(0.0, 0.0),
            command_jitter=(0, 0),
        )
    config = ArenaConfig(
        field_path=g.field_path,
        human_game=game_name,
        human_defended=0.5,
        human_parked=0.1,
        randomization=rand,
    )
    seeds = seeds_for("validation", HUMAN_MATCH, FIRST_SEED + episodes)[FIRST_SEED:]
    return summarize(run_worlds(controller, HUMAN_MATCH, seeds, config=config, threads=threads))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--game", default="2026")
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--controller", default=str(DEFAULT_DRIVER), help="a .npz or 'baseline'")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--noisy", action="store_true", help="sensing noise as in training")
    args = p.parse_args()
    start = time.perf_counter()
    s = measure(args.game, args.episodes, args.controller, args.threads, not args.noisy)
    print(
        f"game {args.game}, {'noisy' if args.noisy else 'quiet'}, {s['episodes']} episodes: "
        f"arrived {100 * s['arrived']:.1f}%, "
        f"crashed {100 * s['crashed']:.1f}%, timed out {100 * s['timed_out']:.1f}% "
        f"({time.perf_counter() - start:.0f} s)"
    )


if __name__ == "__main__":
    main()
