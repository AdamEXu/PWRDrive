"""How far the 2D simulator is from MuJoCo, measured again from nothing.

    uv run python -m pwrdrive.sim2d.parity                       # both tables
    uv run python -m pwrdrive.sim2d.parity --folder DIR          # keeps the MuJoCo runs in DIR
    uv run python -m pwrdrive.sim2d.parity --fit-bump            # fits the bump model again
    uv run python -m pwrdrive.sim2d.parity --speed

`--update` also writes what `tests/test_sim2d_mujoco_parity.py` holds the simulator to.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ...workers import WorkerPool, add_memory_options
from . import closed_loop, fixture, speed, table
from .mujoco_ref import reference
from .new import run_new, run_trainer
from .old import run_arena, run_sim2d
from .scenarios import cases

BEFORE = (("the numpy Sim2D as it was", run_sim2d), ("the trainers' kernel as it was", run_arena))


def _split(run, todo, ref, pool, parts):
    """`run` over the cases in `parts` processes."""
    cuts = np.array_split(np.arange(len(todo)), parts)
    jobs = [pool.submit(run, [todo[i] for i in c], {k: v[c] for k, v in ref.items()}) for c in cuts]
    return lambda: {k: np.concatenate([j.result()[k] for j in jobs]) for k in jobs[0].result()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--folder", type=Path, help="where MuJoCo runs are kept and looked for")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--fit-bump", action="store_true")
    p.add_argument("--speed", action="store_true")
    p.add_argument("--update", action="store_true")
    add_memory_options(p)
    a = p.parse_args()
    if a.fit_bump:
        from .fit_bump import fit, write

        write(found := fit(a.folder))
        print(found)
        return
    if a.speed:
        speed.main()
        return
    todo = cases("test")
    ref = reference("test", todo, a.folder, a.workers)
    print("Median / 95th percentile of the error against MuJoCo, 0.5, 1, 2 and 4 s in.\n")
    with WorkerPool(a.workers) as pool:
        before = [(name, _split(run, todo, ref, pool, 6)) for name, run in BEFORE]
        trainer = _split(run_trainer, todo, ref, pool, 6)
        for name, result in before:
            print(f"## {name}\n\n{table.markdown(table.rows(todo, ref, result()))}", flush=True)
        now = table.rows(todo, ref, run_new(todo, ref))
        print(f"## now: BumperSim\n\n{table.markdown(now)}", flush=True)
        print('## now: the trainers\' kernel, ArenaConfig(physics="mujoco")\n\n'
              + table.markdown(table.rows(todo, ref, trainer())), flush=True)  # fmt: skip
    print("## closed loop\n\n" + closed_loop.markdown(closed_loop.compare(workers=a.workers)))
    if a.update:
        fixture.write(ref, now)


if __name__ == "__main__":
    main()
