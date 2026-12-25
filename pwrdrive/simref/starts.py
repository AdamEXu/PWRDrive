"""Does every scenario start with its robots and balls clear of the field and of other robots?"""

from __future__ import annotations

import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from multiprocessing import get_context

import mujoco

from pwrdrive.config.models import ConfigError

from .behaviours import ALL
from .behaviours.base import LENGTH, SPLITS, WIDTH
from .mujoco_sim import MujocoSim
from .scenario import Scenario

DEEP = 0.003  # m, what resting on something may sink in
HARMLESS = {("ball", "ball"), ("field", "field")}


def overlaps(sim: MujocoSim, s: Scenario) -> list[str]:
    at = [(f"robot {i}", r.pose) for i, r in enumerate(s.robots)]
    at += [(f"ball {k}", b) for k, b in enumerate(s.balls)]
    out = [
        f"{name} off the field"
        for name, p in at
        if not (0.0 < p[0] < LENGTH and 0.0 < p[1] < WIDTH)
    ]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sim.start(s)
    except (ConfigError, ValueError) as e:
        return [*out, f"does not start: {e}"]
    core = sim.sim
    m, d = core.model, core._data
    # Starting lets the robots settle, which pushes one out of what it was put in.
    for i in range(len(s.robots)):
        q = core._qpos_adr[i]
        d.qpos[q : q + 7] = core._home_qpos[q : q + 7]
    mujoco.mj_forward(m, d)
    balls = {int(m.body(f"fuel{k}").id): k for k in range(core.fuel.pool_size)}
    robots = {int(m.body(f"robot{i}").id): i for i in range(len(s.robots))}

    def who(geom):
        body = int(m.geom_bodyid[geom])
        if body in balls:
            return "ball", f"ball {balls[body]}"
        if body in robots:
            return "robot", f"robot {robots[body]}"
        return "field", m.geom(geom).name

    deepest = {}
    for c in d.contact[: d.ncon]:
        (a, one), (b, other) = sorted((who(c.geom1), who(c.geom2)))
        if c.dist < -DEEP and (a, b) not in HARMLESS and "carpet" not in (one, other):
            pair = f"{one} and {other}"
            deepest[pair] = max(deepest.get(pair, 0.0), -c.dist)
    return out + [f"{pair} overlap by {far:.3f} m" for pair, far in deepest.items()]


_sim = cache(MujocoSim)


def _look(job) -> list[str]:
    name, condition, split, runs = job
    scenarios = [s for s in ALL[name].scenarios(split, runs) if s.condition == condition]
    found = [(s, overlaps(_sim(), s)) for s in scenarios]
    return [f"{name}, {condition}, seed {s.seed}: {'; '.join(bad)}" for s, bad in found if bad]


def bad_starts(names, runs: int | None = None, procs: int = 2) -> list[str]:
    jobs = [
        (n, c, split, runs or ALL[n].runs)
        for n in sorted(names, key=lambda n: -(runs or ALL[n].runs))
        for c in ALL[n].conditions
        for split in SPLITS
    ]
    with ProcessPoolExecutor(procs, get_context("spawn")) as pool:
        return [line for rows in pool.map(_look, jobs) for line in rows]
