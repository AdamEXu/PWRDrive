"""Drive the same held-out episodes in PWRDrive's MuJoCo physics and report the gap.

    uv run python -m pwrdrive.learned_driving.mujoco_check --episodes 100
    uv run python -m pwrdrive.learned_driving.mujoco_check --controllers v2 policy retuned \
        --out runs/learned_driving/v2/eval/mujoco
    uv run python -m pwrdrive.learned_driving.mujoco_check --controllers v3 v2 retuned \
        --split held_out_v3 --out runs/learned_driving/v3/eval/mujoco
    uv run python -m pwrdrive.learned_driving.mujoco_check --controllers v3 v3+shield \
        --out runs/learned_driving/shield/mujoco

The robot under test is the real `Sim` robot: four torque-limited modules on a battery, tire
friction under the measured wheel loads, pitch and roll. The other robots, the sensor error,
the structures and the verdict come from the training kernel, so the two runs differ only in
the robot's own physics. Contact ends an episode in both, so MuJoCo never has to resolve one
and its carpet is left bare. The plant is nominal in both; sensor error keeps its training
ranges.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np

from pwrdrive.config.models import Config, FuelConfig, RobotEntry
from pwrdrive.core.sim import Controls, Sim
from pwrdrive.jit_cache import nb

from . import kernel
from .arena import LegacyObserver
from .arena_eval import factory
from .arena_policy import CHECKPOINTS
from .compare import CONTROLLERS, OUT, paired, wilson
from .config import EnvConfig, Randomization, Scenario, seeds_for
from .env import DriveEnv, EnvSpec
from .evaluate import load_controller, summarize
from .geometry import clip
from .human_population import V3
from .kernel import drive_tick, end_decision, plan_others, world_tick, write_obs
from .shield_eval import make as shielded

_FIELD = """
[field]
length = {length}
width = {width}
wall_height = 0.5
carpet_friction = [1.0, 0.005, 0.0001]
[[zones]]
name = "alliance_zone_blue"
rect = [0.0, 0.0, {length}, {width}]
[[zones]]
name = "alliance_zone_red"
rect = [0.0, 0.0, {length}, {width}]
[[hubs]]
name = "hub_blue"
alliance = "blue"
center = [-30.0, -30.0]
half = [0.5, 0.5, 1.5]
[[hubs]]
name = "hub_red"
alliance = "red"
center = [60.0, -30.0]
half = [0.5, 0.5, 1.5]
"""


# These were made for the arena and need its observation.
ARENA_CONTROLLERS = {
    "v2": str(CHECKPOINTS / "driver.npz"),
    "v3": str(V3 / "driver.npz"),
    "v4": str(V3.parent / "v4" / "driver.npz"),
    "v5": str(V3.parent / "v5" / "driver.npz"),
    "control": str(V3 / "control.npz"),
    "retuned": "baseline",
    "v3+shield": shielded("v3+shield"),
    "v5+shield": shielded("v5+shield"),
}


def nominal_plant() -> EnvConfig:
    sensors = ("other_pos_sigma", "other_vel_sigma", "dropout_start", "dropout_seconds")
    full = Randomization()
    plant = replace(Randomization.nominal(), **{n: getattr(full, n) for n in sensors})
    return replace(EnvConfig(), randomization=plant)


@nb.njit(error_model="numpy")
def _begin(S, F):
    plan_others(S[0], F)


@nb.njit(error_model="numpy")
def _kinematic(S, K, cx, cy, cw):
    drive_tick(S[0], K, cx, cy, cw)


@nb.njit(error_model="numpy")
def _world(S, F, K, x0, y0):
    world_tick(S[0], F, K, x0, y0)


@nb.njit(error_model="numpy")
def _end(S, F, K, ax, ay, aw, obs):
    end_decision(S[0], F, K, ax, ay, aw)
    write_obs(S[0], F, K, obs[0])


class MujocoRobot:
    def __init__(self, length: float, width: float):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bare.toml"
            path.write_text(_FIELD.format(length=length, width=width))
            self.sim = Sim(
                Config(
                    field_file=path,
                    fuel=FuelConfig(pool_size=0, depot_count=0, chute_count=0, preload=0),
                    robots=(
                        RobotEntry(name="r0", start_pose=(length / 2, width / 2, 0.0), auton="idle",
                                   control="idle"),
                    ),
                )
            )  # fmt: skip
        self.controls = Controls.zeros(1)

    def reset(self, x: float, y: float, yaw: float) -> None:
        sim = self.sim
        sim.reset(0)
        q, v = sim._qpos_adr[0], sim._qvel_adr[0]
        sim._data.qpos[q : q + 2] = x, y
        sim._data.qpos[q + 3 : q + 7] = math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)
        sim._data.qvel[v : v + 6] = 0.0
        mujoco.mj_forward(sim._model, sim._data)

    def step(self, cx: float, cy: float, cw: float) -> tuple[float, ...]:
        self.controls.chassis[0] = cx, cy, cw
        st = self.sim.step(self.controls)
        (x, y, yaw), vel = st.robot_pose[0, :3], st.robot_vel[0]
        return x, y, yaw, vel[0], vel[1], vel[5]


def run_one(
    who: str,
    seed: int,
    scenario: int,
    robot: MujocoRobot | None,
    config: EnvConfig,
    split: str = "held_out",
):
    """One episode's final STATE record and its (tick, 3) path of x, y, speed."""
    env = DriveEnv(1, config, split=split, threads=1)
    obs = env.reset(seeds=np.array([seed], np.uint64), scenarios=Scenario(scenario))
    S, F, K = env.state, env.field.arrays, env._k
    S["az"] = 0.0  # where MuJoCo's modules start
    if robot:
        robot.reset(*(float(S[k][0]) for k in ("x", "y", "yaw")))
    spec: EnvSpec = env.spec
    if who in ARENA_CONTROLLERS:
        controller, see = factory(ARENA_CONTROLLERS[who])(spec), LegacyObserver(env)
    else:
        make = CONTROLLERS[who]
        controller = load_controller(make, spec) if isinstance(make, str) else make(spec)
        see = lambda: obs  # noqa: E731
    trace = [(S["x"][0], S["y"][0], 0.0)]
    while S["outcome"][0] == 0:
        ax, ay, aw = (clip(float(v), -1.0, 1.0) for v in controller.act(see(), np.ones(1, bool))[0])
        size = max(math.hypot(ax, ay), 1.0)
        ax, ay = ax / size, ay / size
        top = float(S["max_speed"][0])
        _begin(S, F)
        for _ in range(K.decision_ticks):
            x0, y0 = float(S["x"][0]), float(S["y"][0])
            if robot:
                pose = robot.step(ax * top, ay * top, aw * K.max_omega)
                for name, value in zip(("x", "y", "yaw", "vx", "vy", "w"), pose, strict=True):
                    S[name] = value
            else:
                _kinematic(S, K, ax * top, ay * top, aw * K.max_omega)
            _world(S, F, K, x0, y0)
            trace.append((S["x"][0], S["y"][0], math.hypot(S["vx"][0], S["vy"][0])))
            if S["outcome"][0] != 0:
                break
        _end(S, F, K, ax, ay, aw, obs)
    return S[0].copy(), np.array(trace, np.float32)


_robot: MujocoRobot | None = None


def _job(task, config, split):
    global _robot
    who, physics, seed, scenario = task
    if physics == "mujoco" and _robot is None:
        warnings.simplefilter("ignore")
        field = DriveEnv(1, config, threads=1).field.arrays
        _robot = MujocoRobot(field.length, field.width)
    final, _ = run_one(who, seed, scenario, _robot if physics == "mujoco" else None, config, split)
    return np.array([final], kernel.STATE)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--episodes", type=int, default=100, help="per scenario")
    p.add_argument(
        "--split", choices=("held_out", "held_out_v3", "held_out_v4", "held_out_v5"),
        default="held_out",
    )
    p.add_argument("--workers", type=int, default=6)
    names = (*CONTROLLERS, *ARENA_CONTROLLERS)
    p.add_argument("--controllers", nargs="+", choices=names, default=tuple(CONTROLLERS))
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    config = nominal_plant()
    keys = [(w, m) for w in args.controllers for m in ("kinematic", "mujoco")]
    episodes = [(int(s), int(k)) for k in Scenario for s in seeds_for(args.split, k, args.episodes)]
    tasks = [(*key, *ep) for key in keys for ep in episodes]
    with ProcessPoolExecutor(args.workers, get_context("spawn")) as pool:
        finals = list(pool.map(partial(_job, config=config, split=args.split), tasks, chunksize=8))
    n = len(episodes)
    runs = {key: np.concatenate(finals[i * n : (i + 1) * n]) for i, key in enumerate(keys)}

    report: dict = {"episodes_per_scenario": args.episodes, "runs": {}, "gap": {}}
    names = "".join(f"{s.name.lower():>10s}" for s in Scenario)
    columns = f"{'all':>8s}{'95%':>15s}{'struct%':>9s}{'robot%':>8s}{'timeout%':>10s}{'mean s':>8s}"
    print(f"{'':21s}{names}{columns}")
    for (who, physics), s in runs.items():
        stats = summarize(s)
        lo, hi = wilson(stats["arrived"], n)
        by = [float((s["outcome"][s["scenario"] == k] == 1).mean()) for k in Scenario]
        report["runs"][f"{who}/{physics}"] = {
            **stats, "arrived_ci": (lo, hi),
            "by_scenario": {k.name.lower(): v for k, v in zip(Scenario, by, strict=True)},
        }  # fmt: skip
        print(f"{who:10s}{physics:11s}" + "".join(f"{v * 100:10.1f}" for v in by)
              + f"{stats['arrived'] * 100:8.1f}{f'[{lo * 100:.1f}, {hi * 100:.1f}]':>15s}"
              + f"{stats['hit_structure'] * 100:9.1f}{stats['hit_robot'] * 100:8.1f}"
              + f"{stats['timed_out'] * 100:10.1f}{stats['time_mean']:8.2f}")  # fmt: skip
    for who in args.controllers:
        a, b = runs[who, "mujoco"], runs[who, "kinematic"]
        gap = paired(a["outcome"] == 1, b["outcome"] == 1)
        report["gap"][who] = gap
        print(f"{who}: MuJoCo minus kinematic {gap['diff'] * 100:+.1f} points "
              f"[{gap['lo'] * 100:+.1f}, {gap['hi'] * 100:+.1f}]")  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "mujoco.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(args.out / "mujoco.npz", **{f"{w}_{m}": s for (w, m), s in runs.items()})


if __name__ == "__main__":
    main()
