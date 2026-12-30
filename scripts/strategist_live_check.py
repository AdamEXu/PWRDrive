"""Whether v4 plays the same match in the app as in the runner, tick for tick.

uv run python -m scripts.strategist_live_check --files DIR --seeds 1002100 1002101

`scripts.strategist_experiment` plays a whole match in MuJoCo. Then `Switch.apply`, `Sim.step` and
`Switch.settle`, as the app calls them, play it again on a simulator of their own, engaged when the
runner engages. `configs/battleroom-v4.toml` alone makes that simulator; the seed and which of the
six robots is ours are the match's. The other five robots get the commands they had in the runner.
The runner starts at the app's start poses, from which its own differ by up to 4e-9 rad, because the
file and the model are rounded. The rows of `strategist_mujoco.recorded`, the simulator's state, the
commands and what the shooter is told have to be equal to the bit until the match ends, where the
app lets go of the robot.
"""

from __future__ import annotations

import os

if __name__ == "__main__":  # a match depends on the threads, which are read on import
    for _k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS"):  # fmt: skip
        os.environ[_k] = "1"

import argparse
import copy
import functools
import hashlib
import time
import warnings
from pathlib import Path

import numpy as np

from pwrdrive.app.cli import _REPO_ROOT
from pwrdrive.config import Config, load_config
from pwrdrive.control.source import IdleSource
from pwrdrive.core.sim import Controls, Sim
from pwrdrive.fsd.strategist import Strategist
from pwrdrive.fsd.switch import Switch
from pwrdrive.fsd.v4_files import GAINS, V4_1, V4_FILES
from pwrdrive.strategist.mujoco_match import MujocoInterface
from scripts.strategist_experiment import play
from scripts.strategist_mujoco import KEYS, in_mujoco, recorded

CONFIG = _REPO_ROOT / "configs" / "battleroom-v4.toml"
COMMAND = ("chassis", "intake", "extake", "shoot", "arm", "aim")
TOLD = ("believed", "readied", "gauged", "gauge")


def state_of(sim: Sim) -> str:
    d = sim._data  # noqa: SLF001
    return hashlib.sha256(d.qpos.tobytes() + d.qvel.tobytes()).hexdigest()


def shooter(sim: Sim, me: int) -> list[np.ndarray]:
    s = sim.shooting
    aimed = s.shooter.turret_target.copy(), s._azimuth.copy()  # noqa: SLF001
    return [np.copy(getattr(s, k)[me]) for k in TOLD] + list(aimed)


def runner(seed: int, folder: Path, ticks: int | None, app: Sim,
           version: str) -> tuple[dict, dict, dict]:  # fmt: skip
    """The runner's row, its trace, and what else is compared, from where the app's robots start."""
    log, seen = {}, {"state": [], "command": [], "shooter": [], "drives": [], "running": []}

    class Seen(MujocoInterface):
        def play(self, n: int) -> None:
            super().play(n)
            c, sim, me = self.sim.command, self.sim.mujoco, self.me
            seen["state"].append(state_of(sim))
            seen["command"].append([getattr(c, k)[0].copy() for k in COMMAND])
            seen["shooter"].append(shooter(sim, me))
            seen["drives"].append(bool(self.brain.drives[0, me]))
            seen["running"].append(bool(self.sim.game.running[0]))

    start, poses = app._home_qpos, app.reset(seed).robot_pose[:, :3]  # noqa: SLF001

    def ready(me: int, field: str):
        kit, _ = in_mujoco(me, field)
        sim = kit.sim.mujoco

        def reset(seed: int):
            sim._home_qpos[:] = start  # noqa: SLF001
            return Sim.reset(sim, seed)

        sim.reset = reset
        return kit, poses

    row = play(seed, folder / "policy.npz", folder / "driver.npz", ready=ready,
               base=recorded(Seen, log), ticks=ticks, gain=GAINS[version])  # fmt: skip
    return row, log, seen


def app_config(seed: int) -> Config:
    """The app's, with our robot where the runner has it for this seed."""
    config, me = load_config(CONFIG), seed % 6
    robots, us = list(config.robots), config.our_intake.robot
    for i, other in ((us, me), (me, us)):
        who = {k: getattr(config.robots[other], k) for k in ("control", "auton", "pad")}
        robots[i] = config.robots[i].model_copy(update=who)
    here = {"robot": me}
    return config.model_copy(
        update=dict(
            seed=seed,
            robots=tuple(robots),
            our_intake=config.our_intake.model_copy(update=here),
            our_shooter=config.our_shooter.model_copy(update=here),
            shooting=config.shooting.model_copy(update={"manual_fire": True, "legal_robot": me}),
        )
    )


def as_controls(command: list[np.ndarray], me: int) -> Controls:
    """The runner's, with nothing for our robot, as a person's hands off the stick."""
    chassis, intake, extake, shoot, arm, aim = map(copy.copy, command)
    chassis[me], intake[me], extake[me], aim[me], arm[me] = 0.0, False, False, np.nan, -1
    c = Controls(chassis=chassis, intake_active=intake, extake=extake, shoot=shoot,
                 wrist_cmd=arm.astype(np.int8))  # fmt: skip
    c.aim = aim
    c.fires = np.arange(len(shoot)) != me
    return c


def check(seed: int, folder: Path = V4_FILES, ticks: int | None = None,
          version: str = V4_1) -> dict:  # fmt: skip
    me = seed % 6
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = Sim(app_config(seed))
        row, log, seen = runner(seed, folder, ticks, sim, version)
        state = sim.reset(seed)
    made = Strategist(folder, version)
    switch = Switch(sim, me, made)
    if made.said:
        raise SystemExit("\n".join(made.said))
    live, mine = switch.pilot.live, {}

    class Echo(MujocoInterface):
        def judge(self, was, vel) -> None:
            self.moved = was, vel
            self.play(1)

        def play(self, _ticks: int) -> None:
            super().judge(*self.moved)

    switch.warm_up(state)
    begin = seen["drives"].index(True)
    end = next((t for t, on in enumerate(seen["running"]) if t > begin and not on),
               len(seen["running"]))  # fmt: skip
    kind = recorded(Echo, mine)
    mine.update({k: [] for k in log})
    live.play.__class__, live.play.me, live.play.was = kind, me, None
    sim.start_match()
    hands_off, first, crest, took = IdleSource(), None, 0, []
    for t in range(end):
        want = seen["command"][t]
        c = as_controls(want, me)
        if t == begin:
            switch.toggle()
        t0 = time.perf_counter()
        switch.apply(c, state, hands_off)
        spent = time.perf_counter() - t0
        if t < begin:
            c.shoot[me], c.hold = True, None
            G = live.match.game
            for k, x in zip(TOLD, (G.perr, G.readied, G.gauged, G.gauge), strict=True):
                getattr(sim.shooting, k)[me] = x[0, me]
        got = [c.chassis, c.intake_active, c.extake, c.shoot, c.wrist_cmd, c.aim]
        got = [np.copy(x) for x in got]
        crest += switch.crest.hanging if t >= begin else 0
        state = sim.step(c)
        told = shooter(sim, me)
        t0 = time.perf_counter()
        switch.settle(state)
        took.append(spent + time.perf_counter() - t0)
        differs = [k for k, a, b in zip(COMMAND, got, want, strict=True)
                   if not np.array_equal(a, b, equal_nan=a.dtype.kind == "f")]  # fmt: skip
        differs += [k for k, a, b in zip((*TOLD, "target", "azimuth"), told, seen["shooter"][t],
                                         strict=True) if not np.array_equal(a, b)]  # fmt: skip
        differs += [] if state_of(sim) == seen["state"][t] else ["state"]
        differs += [k for k in KEYS if (t >= begin or k in ("tick", "pose", "vel", "touch", "fuel"))
                    and not np.array_equal(mine[k][t], log[k][t], equal_nan=True)]  # fmt: skip
        if differs:
            first = {"tick": t, "differs": differs}
            break
    events = {}
    for k in ("change", "calls", "shots"):
        a, b = ([np.array(e, float) for e in side[k] if e[0] <= mine["tick"][-1]]
                for side in (mine, log))  # fmt: skip
        if k == "shots":
            a, b = ([np.delete(e, np.r_[len(e) - 4 : len(e) - 1]) for e in side] for side in (a, b))
        events[k] = len(a), len(a) == len(b) and all(map(functools.partial(
            np.array_equal, equal_nan=True), a, b))  # fmt: skip
    ms = 1000.0 * np.array(took[begin:])
    return {"seed": seed, "robot": me, "ticks": len(took), "driven": len(took) - begin,
            "first difference": first, "events equal": events, "choices": live.chooser.count,
            "crest rule acted": crest, "runner": [row["ours"], row["theirs"], row["choices"]],
            "damage": round(row["damage"], 3), "v4 ms a tick": round(float(ms.mean()), 2),
            "load": round(os.getloadavg()[0], 1)}  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--files", type=Path, default=V4_FILES, help="with policy.npz and driver.npz")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--ticks", type=int, help="play only the first ones")
    ap.add_argument("--version", choices=GAINS, default=V4_1)
    args = ap.parse_args()
    bad = 0
    for seed in args.seeds:
        out = check(seed, args.files, args.ticks, args.version)
        good = out["first difference"] is None and all(ok for _, ok in out["events equal"].values())
        bad += not good
        print("EQUAL" if good else "DIFFERENT", out, flush=True)
    return int(bad > 0)


if __name__ == "__main__":
    raise SystemExit(main())
