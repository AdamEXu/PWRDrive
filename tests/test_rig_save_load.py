"""A saved and loaded simulator goes on to the last bit like one that was never interrupted, and
a reset after a load gives a fresh one."""

from __future__ import annotations

from dataclasses import fields, is_dataclass

import numpy as np
import pytest

from pwrdrive.config import load_config
from pwrdrive.core.sim import WRIST_CMD_BOTTOM, Controls, Sim
from pwrdrive.fsd.rig import CONFIG, Rig

BUMP_X, LANE_Y = 4.6256, 2.5


def six(randomized: bool):
    config = load_config(CONFIG)
    return config.model_copy(update={"dr": config.dr.model_copy(update={"enabled": randomized})})


def alone():
    config = load_config(CONFIG)
    ours = config.robots[0].model_copy(update={"start_pose": (2.4, LANE_Y, 0.0)})
    return config.model_copy(update={
        "field_file": config.field_file.parent / "rebuilt_2026_v2.toml",
        "match": config.match.model_copy(update={"practice_mode": True}),
        "robots": (ours,),
    })  # fmt: skip


def scripted(seed, config) -> Rig:
    rig = Rig(seed, config)
    rig.hand_to_script()
    return rig


def leaves(value, path=""):
    if is_dataclass(value):
        for f in fields(value):
            yield from leaves(getattr(value, f.name), f"{path}.{f.name}")
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from leaves(v, f"{path}.{k}")
    elif isinstance(value, (list, tuple)):
        for k, v in enumerate(value):
            yield from leaves(v, f"{path}.{k}")
    else:
        yield path, value


def picture(sim: Sim) -> dict:
    data = {k: getattr(sim._data, k).copy() for k in ("qpos", "qvel", "qacc_warmstart", "ctrl")}
    data["contacts"] = np.array(sim._data.contact.dist)
    return dict(leaves({
        "state": sim.state(), "data": data, "drive": sim._drivetrain.snapshot(),
        "balls": (sim.fuel.state.copy(), sim.fuel.positions(sim._data).copy()),
    }))  # fmt: skip


def same(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    for k, v in a.items():
        np.testing.assert_array_equal(v, b[k], err_msg=k)


def drive(rig: Rig, ticks: int, every: int = 50) -> list[dict]:
    seen = []
    for k in range(ticks):
        rig.step()
        if (k + 1) % every == 0:
            seen.append(picture(rig.sim))
    return seen


def over_the_bump(rig: Rig) -> list[dict]:
    """Set down on the crest, left to rest, then driven off it."""
    rig.place(BUMP_X - 0.01, LANE_Y, 0.0, 0.0, 0.0)
    controls, seen = Controls.zeros(1), []
    controls.wrist_cmd[0] = WRIST_CMD_BOTTOM
    for k in range(75):
        controls.chassis[0] = (2.0, 0.5, 0.3) if k >= 25 else 0.0
        rig.state = rig.sim.step(controls)
        seen.append(picture(rig.sim))
    return seen


@pytest.mark.parametrize("randomized", [False, True])
def test_six_robots_and_the_balls_go_on_as_if_never_saved(randomized):
    rig, other = (scripted(seed, six(randomized)) for seed in (5, 6))
    assert rig.sim._fast is not None
    drive(rig, 250)
    saved, before = rig.save(), picture(rig.sim)
    on = drive(rig, 200)
    assert np.abs(on[-1][".data.qpos"] - before[".data.qpos"]).max() > 1.0
    for _ in range(2):
        other.load(saved)
        same(before, picture(other.sim))
        for a, b in zip(on, drive(other, 200), strict=True):
            same(a, b)


@pytest.mark.parametrize("config, seed", [(six(False), 9), (six(True), 9), (alone(), 3)])
def test_a_reset_after_a_load_gives_a_fresh_sim(config, seed):
    used, fresh = scripted(5, config), scripted(seed, config)
    drive(used, 150)
    used.load(used.save())
    used.state = used.sim.reset(seed)
    used.sim.start_match()
    used.sources, used.autons = scripted(seed, config).sources, fresh.autons
    same(picture(fresh.sim), picture(used.sim))
    for a, b in zip(drive(fresh, 200), drive(used, 200), strict=True):
        same(a, b)


def test_a_robot_on_a_bump_rests_and_leaves_the_same_after_a_load():
    rig = Rig(3, alone())
    saved = rig.save()
    first = over_the_bump(rig)
    rig.load(saved)
    for a, b in zip(first, over_the_bump(rig), strict=True):
        same(a, b)


def test_one_saved_while_it_rests_on_a_bump_drives_off_the_same():
    rig, seen = Rig(3, alone()), []
    rig.place(BUMP_X - 0.01, LANE_Y, 0.0, 0.0, 0.0)
    controls = Controls.zeros(1)
    controls.wrist_cmd[0] = WRIST_CMD_BOTTOM
    for _ in range(25):
        rig.state = rig.sim.step(controls)
    assert rig.sim._drivetrain._frame_drag[0] > 0.0
    controls.chassis[0] = 2.0, 0.5, 0.3
    saved = rig.save()
    for again in (False, True):
        if again:
            rig.load(saved)
        run = []
        for _ in range(50):
            rig.sim.step(controls)
            run.append(picture(rig.sim))
        seen.append(run)
    for a, b in zip(*seen, strict=True):
        same(a, b)
