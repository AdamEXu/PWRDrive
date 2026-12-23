"""`MatchSim`: many worlds of whole matches, stepped together."""

from __future__ import annotations

import numpy as np

from pwrdrive.config.models import Config, RobotParams

from . import match_field as mf
from . import match_physics as mp
from . import physics as ph
from .bumpers import IDLE_AMPS, motor


def drive_state(w: int, r: int) -> tuple[ph.State, ph.Plant]:
    f, rp = np.zeros, RobotParams()
    state = ph.State(
        pose=f((w, r, 3)), vel=f((w, r, 3)), az=f((w, r, 4)), set_az=f((w, r, 4)),
        set_v=f((w, r, 4)), queue=f((w, r, ph.QUEUE, 3)), eff=f((w, r, 3)),
        left=f((w, r), np.int64), held=f((w, r), bool), vbus=np.full((w, r), rp.battery_v_oc),
        brown=f((w, r), bool), recover=f((w, r)), touch=f((w, r), np.uint8), hit=f((w, r)),
        seed=f(w, np.uint64), kind=f((w, r), np.int64), n=np.full(w, r, np.int64),
    )  # fmt: skip
    full = lambda v, *s, t=float: np.full((w, *s), v, t)  # noqa: E731
    plant = ph.Plant(
        mass=full(rp.mass, r), moi=full(rp.moi, r), cof=full(rp.wheel_cof, r),
        efficiency=full(rp.drive_efficiency, r, 4), voc=full(rp.battery_v_oc, r),
        rpack=full(rp.battery_r_pack, r), steer_k=full(rp.steer_k, r, 4), offset=full(0.0, r, 4),
        latency=full(rp.command_latency_ticks, r, t=np.int64), amps=full(IDLE_AMPS, r),
        overrun_p=full(0.0), overrun_mean=full(1.0), overrun_max=full(1, t=np.int64),
        friction=full(0.0),
    )  # fmt: skip
    return state, plant


def bodies(w: int, r: int, balls: int, rest: float) -> tuple[mp.Bots, mp.Balls]:
    f = np.zeros
    level = np.array([1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0])
    bots = mp.Bots(
        pos=np.tile([0.0, 0.0, rest], (w, r, 1)), quat=np.tile([1.0, 0, 0, 0], (w, r, 1)),
        vel=f((w, r, 3)), spin=f((w, r, 3)), seen=np.tile(level, (w, r, 1)),
        seen_z=np.tile([0.0, 0.0, rest], (w, r, 1)), wheel_n=f((w, r, 4)), frame_n=f((w, r)),
        frame_drag=f((w, r)), total=f((w, r)), touched=f((w, r), bool), support=np.ones((w, r, 4)),
        arm_pos=f((w, r, 3)), arm_axis=f((w, r, 3)), arm_on=np.ones((w, r), bool),
        wheel_l=f((w, r, 4)),
    )  # fmt: skip
    fuel = mp.Balls(
        pos=f((w, balls, 3)), vel=f((w, balls, 3)), spin=f((w, balls, 3)),
        state=np.full((w, balls), mp.WAITING, np.uint8), owner=np.full((w, balls), -1, np.int16),
        still=f((w, balls), np.uint8),
    )  # fmt: skip
    return bots, fuel


__all__ = ["Config", "bodies", "drive_state", "mf", "motor"]
