"""Single-crossing trace: where the speed goes, and what is holding the traction budget.

    uv run python scripts/sim/bump_probe.py --cmd 3.5
    uv run python scripts/sim/bump_probe.py --cmd 1.0 --wrist BOTTOM

Prints one row per tick over the crest window with the mechanical energy budget, so a
crossing cost can be attributed to climbing, to the traction cap, or to dissipation rather
than guessed at. Every number is a MODEL number -- see docs/bump_terrain.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pwrdrive.config.models import (  # noqa: E402
    Config,
    FuelConfig,
    MatchConfig,
    RobotEntry,
)
from pwrdrive.core.sim import (  # noqa: E402
    WRIST_CMD_BOTTOM,
    WRIST_CMD_MIDDLE,
    WRIST_CMD_TOP,
    Controls,
    Sim,
)

CREST_X = 4.6256
CREST_Z = 0.16542
WRISTS = {"BOTTOM": WRIST_CMD_BOTTOM, "MIDDLE": WRIST_CMD_MIDDLE, "TOP": WRIST_CMD_TOP}


def _sim(pose):
    cfg = Config(
        seed=0,
        match=MatchConfig(practice_mode=True),
        fuel=FuelConfig(pool_size=1, depot_count=0, chute_count=0, preload=0),
        robots=(RobotEntry(name="a", start_pose=pose),),
    )
    sim = Sim(cfg)
    sim.reset(0)
    return sim


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cmd", type=float, default=3.5)
    ap.add_argument("--wrist", default="MIDDLE", choices=sorted(WRISTS))
    ap.add_argument("--y", type=float, default=2.4)
    ap.add_argument("--x0", type=float, default=2.5)
    ap.add_argument("--ticks", type=int, default=400)
    args = ap.parse_args(argv)

    sim = _sim((args.x0, args.y, 0.0))
    dt = sim._drivetrain  # noqa: SLF001
    mass = float(dt._mass[0])  # noqa: SLF001
    c = Controls.zeros(1)
    c.chassis[0] = [args.cmd, 0.0, 0.0]
    c.wrist_cmd[0] = WRISTS[args.wrist]

    print(f"# mass {mass:.1f} kg   cmd {args.cmd} m/s   wrist {args.wrist}   lane y={args.y}")
    print("#    x       z      v     KE     PE    E_mech  support  frame%  cap_N  "
          "wheelN  pitch")
    e0 = None
    for _ in range(args.ticks):
        s = sim.step(c)
        x = float(s.robot_pose[0, 0])
        if x > CREST_X + 1.4:
            break
        if x < CREST_X - 1.4:
            continue
        z = float(s.robot_z[0])
        v = float(np.hypot(s.robot_vel[0, 0], s.robot_vel[0, 1]))
        vz = float(s.robot_vel[0, 2])
        ke = 0.5 * mass * (v * v + vz * vz)
        pe = mass * 9.81 * z
        if e0 is None:
            e0 = ke + pe
        sup = dt.wheel_support()[0]
        wn = dt.wheel_normals()[0]
        cap = float(dt._f_cap_m[0].sum())  # noqa: SLF001
        fs = float(dt.frame_load_share()[0])
        rot = sim._data.xmat[dt._body_ids[0]].reshape(3, 3)  # noqa: SLF001
        pitch = float(np.degrees(np.arcsin(-rot[2, 0])))  # negative = nose up
        print(f"{x:7.3f} {z:7.4f} {v:6.3f} {ke:6.1f} {pe:6.1f} {ke + pe - e0:+7.1f} "
              f"  {sup.sum():4.2f}   {fs:5.3f} {cap:7.1f} {wn.sum():7.1f} {pitch:+6.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
