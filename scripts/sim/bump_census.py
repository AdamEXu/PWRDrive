"""BUMP terrain census: what a crossing costs, when it beaches, when it launches, and what
it does to a deployed intake.

    uv run python scripts/sim/bump_census.py            # crossings: cost / beach / launch
    uv run python scripts/sim/bump_census.py --intake   # intake fouling + damage per crossing
    ... --field 2026_v2                                 # on the corrected bump

Every number this prints is a MODEL number. The team's practice field has no bump, no log
contains a bump crossing, and `scripts/sim/replay.py` cannot score any of it. Read it as
"what the physics does", not as "what the robot does" — see docs/bump_terrain.md.

Headless: builds a Sim and steps it, no renderer.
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

_MINIMAL_FUEL = FuelConfig(pool_size=1, depot_count=0, chute_count=0, preload=0)

# `bump_blue_low` (the same on both 2026 fields): crest centre and height, and the
# body-centre height of a robot standing on its wheels on flat carpet.
CREST_X = 4.6256
CREST_Z = 0.16542
REST_Z = 0.25
# Lanes fully on the corrected bump's 1.8563 m y-span and clear of `hub_blue` (y >= 3.438).
LANES = (1.9, 2.15, 2.4, 2.71, 2.9)
# Start offsets: where in the approach the robot happens to be when it meets the toe.
OFFSETS = (0.0, 0.11, 0.23, 0.37)
SPEEDS = (0.5, 1.0, 1.6, 2.2, 2.8, 3.5)
WRISTS = {"BOTTOM": WRIST_CMD_BOTTOM, "MIDDLE": WRIST_CMD_MIDDLE, "TOP": WRIST_CMD_TOP}
# A clear-carpet lane for the matched flat-ground comparison: y < 1.283 clears both low
# bumps and the trench legs over the whole x span used here.
FLAT_LANE = 0.8
FIELDS = Path(__file__).resolve().parents[2] / "assets" / "field"
field = "2026"


def _sim(pose: tuple[float, float, float]) -> Sim:
    cfg = Config(
        seed=0,
        field_file=FIELDS / f"rebuilt_{field}.toml",
        match=MatchConfig(practice_mode=True),
        fuel=_MINIMAL_FUEL,
        robots=(RobotEntry(name="a", start_pose=pose),),
    )
    sim = Sim(cfg)
    sim.reset(0)
    return sim


def crossing(
    y: float, x0: float, cmd: float, wrist: int, ticks: int = 700, yaw: float = 0.0
) -> dict:
    """One straight crossing. Airtime and yaw rate are only counted within 1.6 m of the
    crest — past that the robot is driving into downfield furniture and any launch is that
    scenario's, not the bump's."""
    sim = _sim((x0, y, yaw))
    c = Controls.zeros(1)
    c.chassis[0] = [cmd, 0.0, 0.0]
    c.wrist_cmd[0] = wrist
    peak_z, w_max, v_min = 0.0, 0.0, float("inf")
    t_in = t_out = None
    for t in range(ticks):
        s = sim.step(c)
        x = float(s.robot_pose[0, 0])
        if abs(x - CREST_X) <= 1.6:
            peak_z = max(peak_z, float(s.robot_z[0]))
            w_max = max(w_max, abs(float(s.robot_vel[0, 5])))
        if t_in is None:
            if x >= CREST_X - 1.0:
                t_in = t
            continue
        if t_out is None:
            v_min = min(v_min, float(np.hypot(s.robot_vel[0, 0], s.robot_vel[0, 1])))
            if x >= CREST_X + 1.0:
                t_out = t
    st = sim.state()
    end_x = float(st.robot_pose[0, 0])
    return {
        "x": end_x,
        "crossed": t_out is not None,
        "dt": (t_out - t_in) / 50.0 if t_out is not None else float("nan"),
        "v_min": v_min,
        "air": peak_z - (CREST_Z + REST_Z),
        "w_max": w_max,
        # Beached: stopped on or just past the bump without clearing it.
        "beached": t_out is None and 3.8 < end_x < CREST_X + 0.7,
        "frame_share": float(sim._drivetrain.frame_load_share()[0]),  # noqa: SLF001
    }


def flat_reference(cmd: float) -> tuple[float, float]:
    """(seconds, minimum speed) for the matched 2 m of clear carpet, same runup."""
    sim = _sim((6.0, FLAT_LANE, 0.0))
    c = Controls.zeros(1)
    c.chassis[0] = [cmd, 0.0, 0.0]
    t_in, v_min = None, float("inf")
    for t in range(700):
        s = sim.step(c)
        x = float(s.robot_pose[0, 0])
        if t_in is None:
            if x >= 7.65:
                t_in = t
            continue
        v_min = min(v_min, float(np.hypot(s.robot_vel[0, 0], s.robot_vel[0, 1])))
        if x >= 9.65:
            return (t - t_in) / 50.0, v_min
    return float("nan"), v_min


def intake_strike(cmd: float, wrist: int, y: float = 2.71) -> dict:
    """One crossing at `wrist`, stopped before the far wall so the only thing the intake can
    have hit is the bump. Returns the contact count, peak normal force and damage accrued."""
    import mujoco

    sim = _sim((2.5, y, 0.0))
    model, data = sim.model, sim._data
    c = Controls.zeros(1)
    c.chassis[0] = [cmd, 0.0, 0.0]
    c.wrist_cmd[0] = wrist
    hits, peak_f, impulse = 0, 0.0, {}
    for _ in range(400):
        s = sim.step(c)
        if float(s.robot_pose[0, 0]) > 7.5:
            break
        for k in range(data.ncon):
            g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, data.contact.geom1[k]) or ""
            g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, data.contact.geom2[k]) or ""
            if "intake" not in g1 and "intake" not in g2:
                continue
            f = np.zeros(6)
            mujoco.mj_contactForce(model, data, k, f)
            hits += 1
            peak_f = max(peak_f, abs(float(f[0])))
        for key, ep in sim._impact_episodes.items():  # noqa: SLF001
            impulse[key] = max(impulse.get(key, 0.0), ep.j)
    st = sim.state()
    return {
        "contacts": hits,
        "peak_f": peak_f,
        "impulse": sum(impulse.values()),
        "damage": float(st.robot_intake_damage[0]),
        "destroyed": bool(st.robot_intake_destroyed[0]),
    }


def _crossings(wrist_name: str) -> None:
    wrist = WRISTS[wrist_name]
    rows = [
        (v, crossing(y, 2.5 + o, v, wrist))
        for y in LANES
        for o in OFFSETS
        for v in SPEEDS
    ]
    n = len(rows)
    crossed = sum(r["crossed"] for _, r in rows)
    beached = sum(r["beached"] for _, r in rows)
    air = np.array([r["air"] for _, r in rows])
    w = np.array([r["w_max"] for _, r in rows])
    print(f"\n=== wrist {wrist_name}: {n} straight crossings ===")
    print(f"  crossed {crossed} ({100 * crossed / n:.0f}%)   beached {beached} "
          f"({100 * beached / n:.0f}%)")
    print(f"  air above the crest ride height: median {np.median(air):+.4f}  "
          f"p95 {np.percentile(air, 95):+.4f}  max {air.max():+.4f} m")
    print(f"  |yaw rate| over the bump: median {np.median(w):.3f}  p95 "
          f"{np.percentile(w, 95):.3f}  max {w.max():.3f} rad/s")
    print("  cmd   crossed    2 m over the crest    matched flat    cost      v_min")
    for v in SPEEDS:
        sub = [r for vv, r in rows if vv == v]
        ok = [r for r in sub if r["crossed"]]
        flat_t, _ = flat_reference(v)
        dt = np.median([r["dt"] for r in ok]) if ok else float("nan")
        vm = np.median([r["v_min"] for r in ok]) if ok else float("nan")
        print(f"  {v:4.1f}   {len(ok):2d}/{len(sub):2d}      {dt:8.3f} s          "
              f"{flat_t:6.3f} s     {dt - flat_t:+6.3f} s   {vm:6.3f} m/s")


def _angled(wrist_name: str) -> None:
    """Approaching the crest at a yaw angle: one corner meets the crest before the others,
    so the frame grounds out with the robot still pointing across the ramp."""
    wrist = WRISTS[wrist_name]
    print(f"\n=== wrist {wrist_name}: angled approaches (lane y = 2.4) ===")
    print("  yaw     cmd   crossed  beached  frame share at rest")
    for deg in (0, 10, 20, 30, 40):
        for v in (0.5, 1.0, 1.6, 2.2, 3.5):
            rows = [
                crossing(2.4, 2.5 + o, v, wrist, yaw=np.radians(deg)) for o in OFFSETS
            ]
            ok = sum(r["crossed"] for r in rows)
            be = sum(r["beached"] for r in rows)
            fs = np.median([r["frame_share"] for r in rows if not r["crossed"]] or [0.0])
            print(f"  {deg:3d}    {v:4.1f}    {ok}/{len(rows)}      {be}/{len(rows)}"
                  f"        {fs:.3f}")


def _intake() -> None:
    print("\n=== deployed intake vs the BUMP (lane y = 2.71, stopped before the far wall) ===")
    print("  wrist    cmd   contacts   peak N   jack impulse   damage")
    for name in ("BOTTOM", "MIDDLE", "TOP"):
        for v in (1.0, 1.6, 2.2, 2.8, 3.5):
            r = intake_strike(v, WRISTS[name])
            print(f"  {name:6s}  {v:4.1f}   {r['contacts']:6d}   {r['peak_f']:6.0f}   "
                  f"{r['impulse']:10.2f}     {r['damage']:.4f}")
    print("\n  repeated BOTTOM crossings at full command (the destruction RATE):")
    sim = _sim((2.5, 2.71, 0.0))
    c = Controls.zeros(1)
    c.wrist_cmd[0] = WRIST_CMD_BOTTOM
    for lap in range(1, 9):
        # Out over the bump and back, so each lap is one crossing in each direction.
        for cmd, target in ((3.5, 7.5), (-3.5, 2.5)):
            c.chassis[0] = [cmd, 0.0, 0.0]
            for _ in range(400):
                s = sim.step(c)
                x = float(s.robot_pose[0, 0])
                if (cmd > 0 and x > target) or (cmd < 0 and x < target):
                    break
        st = sim.state()
        print(f"    after {2 * lap} crossings: damage {float(st.robot_intake_damage[0]):.4f}"
              f"  destroyed {bool(st.robot_intake_destroyed[0])}")
        if bool(st.robot_intake_destroyed[0]):
            break


def main(argv: list[str] | None = None) -> int:
    global field
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--intake", action="store_true", help="intake fouling + damage instead")
    ap.add_argument("--angled", action="store_true", help="angled approaches instead")
    ap.add_argument("--wrist", default=None, choices=sorted(WRISTS), help="one pose only")
    ap.add_argument("--field", default=field, choices=("2026", "2026_v2"), help="whose bumps")
    args = ap.parse_args(argv)
    field = args.field
    print(f"field: rebuilt_{field}.toml")
    if args.intake:
        _intake()
        return 0
    if args.angled:
        _angled(args.wrist or "MIDDLE")
        return 0
    for name in [args.wrist] if args.wrist else ("BOTTOM", "MIDDLE", "TOP"):
        _crossings(name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
