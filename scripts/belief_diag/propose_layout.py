"""Design a 5-camera layout: where the 5th plate goes, and where all five should aim.

Keeps the four existing plate POSITIONS (they are built and measured) and searches over
candidate mounting points for a fifth, optimising all five yaws jointly. Aim is constrained
to a cone about each plate's outward normal, because a camera bolted to a corner and turned
inward stares through the robot's own superstructure.

    uv run python scripts/belief_diag/propose_layout.py
"""

from __future__ import annotations

import math

import numpy as np
from azimuth_coverage import covered, gaps  # noqa: E402  (same directory)

from pwrdrive.belief.sensor import _Mount, default_mounts

_BALL_Z = 0.075
_RANGES = (0.75, 1.0, 1.5, 2.5, 4.0)
_N_AZ = 1440
_AZ = np.linspace(-np.pi, np.pi, _N_AZ, endpoint=False)
_FRONT = np.abs(_AZ) < math.radians(30.0)
_AIM_CONE = math.radians(60.0)

# Existing plates, from robot_code.md config + CAD heights.
EXISTING = [
    ("front_left", 0.0813, 0.324, 0.475),
    ("front_right", 0.136, -0.324, 0.494),
    ("rear_left", -0.0813, 0.324, 0.253),
    ("rear_right", -0.297, -0.297, 0.253),
]

# Candidate homes for a fifth plate on the bumper perimeter (0.9144 m square). Adam: there
# is nowhere to put a true front-centre camera, so it is not a candidate. New plate is
# specified HIGH — the two rear plates sit at 0.253 m, and a bump 0.165 m tall throws a
# 2.9x floor shadow from that height versus 1.5x from 0.475 m.
CANDIDATES = [
    ("rear_centre", -0.4572, 0.0),
    ("rear_left_out", -0.4572, 0.25),
    ("rear_right_out", -0.4572, -0.25),
    ("left_centre", 0.0, 0.4572),
    ("right_centre", 0.0, -0.4572),
]
NEW_Z = 0.475


def _mk(positions, yaws, hfov, vfov, pitch) -> list[_Mount]:
    return [
        _Mount(x=p[0], y=p[1], z=p[2], yaw=float(y), hfov=hfov, vfov=vfov, pitch=pitch)
        for p, y in zip(positions, yaws, strict=True)
    ]


def _score(mounts):
    tot, fwd = [], []
    for r in _RANGES:
        seen = covered(mounts, r, _BALL_Z, _N_AZ)
        tot.append(seen.mean())
        fwd.append(seen[_FRONT].mean())
    return min(tot), min(fwd)


def _wrap(a: float) -> float:
    """Signed yaw delta in degrees. Without this a 225 deg -> -75 deg re-aim (really +60)
    prints as -300."""
    return math.degrees((a + math.pi) % (2 * math.pi) - math.pi)


def _optimise(positions, hfov, vfov, pitch, seed=0, restarts=14, steps=49, passes=6, pin=None):
    """``pin`` maps plate index -> fixed yaw (rad); those plates are not searched."""
    pin = pin or {}
    centre = np.array([math.atan2(p[1], p[0]) for p in positions])
    free = [i for i in range(len(positions)) if i not in pin]
    rng = np.random.default_rng(seed)
    best_val, best = -1.0, None
    for k in range(restarts):
        yaws = centre.copy() if k == 0 else rng.uniform(centre - _AIM_CONE, centre + _AIM_CONE)
        for i, v in pin.items():
            yaws[i] = v
        s0 = _score(_mk(positions, yaws, hfov, vfov, pitch))
        val = s0[0] + 0.35 * s0[1]
        for _ in range(passes):
            moved = False
            for i in free:
                for g in np.linspace(centre[i] - _AIM_CONE, centre[i] + _AIM_CONE, steps):
                    trial = yaws.copy()
                    trial[i] = g
                    s = _score(_mk(positions, trial, hfov, vfov, pitch))
                    v = s[0] + 0.35 * s[1]
                    if v > val + 1e-9:
                        val, yaws, moved = v, trial, True
            if not moved:
                break
        if val > best_val:
            best_val, best = val, yaws
    return best, _score(_mk(positions, best, hfov, vfov, pitch))


def main() -> None:
    tmpl = default_mounts()[0]
    vfov, pitch = tmpl.vfov, tmpl.pitch
    base = [(x, y, z) for _, x, y, z in EXISTING]

    print("current 4-camera robot, for reference:")
    cur = default_mounts()
    s = _score(cur)
    print(f"  worst-range coverage {s[0]*100:.1f}%   forward+-30 {s[1]*100:.1f}%")
    print(f"  blind arcs @1.0 m: "
          f"{', '.join(f'{a:.0f}..{b:.0f}' for a, b in gaps(covered(cur, 1.0, _BALL_Z, _N_AZ)))}")

    # The chosen build: a fifth plate dead centre on the rear bumper aimed straight back,
    # with the four existing plates rotated toward the front to close the forward wedge.
    pos = base + [(-0.4572, 0.0, NEW_Z)]
    names = [n for n, *_ in EXISTING] + ["rear_centre"]
    cur_yaw = {n: m.yaw for n, m in zip([n for n, *_ in EXISTING], default_mounts(), strict=True)}

    for hfov_deg in (83.0, 100.0, 120.0):
        hfov = math.radians(hfov_deg)
        yaws, sc = _optimise(pos, hfov, vfov, pitch, pin={4: math.pi})
        m = _mk(pos, yaws, hfov, vfov, pitch)
        print(f"\n{'='*74}\nPROPOSAL — 5 cameras, {hfov_deg:.0f} deg HFOV lenses\n{'='*74}")
        print(f"  {'plate':<14}{'x':>8}{'y':>8}{'z':>8}{'yaw':>8}   {'re-aim':>10}")
        for nm, p, y in zip(names, pos, yaws, strict=True):
            was = cur_yaw.get(nm)
            ch = f"{_wrap(y - was):+.1f} deg" if was is not None else "NEW plate"
            print(f"  {nm:<14}{p[0]:>8.3f}{p[1]:>8.3f}{p[2]:>8.3f}"
                  f"{math.degrees(y):>8.1f}   {ch:>10}")
        print(f"  worst-range coverage {sc[0]*100:.1f}%"
              f"   forward+-30 {sc[1]*100:.1f}%")
        for r in _RANGES:
            seen = covered(m, r, _BALL_Z, _N_AZ)
            g = gaps(seen)
            gs = ", ".join(f"{a:.0f}..{b:.0f}" for a, b in g) if g else "none"
            print(f"    {r:>4.2f} m  covered {seen.mean()*100:5.1f}%   blind: {gs}")


if __name__ == "__main__":
    main()
