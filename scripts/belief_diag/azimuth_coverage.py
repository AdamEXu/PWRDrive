"""Azimuth coverage of the camera ring, as a function of range.

Answers "from where can the robot see anything at all", independently of the detector:
pure frustum geometry, mount parallax included. A gap here is a direction in which the
robot is blind no matter how good the perception stack gets.

    uv run python scripts/belief_diag/azimuth_coverage.py
"""

from __future__ import annotations

import math

import numpy as np

from pwrdrive.belief.sensor import _Mount, default_mounts

_BALL_Z = 0.075
_ROBOT_Z = 0.35
BODY_HZ = 0.25
EGO_Z = 0.10


def covered(mounts: list[_Mount], rng_m: float, target_z: float, n: int = 2880) -> np.ndarray:
    """Boolean over n azimuths: is a target at (rng_m, azimuth, target_z) in any frustum?"""
    az = np.linspace(-np.pi, np.pi, n, endpoint=False)
    tx, ty = rng_m * np.cos(az), rng_m * np.sin(az)
    cam_h = (EGO_Z - BODY_HZ)
    seen = np.zeros(n, dtype=bool)
    for m in mounts:
        dx, dy = tx - m.x, ty - m.y
        cy, sy = math.cos(m.yaw), math.sin(m.yaw)
        fwd = dx * cy + dy * sy
        lat = -dx * sy + dy * cy
        r_h = np.hypot(fwd, lat)
        bearing = np.arctan2(lat, fwd)
        elev = np.arctan2(target_z - (cam_h + m.z), np.maximum(r_h, 1e-6))
        seen |= (
            (fwd > 0)
            & (np.abs(bearing) < m.hfov / 2)
            & (np.abs(elev + m.pitch) < m.vfov / 2)
        )
    return seen


def gaps(seen: np.ndarray) -> list[tuple[float, float]]:
    """Contiguous blind arcs in degrees, wrapped."""
    n = seen.size
    deg = 360.0 / n
    out = []
    idx = np.flatnonzero(~seen)
    if idx.size == 0:
        return []
    if idx.size == n:
        return [(-180.0, 180.0)]
    blind = ~seen
    start = None
    order = np.roll(np.arange(n), -int(np.flatnonzero(seen)[0]))
    for k in order:
        if blind[k] and start is None:
            start = k
        elif not blind[k] and start is not None:
            a = (start * deg - 180.0) % 360.0
            b = (k * deg - 180.0) % 360.0
            out.append((a, b))
            start = None
    if start is not None:
        out.append(((start * deg - 180.0) % 360.0, (order[0] * deg - 180.0) % 360.0))
    return out


def report(name: str, mounts: list[_Mount]) -> None:
    print(f"\n=== {name} ({len(mounts)} cameras) ===")
    for tgt_z, label in ((_BALL_Z, "fuel"), (_ROBOT_Z, "robot")):
        print(f"  target: {label} (z={tgt_z:.3f})")
        for r in (0.75, 1.0, 1.5, 2.5, 4.0):
            seen = covered(mounts, r, tgt_z)
            frac = seen.mean()
            g = gaps(seen)
            gs = ", ".join(f"{a:.0f}..{b:.0f}" for a, b in g) if g else "none"
            print(f"    {r:>4.2f} m  covered {frac*100:5.1f}%   blind arcs: {gs}")


# -- 5-camera search ----------------------------------------------------------------------

# Physical plates: the four existing ones plus a rear-centre plate. 4 x 83 deg = 332 < 360,
# so no four-camera aiming can close the ring; five gives 415 deg, i.e. 55 deg of seam
# overlap to spend on parallax.
_POSITIONS = [
    (0.081, 0.324),
    (0.136, -0.324),
    (-0.081, 0.324),
    (-0.297, -0.297),
    (-0.297, 0.0),
]
# A camera bolted to a corner plate can only look outward — aim it inward and it stares
# through the robot's own superstructure. The four real mounts sit within 31 deg of their
# outward normal, so 60 deg is a generous but still buildable envelope.
_AIM_CONE_DEG = 60.0
_RANGES = (0.75, 1.0, 1.5, 2.5, 4.0)
_N_AZ = 1440


def _outward(pos: tuple[float, float]) -> float:
    return math.atan2(pos[1], pos[0])


def _mounts_from_yaws(yaws, template: _Mount) -> list[_Mount]:
    return [
        _Mount(x=x, y=y, z=template.z, yaw=float(yw), hfov=template.hfov,
               vfov=template.vfov, pitch=template.pitch)
        for (x, y), yw in zip(_POSITIONS, yaws, strict=True)
    ]


_AZ = np.linspace(-np.pi, np.pi, _N_AZ, endpoint=False)
_FRONT = np.abs(_AZ) < np.radians(30.0)


def score(mounts: list[_Mount]) -> tuple[float, float]:
    """(worst-range total coverage, worst-range forward+-30 coverage)."""
    tot, fwd = [], []
    for r in _RANGES:
        seen = covered(mounts, r, _BALL_Z, _N_AZ)
        tot.append(seen.mean())
        fwd.append(seen[_FRONT].mean())
    return min(tot), min(fwd)


def _objective(mounts: list[_Mount]) -> float:
    """Close the ring first, then weight the forward sector — the intake and every head-on
    duel live there, but a policy blind to 90 deg is worse than one weak at 0 deg."""
    tot, fwd = score(mounts)
    return tot + 0.35 * fwd


def search(
    seed: int = 0, restarts: int = 40, sweep_steps: int = 61, passes: int = 6, template=None
):
    base = template if template is not None else default_mounts()[0]
    rng = np.random.default_rng(seed)
    centre = np.array([_outward(p) for p in _POSITIONS])
    half = math.radians(_AIM_CONE_DEG)
    best_val, best_yaws = -1.0, None
    for k in range(restarts):
        yaws = centre.copy() if k == 0 else rng.uniform(centre - half, centre + half)
        val = _objective(_mounts_from_yaws(yaws, base))
        for _ in range(passes):
            improved = False
            for i in range(len(yaws)):
                grid = np.linspace(centre[i] - half, centre[i] + half, sweep_steps)
                for g in grid:
                    trial = yaws.copy()
                    trial[i] = g
                    v = _objective(_mounts_from_yaws(trial, base))
                    if v > val + 1e-9:
                        val, yaws, improved = v, trial, True
            if not improved:
                break
        if val > best_val:
            best_val, best_yaws = val, yaws
    return best_yaws, score(_mounts_from_yaws(best_yaws, base))


def _wide(template: _Mount, hfov_deg: float) -> _Mount:
    return _Mount(x=0.0, y=0.0, z=template.z, yaw=0.0, hfov=math.radians(hfov_deg),
                  vfov=template.vfov, pitch=template.pitch)


if __name__ == "__main__":
    tmpl = default_mounts()[0]
    report("current A-bot", default_mounts())

    names = ["front_left", "front_right", "rear_left", "rear_right", "rear_centre"]
    for ncam, hfov_deg in ((5, 83.0), (5, 120.0)):
        globals()["_POSITIONS"] = _POSITIONS[:ncam]
        t = _wide(tmpl, hfov_deg)
        yaws, s = search(restarts=12, sweep_steps=49, passes=5, template=t)
        print(f"\n--- {ncam} cameras @ {hfov_deg:.0f} deg HFOV: aiming ---")
        for nm, p, y in zip(names, _POSITIONS, yaws, strict=False):
            off = math.degrees((y - _outward(p) + math.pi) % (2 * math.pi) - math.pi)
            print(f"  {nm:<12} yaw {math.degrees(y):+7.1f}   ({off:+.1f} off outward normal)")
        report(f"{ncam}-cam @ {hfov_deg:.0f} deg", _mounts_from_yaws(yaws, t))


