"""Best possible FOUR-camera layout when the plates are free to move.

`propose_layout.py` answers "keep the four plates we built, where does a fifth go".
This answers the other question: if nothing were drilled yet, what is the best a
four-camera ring can do? Plate positions slide anywhere on the bumper perimeter (minus
the intake mouth), heights and pitches come off a buildable grid, and every yaw is
searched jointly — all on the same B0610 lens the 5-camera proposal uses, so the result
is 4-vs-5 of the same camera rather than 4-vs-5 of different ones.

    uv run python scripts/belief_diag/optimize_4cam.py
"""

from __future__ import annotations

import math

import numpy as np
from azimuth_coverage import BODY_HZ, EGO_Z, covered, gaps  # noqa: E402  (same directory)

from pwrdrive.belief.sensor import B0610_HFOV_DEG, B0610_VFOV_DEG, _Mount

HALF = 0.4572  # bumper half-width, m
_BALL_Z = 0.075
_ROBOT_Z = 0.35
_RANGES = (0.75, 1.0, 1.5, 2.5, 4.0)
_AIM_CONE = math.radians(60.0)
_MIN_SEP = 0.30  # two plates cannot share a corner bracket

# The intake flips up across the front bumper, so the middle of the front face is not a
# mounting point (propose_layout.py, Adam). Everything else on the perimeter is fair game.
_INTAKE_HALF_WIDTH = 0.28

# Buildable heights above carpet: the two rear plates today, a mid rail, and the highest
# point that still clears the stowed intake. Sim z adds back BODY_HZ - EGO_Z.
_Z_ABOVE_CARPET = (0.253, 0.360, 0.475)
_PITCHES = (10.0, 15.0, 20.0, 25.0, 30.0)

# Cells worth searching hard. The full 3x5 sweep (see git history of this file) showed the
# worst-range term saturates at 75.3% wherever the vertical FOV stops binding, so only the
# tallest such mounts are interesting: height buys floor shadow behind bumps, and 30 deg of
# pitch is the practical limit before the horizon leaves a 70 deg frame.
_FINAL_CELLS = ((0.360, 20.0), (0.360, 25.0), (0.475, 30.0))

_N_SEARCH = 720
_N_REPORT = 1440
_HFOV = math.radians(B0610_HFOV_DEG)
_VFOV = math.radians(B0610_VFOV_DEG)


def _perimeter(n: int = 96) -> list[tuple[float, float]]:
    """Candidate plate positions, walking the bumper square, intake mouth removed."""
    out = []
    for k in range(n):
        s = 8 * HALF * k / n  # arc length around the square
        side, u = divmod(s, 2 * HALF)
        u -= HALF
        x, y = [(HALF, u), (-u, HALF), (-HALF, -u), (u, -HALF)][int(side)]
        if x > HALF - 1e-6 and abs(y) < _INTAKE_HALF_WIDTH:
            continue
        out.append((round(x, 4), round(y, 4)))
    return out


class _Scorer:
    """Vectorised (range x azimuth) frustum test. The search evaluates this ~10^5 times,
    so the ranges are stacked into one array instead of looped."""

    def __init__(self, n_az: int, z_above: float, pitch: float):
        az = np.linspace(-np.pi, np.pi, n_az, endpoint=False)
        r = np.array(_RANGES)[:, None]
        self.tx = r * np.cos(az)
        self.ty = r * np.sin(az)
        self.front = np.abs(az) < math.radians(30.0)
        self.cam_z = z_above  # already includes the EGO_Z - BODY_HZ offset
        self.pitch = pitch

    def seen(self, pos, yaws) -> np.ndarray:
        out = np.zeros(self.tx.shape, dtype=bool)
        for (mx, my), yaw in zip(pos, yaws, strict=True):
            dx, dy = self.tx - mx, self.ty - my
            cy, sy = math.cos(yaw), math.sin(yaw)
            fwd = dx * cy + dy * sy
            lat = -dx * sy + dy * cy
            rh = np.hypot(fwd, lat)
            elev = np.arctan2(_BALL_Z - self.cam_z, np.maximum(rh, 1e-6))
            out |= ((fwd > 0)
                    & (np.abs(np.arctan2(lat, fwd)) < _HFOV / 2)
                    & (np.abs(elev + self.pitch) < _VFOV / 2))
        return out

    def score(self, pos, yaws) -> tuple[float, float, float]:
        s = self.seen(pos, yaws)
        per_range = s.mean(axis=1)
        return (float(per_range.min()), float(s[:, self.front].mean(axis=1).min()),
                float(per_range.mean()))

    def objective(self, pos, yaws) -> float:
        """Close the ring first, then weight the forward sector — the same weighting the
        5-camera search used, so both proposals are being asked for the same thing.

        The third term only breaks ties. Four 98 deg cameras saturate the worst-range term
        at 75.3% from eight different (height, pitch) cells, and without it the winner is
        whichever tie the search reaches first — which cost 9 points of coverage at 4 m.
        """
        tot, fwd, mean = self.score(pos, yaws)
        return tot + 0.35 * fwd + 0.15 * mean


def _legal(pos) -> bool:
    for i in range(len(pos)):
        for j in range(i + 1, len(pos)):
            if math.dist(pos[i], pos[j]) < _MIN_SEP:
                return False
    return True


def _outward(p) -> float:
    return math.atan2(p[1], p[0])


def _mk(pos, yaws, z_sim, pitch) -> list[_Mount]:
    return [
        _Mount(x=p[0], y=p[1], z=z_sim, yaw=float(y), hfov=_HFOV, vfov=_VFOV, pitch=pitch)
        for p, y in zip(pos, yaws, strict=True)
    ]


def search(sc: _Scorer, seed: int = 0, restarts: int = 12, passes: int = 6, yaw_steps: int = 33):
    cand = _perimeter()
    rng = np.random.default_rng(seed)
    yaw_off = np.linspace(-_AIM_CONE, _AIM_CONE, yaw_steps)
    best_val, best = -1.0, None

    for k in range(restarts):
        if k == 0:  # seeded from the obvious diamond: four corners aimed outward
            pos = [(HALF, HALF), (-HALF, HALF), (-HALF, -HALF), (HALF, -HALF)]
        else:
            while True:
                pos = [cand[i] for i in rng.choice(len(cand), 4, replace=False)]
                if _legal(pos):
                    break
        yaws = np.array([_outward(p) for p in pos])
        val = sc.objective(pos, yaws)

        for _ in range(passes):
            moved = False
            for i in range(4):
                for c in cand:
                    trial_pos = list(pos)
                    trial_pos[i] = c
                    if not _legal(trial_pos):
                        continue
                    base = _outward(c)
                    for off in yaw_off:
                        trial_yaws = yaws.copy()
                        trial_yaws[i] = base + off
                        v = sc.objective(trial_pos, trial_yaws)
                        if v > val + 1e-9:
                            val, pos, yaws, moved = v, trial_pos, trial_yaws, True
            if not moved:
                break
        if val > best_val:
            best_val, best = val, (list(pos), yaws.copy())
    return best_val, best


def main(sweep: bool = False) -> None:
    offset = EGO_Z - BODY_HZ  # sim z carries this, coverage subtracts it back out
    cells = [(z, p) for z in _Z_ABOVE_CARPET for p in _PITCHES] if sweep else list(_FINAL_CELLS)
    kw = {} if sweep else {"restarts": 24, "passes": 8, "yaw_steps": 49}
    best = None
    for z_above, pitch_deg in cells:
        sc = _Scorer(_N_SEARCH, z_above, math.radians(pitch_deg))
        val, (pos, yaws) = search(sc, **kw)
        tot, fwd, mean = sc.score(pos, yaws)
        print(f"  z {z_above:.3f} m  pitch {pitch_deg:>4.0f} deg -> "
              f"worst-range {tot*100:5.1f}%   forward+-30 {fwd*100:5.1f}%   "
              f"mean-range {mean*100:5.1f}%")
        if best is None or val > best[0]:
            best = (val, z_above, pitch_deg, pos, yaws)

    _, z_above, pitch_deg, pos, yaws = best
    z_sim = round(z_above - offset, 3)
    pitch = math.radians(pitch_deg)
    m = _mk(pos, yaws, z_sim, pitch)

    print(f"\n{'='*74}\nOPTIMAL 4-CAMERA LAYOUT — B0610 ({B0610_HFOV_DEG:.0f} deg H), "
          f"{z_above:.3f} m up, {pitch_deg:.0f} deg down\n{'='*74}")
    print(f"  {'plate':<8}{'x':>9}{'y':>9}{'z_sim':>9}{'yaw':>9}{'off normal':>13}")
    for i, (p, y) in enumerate(zip(pos, yaws, strict=True)):
        off = math.degrees((y - _outward(p) + math.pi) % (2 * math.pi) - math.pi)
        print(f"  cam{i:<5}{p[0]:>9.4f}{p[1]:>9.4f}{z_sim:>9.3f}"
              f"{math.degrees(y):>9.1f}{off:>+12.1f}")

    for tgt_z, label in ((_BALL_Z, "fuel"), (_ROBOT_Z, "robot")):
        print(f"  target: {label}")
        for r in _RANGES:
            seen = covered(m, r, tgt_z, _N_REPORT)
            g = gaps(seen)
            gs = ", ".join(f"{a:.0f}..{b:.0f}" for a, b in g) if g else "none"
            print(f"    {r:>4.2f} m  covered {seen.mean()*100:5.1f}%   blind: {gs}")

    print("\n  paste into sensor.py:")
    for i, (p, y) in enumerate(zip(pos, yaws, strict=True)):
        print(f'    ("cam{i}", {p[0]:.4f}, {p[1]:.4f}, {z_sim:.3f}, '
              f'{math.degrees(y):.1f}, {pitch_deg:.1f}),')


if __name__ == "__main__":
    import sys

    main(sweep="--sweep" in sys.argv)
