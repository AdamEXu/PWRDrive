"""Azimuth coverage of every candidate camera ring, on one convention.

The published 48.3 / 63.4 / 73.0 / 80.5 / 84.7% figures came from
``scripts/belief_diag/azimuth_coverage.py``, which places the cameras 0.15 m BELOW the
mount table (``EGO_Z - BODY_HZ``). That convention is reproduced here so the old
numbers are traceable, but every comparison is made on the corrected carpet-relative
convention that ``core.model`` actually builds.

    uv run python scripts/perception/camera_hw_coverage.py
"""

from __future__ import annotations

import math

import numpy as np

from pwrdrive.perception.calibration import (
    AR0234,
    AR0234_LENS,
    OV2311_CALIB,
    LensSpec,
    derived_calib,
)
from pwrdrive.render.cameras import AR0234_MOUNTS, ov2311_mounts

BALL_Z = 0.075
ROBOT_Z = 0.35
RANGES = (0.75, 1.0, 1.5, 2.5, 4.0)
AR_RES = (1920, 1200)


def undistort_norm(u, v, calib, iters=30):
    """Distorted pixel -> normalized pinhole ray (same Newton solve as fuel_detect)."""
    fx, fy = calib.K[0, 0], calib.K[1, 1]
    cx, cy = calib.K[0, 2], calib.K[1, 2]
    k1, k2, p1, p2, k3 = calib.dist
    x = x0 = (np.asarray(u, float) - cx) / fx
    y = y0 = (np.asarray(v, float) - cy) / fy
    for _ in range(iters):
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        x = (x0 - dx) / radial
        y = (y0 - dy) / radial
    return x, y


def extents(calib):
    """(left, right, up, down) half-angles in degrees through the real lens model."""
    w, h = calib.width, calib.height
    cx, cy = calib.K[0, 2], calib.K[1, 2]
    xl, _ = undistort_norm(0.0, cy, calib)
    xr, _ = undistort_norm(w - 1.0, cy, calib)
    _, yt = undistort_norm(cx, 0.0, calib)
    _, yb = undistort_norm(cx, h - 1.0, calib)
    return (math.degrees(math.atan(-xl)), math.degrees(math.atan(xr)),
            math.degrees(math.atan(-yt)), math.degrees(math.atan(yb)))


def lens_for_hfov(hfov_deg: float, res=AR_RES, sensor=AR0234) -> LensSpec:
    """The rectilinear M12 lens that would give ``hfov_deg`` on ``sensor`` at ``res``."""
    f_px = (res[0] / 2.0) / math.tan(math.radians(hfov_deg / 2.0))
    efl = f_px * sensor.pixel_pitch_um / 1000.0 * (sensor.native_res[0] / res[0])
    return LensSpec(f"hypothetical {efl:.2f} mm M12", efl, None, None,
                    source="derived from a target HFOV, not a product")


class Cam:
    def __init__(self, x, y, z, yaw_rad, ext, pitch_rad=0.0):
        self.x, self.y, self.z, self.yaw, self.pitch = x, y, z, yaw_rad, pitch_rad
        self.l, self.r, self.u, self.d = (math.radians(a) for a in ext)

    def sees(self, tx, ty, tz):
        dx, dy = np.asarray(tx) - self.x, np.asarray(ty) - self.y
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        fwd = dx * cy + dy * sy
        lat = -dx * sy + dy * cy
        bearing = np.arctan2(lat, np.maximum(fwd, 1e-12))
        elev = np.arctan2(np.asarray(tz) - self.z,
                          np.maximum(np.hypot(fwd, lat), 1e-9)) + self.pitch
        return ((fwd > 0) & (bearing < self.l) & (bearing > -self.r)
                & (elev < self.u) & (elev > -self.d))


def ov2311_ring(z_shift=0.0):
    m = ov2311_mounts()
    return [Cam(c.x, c.y, c.z + z_shift, c.yaw, extents(OV2311_CALIB[n]))
            for n, c in m.items()]


def ar0234_ring(n_cams=5, model="efl", hfov_deg=None, z_shift=0.0,
                raise_to=None, pitch_deg=0.0):
    lens = AR0234_LENS if hfov_deg is None else lens_for_hfov(hfov_deg)
    calib = derived_calib("ar", AR0234, lens, AR_RES,
                          match_vendor_hfov=(model == "vendor" and hfov_deg is None))
    ext = extents(calib)
    out = []
    for name, x, y, z, yaw_deg, plate_pitch, _st in AR0234_MOUNTS[:n_cams]:
        if raise_to is not None:
            z = max(z, raise_to) if isinstance(raise_to, float) else raise_to[name]
        out.append(Cam(x, y, z + z_shift, math.radians(yaw_deg), ext,
                       math.radians(pitch_deg or plate_pitch)))
    return out


def covered(cams, rng, tz, n=7200):
    az = np.linspace(-np.pi, np.pi, n, endpoint=False)
    seen = np.zeros(n, bool)
    for c in cams:
        seen |= c.sees(rng * np.cos(az), rng * np.sin(az), tz)
    return az, seen


def forward_wedge(cams, rng, tz, n=7200):
    """Width (deg) of the blind arc containing azimuth 0 at this range, and its bounds."""
    az, seen = covered(cams, rng, tz, n)
    i0 = int(np.argmin(np.abs(az)))
    if seen[i0]:
        return 0.0, (0.0, 0.0)
    lo = i0
    while not seen[lo % n]:
        lo -= 1
    hi = i0
    while not seen[hi % n]:
        hi += 1
    return math.degrees(az[(hi) % n] - az[(lo + 1) % n]) % 360, (
        math.degrees(az[(lo + 1) % n]), math.degrees(az[hi % n]))


def hfov_of(cams):
    return math.degrees(cams[0].l + cams[0].r)


def row(label, cams, tz):
    cov = " ".join(f"{100 * covered(cams, r, tz)[1].mean():5.1f}" for r in RANGES)
    w, (a, b) = forward_wedge(cams, 1.5, tz)
    return (f"  {label:<34} {len(cams)}x{hfov_of(cams):5.1f}  {cov}   "
            f"{w:5.1f} [{a:+6.1f},{b:+6.1f}]")


def main():
    layouts = [
        ("OV2311 4-cam, legacy z-0.15", ov2311_ring(z_shift=-0.15)),
        ("OV2311 4-cam, as-built z", ov2311_ring()),
        ("AR0234 4-cam, as-built plates", ar0234_ring(4)),
        ("AR0234 5-cam (4 built + 1 new)", ar0234_ring(5)),
        ("AR0234 5-cam, vendor-FOV bracket", ar0234_ring(5, model="vendor")),
        ("AR0234 5-cam, 98 deg lens (assumed)", ar0234_ring(5, hfov_deg=98.0)),
        ("AR0234 5-cam, 120 deg lens", ar0234_ring(5, hfov_deg=120.0)),
    ]
    for tz, tag in ((ROBOT_Z, "OPPONENT ROBOT z=0.35"), (BALL_Z, "FUEL z=0.075")):
        print("=" * 108)
        print(f"AZIMUTH COVERAGE (%) vs RANGE  --  target {tag}")
        print("=" * 108)
        print(f"  {'layout':<34} {'ring':>10}  " +
              " ".join(f"{r:>5.2f}" for r in RANGES) + "   fwd wedge @1.5 m")
        for label, cams in layouts:
            print(row(label, cams, tz))
        print()

    print("=" * 108)
    print("DEAD-AHEAD (azimuth 0): first range at which ANY camera sees the target")
    print("=" * 108)
    r = np.arange(0.05, 8.0, 0.005)
    for label, cams in layouts:
        line = []
        for tz, tag in ((ROBOT_Z, "robot"), (BALL_Z, "fuel")):
            seen = np.zeros(r.size, bool)
            for c in cams:
                seen |= c.sees(r, np.zeros_like(r), tz)
            idx = np.flatnonzero(seen)
            line.append(f"{tag} {f'{r[idx[0]]:.3f} m' if idx.size else 'NEVER (<8 m)':>13}")
        print(f"  {label:<34}  " + "   ".join(line))

    print()
    print("=" * 108)
    print("MOUNT-HEIGHT SWEEP on the 5-cam AR0234 ring (all five raised together)")
    print("=" * 108)
    print(f"  {'z (m)':>6}  " + " ".join(f"{r:>5.2f}" for r in RANGES) +
          "   nearest floor ball   dead-ahead robot")
    for z in (0.25, 0.30, 0.35, 0.40, 0.45, 0.4937, 0.55):
        cams = ar0234_ring(5, raise_to={n: z for n, *_ in AR0234_MOUNTS})
        cov = " ".join(f"{100 * covered(cams, rr, ROBOT_Z)[1].mean():5.1f}" for rr in RANGES)
        rmin = (z - BALL_Z) / math.tan(cams[0].d)
        seen = np.zeros(r.size, bool)
        for c in cams:
            seen |= c.sees(r, np.zeros_like(r), ROBOT_Z)
        idx = np.flatnonzero(seen)
        ahead = f"{r[idx[0]]:.3f} m" if idx.size else "never"
        print(f"  {z:6.3f}  {cov}   {rmin:16.3f} m   {ahead:>16}")


if __name__ == "__main__":
    main()
