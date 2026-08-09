"""Camera-ring coverage geometry from the real intrinsics + reconciled mounts.

Answers, in the robot body frame:
  - the true per-camera angular extents (asymmetric principal point + Brown-Conrady),
  - the azimuth blind arcs of the four-camera ring vs range, at fuel height,
  - the dead-ahead visibility profile and where a floor ball vanishes,
  - how long a ball is invisible before it reaches the intake capture volume.

    uv run python scripts/perception/coverage_geometry.py
"""

from __future__ import annotations

import math

import numpy as np

from pwrdrive.perception.calibration import CAMERA_CALIB
from pwrdrive.render.cameras import CAMERA_ORDER, reconciled_mounts

BALL_R = 0.075  # m, fuel radius (belief/sensor._BALL_RADIUS)
ROBOT_TGT_Z = 0.35  # m, robot-target reference height used by belief/sensor
BUMPER_HALF = 0.4572  # m, config.models.RobotParams.bumper_length / 2
CAPTURE_X = (0.45, 0.71)  # m, IntakeConfig capture_center.x +- capture_half.x


def undistort_norm(u, v, calib, iters=30):
    """Distorted pixel -> normalized pinhole ray (xn, yn). Same Newton solve as
    perception.fuel_detect.undistort_point / cv2.undistortPoints."""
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


def real_extents(name):
    """(left, right, up, down) half-angles in degrees for the REAL camera.

    Image +u is the camera's right (robot-frame clockwise, i.e. negative bearing);
    image +v is down. Reported as positive magnitudes toward each side.
    """
    c = CAMERA_CALIB[name]
    w, h = c.width, c.height
    cx, cy = c.K[0, 2], c.K[1, 2]
    # Mid-edge pixels: the extreme along each axis through the principal point.
    xl, _ = undistort_norm(0.0, cy, c)
    xr, _ = undistort_norm(w - 1.0, cy, c)
    _, yt = undistort_norm(cx, 0.0, c)
    _, yb = undistort_norm(cx, h - 1.0, c)
    return (
        math.degrees(math.atan(-xl)),
        math.degrees(math.atan(xr)),
        math.degrees(math.atan(-yt)),
        math.degrees(math.atan(yb)),
    )


def pinhole_extents(name):
    """Same four half-angles ignoring distortion (pure K)."""
    c = CAMERA_CALIB[name]
    w, h = c.width, c.height
    fx, fy = c.K[0, 0], c.K[1, 1]
    cx, cy = c.K[0, 2], c.K[1, 2]
    return (
        math.degrees(math.atan(cx / fx)),
        math.degrees(math.atan((w - 1 - cx) / fx)),
        math.degrees(math.atan(cy / fy)),
        math.degrees(math.atan((h - 1 - cy) / fy)),
    )


def sim_extents(name):
    """What the SIM renders: MuJoCo fovy is symmetric, hfov from the same fy + width."""
    c = CAMERA_CALIB[name]
    w, h = c.width, c.height
    fy = c.K[1, 1]
    half_v = math.degrees(math.atan((h / 2) / fy))
    half_h = math.degrees(math.atan((w / 2) / fy))
    return (half_h, half_h, half_v, half_v)


class Cam:
    """A mount + its four half-angles (deg), in the robot body frame."""

    def __init__(self, name, mount, ext, cam_height):
        self.name = name
        self.x, self.y = mount.x, mount.y
        self.z = cam_height
        self.yaw = mount.yaw
        self.pitch = mount.pitch  # +ve = nose-down
        self.l, self.r, self.u, self.d = (math.radians(a) for a in ext)

    def sees(self, tx, ty, tz):
        """Vectorized visibility of a point (robot-frame)."""
        dx, dy = np.asarray(tx) - self.x, np.asarray(ty) - self.y
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        fwd = dx * cy + dy * sy
        lat = -dx * sy + dy * cy
        rh = np.hypot(fwd, lat)
        bearing = np.arctan2(lat, fwd)  # +ve = camera left
        elev = np.arctan2(np.asarray(tz) - self.z, np.maximum(rh, 1e-9)) + self.pitch
        return (fwd > 0) & (bearing < self.l) & (bearing > -self.r) & (elev < self.u) & (elev > -self.d)


def build(ext_fn, pitch_deg=0.0):
    mounts = reconciled_mounts()
    out = []
    for n in CAMERA_ORDER:
        m = mounts[n]
        cam = Cam(n, m, ext_fn(n), m.z)  # mount z IS carpet-relative (core.model camroot)
        if pitch_deg:
            cam.pitch = math.radians(pitch_deg)
        out.append(cam)
    return out


def blind_arcs(cams, rng_m, tz, n=7200):
    az = np.linspace(-np.pi, np.pi, n, endpoint=False)
    tx, ty = rng_m * np.cos(az), rng_m * np.sin(az)
    seen = np.zeros(n, bool)
    for c in cams:
        seen |= c.sees(tx, ty, tz)
    return az, seen


def arcs_from_mask(az, seen):
    n = az.size
    if seen.all():
        return []
    if not seen.any():
        return [(-180.0, 180.0)]
    blind = ~seen
    start = int(np.flatnonzero(seen)[0])
    order = np.roll(np.arange(n), -start)
    out, s = [], None
    for k in order:
        if blind[k] and s is None:
            s = k
        elif not blind[k] and s is not None:
            out.append((math.degrees(az[s]), math.degrees(az[k])))
            s = None
    if s is not None:
        out.append((math.degrees(az[s]), math.degrees(az[order[0]])))
    return out


def fmt_arcs(arcs):
    if not arcs:
        return "none"
    return ", ".join(f"[{a:+7.2f} .. {b:+7.2f}] ({(b - a) % 360:5.2f} deg)" for a, b in arcs)


def dead_ahead_profile(cams, tz, rmax=6.0, step=0.001):
    """Visible range intervals along the robot's +x axis."""
    r = np.arange(step, rmax, step)
    seen = np.zeros(r.size, bool)
    per = {}
    for c in cams:
        s = c.sees(r, np.zeros_like(r), tz)
        per[c.name] = s
        seen |= s
    return r, seen, per


def first_visible_range(cams, az_deg, tz, rmax=6.0, step=0.001):
    r = np.arange(step, rmax, step)
    a = math.radians(az_deg)
    seen = np.zeros(r.size, bool)
    for c in cams:
        seen |= c.sees(r * math.cos(a), r * math.sin(a), tz)
    return r, seen


def closest_forward(cams, tz=BALL_R):
    """(range, azimuth) of the closest point in the forward hemisphere any camera sees."""
    best = (float("inf"), 0.0)
    for a10 in range(-900, 901):
        a = a10 / 10.0
        r, seen = first_visible_range(cams, a, tz)
        idx = np.flatnonzero(seen)
        if idx.size and r[idx[0]] < best[0]:
            best = (r[idx[0]], a)
    return best


def never_visible_cone(cams, rmax=6.0, tz=BALL_R):
    """Azimuths (deg) at which a floor target is invisible at EVERY range out to rmax."""
    out = []
    for a10 in range(-1800, 1801):
        a = a10 / 10.0
        _, seen = first_visible_range(cams, a, tz, rmax=rmax)
        if not seen.any():
            out.append(a)
    return out


def main():
    print("=" * 78)
    print("1. PER-CAMERA ANGULAR EXTENTS (half-angles, degrees)")
    print("=" * 78)
    print(f"{'camera':<13} {'model':<9} {'left':>7} {'right':>7} {'HFOV':>7} "
          f"{'up':>7} {'down':>7} {'VFOV':>7}")
    for n in CAMERA_ORDER:
        for label, fn in (("real", real_extents), ("pinhole", pinhole_extents),
                          ("sim", sim_extents)):
            l, r, u, d = fn(n)
            print(f"{n:<13} {label:<9} {l:7.2f} {r:7.2f} {l + r:7.2f} "
                  f"{u:7.2f} {d:7.2f} {u + d:7.2f}")
    print()
    print("mounts (robot frame, x fwd / y left / z above carpet, yaw CCW, pitch +down):")
    for n, m in reconciled_mounts().items():
        print(f"  {n:<13} x={m.x:+.4f}  y={m.y:+.4f}  z={m.z:.4f}  "
              f"yaw={math.degrees(m.yaw):+8.3f}  pitch={math.degrees(m.pitch):+.1f}")

    for label, ext_fn in (("REAL (distortion + true principal point)", real_extents),
                          ("SIM (symmetric MuJoCo fovy)", sim_extents)):
        cams = build(ext_fn)
        print()
        print("=" * 78)
        print(f"2. AZIMUTH BLIND ARCS vs RANGE  --  {label}")
        print("=" * 78)
        for tz, tag in ((BALL_R, f"fuel  z={BALL_R}"), (ROBOT_TGT_Z, f"robot z={ROBOT_TGT_Z}")):
            print(f"  target {tag}")
            for rr in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 50.0):
                az, seen = blind_arcs(cams, rr, tz)
                arcs = arcs_from_mask(az, seen)
                print(f"    r={rr:>5.2f} m  covered {seen.mean() * 100:5.1f}%  "
                      f"blind: {fmt_arcs(arcs)}")

    cams = build(real_extents)
    print()
    print("=" * 78)
    print("3. DEAD AHEAD (azimuth 0), floor ball centre z=0.075")
    print("=" * 78)
    r, seen, per = dead_ahead_profile(cams, BALL_R)
    for name, s in per.items():
        idx = np.flatnonzero(s)
        if idx.size:
            print(f"  {name:<13} visible on r = [{r[idx[0]]:.3f} .. {r[idx[-1]]:.3f}] m"
                  f"   (contiguous={np.all(np.diff(idx) == 1)})")
        else:
            print(f"  {name:<13} NEVER sees dead ahead")
    idx = np.flatnonzero(seen)
    if idx.size:
        print(f"  ANY camera    first visible at r = {r[idx[0]]:.3f} m from robot centre")
    else:
        print("  ANY camera    NEVER — dead ahead is blind at every range to 6 m")

    print()
    print("=" * 78)
    print("4. NEAR-AZIMUTH SWEEP: min visible range vs azimuth (fuel on floor)")
    print("=" * 78)
    print(f"  {'az(deg)':>8} {'min visible r (m)':>19}   camera")
    for a in range(-40, 41, 2):
        r, seen = first_visible_range(cams, a, BALL_R)
        idx = np.flatnonzero(seen)
        if idx.size == 0:
            print(f"  {a:>8} {'BLIND to 6 m':>19}")
            continue
        r0 = r[idx[0]]
        who = [c.name for c in cams
               if bool(c.sees(np.array([r0 * math.cos(math.radians(a))]),
                              np.array([r0 * math.sin(math.radians(a))]),
                              np.array([BALL_R]))[0])]
        print(f"  {a:>8} {r0:>19.3f}   {','.join(who)}")

    print()
    print("=" * 78)
    print("5. MINIMUM FLOOR RANGE PER CAMERA (fuel centre z=0.075, no azimuth limit)")
    print("=" * 78)
    for c in cams:
        rmin_cam = (c.z - BALL_R) / math.tan(c.d)
        print(f"  {c.name:<13} height {c.z:.4f} m, down half-angle {math.degrees(c.d):5.2f} "
              f"deg -> nearest floor ball {rmin_cam:.3f} m from the camera "
              f"({rmin_cam + math.hypot(c.x, c.y):.3f} m worst case from robot centre)")

    print()
    print("=" * 78)
    print("6. STRAIGHT-LINE INTAKE APPROACH (robot drives +x, ball fixed at lateral y=e)")
    print("=" * 78)
    print(f"  bumper face x = {BUMPER_HALF:.4f} m; capture volume x in "
          f"[{CAPTURE_X[0]:.3f}, {CAPTURE_X[1]:.3f}] m, |y| <= 0.32 (IntakeConfig)")
    step = 0.001
    xs = np.arange(CAPTURE_X[1], 6.0, step)  # ball x as the robot closes on it
    for e in (0.0, 0.10, 0.20, 0.32, 0.45, 0.60, 0.80, 1.00):
        seen = np.zeros(xs.size, bool)
        for c in cams:
            seen |= c.sees(xs, np.full(xs.size, e), np.full(xs.size, BALL_R))
        spans = []
        i = 0
        while i < xs.size:
            if seen[i]:
                j = i
                while j + 1 < xs.size and seen[j + 1]:
                    j += 1
                spans.append((xs[i], xs[j]))
                i = j + 1
            else:
                i += 1
        if not spans:
            print(f"  e={e:.2f} m: NEVER visible between the mouth and x=6 m")
            continue
        x_lost = spans[0][0]  # closest x still in some frustum
        blind_m = x_lost - CAPTURE_X[1]
        times = "  ".join(f"{v}m/s:{blind_m / v * 1000:4.0f}ms" for v in (1.0, 1.5, 2.0, 3.0))
        vis = ", ".join(f"[{a:.2f},{b:.2f}]" for a, b in spans)
        print(f"  e={e:.2f} m: visible x-spans {vis}")
        print(f"           -> blind for the final {blind_m:.3f} m to the mouth  ({times})")

    print()
    print("=" * 78)
    print("7. THE INTAKE MOUTH ITSELF, AND THE BEST-CASE LAST SIGHTING")
    print("=" * 78)
    gx = np.linspace(CAPTURE_X[0], CAPTURE_X[1], 60)
    gy = np.linspace(-0.32, 0.32, 120)
    GX, GY = np.meshgrid(gx, gy, indexing="ij")
    vis = np.zeros(GX.shape, bool)
    for c in cams:
        vis |= c.sees(GX, GY, np.full(GX.shape, BALL_R))
    print(f"  capture-volume footprint visible fraction: {100 * vis.mean():.2f}%")

    az_grid = np.arange(-60.0, 60.001, 0.1)
    for lim in (6.0, 4.0, 3.0, 2.0, 1.5, 1.0):
        blind = np.array([not first_visible_range(cams, a, BALL_R, rmax=lim)[1].any()
                          for a in az_grid])
        spans, i = [], 0
        while i < blind.size:
            if blind[i]:
                j = i
                while j + 1 < blind.size and blind[j + 1]:
                    j += 1
                spans.append((az_grid[i], az_grid[j]))
                i = j + 1
            else:
                i += 1
        txt = ", ".join(f"[{a:+.1f},{b:+.1f}] ({b - a:.1f} deg)" for a, b in spans)
        print(f"  forward azimuths with NO visible range under {lim:4.1f} m: {txt}")

    best = closest_forward(cams)
    print(f"  closest a floor ball can EVER be seen in the forward hemisphere: "
          f"{best[0]:.3f} m at azimuth {best[1]:+.1f} deg")
    print(f"  farthest corner of the capture volume from robot centre: "
          f"{math.hypot(CAPTURE_X[1], 0.32):.3f} m -> the mouth is entirely inside the "
          f"minimum-range hole")
    for v in (1.0, 1.5, 2.0, 3.0):
        gap = best[0] - CAPTURE_X[1]
        print(f"    best-case crab approach at {v:.1f} m/s: blind for the last "
              f"{gap:.3f} m = {gap / v * 1000:.0f} ms before the mouth")

    print()
    print("=" * 78)
    print("8. WHAT PITCHING THE PLATES DOWN WOULD BUY (real extents, uniform pitch)")
    print("=" * 78)
    for p in (0, 5, 10, 15, 20, 25, 30):
        cs = build(real_extents, pitch_deg=p)
        _, seen, _ = dead_ahead_profile(cs, BALL_R)
        ahead = "VISIBLE" if seen.any() else "blind at every range"
        _, s1 = blind_arcs(cs, 1.0, BALL_R)
        _, s3 = blind_arcs(cs, 3.0, BALL_R)
        _, sh = blind_arcs(cs, 4.0, ROBOT_TGT_Z)  # can it still see a robot at 4 m?
        extra = f" | closest-ever floor ball {closest_forward(cs)[0]:.3f} m"
        print(f"  pitch {p:>2} deg: dead ahead {ahead:<20} | "
              f"fuel cover @1m {s1.mean() * 100:5.1f}% @3m {s3.mean() * 100:5.1f}% | "
              f"robot cover @4m {sh.mean() * 100:5.1f}%{extra}")

    print()
    print("=" * 78)
    print("9. THE 5-CAMERA B0610 PROPOSAL, both z conventions (belief/sensor.py)")
    print("=" * 78)
    from pwrdrive.belief.sensor import (  # noqa: PLC0415
        B0610_HFOV_DEG,
        B0610_VFOV_DEG,
        PROPOSED_MOUNTS,
    )

    class _P(Cam):
        def __init__(self, name, x, y, z, yaw_deg, pitch_deg):
            self.name, self.x, self.y, self.z = name, x, y, z
            self.yaw, self.pitch = math.radians(yaw_deg), math.radians(pitch_deg)
            self.l = self.r = math.radians(B0610_HFOV_DEG / 2)
            self.u = self.d = math.radians(B0610_VFOV_DEG / 2)

    for shift, label in ((0.0, "z as written (carpet-relative)"),
                         (-0.15, "z - 0.15 (the azimuth_coverage.py convention)")):
        cs = [_P(n, x, y, z + shift, yw, p) for n, x, y, z, yw, p in PROPOSED_MOUNTS]
        _, seen, _ = dead_ahead_profile(cs, BALL_R)
        idx = np.flatnonzero(seen)
        _, s1 = blind_arcs(cs, 1.0, BALL_R)
        az, s15 = blind_arcs(cs, 1.5, BALL_R)
        print(f"  {label}")
        print("    heights: " + ", ".join(f"{c.name}={c.z:.3f}" for c in cs))
        print(f"    dead-ahead floor ball first visible at "
              f"{f'{[idx[0]][0] * 0.001 + 0.001:.3f} m' if idx.size else 'never'}"
              f" | fuel cover @1m {s1.mean() * 100:5.1f}% @1.5m {s15.mean() * 100:5.1f}%"
              f" | blind arcs @1.5m: {fmt_arcs(arcs_from_mask(az, s15))}")


if __name__ == "__main__":
    main()
