"""Bumper-band geometry, error budget, and velocity-filter numbers for robot detection.

Everything docs/robot_detection.md quotes is produced here.

    uv run python scripts/perception/bumper_geometry.py

Sections
  1  band pixel geometry per mount height and range
  2  range-error law for the two estimators (known-height EDGE, known-height SPAN)
  3  systematic bias: mount height, mount pitch, target standing on the BUMP
  4  partial visibility -> covariance (horizontal truncation, vertical truncation)
  5  velocity: steady-state Kalman accuracy vs revisit rate, and coast degradation
  6  segmentation cost at the two AR0234 modes
"""

from __future__ import annotations

import time

import numpy as np

# --- rule + hardware constants ---------------------------------------------------------
BAND_LO = 0.0635      # BUMPER ZONE floor, m (manual.md:366, glossary p161: 2.5 in)
BAND_HI = 0.14605     # BUMPER ZONE ceiling, m (5.75 in)
BAND_H = BAND_HI - BAND_LO
HALF_W = 0.4572       # bumper footprint half-extent, m (RobotParams.bumper_width/2)
BUMP_H = 0.16542      # BUMP crest, m (assets/field/rebuilt_2026_v2.toml)

F_AR0234 = 1186.67    # px at 1920x1200 (calibration.paraxial_focal_px)
F_AR0234_BIN = 593.33  # px at 960x600
F_OV2311 = 455.3      # px at 800x600, measured (robot_code.md §3)

MOUNTS = {              # metres above carpet
    "front (as-built plate C)": 0.4937,
    "rear (as-built plate B)": 0.2527,
    "rear raised to plate A": 0.4747,
    "trench-limit mount": 0.5652,
}

VMAX, AMAX = 4.4, 6.2   # m/s, m/s^2 (docs/swerve_envelope_calibration.md)


def rule(t: str) -> None:
    print(f"\n{'=' * 78}\n{t}\n{'=' * 78}")


# --- 1. band pixel geometry -------------------------------------------------------------


def band_rows(h: float, r: float, f: float) -> tuple[float, float]:
    """Rows below the horizon of the band's top and bottom edges (pitch 0).

    v - cy = f * (h - z) / r, so an edge at known height z is a known row offset.
    """
    return f * (h - BAND_HI) / r, f * (h - BAND_LO) / r


def sec1() -> None:
    rule("1. BAND PIXEL GEOMETRY  (AR0234, f=1186.7 px at 1920x1200, pitch 0)")
    ranges = [0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
    print(f"{'mount z':<26}" + "".join(f"{r:>8.2f}m" for r in ranges))
    for name, h in MOUNTS.items():
        cells = []
        for r in ranges:
            top, bot = band_rows(h, r, F_AR0234)
            cells.append("  ABOVE" if top <= 0 else f"{bot - top:8.1f}")
        print(f"{name + ' band px':<26}" + "".join(cells))
    print("\nrow offset of the TOP edge below the horizon (px); >600 = off the bottom of frame")
    for name, h in MOUNTS.items():
        print(f"{name + ' v_top':<26}"
              + "".join(f"{band_rows(h, r, F_AR0234)[0]:8.1f}" for r in ranges))
    print("\nband px is IDENTICAL for every mount height (f*BAND_H/r) — mount height changes")
    print("WHERE the band sits, never how tall it is. Pixel budget: "
          + ", ".join(f"{r:g}m={F_AR0234 * BAND_H / r:.0f}px" for r in (1, 2, 4, 6, 8, 12)))
    for lab, ff in (("binned 960x600", F_AR0234_BIN), ("OV2311 800x600", F_OV2311)):
        print(f"{lab}: "
              + ", ".join(f"{r:g}m={ff * BAND_H / r:.1f}px" for r in (1, 2, 4, 6)))


# --- 2. the two range estimators --------------------------------------------------------


def sigma_edge(r: float, h: float, z_edge: float, f: float, sig_v: float) -> float:
    """sigma_r for ranging off ONE horizontal edge of known height.

    r = f*(h - z_edge)/(v - cy)  =>  dr/dv = -r^2 / (f * (h - z_edge)).
    Same r^2/(h f) law fuel_detect obeys, with h -> the DROP to the edge.
    """
    d = h - z_edge
    return np.inf if d <= 0 else r * r * sig_v / (f * d)


def sigma_span(r: float, f: float, sig_dv: float) -> float:
    """sigma_r for ranging off the band's angular HEIGHT: r = f*BAND_H/dv.

    Algebraically the edge law with drop -> BAND_H = 0.08255 m, but it needs no camera
    height, no pitch and no assumption that the target stands on flat carpet.
    """
    return r * r * sig_dv / (f * BAND_H)


def sec2() -> None:
    rule("2. RANGE-ERROR LAW   sigma_r = r^2 * sigma_v / (f * drop)     [1 px edge noise]")
    ranges = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
    print(f"{'estimator':<34}" + "".join(f"{r:>8.1f}m" for r in ranges))
    for name, h in MOUNTS.items():
        for z, lab in ((BAND_HI, "top edge"), (BAND_LO, "bot edge")):
            drop = h - z
            row = "".join(f"{sigma_edge(r, h, z, F_AR0234, 1.0):8.3f}" for r in ranges)
            print(f"{name[:18] + ' ' + lab:<34}{row}   drop={drop:.4f} m")
    print(f"{'SPAN (both edges, any mount)':<34}"
          + "".join(f"{sigma_span(r, F_AR0234, 1.0):8.3f}" for r in ranges)
          + f"   drop={BAND_H:.4f} m")
    print("\nfuel_detect for comparison (ball bottom edge on carpet, front mount):")
    print(f"{'  fuel, drop = full 0.4937 m':<34}"
          + "".join(f"{sigma_edge(r, 0.4937, 0.0, F_AR0234, 1.0):8.3f}" for r in ranges))
    print("\nRelative error sigma_r/r at 1 px, front mount top edge / span:")
    print("  " + "  ".join(
        f"{r:g}m {sigma_edge(r, 0.4937, BAND_HI, F_AR0234, 1.0) / r:5.1%}/"
        f"{sigma_span(r, F_AR0234, 1.0) / r:5.1%}" for r in ranges))


# --- 3. systematic bias -----------------------------------------------------------------


def sec3() -> None:
    rule("3. SYSTEMATIC BIAS — what breaks the EDGE estimator and not the SPAN estimator")
    print("relative range bias for a 10 mm mount-height error (delta_r/r = delta_h/drop):")
    for name, h in MOUNTS.items():
        d = h - BAND_HI
        print(f"  {name:<26} top-edge {0.010 / d:6.1%}   bottom-edge {0.010 / (h - BAND_LO):6.1%}")
    print("  SPAN                       0.0%  (no camera height in the formula)")

    print("\nrange error from a 1.0 deg mount-PITCH error, delta_r = r^2 * f*dtheta / (f*drop):")
    for name, h in MOUNTS.items():
        d = h - BAND_HI
        print(f"  {name:<26} " + "  ".join(
            f"{r:g}m: {r * r * np.radians(1.0) / d:5.2f} m" for r in (2, 4, 6)))
    print("  SPAN                       pitch cancels in the row DIFFERENCE (2nd order only)")

    print(f"\ntarget standing on the BUMP crest (+{BUMP_H:.3f} m), edge estimator uncorrected:")
    for name, h in MOUNTS.items():
        d_true = h - BAND_HI - BUMP_H
        if d_true <= 0:
            print(f"  {name:<26} top edge is ABOVE the camera horizon -> no range at all")
        else:
            print(f"  {name:<26} reports {(h - BAND_HI) / d_true:5.2f}x the true range")
    print("  SPAN                       exact (elevation cancels)")


# --- 4. partial visibility --------------------------------------------------------------


def sec4() -> None:
    rule("4. PARTIAL VISIBILITY -> COVARIANCE")
    f, h = F_AR0234, 0.4937
    print("HORIZONTAL truncation (another robot / frame edge takes whole COLUMNS).")
    print("Range is unaffected in principle; the edge row is estimated from n_cols samples,")
    print("so sigma_v = sigma_0/sqrt(n_cols) with sigma_0 = 1 px.  Cross-range is what suffers:")
    print("an occluded END means the target centre is unknown along the band by")
    print("U(0, 0.9144 - w_vis) -> sigma_cross = (0.9144 - w_vis)/sqrt(12).\n")
    print(f"{'r':>5} {'band w px':>10} {'vis frac':>9} {'n_cols':>7} "
          f"{'sig_r top':>10} {'sig_r span':>11} {'sig_cross':>10}")
    for r in (1.5, 3.0, 5.0):
        w_px = f * 2 * HALF_W / r
        for frac in (1.0, 0.5, 0.25, 0.1):
            n = max(w_px * frac, 1.0)
            w_vis = 2 * HALF_W * frac
            s_r = sigma_edge(r, h, BAND_HI, f, 1.0 / np.sqrt(n))
            s_span = sigma_span(r, f, np.sqrt(2) / np.sqrt(n))
            s_cross = (2 * HALF_W - w_vis) / np.sqrt(12) if frac < 1.0 else r * 1.0 / f
            print(f"{r:5.1f} {w_px:10.0f} {frac:9.2f} {n:7.0f} "
                  f"{s_r:10.3f} {s_span:11.3f} {s_cross:10.3f}")

    print("\nVERTICAL truncation (BUMP / a nearer bumper cuts the band from BELOW).")
    print("Losing the bottom edge costs the SPAN estimator entirely; the top edge survives.")
    print("If which edge survived is AMBIGUOUS, the drop is only known to lie in")
    print(f"[{0.4937 - BAND_HI:.4f}, {0.4937 - BAND_LO:.4f}] m -> a range scale uncertainty:")
    for name, hh in MOUNTS.items():
        lo, hi = hh - BAND_HI, hh - BAND_LO
        mid = 0.5 * (lo + hi)
        print(f"  {name:<26} +-{(hi - lo) / 2 / mid:5.1%} of range from edge ambiguity alone")
    print("\nMINIMUM VIABLE EVIDENCE: one horizontal chroma edge, >=3 columns wide, whose")
    print("row is consistent with the BUMPER ZONE. That yields bearing + range + a")
    print("covariance. It does NOT require a rectangle, both edges, or the contact line.")


# --- 5. velocity ------------------------------------------------------------------------


def kf_steady(T: float, sig_p: float, sig_a: float, n: int = 4000) -> tuple[float, float]:
    """Steady-state (sigma_pos, sigma_vel) of the 1-D CV filter belief/tracker.py runs."""
    F = np.array([[1.0, T], [0.0, 1.0]])
    Q = sig_a**2 * np.array([[T**4 / 4, T**3 / 2], [T**3 / 2, T**2]])
    H = np.array([[1.0, 0.0]])
    R = np.array([[sig_p**2]])
    P = np.diag([9.0, VMAX**2])
    for _ in range(n):
        P = F @ P @ F.T + Q
        S = H @ P @ H.T + R
        K = P @ H.T / S
        P = P - K @ H @ P
    return float(np.sqrt(P[0, 0])), float(np.sqrt(P[1, 1]))


def kf_mc(T: float, sig_p: float, sig_a: float, seed: int = 0, steps: int = 4000):
    """Actual RMS error against a truth trajectory with bounded, correlated acceleration.

    Consistency = reported sigma / actual RMS. 1.0 is honest; <1 is overconfident.
    """
    rng = np.random.default_rng(seed)
    F = np.array([[1.0, T], [0.0, 1.0]])
    Q = sig_a**2 * np.array([[T**4 / 4, T**3 / 2], [T**3 / 2, T**2]])
    H = np.array([[1.0, 0.0]])
    R = np.array([[sig_p**2]])
    x = np.zeros(2)
    P = np.diag([9.0, VMAX**2])
    p, v, a = 0.0, 0.0, 0.0
    ep, ev = [], []
    tau_a = 0.35  # s, accel correlation time of a driven swerve
    for i in range(steps):
        d = np.exp(-T / tau_a)
        a = a * d + rng.normal(0, AMAX * 0.55) * np.sqrt(1 - d * d)
        a = np.clip(a, -AMAX, AMAX)
        v = np.clip(v + a * T, -VMAX, VMAX)
        p += v * T
        x = F @ x
        P = F @ P @ F.T + Q
        z = p + rng.normal(0, sig_p)
        S = H @ P @ H.T + R
        K = (P @ H.T / S).ravel()
        x = x + K * (z - x[0])
        P = P - np.outer(K, H @ P)
        if i > steps // 4:
            ep.append(x[0] - p)
            ev.append(x[1] - v)
    return float(np.sqrt(np.mean(np.square(ep)))), float(np.sqrt(np.mean(np.square(ev)))), \
        float(np.sqrt(P[1, 1]))


def sec5() -> None:
    rule("5. VELOCITY — steady-state accuracy vs revisit interval and per-detection sigma")
    print("Filter as shipped (belief/tracker.py: CV, robot_accel_sigma = 4.0 m/s^2).")
    print(f"{'T (s)':>7} {'sig_p (m)':>10} | {'reported sig_v':>15} {'MC rms v':>10} "
          f"{'MC rms p':>10} {'consistency':>12}")
    for T in (0.05, 0.1, 0.2, 0.33):
        for sp in (0.08, 0.15, 0.30):
            _, sv = kf_steady(T, sp, 4.0)
            mp, mv, rep = kf_mc(T, sp, 4.0)
            print(f"{T:7.2f} {sp:10.2f} | {sv:15.3f} {mv:10.3f} {mp:10.3f} {rep / mv:12.2f}")
    print("\nNaive position differencing over one interval, for contrast: "
          "sigma_v = sqrt(2)*sigma_p/T")
    for T in (0.05, 0.1, 0.2, 0.33):
        print(f"  T={T:.2f}s: " + "  ".join(
            f"sig_p={sp:.2f} -> {np.sqrt(2) * sp / T:5.2f} m/s" for sp in (0.08, 0.15, 0.30)))

    rule("5b. COASTING through a full-occlusion episode (census: p50 0.30, p90 1.70, p99 6.24 s)")
    print("Unbounded piecewise-white accel (what ships) vs the bounded reachable set.")
    print(f"{'coast s':>8} {'sig_v CV (m/s)':>16} {'sig_p CV (m)':>14} "
          f"{'reach radius (m)':>18} {'ratio':>7}")
    sv0, sp0 = 0.45, 0.12
    for tau in (0.3, 0.5, 1.0, 1.7, 3.0, 6.24):
        sv = np.sqrt(sv0**2 + (4.0 * tau) ** 2)
        sp = np.sqrt(sp0**2 + (sv0 * tau) ** 2 + (4.0 * tau**2 / 2) ** 2)
        reach = min(VMAX * tau, 2.0 * tau + 0.5 * AMAX * tau**2)
        print(f"{tau:8.2f} {sv:16.2f} {sp:14.2f} {reach:18.2f} {sp / reach:7.2f}")
    print("\nThe CV covariance passes the physical envelope at ~1 s of coast: it claims a")
    print(f"1-sigma speed above the robot's own vmax ({VMAX} m/s) after "
          f"{VMAX / 4.0:.2f} s and a position")
    print("spread larger than the reachable set thereafter. Growing uncertainty must be")
    print("CLIPPED to reachability, not extrapolated linearly.")


def _singer(T: float, sig_p: float, seed: int = 1, steps: int = 6000) -> float:
    """RMS velocity error of a Singer filter (OU acceleration) on the same truth.

    The most favourable case possible for a fancier motion model: the filter's
    acceleration model is EXACTLY the process that generated the truth.
    """
    rng = np.random.default_rng(seed)
    tau_a, sig_a = 0.35, AMAX * 0.55
    d = np.exp(-T / tau_a)
    q = sig_a**2 * (1 - d * d)
    g = tau_a * (1 - d)
    F = np.array([[1, T, T * T / 2], [0, 1, g], [0, 0, d]])
    Q = np.zeros((3, 3))
    Q[2, 2] = q
    Q[1, 1] = q * g * g / 3 + 1e-6
    Q[0, 0] = q * (T * T / 2) ** 2 / 5 + 1e-6
    Q[1, 2] = Q[2, 1] = q * g / 2
    H = np.array([[1.0, 0.0, 0.0]])
    R = np.array([[sig_p**2]])
    x = np.zeros(3)
    P = np.diag([9.0, VMAX**2, sig_a**2])
    p = v = a = 0.0
    ev = []
    for i in range(steps):
        a = np.clip(a * d + rng.normal(0, sig_a * np.sqrt(1 - d * d)), -AMAX, AMAX)
        v = np.clip(v + a * T, -VMAX, VMAX)
        p += v * T
        x = F @ x
        P = F @ P @ F.T + Q
        S = H @ P @ H.T + R
        K = (P @ H.T / S).ravel()
        x = x + K * (p + rng.normal(0, sig_p) - x[0])
        P = P - np.outer(K, H @ P)
        if i > steps // 4:
            ev.append(x[1] - v)
    return float(np.sqrt(np.mean(np.square(ev))))


def sec5c() -> None:
    rule("5c. IS THE LEVER RATE, THE MOTION MODEL, OR sigma_p?")
    print(f"{'T (s)':>7} {'sig_p':>7} {'CV rms_v':>10} {'Singer rms_v':>14} {'gain':>7}")
    for T in (0.02, 0.05, 0.1, 0.2, 0.33):
        for sp in (0.05, 0.15, 0.40):
            _, cv, _ = kf_mc(T, sp, 4.0, seed=1, steps=6000)
            sg = _singer(T, sp)
            print(f"{T:7.2f} {sp:7.2f} {cv:10.3f} {sg:14.3f} {cv / sg:7.2f}")
    print("\nVelocity rms is flat in T and barely moves under a perfectly matched motion")
    print("model. sigma_p is the only lever; see docs/robot_detection.md §8.")


# --- 6. segmentation cost ---------------------------------------------------------------


def sec6() -> None:
    rule("6. SEGMENTATION COST (this machine, one core; Pi 5 must be measured separately)")
    from pwrdrive.perception.fuel_detect import label_blobs, yellowness

    rng = np.random.default_rng(0)
    print("  threshold = the per-pixel chroma pass; label = connected components on a")
    print("  REALISTIC mask (three 0.6% blobs), not on noise — noise is ~5x pessimistic.")
    print(f"  {'stage':<34}{'Mpx':>6}{'thresh ms':>11}{'label ms':>10}{'total ms':>10}")
    for label, (w, hgt) in (("1920x1200 RGB, full frame", (1920, 1200)),
                            ("1920x1200 RGB, band rows only", (1920, 456)),
                            ("960x1200 YUY2 chroma plane", (960, 1200)),
                            ("960x1200 chroma, band rows only", (960, 456)),
                            ("800x600 RGB (old rig, measured 11ms)", (800, 600))):
        img = rng.integers(0, 255, (hgt, w, 3), dtype=np.uint8)
        mask = np.zeros((hgt, w), dtype=bool)
        for k in range(3):
            y0, x0 = int(hgt * (0.2 + 0.2 * k)), int(w * (0.15 + 0.25 * k))
            mask[y0:y0 + max(hgt // 22, 2), x0:x0 + max(w // 8, 4)] = True
        t0 = time.perf_counter()
        for _ in range(10):
            _ = yellowness(img) > 0.65
        t_thr = (time.perf_counter() - t0) / 10 * 1e3
        t0 = time.perf_counter()
        for _ in range(10):
            label_blobs(mask, 12, 200000)
        t_lab = (time.perf_counter() - t0) / 10 * 1e3
        print(f"  {label:<34}{w * hgt / 1e6:6.2f}{t_thr:11.1f}"
              f"{t_lab:10.1f}{t_thr + t_lab:10.1f}")
    print("\n5 cameras x the band-rows chroma path is the number that must fit; the full-frame")
    print("row is what a naive port would cost.")


if __name__ == "__main__":
    sec1()
    sec2()
    sec3()
    sec4()
    sec5()
    sec5c()
    sec6()
