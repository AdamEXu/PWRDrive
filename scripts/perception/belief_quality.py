"""What the belief layer can actually hand a 50 Hz policy, per observation channel.

jitter_report.py answers "is the tracker working". This answers "is the number usable as
an observation": velocity signal-to-noise, error vs range, error vs staleness, identity
continuity, and the controlled degradations (miss, occlusion, two robots close) that the
simulator has to reproduce.

    uv run python scripts/perception/belief_quality.py [--ticks N] [--seeds N]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "belief_diag"))

from jitter_report import _drive  # noqa: E402

from pwrdrive.belief.pipeline import BeliefPipeline  # noqa: E402
from pwrdrive.belief.tracker import MultiTargetTracker  # noqa: E402
from pwrdrive.belief.types import DetectionBatch, TargetKind  # noqa: E402

FIELD_L, FIELD_W = 16.54, 8.02
DT = 0.02


def _pct(a, q):
    return float(np.percentile(np.asarray(a, dtype=float), q)) if len(a) else float("nan")


# --- part A: full pipeline, truth-associated -------------------------------------------


def run_world(n_ticks: int, seed: int, n_robots: int = 6, n_fuel: int = 504) -> dict:
    rng = np.random.default_rng(seed)
    pipe = BeliefPipeline(ego=0, field_length=FIELD_L, field_width=FIELD_W)
    pipe.reset(0.0)

    pose = np.zeros((n_robots, 3))
    pose[:, 0] = np.linspace(2.0, FIELD_L - 2.0, n_robots)
    pose[:, 1] = np.linspace(1.5, FIELD_W - 1.5, n_robots)
    vel = np.zeros((n_robots, 3))
    z = np.full(n_robots, 0.10)
    fuel = np.column_stack([
        rng.uniform(0.5, FIELD_L - 0.5, n_fuel),
        rng.uniform(0.5, FIELD_W - 0.5, n_fuel),
        np.full(n_fuel, 0.075),
    ])
    in_play = np.ones(n_fuel, bool)

    rows: list[tuple] = []  # per (tick, true opponent): range, matched, perr, verr, ...
    ball_rows: list[tuple] = []
    ticks_with_any_robot = 0
    n_ticks_counted = 0
    speed_true: list[float] = []

    for i in range(n_ticks):
        t = DT * i
        _drive(pose, vel, t)
        snap = pipe.step(t, DT, pose, z, fuel, in_play, rng)
        if i < 300:
            continue
        n_ticks_counted += 1
        ego_xy = pose[0, :2]
        if snap.robot_pos.shape[0]:
            ticks_with_any_robot += 1

        # Truth-first association: for each true opponent, the nearest track inside 0.9 m.
        for j in range(1, n_robots):
            txy = pose[j, :2]
            tv = vel[j, :2]
            rng_true = float(np.linalg.norm(txy - ego_xy))
            matched = False
            perr = verr = ang = spd_ratio = age = conf = np.nan
            if snap.robot_pos.shape[0]:
                d = np.linalg.norm(snap.robot_pos - txy, axis=1)
                k = int(np.argmin(d))
                if d[k] <= 0.9:
                    matched = True
                    perr = float(d[k])
                    ev = snap.robot_vel[k]
                    verr = float(np.linalg.norm(ev - tv))
                    st = float(np.linalg.norm(tv))
                    se = float(np.linalg.norm(ev))
                    if st > 0.3 and se > 1e-6:
                        ang = float(np.degrees(np.arccos(np.clip(
                            float(ev @ tv) / (se * st), -1, 1))))
                        spd_ratio = se / st
                    age = float(snap.robot_age[k])
                    conf = float(snap.robot_conf[k])
            rows.append((rng_true, matched, perr, verr, ang, spd_ratio, age, conf,
                         float(np.linalg.norm(tv))))
            speed_true.append(float(np.linalg.norm(tv)))

        # Fuel: recall/error vs range, per true ball inside 6 m.
        d_ball = np.linalg.norm(fuel[:, :2] - ego_xy, axis=1)
        sel = np.flatnonzero(d_ball < 6.0)
        if sel.size and snap.ball_pos.shape[0]:
            dm = np.linalg.norm(fuel[sel, None, :2] - snap.ball_pos[None, :, :], axis=2)
            nearest = dm.min(axis=1)
            arg = dm.argmin(axis=1)
            for s_i, r_true, nd, k in zip(sel, d_ball[sel], nearest, arg, strict=True):
                ok = nd <= 0.5
                ball_rows.append((float(r_true), bool(ok), float(nd) if ok else np.nan,
                                  float(snap.ball_age[k]) if ok else np.nan))
        elif sel.size:
            for r_true in d_ball[sel]:
                ball_rows.append((float(r_true), False, np.nan, np.nan))

    return {
        "rows": np.array(rows, dtype=object),
        "ball_rows": np.array(ball_rows, dtype=object),
        "tick_any_robot": ticks_with_any_robot / max(1, n_ticks_counted),
        "speed_true": np.array(speed_true),
    }


def report_world(res: dict) -> None:
    rows = res["rows"]
    rng_true = rows[:, 0].astype(float)
    matched = rows[:, 1].astype(bool)
    perr = rows[:, 2].astype(float)
    verr = rows[:, 3].astype(float)
    ang = rows[:, 4].astype(float)
    ratio = rows[:, 5].astype(float)
    age = rows[:, 6].astype(float)
    conf = rows[:, 7].astype(float)
    spd = rows[:, 8].astype(float)

    print("\n== opponent robots: recall / error vs TRUE range ==")
    print("  range      n      recall   perr p50/p90    verr p50/p90   age p50/p90  conf")
    for lo, hi in ((0, 1.5), (1.5, 3), (3, 4.5), (4.5, 6), (6, 100)):
        m = (rng_true >= lo) & (rng_true < hi)
        if not m.any():
            continue
        mm = m & matched
        print(f"  {lo:>4.1f}-{hi:<4.1f} {m.sum():>7d}  {matched[m].mean()*100:6.1f}%  "
              f"{_pct(perr[mm],50):5.2f}/{_pct(perr[mm],90):5.2f}   "
              f"{_pct(verr[mm],50):5.2f}/{_pct(verr[mm],90):5.2f}   "
              f"{_pct(age[mm],50):5.2f}/{_pct(age[mm],90):5.2f}  "
              f"{np.nanmean(conf[mm]) if mm.any() else float('nan'):.2f}")

    print(f"\n  ticks with >=1 robot track anywhere: {res['tick_any_robot']*100:.1f}%")
    print(f"  true opponent speed  p50={_pct(spd,50):.2f}  p90={_pct(spd,90):.2f} m/s")

    print("\n== velocity as an observation (matched opponent tracks) ==")
    mm = matched & np.isfinite(verr)
    print(f"  |v_est - v_true|   p50={_pct(verr[mm],50):.2f}  p90={_pct(verr[mm],90):.2f} m/s")
    st = spd[mm]
    print(f"  err / true speed   p50={_pct(verr[mm]/np.maximum(st,1e-6),50):.2f}")
    a = ang[np.isfinite(ang)]
    print(f"  heading error deg  p50={_pct(a,50):5.1f}  p90={_pct(a,90):5.1f}   "
          f"frac >90deg (points the WRONG WAY): {(a>90).mean()*100:.1f}%")
    r = ratio[np.isfinite(ratio)]
    print(f"  speed ratio est/true p50={_pct(r,50):.2f}  p10={_pct(r,10):.2f}  p90={_pct(r,90):.2f}")
    # Correlation of the vector components, the honest "is there signal" test.
    good = mm & np.isfinite(ang)
    print(f"  useful (|angle|<30deg AND 0.5<ratio<2): "
          f"{float(((a < 30) & (r > 0.5) & (r < 2)).mean())*100:.1f}% of matched samples")

    print("\n== error vs staleness (matched opponent tracks) ==")
    for lo, hi in ((0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.2), (1.2, 3.1)):
        m = matched & (age >= lo) & (age < hi)
        if m.sum() < 20:
            continue
        print(f"  age {lo:4.1f}-{hi:<4.1f}s  n={m.sum():>6d}  perr p50={_pct(perr[m],50):.2f} "
              f"p90={_pct(perr[m],90):.2f}   verr p50={_pct(verr[m],50):.2f}")

    br = res["ball_rows"]
    if br.size:
        r_t = br[:, 0].astype(float)
        ok = br[:, 1].astype(bool)
        nd = br[:, 2].astype(float)
        bage = br[:, 3].astype(float)
        print("\n== fuel: recall / error vs TRUE range ==")
        print("  range      n      recall   perr p50/p90    age p50/p90")
        for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 4.5), (4.5, 6)):
            m = (r_t >= lo) & (r_t < hi)
            if not m.any():
                continue
            mm2 = m & ok
            print(f"  {lo:>4.1f}-{hi:<4.1f} {m.sum():>7d}  {ok[m].mean()*100:6.1f}%  "
                  f"{_pct(nd[mm2],50):5.2f}/{_pct(nd[mm2],90):5.2f}   "
                  f"{_pct(bage[mm2],50):5.2f}/{_pct(bage[mm2],90):5.2f}")


# --- part B: controlled tracker experiments --------------------------------------------


def _robot_det(t, pos, sigma, rng, ident=None):
    pos = np.atleast_2d(np.asarray(pos, float))
    n = pos.shape[0]
    noisy = pos + sigma * rng.standard_normal((n, 2))
    cov = np.tile(np.eye(2) * sigma**2, (n, 1, 1))
    kw = {}
    if ident is not None:
        kw["ident"] = np.asarray(ident, dtype=np.int16)
        kw["ident_conf"] = np.full(n, 0.9)
    return DetectionBatch(t_capture=t, camera=0, pos=noisy, cov=cov,
                          kind=np.full(n, int(TargetKind.ROBOT), np.int8), **kw)


def vel_convergence(sigma=0.31, speed=2.0, seeds=200) -> None:
    """Steady-state velocity error of a constant-velocity robot vs revisit interval."""
    print("\n== velocity estimate vs revisit interval (constant-velocity robot, "
          f"pos sigma {sigma:.2f} m, speed {speed:.1f} m/s) ==")
    print("  revisit   naive 2-pt sigma   KF verr p50   KF verr p90   KF perr p50")
    for T in (0.033, 0.05, 0.1, 0.2, 0.4, 0.8):
        ve, pe = [], []
        for s in range(seeds):
            rng = np.random.default_rng(1000 + s)
            trk = MultiTargetTracker()
            n = max(6, int(3.0 / T))
            for i in range(n):
                t = i * T
                trk.update(_robot_det(t, [2.0 + speed * t, 4.0], sigma, rng))
            t_end = (n - 1) * T
            snap = trk.snapshot(t_end)
            if snap.robot_pos.shape[0] == 0:
                continue
            ve.append(float(np.linalg.norm(snap.robot_vel[0] - np.array([speed, 0.0]))))
            pe.append(float(np.linalg.norm(
                snap.robot_pos[0] - np.array([2.0 + speed * t_end, 4.0]))))
        naive = sigma * np.sqrt(2) / T
        print(f"  {T*1000:5.0f} ms   {naive:12.2f} m/s   {_pct(ve,50):9.2f}   "
              f"{_pct(ve,90):9.2f}   {_pct(pe,50):9.2f}")


def coast_growth(sigma=0.31, speed=2.0, seeds=300) -> None:
    """Position/velocity error and confidence after a gap with no detections."""
    print("\n== coasting a confirmed robot track (no detections after t0) ==")
    print("   gap     perr p50   perr p90   conf     alive%")
    for gap in (0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 4.0):
        pe, cf, alive = [], [], []
        for s in range(seeds):
            rng = np.random.default_rng(2000 + s)
            trk = MultiTargetTracker()
            T = 0.1
            for i in range(20):
                t = i * T
                trk.update(_robot_det(t, [2.0 + speed * t, 4.0], sigma, rng))
            t0 = 19 * T
            trk.step(t0 + gap)
            snap = trk.snapshot(t0 + gap)
            alive.append(snap.robot_pos.shape[0] > 0)
            if snap.robot_pos.shape[0]:
                truth = np.array([2.0 + speed * (t0 + gap), 4.0])
                pe.append(float(np.linalg.norm(snap.robot_pos[0] - truth)))
                cf.append(float(snap.robot_conf[0]))
        print(f"  {gap:4.1f}s   {_pct(pe,50):8.2f}   {_pct(pe,90):8.2f}   "
              f"{np.mean(cf) if cf else float('nan'):.3f}   {np.mean(alive)*100:5.1f}%")


def close_pair(sigma=0.31, seeds=300) -> None:
    """Two robots at separation d, both detected every frame: do the tracks stay
    attached to the right target, and what does identity belief do?"""
    print("\n== two robots at separation d, 10 Hz detections, 3 s ==")
    print("   sep    n_tracks   assoc-swap%   ID entropy(bits)  ID top-1 correct%")
    for sep in (0.3, 0.5, 0.8, 1.2, 2.0, 3.0):
        ntr, swaps, ent, top1 = [], [], [], []
        for s in range(seeds):
            rng = np.random.default_rng(3000 + s)
            trk = MultiTargetTracker()
            T = 0.1
            a = np.array([6.0, 4.0])
            b = np.array([6.0, 4.0 + sep])
            for i in range(30):
                t = i * T
                ident = [0, 1] if i < 3 else [-1, -1]
                trk.update(_robot_det(t, np.vstack([a, b]), sigma, rng, ident=ident))
            snap = trk.snapshot(29 * T)
            ntr.append(snap.robot_pos.shape[0])
            # Track->truth assignment: a swap means the nearest truth for the two tracks
            # collides or flips relative to the identity they were given at birth.
            if snap.robot_pos.shape[0] >= 2 and snap.robot_identity.shape[0] >= 2:
                order = np.argsort(snap.robot_pos[:, 1])  # a below b in y
                idm = snap.robot_identity[order][:2]
                p = np.clip(idm, 1e-12, 1)
                ent.append(float(np.mean(-(p * np.log2(p)).sum(axis=1))))
                top1.append(float((np.argmax(idm[0]) == 0) and (np.argmax(idm[1]) == 1)))
                swaps.append(float(np.argmax(idm[0]) == 1 and np.argmax(idm[1]) == 0))
        print(f"  {sep:4.1f}m   {np.mean(ntr):6.2f}    {np.mean(swaps)*100 if swaps else 0:8.1f}%  "
              f"{np.mean(ent) if ent else float('nan'):14.2f}   "
              f"{np.mean(top1)*100 if top1 else 0:12.1f}%")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", type=int, default=6000)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    merged = None
    for s in range(args.seeds):
        res = run_world(args.ticks, seed=s)
        if merged is None:
            merged = res
        else:
            merged["rows"] = np.concatenate([merged["rows"], res["rows"]])
            merged["ball_rows"] = np.concatenate([merged["ball_rows"], res["ball_rows"]])
            merged["tick_any_robot"] = (merged["tick_any_robot"] + res["tick_any_robot"]) / 2
    report_world(merged)
    vel_convergence()
    coast_growth()
    close_pair()


if __name__ == "__main__":
    main()
