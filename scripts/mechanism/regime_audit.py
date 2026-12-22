"""Audit which control regimes the August NT logs actually contain.

Answers "what can this data NOT identify" quantitatively: counts samples and reports
ranges for module saturation, scrub, launches/braking, rotation, pushing/stall, battery
state, wrist cycles, shooting and trench transits.

Everything is zero-order-hold on the raw NT records — no interpolation anywhere, because
NT is change-triggered and interpolating across encoder wraps fabricates values.

Usage::

    uv run python scripts/mechanism/regime_audit.py <file.wpilog> [<file.wpilog> ...]
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
from bisect import bisect_right
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "logs"))

from wpilog import decode_value, parse_start, read_records  # noqa: E402

MODULES = {7: "FL", 9: "RL", 11: "RR", 13: "FR"}
FREE_SPEED_MPS = 6000.0 / 60.0 / 4.94 * math.pi * 0.089  # Kraken X60 free, 4.94:1, 89 mm
TRENCH_X = (4.6256, 11.9154)
TRENCH_HALF_X = 1.1938 / 2
TRENCH_Y = ((0.7504, 1.6661), (7.3873, 1.8034))
GRID_HZ = 100.0


def _struct_doubles(data: bytes, n: int) -> list[float]:
    return list(struct.unpack_from(f"<{n}d", data, 0))


def _decode(data: bytes, typ: str):
    if typ == "struct:ChassisSpeeds" or typ == "struct:Pose2d":
        return _struct_doubles(data, 3)
    if typ == "struct:Translation2d":
        return _struct_doubles(data, 2)
    if typ == "struct:SwerveModuleState[]":
        n = len(data) // 16
        return [_struct_doubles(data[i * 16 : i * 16 + 16], 2) for i in range(n)]
    if typ == "float[]":
        n = len(data) // 4
        return list(struct.unpack(f"<{n}f", data[: n * 4]))
    return decode_value(data, typ)


def load(path: Path, wanted: set[str]) -> dict[str, list[tuple[float, object]]]:
    ids: dict[int, tuple[str, str]] = {}
    out: dict[str, list[tuple[float, object]]] = {}
    for rec in read_records(path):
        if rec.is_control:
            s = parse_start(rec.data)
            if s is not None and s.name in wanted:
                ids[s.entry_id] = (s.name, s.type)
                out.setdefault(s.name, [])
            continue
        hit = ids.get(rec.entry_id)
        if hit is None:
            continue
        name, typ = hit
        try:
            out[name].append((rec.timestamp_us / 1e6, _decode(rec.data, typ)))
        except Exception:
            pass
    return out


class ZOH:
    """Zero-order-hold view of one change-triggered channel."""

    def __init__(self, samples: list[tuple[float, object]]):
        self.t = [s[0] for s in samples]
        self.v = [s[1] for s in samples]

    def at(self, t: float):
        if not self.t or t < self.t[0]:
            return None
        return self.v[bisect_right(self.t, t) - 1]

    @property
    def span(self) -> tuple[float, float] | None:
        return (self.t[0], self.t[-1]) if self.t else None


def _pct(n: int, d: int) -> str:
    return f"{100.0 * n / d:5.2f}%" if d else "  n/a"


def _stats(xs: list[float]) -> str:
    if not xs:
        return "no samples"
    s = sorted(xs)
    q = lambda p: s[min(len(s) - 1, int(p * len(s)))]  # noqa: E731
    return (f"n={len(s)} min={s[0]:.3f} p50={q(.5):.3f} p95={q(.95):.3f} "
            f"p99={q(.99):.3f} max={s[-1]:.3f}")


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def audit(path: Path) -> None:
    P = "NT:/AdvantageKit/RealOutputs/"
    wanted = {
        "NT:/AdvantageKit/DriverStation/Enabled",
        "NT:/AdvantageKit/SystemStats/BatteryVoltage",
        "NT:/AdvantageKit/SystemStats/BatteryCurrent",
        f"{P}Odometry/Velocity",
        f"{P}Odometry/Position",
        f"{P}SwerveSubsystem/swerve/states",
        f"{P}PigeonGyro/velocity",
        f"{P}IntakeSubsystem/WristPosition",
        f"{P}IntakeSubsystem/WristSetpoint",
        f"{P}Shooter/VelocityRPM",
        f"{P}Shooter/RequestedVelocityRPM",
        f"{P}Shooter/IsSpunUp",
        f"{P}Turret/DistanceToTarget",
        f"{P}MatchStatus/isShooting",
        "NT:/AdvantageKit/DriverStation/Joystick3/AxisValues",
    }
    for m in MODULES:
        for k in ("currentSpeed", "currentAngle", "requestedMps", "requestedAngle"):
            wanted.add(f"{P}Wheels/{m}/{k}")

    raw = load(path, wanted)
    ch = {k: ZOH(v) for k, v in raw.items()}
    g = lambda n: ch.get(n, ZOH([]))  # noqa: E731

    print(f"\n{'='*90}\n{path.name}\n{'='*90}")

    enabled = g("NT:/AdvantageKit/DriverStation/Enabled")
    windows, start = [], None
    for t, v in zip(enabled.t, enabled.v):
        if v and start is None:
            start = t
        elif not v and start is not None:
            windows.append((start, t))
            start = None
    if start is not None:
        windows.append((start, max(t for c in ch.values() if c.t for t in [c.t[-1]])))
    print(f"enable windows: {[(round(a,1), round(b,1)) for a, b in windows]}  "
          f"total {sum(b-a for a,b in windows):.1f}s")

    mod_span = g(f"{P}Wheels/7/currentSpeed").span
    print(f"per-module telemetry span: {mod_span[0]:.1f}s..{mod_span[1]:.1f}s "
          f"({mod_span[1]-mod_span[0]:.1f}s)" if mod_span else "per-module: ABSENT")

    # ---- grid over the per-module window intersected with enabled --------------
    lo, hi = mod_span if mod_span else (enabled.t[0], enabled.t[-1])
    grid = []
    step = 1.0 / GRID_HZ
    t = lo
    while t <= hi:
        if any(a <= t <= b for a, b in windows):
            grid.append(t)
        t += step
    n = len(grid)
    print(f"analysis grid: {n} samples @ {GRID_HZ:.0f} Hz = {n/GRID_HZ:.1f}s "
          f"(per-module window AND enabled)")

    vel = g(f"{P}Odometry/Velocity")
    gyro = g(f"{P}PigeonGyro/velocity")
    pose = g(f"{P}Odometry/Position")
    batV = g("NT:/AdvantageKit/SystemStats/BatteryVoltage")
    batI = g("NT:/AdvantageKit/SystemStats/BatteryCurrent")

    spd, omg, xs, ys, hdg, bv, bi = [], [], [], [], [], [], []
    for t in grid:
        v = vel.at(t) or [0, 0, 0]
        spd.append(math.hypot(v[0], v[1]))
        omg.append(v[2])  # Odometry/Velocity is ~5x denser than PigeonGyro/velocity
        p = pose.at(t)
        xs.append(p[0] if p else float("nan"))
        ys.append(p[1] if p else float("nan"))
        hdg.append(p[2] if p else float("nan"))
        bv.append(batV.at(t) or float("nan"))
        bi.append(batI.at(t) or float("nan"))

    print("\n--- 0. ENVELOPE ---")
    print(f"chassis speed   {_stats(spd)}")
    print(f"|yaw rate|      {_stats([abs(o) for o in omg])}")
    gy = [abs(v[2]) for v in gyro.v if isinstance(v, list)]
    print(f"|yaw rate| pigeon channel (sparse, {len(gy)} recs): {_stats(gy)}")
    for thr in (2.0, 3.0, 3.5, 4.0, 4.2):
        k = sum(1 for s in spd if s > thr)
        print(f"  time above {thr} m/s: {k/GRID_HZ:6.2f} s ({_pct(k, n)})")
    print(f"pose x range    {min(x for x in xs if x==x):.2f}..{max(x for x in xs if x==x):.2f} m")
    print(f"pose y range    {min(y for y in ys if y==y):.2f}..{max(y for y in ys if y==y):.2f} m")

    # ---- 1. SATURATION ---------------------------------------------------------
    print("\n--- 1. MODULE COMMAND SATURATION (free speed "
          f"{FREE_SPEED_MPS:.2f} m/s) ---")
    req = {m: g(f"{P}Wheels/{m}/requestedMps") for m in MODULES}
    cur = {m: g(f"{P}Wheels/{m}/currentSpeed") for m in MODULES}
    reqA = {m: g(f"{P}Wheels/{m}/requestedAngle") for m in MODULES}
    curA = {m: g(f"{P}Wheels/{m}/currentAngle") for m in MODULES}
    all_req, all_cur, all_err = [], [], []
    for m in MODULES:
        r = [abs(req[m].at(t) or 0.0) for t in grid]
        c = [abs(cur[m].at(t) or 0.0) for t in grid]
        all_req += r
        all_cur += c
        all_err += [ri - ci for ri, ci in zip(r, c)]
        for thr in (0.9 * FREE_SPEED_MPS, FREE_SPEED_MPS):
            k = sum(1 for x in r if x > thr)
            if k:
                print(f"  {MODULES[m]} |req| > {thr:.2f}: {k} samples ({_pct(k, n)})")
    print(f"  |requestedMps| all modules: {_stats(all_req)}")
    print(f"  |currentSpeed| all modules: {_stats(all_cur)}")
    k = sum(1 for e in all_err if e > 0.5)
    print(f"  tracking shortfall |req|-|cur| > 0.5 m/s: {k} ({_pct(k, len(all_err))})")
    k = sum(1 for e in all_err if e > 1.5)
    print(f"  tracking shortfall > 1.5 m/s:            {k} ({_pct(k, len(all_err))})")

    js = g("NT:/AdvantageKit/DriverStation/Joystick3/AxisValues")
    if js.t:
        nax = max(len(v) for v in js.v if isinstance(v, list))
        for ax in range(min(nax, 5)):
            series = [abs(v[ax]) for v in js.v if isinstance(v, list) and len(v) > ax]
            full = sum(1 for s in series if s > 0.95)
            print(f"  joystick3 axis{ax}: max {max(series):.3f}, "
                  f"|x|>0.95 in {full}/{len(series)} records")

    # ---- 2. SCRUB --------------------------------------------------------------
    print("\n--- 2. SCRUB (steering while driving) ---")
    scrub_rows = []
    for m in MODULES:
        for t in grid:
            ra, ca, cs = reqA[m].at(t), curA[m].at(t), cur[m].at(t)
            if ra is None or ca is None or cs is None:
                continue
            err = wrap_pi(math.radians(ra - ca))  # both channels log degrees
            scrub_rows.append((abs(cs), abs(math.degrees(err))))
    for vmin, emin in ((1.0, 10.0), (1.5, 15.0), (2.0, 20.0), (2.5, 30.0)):
        k = sum(1 for s, e in scrub_rows if s > vmin and e > emin)
        print(f"  |v_mod|>{vmin} m/s AND |azimuth err|>{emin}deg: {k} module-samples "
              f"({_pct(k, len(scrub_rows))}, {k/4/GRID_HZ:.2f} s-equivalent)")
    lat = [s * math.sin(math.radians(e)) for s, e in scrub_rows]
    print(f"  lateral scrub speed |v|*sin(err): {_stats(lat)}")

    # steer rate
    for m in list(MODULES)[:1]:
        ts, vs = curA[m].t, curA[m].v
        rates = []
        for i in range(1, len(ts)):
            dt = ts[i] - ts[i - 1]
            if 0.005 < dt < 0.1:
                d = wrap_pi(math.radians(vs[i] - vs[i - 1]))
                rates.append(abs(math.degrees(d) / dt))
        print(f"  {MODULES[m]} steer rate deg/s: {_stats(rates)}")

    # ---- 3. LAUNCH / BRAKE -----------------------------------------------------
    print("\n--- 3. LAUNCHES AND BRAKING ---")
    launches, brakes = [], []
    i = 0
    while i < n - 1:
        if spd[i] < 0.25:
            j = i
            while j < n - 1 and spd[j + 1] >= spd[j] - 0.05:
                j += 1
                if grid[j] - grid[i] > 3.0:
                    break
            if spd[j] - spd[i] > 1.5 and grid[j] > grid[i]:
                launches.append((grid[i], spd[j] - spd[i],
                                 (spd[j] - spd[i]) / (grid[j] - grid[i]), spd[j]))
                i = j
        i += 1
    i = 0
    while i < n - 1:
        if spd[i] > 2.0:
            j = i
            while j < n - 1 and spd[j + 1] <= spd[j] + 0.05:
                j += 1
                if grid[j] - grid[i] > 3.0:
                    break
            if spd[i] - spd[j] > 1.5 and grid[j] > grid[i]:
                brakes.append((grid[i], spd[i] - spd[j],
                               (spd[i] - spd[j]) / (grid[j] - grid[i]), spd[i]))
                i = j
        i += 1
    print(f"  launches from <0.25 m/s gaining >1.5 m/s: {len(launches)}")
    if launches:
        print(f"    mean accel {_stats([l[2] for l in launches])}")
        print(f"    peak speed reached {_stats([l[3] for l in launches])}")
        print(f"    launches reaching >3.5 m/s: {sum(1 for l in launches if l[3] > 3.5)}")
        print(f"    launches reaching >4.0 m/s: {sum(1 for l in launches if l[3] > 4.0)}")
    print(f"  braking events losing >1.5 m/s: {len(brakes)}")
    if brakes:
        print(f"    mean decel {_stats([b[2] for b in brakes])}")
        print(f"    from-speed {_stats([b[3] for b in brakes])}")

    # instantaneous accel histogram
    acc = []
    for i in range(1, n):
        if grid[i] - grid[i - 1] < 0.02:
            acc.append((spd[i] - spd[i - 1]) / (grid[i] - grid[i - 1]))
    smooth = [sum(acc[i:i + 10]) / 10 for i in range(0, max(0, len(acc) - 10), 10)]
    print(f"  0.1 s-smoothed dv/dt: {_stats(smooth)}")
    for thr in (4.0, 5.0, 6.0, 7.0):
        k = sum(1 for a in smooth if a > thr)
        print(f"    accel > +{thr} m/s^2: {k} windows ({k*0.1:.2f} s)")
    for thr in (-4.0, -5.0, -6.0, -7.0):
        k = sum(1 for a in smooth if a < thr)
        print(f"    decel < {thr} m/s^2: {k} windows ({k*0.1:.2f} s)")

    print("  accel-vs-speed coverage (the a = a0 - k*|v| fit domain):")
    sm_v = [spd[min(n - 1, i * 10 + 5)] for i in range(len(smooth))]
    for lo_v in (0, 1, 2, 3, 4):
        sel = [a for a, s in zip(smooth, sm_v) if lo_v <= s < lo_v + 1]
        hard = [a for a in sel if a > 2.0]
        print(f"    v in [{lo_v},{lo_v+1}) m/s: {len(sel)} windows ({len(sel)*0.1:6.1f}s), "
              f"of which a>+2 m/s^2: {len(hard)} ({len(hard)*0.1:.1f}s)"
              + (f", max a {max(sel):+.2f}" if sel else ""))

    # ---- 4. ROTATION -----------------------------------------------------------
    print("\n--- 4. ROTATION ---")
    for wmin in (1.0, 2.0, 3.0, 4.0, 6.0):
        pure = sum(1 for s, o in zip(spd, omg) if abs(o) > wmin and s < 0.3)
        comb = sum(1 for s, o in zip(spd, omg) if abs(o) > wmin and s > 1.5)
        print(f"  |w|>{wmin} rad/s: pure(v<0.3) {pure} ({pure/GRID_HZ:.2f}s) | "
              f"combined(v>1.5) {comb} ({comb/GRID_HZ:.2f}s)")
    yr = []
    for i in range(1, n):
        if grid[i] - grid[i - 1] < 0.02:
            yr.append((omg[i] - omg[i - 1]) / (grid[i] - grid[i - 1]))
    ys_ = [sum(yr[i:i + 10]) / 10 for i in range(0, max(0, len(yr) - 10), 10)]
    print(f"  0.1 s-smoothed yaw accel rad/s^2: {_stats([abs(a) for a in ys_])}")

    # ---- 5. PUSH / STALL -------------------------------------------------------
    print("\n--- 5. PUSHING / STALL ---")
    stall = []
    for idx, t in enumerate(grid):
        rq = max(abs(req[m].at(t) or 0.0) for m in MODULES)
        # exclude spin-in-place: a rotating chassis has near-zero translation but is
        # not being resisted by anything.
        if rq > 1.0 and spd[idx] < 0.4 and abs(omg[idx]) < 0.5:
            stall.append((t, rq, spd[idx], bi[idx], bv[idx]))
    print(f"  commanded >1.0 m/s, chassis <0.4 m/s, |w|<0.5 rad/s: {len(stall)} samples "
          f"({len(stall)/GRID_HZ:.2f}s, {_pct(len(stall), n)})")
    runs, run = [], []
    prev = None
    for s in stall:
        if prev is not None and s[0] - prev > 0.05:
            runs.append(run)
            run = []
        run.append(s)
        prev = s[0]
    if run:
        runs.append(run)
    long_runs = [r for r in runs if len(r) >= 20]
    print(f"  contiguous stall runs >=0.2 s: {len(long_runs)} "
          f"(longest {max((len(r)/GRID_HZ for r in runs), default=0):.2f}s)")
    print(f"  battery current A: {_stats([x for x in bi if x == x])}")
    for thr in (100, 150, 200, 250):
        k = sum(1 for x in bi if x == x and x > thr)
        print(f"    I_batt > {thr} A: {k} samples ({k/GRID_HZ:.2f}s)")

    # ---- 6. BATTERY ------------------------------------------------------------
    print("\n--- 6. BATTERY STATE ---")
    bvv = [x for x in bv if x == x]
    print(f"  V_batt (enabled+module window): {_stats(bvv)}")
    allv = [v for v in batV.v if isinstance(v, (int, float))]
    print(f"  V_batt (whole log):             {_stats(allv)}")
    for thr in (12.0, 11.0, 10.0, 9.0, 8.0, 7.0):
        k = sum(1 for x in allv if x < thr)
        print(f"    whole-log V < {thr:5.1f}: {k} ({_pct(k, len(allv))})")
    # confound: is peak accel correlated with battery voltage?
    if launches:
        pairs = [(batV.at(l[0]) or float('nan'), l[2]) for l in launches]
        pairs = [(v, a) for v, a in pairs if v == v]
        if len(pairs) > 3:
            mv = sum(p[0] for p in pairs) / len(pairs)
            ma = sum(p[1] for p in pairs) / len(pairs)
            sv = math.sqrt(sum((p[0]-mv)**2 for p in pairs))
            sa = math.sqrt(sum((p[1]-ma)**2 for p in pairs))
            r = (sum((p[0]-mv)*(p[1]-ma) for p in pairs) / (sv*sa)) if sv*sa else float('nan')
            print(f"  corr(V_at_launch, launch accel) r={r:+.3f} over {len(pairs)} launches; "
                  f"V range at launch {min(p[0] for p in pairs):.2f}..{max(p[0] for p in pairs):.2f}")
    # SOC proxy: idle voltage over time
    idle = [(t, batV.at(t)) for t in grid[::100] if (vel.at(t) or [9,9,9]) and
            math.hypot(*(vel.at(t) or [9, 9, 9])[:2]) < 0.1]
    idle = [(t, v) for t, v in idle if v]
    if idle:
        print(f"  resting V (v<0.1 m/s), first {idle[0][1]:.2f} @ {idle[0][0]:.0f}s -> "
              f"last {idle[-1][1]:.2f} @ {idle[-1][0]:.0f}s over {len(idle)} idle samples")

    # ---- 7. WRIST --------------------------------------------------------------
    print("\n--- 7. INTAKE WRIST CYCLES ---")
    wr = g(f"{P}IntakeSubsystem/WristPosition")
    unwrap = lambda v: v - 1.0 if v > 0.5 else v  # noqa: E731
    if wr.t:
        uw = [unwrap(v) for v in wr.v]
        print(f"  WristPosition (unwrapped) {_stats(uw)} over {len(uw)} records, "
              f"{wr.t[0]:.1f}..{wr.t[-1]:.1f}s")

        def bucket(u: float) -> str:
            if u < 0.05:
                return "BOTTOM"
            if u < 0.22:
                return "MID"
            return "TOP"

        trans, last = [], bucket(uw[0])
        for t, u in zip(wr.t, uw):
            b = bucket(u)
            if b != last:
                trans.append((t, last, b))
                last = b
        # debounce: collapse transitions within 0.25 s
        clean = [tr for i, tr in enumerate(trans)
                 if i == 0 or tr[0] - trans[i - 1][0] > 0.25]
        from collections import Counter
        print(f"  bucket transitions: {len(clean)}  {dict(Counter((a,b) for _,a,b in clean))}")
        occ = Counter(bucket(u) for u in uw)
        print(f"  time-in-bucket (record counts): {dict(occ)}")
        moving = [tr for tr in clean if vel.at(tr[0]) and
                  math.hypot(*(vel.at(tr[0]) or [0, 0, 0])[:2]) > 0.5]
        print(f"  transitions with chassis speed > 0.5 m/s: {len(moving)}")
        sp_at = [math.hypot(*(vel.at(tr[0]) or [0, 0, 0])[:2]) for tr in clean
                 if vel.at(tr[0])]
        print(f"  chassis speed at transition: {_stats(sp_at)}")
        setp = g(f"{P}IntakeSubsystem/WristSetpoint")
        print(f"  WristSetpoint commands: {len(setp.t)} -> "
              f"{sorted(set(round(v,3) for v in setp.v))}")

    # ---- 8. SHOOTING -----------------------------------------------------------
    print("\n--- 8. SHOOTING ---")
    dist = g(f"{P}Turret/DistanceToTarget")
    if dist.t:
        dv = [v for v in dist.v if isinstance(v, (int, float))]
        print(f"  Turret/DistanceToTarget: {_stats(dv)} over {dist.t[0]:.1f}..{dist.t[-1]:.1f}s")
    spun = g(f"{P}Shooter/IsSpunUp")
    print(f"  IsSpunUp records: {len(spun.t)}; true-spans: "
          f"{sum(1 for v in spun.v if v)}")
    sh = g(f"{P}MatchStatus/isShooting")
    print(f"  MatchStatus/isShooting records: {len(sh.t)} "
          f"{[(round(t,1), v) for t, v in zip(sh.t, sh.v)][:10]}")
    rpm = g(f"{P}Shooter/VelocityRPM")
    if rpm.t:
        print(f"  Shooter RPM: {_stats([v for v in rpm.v if isinstance(v,(int,float))])}")
        # shooting-while-moving: RPM high AND chassis moving
        hi = [(t, v) for t, v in zip(rpm.t, rpm.v) if isinstance(v, (int, float)) and v > 1000]
        mv = [(t, math.hypot(*(vel.at(t) or [0, 0, 0])[:2])) for t, _ in hi]
        for smin in (0.3, 1.0, 2.0):
            k = sum(1 for _, s in mv if s > smin)
            print(f"    RPM>1000 with chassis speed >{smin} m/s: {k}/{len(mv)} records")

    # ---- 9. TRENCH -------------------------------------------------------------
    print("\n--- 9. TRENCH ---")
    inside = 0
    for x, y in zip(xs, ys):
        if x != x:
            continue
        for tx in TRENCH_X:
            if abs(x - tx) <= TRENCH_HALF_X:
                for ty, sy in TRENCH_Y:
                    if abs(y - ty) <= sy / 2:
                        inside += 1
    print(f"  samples inside a trench footprint: {inside} ({inside/GRID_HZ:.2f}s)")
    near = sum(1 for x, y in zip(xs, ys) if x == x and
               min(abs(x - t) for t in TRENCH_X) < 1.5 and
               (abs(y - TRENCH_Y[0][0]) < 1.5 or abs(y - TRENCH_Y[1][0]) < 1.5))
    print(f"  samples within 1.5 m of a trench mouth: {near} ({near/GRID_HZ:.2f}s)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+", type=Path)
    args = ap.parse_args()
    for p in args.paths:
        audit(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
