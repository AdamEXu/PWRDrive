"""Machine labelling of a comp-dashboard ``.wpilog``, as drafts for the human labeler.

Reads ``Logs/labeled/<stem>.bundle.json`` for the window and video alignment, then reads
the *raw* log for every signal it labels. It does not use the bundle's ``series``:
``label.py:_grid`` linearly interpolates non-boolean channels, which fabricates two
physically impossible wrist samples across the encoder wrap in 16-55-54 (bundle indices
61/62 = 0.8701 and 0.3882) and invents smooth speed ramps where the raw ChassisSpeeds
record is exactly (0,0,0). No value-window filter can repair that: 0.3882 sits squarely
inside the stowed plateau and would read as a settled TOP under a TOP command. Everything
here is zero-order held from native samples instead.

Usage::

    uv run python scripts/logs/autolabel.py <stem|bundle.json|file.wpilog> ...

Output is ``Logs/labeled/<stem>.labels.json`` in the schema the labeler UI reads and
writes. Existing hand labels (``auto`` falsy) are carried over; the previous file is
kept as ``<stem>.labels.json.bak``.

What the labels mean, and what they deliberately do not:

* Wrist state is anchored on ``IntakeSubsystem/WristSetpoint``, never on position alone.
  Logged ``WristPosition`` is the raw SPARK duty-cycle absolute encoder in rotations on
  [0,1) with ``zeroOffset(0.113)`` (IntakeConstants.java:23), so 0.000 = BOTTOM =
  deployed and the wrap boundary sits *inside* the BOTTOM plateau — values just under
  1.000 are the most-deployed samples, not the least. A purely positional labeler is
  also defeated by a slow pass-through faking MIDDLE, and by an unpowered wrist parking
  anywhere at all.
* ``intake_deployed`` is NOT evidence of driver intake intent. The same operator switch
  drives both the wrist and the shooter arm (RobotContainer.java:196 vs :233), so in
  these logs deployed and armed are the same signal.
* No label claims a ball count. ``shot_candidate`` is a flywheel load dip, gated on the
  robot being enabled, a shooter command being scheduled, and the velocity loop visibly
  fighting the load. There is no beam break, ball sensor or shot counter on the robot,
  so nothing here can be validated against telemetry.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wpilog  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "Logs" / "labeled"

GRID_HZ = 50.0
SHOT_HZ = 100.0
AK = "NT:/AdvantageKit/"
RO = AK + "RealOutputs/"

CHANNELS: dict[str, str] = {
    "wrist": RO + "IntakeSubsystem/WristPosition",
    "wrist_sp": RO + "IntakeSubsystem/WristSetpoint",
    "enabled": AK + "DriverStation/Enabled",
    "is_shooting": RO + "MatchStatus/isShooting",
    "auto_tick": RO + "ContinuousShooter/Time",
    "manual_tick": RO + "ContinuousManualShooter/Time",
    "rpm": RO + "Shooter/VelocityRPM",
    "rpm_req": RO + "Shooter/RequestedVelocityRPM",
    "shooter_ao": RO + "Shooter/LeaderAppliedOutput",
    "velocity": RO + "Global/velocity",
    "browned_out": AK + "SystemStats/BrownedOut",
    "battery_v": AK + "SystemStats/BatteryVoltage",
}

# Setpoint -> state name. WristSetpoint only ever takes these three values (5 records in
# 17-17-19, 17 in 16-55-54); all commands funnel through setWristPosition(WristRaiseLocation).
TARGETS = {0.0: "intake_deployed", 0.1: "intake_middle", 0.338: "intake_stowed"}
PLATEAU_LABEL = {"intake_deployed": "BOTTOM", "intake_middle": "MIDDLE", "intake_stowed": "TOP"}

E_IN = 0.0139          # the robot's own kTolerance, 5 deg (IntakeConstants.java:42)
E_OUT = 0.0300         # release band; TOP hunts ~0.038 rot ptp and flickers on E_IN alone
MIN_PLATEAU_DWELL = 0.30
TRANSIT_ABSORB = 0.20
ARTIFACT_LO, ARTIFACT_HI = 0.40, 0.98

DRIVE_SPEED, DRIVE_OMEGA = 0.15, 0.30
SHOT_MIN_DEPTH, SHOT_MIN_REL, SHOT_SEP = 60.0, 0.04, 0.30
SHOT_MIN_AO = 0.15


# ---- reading ---------------------------------------------------------------
def _decode(data: bytes, typ: str) -> Any:
    if typ.startswith("struct:ChassisSpeeds"):
        return struct.unpack("<3d", data[:24]) if len(data) >= 24 else (np.nan,) * 3
    return wpilog.decode_value(data, typ)


def _read(log: Path) -> dict[str, list[tuple[float, Any]]]:
    inv = {chan: name for name, chan in CHANNELS.items()}
    live: dict[int, tuple[str, str]] = {}
    out: dict[str, list[tuple[float, Any]]] = {n: [] for n in CHANNELS}
    for rec in wpilog.read_records(log):
        if rec.is_control:
            st = wpilog.parse_start(rec.data)
            if st and st.name in inv:
                live[st.entry_id] = (inv[st.name], st.type)
            continue
        hit = live.get(rec.entry_id)
        if hit:
            out[hit[0]].append((rec.timestamp_us / 1e6, _decode(rec.data, hit[1])))
    return out


def _zoh(series: list[tuple[float, Any]], grid: np.ndarray, pick=None) -> np.ndarray:
    """Strict zero-order hold. NaN before the first sample; never interpolates."""
    if not series:
        return np.full(len(grid), np.nan)
    t = np.array([p[0] for p in series])
    v = np.array([float(pick(p[1]) if pick else p[1]) for p in series])
    idx = np.searchsorted(t, grid, side="right") - 1
    return np.where(idx < 0, np.nan, v[np.clip(idx, 0, len(v) - 1)])


def _near_tick(series: list[tuple[float, Any]], grid: np.ndarray, tol: float) -> np.ndarray:
    if not series:
        return np.zeros(len(grid), dtype=bool)
    t = np.array([p[0] for p in series])
    hi = np.clip(np.searchsorted(t, grid), 0, len(t) - 1)
    lo = np.clip(hi - 1, 0, len(t) - 1)
    return np.minimum(np.abs(t[hi] - grid), np.abs(t[lo] - grid)) <= tol


# ---- span plumbing ---------------------------------------------------------
def _runs(labels: list[str]) -> list[list]:
    out: list[list] = []
    for i, lab in enumerate(labels):
        if out and out[-1][2] == lab:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1, lab])
    return out


def _mask_spans(mask: np.ndarray, grid: np.ndarray, t1: float, *,
                merge: float = 0.0, min_dur: float = 0.0) -> list[tuple[int, int]]:
    """Contiguous true-runs of `mask` as (start_idx, end_idx_exclusive)."""
    raw = [(a, b) for a, b, lab in _runs([bool(x) for x in mask]) if lab]
    out: list[list[int]] = []
    step = 1.0 / GRID_HZ if len(grid) < 2 else float(grid[1] - grid[0])
    for a, b in raw:
        if out and (a - out[-1][1]) * step < merge:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out if (b - a) * step >= min_dur]


def _span_time(a: int, b: int, grid: np.ndarray, t1: float) -> tuple[float, float]:
    return float(grid[a]), float(grid[b]) if b < len(grid) else t1


# ---- A. wrist / intake state ----------------------------------------------
def _unwrap(v: np.ndarray) -> np.ndarray:
    return np.where(np.isnan(v), np.nan, np.where(v > 0.5, v - 1.0, v))


def _wrist_states(raw: np.ndarray, sp: np.ndarray,
                  enabled: np.ndarray) -> tuple[list[str], list, np.ndarray, np.ndarray, int]:
    # Anything parked mid-range is neither a plateau nor a wrap tail; the unwrap rule is a
    # convention that is only safe because these two logs have no such population (0
    # samples here, but 565 across the March revlogs, where they are unpowered parks).
    bad = np.isfinite(raw) & (raw > ARTIFACT_LO) & (raw < ARTIFACT_HI)
    v = np.where(bad, np.nan, raw)
    u = _unwrap(v)

    target = [TARGETS.get(round(float(s), 3)) if np.isfinite(s) else None for s in sp]
    err = np.abs(((u - sp + 0.5) % 1.0) - 0.5)

    states: list[str] = []
    state = "intake_transit"
    for k in range(len(u)):
        if not enabled[k] or not np.isfinite(u[k]) or target[k] is None:
            state = "wrist_unknown"
        elif state == target[k]:
            if err[k] > E_OUT:
                state = "intake_transit"
        else:
            state = target[k] if err[k] <= E_IN else "intake_transit"
        states.append(state)

    runs = _runs(states)
    step = 1.0 / GRID_HZ
    for r in runs:
        a, b, lab = r
        if lab not in PLATEAU_LABEL or (b - a) * step >= MIN_PLATEAU_DWELL:
            continue
        # A short run that ended because the *command* moved on is a real (truncated)
        # arrival, not a flicker: 17-17-19 has a 0.18 s commanded MIDDLE dwell that a
        # bare dwell floor would delete.
        if b < len(states) and target[b] != lab:
            continue
        r[2] = "intake_transit"

    states = [lab for a, b, lab in runs for _ in range(b - a)]
    runs = _runs(states)
    for i, (a, b, lab) in enumerate(runs):
        if lab != "intake_transit" or (b - a) * step >= TRANSIT_ABSORB:
            continue
        prev_lab = runs[i - 1][2] if i else None
        if 0 < i < len(runs) - 1 and prev_lab == runs[i + 1][2] and prev_lab in PLATEAU_LABEL:
            runs[i][2] = runs[i - 1][2]
    states = [lab for a, b, lab in runs for _ in range(b - a)]
    return states, target, u, err, int(bad.sum())


# ---- D. shot candidates ----------------------------------------------------
def _shot_candidates(log_series, grid: np.ndarray, t0: float, t1: float) -> list[dict]:
    g = np.arange(t0, t1, 1.0 / SHOT_HZ)
    r = _zoh(log_series["rpm"], g)
    q = _zoh(log_series["rpm_req"], g)
    ao = _zoh(log_series["shooter_ao"], g)
    en = _zoh(log_series["enabled"], g)
    bo = _zoh(log_series["browned_out"], g)
    auto = _near_tick(log_series["auto_tick"], g, 0.20) & (en > 0.5)
    man = _near_tick(log_series["manual_tick"], g, 0.20) & (en > 0.5)

    cands: list[dict] = []
    for k in range(45, len(g) - 50):
        pre, post = np.nanmedian(r[k - 35:k - 12]), np.nanmedian(r[k + 18:k + 45])
        base, trough = min(pre, post), np.nanmin(r[k - 8:k + 14])
        if not np.isfinite(base) or not np.isfinite(trough) or base < 500:
            continue
        depth = base - trough
        if depth <= 0 or abs(pre - post) > 0.6 * depth:
            continue
        if abs(np.nanmedian(q[k - 35:k - 12]) - np.nanmedian(q[k + 18:k + 45])) > 60:
            continue
        # Gates the spec omitted, each of which admitted a physically impossible shot:
        # a disable coast-down, dips with no shooter command scheduled (index motor is
        # stopped by both commands' end()), and brownout sag with the shooter at 0 output.
        if not np.all(en[k - 35:k + 45] > 0.5):
            continue
        mode = "auto" if auto[k] else "manual" if man[k] else "none"
        if mode == "none":
            continue
        ao_pre, ao_peak = np.nanmedian(ao[k - 35:k - 12]), np.nanmax(ao[k - 8:k + 14])
        if not np.isfinite(ao_pre) or ao_pre < SHOT_MIN_AO or not (ao_peak > ao_pre):
            continue
        cands.append({"k": k, "t": float(g[k]), "depth": float(depth), "rel": float(depth / base),
                      "base": float(base), "trough": float(trough), "mode": mode,
                      "ao_pre": float(ao_pre), "ao_peak": float(ao_peak),
                      "brownout": bool(np.nanmax(np.nan_to_num(bo[k - 35:k + 36])) > 0.5)})

    cands.sort(key=lambda c: -c["rel"])
    kept: list[dict] = []
    for c in cands:
        if all(abs(c["t"] - a["t"]) >= SHOT_SEP for a in kept):
            kept.append(c)
    kept = [c for c in kept if c["depth"] >= SHOT_MIN_DEPTH and c["rel"] >= SHOT_MIN_REL]
    kept.sort(key=lambda c: c["t"])
    return kept


# ---- label assembly --------------------------------------------------------
def _fmt(x: float, n: int = 4) -> str:
    return f"{x:.{n}f}"


def _clamp3(t: float, t0: float, t1: float) -> float:
    """Round to the UI's 3 dp, keeping the window edges exact so spans still abut."""
    return t0 if t <= t0 else t1 if t >= t1 else round(t, 3)


def label(bundle_path: Path) -> dict:
    bundle = json.loads(bundle_path.read_text())
    log = Path(bundle["log_path"])
    if not log.exists():
        raise SystemExit(f"{bundle_path.name}: raw log {log} is missing; the bundle series "
                         "alone cannot be labelled (it is interpolated)")
    s = _read(log)
    t0, t1 = float(bundle["t0"]), float(bundle["t1"])
    grid = np.arange(t0, t1, 1.0 / GRID_HZ)

    enabled = _zoh(s["enabled"], grid) > 0.5
    ev: list[dict] = []

    def add(kind: str, a: int, b: int, note: str) -> None:
        ta, tb = _span_time(a, b, grid, t1)
        ev.append({"t": _clamp3(ta, t0, t1), "t_end": _clamp3(tb, t0, t1),
                   "kind": kind, "note": note, "auto": True})

    # A. wrist
    wr_raw = _zoh(s["wrist"], grid)
    wr_sp = _zoh(s["wrist_sp"], grid)
    states, target, u, err, n_artifact = _wrist_states(wr_raw, wr_sp, enabled)
    sp_edges = [t for t, _ in s["wrist_sp"]]
    for a, b, lab in _runs(states):
        seg, e_seg, sp_seg = u[a:b], err[a:b], wr_sp[a:b]
        med = float(np.nanmedian(seg)) if np.any(np.isfinite(seg)) else float("nan")
        if lab in PLATEAU_LABEL:
            # A8 can absorb a sub-0.2 s setpoint glitch (17-17-19 pulses TOP for 0.04 s at
            # 263.25 without the wrist moving); the hold statistics must exclude it.
            on = np.array([target[k] == lab for k in range(a, b)])
            sp = round(float(np.nanmedian(sp_seg[on])), 3)
            note = (f"wrist settled at {PLATEAU_LABEL[lab]} (setpoint {_fmt(sp, 3)} rot): "
                    f"median {_fmt(float(np.nanmedian(seg[on])))}, "
                    f"max |err| {_fmt(float(np.nanmax(e_seg[on])))} rot")
            if not on.all():
                note += (f" (plus {(~on).sum() / GRID_HZ:.2f} s of a different setpoint "
                         "the wrist never followed)")
            if lab == "intake_deployed":
                note += (" — intake down. Confound: the same operator switch commands BOTTOM "
                         "and arms the shooter (RobotContainer.java:196 vs :233), so this is "
                         "not independent evidence of intake intent")
            elif lab == "intake_stowed":
                note += " — raised; plateau hunts ~0.04 rot ptp. Not proven inside frame perimeter"
            else:
                note += " — partially raised transit pose (the default released position)"
        elif lab == "intake_transit":
            ta = float(grid[a])
            sps = sorted({round(float(x), 3) for x in sp_seg if np.isfinite(x)})
            first = next((float(x) for x in seg if np.isfinite(x)), float("nan"))
            last = next((float(x) for x in seg[::-1] if np.isfinite(x)), float("nan"))
            since = ta - max((t for t in sp_edges if t <= ta), default=-1e9)
            why = ("window opens with the wrist already in flight (the recorder attached mid-move)"
                   if a == 0 else
                   f"commanded move, setpoint changed {since:.2f} s before" if since <= 0.25 else
                   "NOT commanded: the wrist left a settled plateau on its own")
            note = (f"wrist not settled: {_fmt(first)} -> {_fmt(last)} rot over "
                    f"{(b - a) / GRID_HZ:.2f} s (range {_fmt(float(np.nanmin(seg)))}.."
                    f"{_fmt(float(np.nanmax(seg)))}), setpoint "
                    f"{'/'.join(_fmt(x, 3) for x in sps) or 'n/a'} — {why}")
        else:
            note = (f"robot disabled or wrist channel unavailable; wrist rests at {_fmt(med)} rot "
                    "(unpowered, held wherever the 80:1 gearbox left it) — no state claimed")
        add(lab, a, b, note)

    # B. shooter mode. Gated on Enabled: the raw tick stream keeps running across the
    # 1.18 s disable in 16-55-54 and would otherwise open a span while the robot is dead.
    auto_m = _near_tick(s["auto_tick"], grid, 0.20) & enabled
    man_m = _near_tick(s["manual_tick"], grid, 0.20) & enabled
    auto_spans = _mask_spans(auto_m, grid, t1, merge=0.5, min_dur=0.20)
    man_spans = _mask_spans(man_m, grid, t1, merge=0.5, min_dur=0.20)
    for a, b in auto_spans:
        add("shooter_auto_aim", a, b, "ContinuousShooter (GPS-assisted auto-aim) scheduled — "
                                      "MatchStatus/isShooting is only meaningful inside this span")
    for a, b in man_spans:
        add("shooter_manual", a, b,
            "ContinuousManualShooter scheduled — MatchStatus/isShooting is BLIND here (the "
            "command keeps its own unpublished isShooting), so the absence of index_feeding "
            "proves nothing in this span")
    armed = np.zeros(len(grid), dtype=bool)
    for a, b in auto_spans + man_spans:
        armed[a:b] = True
    for a, b in _mask_spans(armed, grid, t1, merge=0.5):
        add("shooter_armed", a, b, "a shooter command is scheduled, i.e. the operator metal switch "
                                   "is down in teleop — the same switch that forces the wrist to "
                                   "BOTTOM (RobotContainer.java:196/:233)")

    # C. index feeding
    shoot_m = _zoh(s["is_shooting"], grid) > 0.5
    for a, b in _mask_spans(shoot_m, grid, t1, merge=0.5, min_dur=0.05):
        valid = bool(auto_m[a:b].any())
        note = ("MatchStatus/isShooting true: the index feed roller is running forward. NOT a "
                "shot and NOT a ball count — the flag is set once per 20 ms loop whenever the "
                "turret and flywheel gates are both satisfied")
        if not valid:
            note += ". INVALID: no ContinuousShooter span overlaps, so this flag is stale"
        add("index_feeding", a, b, note)

    # D. shot candidates
    shots = _shot_candidates(s, grid, t0, t1)
    for c in shots:
        conf = "strong" if c["rel"] >= 0.08 else "weak"
        note = (f"flywheel load dip: {c['base']:.0f} -> {c['trough']:.0f} RPM, depth "
                f"{c['depth']:.0f} ({100 * c['rel']:.1f}%), {conf}, shooter={c['mode']}; applied "
                f"output rose {c['ao_pre']:.2f} -> {c['ao_peak']:.2f} (velocity loop fighting a "
                "load). ESTIMATE, not a validated shot — no ball sensor exists on this robot")
        if c["brownout"]:
            note += (". brownout_suspect: a brownout is within 0.35 s and decelerates the "
                     "wheel the same way")
        t = _clamp3(c["t"], t0, t1)
        ev.append({"t": t, "t_end": t, "kind": "shot_candidate", "note": note, "auto": True})

    # E. drive
    vel = s["velocity"]
    speed = _zoh(vel, grid, pick=lambda v: float(np.hypot(v[0], v[1])))
    omega = _zoh(vel, grid, pick=lambda v: float(v[2]))
    moving = ((speed > DRIVE_SPEED) | (np.abs(omega) > DRIVE_OMEGA)) & enabled
    for a, b in _mask_spans(np.nan_to_num(moving), grid, t1, merge=0.30, min_dur=0.25):
        pk_v, pk_w = float(np.nanmax(speed[a:b])), float(np.nanmax(np.abs(omega[a:b])))
        kind_of = ("combined" if pk_w >= 1.0 and pk_v >= 0.5 else
                   "rotation" if pk_w >= 1.0 else "translation" if pk_v >= 0.5 else "creep")
        add("drive", a, b,
            f"robot moving ({kind_of}): peak {pk_v:.2f} m/s, peak |omega| {pk_w:.2f} rad/s "
            "from raw Global/velocity (robot-relative ChassisSpeeds)")

    # F. robot state
    bat = _zoh(s["battery_v"], grid)
    for a, b in _mask_spans(_zoh(s["browned_out"], grid) > 0.5, grid, t1, merge=0.5):
        lo = float(np.nanmin(bat[a:b])) if np.any(np.isfinite(bat[a:b])) else float("nan")
        add("brownout", a, b, f"SystemStats/BrownedOut true; battery min {lo:.2f} V against the "
                              "6.75 V brownout threshold")
    for a, b in _mask_spans(~enabled, grid, t1):
        add("disabled", a, b, "DriverStation/Enabled false — gates every wrist state, drive and "
                              "shot_candidate label")

    ev.sort(key=lambda e: (e["t"], e["kind"]))
    out = {
        "stem": bundle["stem"],
        "log_path": bundle["log_path"],
        "t0": t0,
        "t1": t1,
        "epoch0": bundle.get("epoch0"),
        "video": bundle.get("video"),
        "saved_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "events": ev,
    }
    out["_artifact_samples"] = n_artifact
    return out


def _merge_manual(out: dict, dest: Path) -> int:
    """Carry hand labels forward. The UI clears `auto` on anything a human touched."""
    if not dest.exists():
        return 0
    prev = json.loads(dest.read_text())
    manual = [e for e in prev.get("events", []) if not e.get("auto")]
    dest.with_suffix(".json.bak").write_text(json.dumps(prev, indent=2))
    if prev.get("video"):  # a human may have re-synced the offset by hand
        out["video"] = prev["video"]
    out["events"] = sorted(out["events"] + manual, key=lambda e: (e["t"], e["kind"]))
    return len(manual)


def _verify(out: dict) -> list[str]:
    bad: list[str] = []
    t0, t1 = out["t0"], out["t1"]
    for key in ("stem", "log_path", "t0", "t1", "epoch0", "video", "saved_at", "events"):
        if key not in out:
            bad.append(f"missing top-level key {key}")

    for e in out["events"]:
        if set(e) < {"t", "t_end", "kind", "note", "auto"}:
            bad.append(f"event missing keys: {e}")
        if not (t0 - 1e-6 <= e["t"] <= t1 + 1e-6 and t0 - 1e-6 <= e["t_end"] <= t1 + 1e-6):
            bad.append(f"{e['kind']} @{e['t']:.3f} outside [t0,t1]")
        if e["t_end"] < e["t"]:
            bad.append(f"{e['kind']} @{e['t']:.3f} has t_end < t")
        if e.get("auto") and not e.get("note"):
            bad.append(f"{e['kind']} @{e['t']:.3f} has no note")
    for kind in {e["kind"] for e in out["events"] if e.get("auto")}:
        spans = [e for e in out["events"] if e.get("auto") and e["kind"] == kind]
        for x, y in zip(spans, spans[1:], strict=False):
            if y["t"] < x["t_end"] - 1e-6:
                bad.append(f"{kind} spans overlap: {x['t']:.3f}-{x['t_end']:.3f} vs {y['t']:.3f}")
    return bad


def _report(out: dict, n_manual: int) -> None:
    t0, t1 = out["t0"], out["t1"]
    print(f"{out['stem']}: window {t0:.3f} -> {t1:.3f} ({t1 - t0:.2f} s), "
          f"{len(out['events'])} events ({n_manual} carried-over hand labels)")
    if out.get("_artifact_samples"):
        print(f"  WARNING: {out['_artifact_samples']} wrist samples in "
              f"({ARTIFACT_LO},{ARTIFACT_HI}) "
              "discarded as neither plateau nor wrap tail")
    rows: dict[str, list[float]] = {}
    for e in out["events"]:
        if e.get("auto"):
            rows.setdefault(e["kind"], []).append(e["t_end"] - e["t"])
    for kind in sorted(rows):
        d = rows[kind]
        total = sum(d)
        pct = 100 * total / (t1 - t0)
        span = f"{total:8.2f} s ({pct:5.1f}%)" if total > 0 else "     point events"
        print(f"  {kind:18s} {len(d):3d} x {span}")
    shots = [e for e in out["events"] if e["kind"] == "shot_candidate" and e.get("auto")]
    strong = sum(1 for e in shots if "strong" in e["note"])
    if shots:
        bo = sum(1 for e in shots if "brownout_suspect" in e["note"])
        print(f"  shot_candidate detail: {strong} strong / {len(shots) - strong} weak, "
              f"{bo} brownout_suspect")


def _bundle_for(arg: str) -> Path:
    p = Path(arg)
    if p.suffix == ".json" and p.exists():
        return p
    stem = p.stem if p.suffix in (".wpilog", ".json") else arg
    return OUT_DIR / f"{stem}.bundle.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="stem, bundle.json, or .wpilog path")
    ap.add_argument("--dry-run", action="store_true", help="report only, do not write")
    args = ap.parse_args()

    for arg in args.logs:
        bundle = _bundle_for(arg)
        if not bundle.exists():
            raise SystemExit(f"no bundle at {bundle} — run `label.py prep` first")
        out = label(bundle)
        dest = OUT_DIR / f"{out['stem']}.labels.json"
        n_manual = 0 if args.dry_run else _merge_manual(out, dest)
        bad = _verify(out)
        _report(out, n_manual)
        for msg in bad:
            print(f"  FAIL {msg}")
        if bad:
            raise SystemExit("verification failed")
        if not args.dry_run:
            out.pop("_artifact_samples", None)
            dest.write_text(json.dumps(out, indent=2))
            print(f"  -> {dest.relative_to(REPO)}")


if __name__ == "__main__":
    main()
