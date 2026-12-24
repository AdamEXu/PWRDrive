"""Inspect an AdvantageKit-produced ``.wpilog``: channel inventory + health/driver report.

The REV-converted logs in ``Logs/converted`` only carry mechanism data. A log written by
``WPILOGWriter`` on the RIO additionally carries AdvantageKit's automatic DriverStation
and SystemStats captures — joystick axes/buttons, battery voltage, brownout flag, CAN
utilization — which is what makes swerve calibration and brownout diagnosis possible.

Usage::

    uv run python scripts/logs/inspect.py <file.wpilog>            # full report
    uv run python scripts/logs/inspect.py <file.wpilog> --list     # channel inventory only
    uv run python scripts/logs/inspect.py <file.wpilog> --grep swerve
"""

from __future__ import annotations

import argparse
import struct
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from wpilog import Record, StartRecord, decode_value, parse_start, read_records  # noqa: E402


def _decode(data: bytes, typ: str):
    """decode_value plus the float[]/string[] cases AdvantageKit's DS capture uses."""
    if typ == "float[]":
        n = len(data) // 4
        return list(struct.unpack(f"<{n}f", data[: n * 4]))
    if typ == "string[]":
        return [data]  # not needed for our channels; keep raw
    return decode_value(data, typ)


@dataclass
class Channel:
    entry_id: int
    name: str
    type: str
    count: int = 0
    first_us: int | None = None
    last_us: int | None = None
    samples: list = field(default_factory=list)  # (ts_us, value), only when captured


CAPTURE_PREFIXES = (
    "/DriverStation/",
    "DriverStation/",
    "/SystemStats/",
    "SystemStats/",
    "NT:/AdvantageKit/DriverStation/",
    "NT:/AdvantageKit/SystemStats/",
    "RealOutputs/SwerveSubsystem/",
    "NT:/AdvantageKit/RealOutputs/SwerveSubsystem/",
)


def scan(path: Path, capture: bool = True) -> dict[int, Channel]:
    channels: dict[int, Channel] = {}
    for rec in read_records(path):
        if rec.is_control:
            start = parse_start(rec.data)
            if start is not None:
                channels[start.entry_id] = Channel(start.entry_id, start.name, start.type)
            continue
        ch = channels.get(rec.entry_id)
        if ch is None:
            continue
        ch.count += 1
        if ch.first_us is None:
            ch.first_us = rec.timestamp_us
        ch.last_us = rec.timestamp_us
        if capture and _should_capture(ch.name):
            try:
                ch.samples.append((rec.timestamp_us, _decode(rec.data, ch.type)))
            except Exception:
                pass
    return channels


def _should_capture(name: str) -> bool:
    return any(p in name for p in ("DriverStation/", "SystemStats/", "SwerveSubsystem/", "Odometry/"))


def _fmt_dur(us: int | None) -> str:
    if us is None:
        return "-"
    return f"{us / 1e6:8.1f}s"


def print_inventory(channels: dict[int, Channel], grep: str | None) -> None:
    rows = sorted(channels.values(), key=lambda c: c.name)
    if grep:
        g = grep.lower()
        rows = [c for c in rows if g in c.name.lower()]
    print(f"{'count':>9}  {'type':<12} {'first':>10} {'last':>10}  name")
    print("-" * 100)
    for c in rows:
        print(f"{c.count:>9}  {c.type:<12} {_fmt_dur(c.first_us)} {_fmt_dur(c.last_us)}  {c.name}")
    total = sum(c.count for c in channels.values())
    print(f"\n{len(rows)} channels shown / {len(channels)} total, {total:,} data records")


def find(channels: dict[int, Channel], *needles: str) -> list[Channel]:
    out = []
    for c in channels.values():
        low = c.name.lower()
        if all(n.lower() in low for n in needles):
            out.append(c)
    return sorted(out, key=lambda c: c.name)


def report(channels: dict[int, Channel]) -> None:
    span = [c for c in channels.values() if c.first_us is not None]
    if span:
        t0 = min(c.first_us for c in span)
        t1 = max(c.last_us for c in span)
        print(f"\n=== LOG SPAN ===\n{(t1 - t0) / 1e6:.1f} s of data, "
              f"{sum(c.count for c in channels.values()):,} records, {len(channels)} channels\n")

    # --- enable windows -------------------------------------------------------
    for c in find(channels, "DriverStation/Enabled"):
        windows, start = [], None
        for ts, v in c.samples:
            if v and start is None:
                start = ts
            elif not v and start is not None:
                windows.append((start, ts))
                start = None
        if start is not None and c.last_us:
            windows.append((start, c.last_us))
        print(f"=== ENABLE WINDOWS ({c.name}) ===")
        for i, (a, b) in enumerate(windows, 1):
            print(f"  #{i}: {a/1e6:8.1f}s -> {b/1e6:8.1f}s   ({(b-a)/1e6:.1f}s)")
        print(f"  total enabled: {sum(b-a for a, b in windows)/1e6:.1f}s\n")

    # --- battery / brownout ---------------------------------------------------
    for c in find(channels, "BatteryVoltage"):
        vals = [v for _, v in c.samples if isinstance(v, (int, float))]
        if not vals:
            continue
        vals_sorted = sorted(vals)
        p01 = vals_sorted[max(0, int(len(vals_sorted) * 0.01) - 1)]
        print(f"=== BATTERY ({c.name}) ===")
        print(f"  min {min(vals):.2f} V | p1 {p01:.2f} V | mean {sum(vals)/len(vals):.2f} V | max {max(vals):.2f} V")
        for thresh in (7.0, 7.5, 8.0, 9.0, 10.0):
            n = sum(1 for v in vals if v < thresh)
            if n:
                print(f"  samples < {thresh:4.1f} V: {n:6,} ({100*n/len(vals):5.2f}%)")
        # worst dips with timestamps
        dips = sorted(((v, ts) for ts, v in c.samples if isinstance(v, (int, float))))[:8]
        print("  worst dips: " + ", ".join(f"{v:.2f}V@{ts/1e6:.1f}s" for v, ts in dips))
        print()

    for c in find(channels, "BrownedOut"):
        events = [ts for ts, v in c.samples if v]
        print(f"=== BROWNOUT FLAG ({c.name}) ===")
        print(f"  {len(events)} samples with BrownedOut=true")
        if events:
            print("  first 10: " + ", ".join(f"{t/1e6:.1f}s" for t in events[:10]))
        print()

    # --- CAN bus --------------------------------------------------------------
    for c in find(channels, "CAN"):
        vals = [v for _, v in c.samples if isinstance(v, (int, float))]
        if vals:
            print(f"  {c.name}: min {min(vals):.2f} mean {sum(vals)/len(vals):.2f} max {max(vals):.2f}")

    # --- joysticks ------------------------------------------------------------
    print("\n=== JOYSTICKS ===")
    for c in find(channels, "Joystick"):
        if not c.samples:
            print(f"  {c.name}: {c.count} records (not decoded)")
            continue
        first = c.samples[0][1]
        if isinstance(first, list) and first and isinstance(first[0], float):
            n_ax = max(len(v) for _, v in c.samples if isinstance(v, list))
            print(f"  {c.name}: {c.count} records, {n_ax} axes")
            for ax in range(n_ax):
                series = [v[ax] for _, v in c.samples if isinstance(v, list) and len(v) > ax]
                if not series:
                    continue
                active = sum(1 for s in series if abs(s) > 0.05)
                print(f"      axis{ax}: min {min(series):+.3f} max {max(series):+.3f} "
                      f"| {100*active/len(series):5.1f}% outside deadband")
        else:
            print(f"  {c.name}: {c.count} records, sample={first!r}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    ap.add_argument("--list", action="store_true", help="print channel inventory only")
    ap.add_argument("--grep", help="filter inventory by substring")
    args = ap.parse_args()

    if not args.path.exists():
        print(f"no such file: {args.path}", file=sys.stderr)
        return 1

    channels = scan(args.path)
    if args.list or args.grep:
        print_inventory(channels, args.grep)
    else:
        report(channels)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
