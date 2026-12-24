"""Count and quality-check the downloaded Zebra MotionWorks matches.

    uv run python -m pwrdrive.learned_driving.human_data.inventory

Reads the raw download and writes inventory.json (totals per event and season) and
inventory_matches.csv (one row per match). Positions stay in feet, as delivered.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .download import RAW, YEARS

FIELD_FT = (54.0, 27.0)
EDGE_FT = 1.0
FROZEN_S = 0.5
MAX_SPEED_FTPS = 25.0
NARROW_FT = 32.0
PERCENTILES = (0.1, 1, 50, 99, 99.9)


def parse_tracks(zebra: dict) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Times (n,), alliance per robot, and positions (robots, n, 2) with NaN for gaps."""
    times = np.array(zebra["times"], dtype=float)
    alliances, tracks = [], []
    for alliance in ("red", "blue"):
        for robot in zebra["alliances"][alliance]:
            alliances.append(alliance)
            tracks.append(np.array([robot["xs"], robot["ys"]], dtype=float).T)
    positions = np.array(tracks).reshape(len(tracks), len(times), 2)
    positions[np.isnan(positions).any(axis=2)] = np.nan
    return times, alliances, positions


def frozen_mask(times: np.ndarray, track: np.ndarray) -> np.ndarray:
    """Samples inside a stretch of identical positions lasting at least FROZEN_S."""
    mask = np.zeros(len(track), dtype=bool)
    if len(track) < 2:
        return mask
    same = (track[1:] == track[:-1]).all(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[0, same.astype(int), 0]))
    for start, end in zip(edges[::2], edges[1::2], strict=True):
        if times[end] - times[start] >= FROZEN_S - 1e-6:
            mask[start : end + 1] = True
    return mask


def jump_count(times: np.ndarray, track: np.ndarray) -> tuple[int, int]:
    """(impossible steps, steps checked) between neighbouring valid samples."""
    dt = np.diff(times)
    step = np.hypot(*np.diff(track, axis=0).T)
    valid = np.isfinite(step) & (dt > 0)
    return int((step[valid] > MAX_SPEED_FTPS * dt[valid]).sum()), int(valid.sum())


def match_row(zebra: dict) -> tuple[dict, np.ndarray]:
    times, alliances, positions = parse_tracks(zebra)
    present = np.isfinite(positions[:, :, 0])
    counts = {"samples": present.size, "missing": int((~present).sum())}
    counts["valid"] = int(present.sum())
    counts["frozen"] = sum(int(frozen_mask(times, p).sum()) for p in positions)
    jumps = [jump_count(times, p) for p in positions]
    counts["jumps"] = sum(j for j, _ in jumps)
    counts["steps"] = sum(n for _, n in jumps)
    points = positions[present]
    low, high = points < -EDGE_FT, points > np.array(FIELD_FT) + EDGE_FT
    counts["outside"] = int((low | high).any(axis=1).sum())
    span = float(np.ptp(np.percentile(points[:, 0], (2, 98)))) if len(points) else None
    start_x = {"red": [], "blue": []}
    for alliance, track, ok in zip(alliances, positions, present, strict=True):
        if ok.any():
            start_x[alliance].append(track[ok.argmax(), 0])
    row = {
        "key": zebra["key"],
        "duration_s": float(times[-1]) if len(times) else 0.0,
        "dt_median_s": float(np.median(np.diff(times))) if len(times) > 1 else None,
        "dt_max_s": float(np.diff(times).max()) if len(times) > 1 else None,
        "robots_with_data": int(present.any(axis=1).sum()),
        "robots_half_covered": int((present.mean(axis=1) >= 0.5).sum()) if len(times) else 0,
        "red_start_x": float(np.median(start_x["red"])) if start_x["red"] else None,
        "blue_start_x": float(np.median(start_x["blue"])) if start_x["blue"] else None,
        "x_span_ft": span,
        **counts,
    }
    return row, points


def ratio(part: float, whole: float) -> float | None:
    return round(part / whole, 5) if whole else None


def summarize(rows: list[dict], points: np.ndarray) -> dict:
    counted = ("samples", "missing", "valid", "frozen", "jumps", "steps", "outside")
    total = {k: sum(r[k] for r in rows) for k in counted}
    sides = [(r["red_start_x"], r["blue_start_x"]) for r in rows]
    sides = [(r, b) for r, b in sides if r is not None and b is not None]
    durations = [r["duration_s"] for r in rows]
    result = {
        "matches": len(rows),
        "all_six_robots": sum(r["robots_with_data"] == 6 for r in rows),
        "all_six_half_covered": sum(r["robots_half_covered"] == 6 for r in rows),
        "robot_hours": round(total["valid"] * 0.1 / 3600, 2),
        "duration_s_min_median_max": [float(f(durations)) for f in (min, np.median, max)],
        "missing_fraction": ratio(total["missing"], total["samples"]),
        "frozen_fraction": ratio(total["frozen"], total["valid"]),
        "jumps": total["jumps"],
        "jump_fraction": ratio(total["jumps"], total["steps"]),
        "matches_with_jumps": sum(r["jumps"] > 0 for r in rows),
        "outside_field_fraction": ratio(total["outside"], total["valid"]),
        "matches_with_narrow_x_span": sum(
            r["x_span_ft"] is not None and r["x_span_ft"] < NARROW_FT for r in rows
        ),
        "matches_red_starts_at_high_x": sum(r > b for r, b in sides),
        "matches_blue_starts_at_high_x": sum(r < b for r, b in sides),
    }
    if len(points):
        for i, axis in enumerate("xy"):
            spread = np.percentile(points[:, i], PERCENTILES)
            result[f"{axis}_percentiles_ft"] = spread.round(2).tolist()
    return result


def build(raw: Path, years: list[int]) -> tuple[dict, list[dict]]:
    report = {
        "units": "feet",
        "thresholds": {
            "field_ft": FIELD_FT,
            "edge_ft": EDGE_FT,
            "frozen_s": FROZEN_S,
            "max_speed_ftps": MAX_SPEED_FTPS,
            "narrow_x_span_ft": NARROW_FT,
            "percentiles": PERCENTILES,
        },
        "seasons": {},
        "events": {},
    }
    all_rows = []
    for year in years:
        rows, points = defaultdict(list), defaultdict(list)
        for line in (raw / "metadata" / f"{year}.jsonl").read_text().splitlines():
            meta = json.loads(line)
            event, key = meta["event_key"], meta["key"]
            row, xy = match_row(json.loads((raw / "zebra" / event / f"{key}.json").read_bytes()))
            row = {"year": year, "event": event, "comp_level": meta["comp_level"], **row}
            rows[event].append(row)
            points[event].append(xy.astype(np.float32))
            report["events"].setdefault(event, {"name": meta["event_name"]})
        for event in rows:
            report["events"][event] |= summarize(rows[event], np.concatenate(points[event]))
        season = [r for event_rows in rows.values() for r in event_rows]
        if season:
            xy = np.concatenate([p for event_points in points.values() for p in event_points])
            report["seasons"][year] = {"events": len(rows), **summarize(season, xy)}
        all_rows += season
    return report, all_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--years", type=int, nargs="+", default=list(YEARS))
    parser.add_argument("--raw", type=Path, default=RAW)
    args = parser.parse_args()
    report, rows = build(args.raw, args.years)
    out = args.raw.parent
    (out / "inventory.json").write_text(json.dumps(report, indent=1))
    if rows:
        with (out / "inventory_matches.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, rows[0])
            writer.writeheader()
            writer.writerows(rows)
    for name, s in [*report["seasons"].items(), *report["events"].items()]:
        print(
            f"{name!s:10} {s['matches']:4d} matches, six robots {s['all_six_robots']:4d}, "
            f"missing {s['missing_fraction']:.2%}, frozen {s['frozen_fraction'] or 0:.2%}, "
            f"jumps {s['jumps']}, outside {s['outside_field_fraction'] or 0:.2%}, "
            f"red/blue high x {s['matches_red_starts_at_high_x']}"
            f"/{s['matches_blue_starts_at_high_x']}"
        )


if __name__ == "__main__":
    main()
