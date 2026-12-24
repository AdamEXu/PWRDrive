"""Batch-convert selected ``.revlog`` files to WPILOG using REV's converter.

Reads the read-only raw logs in ``Logs/`` and writes ``.wpilog`` files to
``Logs/converted/`` (never touching the originals). Selection is by event preset
(Central Valley / San Francisco) or an explicit glob; tiny/empty files are skipped with a
recorded reason. Every run writes ``Logs/converted/convert_manifest.json`` describing what
was converted and what was skipped and why.

The converter is REV's ``@rev-robotics/revlog-converter`` npm package, installed locally
under ``scripts/logs/node_modules`` (run ``npm install`` in ``scripts/logs`` once). We shell
out to its CLI. CLI gotcha, learned the hard way: the output MUST be passed as ``-o out``;
the positional output form silently fails.

Run (from repo root)::

    uv run python scripts/logs/convert.py --event caclv
    uv run python scripts/logs/convert.py --event sf
    uv run python scripts/logs/convert.py --glob 'REV_20260327_*'
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOGS_DIR = REPO / "Logs"
OUT_DIR = LOGS_DIR / "converted"
HERE = Path(__file__).resolve().parent
CONVERTER_BIN = HERE / "node_modules" / ".bin" / "revlog-converter"

# Event date presets (filename timestamps are UTC). See docs/robot_logs.md.
EVENT_DATES: dict[str, tuple[str, ...]] = {
    "caclv": ("20260327", "20260328", "20260329"),  # Central Valley (best match data)
    "sf": ("20260313", "20260314", "20260315"),  # San Francisco
}

MIN_BYTES = 1_000_000  # ~1 MB: below this is almost always a boot/idle cycle, skip.


def select_files(event: str | None, glob: str | None) -> list[Path]:
    """Resolve the set of source ``.revlog`` files for this run, sorted by name."""
    if glob:
        return sorted(LOGS_DIR.glob(glob if glob.endswith(".revlog") else f"{glob}.revlog"))
    if event:
        dates = EVENT_DATES[event]
        files: list[Path] = []
        for d in dates:
            files.extend(LOGS_DIR.glob(f"REV_{d}_*.revlog"))
        return sorted(files)
    return sorted(LOGS_DIR.glob("*.revlog"))


def convert_one(src: Path, dst: Path) -> tuple[bool, str]:
    """Convert one file; return ``(ok, message)``. Never raises on converter failure."""
    try:
        proc = subprocess.run(
            [str(CONVERTER_BIN), str(src), "-o", str(dst)],
            capture_output=True,
            text=True,
            timeout=600,
        )
    except subprocess.TimeoutExpired:
        return False, "converter timed out (>600s)"
    if proc.returncode != 0 or not dst.exists():
        return False, f"converter rc={proc.returncode}: {proc.stderr.strip()[:200]}"
    return True, f"{dst.stat().st_size} bytes"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--event", choices=sorted(EVENT_DATES), help="event date preset")
    g.add_argument("--glob", help="filename glob under Logs/ (without or with .revlog)")
    ap.add_argument(
        "--min-bytes", type=int, default=MIN_BYTES, help="skip source files smaller than this"
    )
    ap.add_argument("--force", action="store_true", help="re-convert even if output exists")
    args = ap.parse_args()

    if not CONVERTER_BIN.exists():
        raise SystemExit(
            f"converter not found at {CONVERTER_BIN}\n"
            "Run: (cd scripts/logs && npm install)"
        )
    if shutil.which("node") is None:
        raise SystemExit("node not found on PATH; install Node.js to run the converter")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = select_files(args.event, args.glob)
    if not files:
        raise SystemExit("no source .revlog files matched the selection")

    print(f"selected {len(files)} file(s); output -> {OUT_DIR}")
    converted, skipped = [], []
    t0 = time.time()
    for i, src in enumerate(files, 1):
        size = src.stat().st_size
        dst = OUT_DIR / f"{src.stem}.wpilog"
        rec = {"source": src.name, "source_bytes": size}
        if size == 0:
            rec["reason"] = "zero-byte file"
            skipped.append(rec)
            print(f"[{i}/{len(files)}] SKIP {src.name} (zero-byte)")
            continue
        if size < args.min_bytes:
            rec["reason"] = f"below min-bytes ({size} < {args.min_bytes}); likely boot/idle"
            skipped.append(rec)
            print(f"[{i}/{len(files)}] SKIP {src.name} ({size/1e6:.2f} MB, tiny)")
            continue
        if dst.exists() and not args.force:
            rec["output"] = dst.name
            rec["output_bytes"] = dst.stat().st_size
            rec["reason"] = "already converted (use --force to redo)"
            converted.append(rec)
            print(f"[{i}/{len(files)}] HAVE {dst.name}")
            continue
        ok, msg = convert_one(src, dst)
        if ok:
            rec["output"] = dst.name
            rec["output_bytes"] = dst.stat().st_size
            converted.append(rec)
            print(f"[{i}/{len(files)}] OK   {src.name} -> {dst.name} ({dst.stat().st_size/1e6:.1f} MB)")
        else:
            rec["reason"] = f"conversion failed: {msg}"
            skipped.append(rec)
            print(f"[{i}/{len(files)}] FAIL {src.name}: {msg}")

    manifest = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "selection": {"event": args.event, "glob": args.glob, "min_bytes": args.min_bytes},
        "n_converted": len(converted),
        "n_skipped": len(skipped),
        "converted": converted,
        "skipped": skipped,
    }
    (OUT_DIR / "convert_manifest.json").write_text(json.dumps(manifest, indent=2))
    dt = time.time() - t0
    print(
        f"\ndone in {dt:.1f}s: {len(converted)} converted, {len(skipped)} skipped "
        f"-> {OUT_DIR/'convert_manifest.json'}"
    )


if __name__ == "__main__":
    main()
