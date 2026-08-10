#!/usr/bin/env python3
"""Grab a video off an SD card (or anywhere) and trim it in one step.

Usage:
    uv run scripts/grab.py SRC DST [--start T] [--end T] [--precise] [--force]

Examples:
    uv run scripts/grab.py /Volumes/Untitled/DCIM/100GOPRO/GX010290.MP4 ~/Downloads/ --start 420 --end 600
    uv run scripts/grab.py clip.MP4 ~/Downloads --start 7:00 --end 10:00
    uv run scripts/grab.py clip.MP4 ~/Downloads/short.mp4 --end 30

Times accept plain seconds (420), or MM:SS / HH:MM:SS (7:00, 1:02:30).
Omit --start to begin at 0; omit --end to run to the end of the clip.

By default it does a fast, lossless stream copy (cuts snap to the nearest
keyframe, so the start may be off by up to ~1s). Pass --precise for a
frame-accurate cut (re-encodes, slower).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def die(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(1)


def parse_time(value: str) -> float:
    """Parse '420', '7:00', or '1:02:30.5' into seconds."""
    value = value.strip()
    try:
        parts = [float(p) for p in value.split(":")]
    except ValueError:
        die(f"could not read time {value!r} (use seconds, MM:SS, or HH:MM:SS)")
    if not 1 <= len(parts) <= 3:
        die(f"could not read time {value!r} (use seconds, MM:SS, or HH:MM:SS)")
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + part
    return seconds


def fmt_time(seconds: float) -> str:
    """Seconds -> ffmpeg-friendly HH:MM:SS.mmm."""
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}"


def unique_path(path: Path) -> Path:
    """Return path, or path with _1, _2, ... if it already exists."""
    if not path.exists():
        return path
    stem, suffix = path.stem, path.suffix
    n = 1
    while True:
        candidate = path.with_name(f"{stem}_{n}{suffix}")
        if not candidate.exists():
            return candidate
        n += 1


def human_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.1f}{unit}"
        size /= 1024
    return f"{size:.1f}TB"


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="grab",
        description="Copy a video off an SD card (or anywhere) and trim it.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("src", help="source video file")
    parser.add_argument("dst", help="destination file or directory")
    parser.add_argument("--start", default="0", metavar="T", help="start time (default: 0)")
    parser.add_argument("--end", default=None, metavar="T", help="end time (default: end of clip)")
    parser.add_argument(
        "--precise",
        action="store_true",
        help="frame-accurate cut (re-encodes; slower). Default is a fast lossless copy.",
    )
    parser.add_argument("--force", action="store_true", help="overwrite the destination if it exists")
    args = parser.parse_args()

    if not shutil.which("ffmpeg"):
        die("ffmpeg not found. Install it with: brew install ffmpeg")

    src = Path(args.src).expanduser()
    if not src.is_file():
        die(f"source not found: {src}")

    start = parse_time(args.start)
    end = parse_time(args.end) if args.end is not None else None
    if end is not None and end <= start:
        die(f"--end ({args.end}) must be after --start ({args.start})")

    # Resolve destination: directory -> keep source filename; else use as given.
    dst = Path(args.dst).expanduser()
    if args.dst.endswith(("/", "\\")) or dst.is_dir():
        dst.mkdir(parents=True, exist_ok=True)
        dst = dst / src.name
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.resolve() == src.resolve():
        die("destination is the same as the source")
    if dst.exists() and not args.force:
        dst = unique_path(dst)

    # Build the ffmpeg command. -ss before -i does a fast input seek; -t sets
    # the duration so we only ever read the slice we asked for.
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-stats", "-y",
           "-ss", fmt_time(start), "-i", str(src)]
    if end is not None:
        cmd += ["-t", fmt_time(end - start)]
    if args.precise:
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-c:a", "aac"]
    else:
        cmd += ["-c", "copy"]
    cmd += [str(dst)]

    span = f"{fmt_time(start)} -> {fmt_time(end) if end is not None else 'end'}"
    mode = "precise re-encode" if args.precise else "fast copy"
    print(f"grabbing  {src}")
    print(f"       ->  {dst}")
    print(f"    trim  {span}  ({mode})\n", flush=True)

    result = subprocess.run(cmd)
    if result.returncode != 0:
        # ffmpeg already printed the reason. Clean up the partial file.
        if dst.exists():
            dst.unlink()
        die("ffmpeg failed (see output above)")

    size = human_size(dst.stat().st_size)
    print(f"\ndone. {dst}  ({size})")


if __name__ == "__main__":
    main()
