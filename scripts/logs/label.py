"""Human labelling of comp-dashboard `.wpilog` recordings, with video alignment.

Turns a raw NT recording into a browser UI where you scrub a video and the telemetry
together, then write plain-English notes onto time ranges ("intake deploys here",
"jam", "this shot missed"). Output is ``<stem>.labels.json``, which the calibration
scripts read to segment a log by what was actually happening.

Two stages::

    uv run python scripts/logs/label.py prep <file.wpilog> [--video <file>]
    uv run python scripts/logs/label.py serve <file.wpilog>       # opens the browser

``prep`` windows the log to the span where NT was actually connected (see
``_connected_window``), resamples the interesting channels onto a uniform grid, and
pre-detects the events the robot already tells us about — every ``isShooting`` rising
edge, every intake wrist deploy/stow, driving bursts, brownouts. Those land in the UI
as draft events so labelling is confirm-and-annotate rather than hunt-and-peck.

``serve`` is a localhost-only static server plus a ``POST /save`` that writes the
labels file next to the log. The video never goes through it — the page takes it from
a file picker as a blob, so scrubbing a multi-GB GoPro file stays local and instant.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import sys
import webbrowser
from datetime import datetime, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wpilog  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "Logs" / "labeled"
UI_FILE = Path(__file__).resolve().parent / "labeler.html"

GRID_HZ = 50.0
AK = "NT:/AdvantageKit/"
RO = AK + "RealOutputs/"

# name -> (channel, decoder). Decoders: "d" double, "b" bool, "vxy"/"vw" ChassisSpeeds
# components, "px"/"py"/"pr" Pose2d components.
CHANNELS: dict[str, tuple[str, str]] = {
    "speed": (RO + "Global/velocity", "vxy"),
    "omega": (RO + "Global/velocity", "vw"),
    "pose_x": (RO + "Odometry/Position", "px"),
    "pose_y": (RO + "Odometry/Position", "py"),
    "pose_r": (RO + "Odometry/Position", "pr"),
    "shooter_rpm": (RO + "Shooter/VelocityRPM", "d"),
    "shooter_req_rpm": (RO + "Shooter/RequestedVelocityRPM", "d"),
    "is_shooting": (RO + "MatchStatus/isShooting", "b"),
    "is_spun_up": (RO + "Shooter/IsSpunUp", "b"),
    "wrist": (RO + "IntakeSubsystem/WristPosition", "d"),
    "turret_deg": (RO + "Turret/PositionDeg", "d"),
    "target_dist": (RO + "Turret/DistanceToTarget", "d"),
    "battery_v": (AK + "SystemStats/BatteryVoltage", "d"),
    "browned_out": (AK + "SystemStats/BrownedOut", "b"),
    "enabled": (AK + "DriverStation/Enabled", "b"),
    "rsl": (AK + "SystemStats/RSLState", "b"),
    "climber_v": (RO + "Climber/AppliedVoltage", "d"),
    "mod7_req": (RO + "Wheels/7/requestedMps", "d"),
    "mod7_act": (RO + "Wheels/7/currentSpeed", "d"),
}

MARKER = "PWRUP:/Recorder/Marker"
EPOCH_US = AK + "SystemStats/EpochTimeMicros"

# Timeline strips: (series, label, colour, group). Same group shares a y-scale.
STRIPS = [
    ("rsl", "RSL (blinks = enabled)", "#fbbf24"),
    ("speed", "chassis |v| (m/s)", "#38bdf8"),
    ("shooter_rpm", "shooter RPM", "#f97316"),
    ("wrist", "intake wrist", "#a3e635"),
    ("turret_deg", "turret (deg)", "#c084fc"),
    ("battery_v", "battery (V)", "#f43f5e"),
]


def _decode(kind: str, data: bytes):
    if kind == "d":
        return struct.unpack("<d", data)[0] if len(data) >= 8 else math.nan
    if kind == "b":
        return float(bool(data[0])) if data else 0.0
    if kind in ("vxy", "vw"):
        if len(data) < 24:
            return math.nan
        vx, vy, w = struct.unpack("<3d", data[:24])
        return math.hypot(vx, vy) if kind == "vxy" else w
    if kind in ("px", "py", "pr"):
        if len(data) < 24:
            return math.nan
        x, y, r = struct.unpack("<3d", data[:24])
        return {"px": x, "py": y, "pr": r}[kind]
    return math.nan


def _read(path: Path) -> tuple[dict, dict[str, list[tuple[float, float]]], list[tuple[float, str]]]:
    """Return (header, {series name: [(t_s, value)]}, [(t_s, marker text)])."""
    wanted: dict[str, list[str]] = {}
    for name, (chan, _) in CHANNELS.items():
        wanted.setdefault(chan, []).append(name)
    wanted.setdefault(EPOCH_US, []).append("_epoch")
    wanted.setdefault(MARKER, []).append("_marker")

    header = _header(path)
    live: dict[int, list[str]] = {}
    out: dict[str, list[tuple[float, float]]] = {n: [] for n in CHANNELS}
    out["_epoch"] = []
    markers: list[tuple[float, str]] = []

    for rec in wpilog.read_records(path):
        if rec.is_control:
            st = wpilog.parse_start(rec.data)
            if st and st.name in wanted:
                live[st.entry_id] = wanted[st.name]
            continue
        names = live.get(rec.entry_id)
        if not names:
            continue
        t = rec.timestamp_us / 1e6
        for name in names:
            if name == "_marker":
                markers.append((t, rec.data.decode("utf-8", "replace")))
            elif name == "_epoch":
                out["_epoch"].append((t, struct.unpack("<q", rec.data)[0] / 1e6 if len(rec.data) >= 8 else math.nan))
            else:
                out[name].append((t, _decode(CHANNELS[name][1], rec.data)))
    return header, out, markers


def _header(path: Path) -> dict:
    with path.open("rb") as fh:
        blob = fh.read(4096)
    n = struct.unpack("<i", blob[8:12])[0]
    try:
        return json.loads(blob[12 : 12 + n].decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return {"raw": blob[12 : 12 + n].decode("utf-8", "replace")}


def _connected_window(markers: list[tuple[float, str]], series) -> tuple[float, float]:
    """Span where the recorder was actually attached to the robot.

    Timestamps in these files are NT *server* time — robot FPGA uptime — not recorder
    session time (`nt-recorder.cjs` stamps every value with `frame.timestampUs`). So the
    window starts at whatever the robot's uptime happened to be when the recorder
    attached: 188 s into 17-17-19, 1627 s into 16-55-54. Records before the
    `nt connected` marker are topic announcements the recorder wrote with a placeholder
    stamp of ~0.7 s and carry no samples; including them prepends a fake empty span.
    """
    start = next((t for t, m in markers if m.startswith("nt connected")), None)
    stop = next((t for t, m in markers if m.startswith("session stop")), None)
    ts = [t for s in series.values() for t, _ in s[-1:]]
    if start is None:
        start = min((s[0][0] for s in series.values() if s), default=0.0)
    return start, stop if stop is not None else max(ts, default=start)


def _grid(series: list[tuple[float, float]], grid: np.ndarray, hold: bool) -> list:
    """Resample onto `grid`. NT is change-triggered, so held values are the truth."""
    if not series:
        return [None] * len(grid)
    t = np.array([p[0] for p in series])
    v = np.array([p[1] for p in series])
    idx = np.searchsorted(t, grid, side="right") - 1
    out = np.where(idx < 0, np.nan, v[np.clip(idx, 0, len(v) - 1)])
    if not hold:  # interpolate continuous signals; gaps stay visible via the ZOH copy
        out = np.where(idx < 0, np.nan, np.interp(grid, t, v))
    return [None if not np.isfinite(x) else round(float(x), 4) for x in out]


def _spans(
    series: list[tuple[float, float]], t0: float, t1: float, *, merge: float = 0.0, min_dur: float = 0.0
) -> list[tuple[float, float, bool]]:
    """Contiguous true-spans of a boolean series, as (start, end, partial).

    `merge` closes gaps shorter than itself, `min_dur` drops the leftovers. `partial` marks
    a span already open at `t0` — the recorder only sees the robot from the moment it
    attaches, so the true start of that one is off the front of the log.
    """
    raw, open_at = [], None
    for t, v in series:
        if v and open_at is None:
            open_at = t
        elif not v and open_at is not None:
            raw.append((open_at, t))
            open_at = None
    if open_at is not None:
        raw.append((open_at, t1))
    raw = [(max(a, t0), min(b, t1)) for a, b in raw if b > t0 and a < t1]

    out: list[list[float]] = []
    for a, b in raw:
        if out and a - out[-1][1] < merge:
            out[-1][1] = b
        else:
            out.append([a, b])
    first = series[0][1] if series else 0.0
    return [(a, b, bool(first) and a <= t0 + 1e-6) for a, b in out if b - a >= min_dur]


def _detect(series, t0: float, t1: float) -> list[dict]:
    ev: list[dict] = []

    def add(kind, spans):
        for a, b, partial in spans:
            e = {"t": a, "t_end": b, "kind": kind, "auto": True, "note": ""}
            if partial:
                e["partial"] = True
            ev.append(e)

    # `isShooting` pulses per feed command, not per ball — 230 rising edges here with a
    # median gap of 0.34 s and no gap distribution that separates them. Merging at 0.5 s
    # gives burst boundaries worth reviewing; how many balls left the robot is exactly
    # what the human labels are for, so nothing here claims a count.
    add("shooting", _spans(series["is_shooting"], t0, t1, merge=0.5, min_dur=0.05))
    add("brownout", _spans(series["browned_out"], t0, t1, merge=0.5))

    # No wrist detector here. `WristPosition` is the raw absolute encoder on [0,1) with
    # 0.000 = fully down, so "high value = deployed" is inverted, and the encoder wrap sits
    # inside the deployed plateau so any bare threshold also fires on the near-1.0 samples.
    # In 16-55-54 the old heuristic emitted its 8 `intake_out` spans on the *stowed* holds
    # plus one on the wrap. Wrist state needs the setpoint: see `autolabel.py`.

    speed = [(t, v) for t, v in series["speed"] if t0 <= t <= t1 and v is not None and math.isfinite(v)]
    add("drive", _spans([(t, float(v > 1.0)) for t, v in speed], t0, t1, merge=0.5, min_dur=0.4))

    # Disable is the one transition that is both a real logged edge and unmistakable on
    # camera (robot dies, RSL stops blinking), so it is the anchor to sync video against.
    # Scan the unwindowed series: the sample establishing "was enabled" is the announcement
    # record stamped ~0.7 s, well before the window, so windowing first hides the edge.
    prev = None
    for t, v in series["enabled"]:
        if prev and not v and t0 <= t <= t1:
            ev.append({"t": t, "t_end": t, "kind": "disable", "auto": True, "note": "sync anchor"})
        prev = v

    ev.sort(key=lambda e: e["t"])
    return ev


def _video_epoch(path: Path) -> float | None:
    """Wall-clock start of a video file, via its container creation_time."""
    try:
        raw = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(path)],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout
        stamp = json.loads(raw)["format"]["tags"]["creation_time"]
    except (subprocess.SubprocessError, KeyError, json.JSONDecodeError, FileNotFoundError):
        return None
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()


def prep(log: Path, video: Path | None, offset: float | None = None, lead: float | None = None) -> Path:
    header, series, markers = _read(log)
    t0, t1 = _connected_window(markers, series)
    grid = np.arange(t0, t1, 1.0 / GRID_HZ)

    epoch0 = None
    if series["_epoch"]:
        e = np.array(series["_epoch"])
        epoch0 = float(np.interp(t0, e[:, 0], e[:, 1]))

    bundle = {
        "stem": log.stem,
        "log_path": str(log),
        "header": header,
        "t0": t0,
        "t1": t1,
        "hz": GRID_HZ,
        "epoch0": epoch0,
        "epoch0_iso": datetime.fromtimestamp(epoch0, timezone.utc).isoformat() if epoch0 else None,
        "markers": [{"t": t, "text": m} for t, m in markers],
        "strips": [{"key": k, "label": lab, "color": c} for k, lab, c in STRIPS],
        "series": {
            name: _grid(series[name], grid, hold=kind == "b")
            for name, (_, kind) in CHANNELS.items()
        },
        "events": _detect(series, t0, t1),
        "video": None,
    }

    # The dashboard's own webcam capture is stamped into the log, so its offset is known
    # exactly and needs no eyeballing.
    vstart = next((t for t, m in markers if m.startswith("video start")), None)
    if vstart is not None:
        bundle["video"] = {"kind": "recorder", "log_t": vstart, "offset": vstart, "name": f"{log.stem}.webm"}
    if video is not None:
        vep = _video_epoch(video)
        bundle["video"] = {
            "kind": "external", "name": video.name, "epoch": vep,
            "offset": (vep - epoch0 + t0) if (vep and epoch0) else None,
        }
    # Auto Record opens the session on robot enable, so the window start *is* enable and
    # "video began N s before enable" pins the offset outright.
    if lead is not None:
        offset = t0 - lead
    if offset is not None:
        # An explicit offset means an outside camera, so drop any recorder-webcam
        # identity — keeping its filename would make the UI claim a match it does not have.
        bundle["video"] = {"kind": "external", "name": video.name if video else None,
                           "offset": offset, "lead": lead}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dest = OUT_DIR / f"{log.stem}.bundle.json"
    dest.write_text(json.dumps(bundle, separators=(",", ":")))

    n_auto = len(bundle["events"])
    kinds = {}
    for e in bundle["events"]:
        kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
    print(f"{log.name}: connected window {t0:.1f}s -> {t1:.1f}s ({t1 - t0:.0f}s), {len(grid)} grid points")
    if epoch0:
        print(f"  wall clock at window start: {datetime.fromtimestamp(epoch0)}")
    if bundle["video"]:
        v = bundle["video"]
        off = v.get("offset")
        print(f"  video: {v.get('name') or '(unnamed)'} ({v['kind']}), "
              + ("offset unknown - sync by hand" if off is None else f"log t = video t + {off:.2f}s"))
        if off is not None:
            print("  check these land where you expect in the video:")
            for e in bundle["events"]:
                if e["kind"] == "disable" or e is next((x for x in bundle["events"] if x["kind"] == "drive"), None):
                    vt = e["t"] - off
                    print(f"    {e['kind']:8s} log {e['t']:.2f} -> video {int(vt // 60)}:{vt % 60:05.2f}")
    print(f"  {n_auto} draft events: " + ", ".join(f"{k}x{n}" for k, n in sorted(kinds.items())))
    print(f"  -> {dest.relative_to(REPO)}")
    return dest


class _Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, stem: str, **kw):
        self.stem = stem
        super().__init__(*a, directory=str(OUT_DIR), **kw)

    def do_GET(self):  # noqa: N802
        if self.path.split("?")[0] in ("/", "/index.html"):
            body = UI_FILE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def do_POST(self):  # noqa: N802
        if self.path != "/save":
            self.send_error(404)
            return
        payload = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        body = json.loads(payload)
        # The page picks its log from the query string, so trust the body over the stem
        # this server happened to start with — otherwise switching logs in the URL
        # silently overwrites the first log's labels.
        stem = Path(body.get("stem") or self.stem).name
        dest = OUT_DIR / f"{stem}.labels.json"
        dest.write_bytes(payload)
        n = len(body.get("events", []))
        print(f"saved {n} labels -> {dest.relative_to(REPO)}")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"ok": True, "path": str(dest), "events": n}).encode())

    def log_message(self, *a):
        pass


def serve(log: Path, port: int) -> None:
    bundle = OUT_DIR / f"{log.stem}.bundle.json"
    if not bundle.exists():
        prep(log, None)
    srv = ThreadingHTTPServer(("127.0.0.1", port), partial(_Handler, stem=log.stem))
    url = f"http://127.0.0.1:{port}/?log={log.stem}"
    print(f"\n  labeler: {url}\n  ctrl-c to stop\n")
    webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prep", help="extract a log into a labelling bundle")
    p.add_argument("log", type=Path)
    p.add_argument("--video", type=Path, help="align this video by its creation timestamp")
    p.add_argument("--video-offset", type=float, metavar="S",
                   help="log time of video t=0, overriding any detected alignment")
    p.add_argument("--video-lead", type=float, metavar="S",
                   help="seconds of video before the robot enabled (Auto Record starts the "
                        "session on enable, so enable is the window start)")

    s = sub.add_parser("serve", help="open the labelling UI")
    s.add_argument("log", type=Path)
    s.add_argument("--port", type=int, default=8777)

    args = ap.parse_args()
    if args.cmd == "prep":
        prep(args.log, args.video, args.video_offset, args.video_lead)
    else:
        serve(args.log, args.port)


if __name__ == "__main__":
    main()
