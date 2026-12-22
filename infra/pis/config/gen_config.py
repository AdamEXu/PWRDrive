#!/usr/bin/env python3
"""Generate the team's REAL Thrift config blob for the emulated Pis.

BYTE-IDENTICAL by default. Because the Blitz udev rule
(infra/pis/backend/99-blitz-usbcam-loopback.rules) symlinks each sim
v4l2loopback device to the SAME /dev/usb_camN path the real robot config pins,
the deployed config blob is the real robot's blob with NO modification. Run:

    python3 gen_config.py            # -> out/config.b64  (byte-identical)

FALLBACK overlay: if the udev symlinks are unavailable on some host, pass
--overlay to rewrite camera_path to the raw loopback devices instead:

    python3 gen_config.py --overlay  # -> camera_path = /dev/video10 / /dev/video11

The overlay is a documented divergence (perception_plan.md §7); the default
byte-identical path has NO config divergence.

Pipeline: run the team's `npm run config --silent -- --dir src/config` in the
team repo to get the exact base64 TBinaryProtocol blob, then (default) emit it
unchanged, or (--overlay) decode/patch camera_path/re-encode via the team's
generated thrift Config type.
"""
from __future__ import annotations

import argparse
import base64
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
TEAM_REPO = Path(
    os.environ.get("TEAM_REPO", str(Path.home() / "Developer/FIR/src/2026Rebuilt"))
).resolve()

# Fallback overlay only: camera name -> raw loopback device (matches the
# provisioning topology when udev usb_cam symlinks are NOT applied).
CAMERA_PATH_OVERLAY = {
    "front_left": "/dev/video10",   # agatha-king
    "rear_left": "/dev/video11",    # agatha-king
    "front_right": "/dev/video10",  # tynan
    "rear_right": "/dev/video11",   # tynan
}


def _team_python() -> str:
    cand = TEAM_REPO / ".venv-codegen" / "bin" / "python"
    return str(cand) if cand.exists() else sys.executable


def generate_base_blob() -> str:
    res = subprocess.run(
        ["npm", "run", "config", "--silent", "--", "--dir", "src/config"],
        cwd=TEAM_REPO, capture_output=True, text=True, check=True,
    )
    return res.stdout.strip()


def overlay_camera_paths(b64_blob: str) -> str:
    from thrift.transport import TTransport
    from thrift.protocol import TBinaryProtocol
    from backend.generated.thrift.config.ttypes import Config

    raw = base64.b64decode(b64_blob)
    cfg = Config()
    cfg.read(TBinaryProtocol.TBinaryProtocol(TTransport.TMemoryBuffer(raw)))
    for cam in cfg.cameras or []:
        if cam.name in CAMERA_PATH_OVERLAY:
            old = cam.camera_path
            cam.camera_path = CAMERA_PATH_OVERLAY[cam.name]
            print(f"  overlay {cam.name}: {old} -> {cam.camera_path}", file=sys.stderr)
    tout = TTransport.TMemoryBuffer()
    cfg.write(TBinaryProtocol.TBinaryProtocol(tout))
    return base64.b64encode(tout.getvalue()).decode()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--overlay", action="store_true",
                    help="fallback: rewrite camera_path to raw /dev/videoN loopback devices")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    if args.overlay:
        # Overlay needs the team's generated thrift types importable; re-exec
        # under the team python with PYTHONPATH if needed.
        if "GENCFG_REEXEC" not in os.environ:
            env = dict(os.environ)
            env["PYTHONPATH"] = f"{TEAM_REPO / 'src'}:{env.get('PYTHONPATH', '')}"
            env["GENCFG_REEXEC"] = "1"
            return subprocess.call([_team_python(), __file__, *sys.argv[1:]], env=env)
        print(">> generating real blob via `npm run config`", file=sys.stderr)
        base = generate_base_blob()
        print(">> applying fallback camera-path overlay", file=sys.stderr)
        blob = overlay_camera_paths(base)
    else:
        print(">> generating BYTE-IDENTICAL real blob via `npm run config`", file=sys.stderr)
        blob = generate_base_blob()

    (OUT / "config.b64").write_text(blob)
    print(f">> wrote {OUT / 'config.b64'} ({len(blob)} b64 chars, "
          f"{'overlay' if args.overlay else 'byte-identical'})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
