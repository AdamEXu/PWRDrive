#!/usr/bin/env python3
"""Generate the REAL team Thrift config blob with a sim camera-path overlay.

Pipeline (uses the team's own toolchain for everything but a surgical swap):
  1. Run `npm run config --silent -- --dir src/config` in the team repo. This
     produces the exact base64 TBinaryProtocol blob the real robot deploys.
  2. Decode it with the team's generated thrift `Config` ttype.
  3. Overlay: rewrite each camera's `camera_path` to the VM's v4l2loopback
     device (/dev/video10, /dev/video11) per the provisioning topology. EVERY
     other field (intrinsics, extrinsics, EKF noise, tag map, pi_to_run_on,
     resolution, fps, exposure) is left byte-identical to the real config.
  4. Re-encode to base64. One blob serves all VMs: each april-server filters
     cameras by `pi_to_run_on == hostname`, so the shared blob is correct
     everywhere.

The sim camera->device map mirrors infra/pis/README.md:
  agatha-king (pi-cam1): front_left=/dev/video10, rear_left=/dev/video11
  tynan       (pi-cam2): front_right=/dev/video10, rear_right=/dev/video11

Output: infra/pis/config/out/config.b64 (the blob the shim passes via
--config-file-path). Also writes per-VM name files and basic_system_config.
"""
from __future__ import annotations

import base64
import os
import subprocess
import sys
from pathlib import Path

# --- locations -------------------------------------------------------------
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
TEAM_REPO = Path(
    os.environ.get("TEAM_REPO", str(Path.home() / "Developer/FIR/src/2026Rebuilt"))
).resolve()

# Camera name -> sim v4l2loopback device path. Same device numbers on both cam
# VMs; which VM a camera lands on is decided by its (unchanged) pi_to_run_on.
CAMERA_PATH_OVERLAY = {
    "front_left": "/dev/video10",   # agatha-king
    "rear_left": "/dev/video11",    # agatha-king
    "front_right": "/dev/video10",  # tynan
    "rear_right": "/dev/video11",   # tynan
}


def _team_python() -> str:
    """A Python that can import the team's generated thrift ttypes.

    We reuse the codegen venv created during backend deploy if present, else
    fall back to the current interpreter (must have `thrift` + the generated
    package importable via PYTHONPATH=src).
    """
    cand = TEAM_REPO / ".venv-codegen" / "bin" / "python"
    return str(cand) if cand.exists() else sys.executable


def generate_base_blob() -> str:
    """Return the real config as a base64 TBinaryProtocol string."""
    res = subprocess.run(
        ["npm", "run", "config", "--silent", "--", "--dir", "src/config"],
        cwd=TEAM_REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def overlay_camera_paths(b64_blob: str) -> str:
    """Decode, swap camera_path per CAMERA_PATH_OVERLAY, re-encode to base64."""
    # Import the team's generated thrift types (needs PYTHONPATH=src at runtime;
    # this function is run under _team_python() with that env set by main()).
    from backend.generated.thrift.config.ttypes import Config
    from thrift.protocol import TBinaryProtocol
    from thrift.transport import TTransport

    raw = base64.b64decode(b64_blob)
    tin = TTransport.TMemoryBuffer(raw)
    pin = TBinaryProtocol.TBinaryProtocol(tin)
    cfg = Config()
    cfg.read(pin)

    changed = []
    for cam in cfg.cameras or []:
        if cam.name in CAMERA_PATH_OVERLAY:
            old = cam.camera_path
            cam.camera_path = CAMERA_PATH_OVERLAY[cam.name]
            changed.append(f"{cam.name}: {old} -> {cam.camera_path}")
    if len(changed) != len(CAMERA_PATH_OVERLAY):
        print(
            f"WARNING: expected {len(CAMERA_PATH_OVERLAY)} cameras remapped, "
            f"got {len(changed)}. Cameras in config: "
            f"{[c.name for c in (cfg.cameras or [])]}",
            file=sys.stderr,
        )
    for c in changed:
        print(f"  overlay {c}", file=sys.stderr)

    tout = TTransport.TMemoryBuffer()
    pout = TBinaryProtocol.TBinaryProtocol(tout)
    cfg.write(pout)
    return base64.b64encode(tout.getvalue()).decode()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    # Step 1+2+3 must run under a Python that can import the generated thrift
    # package. If we're not that Python, re-exec ourselves under it.
    tp = _team_python()
    if (
        os.path.realpath(tp) != os.path.realpath(sys.executable)
        or "GENCFG_REEXEC" not in os.environ
    ):
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{TEAM_REPO / 'src'}:{env.get('PYTHONPATH', '')}"
        env["GENCFG_REEXEC"] = "1"
        return subprocess.call([tp, __file__, *sys.argv[1:]], env=env)

    print(">> generating real config blob via `npm run config`", file=sys.stderr)
    base = generate_base_blob()
    print(">> applying sim camera-path overlay", file=sys.stderr)
    simmed = overlay_camera_paths(base)

    blob_path = OUT / "config.b64"
    blob_path.write_text(simmed)
    print(f">> wrote {blob_path} ({len(simmed)} b64 chars)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
