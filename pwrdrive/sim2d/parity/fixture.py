"""What the tests need of the MuJoCo runs, small enough for the repository."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .mujoco_ref import DOMAIN
from .scenarios import TICKS
from .table import AT, SOLID

FOLDER = Path(__file__).resolve().parents[3] / "tests" / "fixtures"
RUNS, REPORTED = FOLDER / "sim2d_mujoco_runs.npz", FOLDER / "sim2d_mujoco_reported.json"
KEPT = (0, *AT)


def write(ref: dict, rows: list[dict]) -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        RUNS, pose=ref["pose"][:, KEPT], vel=ref["vel"][:, KEPT].astype(np.float32),
        hit=((ref["touch"] & SOLID) != 0).any(1), held=np.packbits(ref["held"], axis=1),
        **{k: ref[k] for k in DOMAIN},
    )  # fmt: skip
    plain = [{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in r.items()} for r in rows]
    REPORTED.write_text(json.dumps(plain, indent=1) + "\n")


def read() -> tuple[dict, list[dict]]:
    """The runs as `mujoco_ref.reference` gives them, NaN at the ticks that were not kept."""
    with np.load(RUNS) as z:
        f = {k: z[k] for k in z.files}
    ref = {k: f[k] for k in DOMAIN}
    n = len(f["pose"])
    for k in ("pose", "vel"):
        ref[k] = np.full((n, TICKS + 1, 2, 3), np.nan)
        ref[k][:, KEPT] = f[k]
    ref["held"] = np.unpackbits(f["held"], axis=1, count=TICKS).astype(bool)
    ref["touch"] = np.repeat(f["hit"][:, None], TICKS, 1).astype(np.uint8)
    return ref, json.loads(REPORTED.read_text())
