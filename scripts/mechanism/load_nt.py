"""Zero-order-hold extraction of NT channels from a .wpilog into numpy arrays.

NT is change-triggered, so every consumer here must hold the last value rather than
interpolate. `series()` returns raw (t, v) change points; `zoh_grid()` resamples a set
of channels onto a common uniform clock by holding.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "logs"))
from wpilog import decode_value, parse_start, read_records  # noqa: E402


def load(path: str, wanted: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return {name: (t_seconds, values)} change-point series for the wanted channels."""
    ids: dict[int, tuple[str, str]] = {}
    out: dict[str, list[tuple[float, object]]] = {n: [] for n in wanted}
    want = set(wanted)
    for rec in read_records(path):
        if rec.is_control:
            st = parse_start(rec.data)
            if st and st.name in want:
                ids[st.entry_id] = (st.name, st.type)
            continue
        hit = ids.get(rec.entry_id)
        if hit is None:
            continue
        name, typ = hit
        out[name].append((rec.timestamp_us * 1e-6, decode_value(rec.data, typ)))

    res = {}
    for name, pts in out.items():
        if not pts:
            res[name] = (np.zeros(0), np.zeros(0))
            continue
        pts.sort(key=lambda p: p[0])
        t = np.array([p[0] for p in pts], dtype=float)
        v = np.array([float(p[1]) for p in pts], dtype=float)
        res[name] = (t, v)
    return res


def hold(t_src: np.ndarray, v_src: np.ndarray, t_q: np.ndarray, fill=np.nan) -> np.ndarray:
    """Zero-order hold: value at t_q is the last sample at or before t_q."""
    if len(t_src) == 0:
        return np.full_like(t_q, fill)
    idx = np.searchsorted(t_src, t_q, side="right") - 1
    v = np.where(idx >= 0, v_src[np.clip(idx, 0, None)], fill)
    return v


def zoh_grid(series: dict[str, tuple[np.ndarray, np.ndarray]], dt: float = 0.005,
             t0: float | None = None, t1: float | None = None):
    starts = [s[0][0] for s in series.values() if len(s[0])]
    ends = [s[0][-1] for s in series.values() if len(s[0])]
    lo = max(starts) if t0 is None else t0
    hi = min(ends) if t1 is None else t1
    grid = np.arange(lo, hi, dt)
    return grid, {k: hold(*v, grid) for k, v in series.items()}
