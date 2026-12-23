"""Errors of one 2D simulator against the MuJoCo runs, manoeuvre by manoeuvre."""

from __future__ import annotations

import math

import numpy as np

from .scenarios import DT, Case

TIMES = (0.5, 1.0, 2.0, 4.0)
AT = [round(t / DT) for t in TIMES]
SOLID = 1 | 2  # a structure or a robot; driving over a bump is not a contact


def errors(ref: dict, sim: dict) -> dict:
    """(cases, times, robots) position m, heading rad and velocity m/s errors; NaN: no robot."""
    p, q = ref["pose"][:, AT], sim["pose"][:, AT]
    v, u = ref["vel"][:, AT], sim["vel"][:, AT]
    turn = (q[..., 2] - p[..., 2] + math.pi) % (2 * math.pi) - math.pi
    return dict(
        position=np.hypot(*(q - p)[..., :2].transpose(3, 0, 1, 2)),
        heading=np.abs(turn),
        speed=np.hypot(*(u - v)[..., :2].transpose(3, 0, 1, 2)),
    )


def rows(cases: list[Case], ref: dict, sim: dict) -> list[dict]:
    e = errors(ref, sim)
    names = np.array([c.name for c in cases])
    out = []
    for name in dict.fromkeys(names):
        m = names == name
        r = {"name": name}
        for k, a in e.items():
            flat = a[m].transpose(1, 0, 2).reshape(len(AT), -1)
            flat = flat[:, ~np.isnan(flat[0])]
            r[k] = np.stack((np.median(flat, 1), np.percentile(flat, 95, axis=1)), 1)
        hit = ((ref["touch"][m] & SOLID) != 0).any((1, 2))
        hit2 = np.asarray(sim["touch"])[m].astype(bool).any((1, 2))
        r["contact"] = (
            int((hit & hit2).sum()), int((hit & ~hit2).sum()), int((~hit & hit2).sum()),
            int((~hit & ~hit2).sum()),
        )  # fmt: skip
        out.append(r)
    return out


def markdown(table: list[dict]) -> str:
    head = "| manoeuvre | " + " | ".join(
        f"{what} {t:g} s" for what in ("m", "deg", "m/s") for t in TIMES
    )
    lines = [
        head + " | contact both / MuJoCo only / 2D only / none |",
        "|---" * (2 + 3 * len(TIMES)) + "|",
    ]
    for r in table:
        cells = []
        for k, scale, d in (("position", 1, 2), ("heading", 180 / math.pi, 0), ("speed", 1, 2)):
            cells += [f"{scale * a:.{d}f} / {scale * b:.{d}f}" for a, b in r[k]]
        lines.append(
            f"| {r['name']} | " + " | ".join(cells) + " | "
            + " / ".join(map(str, r["contact"])) + " |"
        )  # fmt: skip
    return "\n".join(lines) + "\n"
