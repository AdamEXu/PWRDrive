"""A field file seen from above: what stands in a robot's way. Read without MuJoCo."""

from __future__ import annotations

LOW, HIGH = 0.05, 0.45  # m, a robot drives over what ends below and under what begins above
WHOLE = ("hubs", "towers", "outposts")

Block = tuple[str, float, float, float, float]  # name, middle, half sizes


def trench_legs(t: dict) -> list[tuple[str, float, float, float, float]]:
    """The leg columns of one trench arm as (name, cx, cy, half_x, half_y).

    The CAD arm is ASYMMETRIC: one end is carried by the guardrail and has no leg to the
    carpet at all, so the legs fill the arm on either side of the measured opening rather
    than as a symmetric pair. Building them symmetrically put a full-height collider
    across carpet the mesh shows as open — Adam's invisible wall in the trench. Shared so
    the 3D geoms and the 2D collider mirrors cannot drift apart.
    """
    cx, cy = t["center"]
    hx = float(t["depth_x"]) / 2.0
    half_clear = float(t["clear_span"]) / 2.0
    arm_lo = float(t.get("arm_lo", cy - float(t["span_y"]) / 2.0))
    arm_hi = float(t.get("arm_hi", cy + float(t["span_y"]) / 2.0))
    out = []
    for tag, lo, hi in (
        ("leg_lo", arm_lo, float(cy) - half_clear),
        ("leg_hi", float(cy) + half_clear, arm_hi),
    ):
        if hi - lo < 0.02:
            continue
        out.append((f"{t['name']}_{tag}", float(cx), (lo + hi) / 2.0, hx, (hi - lo) / 2.0))
    return out


def solids(raw: dict) -> list[dict]:
    return raw.get("solids", {}).get("boxes", [])


def blocks(raw: dict) -> list[Block]:
    """Hubs, towers, outposts and trench bases. A tower is its uprights if the file has them, and
    an outpost then is part of the wall."""
    keys = ("hubs",) if solids(raw) else WHOLE
    out = [
        (e["name"], *map(float, (*e["center"], *e["half"][:2])))
        for key in keys for e in raw.get(key, [])
    ]  # fmt: skip
    for b in solids(raw):
        (x, y, z), (hx, hy, hz) = b["at"], b["half"]
        if b["name"].startswith("tower_") and z + hz > LOW and z - hz < HIGH:
            out.append((b["name"], x, y, hx, hy))
    for t in raw.get("trenches", []):
        out += trench_legs(t)
    return out


def tops(raw: dict) -> dict[str, float]:
    """The height given for each of `blocks`: half of it for what the file lists whole."""
    out = {e["name"]: float(e["half"][2]) for k in WHOLE for e in raw.get(k, [])}
    out |= {b["name"]: b["at"][2] + b["half"][2] for b in solids(raw) if b["name"] not in out}
    for t in raw.get("trenches", []):
        out |= {leg[0]: float(t["structure_height"]) for leg in trench_legs(t)}
    return out


def inner_faces(raw: dict) -> tuple[float, float, float, float]:
    """x0, y0, x1, y1 of the floor between the walls."""
    length, width = raw["field"]["length"], raw["field"]["width"]
    x, y = [0.0, length], [0.0, width]
    for w in raw.get("walls", []):
        (cx, cy), (hx, hy) = w["center"], w["half"]
        if hx > hy:
            y[cy > width / 2] = cy - hy if cy > width / 2 else cy + hy
        else:
            x[cx > length / 2] = cx - hx if cx > length / 2 else cx + hx
    return x[0], y[0], x[1], y[1]
