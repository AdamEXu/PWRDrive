"""What the robots of a recording, a policy, a run or a match were told, so that no two are mixed.

A stamp names the fuel ("map", "list" or "truth"), the errors and the settings of the sensors.
`tag` is its short form, for rows. What has none is from before there were stamps, when the fuel
was a list of balls."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pwrdrive.learned_driving import mirror

FILE = "stamp.json"
# In the rows of matches: a new word whenever what both arms are told, or how v4 plays, changes and
# the stamp does not.
START = "nominal 7"
FORWARD = "forward_camera"  # only in a stamp with that camera


def make(**settings) -> dict:
    return json.loads(json.dumps(settings))


def without_forward(stamp: dict) -> dict:
    """The stamp of the same robot without the hypothetical camera, which no policy was trained
    with."""
    return {k: v for k, v in stamp.items() if k != FORWARD}


def tag(stamp: dict) -> str:
    digest = hashlib.sha256(json.dumps(stamp, sort_keys=True).encode()).hexdigest()[:12]
    return f"{stamp['fuel']}/{stamp['sensing']}/{stamp['field']}/{digest}"


def _differences(a: dict, b: dict, at: str = "") -> list[str]:
    out = []
    for k in sorted({*a, *b}):
        x, y = a.get(k), b.get(k)
        if isinstance(x, dict) and isinstance(y, dict):
            out += _differences(x, y, f"{at}{k}.")
        elif x != y:
            out.append(f"{at}{k}: {x} there, {y} here")
    return out


def check(found: dict | None, want: dict, what) -> None:
    """Ends the program unless `found`, the stamp of `what`, is the one wanted."""
    if found is None:
        mirror.refuse(mirror.UNVERIFIED_EXIT, f"{what} has no stamp: it may be from the ball list")
    if found != want:
        why = "\n  ".join(_differences(found, want))
        mirror.refuse(mirror.UNVERIFIED_EXIT, f"{what} was made with other sensors:\n  {why}")


def read(folder: Path) -> dict | None:
    path = Path(folder) / FILE
    return json.loads(path.read_text()) if path.exists() else None


def claim(folder: Path, stamp: dict, *kinds: str) -> None:
    """Stamps a folder. One that holds files of `kinds` already has to have the same stamp."""
    folder = Path(folder)
    if read(folder) is not None or any(p for k in kinds for p in folder.glob(k)):
        check(read(folder), stamp, folder)
    folder.mkdir(parents=True, exist_ok=True)
    mirror.put(folder / FILE, json.dumps(stamp, indent=1).encode())


def check_start(rows: list[dict], what) -> None:
    """Ends the program unless all `rows` of matches began as those played now do."""
    others = sorted({str(r.get("start")) for r in rows} - {START})
    if others:
        why = f"{what} has rows that started from {others}, not {START!r}: None is the true fuel"
        mirror.refuse(mirror.UNVERIFIED_EXIT, why)


def check_rows(rows: list[dict], want: str | None, setup: str | None, what) -> None:
    """The same for rows of matches; without `want` they only have to agree among themselves."""
    tags = {r.get("sensors") for r in rows}
    if None in tags:
        mirror.refuse(mirror.UNVERIFIED_EXIT, f"{what} has rows without a stamp: they may be from "
                      "the ball list")  # fmt: skip
    setups = {r.get("setup") for r in rows}
    if len({r.get("start") for r in rows}) > 1:
        mirror.refuse(mirror.UNVERIFIED_EXIT, f"{what} has rows that started differently")
    if len(tags) > 1 or len(setups) > 1:
        mirror.refuse(mirror.UNVERIFIED_EXIT, f"{what} mixes {sorted(tags)} {setups}")
    if rows and want is not None:
        if tags != {want}:
            mirror.refuse(mirror.UNVERIFIED_EXIT, f"{what}: {tags.pop()}, not {want}")
        check_start(rows, what)
    if rows and setup is not None and setups != {setup}:
        mirror.refuse(mirror.UNVERIFIED_EXIT, f"{what}: setup {setups.pop()}, not {setup}")
