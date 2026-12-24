"""When our hub pays, from what a robot is told: the match clock and the field's game data, which
names the alliance whose hub is off in SHIFT 1 (game manual section 6.4.1, tables 6-2 and 6-3)."""

from __future__ import annotations

from dataclasses import dataclass

FIRST, SHIFT, SHIFTS = 30.0, 25.0, 4  # s: SHIFT 1 starts, how long each lasts, how many
END = 160.0
GRACE = 3.0  # s after the hub goes off in which FUEL still counts (section 6.5)
RED, BLUE = 0, 1


@dataclass(frozen=True, slots=True)
class Hub:
    on: bool
    left: float  # s until that changes, or until the match ends


def _off(match, side: int) -> list[tuple[float, float]]:
    """The spans in which our hub is off, as far as anyone has said."""
    now, data = float(match.elapsed), int(match.game_data)
    if data in (RED, BLUE):
        first = 0 if data == side else 1
    elif FIRST <= now < FIRST + SHIFTS * SHIFT:
        shift = int((now - FIRST) // SHIFT)
        first = (shift if not match.hub_active[side] else shift + 1) % 2
    else:
        return []
    return [(FIRST + k * SHIFT, FIRST + (k + 1) * SHIFT) for k in range(first, SHIFTS, 2)]


def hub(match, side: int) -> Hub:
    now = float(match.elapsed)
    for a, b in _off(match, side):
        if now < a:
            return Hub(True, a - now)
        if now < b:
            return Hub(False, b - now)
    if int(match.game_data) not in (RED, BLUE) and now < FIRST:
        return Hub(True, FIRST - now)
    return Hub(True, max(END - now, 0.0))


def pays(match, side: int, after: float) -> bool:
    """Whether a ball that drops into our hub `after` s from now scores."""
    at = float(match.elapsed) + after
    return at < END + GRACE and not any(a + GRACE < at < b for a, b in _off(match, side))
