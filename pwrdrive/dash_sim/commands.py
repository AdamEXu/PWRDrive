"""`/dash/cmd` handling: the checks every command goes through, in the order of section 11.2
robot rule 7, up to and including its arguments. What is allowed in which state, and anything
command-specific, is for whoever applies the command.

Every nonce that comes with this boot's boot_id is used up, whatever the answer: nonces from
different dashboards need not increase, and a client republishing its last value on reconnect
must not apply it twice. A malformed value is answered but uses nothing up."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from . import contract as c
from .contract import AUTO_SELECT, NO_NONCE, Ack, Drive

_DECIMAL = re.compile(r"-?[0-9]+")
_MAX_NONCE = 2**31 - 1


def parse_decimal(text: str) -> int | None:
    """An ASCII decimal integer that fits 64 bits, as section 11.2 robot rule 2 defines it."""
    if not _DECIMAL.fullmatch(text):
        return None
    value = int(text)
    return value if -(2**63) <= value < 2**63 else None


def _parse_nonce(text: str) -> int:
    nonce = parse_decimal(text)
    return nonce if nonce is not None and 1 <= nonce <= _MAX_NONCE else NO_NONCE


@dataclass(frozen=True, slots=True)
class Command:
    nonce: int
    name: str
    args: tuple  # parsed: auto name, or ints in wire units
    sent: int = 0  # NT server time, us


@dataclass(frozen=True, slots=True)
class Field:
    length_cm: int
    width_cm: int

    def holds(self, x_cm: int, y_cm: int) -> bool:
        return 0 <= x_cm <= self.length_cm and 0 <= y_cm <= self.width_cm


class CommandHandler:
    def __init__(self, boot_id: int, fsd_cmd: bool = False, field: Field | None = None):
        self.boot_id = boot_id
        self.fsd_cmd = fsd_cmd
        self.field = field
        self.seen: set[int] = set()

    def check(
        self, cmd: Sequence[str], auto_options: Sequence[str], sent: int = 0
    ) -> Command | list[int]:
        """The command with its arguments parsed, or the [nonce, result] that answers it. `sent`:
        the value's NT timestamp."""
        nonce = _parse_nonce(cmd[1]) if len(cmd) > 1 else NO_NONCE
        boot_id = parse_decimal(cmd[0]) if cmd else None
        if len(cmd) < 3 or nonce == NO_NONCE or boot_id is None:
            return [nonce, Ack.MALFORMED]
        if boot_id != self.boot_id:
            return [nonce, Ack.WRONG_BOOT_ID]
        if nonce in self.seen:
            return [nonce, Ack.NOT_ALLOWED]
        self.seen.add(nonce)
        name, args = cmd[2], list(cmd[3:])
        known = name == AUTO_SELECT or (self.fsd_cmd and name in c.FSD_COMMANDS)
        if not known:
            return [nonce, Ack.UNKNOWN_COMMAND]
        parsed = self._arguments(name, args, auto_options)
        if parsed is None:
            return [nonce, Ack.BAD_ARGUMENTS]
        return Command(nonce, name, parsed, sent)

    def _arguments(self, name: str, args: list[str], auto_options: Sequence[str]) -> tuple | None:
        if name == AUTO_SELECT:
            ok = len(args) == 1 and (args[0] == "" or args[0] in auto_options)
            return tuple(args) if ok else None
        values = [parse_decimal(a) for a in args]
        if any(v is None for v in values):
            return None
        if name in (c.FSD_CLEAR, c.FSD_ENGAGE, c.FSD_CANCEL):
            return () if not values else None
        if name == c.FSD_STANCE:
            return tuple(values) if len(values) == 1 and -100 <= values[0] <= 100 else None
        if len(values) not in (2, 3):
            return None
        x, y = values[:2]
        if not (-c.I16_MAX <= x <= c.I16_MAX and -c.I16_MAX <= y <= c.I16_MAX):
            return None
        if self.field is not None and not self.field.holds(x, y):
            return None
        if len(values) == 3 and not -3142 <= values[2] <= 3142:
            return None
        return tuple(values)

    def handle(
        self,
        cmd: Sequence[str],
        drive: Drive | None,
        auto_options: Sequence[str],
        select_auto: Callable[[str], None],
    ) -> list[int]:
        """[nonce, result] for an `auto.select`; `select_auto` runs only when it is applied."""
        checked = self.check(cmd, auto_options)
        if not isinstance(checked, Command):
            return checked
        if checked.name != AUTO_SELECT:
            return [checked.nonce, Ack.UNKNOWN_COMMAND]
        if drive != Drive.PARKED:
            return [checked.nonce, Ack.NOT_ALLOWED]
        select_auto(checked.args[0])
        return [checked.nonce, Ack.APPLIED]
