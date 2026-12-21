"""`/dash/cmd` handling, as DashCommandHandler.java does it (2026Rebuilt 9d89563).

Every nonce that comes with this boot's boot_id is used up, whatever the answer: nonces from
different dashboards need not increase, and a client republishing its last value on reconnect
must not apply it twice. A malformed value is answered but uses nothing up."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from .contract import AUTO_SELECT, NO_NONCE, Ack, Drive

_LONG = re.compile(r"[+-]?[0-9]+")
_MAX_NONCE = 2**31 - 1


def _parse(text: str) -> int | None:
    """Long.parseLong: no spaces or underscores, and it must fit 64 bits."""
    if not _LONG.fullmatch(text):
        return None
    value = int(text)
    return value if -(2**63) <= value < 2**63 else None


def _parse_nonce(text: str) -> int:
    nonce = _parse(text)
    return nonce if nonce is not None and 1 <= nonce <= _MAX_NONCE else NO_NONCE


class CommandHandler:
    def __init__(self, boot_id: int):
        self.boot_id = boot_id
        self.seen: set[int] = set()

    def handle(
        self,
        cmd: Sequence[str],
        drive: Drive | None,
        auto_options: Sequence[str],
        select_auto: Callable[[str], None],
    ) -> list[int]:
        """[nonce, result] for one command; `select_auto` runs only when it is applied."""
        nonce = _parse_nonce(cmd[1]) if len(cmd) > 1 else NO_NONCE
        boot_id = _parse(cmd[0]) if cmd else None
        if len(cmd) < 3 or nonce == NO_NONCE or boot_id is None:
            return [nonce, Ack.MALFORMED]
        if boot_id != self.boot_id:
            return [nonce, Ack.WRONG_BOOT_ID]
        if nonce in self.seen:
            return [nonce, Ack.NOT_ALLOWED]
        self.seen.add(nonce)
        if cmd[2] != AUTO_SELECT:
            return [nonce, Ack.UNKNOWN_COMMAND]
        if len(cmd) != 4 or not (cmd[3] == "" or cmd[3] in auto_options):
            return [nonce, Ack.BAD_ARGUMENTS]
        if drive != Drive.PARKED:
            return [nonce, Ack.NOT_ALLOWED]
        select_auto(cmd[3])
        return [nonce, Ack.APPLIED]
