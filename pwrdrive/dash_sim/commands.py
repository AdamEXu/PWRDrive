"""`/dash/cmd` handling, as DashCommandHandler.java does it."""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Callable, Sequence

from .contract import AUTO_SELECT, NO_NONCE, REMEMBERED_NONCES, Ack, Drive

_LONG = re.compile(r"[+-]?[0-9]+")


def _parse(text: str) -> int:
    """Long.parseLong: no spaces or underscores, and it must fit 64 bits."""
    if not _LONG.fullmatch(text):
        return NO_NONCE
    value = int(text)
    return value if -(2**63) <= value < 2**63 else NO_NONCE


class CommandHandler:
    def __init__(self, boot_id: int):
        self.boot_id = boot_id
        self.applied: deque[int] = deque(maxlen=REMEMBERED_NONCES)

    def handle(
        self,
        cmd: Sequence[str],
        drive: Drive | None,
        auto_options: Sequence[str],
        select_auto: Callable[[str], None],
    ) -> list[int]:
        """[nonce, result] for one command; `select_auto` runs only when it is applied."""
        nonce = _parse(cmd[1]) if len(cmd) > 1 else NO_NONCE
        if len(cmd) < 3 or nonce == NO_NONCE:
            return [nonce, Ack.BAD_ARGUMENTS]
        if _parse(cmd[0]) != self.boot_id:
            return [nonce, Ack.WRONG_BOOT_ID]
        if nonce in self.applied:
            return [nonce, Ack.NOT_ALLOWED]
        if cmd[2] != AUTO_SELECT:
            return [nonce, Ack.UNKNOWN_COMMAND]
        if len(cmd) != 4 or not (cmd[3] == "" or cmd[3] in auto_options):
            return [nonce, Ack.BAD_ARGUMENTS]
        if drive != Drive.PARKED:
            return [nonce, Ack.NOT_ALLOWED]
        select_auto(cmd[3])
        self.applied.append(nonce)
        return [nonce, Ack.APPLIED]
