"""Minimal, dependency-free reader for the WPILib data-log format (``.wpilog``, v1.0).

The REV ``revlog-converter`` emits standard WPILOG v1 files. This module parses them
with the stdlib only (``struct``/``memoryview``) so the log pipeline stays light — no
robotpy/datalog dependency needed just to read a file we already know the layout of.

Format (little-endian throughout), per the WPILib spec:

  Header:  b"WPILOG" | u16 version | i32 extra-header-len | extra-header bytes
  Records: 1 header byte (packed length fields) | entry-id | payload-size | timestamp | payload
           The header byte packs three 2-bit lengths: entry-id (1-4 B),
           payload-size (1-4 B), timestamp (1-8 B). Each stored value is
           ``length - 1`` in its field.
  Control records use entry id 0; payload[0] is the control type:
     0 = Start    (u32 entry, str name, str type, str metadata)
     1 = Finish   (u32 entry)
     2 = SetMeta  (u32 entry, str metadata)

Typical usage::

    for rec in read_records(path):
        if rec.is_control:
            ...  # rec.start -> StartRecord | None
        else:
            entry = entries[rec.entry_id]   # you track Start records yourself
            value = decode_value(rec.data, entry.type)
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

_MAGIC = b"WPILOG"


@dataclass(frozen=True)
class StartRecord:
    """A control 'Start' record: declares an entry (channel) id, name and type."""

    entry_id: int
    name: str
    type: str
    metadata: str


@dataclass(frozen=True)
class Record:
    """One data-log record. Control records have ``entry_id == 0``."""

    entry_id: int
    timestamp_us: int
    data: bytes

    @property
    def is_control(self) -> bool:
        return self.entry_id == 0


def _read_int(buf: memoryview, off: int, size: int) -> int:
    """Little-endian unsigned int of ``size`` bytes (1-8)."""
    return int.from_bytes(buf[off : off + size], "little", signed=False)


def read_records(path: str | Path) -> Iterator[Record]:
    """Yield every :class:`Record` in a WPILOG file in file order.

    Raises ``ValueError`` on a bad magic/version so callers can skip a corrupt file.
    """
    raw = Path(path).read_bytes()
    buf = memoryview(raw)
    n = len(raw)
    if n < 12 or bytes(buf[:6]) != _MAGIC:
        raise ValueError(f"{path}: not a WPILOG file (bad magic)")
    # version u16, extra-header-len i32
    extra_len = struct.unpack_from("<i", buf, 8)[0]
    off = 12 + extra_len
    while off < n:
        header = buf[off]
        off += 1
        id_len = (header & 0x3) + 1
        size_len = ((header >> 2) & 0x3) + 1
        ts_len = ((header >> 4) & 0x7) + 1
        if off + id_len + size_len + ts_len > n:
            break  # truncated tail — stop gracefully
        entry_id = _read_int(buf, off, id_len)
        off += id_len
        payload_size = _read_int(buf, off, size_len)
        off += size_len
        ts = _read_int(buf, off, ts_len)
        off += ts_len
        if off + payload_size > n:
            break  # truncated payload
        data = bytes(buf[off : off + payload_size])
        off += payload_size
        yield Record(entry_id, ts, data)


def parse_start(data: bytes) -> StartRecord | None:
    """Parse a control-record payload as a Start record, or None if it is not one."""
    if not data or data[0] != 0:
        return None
    off = 1
    entry_id = struct.unpack_from("<I", data, off)[0]
    off += 4

    def _str(o: int) -> tuple[str, int]:
        ln = struct.unpack_from("<I", data, o)[0]
        o += 4
        return data[o : o + ln].decode("utf-8", "replace"), o + ln

    name, off = _str(off)
    typ, off = _str(off)
    meta, off = _str(off)
    return StartRecord(entry_id, name, typ, meta)


def decode_value(data: bytes, typ: str):
    """Decode a data payload for the scalar/array types these logs actually use.

    Returns a Python scalar, list, str, or bytes. Unknown types come back as raw bytes.
    """
    if typ == "double":
        return struct.unpack("<d", data)[0] if len(data) >= 8 else float("nan")
    if typ == "float":
        return struct.unpack("<f", data)[0] if len(data) >= 4 else float("nan")
    if typ == "int64":
        return struct.unpack("<q", data)[0] if len(data) >= 8 else 0
    if typ == "boolean":
        return bool(data[0]) if data else False
    if typ == "string" or typ == "json":
        return data.decode("utf-8", "replace")
    if typ == "boolean[]":
        return [bool(b) for b in data]
    if typ == "double[]":
        n = len(data) // 8
        return list(struct.unpack(f"<{n}d", data[: n * 8]))
    if typ == "int64[]":
        n = len(data) // 8
        return list(struct.unpack(f"<{n}q", data[: n * 8]))
    return data
