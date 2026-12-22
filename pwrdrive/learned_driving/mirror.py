"""A laptop copy of everything a training run needs to resume, each file checked by SHA-256.

`write` stores each file as blobs/SHA256.npz, whatever its source is called, so a file recovered
from here keeps its place when it is saved again. It then replaces `manifest.json`, so a save cut
short leaves the previous manifest and the files it names intact. `read` checks every file the
manifest names before handing any of them out. A save holds the run's lock alone, from its first
file to the last old one it deletes; readers share it.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

MANIFEST = "manifest.json"
STORE = "blobs"
LOCK = "lock"
# Exit codes of a trainer that refused to start; scripts/learned_driving/lib.sh does not retry them.
STALE_EXIT = 3
UNVERIFIED_EXIT = 4
RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class MirrorError(Exception):
    pass


def refuse(code: int, message: str) -> None:
    print(message, file=sys.stderr, flush=True)
    raise SystemExit(code)


def run_name(name: str) -> str:
    """An argparse type: the name of one folder, never a path."""
    if not RUN_NAME.fullmatch(name):
        raise ValueError(f"run name {name!r} is not a simple folder name")
    return name


def run_folder(root: Path, name: str) -> Path:
    folder = root / run_name(name)
    if folder.resolve().parent != root.resolve():
        raise ValueError(f"{folder} leads outside {root}")
    return folder


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def matches(path: Path, digest: str) -> bool:
    try:
        return sha256(path) == digest
    except OSError:
        return False


@contextmanager
def locked(folder: Path, shared: bool = False) -> Iterator[None]:
    """Hold a run's laptop copy, waiting for it if need be. Not reentrant, even in one process."""
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / LOCK, "a") as f:
        fcntl.flock(f, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        yield


def replace(path: Path, tmp: Path, fill: Callable[[Path], object]) -> None:
    try:
        fill(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def keep(store: Path, source: Path) -> str:
    digest = sha256(source)
    kept = store / f"{digest}.npz"

    def copy(tmp: Path) -> None:
        shutil.copyfile(source, tmp)
        if not matches(tmp, digest):
            raise MirrorError(f"{source} changed while it was copied")

    if not matches(kept, digest):
        replace(kept, store / f"{uuid4().hex}.tmp", copy)
    return digest


def write(folder: Path, files: dict[str, Path], **info) -> dict:
    with locked(folder):
        return publish(folder, files, **info)


def publish(folder: Path, files: dict[str, Path], **info) -> dict:
    """`write` for a caller that holds the lock."""
    store = folder / STORE
    store.mkdir(exist_ok=True)
    entries = {}
    for name, source in files.items():
        digest = keep(store, Path(source))
        entries[name] = {
            "file": f"{STORE}/{digest}.npz", "sha256": digest,
            "source": str(Path(source).absolute()),
        }  # fmt: skip
    manifest = {"saved": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **info, "files": entries}
    text = json.dumps(manifest, indent=1) + "\n"
    replace(folder / MANIFEST, store / f"{uuid4().hex}.tmp", lambda tmp: tmp.write_text(text))
    named = {Path(e["file"]).name for e in entries.values()}
    for old in store.iterdir():
        if old.name not in named:
            old.unlink()
    return manifest


def read(folder: Path) -> tuple[dict, dict[str, Path]]:
    with locked(folder, shared=True):
        return check(folder)


def check(folder: Path) -> tuple[dict, dict[str, Path]]:
    """The manifest and, per name, the checked copy, for a caller that holds the lock;
    MirrorError if any copy is missing or does not match its hash."""
    path = folder / MANIFEST
    if not path.exists():
        raise MirrorError(f"{path} does not exist")
    manifest = json.loads(path.read_text())
    out = {}
    for name, e in manifest["files"].items():
        kept = folder / e["file"]
        if not kept.exists():
            raise MirrorError(f"{kept} ({name}) is missing")
        if (got := sha256(kept)) != e["sha256"]:
            raise MirrorError(f"{kept} ({name}) has sha256 {got}, the manifest says {e['sha256']}")
        out[name] = kept
    return manifest, out
