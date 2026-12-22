"""A laptop copy of everything a training run needs to resume, each file checked by SHA-256.

`write` stores each file as blobs/SHA256.npz, whatever its source is called, so a file recovered
from here keeps its place when it is saved again. It then replaces `manifest.json`, so a save cut
short leaves the previous manifest and the files it names intact. `read` checks every file the
manifest names before handing any of them out.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

MANIFEST = "manifest.json"
STORE = "blobs"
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


def write(folder: Path, files: dict[str, Path], **info) -> dict:
    store = folder / STORE
    store.mkdir(parents=True, exist_ok=True)
    entries = {}
    for name, source in files.items():
        source = Path(source)
        digest = sha256(source)
        kept = store / f"{digest}.npz"
        if not matches(kept, digest):
            tmp = kept.with_name(kept.name + ".tmp")
            shutil.copyfile(source, tmp)
            if sha256(tmp) != digest:
                tmp.unlink()
                raise MirrorError(f"{source} changed while it was copied")
            os.replace(tmp, kept)
        entries[name] = {
            "file": f"{STORE}/{kept.name}", "sha256": digest, "source": str(source.absolute()),
        }  # fmt: skip
    manifest = {"saved": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **info, "files": entries}
    tmp = folder / (MANIFEST + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=1) + "\n")
    os.replace(tmp, folder / MANIFEST)
    named = {Path(e["file"]).name for e in entries.values()}
    for old in store.iterdir():
        if old.name not in named:
            old.unlink()
    return manifest


def read(folder: Path) -> tuple[dict, dict[str, Path]]:
    """The manifest and, per name, the checked copy; MirrorError if any copy is missing or does
    not match its hash."""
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
