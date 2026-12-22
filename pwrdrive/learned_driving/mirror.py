"""A laptop copy of everything a training run needs to resume, each file checked by SHA-256.

`write` stores each file as blobs/SHA256.npz, whatever its source is called, so a file recovered
from here keeps its place when it is saved again. It then replaces `manifest.json`, so a save cut
short leaves the previous manifest and the files it names intact. `read` checks every file the
manifest names before handing any of them out. Every file is written by `put`. A save holds the
run's lock alone, from its first file to the last old one it deletes; readers share it. A save only
ever replaces a state it was trained on from: every checkpoint carries its run's id and the
sessions that led to it.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

import numpy as np

MANIFEST = "manifest.json"
STORE = "blobs"
LOCK = "lock"
# Exit codes of a trainer that refused to go on; scripts/learned_driving/lib.sh does not retry them.
STALE_EXIT = 3
UNVERIFIED_EXIT = 4
CONFLICT_EXIT = 5
RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
SHA256 = re.compile(r"[0-9a-f]{64}")
# The state's meta names the hashes of FROZEN, which never change in a run, under "frozen".
# Besides ROLES, the snapshot the state drives beside is kept as "mate" once the run has one, and
# the meta names its file and hash under "mate".
FROZEN = ("driver", "defender0", "defender1")
ROLES = ("state", *FROZEN)


class MirrorError(Exception):
    pass


class ConflictError(MirrorError):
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
    except (OSError, ValueError):
        return False


def need(met: bool, message: str) -> None:
    if not met:
        raise MirrorError(message)


def read_meta(state: Path) -> dict:
    """A checkpoint's meta. One saved before runs had ids is taken for the start of a run named by
    its own hash."""
    try:
        with np.load(state) as f:
            meta = json.loads(str(f["meta"]))
    except (OSError, EOFError, ValueError, KeyError, BadZipFile) as e:
        raise MirrorError(f"{state} is not a trainer's checkpoint: {e}") from e
    if isinstance(meta, dict) and "run_id" not in meta:
        meta |= {"run_id": sha256(state), "sessions": []}
    check_meta(meta, str(state))
    return meta


def check_whole(archive: Path) -> None:
    """Check every member of an .npz against its CRC. For a file whose hash nobody recorded."""
    try:
        with ZipFile(archive) as f:
            bad = f.testzip()
    except Exception as e:  # a damaged header can raise almost anything
        raise MirrorError(f"{archive} cannot be read: {e}") from e
    need(bad is None, f"{archive} is damaged at {bad}")


def progress(at: dict) -> tuple[int, int]:
    return at["iteration"], at["steps"]


def session(meta: dict) -> dict:
    """A new stretch of training from this state on; a state lists those that led to it."""
    return {"id": uuid4().hex, "iteration": meta["iteration"], "steps": meta["steps"]}


def continues(later: dict, earlier: dict) -> bool:
    """Whether the state with meta `later` is `earlier` or was trained on from it."""
    n = len(earlier["sessions"])
    if later["run_id"] != earlier["run_id"] or later["sessions"][:n] != earlier["sessions"]:
        return False
    left = later["sessions"][n] if len(later["sessions"]) > n else later
    return progress(earlier) <= progress(left)


def check_replaces(meta: dict, old: dict, where: Path) -> None:
    if not continues(meta, old):
        raise ConflictError(
            f"{where} (run {old['run_id']}, iteration {old['iteration']}) is not what this state "
            f"(run {meta['run_id']}, iteration {meta['iteration']}) was trained on from"
        )


def check_progress(at: object, where: str) -> None:
    need(isinstance(at, dict), f"{where} is not an object")
    for k in ("iteration", "steps"):
        need(type(at.get(k)) is int and at[k] >= 0, f"{where}: {k} is {at.get(k)!r}")


def check_meta(meta: object, where: str) -> None:
    check_progress(meta, f"{where}: its meta")
    need(isinstance(meta.get("run_id"), str), f"{where}: it has no run id")
    sessions = meta.get("sessions")
    need(isinstance(sessions, list), f"{where}: it lists no sessions")
    for at in sessions:
        check_progress(at, f"{where}: a session")
        need(isinstance(at.get("id"), str), f"{where}: a session has no id")
    order = [progress(at) for at in (*sessions, meta)]
    need(order == sorted(order), f"{where}: its sessions are out of order")
    seconds = meta.get("seconds")
    need(type(seconds) in (int, float) and math.isfinite(seconds) and seconds >= 0,
         f"{where}: seconds is {seconds!r}")  # fmt: skip
    pool = meta.get("pool")
    names = pool.get("driver") if isinstance(pool, dict) else None
    need(isinstance(names, list), f"{where}: it lists no snapshots")
    need(all(isinstance(n, str) and RUN_NAME.fullmatch(n) for n in names),
         f"{where}: a snapshot's name is not a file name")  # fmt: skip
    frozen = meta.get("frozen")
    if frozen is not None:
        need(isinstance(frozen, dict) and frozen.keys() == {*FROZEN},
             f"{where}: it does not name the driver and defenders it needs")  # fmt: skip
    if "mate" in meta:
        mate = meta["mate"]
        need(isinstance(mate, dict) and mate.keys() == {"file", "sha256"},
             f"{where}: its mate is {mate!r}")  # fmt: skip
        need([mate["file"]] == names[-1:], f"{where}: its mate is not its last snapshot")
        need(isinstance(mate["sha256"], str) and SHA256.fullmatch(mate["sha256"]) is not None,
             f"{where}: its mate has no SHA-256")  # fmt: skip


def check_manifest(manifest: object, run: str) -> None:
    need(isinstance(manifest, dict), "the manifest is not an object")
    need(manifest.get("run") == run, f"the manifest is of run {manifest.get('run')!r}, not {run!r}")
    meta, files = manifest.get("meta"), manifest.get("files")
    check_meta(meta, "the manifest")
    need(isinstance(files, dict), "the manifest lists no files")
    snapshots = meta["pool"]["driver"]
    roles = {*ROLES, "mate"} if snapshots else {*ROLES}
    need(files.keys() == roles,
         f"the manifest lists {sorted(files)}, a resume needs {sorted(roles)}")  # fmt: skip
    for name, e in files.items():
        need(isinstance(e, dict), f"the manifest's {name} is not an object")
        digest, source = e.get("sha256"), e.get("source")
        need(isinstance(digest, str) and SHA256.fullmatch(digest) is not None,
             f"the manifest's {name} has no SHA-256")  # fmt: skip
        need(e.get("file") == f"{STORE}/{digest}.npz", f"the manifest's {name} is misfiled")
        need(isinstance(source, str) and source != "", f"the manifest's {name} has no source")
    need(meta.get("frozen") == {k: files[k]["sha256"] for k in FROZEN},
         "the manifest's driver or defenders are not the state's")  # fmt: skip
    if snapshots:
        mate = Path(files["mate"]["source"]).name
        need(mate == snapshots[-1], f"the mate is {mate}, the state drives beside {snapshots[-1]}")
        named = meta.get("mate")
        need(named is None or named["sha256"] == files["mate"]["sha256"],
             "the manifest's mate is not the state's")  # fmt: skip


@contextmanager
def locked(folder: Path, shared: bool = False) -> Iterator[None]:
    """Hold a run's laptop copy, waiting for it if need be. Not reentrant, even in one process."""
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / LOCK, "a") as f:
        fcntl.flock(f, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        yield


def put(path: Path, data: bytes, scratch: Path | None = None) -> str:
    """Replace `path` by `data`, whole and on the disk or not at all, by way of a file in `scratch`
    on the same volume. Returns its SHA-256."""
    digest = hashlib.sha256(data).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = (scratch or path.parent) / f"{uuid4().hex}.tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if not matches(tmp, digest):
            raise OSError(f"{path}: what was written does not read back")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    folder = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(folder)
    finally:
        os.close(folder)
    return digest


def copy(source: Path, to: Path) -> str:
    return put(to, source.read_bytes())


def keep(store: Path, source: Path) -> str:
    data = source.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if not matches(kept := store / f"{digest}.npz", digest):
        put(kept, data)
    return digest


def find(folder: Path, role: str, sources: list[Path], digest: str) -> Path:
    """The first of `sources` that has this hash, else the laptop copy of it."""
    for source in sources:
        if matches(source, digest):
            return source
    kept = folder / STORE / f"{digest}.npz"
    need(matches(kept, digest),
         f"no {role} with sha256 {digest} at {', '.join(map(str, [*sources, kept]))}")  # fmt: skip
    print(f"{sources[0]} is gone or changed; using its laptop copy {kept}", flush=True)
    return kept


def restore(kept: Path, digest: str, to: Path) -> None:
    try:
        data = kept.read_bytes()
    except OSError as e:
        raise MirrorError(f"{kept} cannot be read: {e}") from e
    need(hashlib.sha256(data).hexdigest() == digest, f"{kept} is damaged")
    put(to, data)


def check_save(folder: Path, meta: dict) -> None:
    """Refuse a state that did not come from the one the laptop copy holds."""
    if (folder / MANIFEST).exists():
        check_replaces(meta, read_manifest(folder)["meta"], folder / MANIFEST)


def write(folder: Path, files: dict[str, Path]) -> dict:
    with locked(folder):
        return publish(folder, files)


def publish(folder: Path, files: dict[str, Path]) -> dict:
    """`write` for a caller that holds the lock."""
    need("state" in files, "a save needs its state")
    store = folder / STORE
    store.mkdir(exist_ok=True)
    meta = read_meta(files["state"])
    check_save(folder, meta)
    entries = {}
    for name, source in files.items():
        if name in FROZEN and (frozen := meta.get("frozen")):
            source = find(folder, name, [source], frozen[name])
        digest = keep(store, source)
        entries[name] = {
            "file": f"{STORE}/{digest}.npz", "sha256": digest,
            "source": str(source.absolute()),
        }  # fmt: skip
    manifest = {
        "saved": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "run": folder.name,
        "meta": meta, "files": entries,
    }  # fmt: skip
    check_manifest(manifest, folder.name)
    text = json.dumps(manifest, indent=1) + "\n"
    put(folder / MANIFEST, text.encode(), scratch=store)
    named = {Path(e["file"]).name for e in entries.values()}
    for old in store.iterdir():
        if old.name not in named:
            old.unlink()
    return manifest


def read(folder: Path) -> tuple[dict, dict[str, Path]]:
    with locked(folder, shared=True):
        return check(folder)


def read_manifest(folder: Path) -> dict:
    path = folder / MANIFEST
    try:
        manifest = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise MirrorError(f"{path} cannot be read: {e}") from e
    check_manifest(manifest, folder.name)
    return manifest


def check(folder: Path) -> tuple[dict, dict[str, Path]]:
    """The manifest and, per name, the checked copy, for a caller that holds the lock;
    MirrorError if they do not hold together."""
    manifest = read_manifest(folder)
    out = {}
    for name, e in manifest["files"].items():
        out[name] = folder / e["file"]
        need(matches(out[name], e["sha256"]),
             f"{out[name]} ({name}) is missing or damaged")  # fmt: skip
    need(read_meta(out["state"]) == manifest["meta"], "the manifest describes another state")
    return manifest, out
