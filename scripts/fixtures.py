"""The fixture store: every input of a gate that is not ordinary source, by id and sha256.

    uv run python scripts/fixtures.py verify [--gate G-P0]
    uv run python scripts/fixtures.py install [CHECKOUT]
    uv run python scripts/fixtures.py regenerate ID
    uv run python scripts/fixtures.py add ID SOURCE --package NAME --path REL --what W --used-by C

Entries are in fixtures/MANIFEST.toml and fixtures/manifest.d/<package>.toml. A changed fixture is a
new id or a new fixture_version, never an overwrite.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
VERSION = 1
DEFAULT_STORE = "/Volumes/T9/pwrdrive-work/sim-restoration/fixtures/v1"
GATES = ("G-P0", "G1", "G2", "G3", "G-DS", "G4", "G5", "G7", "G8")
KEPT = ("committed", "store", "local")
NOT_HASHED = {".DS_Store"}

FIELDS = {"id", "what", "kept", "path", "sha256", "bytes", "source", "regenerate", "used_by",
          "needed_from"}  # fmt: skip
OPTIONAL = {"source_commit", "install_to", "else", "note"}
PENDING_FIELDS = {"id", "reason", "needed_from"}


class FixtureError(Exception):
    pass


def store_root() -> Path:
    return Path(os.environ.get("PWRDRIVE_FIXTURES") or DEFAULT_STORE).expanduser()


@dataclass(frozen=True)
class Entry:
    data: dict
    origin: str

    def __getattr__(self, name: str):
        try:
            return self.data[name]
        except KeyError:
            raise AttributeError(name) from None

    @property
    def path_here(self) -> Path:
        """The first of `path` and `else` that exists; `path` if none does."""
        base = {"committed": REPO, "store": store_root(), "local": Path("/")}[self.kept]
        options = [base / Path(self.path).expanduser()]
        for other in self.data.get("else", []):
            filled = other.replace("{store}", str(store_root())).replace("{repo}", str(REPO))
            options.append(Path(filled).expanduser())
        return next((p for p in options if p.exists()), options[0])


@dataclass
class Manifest:
    entries: dict[str, Entry] = field(default_factory=dict)
    pending: list[dict] = field(default_factory=list)
    required: dict[str, str] = field(default_factory=dict)

    def due(self, gate: str | None) -> list[str]:
        reach = GATES if gate is None else GATES[: GATES.index(gate) + 1]
        ids = [i for i, e in self.entries.items() if e.needed_from in reach]
        ids += [i for i, g in self.required.items() if g in reach]
        return list(dict.fromkeys(ids))


def _shape(table: dict, needed: set[str], optional: set[str], where: str) -> None:
    lacking, unknown = needed - set(table), set(table) - needed - optional
    if lacking or unknown:
        raise FixtureError(f"{where}: lacks {sorted(lacking)}, unknown {sorted(unknown)}")
    if table["needed_from"] not in GATES:
        raise FixtureError(f"{where}: needed_from must be one of {', '.join(GATES)}")


def read_manifest(repo: Path = REPO) -> Manifest:
    main = repo / "fixtures" / "MANIFEST.toml"
    manifest = Manifest()
    for path in [main, *sorted((main.parent / "manifest.d").glob("*.toml"))]:
        origin = path.relative_to(repo).as_posix()
        try:
            data = tomllib.loads(path.read_text())
        except (OSError, tomllib.TOMLDecodeError) as e:
            raise FixtureError(f"{origin}: {e}") from e
        if data.get("fixture_version") != VERSION:
            raise FixtureError(f"{origin}: fixture_version must be {VERSION}")
        for table in data.get("fixture", []):
            where = f"{origin}: {table.get('id', 'an entry without id')}"
            _shape(table, FIELDS, OPTIONAL, where)
            if table["kept"] not in KEPT:
                raise FixtureError(f"{where}: kept must be one of {', '.join(KEPT)}")
            if table["id"] in manifest.entries:
                other = manifest.entries[table["id"]].origin
                raise FixtureError(f"{where}: already in {other}")
            manifest.entries[table["id"]] = Entry(table, origin)
        for table in data.get("pending", []):
            _shape(table, PENDING_FIELDS, set(), f"{origin}: pending {table.get('id')}")
            manifest.pending.append(table)
        for gate, ids in data.get("required", {}).items():
            manifest.required |= dict.fromkeys(ids, gate)
    for table in manifest.pending:
        if table["id"] in manifest.entries:
            origin = manifest.entries[table["id"]].origin
            raise FixtureError(f"{table['id']} is pending and also an entry of {origin}")
    return manifest


def _hash_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tree_files(path: Path) -> list[Path]:
    return sorted((p for p in path.rglob("*") if p.is_file() and p.name not in NOT_HASHED),
                  key=lambda p: p.relative_to(path).as_posix())  # fmt: skip


def measure(path: Path) -> tuple[str, int]:
    """(sha256, bytes). A folder is the sha256 of its "<file sha256>  <relative path>" lines, sorted
    by path."""
    if path.is_file():
        return _hash_file(path), path.stat().st_size
    if not path.is_dir():
        raise FixtureError(f"absent: {path}")
    digest, size = hashlib.sha256(), 0
    for file in tree_files(path):
        digest.update(f"{_hash_file(file)}  {file.relative_to(path).as_posix()}\n".encode())
        size += file.stat().st_size
    return digest.hexdigest(), size


def check(entry: Entry) -> Path:
    path = entry.path_here
    if not path.exists():
        hint = "" if entry.kept == "committed" else f" (store root: {store_root()})"
        raise FixtureError(f"absent: {path}{hint}")
    sha, size = measure(path)
    if (sha, size) != (entry.sha256, entry.bytes):
        raise FixtureError(f"mismatch: {path} is {sha}, {size} bytes;"
                           f" the manifest says {entry.sha256}, {entry.bytes} bytes")  # fmt: skip
    return path


def verified_path(fixture_id: str) -> Path:
    manifest = read_manifest()
    if fixture_id in manifest.entries:
        return check(manifest.entries[fixture_id])
    for table in manifest.pending:
        if table["id"] == fixture_id:
            raise FixtureError(f"not made yet: {table['reason']}")
    raise FixtureError("no such id in fixtures/MANIFEST.toml or fixtures/manifest.d/")


def cmd_verify(args) -> int:
    manifest = read_manifest()
    due = manifest.due(args.gate)
    name = args.gate or "every gate"
    pending = {t["id"]: t for t in manifest.pending}
    for table in manifest.pending:
        print(f"pending  {table['id']}  from {table['needed_from']}: {table['reason']}")
        if args.gate and table["needed_from"] in GATES[: GATES.index(args.gate) + 1]:
            due = list(dict.fromkeys([*due, table["id"]]))
    verified = 0
    for fixture_id in due:
        try:
            if fixture_id in pending:
                if args.gate is None:
                    continue
                raise FixtureError("pending, and this gate needs it")
            if fixture_id not in manifest.entries:
                raise FixtureError("no manifest entry")
            entry = manifest.entries[fixture_id]
            path = check(entry)
        except FixtureError as e:
            print(f"FAILED   {fixture_id}  {e}")
            print(f"verified {verified} of the {len(due)} that {name} requires")
            return 1
        verified += 1
        print(f"ok       {fixture_id}  {entry.sha256[:16]}  {entry.bytes} bytes  {path}")
    wanted = len([i for i in due if args.gate or i not in pending])
    print(f"verified {verified} of the {wanted} that {name} requires")
    return 0 if verified == wanted else 1


def _copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":
        subprocess.run(["/bin/cp", "-c", "-R", "-p", str(source), str(target)], check=True)
    elif source.is_dir():
        shutil.copytree(source, target)
    else:
        shutil.copy2(source, target)


def _missing_from(source: Path, target: Path) -> list[str]:
    """Files of source that target lacks or holds with other content."""
    if source.is_file():
        same = target.is_file() and _hash_file(source) == _hash_file(target)
        return [] if same else [target.name]
    return [f.relative_to(source).as_posix() for f in tree_files(source)
            if not (g := target / f.relative_to(source)).is_file()
            or _hash_file(f) != _hash_file(g)]  # fmt: skip


def cmd_install(args) -> int:
    checkout = args.checkout.resolve()
    if not (checkout / "pyproject.toml").is_file():
        raise FixtureError(f"not a checkout: {checkout}")
    for fixture_id, entry in read_manifest().entries.items():
        if "install_to" not in entry.data:
            continue
        target = checkout / entry.install_to
        source = check(entry)
        if not target.exists():
            _copy(source, target)
            word = "placed"
        else:
            word = "already there"
        if wrong := _missing_from(source, target):
            raise FixtureError(
                f"{target} exists with other content, move it away first: {wrong[0]}"
                f" and {len(wrong) - 1} more"
            )
        print(f"{word}  {fixture_id}  {target}")
    return 0


def cmd_regenerate(args) -> int:
    manifest = read_manifest()
    if args.id not in manifest.entries:
        raise FixtureError(f"no such id: {args.id}")
    entry = manifest.entries[args.id]
    if not entry.regenerate:
        raise FixtureError(f"{args.id} cannot be regenerated: {entry.source}")
    with tempfile.TemporaryDirectory(prefix="pwrdrive-fixture-") as tmp:
        out = Path(tmp) / Path(entry.path).name
        command = entry.regenerate
        for name, value in {"out": out, "store": store_root(), "repo": REPO,
                            "python": sys.executable}.items():  # fmt: skip
            command = command.replace("{" + name + "}", str(value))
        print(command)
        done = subprocess.run(["/bin/bash", "-c", command], cwd=REPO)
        if done.returncode:
            raise FixtureError(f"the command exited {done.returncode}")
        sha, size = measure(out)
    if (sha, size) != (entry.sha256, entry.bytes):
        print(f"DIFFERS  {args.id}: made {sha}, {size} bytes;"
              f" the manifest says {entry.sha256}, {entry.bytes} bytes")  # fmt: skip
        return 1
    print(f"identical  {args.id}  {sha}  {size} bytes")
    return 0


def cmd_add(args) -> int:
    if args.id in read_manifest().entries:
        raise FixtureError(f"{args.id} exists; a changed fixture is a new id or a new version")
    source = args.source.expanduser().resolve()
    sha, size = measure(source)
    if args.kept != "local":
        target = (REPO if args.kept == "committed" else store_root()) / args.path
        if not target.exists():
            _copy(source, target)
        if measure(target) != (sha, size):
            raise FixtureError(f"{target} already holds something else")
    entry = {"id": args.id, "what": args.what, "kept": args.kept, "path": args.path,
             "sha256": sha, "bytes": size, "source": args.origin or str(args.source),
             "source_commit": args.source_commit, "regenerate": args.regenerate,
             "used_by": args.used_by, "needed_from": args.needed_from,
             "install_to": args.install_to}  # fmt: skip
    lines = [f"{k} = {json.dumps(v)}" for k, v in entry.items() if v is not None]
    fragment = REPO / "fixtures" / "manifest.d" / f"{args.package}.toml"
    fragment.parent.mkdir(parents=True, exist_ok=True)
    text = fragment.read_text() if fragment.is_file() else f"fixture_version = {VERSION}\n"
    fragment.write_text(text + "\n[[fixture]]\n" + "\n".join(lines) + "\n")
    read_manifest()
    print(f"added {args.id} to {fragment.relative_to(REPO)}: {sha}, {size} bytes")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The fixture store.")
    subs = parser.add_subparsers(dest="command", required=True)
    command = functools.partial(subs.add_parser, formatter_class=argparse.HelpFormatter)

    p = command("verify", help="hash every entry a gate needs; stop at the first that is wrong")
    p.add_argument("--gate", choices=GATES)
    p.set_defaults(run=cmd_verify)

    p = command("install", help="put assets/build, the driver and the depth weights in a checkout")
    p.add_argument("checkout", type=Path, nargs="?", default=REPO)
    p.set_defaults(run=cmd_install)

    p = command("regenerate", help="run an entry's command in a temp folder and compare")
    p.add_argument("id")
    p.set_defaults(run=cmd_regenerate)

    p = command("add", help="copy a file or folder into place and write its entry")
    p.add_argument("id")
    p.add_argument("source", type=Path)
    p.add_argument("--package", required=True, help="writes fixtures/manifest.d/PACKAGE.toml")
    p.add_argument("--path", required=True, help="where it lives, relative to the store or repo")
    p.add_argument("--kept", choices=KEPT, default="store")
    p.add_argument("--what", required=True)
    p.add_argument("--used-by", nargs="+", required=True, help="checks or tests that read it")
    p.add_argument("--needed-from", choices=GATES, default="G-P0")
    p.add_argument(
        "--regenerate", default="", help="command that writes {out}; {store} {repo} {python}"
    )
    p.add_argument("--origin", help="where it came from, in words (default: SOURCE)")
    p.add_argument("--source-commit")
    p.add_argument("--install-to")
    p.set_defaults(run=cmd_add)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except FixtureError as e:
        print(f"FAILED   {e}", file=sys.stderr)
        sys.exit(1)
