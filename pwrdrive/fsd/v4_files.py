"""Who drives when `--fsd` is on, and the two files of the learned strategist v4, which are not
published. Imports no numpy: its BLAS reads the number of threads when it is loaded."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

FILES = {
    "policy.npz": "805c560b7534a981d97f4e2f8b7ca53c1fb57c19d13af73730f3eee7a619c942",
    "driver.npz": "52540db9890f45d0003cdfc271ff1ab8d57efc643cd837cac5ed0d589978dda6",
}
V4_FILES = Path.home() / ".local/share/pwrdrive/strategist/v4"
V4, V4_0, V4_1, HAND_WRITTEN = "v4", "v4.0", "v4.1", "handwritten"
# The share of a cell of the ball map that one image replaces. The versions differ in nothing else.
GAINS = {V4_0: 0.5, V4_1: 0.25}


class Unusable(Exception):
    pass


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(folder: Path) -> tuple[Path, Path]:
    for name, digest in FILES.items():
        path = folder / name
        try:
            found = sha(path)
        except FileNotFoundError:
            raise Unusable(f"{path} is missing (v4's files are not published)") from None
        except OSError as exc:
            raise Unusable(f"{path} cannot be read ({exc.strerror})") from None
        if found != digest:
            raise Unusable(f"{path} is not the tested file (sha256 {found[:8]}, not {digest[:8]})")
    return folder / "policy.npz", folder / "driver.npz"


def trained_with(here: dict, policy: Path) -> dict:
    """The stamp that `policy` must have where robots are told `here`: the same one, except that
    v4's policy, which was trained as v4.0, may play as v4.1."""
    sensors = here["sensors"]
    if sensors["gain"] != GAINS[V4_1] or sha(policy) != FILES["policy.npz"]:
        return here
    return here | {"sensors": sensors | {"gain": GAINS[V4_0]}}


def usable(folder: Path | None) -> bool:
    try:
        return folder is not None and bool(checked(folder))
    except Unusable:
        return False


def add_options(parser) -> None:
    parser.add_argument(
        "--strategist",
        choices=(V4, V4_0, HAND_WRITTEN),
        help="with --fsd, who drives when self-driving is on: v4, the learned strategist (the "
        "default, version 4.1), v4.0, the same with its first, faster ball map, to compare, or "
        "the hand-written planner, which also drives where v4 cannot",
    )
    parser.add_argument(
        "--strategist-files",
        type=Path,
        metavar="DIR",
        help="the folder with v4's policy.npz and driver.npz, which are not published "
        "(default: ~/.local/share/pwrdrive/strategist/v4)",
    )


def folder_of(args: argparse.Namespace) -> Path | None:
    """Where v4's files should be, None if the hand-written planner was asked for."""
    return None if args.strategist == HAND_WRITTEN else args.strategist_files or V4_FILES


def version_of(args: argparse.Namespace) -> str:
    return V4_0 if args.strategist == V4_0 else V4_1


def v4_drives(argv: list[str]) -> bool:
    """Whether a command line asks for v4 and its files are here."""
    parser = argparse.ArgumentParser(add_help=False, exit_on_error=False)
    parser.add_argument("--fsd", action="store_true")
    add_options(parser)
    try:
        args, _ = parser.parse_known_args(argv)
    except argparse.ArgumentError:
        return False
    return args.fsd and usable(folder_of(args))


def one_blas_thread() -> None:
    """As v4 was tested. The rest of the app keeps its own threads."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
