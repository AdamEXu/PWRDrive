"""Capture the golden sessions from a named commit, or check a tree against them.

    uv run python scripts/golden_capture.py capture --commit a22e8e9 --physics-build 1
    uv run python scripts/golden_capture.py check                 # this working tree
    uv run python scripts/golden_capture.py check --commit a22e8e9

Every session runs twice, in two processes with different hash seeds, the second with the
renderer slowed down. The two must agree on every stream before anything is written or compared.
Digests go to tests/golden/<physics build>/, raw traces to the fixture store.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))

import golden_lib as gl  # noqa: E402

CAPTURE = (
    "uv run python scripts/golden_capture.py capture --commit {} --physics-build {} --variant {}"
)
RUNS = (("0", []), ("1", ["--render-delay", "0.3"]))


def scenario_ids() -> list[str]:
    return [tomllib.loads(p.read_text())["id"] for p in sorted(gl.SCENARIOS.glob("golden_*.toml"))]


def jobs(only: list[str] | None) -> list[tuple[str, str]]:
    box = [(s, "box") for s in scenario_ids()]
    cad = [(s, "cad") for s in ("G-KEYS", "G-MATCH")]
    return [j for j in box + cad if not only or j[0] in only or f"{j[0]}:{j[1]}" in only]


def checkout(commit: str, into: Path) -> tuple[Path, str]:
    """The files of ``commit``, without touching the working tree or its git state."""
    sha = subprocess.run(
        ["git", "rev-parse", "--verify", f"{commit}^{{commit}}"],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    tree = into / "tree"
    tree.mkdir()
    archive = subprocess.run(["git", "archive", sha], cwd=REPO, check=True, capture_output=True)
    subprocess.run(["tar", "-x", "-C", str(tree)], input=archive.stdout, check=True)
    (tree / "assets" / "build").symlink_to(REPO / "assets" / "build")
    return tree, sha


def run_twice(tree: Path, commit: str, scenario: str, variant: str, out: Path) -> gl.Golden:
    running = []
    for index, (seed, extra) in enumerate(RUNS):
        env = os.environ | {
            "PYTHONPATH": str(tree),
            "PYTHONHASHSEED": seed,
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        command = [sys.executable, str(REPO / "tests" / "golden_lib.py"), scenario, variant]
        command += [str(out / str(index)), "--expect-root", str(tree), "--commit", commit, *extra]
        running.append(
            subprocess.Popen(
                command,
                cwd=tree,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        )
    for process in running:
        stdout, stderr = process.communicate()
        if process.returncode:
            sys.exit(f"{scenario} ({variant}) failed:\n{stdout[-2000:]}\n{stderr[-4000:]}")
        print("  ", next(x for x in stdout.splitlines() if x.startswith("RUN ")), flush=True)
    first, second = (gl.Golden.load(out / str(i) / f"{scenario}.toml") for i in range(2))
    differences = gl.compare(first, second)
    if differences:
        sys.exit(f"NOT DETERMINISTIC\n{gl.report(first, differences)}")
    return first


def twin_differences(cad: gl.Golden, cad_trace: Path, box: gl.Golden, box_trace: Path) -> dict:
    first = {}
    for d in gl.compare(box, cad, ignore_leaves=gl.WINDOW_LEAVES):
        first[d.stream] = d.first_tick
    with np.load(box_trace) as a, np.load(cad_trace) as b:
        gap, tick = gl.position_gap(a["pose"], b["pose"])
    return {
        "first_differing_tick": first,
        "max_position_difference_m": gap,
        "at_tick": tick,
    }


def capture(args) -> None:
    build = str(args.physics_build)
    variants = [args.variant] if args.variant else list(gl.VARIANTS)
    traces = gl.fixture_store() / "golden" / build
    if not gl.fixture_store().is_dir():
        sys.exit(f"the fixture store {gl.fixture_store()} is not there")
    with tempfile.TemporaryDirectory(prefix="golden_") as scratch:
        tree, sha = checkout(args.commit, Path(scratch))
        for scenario, variant in jobs(args.only):
            if variant not in variants:
                continue
            print(f"{scenario} ({variant}) at {sha[:7]}", flush=True)
            out = Path(scratch) / "out" / variant / scenario
            golden = run_twice(tree, sha, scenario, variant, out)
            golden.header["command"] = CAPTURE.format(args.commit, build, variant)
            trace = out / "0" / f"{scenario}.trace.npz"
            if variant == "cad":
                golden.header["physics"] = "historical, accidental physics"
                golden.header["against_box_twin"] = twin_differences(
                    golden, trace, gl.newest(scenario, "box"), traces / "box" / trace.name
                )
            fresh = out / "golden"
            golden.save(fresh)
            for file in sorted(fresh.iterdir()):
                place(file, args.goldens_to or gl.GOLDEN / build / gl.VARIANTS[variant])
            place(trace, args.traces_to or traces / variant)
    problems = gl.delta_problems()
    if problems:
        sys.exit("\n".join(problems))


def place(file: Path, folder: Path) -> None:
    target = folder / file.name
    if target.exists() and target.read_bytes() != file.read_bytes():
        sys.exit(
            f"{target} holds something else. A golden is never overwritten: capture under a "
            "new physics build, with the DELTA file that allows the change."
        )
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(file, target)


def check(args) -> None:
    failed = []
    with tempfile.TemporaryDirectory(prefix="golden_") as scratch:
        tree, sha = checkout(args.commit, Path(scratch)) if args.commit else (REPO, "working tree")
        for scenario, variant in jobs(args.only):
            print(f"{scenario} ({variant}) at {sha[:12]}", flush=True)
            out = Path(scratch) / "out" / variant / scenario
            live = run_twice(tree, sha, scenario, variant, out)
            golden = gl.newest(scenario, variant)
            differences = gl.compare(golden, live)
            print("   " + ("DIFFERS" if differences else f"equal on all {live.ticks} ticks"))
            if differences:
                failed.append(gl.report(golden, differences))
    if failed:
        sys.exit("\n\n".join(failed))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    cap = sub.add_parser("capture")
    cap.add_argument("--commit", required=True)
    cap.add_argument("--physics-build", type=int, required=True)
    cap.add_argument("--variant", choices=gl.VARIANTS)
    cap.add_argument("--goldens-to", type=Path, help="default: tests/golden/<physics build>/")
    cap.add_argument("--traces-to", type=Path, help="default: the fixture store")
    chk = sub.add_parser("check")
    chk.add_argument("--commit")
    for p in (cap, chk):
        p.add_argument("--only", nargs="*", help="G-KEYS or G-KEYS:cad")
    args = parser.parse_args()
    {"capture": capture, "check": check}[args.command](args)


if __name__ == "__main__":
    main()
