"""A-BASE-6, called by a_base_6.sh, and the labels it replays.

    uv run python scripts/gates/a_base_6.py gate EVID [--capture | --exact]
    uv run python scripts/gates/a_base_6.py labels LOG OUT
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import fixtures  # noqa: E402

BASELINE_COMMIT = "a22e8e9"
BASELINE = ROOT / "tests" / "golden" / "replay_metrics_v1.json"
LOG, LABELS = "LOG-REAL-1", "LOG-REAL-1-LABELS"
EXACT_GATE = "G1"
WORSE = 1.05
EXACT = 1e-9

# Every RMSE the replay reports against the real robot, as paths into `pooled`.
ERRORS = (
    *(f"err.{name}.rmse" for name in ("vx", "vy", "speed", "omega", "omega_gyro")),
    "azimuth_deg.rmse",
    "azimuth_deg.rmse_field_frame",
    "azimuth_deg.rmse_mod180",
    "azimuth_deg.rmse_mod180_field",
    *(f"azimuth_deg.rmse_per_module.{module}" for module in range(4)),
    "azimuth_deg.chassis_yaw_rmse",
    "bus.rmse",
)
# What was logged and commanded. Over the same ticks, no change of the simulator moves these.
LOG_SIDE = ("real", "top_speed.cmd", "top_speed.real", "top_omega.cmd", "top_omega.real",
            "top_omega.real_gyro", "alpha.gyro", "ref")  # fmt: skip
POOLED_LOG_SIDE = (*LOG_SIDE, "bus.real_min", *(f"bus.phase.{phase}.real" for phase in
                   ("idle", "accel", "cruise", "brake")))  # fmt: skip


class Failed(Exception):
    pass


def leaves(node, path: str = "") -> Iterator[tuple[str, object]]:
    if isinstance(node, dict | list):
        items = node.items() if isinstance(node, dict) else enumerate(node)
        for key, value in items:
            yield from leaves(value, f"{path}.{key}" if path else str(key))
    else:
        yield path, node


def under(flat: dict[str, object], prefixes: tuple[str, ...]) -> dict[str, object]:
    return {k: v for k, v in flat.items() if any(k == p or k.startswith(f"{p}.") for p in prefixes)}


def is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def strict(node):
    """JSON has no NaN. The replay writes one where a statistic has no samples."""
    if isinstance(node, dict):
        return {k: strict(v) for k, v in node.items()}
    if isinstance(node, list):
        return [strict(v) for v in node]
    return None if isinstance(node, float) and not math.isfinite(node) else node


def result_of(doc: dict) -> dict:
    kept = ("omega_model", "alliance_sign", "safe_box", "options", "pooled", "totals")
    segments = [{k: v for k, v in s.items() if k != "note"} for s in doc["segments"]]
    checks = {c["name"]: c["pass"] for c in doc["self_checks"]}
    return strict({k: doc[k] for k in kept} | {"self_checks": checks, "segments": segments})


def differences(before: object, now: object, tolerance: float) -> list[str]:
    old, new = dict(leaves(before)), dict(leaves(now))
    found = [f"{path}: missing" for path in old if path not in new]
    found += [f"{path}: not in the baseline" for path in new if path not in old]
    for path in old.keys() & new.keys():
        a, b = old[path], new[path]
        same = abs(a - b) <= tolerance if is_number(a) and is_number(b) else a == b
        if not same:
            found.append(f"{path}: {a} became {b}")
    return sorted(found)


def scored(result: dict) -> dict[tuple, dict]:
    return {(s["index"], s["t_start"], s["t_end"]): s["metrics"]
            for s in result["segments"] if s["metrics"]}  # fmt: skip


def segment_problems(before: dict, now: dict) -> list[str]:
    old, new = scored(before), scored(now)
    problems = []
    if len(old) != len(new):
        problems.append(f"{len(new)} segments scored, {len(old)} in the baseline")
    problems += [f"segment {k[0]} at {k[1]} s is not scored any more" for k in old.keys() - new]
    problems += [f"segment {k[0]} at {k[1]} s was not scored before" for k in new.keys() - old]
    for key in sorted(old.keys() & new.keys()):
        a, b = old[key], new[key]
        name = f"segment {key[0]} at {key[1]} s"
        if not is_number(b.get("n")) or b["n"] * WORSE < a["n"]:
            problems.append(f"{name}: scored over {b.get('n')} ticks, {a['n']} in the baseline")
        elif a["n"] == b["n"]:
            moved = differences(*(under(dict(leaves(m)), LOG_SIDE) for m in (a, b)), EXACT)
            problems += [f"{name}: the log's side moved: {m}" for m in moved]
    return problems


def error_problems(before: dict, now: dict) -> list[str]:
    old, new = (dict(leaves(r["pooled"])) for r in (before, now))
    problems = []
    print(f"{'error metric':<32} {'baseline':>12} {'now':>12} {'change':>9}")
    for path in ERRORS:
        a, b = old.get(path), new.get(path)
        if not is_number(a) or a <= 0:
            problems.append(f"{path}: the baseline has no such number: {a}")
            continue
        if not is_number(b):
            why = "is not a finite number" if path in new else "is missing"
            print(f"{path:<32} {a:12.6f} {'-':>12} {'-':>9}")
            problems.append(f"{path} {why}")
            continue
        print(f"{path:<32} {a:12.6f} {b:12.6f} {100 * (b / a - 1):+8.2f}%")
        if b <= 0:
            problems.append(f"{path} is {b}: the simulator was scored against itself")
        elif b > a * WORSE:
            problems.append(f"{path} got worse by more than 5 percent: {a} became {b}")
    if old["n"] == new.get("n"):
        moved = differences(under(old, POOLED_LOG_SIDE), under(new, POOLED_LOG_SIDE), EXACT)
        problems += [f"the log's side moved: {m}" for m in moved]
    return problems


def compare(baseline: dict, inputs: dict, now: dict, exact: bool) -> list[str]:
    before = baseline["result"]
    problems = [f"input {m}" for m in differences(baseline["inputs"], inputs, 0)]
    for part in ("omega_model", "options", "self_checks"):
        problems += [f"{part}: {m}" for m in differences(before[part], now[part], 0)]
    failed = [name for name, ok in now["self_checks"].items() if ok is not True]
    problems += [f"self-check failed: {name}" for name in failed]
    problems += segment_problems(before, now) + error_problems(before, now)
    if exact:
        moved = differences(before, now, EXACT)
        gated = tuple(f"pooled.{path}: " for path in ERRORS)
        moved.sort(key=lambda m: not m.startswith(gated))
        problems += [f"not within 1e-9: {m}" for m in moved]
    return problems


def replay(tree: Path, log: Path, labels: Path, out: Path) -> dict:
    env = os.environ | {"PYTHONPATH": str(tree), "PYTHONDONTWRITEBYTECODE": "1"}
    where = subprocess.run(
        [sys.executable, "-c", "import pwrdrive; print(pwrdrive.__file__)"],
        cwd=tree, env=env, capture_output=True, text=True,
    ).stdout.strip()  # fmt: skip
    if not where or not Path(where).resolve().is_relative_to(tree.resolve()):
        raise Failed(f"in {tree}, pwrdrive comes from {where or 'nowhere'}")
    written = out.with_suffix(".json")
    command = [sys.executable, "scripts/sim/replay.py", log, "--labels-dir", labels.parent,
               "--out-dir", out.parent, "--json-out", written]  # fmt: skip
    with out.with_suffix(".log").open("x") as text:
        code = subprocess.run(
            command, cwd=tree, env=env, stdin=subprocess.DEVNULL, stdout=text, stderr=text
        ).returncode
    if code or not written.is_file():
        tail = "\n".join(out.with_suffix(".log").read_text().splitlines()[-25:])
        raise Failed(f"the replay in {tree} exited {code}:\n{tail}")
    return result_of(json.loads(written.read_text()))


def git(*args: str) -> bytes:
    done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True)
    if done.returncode:
        raise Failed(f"git {' '.join(args)}: {done.stderr.decode().strip()}")
    return done.stdout


def export_baseline(into: Path) -> str:
    """The files of a22e8e9, with this branch's tests/ and scripts/ in place of its own."""
    sha = git("rev-parse", "--verify", f"{BASELINE_COMMIT}^{{commit}}").decode().strip()
    into.mkdir()
    subprocess.run(["tar", "-x", "-C", str(into)], input=git("archive", sha), check=True)
    laid = git("ls-files", "-z", "--cached", "--others", "--exclude-standard", "--",
               "tests", "scripts").decode()  # fmt: skip
    for folder in ("tests", "scripts"):
        shutil.rmtree(into / folder, ignore_errors=True)
    for name in filter(None, laid.split("\0")):
        if (ROOT / name).is_file():
            (into / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, into / name)
    return sha


def capture(log: Path, labels: Path, inputs: dict, evid: Path) -> list[str]:
    with tempfile.TemporaryDirectory(prefix="a_base_6_") as scratch:
        export = Path(scratch).resolve() / "export"
        sha = export_baseline(export)
        there = replay(export, log, labels, evid / "export")
    here = replay(ROOT, log, labels, evid / "branch")
    apart = differences(there, here, 0)
    if apart:
        return [f"{BASELINE_COMMIT} and this branch differ: {m}" for m in apart]
    print(f"{BASELINE_COMMIT} and this branch give the same {len(dict(leaves(here)))} numbers")
    fresh = {
        "check": "A-BASE-6",
        "captured_from": sha,
        "equal_on": git("rev-parse", "HEAD").decode().strip(),
        "machine": f"{platform.system()} {platform.machine()}",
        "mujoco": version("mujoco"),
        "inputs": inputs,
        "result": there,
    }
    (evid / BASELINE.name).write_text(json.dumps(fresh, indent=1, allow_nan=False) + "\n")
    problems = compare(fresh, inputs, here, exact=True)
    if not problems and BASELINE.exists():
        # The baseline is captured once. A later capture has to agree with it.
        problems = compare(json.loads(BASELINE.read_text()), inputs, here, exact=True)
    elif not problems:
        shutil.copyfile(evid / BASELINE.name, BASELINE)
        print(f"wrote {BASELINE.relative_to(ROOT)}")
    return problems


def gate(args) -> None:
    if not args.evid.is_dir():
        raise Failed(f"no evidence folder '{args.evid}'")
    evid = args.evid.resolve() / "a_base_6"
    if evid.exists():
        raise Failed(f"{evid} exists, evidence is never overwritten")
    try:
        log, labels = (fixtures.verified_path(i) for i in (LOG, LABELS))
    except fixtures.FixtureError as e:
        raise Failed(f"fixture: {e}") from e
    entries = fixtures.read_manifest().entries
    inputs = {i: entries[i].sha256 for i in (LOG, LABELS)}
    evid.mkdir()
    if args.capture:
        problems = capture(log, labels, inputs, evid)
    elif not BASELINE.is_file():
        raise Failed(f"no baseline at {BASELINE}: capture it with --capture")
    else:
        exact = args.exact or os.environ.get("GATE") == EXACT_GATE
        print(f"tolerance: {'every number within 1e-9' if exact else '5 percent worse'}")
        now = replay(ROOT, log, labels, evid / "branch")
        problems = compare(json.loads(BASELINE.read_text()), inputs, now, exact)
        print(f"{len(scored(now))} segments scored, {now['totals']['scored_seconds']:.2f} s")
    if problems:
        (evid / "problems.txt").write_text("\n".join(problems) + "\n")
        shown = [f"  {p}" for p in problems[:40]]
        more = [f"  and {len(problems) - 40} more"] if len(problems) > 40 else []
        raise Failed("\n".join([f"{len(problems)} problems", *shown, *more]))
    print("a_base_6.sh: PASS")


def make_labels(args) -> None:
    """label.py and autolabel.py as they are, in a scratch tree because they write beside
    themselves. The date and the path of the log are not kept: they differ on every run."""
    with tempfile.TemporaryDirectory(prefix="a_base_6_labels_") as scratch:
        tools = Path(scratch) / "scripts" / "logs"
        shutil.copytree(ROOT / "scripts" / "logs", tools)
        log = args.log.resolve()
        for command in (["label.py", "prep", str(log)], ["autolabel.py", log.stem]):
            subprocess.run([sys.executable, str(tools / command[0]), *command[1:]], check=True)
        made = Path(scratch) / "Logs" / "labeled" / f"{log.stem}.labels.json"
        labels = json.loads(made.read_text())
    labels |= {"saved_at": None, "log_path": log.name}
    args.out.write_text(json.dumps(labels, indent=1, allow_nan=False) + "\n")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="a_base_6", description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)  # fmt: skip
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("gate")
    p.add_argument("evid", type=Path)
    how = p.add_mutually_exclusive_group()
    how.add_argument("--capture", action="store_true")
    how.add_argument("--exact", action="store_true")
    p.set_defaults(run=gate)
    p = sub.add_parser("labels")
    p.add_argument("log", type=Path)
    p.add_argument("out", type=Path)
    p.set_defaults(run=make_labels)
    args = parser.parse_args(argv)
    try:
        args.run(args)
    except Failed as e:
        print(f"a_base_6.sh: FAIL: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
