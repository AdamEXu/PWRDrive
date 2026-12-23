"""Checks of the parity ledger (tests/ledger.toml) and of the gates' test inventories.

    uv run python scripts/ledger_check.py counts [--gate G-P0]
    uv run python scripts/ledger_check.py base-files --baseline a22e8e9 --gate G-P0
    uv run python scripts/ledger_check.py inventory [--gate G-P0] [--write]
    uv run python scripts/ledger_check.py run --gate G-P0 --junit OUT/junit.xml [--jobs 2]

Each exits non-zero when anything is wrong, and names it.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import platform
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = Path("tests/ledger.toml")
INVENTORY = Path("tests/inventory")
DEFECTS = Path("tests/known_defects")
GATES = ("G-P0", "G1", "G2", "G3", "G-DS", "G4", "G5", "G7", "G8")
PHASE_OF = dict(zip(GATES, ("P0", "P1", "P2", "P3", "PDS", "P4", "P5", "P6", "P8"), strict=True))
PHASES = tuple(PHASE_OF.values())
CLASSES = ("EXISTING", "NEW", "BYTE", "ABSENT")
BUMP_FILES = ("tests/test_bump_terrain.py", "tests/test_contact_stability.py",
              "tests/test_wheel_support.py", "tests/test_field.py")  # fmt: skip
BUMP_NODES = 37
STICK_REV = "083b7e0"
STICK_FILES = ["tests/test_flightstick.py", "tests/test_flightstick_app.py"]
# These measure speed, so nothing else of the gate may run beside them.
ALONE = ("tests/test_rt_baseline.py", "tests/test_perf.py", "tests/test_perf_step5.py")
# Run by scripts/gates/measure.sh at these gates, because they are known to fail there.
MEASURED = {"tests/test_outline_matches_drawing.py": ("", ("G-P0",)),
            "tests/test_protrusion_collision.py": ("visible", ("G-P0",))}  # fmt: skip


class CheckError(Exception):
    pass


def until(gate: str) -> tuple[str, ...]:
    """The phases finished at this gate."""
    return PHASES[: GATES.index(gate) + 1]


def load_ledger(root: Path) -> dict:
    return tomllib.loads((root / LEDGER).read_text())


def git(root: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    if done.returncode:
        raise CheckError(f"git {' '.join(args)}: {done.stderr.strip()}")
    return done.stdout


def test_env(root: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTEST_ADDOPTS", None)
    env.setdefault("SDL_VIDEODRIVER", "dummy")
    env.setdefault("SDL_AUDIODRIVER", "dummy")
    env.setdefault("PWRDRIVE_NO_JOYSTICK", "1")
    env["PYTHONPATH"] = str(root)
    return env


def collect(root: Path, files: list[str] | None = None) -> list[str]:
    cmd = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-o", "addopts=",
           "-p", "no:cacheprovider", *(files or [])]  # fmt: skip
    done = subprocess.run(cmd, cwd=root, env=test_env(root), capture_output=True, text=True)
    if done.returncode:
        raise CheckError(
            f"collecting the tests failed:\n{done.stdout[-3000:]}{done.stderr[-1000:]}"
        )
    return [line for line in done.stdout.splitlines() if "::" in line and line.startswith("tests/")]


def row_files(row: dict) -> set[str]:
    return {f.partition(":")[0] for f in [*row.get("impl", []), *row.get("byte", [])]}


def class_by_precedence(row: dict) -> str:
    if row["classification"] == "ABSENT":
        return "ABSENT"
    if any(new["due"] != "unedited" for new in row.get("new", [])):
        return "NEW"
    return "BYTE" if row.get("byte") else "EXISTING"


def count_problems(root: Path, gate: str, nodes: list[str]) -> list[str]:
    ledger = load_ledger(root)
    meta, rows, first_edit = ledger["meta"], ledger["row"], ledger["first_edit"]
    problems = []

    def compare(what: str, stated, real) -> None:
        if stated != real:
            problems.append(f"[meta] {what} says {stated}, counted {real}")

    ids = Counter(r["id"] for r in rows)
    problems += [f"{i}: {n} rows with this id" for i, n in ids.items() if n > 1]
    classes = Counter(class_by_precedence(r) for r in rows)
    news = [(r, new) for r in rows for new in r.get("new", [])]
    due = Counter(new["due"] for _, new in news)
    compare("rows", meta["rows"], len(rows))
    compare("counts", meta["counts"], {c: classes[c] for c in CLASSES})
    compare("new_tests", meta["new_tests"], len(news))
    compare("new_tests_due", dict(sorted(meta["new_tests_due"].items())), dict(sorted(due.items())))

    known = set(nodes) | {n.partition("[")[0] for n in nodes}

    def exists(test: str) -> bool:
        return test in known if "::" in test else (root / test).is_file()

    for new_id, n in Counter(new["id"] for _, new in news).items():
        if n > 1:
            problems.append(f"{new_id}: promised by {n} rows")
    for name, tests in ledger.get("audit_tests", {}).items():
        if name not in ids:
            problems.append(f"[audit_tests] no such row: {name}")
        problems += [f"[audit_tests] {name}: does not collect: {t}" for t in tests if not exists(t)]
    for row in rows:
        name, real = row["id"], class_by_precedence(row)
        if row["class"] != real:
            problems.append(f"{name}: class is {row['class']}, by precedence it is {real}")
        problems += [f"{name}: existing test does not collect: {t}"
                     for t in row.get("existing", []) if not exists(t)]  # fmt: skip
        edits = {f: first_edit[f] for f in row_files(row) if f in first_edit}
        earliest = min((PHASES.index(p) for p in edits.values()), default=None)
        if real == "BYTE" and edits:
            problems.append(f"{name}: its proof is untouched files, but {sorted(edits)} get edited")
        for new in row.get("new", []):
            if new["due"] == "unedited":
                if edits and real != "BYTE":
                    problems.append(f"{name}: {new['id']} is due 'unedited' but {sorted(edits)}"
                                    " get edited")  # fmt: skip
                continue
            if new["due"] in until(gate) and not exists(new["id"]):
                problems.append(f"{name}: due {new['due']}, does not exist: {new['id']}")
            limit = None if earliest is None else max(0, earliest - 1)
            if (new.get("kind", "baseline") == "baseline" and limit is not None
                    and PHASES.index(new["due"]) > limit):  # fmt: skip
                problems.append(f"{name}: {new['id']} is due {new['due']}, but a file of the row is"
                                f" first edited in {PHASES[earliest]}")  # fmt: skip
    return problems


def cmd_counts(root: Path, args) -> int:
    nodes = collect(root)
    ledger = load_ledger(root)
    classes = Counter(class_by_precedence(r) for r in ledger["row"])
    due = Counter(n["due"] for r in ledger["row"] for n in r.get("new", []))
    print(f"{len(ledger['row'])} rows: " + ", ".join(f"{classes[c]} {c}" for c in CLASSES))
    print("new tests due: " + ", ".join(f"{due[p]} {p}" for p in (*PHASES, "unedited") if due[p]))
    print(f"{len(nodes)} tests collect")
    return report(count_problems(root, args.gate, nodes))


def report(problems: list[str]) -> int:
    for problem in problems:
        print(f"WRONG    {problem}")
    print(f"{len(problems)} problems" if problems else "ok")
    return 1 if problems else 0


def _definitions(source: str) -> dict[str, str]:
    tree = ast.parse(source)
    out = {}
    for i, node in enumerate(tree.body):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        name = getattr(node, "name", None) or f"statement {i}: {ast.unparse(node)[:60]}"
        out[name] = ast.dump(node)
    return out


def changed_definitions(before: str, after: str) -> list[str]:
    """What of `before` is gone from `after` or differs in it. Additions do not count."""
    old, new = _definitions(before), _definitions(after)
    kept = set(new.values())
    return [name for name, body in old.items() if body not in kept]


def base_file_problems(root: Path, baseline: str, gate: str) -> tuple[list[str], list[str]]:
    """(allowed differences with their reason, problems)."""
    ledger = load_ledger(root)
    first_edit, inherited = ledger["first_edit"], ledger["inherited"]
    phases = until(gate)
    lines, problems = [], []
    diff = git(root, "diff", "--name-status", "--no-renames", baseline)
    for entry in diff.splitlines():
        status, _, file = entry.partition("\t")
        if status == "A":
            continue
        if first_edit.get(file) in phases:
            lines.append(f"{status}  {file}: first edit in {first_edit[file]}")
        elif file in inherited:
            path = root / file
            blob = git(root, "hash-object", "--", file).strip() if path.is_file() else "deleted"
            if blob == inherited[file]["blob"]:
                lines.append(f"{status}  {file}: {inherited[file]['reason']}")
            else:
                problems.append(f"{file}: inherited at blob {inherited[file]['blob'][:12]}, now"
                                f" {blob[:12]}; no phase up to {gate} may edit it")  # fmt: skip
        elif allowed := [e for e in ledger["test_edit"] if e["how"] != "restored"
                         and e["file"] == file and e["phase"] in phases]:  # fmt: skip
            reasons = "; ".join(e["reason"] for e in allowed)
            if status == "M" and all(e["how"] == "adds" for e in allowed):
                before = git(root, "show", f"{baseline}:{file}")
                if gone := changed_definitions(before, (root / file).read_text()):
                    problems.append(f"{file}: may only gain tests, but changed: {', '.join(gone)}")
                    continue
            lines.append(f"{status}  {file}: {reasons}")
        else:
            when = first_edit.get(file) or "never"
            problems.append(f"{status}  {file} differs from {baseline}; its first edit is: {when}")
    for file, entry in inherited.items():
        if not entry["reason"].strip():
            problems.append(f"[inherited] {file} has no reason")
    return lines, problems


def cmd_base_files(root: Path, args) -> int:
    lines, problems = base_file_problems(root, args.baseline, args.gate)
    print("\n".join(lines))
    return report(problems)


def is_measured(node: str, gate: str) -> bool:
    file, _, test = node.partition("::")
    word, gates = MEASURED.get(file, ("", ()))
    return gate in gates and word in test.lower()


def read_inventory(root: Path, name: str) -> list[str]:
    path = root / INVENTORY / f"{Path(name).stem}.txt"
    if not path.is_file():
        raise CheckError(f"no inventory {path}")
    return path.read_text().splitlines()


def write_inventory(root: Path, name: str, nodes: list[str]) -> None:
    path = root / INVENTORY / f"{name}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(nodes) + "\n")
    print(f"wrote {path.relative_to(root)}: {len(nodes)} tests")


def nodes_at(root: Path, revision: str, files: list[str] | None = None) -> list[str]:
    """What pytest collects in a clean export of the revision."""
    with tempfile.TemporaryDirectory(prefix="ledger-baseline-") as tmp:
        tree = Path(tmp).resolve() / "tree"
        archive = Path(tmp) / "tree.tar"
        git(root, "archive", "-o", str(archive), revision)
        with tarfile.open(archive) as tar:
            tar.extractall(tree, filter="data")
        files = files or sorted(f"tests/{p.name}" for p in (tree / "tests").glob("test_*.py"))
        return collect(tree, files)


def inventory_problems(root: Path, gate: str, nodes: list[str]) -> list[str]:
    ledger = load_ledger(root)
    problems = []
    now = set(nodes)

    def lacks(name: str, wanted: list[str], have: set[str], where: str) -> None:
        gone = [n for n in wanted if n not in have]
        problems.extend(f"{name}: {n} is not {where}" for n in gone)

    baseline = read_inventory(root, "baseline")
    if len(baseline) != ledger["meta"]["baseline_test_nodes"]:
        problems.append(f"baseline.txt has {len(baseline)} tests, the ledger says"
                        f" {ledger['meta']['baseline_test_nodes']}")  # fmt: skip
    lacks("baseline.txt", baseline, now, "collected")
    lacks("stick_gate0.txt", read_inventory(root, "stick_gate0"), now, "collected")
    bump = read_inventory(root, "bump_37")
    if bump != [n for n in baseline if n.partition("::")[0] in BUMP_FILES]:
        problems.append("bump_37.txt is not the baseline tests of the four bump files")
    if len(bump) != BUMP_NODES:
        problems.append(f"bump_37.txt has {len(bump)} tests")
    mine = read_inventory(root, gate)
    if len(mine) != len(set(mine)):
        problems.append(f"{gate}.txt repeats a test")
    lacks(f"{gate}.txt", mine, now, "collected")
    required = [n for n in nodes if not is_measured(n, gate)]
    lacks("collected", required, set(mine), f"in {gate}.txt")
    problems += [f"{gate}.txt: {n} is only measured here" for n in mine if is_measured(n, gate)]
    lacks("baseline.txt", baseline, set(mine), f"in {gate}.txt")
    earlier = GATES[: GATES.index(gate)]
    for name in earlier[::-1]:
        if (root / INVENTORY / f"{name}.txt").is_file():
            lacks(f"{name}.txt", read_inventory(root, name), set(mine), f"in {gate}.txt")
            break
    return problems


def cmd_inventory(root: Path, args) -> int:
    nodes = collect(root)
    if args.write:
        baseline = nodes_at(root, load_ledger(root)["meta"]["baseline"])
        write_inventory(root, "baseline", baseline)
        bump = [n for n in baseline if n.partition("::")[0] in BUMP_FILES]
        write_inventory(root, "bump_37", bump)
        write_inventory(root, "stick_gate0", nodes_at(root, STICK_REV, STICK_FILES))
        write_inventory(root, args.gate, [n for n in nodes if not is_measured(n, args.gate)])
    return report(inventory_problems(root, args.gate, nodes))


def _run_file(root: Path, out: Path, file: str, nodes: list[str], timeout: float) -> dict:
    stem = Path(file).stem
    xml, log = out / f"{stem}.xml", out / f"{stem}.log"
    cmd = [sys.executable, "-m", "pytest", "-q", "--no-skips", "-p", "no:cacheprovider",
           "-o", "addopts=", f"--junit-xml={xml}", *nodes]  # fmt: skip
    start = time.monotonic()
    with log.open("w") as fh:
        try:
            done = subprocess.run(cmd, cwd=root, env=test_env(root), stdin=subprocess.DEVNULL,
                                  stdout=fh, stderr=subprocess.STDOUT, timeout=timeout)  # fmt: skip
            code = done.returncode
        except subprocess.TimeoutExpired:
            code = None
    seconds = time.monotonic() - start
    print(f"{'ok  ' if code == 0 else 'FAIL'}  {file}  {len(nodes)} tests  {seconds:.0f} s",
          flush=True)  # fmt: skip
    return {"file": file, "xml": xml, "log": log, "code": code, "seconds": seconds}


def read_cases(xml: Path) -> list[dict]:
    cases = []
    for case in ET.parse(xml).getroot().iter("testcase"):
        props = {p.get("name"): p.get("value") for p in case.iter("property")}
        outcome, message = "passed", ""
        for kind in ("failure", "error", "skipped"):
            found = case.find(kind)
            if found is not None:
                outcome, message = kind, found.get("message") or (found.text or "")[:300]
                if kind == "skipped" and found.get("type") == "pytest.xfail":
                    outcome = "xfailed"
                break
        cases.append({"node": props.get("nodeid"), "name": case.get("name"), "outcome": outcome,
                      "message": message, "seconds": float(case.get("time") or 0),
                      "build": props.get("sim_build", "none"),
                      "design_item": props.get("known_defect")})  # fmt: skip
    return cases


def settle(below: float = 3.0, limit: float = 3600.0) -> None:
    """The tests before leave a load average above what the timing tests accept."""
    end = time.monotonic() + limit
    while os.getloadavg()[0] >= below and time.monotonic() < end:
        time.sleep(5)
    print(f"load average {os.getloadavg()[0]:.1f} before the timing tests", flush=True)


def run_inventory(
    root: Path, nodes: list[str], junit: Path, jobs: int, timeout: float, whole_gate: bool = True
) -> dict:
    by_file: dict[str, list[str]] = {}
    for node in nodes:
        by_file.setdefault(node.partition("::")[0], []).append(node)
    junit.parent.mkdir(parents=True, exist_ok=True)
    out = junit.parent / f"{junit.stem}-files"
    if out.exists() or junit.exists():
        raise CheckError(f"{junit} or {out} exists; a run never overwrites another")
    out.mkdir()
    start = time.monotonic()
    together = sorted((f for f in by_file if f not in ALONE), key=lambda f: -len(by_file[f]))

    def go(file: str) -> dict:
        return _run_file(root, out, file, by_file[file], timeout)

    with ThreadPoolExecutor(jobs) as pool:
        runs = list(pool.map(go, together))
    for file in ALONE:
        if file in by_file:
            settle()
            runs.append(go(file))

    merged = ET.Element("testsuites", name="ledger_check run")
    cases, problems = [], []
    for run in runs:
        if run["code"] != 0:
            how = "timed out" if run["code"] is None else f"exited {run['code']}"
            problems.append(f"{run['file']} {how}, see {run['log']}")
        if run["xml"].is_file():
            merged.extend(ET.parse(run["xml"]).getroot().iter("testsuite"))
            cases += read_cases(run["xml"])
    ET.ElementTree(merged).write(junit, encoding="utf-8", xml_declaration=True)

    seen = Counter(c["node"] for c in cases if c["node"])
    problems += [f"did not run: {n}" for n in nodes if n not in seen]
    problems += [f"ran {k} times: {n}" for n, k in seen.items() if k > 1]
    problems += [f"not in the inventory: {n}" for n in seen if n not in set(nodes)]
    for c in cases:
        listed = c["outcome"] == "xfailed" and c["design_item"]
        if c["outcome"] != "passed" and not listed:
            problems.append(f"{c['outcome']}: {c['node'] or c['name']}: {c['message'][:200]}")
    defects = [{"node": c["node"], "design_item": c["design_item"]} for c in cases
               if c["outcome"] == "xfailed" and c["design_item"]]  # fmt: skip
    if whole_gate:
        entries = [e["node"] for p in sorted((root / DEFECTS).glob("*.toml"))
                   for e in tomllib.loads(p.read_text()).get("defect", [])]  # fmt: skip
        problems += [f"known defect is not in the inventory: {n}" for n in entries
                     if n not in nodes]  # fmt: skip
    outcomes = Counter(c["outcome"] for c in cases)
    slow = sorted(cases, key=lambda c: -c["seconds"])[:15]
    return {
        "tests": len(nodes),
        "outcomes": dict(outcomes),
        "builds": dict(Counter(c["build"] for c in cases)),
        "known_defects": defects,
        "seconds": round(time.monotonic() - start, 1),
        "jobs": jobs,
        "slowest": [{"node": c["node"], "seconds": c["seconds"]} for c in slow],
        "problems": problems,
    }


def cmd_run(root: Path, args) -> int:
    name = args.inventory or args.gate
    nodes = read_inventory(root, name)
    before = os.getloadavg()
    summary = run_inventory(root, nodes, args.junit.resolve(), args.jobs, args.timeout,
                            whole_gate=not args.inventory)  # fmt: skip
    dirty = [line[3:] for line in git(root, "status", "--porcelain").splitlines()]
    summary = {"inventory": name, "commit": git(root, "rev-parse", "HEAD").strip(),
               "dirty": dirty, "machine": platform.node(), "platform": platform.platform(),
               "load_average": {"before": before, "after": os.getloadavg()}, **summary}  # fmt: skip
    args.junit.with_suffix(".json").write_text(json.dumps(summary, indent=1) + "\n")
    shown = ("commit", "tests", "outcomes", "builds", "known_defects", "seconds", "load_average")
    for key in shown:
        print(f"{key}: {summary[key]}")
    if dirty:
        print(f"the tree is not clean: {len(dirty)} files")
    return report(summary["problems"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Checks of the parity ledger and inventories.")
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    subs = parser.add_subparsers(dest="command", required=True)
    for name, run, text in (
        ("counts", cmd_counts, "recount the ledger; every test due by the gate must collect"),
        ("base-files", cmd_base_files, "base files changed only as the ledger allows"),
        ("inventory", cmd_inventory, "check, or with --write rewrite, tests/inventory/*.txt"),
        ("run", cmd_run, "run exactly the tests of an inventory, without skips"),
    ):
        p = subs.add_parser(name, help=text)
        p.add_argument("--gate", choices=GATES, default="G-P0")
        p.set_defaults(run=run)
        if name == "base-files":
            p.add_argument("--baseline", default="a22e8e9")
        if name == "inventory":
            p.add_argument("--write", action="store_true")
        if name == "run":
            p.add_argument(
                "--junit", type=Path, required=True, help="new file; .json goes beside it"
            )
            p.add_argument("--jobs", type=int, default=1, help="test files at once (default 1)")
            p.add_argument("--timeout", type=float, default=5400, help="seconds per test file")
            p.add_argument("--inventory", help="baseline, bump_37, stick_gate0 or a path")
    args = parser.parse_args(argv)
    return args.run(args.root.resolve(), args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except CheckError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)
