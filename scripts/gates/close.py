"""Run the checks of a gate, and close the run. After `source scripts/gates/env.sh <GATE>`:

    uv run python scripts/gates/close.py check A-BASE-0 -- COMMAND...
    uv run python scripts/gates/close.py

`check` runs the command and keeps its output and exit code. What the result is called follows from
those alone: nothing on the command line can say it. Without arguments: writes $EVID/run.json,
appends the run to gates/<gate>.json, and exits 0 only if the gate passed. See gates/README.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VARIABLES = ("GATE", "MACHINE", "RUN_ID", "EVID", "FX")


@dataclass(frozen=True)
class Check:
    id: str
    runs: str
    numbers: tuple[str, int] | None = None

    @property
    def kind(self) -> str:
        return "MEASURE" if self.numbers else "PASS"


# A check's command must begin with `runs`. `numbers` makes it a MEASURE: which files it writes to
# $EVID, and how many.
CHECKS = {
    "G-P0": (
        Check("A-FIX-1", "uv run python scripts/fixtures.py verify"),
        Check("A-BASE-0", "uv run python scripts/ledger_check.py base-files"),
        Check("A-BASE-0b", "scripts/gates/inherited.sh"),
        Check("A-BASE-1", "uv run pytest tests/test_golden_session.py --no-skips"),
        Check("A-BASE-3", "uv run python scripts/ledger_check.py run --gate"),
        Check("A-BASE-6", "scripts/gates/a_base_6.sh"),
        Check("A-BASE-7", "uv run python scripts/ledger_mutate.py --tranche 1"),
        Check("A-COL-1", "uv run pytest tests/test_protrusion_collision.py --no-skips"),
        Check("A-BUMP-1", "uv run python scripts/ledger_check.py run --inventory"),
        Check("A-COL-V", "scripts/gates/measure.sh a_col_v", ("a_col_v.json", 1)),
        Check("A-COL-2", "scripts/gates/measure.sh a_col_2", ("a_col_2.json", 1)),
        Check("A-RT-0", "scripts/gates/a_rt_0.sh", ("rt0_*win.csv", 4)),
    ),
}
# The mutation audit rewrites its own results, seconds included. Any other change of the tree fails.
WRITTEN_BY_THE_WALK = ("tests/ledger_mutations/results/",)
PHYSICS = ("pwrdrive/core", "pwrdrive/config", "pwrdrive/dynamics", "pwrdrive/assets",
           "assets/field")  # fmt: skip


class GateError(Exception):
    pass


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def load() -> list[float]:
    return [round(x, 2) for x in os.getloadavg()]


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git(*args: str) -> str:
    done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    if done.returncode:
        raise GateError(f"git {' '.join(args)}: {done.stderr.strip()}")
    return done.stdout


@dataclass(frozen=True)
class OpenRun:
    evid: Path
    start: dict

    @classmethod
    def from_environment(cls) -> OpenRun:
        lacking = [v for v in VARIABLES if not os.environ.get(v)]
        if lacking:
            raise GateError(
                f"{', '.join(lacking)} not set: source scripts/gates/env.sh <GATE> first"
            )
        evid = Path(os.environ["EVID"])
        try:
            start = json.loads((evid / "start.json").read_text())
        except (OSError, ValueError) as e:
            raise GateError(f"{evid} was not made by env.sh: {e}") from e
        here = {"gate": os.environ["GATE"], "run_id": os.environ["RUN_ID"], "root": str(ROOT)}
        for name, value in here.items():
            if start[name] != value:
                raise GateError(f"{name} is {value}, but {evid} belongs to {start[name]}")
        if start["gate"] not in CHECKS:
            raise GateError(f"close.py has no list of checks for {start['gate']}: add it to CHECKS")
        if (evid / "run.json").exists():
            raise GateError(f"run {start['run_id']} is closed. Start a new one with env.sh")
        return cls(evid, start)

    @property
    def checks(self) -> tuple[Check, ...]:
        return CHECKS[self.start["gate"]]


def numbers_of(check: Check, evid: Path) -> list[Path]:
    """The files a MEASURE wrote that hold something and, for JSON, can be read."""
    good = []
    for path in sorted(evid.glob(check.numbers[0])):
        try:
            whole = path.stat().st_size > 0 and (
                path.suffix != ".json" or bool(json.loads(path.read_text()))
            )
        except ValueError:
            whole = False
        if whole:
            good.append(path)
    return good


def run_check(run: OpenRun, check_id: str, command: list[str]) -> int:
    check = next((c for c in run.checks if c.id == check_id), None)
    if check is None:
        raise GateError(f"{check_id} is not a check of {run.start['gate']}")
    if not f"{' '.join(command)} ".startswith(f"{check.runs} "):
        raise GateError(f"{check_id} runs `{check.runs}`, not `{shlex.join(command)}`")
    if check.numbers and list(run.evid.glob(check.numbers[0])):
        raise GateError(f"{check_id}: {check.numbers[0]} is in {run.evid} before the check ran")
    folder = run.evid / "checks"
    folder.mkdir(exist_ok=True)
    stem = folder / f"{len(list(folder.glob('*.log'))) + 1:02d}-{check_id}"
    log = stem.with_suffix(".log")
    print(f"{check_id}  {shlex.join(command)}\n    log: {log}", flush=True)
    record = {"id": check_id, "command": command, "started": now(), "load_before": load()}
    began = time.monotonic()
    # Straight to a file: through a pipe, a process the command leaves behind would hold us here.
    with log.open("xb") as out:
        try:
            code = subprocess.run(
                command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT
            ).returncode
        except OSError as e:
            out.write(f"cannot run {command[0]}: {e}\n".encode())
            code = 127
        except KeyboardInterrupt:
            out.write(b"interrupted\n")
            code = 130
    record |= {
        "exit_code": code,
        "seconds": round(time.monotonic() - began, 1),
        "load_after": load(),
        "log": log.relative_to(run.evid).as_posix(),
        "log_sha256": sha256(log),
    }
    if check.numbers:
        record["numbers"] = [
            p.relative_to(run.evid).as_posix() for p in numbers_of(check, run.evid)
        ]
    text = log.read_text(errors="replace").splitlines()
    record["measured"] = [x.removeprefix("MEASURED ") for x in text if x.startswith("MEASURED ")]
    stem.with_suffix(".json").write_text(json.dumps(record, indent=1) + "\n")
    result = result_of(check, record)
    print("\n".join(f"    | {line}" for line in text[-3 if result == "pass" else -25 :]))
    print(f"    {result}, exit code {code}, {record['seconds']} s", flush=True)
    return 0 if result in ("pass", "measured") else 1


def result_of(check: Check, record: dict) -> str:
    if check.numbers:
        return "measured" if len(record["numbers"]) >= check.numbers[1] else "not measured"
    return "pass" if record["exit_code"] == 0 else "fail"


def read_records(run: OpenRun) -> list[dict]:
    known = {c.id: c for c in run.checks}
    records = []
    for log in sorted((run.evid / "checks").glob("*.log")):
        check = known[log.stem.partition("-")[2]]
        bad = "not measured" if check.numbers else "fail"
        record = {"id": check.id, "kind": check.kind, "result": bad}
        try:
            record |= json.loads(log.with_suffix(".json").read_text())
        except (OSError, ValueError):
            records.append(record | {"why": "started and never finished"})
            continue
        if sha256(log) == record["log_sha256"]:
            record["result"] = result_of(check, record)
        else:
            record["why"] = "its log was changed after the check"
        records.append(record)
    return records


def tree_changes(run: OpenRun) -> tuple[list[str], list[str]]:
    """What changed since env.sh: (not allowed, written by the walk itself)."""
    wrong = []
    head = git("rev-parse", "HEAD").strip()
    if head != run.start["commit"]:
        wrong.append(f"HEAD moved from {run.start['commit']} to {head}")
    status = git("status", "--porcelain", "--no-renames", "--untracked-files=all").splitlines()
    ours = [line for line in status if line[3:].startswith(WRITTEN_BY_THE_WALK)]
    return wrong + [line for line in status if line not in ours], ours


def verdict(run: OpenRun, records: list[dict], changes: list[str]) -> tuple[str, list[str]]:
    failed, unmeasured = [], []
    for check in run.checks:
        results = [r["result"] for r in records if r["id"] == check.id]
        if not results:
            (unmeasured if check.numbers else failed).append(f"{check.id} did not run")
        elif set(results) - {"pass", "measured"}:
            bad = next(r for r in results if r not in ("pass", "measured"))
            (unmeasured if bad == "not measured" else failed).append(f"{check.id}: {bad}")
    failed += [f"the tree changed during the run: {c}" for c in changes]
    if failed:
        return "fail", failed + unmeasured
    return ("incomplete", unmeasured) if unmeasured else ("pass", [])


def physics() -> dict:
    """Until pwrdrive/core computes the digest of SPEC 3.3 (P1): the sources that decide it."""
    listing = git("ls-files", "-s", "--", *PHYSICS)
    mujoco = version("mujoco")
    builds = [int(p.name) for p in (ROOT / "tests/golden").glob("*") if p.name.isdigit()]
    return {
        "digest": hashlib.sha256(f"mujoco {mujoco}\n{listing}".encode()).hexdigest(),
        "of": ["mujoco version", *PHYSICS],
        "mujoco": mujoco,
        "physics_build": max(builds, default=None),
    }


HEAD = '{{\n "gate": "{}",\n "runs": ['
TAIL = "\n ]\n}\n"


def chain(entry: dict) -> str:
    return hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()


def read_ledger(path: Path, gate: str) -> tuple[str, list[dict]]:
    """The file up to where the next entry goes, and its entries. Refuses one that was rewritten."""
    if not path.exists():
        return HEAD.format(gate), []
    text = path.read_text()
    try:
        runs = json.loads(text)["runs"]
        intact = text.startswith(HEAD.format(gate)) and text.endswith(TAIL)
    except (ValueError, KeyError, TypeError):
        runs, intact = [], False
    if not intact:
        raise GateError(f"{path} is not a list of runs of {gate} as close.py writes it")
    before = None
    for entry in runs:
        if entry.get("previous") != before:
            raise GateError(f"{path}: an entry before {entry.get('run_id')} was changed or removed")
        before = chain(entry)
    return text.removesuffix(TAIL), runs


def append(path: Path, gate: str, entry: dict) -> None:
    text, runs = read_ledger(path, gate)
    entry["previous"] = chain(runs[-1]) if runs else None
    block = "\n".join("  " + line for line in json.dumps(entry, indent=1).splitlines())
    path.parent.mkdir(exist_ok=True)
    new = path.with_suffix(".json.new")
    new.write_text(f"{text}{',' if runs else ''}\n{block}{TAIL}")
    new.replace(path)


def unclosed(run: OpenRun) -> list[str]:
    others = (p for p in sorted(run.evid.parent.iterdir()) if p.is_dir() and p != run.evid)
    return [p.name for p in others if not (p / "run.json").exists()]


def close(run: OpenRun, reviewer: str) -> int:
    gate = run.start["gate"]
    ledger = ROOT / "gates" / f"{gate}.json"
    read_ledger(ledger, gate)
    records = read_records(run)
    changes, written = tree_changes(run)
    result, why = verdict(run, records, changes)
    evidence = {
        p.relative_to(run.evid).as_posix(): sha256(p)
        for p in sorted(run.evid.rglob("*"))
        if p.is_file()
    }
    body = {
        "gate": gate,
        "run_id": run.start["run_id"],
        "result": result,
        "why": why,
        "commit": run.start["commit"],
        "physics": physics(),
        "machine": {"id": run.start["machine"], "model": run.start["model"]},
        "started": run.start["started"],
        "closed": now(),
        "load": {"start": run.start["load"], "close": load()},
        "reviewer": reviewer,
        "checks": records,
        "written_by_the_walk": written,
        "evidence": evidence,
    }
    path = run.evid / "run.json"
    with path.open("x") as f:
        f.write(json.dumps(body, indent=1) + "\n")
    measures = {c.id for c in run.checks if c.numbers}
    append(ledger, gate, {
        "run_id": run.start["run_id"],
        "result": result,
        "why": why,
        "commit": run.start["commit"],
        "machine": run.start["machine"],
        "closed": body["closed"],
        "reviewer": reviewer,
        "checks": [f"{r['id']}: {r['result']}" for r in records],
        "measured": {r["id"]: {"exit_code": r.get("exit_code"), "says": r.get("measured", [])}
                     for r in records if r["id"] in measures},
        "unclosed_runs": unclosed(run),
        "evidence": str(run.evid),
        "run_json_sha256": sha256(path),
    })  # fmt: skip
    for r in records:
        print(f"{r['result']:<13} {r['kind']:<8} {r['id']}  exit code {r.get('exit_code')}")
        for line in r.get("measured", []):
            print(f"{'':<13} {line}")
    print(f"\n{gate}: {result.upper()}")
    for reason in why:
        print(f"    {reason}")
    print(f"{path}\nCommit {ledger.relative_to(ROOT)}: env.sh refuses the next run until then.")
    return 0 if result == "pass" else 1


def main(argv: list[str]) -> int:
    command: list[str] = []
    if "--" in argv:
        at = argv.index("--")
        argv, command = argv[:at], argv[at + 1 :]
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--reviewer", default=os.environ.get("PWRDRIVE_REVIEWER") or "not stated")
    sub = parser.add_subparsers(dest="what")
    sub.add_parser("check").add_argument("id")
    args = parser.parse_args(argv)
    if bool(args.what) != bool(command):
        parser.error("use `check ID -- COMMAND...`, or no arguments to close the run")
    run = OpenRun.from_environment()
    return run_check(run, args.id, command) if args.what else close(run, args.reviewer)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except GateError as e:
        print(f"close.py: {e}", file=sys.stderr)
        sys.exit(2)
