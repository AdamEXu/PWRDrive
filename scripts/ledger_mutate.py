"""Mutation audit of the parity ledger.

Applies each deliberate regression in tests/ledger_mutations/<package>.toml to a scratch copy of the
tree, runs the tests that claim to notice it, and says whether they did. The tree itself is never
edited; only the results and the audit table are written to it.

    uv run python scripts/ledger_mutate.py --package NAME [--jobs N]
    uv run python scripts/ledger_mutate.py --row GAME-28
    uv run python scripts/ledger_mutate.py --tranche 1 [--list] [--jobs N]
    uv run python scripts/ledger_mutate.py --all --jobs 4 --write-audit
    uv run python scripts/ledger_mutate.py --check-audit

CAUGHT           a listed test failed on an assertion of its own
CAUGHT_BY_CRASH  tests failed, but only by crashing, hanging or not importing: not accepted
SURVIVED         every listed test still passed
INVALID          the old text is not there exactly once, or a listed test does not pass unmutated
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import queue
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MUTATIONS = Path("tests/ledger_mutations")
RESULTS = MUTATIONS / "results"
AUDIT = Path("tests/MUTATION_AUDIT.md")
LEDGER = Path("tests/ledger.toml")

CAUGHT, CRASH, SURVIVED, INVALID = "CAUGHT", "CAUGHT_BY_CRASH", "SURVIVED", "INVALID"

GATE_PHASE = {"G-P0": "P0", "G1": "P1", "G2": "P2", "G3": "P3", "G-DS": "PDS", "G4": "P4",
              "G5": "P5", "G7": "P6", "G8": "P8"}  # fmt: skip
GATE_SAMPLE = 20
GATE_SEED = 4765

NOT_COPIED = {".git", ".venv", ".specs", ".claude", ".pytest_cache", ".ruff_cache"}
FIELDS = ("row", "tests", "file", "old", "new", "breaks")
OPTIONAL = ("why_elsewhere",)

REPORT_ENV = "LEDGER_MUTATE_REPORT"
COPY_ENV = "LEDGER_MUTATE_COPY"
ORIGINAL_ENV = "LEDGER_MUTATE_ORIGINAL"

CHILD_CRASH = re.compile(
    r"^\W*(?:E\s+)?(ImportError|ModuleNotFoundError|NameError|UnboundLocalError|SyntaxError"
    r"|IndentationError|TypeError): ",
    re.MULTILINE,
)


class ToolError(Exception):
    pass


@dataclass(frozen=True)
class Mutation:
    package: str
    row: str
    tests: tuple[str, ...]
    file: str
    old: str
    new: str
    breaks: str
    why_elsewhere: str = ""

    @property
    def key(self) -> str:
        parts = json.dumps([self.row, self.tests, self.file, self.old, self.new])
        return hashlib.sha256(parts.encode()).hexdigest()[:16]


@dataclass
class Run:
    """What pytest did, as the recorder below saw it."""

    seconds: float
    code: int | None
    phases: list[dict] = field(default_factory=list)
    collect_errors: list[str] = field(default_factory=list)
    foreign: list[str] = field(default_factory=list)
    reported: bool = False
    output: str = ""


def _describe(excinfo) -> dict:
    import pytest

    root = Path(os.environ[COPY_ENV])
    where = None
    for entry in excinfo.traceback:
        path = Path(str(entry.path))
        if path.is_relative_to(root):
            source = str(entry.statement).strip().splitlines()
            where = (path.relative_to(root).as_posix(), entry.lineno + 1, source)
    message = excinfo.exconly()
    behaviour = (
        excinfo.errisinstance((AssertionError, pytest.fail.Exception))
        and where is not None
        and where[0].startswith("tests/")
        and Path(where[0]).name != "conftest.py"
        and not CHILD_CRASH.search(message.partition("\n")[2])
    )
    line = ""
    if where:
        line = f"{where[0]}:{where[1]}: {where[2][0] if where[2] else ''}".strip()
    return {
        "behaviour": behaviour,
        "exception": excinfo.typename,
        "message": message[:600],
        "line": line,
    }


class _Recorder:
    def __init__(self, path: str):
        self.path = path
        self.failures: dict[tuple[str, str], dict] = {}
        self.phases: list[dict] = []
        self.collect_errors: list[str] = []

    def pytest_runtest_makereport(self, item, call):
        if call.excinfo is not None:
            self.failures[item.nodeid, call.when] = _describe(call.excinfo)

    def pytest_runtest_logreport(self, report):
        entry = {
            "node": report.nodeid,
            "when": report.when,
            "outcome": report.outcome,
            "known_defect": getattr(report, "known_defect", None),
        }
        if report.outcome == "failed":
            entry |= self.failures.get((report.nodeid, report.when)) or {
                "behaviour": entry["known_defect"] == "passed",
                "exception": "",
                "message": str(report.longrepr)[:600],
                "line": str(report.longrepr).strip().partition("\n")[0],
            }
        self.phases.append(entry)

    def pytest_collectreport(self, report):
        if report.failed:
            text = str(report.longrepr).strip()
            raised = [line for line in text.splitlines() if line.startswith("E  ")] or [text[-300:]]
            self.collect_errors.append(f"{report.nodeid}: {raised[-1].lstrip('E ')}")

    def pytest_sessionfinish(self):
        original = Path(os.environ[ORIGINAL_ENV])
        foreign = []
        for name, module in list(sys.modules.items()):
            path = getattr(module, "__file__", None)
            if not path or not Path(path).is_relative_to(original):
                continue
            if ".venv" not in Path(path).relative_to(original).parts:
                foreign.append(f"{name} ({path})")
        Path(self.path).write_text(
            json.dumps(
                {
                    "phases": self.phases,
                    "collect_errors": self.collect_errors,
                    "foreign": sorted(foreign),
                }
            )
        )


def pytest_configure(config):
    if os.environ.get(REPORT_ENV):
        config.pluginmanager.register(_Recorder(os.environ[REPORT_ENV]), "ledger-mutate-recorder")


def _numba_sources(root: Path) -> set[str]:
    """Every pwrdrive file that a function cached on disk by numba could have compiled in. Numba
    only notices a change in the cached function's own file, not in what it calls or in the
    constants it read."""
    package = root / "pwrdrive"

    def module_files(dotted: str) -> list[Path]:
        parts = dotted.split(".")
        found = [root.joinpath(*parts[:i], "__init__.py") for i in range(1, len(parts) + 1)]
        found.append(root.joinpath(*parts).with_suffix(".py"))
        return [f for f in found if f.is_file()]

    def imported(path: Path) -> Iterable[Path]:
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            return
        here = list(path.relative_to(root).with_suffix("").parts)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = here[: len(here) - node.level] if node.level else []
                stem = ".".join([*base, *([node.module] if node.module else [])])
                names = [stem, *(f"{stem}.{a.name}" for a in node.names)]
            else:
                continue
            for name in names:
                if name.partition(".")[0] == "pwrdrive":
                    yield from module_files(name)

    todo = [f for f in package.rglob("*.py") if "cache=True" in f.read_text(errors="replace")]
    seen = set(todo)
    while todo:
        for path in imported(todo.pop()):
            if path not in seen:
                seen.add(path)
                todo.append(path)
    return {f.relative_to(root).as_posix() for f in seen}


class ScratchCopy:
    def __init__(self, original: Path, home: Path, timeout: float | None):
        self.original = original
        self.home = home
        self.root = home / "tree"
        self.plugin = home / "plugin"
        self.timeout = timeout
        self._runs = 0
        self._clock = int(time.time())
        self._clone()
        self.numba = _numba_sources(self.root)
        self._drop_bytecode()
        self.plugin.mkdir()
        shutil.copy(__file__, self.plugin / "ledger_mutate.py")
        self._check_imports()

    def _clone(self) -> None:
        sources = [p for p in sorted(self.original.iterdir()) if p.name not in NOT_COPIED]
        self.root.mkdir(parents=True)
        if sys.platform == "darwin":
            cmd = ["/bin/cp", "-c", "-R", "-p", *map(str, sources), str(self.root)]
            done = subprocess.run(cmd, capture_output=True, text=True)
            if done.returncode:
                raise ToolError(f"cloning the tree failed: {done.stderr.strip()[-800:]}")
            return
        for path in sources:
            if path.is_dir():
                shutil.copytree(path, self.root / path.name, symlinks=True)
            else:
                shutil.copy2(path, self.root / path.name)

    def _drop_bytecode(self) -> None:
        newest = max(((self.root / f).stat().st_mtime for f in self.numba), default=0.0)
        for cache in list(self.root.rglob("__pycache__")):
            for path in list(cache.iterdir()):
                numba = path.suffix in (".nbi", ".nbc")
                if not numba or path.stat().st_mtime <= newest:
                    path.unlink()

    def env(self, **extra: str) -> dict[str, str]:
        env = dict(os.environ)
        for name in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTHONHOME", "GIT_DIR",
                     "NUMBA_CACHE_DIR"):  # fmt: skip
            env.pop(name, None)
        env.setdefault("SDL_VIDEODRIVER", "dummy")
        env.setdefault("SDL_AUDIODRIVER", "dummy")
        env.setdefault("PWRDRIVE_NO_JOYSTICK", "1")
        env["PYTHONPATH"] = f"{self.root}{os.pathsep}{self.plugin}"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return env | extra

    def _check_imports(self) -> None:
        for cwd in (self.root, self.home):
            done = subprocess.run(
                [sys.executable, "-c", "import pwrdrive; print(pwrdrive.__file__)"],
                cwd=cwd, env=self.env(), capture_output=True, text=True,
            )  # fmt: skip
            got = (done.stdout.strip().splitlines() or [""])[-1]
            if done.returncode or not Path(got).resolve().is_relative_to(self.root.resolve()):
                raise ToolError(
                    f"refusing to run: from {cwd}, `import pwrdrive` gives {got or done.stderr!r},"
                    f" not the scratch copy {self.root}"
                )

    def pytest(self, tests: Iterable[str], limit: float, fresh_numba: bool = False) -> Run:
        self._runs += 1
        report = self.home / f"report-{self._runs}.json"
        log = self.home / f"log-{self._runs}.txt"
        env = self.env(**{REPORT_ENV: str(report), COPY_ENV: str(self.root),
                          ORIGINAL_ENV: str(self.original)})  # fmt: skip
        numba_dir = self.home / f"numba-{self._runs}"
        if fresh_numba:
            env["NUMBA_CACHE_DIR"] = str(numba_dir)
        cmd = [sys.executable, "-m", "pytest", "-q", "-p", "ledger_mutate",
               "-p", "no:cacheprovider", "-o", "addopts="]  # fmt: skip
        conftest = self.root / "tests" / "conftest.py"
        if conftest.is_file() and "--no-skips" in conftest.read_text():
            cmd.append("--no-skips")
        start = time.monotonic()
        with log.open("w") as out:
            proc = subprocess.Popen(
                [*cmd, *tests], cwd=self.root, env=env, stdin=subprocess.DEVNULL,
                stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
            )  # fmt: skip
            code: int | None = None
            try:
                code = proc.wait(timeout=self.timeout or limit)
            except subprocess.TimeoutExpired:
                pass
            finally:
                with suppress(ProcessLookupError, PermissionError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        run = Run(time.monotonic() - start, code, output=log.read_text(errors="replace")[-4000:])
        if report.is_file():
            data = json.loads(report.read_text())
            run.phases, run.collect_errors = data["phases"], data["collect_errors"]
            run.foreign, run.reported = data["foreign"], True
        shutil.rmtree(numba_dir, ignore_errors=True)
        return run

    def write(self, file: str, content: bytes) -> None:
        """Python trusts a .pyc whose source has the same size and the same second of mtime, so
        every write gets a second of its own."""
        path = self.root / file
        path.write_bytes(content)
        self._clock += 2
        os.utime(path, (self._clock, self._clock))


def _phases_of(run: Run, test: str) -> list[dict]:
    return [p for p in run.phases
            if p["node"] == test or p["node"].startswith((f"{test}[", f"{test}::"))]  # fmt: skip


def baseline_problem(run: Run, tests: Iterable[str]) -> str | None:
    if run.foreign:
        return f"the run imported from the original tree: {', '.join(run.foreign[:5])}"
    if run.code is None:
        return f"the unmutated tests did not finish in {run.seconds:.0f} s"
    if run.collect_errors:
        return f"unmutated: {run.collect_errors[0]}"
    for test in tests:
        phases = _phases_of(run, test)
        bad = [p for p in phases if p["outcome"] == "failed"]
        if bad:
            return f"fails unmutated: {test}: {bad[0]['line']} {bad[0]['message'][:300]}"
        ran = [p for p in phases if p["when"] == "call"]
        skipped = [p for p in phases if p["outcome"] == "skipped" and not p["known_defect"]]
        if not ran or skipped:
            return f"does not run unmutated: {test}"
    if run.code != 0 or not run.reported:
        return f"pytest exited {run.code} unmutated: {run.output[-300:]}"
    return None


def judge(run: Run, tests: Iterable[str]) -> tuple[str, dict[str, dict], str]:
    """(result, per test {caught, how, line}, reason)."""
    if run.foreign:
        return INVALID, {}, f"the run imported from the original tree: {', '.join(run.foreign[:5])}"
    per_test: dict[str, dict] = {}
    for test in tests:
        phases = _phases_of(run, test)
        bad = [p for p in phases if p["outcome"] != "passed" and not (
            p["outcome"] == "skipped" and p["known_defect"])]  # fmt: skip
        asserted = [p for p in bad if p.get("behaviour")]
        if asserted:
            first = asserted[0]
            per_test[test] = {"caught": True, "how": first["exception"] or "known defect",
                              "line": first["line"], "message": first["message"]}  # fmt: skip
        elif bad:
            first = bad[0]
            per_test[test] = {"caught": False, "how": f"crash: {first.get('exception', 'skip')}",
                              "line": first.get("line", ""),
                              "message": first.get("message", "")}  # fmt: skip
        elif not any(p["when"] == "call" for p in phases):
            if run.code is None:
                how, message = "crash: timeout", f"killed after {run.seconds:.0f} s"
            elif run.collect_errors:
                how, message = "crash: collection error", run.collect_errors[0]
            else:
                how, message = "crash: did not run", run.output[-600:]
            per_test[test] = {"caught": False, "how": how, "line": "", "message": message}
        else:
            per_test[test] = {"caught": False, "how": "passed", "line": "", "message": ""}
    if any(t["caught"] for t in per_test.values()):
        return CAUGHT, per_test, ""
    crashed = [t for t in per_test.values() if t["how"] != "passed"]
    if crashed:
        return CRASH, per_test, f"{crashed[0]['how']}: {crashed[0]['message'][:300]}"
    if run.code != 0:
        return CRASH, per_test, f"the tests passed but pytest exited {run.code}"
    return SURVIVED, per_test, "every listed test still passes"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _record(m: Mutation, result: str, reason: str, per_test: dict, shas: dict, seconds: float):
    return {
        "key": m.key,
        "row": m.row,
        "file": m.file,
        "breaks": m.breaks,
        "result": result,
        "reason": reason,
        "tests": {
            t: per_test.get(t, {"caught": False, "how": "not run", "line": "", "message": ""})
            for t in m.tests
        },
        "sha256": shas,
        "seconds": round(seconds, 1),
    }


class Auditor:
    def __init__(self, root: Path, jobs: int, timeout: float | None):
        self.root = root
        self.jobs = jobs
        self.timeout = timeout

    def run(self, mutations: list[Mutation]) -> dict[str, dict]:
        """Records by mutation key."""
        # Not at the top: ScratchCopy copies this file alone, as a pytest plugin.
        from ledger_check import ALONE, settle

        records: dict[str, dict] = {}
        timed = [m for m in mutations if any(t.partition("::")[0] in ALONE for t in m.tests)]
        together = [m for m in mutations if m not in timed]
        scratch = tempfile.TemporaryDirectory(prefix="ledger-mutate-", ignore_cleanup_errors=True)
        with scratch as tmp:
            home = Path(tmp).resolve()
            count = min(self.jobs, max(1, len(together)))
            self.copies: queue.Queue[ScratchCopy] = queue.Queue()
            for i in range(count):
                self.copies.put(ScratchCopy(self.root, home / f"copy{i}", self.timeout))
            self._run_group(together, count, records)
            self._run_group(timed, 1, records, before_each=settle)
        return {m.key: records[m.key] for m in mutations}

    def _run_group(self, mutations, workers: int, records, before_each=lambda: None) -> None:
        def baseline(tests):
            before_each()
            return self._baseline(tests)

        def mutate(job):
            before_each()
            return self._mutate(job)

        groups = list(dict.fromkeys(m.tests for m in mutations))
        with ThreadPoolExecutor(workers) as pool:
            baselines = dict(zip(groups, pool.map(baseline, groups), strict=True))
            jobs = [(m, baselines[m.tests]) for m in mutations]
            for m, record in zip(mutations, pool.map(mutate, jobs), strict=True):
                records[m.key] = record
                self._print(record)

    def _baseline(self, tests: tuple[str, ...]) -> tuple[str | None, float]:
        copy = self.copies.get()
        try:
            run = copy.pytest(tests, limit=3600)
        finally:
            self.copies.put(copy)
        return baseline_problem(run, tests), run.seconds

    def _mutate(self, job: tuple[Mutation, tuple[str | None, float]]) -> dict:
        m, (problem, base_seconds) = job
        copy = self.copies.get()
        try:
            shas = {}
            for path in sorted({t.partition("::")[0] for t in m.tests} | {m.file}):
                with suppress(OSError):
                    shas[path] = _sha((copy.root / path).read_bytes())
            if problem:
                return _record(m, INVALID, problem, {}, shas, base_seconds)
            target = (copy.root / m.file).resolve()
            if not target.is_relative_to(copy.root) or not target.is_file():
                return _record(m, INVALID, f"no such file: {m.file}", {}, shas, 0.0)
            original = target.read_bytes()
            text = original.decode()
            found = text.count(m.old)
            if found != 1:
                return _record(m, INVALID, f"old text found {found} times, not once", {}, shas, 0.0)
            data_file = target.suffix != ".py" and not m.file.startswith("tests/")
            fresh = m.file in copy.numba or data_file
            limit = max(300.0, 6 * base_seconds + 60) + (1800 if fresh and copy.numba else 0)
            try:
                copy.write(m.file, text.replace(m.old, m.new).encode())
                run = copy.pytest(m.tests, limit, fresh_numba=fresh)
            finally:
                copy.write(m.file, original)
            result, per_test, reason = judge(run, m.tests)
            return _record(m, result, reason, per_test, shas, run.seconds)
        finally:
            self.copies.put(copy)

    @staticmethod
    def _print(record: dict) -> None:
        print(f"{record['result']:<16}{record['row']:<9}{record['file']}: {record['breaks']}")
        if record["reason"]:
            print(f"                {record['reason']}")
        for test, r in record["tests"].items():
            if r["how"] != "not run":
                mark = "caught by" if r["caught"] else r["how"]
                print(f"                {mark} {test}  {r['line']}")
        sys.stdout.flush()


def load_package(root: Path, package: str) -> list[Mutation]:
    path = root / MUTATIONS / f"{package}.toml"
    if not path.is_file():
        raise ToolError(f"no such package: {path}")
    try:
        entries = tomllib.loads(path.read_text()).get("mutation", [])
    except tomllib.TOMLDecodeError as e:
        raise ToolError(f"{path}: {e}") from e
    out: dict[str, Mutation] = {}
    for i, entry in enumerate(entries, 1):
        missing = [f for f in FIELDS if f not in entry]
        extra = sorted(set(entry) - set(FIELDS) - set(OPTIONAL))
        if missing or extra:
            raise ToolError(f"{path} entry {i}: missing {missing}, unknown {extra}")
        if not entry["tests"] or any("::" not in t for t in entry["tests"]):
            raise ToolError(f"{path} entry {i}: tests must be a list of test ids")
        if not entry["breaks"].strip() or entry["old"] == entry["new"] or not entry["old"]:
            raise ToolError(f"{path} entry {i}: needs `breaks`, and `old` that differs from `new`")
        m = Mutation(package=package, **{**entry, "tests": tuple(entry["tests"])})
        if m.key in out:
            raise ToolError(f"{path} entry {i}: the same mutation twice")
        out[m.key] = m
    return list(out.values())


def packages(root: Path) -> list[str]:
    return sorted(p.stem for p in (root / MUTATIONS).glob("*.toml"))


def load_results(root: Path, package: str) -> dict[str, dict]:
    path = root / RESULTS / f"{package}.json"
    if not path.is_file():
        return {}
    return {r["key"]: r for r in json.loads(path.read_text())["mutations"]}


def save_results(root: Path, package: str, records: dict[str, dict]) -> None:
    known = [m.key for m in load_package(root, package)]
    path = root / RESULTS / f"{package}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {"package": package, "mutations": [records[k] for k in known if k in records]}
    path.write_text(json.dumps(body, indent=1) + "\n")


def never_catch(mutations: list[Mutation], records: dict[str, dict]) -> list[str]:
    listed = dict.fromkeys(t for m in mutations for t in m.tests)
    for m in mutations:
        for test, r in records.get(m.key, {"tests": {}})["tests"].items():
            if r["caught"]:
                listed.pop(test, None)
    return list(listed)


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def audit_text(root: Path) -> str:
    lines = [
        "# Mutation audit",
        "",
        "Generated by `scripts/ledger_mutate.py --write-audit` from the results in",
        "`tests/ledger_mutations/results/`. Do not edit. `--check-audit` fails when a result is",
        "older than its test or its product file.",
    ]
    for package in packages(root):
        records = load_results(root, package)
        mutations = load_package(root, package)
        lines += ["", f"## {package}", "",
                  "| Test | Row | What the mutation breaks | Caught | Failing assertion |",
                  "|---|---|---|---|---|"]  # fmt: skip
        for test in dict.fromkeys(t for m in mutations for t in m.tests):
            for m in mutations:
                if test not in m.tests:
                    continue
                r = records.get(m.key)
                got = r["tests"][test] if r else {"caught": False, "how": "not run", "line": ""}
                caught = "yes" if got["caught"] else f"no ({got['how']})"
                cells = [f"`{test}`", m.row, m.breaks, caught,
                         f"`{got['line']}`" if got["line"] else ""]  # fmt: skip
                lines.append("| " + " | ".join(_cell(c) for c in cells) + " |")
    lines += ["", "## Mutations outside their row's `impl`", "", "| Row | File | Why there |",
              "|---|---|---|"]  # fmt: skip
    rows = load_rows(root)
    for m in elsewhere(rows, every_mutation(root)):
        cells = [m.row, f"`{m.file}`", m.why_elsewhere or "NOT JUSTIFIED"]
        lines.append("| " + " | ".join(_cell(c) for c in cells) + " |")
    return "\n".join(lines) + "\n"


def audit_problems(root: Path) -> list[str]:
    problems = target_problems(load_rows(root), every_mutation(root))
    now: dict[str, str | None] = {}
    for package in packages(root):
        records = load_results(root, package)
        mutations = load_package(root, package)
        for m in mutations:
            name = f"{package} {m.row} {m.file} ({m.breaks})"
            r = records.get(m.key)
            if r is None:
                problems.append(f"no result: {name}")
                continue
            if r["result"] != CAUGHT:
                problems.append(f"{r['result']}: {name}")
            for file, sha in r["sha256"].items():
                if file not in now:
                    path = root / file
                    now[file] = _sha(path.read_bytes()) if path.is_file() else None
                if now[file] != sha:
                    problems.append(f"stale, {file} changed since: {name}")
        for key in set(records) - {m.key for m in mutations}:
            problems.append(f"result without a mutation: {package} {records[key]['row']} {key}")
        problems += [f"catches no mutation: {t}" for t in never_catch(mutations, records)]
    path = root / AUDIT
    if not path.is_file() or path.read_text() != audit_text(root):
        problems.append(f"{AUDIT} is not what --write-audit would write")
    return problems


def load_ledger(root: Path) -> dict:
    path = root / LEDGER
    if not path.is_file():
        raise ToolError(f"no ledger: {path}")
    return tomllib.loads(path.read_text())


def load_rows(root: Path) -> dict[str, dict]:
    return {row["id"]: row for row in load_ledger(root)["row"]}


def every_mutation(root: Path) -> list[Mutation]:
    return [m for p in packages(root) for m in load_package(root, p)]


def files_of(row: dict, *lists: str) -> set[str]:
    return {f.partition(":")[0] for name in lists for f in row.get(name, [])}


def elsewhere(rows: dict[str, dict], mutations: list[Mutation]) -> list[Mutation]:
    return [m for m in mutations if m.row in rows and m.file not in files_of(rows[m.row], "impl")]


def target_problems(rows: dict[str, dict], mutations: list[Mutation]) -> list[str]:
    unknown = [f"no such ledger row: {m.row} ({m.package}: {m.breaks})" for m in mutations
               if m.row != "-" and m.row not in rows]  # fmt: skip
    return unknown + [
        f"not in the row's impl, and no why_elsewhere: {m.row} {m.file} ({m.package}: {m.breaks})"
        for m in elsewhere(rows, mutations) if not m.why_elsewhere.strip()
    ]  # fmt: skip


def membership(ledger: dict) -> tuple[dict[int, list[str]], dict[str, int]]:
    """The rows of each tranche by SPEC section 9 rule 2, and their counts."""
    exposed = set(ledger["first_edit"]) | set(ledger["inherited"])
    out: dict[int, list[str]] = {1: [], 2: []}
    waiting = []
    for row in ledger["row"]:
        if row["class"] not in ("EXISTING", "NEW"):
            continue
        new = row.get("new", [])
        late = [n for n in new if n.get("kind", "baseline") == "baseline"
                and n["due"] not in ("P0", "unedited")]  # fmt: skip
        if late:
            waiting.append(row["id"])
        in_first = files_of(row, "impl", "byte") & exposed or any(n["due"] == "P0" for n in new)
        out[1 if in_first and not late else 2].append(row["id"])
    counted = {"tranche_1": len(out[1]), "tranche_2": len(out[2]),
               "tranche_2_files_never_edited": len(out[2]) - len(waiting),
               "tranche_2_baseline_test_due_P1": len(waiting)}  # fmt: skip
    return out, counted


def tranches(ledger: dict) -> dict[int, list[str]]:
    rows, counted = membership(ledger)
    if counted != (stated := ledger["meta"]["mutation_tranches"]):
        raise ToolError(f"[meta.mutation_tranches] says {stated}, the rows give {counted}")
    return rows


def unaudited(ledger: dict, rows: Iterable[dict], mutations: list[Mutation]) -> list[str]:
    """Rows for which no mutation runs a test of the row."""
    tested: dict[str, set[str]] = {}
    for m in mutations:
        tested.setdefault(m.row, set()).update(t.partition("[")[0] for t in m.tests)
    problems = []
    for row in rows:
        tests = [*row.get("existing", []), *(n["id"] for n in row.get("new", [])),
                 *ledger.get("audit_tests", {}).get(row["id"], [])]  # fmt: skip
        nodes = {t.partition("[")[0] for t in tests if "::" in t}
        got = tested.get(row["id"])
        if got is None:
            problems.append(f"no mutation: {row['id']}")
        elif nodes and not got & nodes:
            problems.append(f"no mutation runs a test of the row: {row['id']}")
    return problems


def select_for_tranche(root: Path, number: int) -> tuple[list[Mutation], list[str]]:
    ledger = load_ledger(root)
    members = set(tranches(ledger)[number])
    chosen = [m for m in every_mutation(root) if m.row in members]
    rows = [r for r in ledger["row"] if r["id"] in members]
    return chosen, unaudited(ledger, rows, chosen)


def select_for_gate(root: Path, gate: str, since: str | None) -> tuple[list[Mutation], str, list]:
    phase = GATE_PHASE.get(gate)
    if phase is None:
        raise ToolError(f"unknown gate {gate}; one of {', '.join(GATE_PHASE)}")
    ledger = load_ledger(root)
    edited = {f for f, p in ledger["first_edit"].items() if p == phase}
    if since:
        diff = subprocess.run(
            ["git", "diff", "--name-only", since], cwd=root, capture_output=True, text=True
        )
        if diff.returncode:
            raise ToolError(f"git diff {since}: {diff.stderr.strip()}")
        edited |= set(diff.stdout.split())
    touched = {
        row["id"]
        for row in ledger["row"]
        if row["class"] in ("EXISTING", "NEW") and files_of(row, "impl", "byte") & edited
    }
    features = {n["id"]: row["id"] for row in ledger["row"] for n in row.get("new", [])
                if n.get("kind") == "feature" and n["due"] == phase}  # fmt: skip
    touched |= set(features.values())
    every = every_mutation(root)
    rows = {m.row for m in every if m.row != "-"}
    chosen = (touched & rows) | {m.row for m in every if m.row != "-" and m.file in edited}
    rest = sorted(rows - chosen)
    drawn = random.Random(f"{GATE_SEED}:{gate}").sample(rest, min(GATE_SAMPLE, len(rest)))
    why = (f"{gate}: {len(chosen)} rows whose files phase {phase} edits, plus {len(drawn)} drawn"
           f" from the other {len(rest)}: {' '.join(sorted(drawn))}")  # fmt: skip
    problems = unaudited(ledger, [r for r in ledger["row"] if r["id"] in touched], every)
    caught = {t.partition("[")[0] for m in every for t in m.tests}
    problems += [f"no mutation runs the feature test: {row} {test}"
                 for test, row in features.items() if test not in caught]  # fmt: skip
    wanted = chosen | set(drawn)
    return [m for m in every if m.row in wanted], why, problems


def _jobs(text: str) -> int:
    n = int(text)
    if not 1 <= n <= 4:
        raise argparse.ArgumentTypeError("1 to 4")
    return n


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Mutation audit of the parity ledger.")
    add = p.add_argument
    add("--package", help="run tests/ledger_mutations/NAME.toml")
    add("--all", action="store_true", help="run every package")
    add("--row", help="run only this ledger row (of --package, or of every package)")
    add("--tranche", type=int, choices=(1, 2), help="rows due before G-P0 (1) or before G1 (2)")
    add("--list", action="store_true", help="name what is missing or wrong, run nothing")
    add("--gate", help="rows whose files the gate's phase edits, plus 20 by a fixed seed")
    add("--since", help="with --gate: also rows whose files differ from this git revision")
    add("--jobs", type=_jobs, default=1, help="scratch copies at once, 1 to 4 (default 1)")
    add("--write-audit", action="store_true", help="write tests/MUTATION_AUDIT.md")
    add("--check-audit", action="store_true", help="fail on missing or stale results")
    add("--timeout", type=float, help="seconds per pytest run (default from the baseline)")
    add("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    root = args.root.resolve()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    if not (args.package or args.all or args.row or args.gate or args.tranche or args.write_audit
            or args.check_audit):  # fmt: skip
        parser.error("nothing to do")

    mutations: list[Mutation] = []
    problems: list[str] = []
    if args.tranche:
        mutations, problems = select_for_tranche(root, args.tranche)
        members = tranches(load_ledger(root))[args.tranche]
        print(f"tranche {args.tranche}: {len(members)} rows as the ledger says, {len(mutations)}"
              f" mutations, {len(problems)} rows not audited")  # fmt: skip
    elif args.gate:
        mutations, why, problems = select_for_gate(root, args.gate, args.since)
        print(why)
    elif args.package or args.all or args.row:
        names = [args.package] if args.package else packages(root)
        mutations = [m for n in names for m in load_package(root, n)]
        if args.row:
            mutations = [m for m in mutations if m.row == args.row]

    if mutations:
        problems += target_problems(load_rows(root), mutations)
    print("".join(f"{p}\n" for p in problems), end="", flush=True)
    ok = not problems
    if args.list:
        return 0 if ok else 1
    if args.package or args.all or args.row or args.gate or args.tranche:
        if not mutations:
            print("no mutation selected")
            return 1
        records = Auditor(root, args.jobs, args.timeout).run(mutations)
        for package in dict.fromkeys(m.package for m in mutations):
            merged = load_results(root, package) | {
                m.key: records[m.key] for m in mutations if m.package == package
            }
            save_results(root, package, merged)
        counts = dict.fromkeys((CAUGHT, CRASH, SURVIVED, INVALID), 0)
        for r in records.values():
            counts[r["result"]] += 1
        print(f"{len(records)} mutations: " + ", ".join(f"{n} {k}" for k, n in counts.items()))
        idle = [] if args.row or args.gate or args.tranche else never_catch(mutations, records)
        for test in idle:
            print(f"catches no mutation: {test}")
        ok = ok and counts[CAUGHT] == len(records) and not idle

    if args.write_audit:
        (root / AUDIT).write_text(audit_text(root))
        print(f"wrote {AUDIT}")
    if args.check_audit:
        problems = audit_problems(root)
        print("\n".join(problems) or "audit is complete and current")
        ok = ok and not problems
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ToolError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)
