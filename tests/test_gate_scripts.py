from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GATES = "scripts/gates"
PASS_CHECKS = ("A-FIX-1", "A-BASE-0", "A-BASE-0b", "A-BASE-1", "A-BASE-3", "A-BASE-6", "A-BASE-7",
               "A-COL-1", "A-BUMP-1")  # fmt: skip
MEASURE_CHECKS = ("A-COL-V", "A-COL-2", "A-RT-0")
VARIABLES = ("GATE", "MACHINE", "RUN_ID", "EVID", "FX")

# The G-P0 block of SPEC 11.7, line by line.
BLOCK = [
    "uv run python scripts/fixtures.py verify --gate G-P0",
    "uv run python scripts/ledger_check.py base-files --baseline a22e8e9 --gate G-P0",
    "scripts/gates/inherited.sh {EVID}",
    "uv run pytest tests/test_golden_session.py --no-skips",
    "uv run python scripts/ledger_check.py run --gate G-P0 --junit {EVID}/junit.xml --jobs 4",
    "scripts/gates/a_base_6.sh {EVID} --capture",
    "uv run python scripts/ledger_mutate.py --tranche 1 --jobs 4",
    "uv run pytest tests/test_protrusion_collision.py --no-skips -k not visible",
    "uv run python scripts/ledger_check.py run --inventory tests/inventory/bump_37.txt"
    " --junit {EVID}/bump.xml",
    "scripts/gates/measure.sh a_col_v {EVID}",
    "scripts/gates/measure.sh a_col_2 {EVID}",
    "scripts/gates/a_rt_0.sh {EVID}",
]

UV = """#!/bin/sh
[ "$1" = run ] || exit 64
shift
tool=$1
shift
case "$tool" in
    python) exec "{python}" "$@" ;;
    pytest) exec "{python}" scripts/standin.py uv run pytest "$@" ;;
esac
exit 64
"""

# Notes how it was called, then does what the test asked of it.
STANDIN = """
import json, os, subprocess, sys, time
from pathlib import Path

called = sys.argv[1:] if sys.argv[0].endswith("standin.py") else ["uv", "run", "python", *sys.argv]
line = " ".join(called)
with open(os.environ["CALLS"], "a") as f:
    f.write(json.dumps(called) + "\\n")
print(f"stand-in: {line}")
for part, what in json.loads(os.environ.get("DO", "{}")).items():
    if part in line:
        if what == "die":
            os.kill(os.getpid(), 9)
        if what == "sleep":
            time.sleep(120)
        if isinstance(what, dict):
            Path(what["write"]).write_text("changed by a check\\n")
        else:
            print("the check found something")
            sys.exit(what)
if "a_rt_0" in line:
    for name in ("box_nowin", "box_win", "cad_nowin", "cad_win"):
        rows = "" if name == os.environ.get("RT0_EMPTY") else "tick,step_ms\\n1,2.0\\n"
        if name != os.environ.get("RT0_LACKS"):
            Path(called[1], f"rt0_m3max_{name}.csv").write_text(rows)
"""

DRAWN = """
import json, os, sys
from pathlib import Path

name, out = sys.argv[1:]
with open(os.environ["CALLS"], "a") as f:
    f.write(json.dumps(["drawn", name]) + "\\n")
numbers = {
    "a_col_v": {"cases": {
        "wall_ram": {"verdict": "FAIL", "drawn": {"peak_mm": 61.5}},
        "wall_rest": {"verdict": "PASS", "drawn": {"peak_mm": 3.0}},
        "rear_ram": {"verdict": "OPEN D2", "drawn": {"peak_mm": 44.0}}}},
    "a_col_2": {"violations": [{"what": "climber"}, {"what": "wheel"}],
                "new_or_worse_than_listed": ["climber left"]},
}[name]
if os.environ.get("DRAWN") == name + " crashes":
    Path(out).write_text(json.dumps(numbers))
    sys.exit("the measurement crashed")
if os.environ.get("DRAWN") == name + " finds nothing":
    numbers = {"cases": {}}
Path(out).write_text(json.dumps(numbers))
"""


def clean_env(**extra: str) -> dict[str, str]:
    ours = ("PYTHONPATH", "PYTEST_", "GIT_", "PWRDRIVE_FIXTURES", "PWRDRIVE_EVIDENCE",
            "PWRDRIVE_REVIEWER", *VARIABLES)  # fmt: skip
    env = {k: v for k, v in os.environ.items() if not k.startswith(ours)}
    return env | {"GIT_CONFIG_GLOBAL": "/dev/null", "PYTHONDONTWRITEBYTECODE": "1"} | extra


def executable(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


class Checkout:
    """A throwaway repo with the real gate scripts and stand-ins for what they run."""

    def __init__(self, home: Path):
        self.home = home.resolve()
        self.root = self.home / "checkout"
        self.bin = self.home / "bin"
        self.evidence = self.home / "evidence"
        self.calls = self.home / "calls"
        self.env = clean_env(
            PATH=f"{self.bin}{os.pathsep}{os.environ['PATH']}",
            PWRDRIVE_FIXTURES=str(self.home / "store"),
            PWRDRIVE_EVIDENCE=str(self.evidence),
            CALLS=str(self.calls),
        )

    def make(self) -> None:
        (self.home / "store").mkdir(parents=True)
        executable(self.bin / "uv", UV.format(python=sys.executable))
        shutil.copytree(ROOT / GATES, self.root / GATES, ignore=lambda *_: ["__pycache__"])
        for name in ("standin", "fixtures", "ledger_check", "ledger_mutate"):
            (self.root / f"scripts/{name}.py").write_text(STANDIN)
        for name in ("inherited", "a_base_6", "a_rt_0"):
            path = f"{GATES}/{name}.sh"
            executable(
                self.root / path, f'#!/bin/sh\nexec uv run python scripts/standin.py {path} "$@"\n'
            )
        files = {
            "tests/collision_drawn.py": DRAWN,
            "tests/ledger_mutations/results/toy.json": "{}\n",
            "tests/golden/1/box/G-TOY.toml": 'id = "G-TOY"\n',
            "pwrdrive/core/sim.py": "GRAVITY = 9.81\n",
            "README.md": "a toy\n",
            ".gitignore": "__pycache__/\n",
        }
        for name, text in files.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        self.git("init", "-q")
        self.commit()

    def git(self, *args: str) -> str:
        who = ("-c", "user.name=t", "-c", "user.email=t@t")
        done = subprocess.run(
            ["git", *who, *args], cwd=self.root, env=self.env, capture_output=True, text=True
        )
        assert done.returncode == 0, done.stderr
        return done.stdout.strip()

    def commit(self) -> str:
        self.git("add", "--all")
        self.git("commit", "-qm", "x")
        return self.git("rev-parse", "HEAD")

    def run(self, *command: str, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            command, cwd=self.root, env=self.env | env, capture_output=True, text=True, timeout=300
        )

    def source(self, gate: str = "G-P0", shell: str = "bash", before: str = "", **env: str):
        """Sources env.sh. Returns its exit code, what a child process then sees, and stderr."""
        done = self.run(
            shell, "-c",
            f"{before}\nsource {GATES}/env.sh {gate}\nprintf 'CODE %s\\n' $?\n"
            "printf 'SHELL [%s]\\n' \"${GATE-}${MACHINE-}${RUN_ID-}${EVID-}${FX-}\"\nenv",
            **env,
        )  # fmt: skip
        out = done.stdout
        assert "CODE " in out, done.stderr
        code = int(re.search(r"^CODE (\d+)$", out, re.M)[1])
        seen = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
        if code:
            assert "SHELL []" in out, "a refusal must not leave a variable of an earlier run"
        return code, {v: seen[v] for v in VARIABLES if v in seen}, done.stderr

    def runs(self) -> list[Path]:
        return sorted(p for p in self.evidence.glob("*/*") if p.is_dir())

    def gate(self, do: dict | None = None, **env: str) -> subprocess.CompletedProcess:
        self.calls.write_text("")
        return self.run(f"{GATES}/g_p0.sh", DO=json.dumps(do or {}), **env)

    def listed(self) -> list[dict]:
        path = self.root / "gates/G-P0.json"
        return json.loads(path.read_text())["runs"] if path.exists() else []


def results(run_json: dict) -> dict[str, str]:
    return {c["id"]: c["result"] for c in run_json["checks"]}


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    made = Checkout(tmp_path_factory.mktemp("gate"))
    made.make()
    return made


@pytest.fixture
def checkout(template, tmp_path):
    shutil.copytree(template.home, tmp_path / "h", symlinks=True)
    copy = Checkout(tmp_path / "h")
    assert copy.git("status", "--porcelain") == ""
    return copy


def run_json(checkout: Checkout) -> dict:
    (folder,) = checkout.runs()
    return json.loads((folder / "run.json").read_text())


# --- env.sh -----------------------------------------------------------------------------


@pytest.mark.parametrize("shell", ["bash", "/bin/bash", "zsh"])
def test_env_sets_the_five_variables_and_a_new_evidence_folder(checkout, shell):
    sha = checkout.git("rev-parse", "HEAD")
    code, seen, err = checkout.source(shell=shell)
    assert code == 0, err
    assert set(seen) == set(VARIABLES)
    assert seen["GATE"] == "G-P0"
    chip = subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
    ).stdout.strip()
    assert seen["MACHINE"] == {"Apple M3 Max": "m3max", "Apple M1 Pro": "m1pro"}[chip]
    assert re.fullmatch(rf"\d{{8}}T\d{{6}}Z-{sha[:7]}-{seen['MACHINE']}", seen["RUN_ID"])
    utc = time.mktime(time.strptime(seen["RUN_ID"][:15], "%Y%m%dT%H%M%S"))
    assert abs(utc - time.mktime(time.gmtime())) < 300
    assert seen["EVID"] == str(checkout.evidence / "G-P0" / seen["RUN_ID"])
    assert seen["FX"] == str(checkout.home / "store")
    assert checkout.runs() == [Path(seen["EVID"])]
    start = json.loads(Path(seen["EVID"], "start.json").read_text())
    assert start["commit"] == sha and len(start["load"]) == 3


def test_evidence_goes_beside_the_fixture_store_unless_told_otherwise(checkout):
    store = checkout.home / "work/fixtures/v1"
    store.mkdir(parents=True)
    code, seen, err = checkout.source(PWRDRIVE_FIXTURES=str(store), PWRDRIVE_EVIDENCE="")
    assert code == 0, err
    assert seen["EVID"] == str(checkout.home / "work/evidence/G-P0" / seen["RUN_ID"])
    assert checkout.runs() == []


DIRT = {
    "changed": "echo '# x' >> pwrdrive/core/sim.py",
    "staged": "echo '# x' >> pwrdrive/core/sim.py; git add pwrdrive",
    "deleted": "rm README.md",
    "untracked": "echo 'x = 1' > tests/conftest.py",
    "untracked, and git told not to say so": "git config status.showUntrackedFiles no;"
    " echo 'x = 1' > tests/conftest.py",
    "changed behind assume-unchanged": "git update-index --assume-unchanged pwrdrive/core/sim.py;"
    " echo '# x' >> pwrdrive/core/sim.py",
    "changed behind skip-worktree": "git update-index --skip-worktree pwrdrive/core/sim.py;"
    " echo '# x' >> pwrdrive/core/sim.py",
}


@pytest.mark.parametrize("shell", ["bash", "zsh"])
@pytest.mark.parametrize("dirt", DIRT)
def test_env_refuses_a_dirty_tree_and_starts_no_run(checkout, dirt, shell):
    assert checkout.run("sh", "-c", DIRT[dirt]).returncode == 0
    before = "export GATE=G1 MACHINE=m3max RUN_ID=old EVID=/old FX=/old"
    code, seen, err = checkout.source(shell=shell, before=before)
    assert code == 1 and seen == {}
    file = {"deleted": "README.md", "untracked": "conftest.py"}.get(dirt.split(",")[0], "sim.py")
    assert "env.sh refuses" in err and file in err
    assert checkout.runs() == []


@pytest.mark.parametrize("shell", ["bash", "zsh"])
def test_env_never_reuses_an_evidence_folder(checkout, shell):
    executable(checkout.bin / "date", '#!/bin/sh\ncase "$*" in *%H%M*) echo 20260101T000000Z;; '
               "*) echo 2026-01-01T00:00:00Z;; esac\n")  # fmt: skip
    code, seen, _ = checkout.source(shell=shell)
    assert code == 0 and seen["RUN_ID"].startswith("20260101T000000Z-")
    first = Path(seen["EVID"])
    (first / "start.json").write_text("the first run's")
    code, seen, err = checkout.source(shell=shell)
    assert code == 1 and seen == {}
    assert "an evidence folder is never reused" in err
    assert checkout.runs() == [first]
    assert (first / "start.json").read_text() == "the first run's"


@pytest.mark.parametrize(
    ("change", "says"),
    [
        ({"gate": "G6"}, "is not a gate"),
        ({"gate": "''"}, "is not a gate"),
        ({"PWRDRIVE_FIXTURES": "/nowhere/store"}, "there is no fixture store at /nowhere/store"),
        ({"PYTEST_ADDOPTS": "-k nothing"}, "PYTEST_ADDOPTS"),
        ({"PYTHONPATH": "/elsewhere"}, "PYTHONPATH"),
        ({"GIT_INDEX_FILE": "/elsewhere"}, "GIT_ variable"),
        ({"before": "cd tests; cp -R ../scripts ."}, "at the root of its own checkout"),
    ],
    ids=["unknown", "none", "store", "addopts", "pythonpath", "git", "folder"],
)
def test_env_refuses_what_would_measure_something_else(checkout, change, says):
    code, seen, err = checkout.source(**change)
    assert code == 1 and seen == {}
    assert says in err
    assert checkout.runs() == []


@pytest.mark.parametrize(
    ("model", "machine"),
    [("Mac15,10", "m3max"), ("MacBookPro18,3", "m1pro"), ("Mac16,1", None), ("", None)],
)
def test_env_names_the_machine_from_its_model_and_refuses_another(checkout, model, machine):
    executable(checkout.bin / "sysctl", f'#!/bin/sh\n[ "$2" = hw.model ] && echo "{model}" '
               "|| echo '{ 1.00 2.00 3.00 }'\n")  # fmt: skip
    code, seen, err = checkout.source()
    assert seen.get("MACHINE") == machine
    assert (code == 0) == (machine is not None)
    assert machine or "neither the M3 Max nor the M1 Pro" in err


@pytest.mark.parametrize("shell", ["bash", "/bin/bash", "zsh"])
def test_env_run_instead_of_sourced_starts_no_run(checkout, shell):
    done = checkout.run(shell, f"{GATES}/env.sh", "G-P0")
    assert done.returncode == 1 and "source it, do not run it" in done.stderr
    assert checkout.runs() == []


# --- the whole gate, with stand-in checks -------------------------------------------------


def test_g_p0_runs_the_block_of_the_spec_in_order_and_passes(checkout):
    done = checkout.gate(PWRDRIVE_REVIEWER="a reviewer")
    assert done.returncode == 0, done.stdout + done.stderr
    run = run_json(checkout)
    evid = str(checkout.runs()[0])
    wanted = [line.replace("{EVID}", evid) for line in BLOCK]
    assert [" ".join(c["command"]) for c in run["checks"]] == wanted
    called = [" ".join(json.loads(x)) for x in checkout.calls.read_text().splitlines()]
    in_the_block = [w for w in wanted if "measure.sh" not in w]
    assert [c for c in called if not c.startswith("drawn")] == in_the_block
    assert [c for c in called if c.startswith("drawn")] == ["drawn a_col_v", "drawn a_col_2"]

    assert run["result"] == "pass" and run["why"] == []
    assert results(run) == dict.fromkeys(PASS_CHECKS, "pass") | dict.fromkeys(
        MEASURE_CHECKS, "measured"
    )
    assert run["commit"] == checkout.git("rev-parse", "HEAD")
    assert run["reviewer"] == "a reviewer"
    assert run["machine"]["id"] in ("m3max", "m1pro")
    assert len(run["load"]["start"]) == len(run["load"]["close"]) == 3
    assert all(len(c["load_before"]) == 3 and c["seconds"] >= 0 for c in run["checks"])


def test_run_json_holds_the_hash_of_every_evidence_file(checkout):
    checkout.gate()
    run = run_json(checkout)
    folder = checkout.runs()[0]
    files = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    assert set(run["evidence"]) == files - {"run.json"}
    assert {"start.json", "a_col_v.json", "a_col_2.json", "rt0_m3max_cad_win.csv"} <= files
    for name, digest in run["evidence"].items():
        assert digest == hashlib.sha256((folder / name).read_bytes()).hexdigest(), name
    (entry,) = checkout.listed()
    listed = hashlib.sha256((folder / "run.json").read_bytes()).hexdigest()
    assert entry["run_json_sha256"] == listed and entry["evidence"] == str(folder)


@pytest.mark.parametrize("failing", PASS_CHECKS)
def test_one_failing_check_fails_the_gate_and_the_others_still_run(checkout, failing):
    part = BLOCK[PASS_CHECKS.index(failing)].split(" {")[0]
    done = checkout.gate({part: 1})
    assert done.returncode == 1
    run = run_json(checkout)
    assert run["result"] == "fail" and run["why"] == [f"{failing}: fail"]
    assert {k: v for k, v in results(run).items() if v not in ("pass", "measured")} == {
        failing: "fail"
    }
    assert len(run["checks"]) == 12
    record = next(c for c in run["checks"] if c["id"] == failing)
    assert record["exit_code"] == 1
    assert "the check found something" in (checkout.runs()[0] / record["log"]).read_text()
    (entry,) = checkout.listed()
    assert entry["result"] == "fail" and f"{failing}: fail" in entry["checks"]


@pytest.mark.parametrize("missing", ["a_base_6.sh", "a_rt_0.sh"])
def test_g_p0_without_a_script_of_another_package_says_so_and_starts_nothing(checkout, missing):
    (checkout.root / GATES / missing).unlink()
    checkout.commit()
    done = checkout.gate()
    assert done.returncode == 1
    assert f"scripts/gates/{missing} is missing" in done.stderr
    assert checkout.runs() == [] and checkout.calls.read_text() == ""


def test_g_p0_refuses_a_dirty_tree(checkout):
    (checkout.root / "README.md").write_text("changed\n")
    done = checkout.gate()
    assert done.returncode == 1 and "the tree is not clean" in done.stderr
    assert checkout.runs() == [] and checkout.calls.read_text() == ""


@pytest.mark.parametrize("sent", [signal.SIGINT, signal.SIGTERM])
def test_an_interrupted_gate_is_closed_as_failed_and_listed(checkout, sent):
    checkout.calls.write_text("")
    # A background job of a shell inherits SIGINT ignored, and bash cannot trap it then.
    gate = subprocess.Popen(
        [f"{GATES}/g_p0.sh"], cwd=checkout.root, start_new_session=True,
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
        env=checkout.env | {"DO": json.dumps({"a_base_6.sh": "sleep"})},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )  # fmt: skip
    try:
        limit = time.monotonic() + 120
        while "a_base_6" not in checkout.calls.read_text():
            assert time.monotonic() < limit and gate.poll() is None
            time.sleep(0.05)
        os.killpg(gate.pid, sent)
        out, _ = gate.communicate(timeout=100)
    finally:
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(gate.pid, signal.SIGKILL)
    assert gate.returncode == 1, out
    assert [e["result"] for e in checkout.listed()] == ["fail"], out
    run = run_json(checkout)
    assert run["result"] == "fail"
    assert results(run)["A-BASE-6"] == "fail" and results(run)["A-BASE-3"] == "pass"
    assert {f"{i} did not run" for i in ("A-BASE-7", "A-COL-1", "A-BUMP-1")} <= set(run["why"])


# --- MEASURE ------------------------------------------------------------------------------


def test_a_failing_measure_does_not_fail_the_gate_and_is_not_hidden(checkout):
    script = checkout.root / GATES / "a_rt_0.sh"
    script.write_text(script.read_text().replace("exec ", "") + "exit 3\n")
    checkout.commit()
    done = checkout.gate()
    assert done.returncode == 0, done.stdout + done.stderr
    run = run_json(checkout)
    record = next(c for c in run["checks"] if c["id"] == "A-RT-0")
    assert (record["kind"], record["result"], record["exit_code"]) == ("MEASURE", "measured", 3)
    (entry,) = checkout.listed()
    assert entry["result"] == "pass"
    assert entry["measured"]["A-RT-0"]["exit_code"] == 3
    assert entry["measured"]["A-COL-V"]["says"] == [
        "a_col_v: 3 cases: 1 FAIL, 1 OPEN D2, 1 PASS",
        "a_col_v: FAIL wall_ram 61.5 mm",
        "a_col_v: OPEN D2 rear_ram 44.0 mm",
    ]
    assert entry["measured"]["A-COL-2"]["says"] == [
        "a_col_2: 2 drawn parts and colliders disagree, 1 not on the known list or worse than"
        " listed",
        "a_col_2: climber left",
    ]
    assert "FAIL wall_ram 61.5 mm" in done.stdout


@pytest.mark.parametrize(
    ("do", "env", "check"),
    [
        ({}, {"DRAWN": "a_col_v crashes"}, "A-COL-V"),
        ({}, {"DRAWN": "a_col_v finds nothing"}, "A-COL-V"),
        ({}, {"DRAWN": "a_col_2 crashes"}, "A-COL-2"),
        ({"a_rt_0.sh": 0}, {}, "A-RT-0"),
        ({}, {"RT0_LACKS": "cad_win"}, "A-RT-0"),
        ({}, {"RT0_EMPTY": "cad_win"}, "A-RT-0"),
    ],
    ids=[
        "a_col_v crashes after writing",
        "no cases",
        "a_col_2 crashes",
        "exits 0, no numbers",
        "one run of four missing",
        "one run of four empty",
    ],
)
def test_a_measure_that_wrote_no_numbers_has_not_run_and_the_gate_does_not_pass(
    checkout, do, env, check
):
    done = checkout.gate(do, **env)
    assert done.returncode == 1
    run = run_json(checkout)
    assert run["result"] == "incomplete" and run["why"] == [f"{check}: not measured"]
    assert {r for i, r in results(run).items() if i in PASS_CHECKS} == {"pass"}
    assert checkout.listed()[0]["result"] == "incomplete"


def test_measure_refuses_an_unknown_name_and_numbers_that_exist(checkout, tmp_path):
    evid = tmp_path / "evid"
    evid.mkdir()
    measure = f"{GATES}/measure.sh"
    assert checkout.run(measure, "a_col_1", str(evid)).returncode == 2
    assert checkout.run(measure, "a_col_v", str(evid / "none")).returncode == 2
    assert checkout.run(measure, "a_col_v", str(evid)).returncode == 0
    (evid / "a_col_v.json").write_text("the first numbers")
    assert checkout.run(measure, "a_col_v", str(evid)).returncode == 2
    assert (evid / "a_col_v.json").read_text() == "the first numbers"


# --- close.py -----------------------------------------------------------------------------


class Run:
    """An open run, driven check by check."""

    def __init__(self, checkout: Checkout):
        code, self.env, err = checkout.source()
        assert code == 0, err
        self.checkout = checkout
        self.evid = Path(self.env["EVID"])

    def close_py(self, *args: str, do: dict | None = None, **env: str):
        return self.checkout.run(
            "uv", "run", "python", f"{GATES}/close.py", *args,
            **self.env | {"DO": json.dumps(do or {})} | env,
        )  # fmt: skip

    def check(self, check_id: str, do: dict | None = None):
        line = BLOCK[[*PASS_CHECKS, *MEASURE_CHECKS].index(check_id)]
        command = line.replace("{EVID}", str(self.evid)).split(" ")
        return self.close_py("check", check_id, "--", *command, do=do)

    def every_check(self, *but: str) -> None:
        for check_id in (*PASS_CHECKS, *MEASURE_CHECKS):
            if check_id not in but:
                assert self.check(check_id).returncode == 0, check_id

    def result(self) -> dict:
        return json.loads((self.evid / "run.json").read_text())


@pytest.fixture
def run(checkout):
    return Run(checkout)


def test_a_check_that_failed_once_stays_failed_when_it_passes_later(run):
    assert run.check("A-BASE-0", do={"base-files": 1}).returncode == 1
    run.every_check()
    assert run.close_py().returncode == 1
    body = run.result()
    assert body["result"] == "fail" and body["why"] == ["A-BASE-0: fail"]
    attempts = [c["result"] for c in body["checks"] if c["id"] == "A-BASE-0"]
    assert attempts == ["fail", "pass"]


def test_a_check_that_dies_or_cannot_start_is_a_failure(run):
    assert run.check("A-BASE-1", do={"test_golden_session": "die"}).returncode == 1
    (run.checkout.root / GATES / "inherited.sh").unlink()
    assert run.check("A-BASE-0b").returncode == 1
    run.close_py()
    found = {c["id"]: (c["result"], c["exit_code"]) for c in run.result()["checks"]}
    assert found == {"A-BASE-1": ("fail", -9), "A-BASE-0b": ("fail", 127)}


def test_a_check_that_was_left_out_or_killed_midway_fails_the_gate(run):
    run.every_check("A-BASE-7", "A-COL-1")
    (run.evid / "checks" / "11-A-COL-1.log").write_text("all good so far\n")
    assert run.close_py().returncode == 1
    assert run.result()["why"] == ["A-BASE-7 did not run", "A-COL-1: fail"]


@pytest.mark.parametrize(
    "args",
    [
        ("check", "A-BASE-0", "--", "true"),
        ("check", "A-BASE-0", "--", "sh", "-c", "uv run python scripts/ledger_check.py base-files"),
        ("check", "A-BASE-0", "--", "uv", "run", "python", "scripts/fixtures.py", "verify"),
        ("check", "A-COL-V", "--", "uv", "run", "python", "scripts/ledger_check.py", "base-files"),
        ("check", "A-NEW-1", "--", "true"),
        ("check", "A-BASE-0"),
        ("check", "A-BASE-0", "--result", "pass"),
    ],
)
def test_no_other_command_and_no_word_can_stand_for_a_check(run, args):
    assert run.close_py(*args).returncode == 2
    assert not list(run.evid.glob("checks/*.log"))
    run.every_check("A-BASE-0")
    assert run.close_py().returncode == 1
    assert run.result()["why"] == ["A-BASE-0 did not run"]


def test_a_log_edited_after_its_check_fails_the_gate(run):
    run.every_check()
    log = next(run.evid.glob("checks/*-A-BASE-3.log"))
    log.write_text("2149 passed\n")
    assert run.close_py().returncode == 1
    assert run.result()["why"] == ["A-BASE-3: fail"]


@pytest.mark.parametrize("change", ["edited", "new file", "commit", "moved out of the results"])
def test_a_tree_that_changed_during_the_run_fails_the_gate(run, change):
    run.every_check()
    root = run.checkout.root
    if change == "new file":
        (root / "tests/conftest.py").write_text("x = 1\n")
    elif change == "moved out of the results":
        run.checkout.git("mv", "tests/ledger_mutations/results/toy.json", "pwrdrive/toy.json")
    else:
        (root / "pwrdrive/core/sim.py").write_text("GRAVITY = 9.7\n")
    if change == "commit":
        run.checkout.commit()
    assert run.close_py().returncode == 1
    body = run.result()
    assert body["result"] == "fail"
    assert len(body["why"]) == 1 and "the tree changed during the run" in body["why"][0]


def test_the_mutation_audit_may_rewrite_its_results_and_the_run_says_so(checkout):
    results_file = "tests/ledger_mutations/results/toy.json"
    done = checkout.gate({"--tranche 1": {"write": results_file}})
    assert done.returncode == 0, done.stdout
    assert run_json(checkout)["written_by_the_walk"] == [f" M {results_file}"]


def test_the_physics_digest_moves_with_the_physics_and_with_nothing_else(run):
    checkout = run.checkout
    physics = ("pwrdrive/core/sim.py", "pwrdrive/config/models.py", "pwrdrive/dynamics/torque.py",
               "pwrdrive/assets/scene.py", "assets/field/rebuilt_2026.toml")  # fmt: skip
    run.close_py()
    digests = [run.result()["physics"]["digest"]]
    for file in ("README.md", "pwrdrive/app/cli.py", *physics):
        (checkout.root / file).parent.mkdir(parents=True, exist_ok=True)
        (checkout.root / file).write_text("G = 9.80\n")
        checkout.commit()
        time.sleep(1.1)
        one = Run(checkout)
        one.close_py()
        digests.append(one.result()["physics"]["digest"])
    assert digests[0] == digests[1] == digests[2]
    assert len(set(digests[2:])) == 1 + len(physics)
    assert all(re.fullmatch("[0-9a-f]{64}", d) for d in digests)


def test_appending_keeps_every_earlier_entry_byte_for_byte(checkout):
    path = checkout.root / "gates/G-P0.json"
    texts, wanted = [], []
    for do in ({"base-files": 1}, {}, {"verify": 1}):
        done = checkout.gate(do)
        wanted.append("fail" if do else "pass")
        assert done.returncode == (1 if do else 0)
        assert [e["result"] for e in checkout.listed()] == wanted
        texts.append(path.read_text())
        checkout.commit()
        time.sleep(1.1)
    for before, after in zip(texts, texts[1:], strict=False):
        assert after.startswith(before.removesuffix("\n ]\n}\n") + ",\n")
    entries = checkout.listed()
    assert [e["run_id"] for e in entries] == [p.name for p in checkout.runs()]
    assert len({e["run_id"] for e in entries}) == 3


@pytest.mark.parametrize("damage", ["a failure turned into a pass", "a removed run", "not a list"])
def test_a_list_whose_earlier_entries_were_changed_is_refused(checkout, damage):
    for do in ({"base-files": 1}, {"base-files": 1}):
        checkout.gate(do)
        checkout.commit()
        time.sleep(1.1)
    path = checkout.root / "gates/G-P0.json"
    text = path.read_text()
    if damage == "a failure turned into a pass":
        text = text.replace('"result": "fail"', '"result": "pass"', 1)
    elif damage == "a removed run":
        first, second = json.loads(text)["runs"]
        body = "\n".join("  " + line for line in json.dumps(second, indent=1).splitlines())
        text = f'{{\n "gate": "G-P0",\n "runs": [\n{body}\n ]\n}}\n'
    else:
        text = "{}\n"
    path.write_text(text)
    checkout.commit()
    done = checkout.gate()
    assert done.returncode != 0 and "gates/G-P0.json" in done.stderr
    assert path.read_text() == text
    assert not (checkout.runs()[-1] / "run.json").exists()


def test_a_closed_run_takes_no_more_checks_and_is_not_closed_twice(run):
    run.close_py()
    first = (run.evid / "run.json").read_bytes()
    for again in (run.check("A-BASE-0"), run.close_py()):
        assert again.returncode == 2 and "is closed" in again.stderr
    assert (run.evid / "run.json").read_bytes() == first
    assert len(run.checkout.listed()) == 1


def test_a_run_that_was_never_closed_is_named_by_the_next_one(run):
    run.check("A-BASE-0", do={"base-files": 1})
    time.sleep(1.1)
    run.checkout.gate()
    assert run.checkout.listed()[-1]["unclosed_runs"] == [run.evid.name]


def test_close_needs_the_variables_of_env_sh_and_the_folder_it_made(run, tmp_path):
    for changed in ({"EVID": ""}, {"GATE": "G1"}, {"RUN_ID": "other"}, {"EVID": str(tmp_path)}):
        done = run.close_py(**changed)
        assert done.returncode == 2 and done.stderr.startswith("close.py: "), changed
    assert not (run.evid / "run.json").exists() and run.checkout.listed() == []


# --- inherited.sh, on the real simulator ----------------------------------------------------

BALLISTICS = "pwrdrive/core/ballistics.py"
GRAVITY, WEAKER = "\nG = 9.81\n", "\nG = 9.80\n"
ACTIVITY = """
from pathlib import Path

import golden_lib as gl
import pwrdrive


def test_g_autostart_fires_its_three_balls_on_the_unmodified_code():
    session = gl.run_session("G-AUTOSTART")
    assert len(session.event_ticks("FIRED")) == 3
    assert not Path(pwrdrive.__file__).with_name("control").joinpath("flightstick.py").exists()
"""


class Branch:
    """This tree's simulator and golden tools with one short session, in a repo that has a22e8e9."""

    def __init__(self, home: Path):
        self.home = home.resolve()
        self.root = self.home / "branch"
        self.bin = self.home / "bin"
        self.evid = self.home / "evid"
        self.env = clean_env(PATH=f"{self.bin}{os.pathsep}{os.environ['PATH']}",
                             TMPDIR=str(self.home))  # fmt: skip

    def make(self) -> None:
        self.evid.mkdir(parents=True)
        executable(self.bin / "uv", UV.format(python=sys.executable))
        skip = shutil.ignore_patterns("__pycache__")
        for name in ("pwrdrive", "configs", "assets/field", GATES):
            shutil.copytree(ROOT / name, self.root / name, ignore=skip)
        for name in ("scripts/golden_capture.py", "tests/golden_lib.py", "tests/conftest.py",
                     "tests/scenarios/golden_autostart.toml", "tests/golden/1/box/G-AUTOSTART.toml",
                     "tests/golden/1/box/G-AUTOSTART.npz", "pyproject.toml"):  # fmt: skip
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / name, self.root / name)
        (self.root / "tests/test_golden_session.py").write_text(ACTIVITY)
        # In the mutation tool's copy there is no .git, and the original has the history.
        history = os.environ.get("LEDGER_MUTATE_ORIGINAL", str(ROOT))
        objects = self.git("rev-parse", "--path-format=absolute", "--git-path", "objects",
                           cwd=Path(history))  # fmt: skip
        self.git("init", "-q")
        (self.root / ".git/objects/info/alternates").write_text(objects + "\n")

    def git(self, *args: str, cwd: Path | None = None, **env: str) -> str:
        done = subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd or self.root,
            env=self.env | env, capture_output=True, text=True,
        )  # fmt: skip
        assert done.returncode == 0, done.stderr
        return done.stdout.strip()

    def edit(self, name: str, old: str, new: str) -> None:
        text = (self.root / name).read_text()
        assert text.count(old) == 1
        (self.root / name).write_text(text.replace(old, new))

    def inherited(self) -> tuple[int, str]:
        done = subprocess.run(
            [f"{GATES}/inherited.sh", str(self.evid)], cwd=self.root, env=self.env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600,
        )  # fmt: skip
        assert not list(self.home.glob("inherited.*")), "it left its export behind"
        return done.returncode, done.stdout


@pytest.fixture(scope="module")
def branch_template(tmp_path_factory):
    made = Branch(tmp_path_factory.mktemp("branch"))
    made.make()
    return made


@pytest.fixture
def branch(branch_template, tmp_path):
    shutil.copytree(branch_template.home, tmp_path / "b", symlinks=True)
    return Branch(tmp_path / "b")


def test_inherited_accepts_a_branch_that_plays_the_session_as_a22e8e9_does(branch):
    # Something the branch has and a22e8e9 has not, which moves nothing.
    assert (branch.root / "pwrdrive/control/flightstick.py").exists()
    code, out = branch.inherited()
    assert code == 0, out
    assert "e4566feea9c8b6f7e064fe5d7f4817a404c73243\tpwrdrive" in out
    for which in ("export", "branch"):
        assert f"{which}: G-AUTOSTART: 0 of 250 ticks differ" in out
    assert "1 passed" in out and out.endswith("inherited.sh: PASS\n")


def test_inherited_fails_on_one_changed_physics_line_in_the_branch(branch):
    branch.edit(BALLISTICS, GRAVITY, WEAKER)
    code, out = branch.inherited()
    assert code == 1, out
    assert "the branch does not reproduce tests/golden" in out and "PASS" not in out
    assert "export: G-AUTOSTART: 0 of 250 ticks differ" in out
    assert "G-AUTOSTART (box): D_state first differs at tick" in out


@pytest.mark.parametrize("file", [BALLISTICS, "configs/battleroom.toml", "conftest.py"])
def test_inherited_refuses_an_export_that_is_not_a22e8e9(branch, file):
    # A tar that tampers with what it unpacked, on the last of its two unpackings.
    executable(branch.bin / "tar", f"""#!/bin/sh
/usr/bin/tar "$@" || exit 1
case "$*" in
    "-x -C "*laid.tar) echo '# x' >> "$3/{file}" ;;
esac
""")  # fmt: skip
    code, out = branch.inherited()
    assert code == 1, out
    assert "the exported tree is not a22e8e9's outside tests/ and scripts/" in out
    assert "ticks differ" not in out


def test_inherited_fails_when_the_baseline_itself_plays_another_session(branch):
    index = {"GIT_INDEX_FILE": str(branch.home / "index")}
    branch.git("read-tree", "a22e8e9", **index)
    changed = branch.home / "ballistics.py"
    text = branch.git("show", f"a22e8e9:{BALLISTICS}") + "\n"
    assert text.count(GRAVITY) == 1
    changed.write_text(text.replace(GRAVITY, WEAKER))
    blob = branch.git("hash-object", "-w", str(changed))
    branch.git("update-index", "--cacheinfo", f"100644,{blob},{BALLISTICS}", **index)
    commit = branch.git("commit-tree", branch.git("write-tree", **index), "-m", "x")
    branch.edit(f"{GATES}/inherited.sh", "BASELINE=a22e8e9", f"BASELINE={commit}")
    code, out = branch.inherited()
    assert code == 1, out
    assert "the export does not reproduce tests/golden" in out
    assert "G-AUTOSTART (box): D_state first differs at tick" in out


@pytest.mark.parametrize("change", ["shortened", "scenario gone", "golden gone", "both gone"])
def test_inherited_refuses_a_session_that_is_not_compared_whole(branch, change):
    scenario = branch.root / "tests/scenarios/golden_autostart.toml"
    if change == "shortened":
        branch.edit("tests/scenarios/golden_autostart.toml", "ticks = 250", "ticks = 200")
    if change in ("scenario gone", "both gone"):
        scenario.unlink()
    if change in ("golden gone", "both gone"):
        (branch.root / "tests/golden/1/box/G-AUTOSTART.toml").unlink()
    code, out = branch.inherited()
    assert code == 1, out
    assert "do not hold the same sessions" in out


def test_inherited_fails_when_a_session_no_longer_does_what_it_is_for(branch):
    branch.edit("tests/test_golden_session.py", "== 3", "== 4")
    code, out = branch.inherited()
    assert code == 1, out
    assert "a session of the export did not do what it is for" in out


def test_inherited_never_writes_over_earlier_evidence(branch):
    (branch.evid / "inherited").mkdir()
    code, out = branch.inherited()
    assert code == 1 and "evidence is never overwritten" in out
    assert list((branch.evid / "inherited").iterdir()) == []
