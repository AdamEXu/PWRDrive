from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = "scripts/gates/a_base_6.sh"
BASELINE = "tests/golden/replay_metrics_v1.json"
STEM = "2026-08-08_16-55-54"

# What the check promises to watch, written out here so that dropping one from the script shows.
ERRORS = (
    "err.vx.rmse", "err.vy.rmse", "err.speed.rmse", "err.omega.rmse", "err.omega_gyro.rmse",
    "azimuth_deg.rmse", "azimuth_deg.rmse_field_frame", "azimuth_deg.rmse_mod180",
    "azimuth_deg.rmse_mod180_field", "azimuth_deg.rmse_per_module.0",
    "azimuth_deg.rmse_per_module.1", "azimuth_deg.rmse_per_module.2",
    "azimuth_deg.rmse_per_module.3", "azimuth_deg.chassis_yaw_rmse", "bus.rmse",
)  # fmt: skip

UV = """#!/bin/sh
[ "$1 $2" = "run python" ] || exit 64
shift 2
exec "{python}" "$@"
"""

# Plays the numbers that pwrdrive/plays.json of its own tree holds.
STAND_IN = """
import json, sys
from pathlib import Path

plays = json.loads(Path("pwrdrive/plays.json").read_text())
if plays["doc"] is not None:
    Path(sys.argv[sys.argv.index("--json-out") + 1]).write_text(json.dumps(plays["doc"]))
print("the stand-in played")
sys.exit(plays["code"])
"""


def load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class Tree:
    """A checkout, real or cut down, with a `uv` that runs this Python."""

    def __init__(self, root: Path, home: Path):
        self.root, self.home, self.runs = root, home.resolve(), 0
        uv = self.home / "bin" / "uv"
        uv.parent.mkdir(parents=True, exist_ok=True)
        uv.write_text(UV.format(python=sys.executable))
        uv.chmod(0o755)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("GATE", "GIT_"))}
        self.env["PATH"] = f"{uv.parent}{os.pathsep}{os.environ['PATH']}"

    def gate(self, *flags: str, evid: Path | None = None, **env: str) -> tuple[int, str, Path]:
        self.runs += 1
        evid = evid or self.home / f"evid{self.runs}"
        evid.mkdir(exist_ok=True)
        done = subprocess.run(
            [str(self.root / SCRIPT), str(evid), *flags], cwd=self.home, env=self.env | env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600,
        )  # fmt: skip
        return done.returncode, done.stdout, evid / "a_base_6"

    def git(self, *args: str) -> str:
        done = subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
            cwd=self.root, env=self.env, capture_output=True, text=True,
        )  # fmt: skip
        assert done.returncode == 0, done.stderr
        return done.stdout.strip()


def at(node, path: str):
    """The container that holds the last part of `path`, and that part."""
    *way, last = [int(p) if p.isdigit() else p for p in path.split(".")]
    for part in way:
        node = node[part]
    return node, last


def passes(done: tuple[int, str, Path]) -> str:
    code, out, _ = done
    assert code == 0 and out.endswith("a_base_6.sh: PASS\n"), out[out.find("a_base_6.sh: FAIL: ") :]
    return out


def fails(done: tuple[int, str, Path], why: str) -> str:
    code, out, _ = done
    assert code == 1, f"exit code {code}, and it should have failed for: {why}\n{out}"
    assert "a_base_6.sh: PASS" not in out
    assert re.search(why, out.partition("a_base_6.sh: FAIL: ")[2]), f"not for: {why}\n{out}"
    return out


# --- the real log and the real simulator


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    tree = Tree(ROOT, tmp_path_factory.mktemp("real"))
    done = tree.gate()
    written = done[2] / "branch.json"
    return done, json.loads(written.read_text()) if written.exists() else None


def test_the_replay_of_the_real_log_is_no_worse_than_the_baseline(real, p0_fixture):
    done, doc = real
    out = passes(done)
    assert "33 segments scored, " in out
    assert "tolerance: 5 percent worse" in out
    for name in ERRORS:
        assert re.search(rf"^{re.escape(name)} +[\d.]+ +[\d.]+ +[+-][\d.]+%$", out, re.M), name
    assert Path(doc["log"]) == p0_fixture("LOG-REAL-1")
    assert Path(doc["log"]).stem == STEM
    assert doc["pooled"]["top_speed"]["sim"] > 3.5
    assert doc["pooled"]["top_omega"]["sim"] > 6.0


def test_the_baseline_was_captured_from_a22e8e9_with_the_frozen_log_and_labels(p0_fixture):
    baseline = json.loads((ROOT / BASELINE).read_text())
    assert baseline["captured_from"] == "a22e8e98de27ff79005f8f5b8d4996546c975f4e"
    assert re.fullmatch("[0-9a-f]{40}", baseline["equal_on"])
    assert baseline["inputs"] == {
        name: hashlib.sha256(p0_fixture(name).read_bytes()).hexdigest()
        for name in ("LOG-REAL-1", "LOG-REAL-1-LABELS")
    }


def test_the_labels_give_the_segments_docs_sim2d_reported_in_august(real):
    """docs/sim2d.md section 5 was written with the labels that are now lost."""
    doc = real[1]
    kept = [s for s in doc["segments"] if s["metrics"]]
    assert (len(doc["segments"]), len(kept)) == (39, 33)
    assert {s["dropped"] for s in doc["segments"]} == {None, "shorter than 0.5s"}
    eighth = doc["segments"][8]
    assert eighth["t_start"] == pytest.approx(1703.76, abs=0.005)
    assert eighth["metrics"]["duration_s"] == pytest.approx(5.46, abs=0.005)
    assert eighth["metrics"]["top_speed"]["real"] == pytest.approx(1.847, abs=0.0005)
    pooled = doc["pooled"]
    assert pooled["top_speed"]["real"] == pytest.approx(4.124, abs=0.0005)
    assert pooled["top_speed"]["cmd"] == pytest.approx(4.178, abs=0.0005)
    assert pooled["top_omega"]["real"] == pytest.approx(8.868, abs=0.0005)
    assert pooled["top_omega"]["real_gyro"] == pytest.approx(7.751, abs=0.0005)


def test_the_labels_made_again_are_the_frozen_ones(p0_fixture, tmp_path):
    frozen = tomllib.loads((ROOT / "fixtures/manifest.d/logreplay.toml").read_text())["fixture"][0]
    for run in ("first", "second"):
        out = tmp_path / f"{run}.json"
        done = subprocess.run(
            [sys.executable, "scripts/gates/a_base_6.py", "labels", p0_fixture("LOG-REAL-1"), out],
            cwd=ROOT, capture_output=True, text=True,
        )  # fmt: skip
        assert done.returncode == 0, done.stderr
        assert hashlib.sha256(out.read_bytes()).hexdigest() == frozen["sha256"], run


def scaled_grip(tree: Tree, by: float) -> None:
    path = tree.root / "pwrdrive/config/models.py"
    text, count = re.subn(
        r"(?m)^(    wheel_cof: float = )([\d.]+)",
        lambda m: f"{m[1]}{float(m[2]) * by}",
        path.read_text(),
    )
    assert count == 1
    path.write_text(text)


# Measured: 10 percent less grip makes vx 4.0 percent worse, inside the 5 percent. 25 percent less
# makes it 22 percent worse.
@pytest.mark.parametrize(
    ("grip", "flags", "why"),
    [
        (0.90, ["--exact"], r"not within 1e-9: pooled\.err\.vx\.rmse: 0\.\d+ became 0\.\d+"),
        (0.75, [], r"err\.vx\.rmse got worse by more than 5 percent"),
    ],
    ids=["10-percent-exact", "25-percent"],
)
def test_less_grip_in_the_simulator_turns_the_check_red(real, tmp_path, grip, flags, why):
    root = tmp_path / "tree"
    for name in ("pwrdrive", "scripts", "configs", "fixtures", "assets/field"):
        shutil.copytree(ROOT / name, root / name, ignore=shutil.ignore_patterns("__pycache__"))
    baseline = json.loads((ROOT / BASELINE).read_text())
    baseline["result"] = load("a_base_6", "scripts/gates/a_base_6.py").result_of(real[1])
    (root / BASELINE).parent.mkdir(parents=True)
    (root / BASELINE).write_text(json.dumps(baseline))
    tree = Tree(root, tmp_path / "home")
    scaled_grip(tree, grip)
    out = fails(tree.gate(*flags), why)
    was, now = re.search(r"^err\.vx\.rmse +([\d.]+) +([\d.]+)", out, re.M).groups()
    assert float(now) > float(was)


# --- the comparison, on the baseline's own numbers with one thing changed


def with_nan(node):
    if isinstance(node, dict):
        return {k: with_nan(v) for k, v in node.items()}
    if isinstance(node, list):
        return [with_nan(v) for v in node]
    return math.nan if node is None else node


class Toy(Tree):
    def make(self) -> None:
        for name in ("scripts/gates/a_base_6.sh", "scripts/gates/a_base_6.py",
                     "scripts/fixtures.py", BASELINE):  # fmt: skip
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / name, self.root / name)
        shutil.copytree(ROOT / "fixtures", self.root / "fixtures")
        for name, text in {"pwrdrive/__init__.py": "", "scripts/sim/replay.py": STAND_IN}.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        self.play(self.doc())

    def doc(self) -> dict:
        """The baseline's numbers as replay.py writes them."""
        doc = json.loads((ROOT / BASELINE).read_text())["result"]
        for segment in doc["segments"]:
            segment["metrics"] = with_nan(segment["metrics"])
        doc["pooled"] = with_nan(doc["pooled"])
        doc["self_checks"] = [
            {"name": k, "pass": v, "detail": ""} for k, v in doc["self_checks"].items()
        ]
        return doc

    def play(self, doc: dict | None, code: int = 0) -> None:
        text = json.dumps({"doc": doc, "code": code})
        (self.root / "pwrdrive/plays.json").write_text(text)


@pytest.fixture
def toy(tmp_path):
    made = Toy(tmp_path / "toy", tmp_path / "home")
    made.make()
    return made


def scale(doc: dict, path: str, by: float) -> None:
    node, last = at(doc["pooled"], path)
    node[last] *= by


@pytest.mark.parametrize("name", ERRORS)
def test_one_error_metric_over_5_percent_worse_fails_and_just_under_passes(toy, name):
    doc = toy.doc()
    scale(doc, name, 1.049)
    toy.play(doc)
    passes(toy.gate())
    doc = toy.doc()
    scale(doc, name, 1.051)
    toy.play(doc)
    out = fails(toy.gate(), rf"^1 problems\n  {re.escape(name)} got worse by more than 5 percent")
    assert re.search(rf"^{re.escape(name)} .*\+5\.10%$", out, re.M)


def test_an_improvement_of_every_error_metric_passes(toy):
    doc = toy.doc()
    for name in ERRORS:
        scale(doc, name, 0.5)
    toy.play(doc)
    assert passes(toy.gate()).count("-50.00%") == len(ERRORS)


@pytest.mark.parametrize("name", ERRORS)
def test_an_error_metric_that_is_missing_or_not_a_number_or_zero_fails(toy, name):
    for value, why in (
        ("missing", "is missing"),
        (math.nan, "is not a finite number"),
        (-math.inf, "is not a finite number"),
        (0.0, "scored against itself"),
    ):
        doc = toy.doc()
        node, last = at(doc["pooled"], name)
        if value != "missing":
            node[last] = value
        elif isinstance(node, list):
            name_of_list, _, index = name.rpartition(".")
            holder, key = at(doc["pooled"], name_of_list)
            holder[key] = dict(enumerate(node))
            del holder[key][int(index)]
        else:
            del node[last]
        toy.play(doc)
        fails(toy.gate(), rf"{re.escape(name)} .*{why}")


def test_a_replay_that_scored_nothing_fails(toy):
    doc = toy.doc()
    doc["pooled"] = {}
    for segment in doc["segments"]:
        segment["metrics"] = {}
    toy.play(doc)
    out = fails(toy.gate(), "0 segments scored, 33 in the baseline")
    assert "err.vx.rmse is missing" in out


def test_a_lost_or_swapped_or_shortened_segment_fails(toy):
    doc = toy.doc()
    doc["segments"][23] |= {"metrics": {}, "dropped": "robot not enabled for the whole span"}
    toy.play(doc)
    out = fails(toy.gate(), "32 segments scored, 33 in the baseline")
    assert re.search(r"segment 23 at 1790\.3\d* s is not scored any more", out)

    doc = toy.doc()
    doc["segments"][12]["metrics"] = doc["segments"][23]["metrics"]
    doc["segments"][23]["metrics"] = {}
    toy.play(doc)
    out = fails(toy.gate(), r"segment 23 at 1790\.3\d* s is not scored any more")
    assert re.search(r"segment 12 at 1721\.6\d* s was not scored before", out)

    doc = toy.doc()
    assert doc["segments"][23]["metrics"]["n"] == 515
    doc["segments"][23]["metrics"]["n"] = 480
    toy.play(doc)
    fails(toy.gate(), r"segment 23 at 1790\.3\d* s: scored over 480 ticks, 515 in the baseline")

    doc["segments"][23]["metrics"]["n"] = 500
    toy.play(doc)
    passes(toy.gate())


@pytest.mark.parametrize(
    ("where", "path"),
    [
        ("segment", "top_speed.real"),
        ("segment", "top_speed.cmd"),
        ("segment", "top_omega.real_gyro"),
        ("segment", "real.lag_vx_r"),
        ("segment", "ref.wheel_minus_gyro.rmse"),
        ("pooled", "bus.real_min"),
        ("pooled", "bus.phase.cruise.real"),
    ],
)
def test_the_logged_side_of_the_scores_may_not_move(toy, where, path):
    doc = toy.doc()
    node, last = at(doc["pooled"] if where == "pooled" else doc["segments"][4]["metrics"], path)
    node[last] += 1e-6
    toy.play(doc)
    fails(toy.gate(), rf"^1 problems\n.*the log's side moved: {re.escape(path)}: ")


def test_a_failed_or_dropped_self_check_or_another_option_fails(toy):
    doc = toy.doc()
    assert len(doc["self_checks"]) == 8
    doc["self_checks"][4]["pass"] = False
    toy.play(doc)
    fails(toy.gate(), "self-check failed: window rotation is lossless")
    doc = toy.doc()
    del doc["self_checks"][4]
    toy.play(doc)
    fails(toy.gate(), "self_checks: window rotation is lossless.*: missing")
    doc = toy.doc()
    doc["options"]["exclude_brownout"] = False
    toy.play(doc)
    fails(toy.gate(), "options: exclude_brownout: True became False")


def test_a_replay_that_exits_with_an_error_or_writes_nothing_fails(toy):
    toy.play(toy.doc(), code=1)
    out = fails(toy.gate(), r"the replay in \S+ exited 1")
    assert "the stand-in played" in out
    toy.play(None)
    fails(toy.gate(), r"the replay in \S+ exited 0")


@pytest.mark.parametrize("how", ["flag", "gate"])
def test_exact_allows_1e_9_either_way_and_covers_every_number(toy, how):
    flags, env = (["--exact"], {}) if how == "flag" else ([], {"GATE": "G1"})
    toy.play(toy.doc())
    assert "every number within 1e-9" in passes(toy.gate(*flags, **env))

    def moved(path: str, by: float) -> None:
        doc = toy.doc()
        node, last = at(doc, path)
        node[last] += by
        toy.play(doc)

    moved("pooled.err.vx.rmse", 5e-10)
    passes(toy.gate(*flags, **env))
    for path, by in (
        ("pooled.err.vx.rmse", 2e-9),
        ("pooled.err.vx.rmse", -2e-9),
        ("pooled.sim.accel_p95_100ms", 2e-9),
        ("segments.23.metrics.err.vy.max_err", 2e-9),
        ("segments.2.sim_truncated_at", 1),
    ):
        moved(path, by)
        fails(toy.gate(*flags, **env), rf"^1 problems\n  not within 1e-9: {re.escape(path)}: ")
        passes(toy.gate(GATE="G5"))


def test_a_number_that_becomes_nan_fails_the_exact_check(toy):
    doc = toy.doc()
    doc["pooled"]["sim"]["lag_vx_r"] = math.nan
    toy.play(doc)
    fails(toy.gate("--exact"), r"not within 1e-9: pooled\.sim\.lag_vx_r: 0\.\d+ became None")


def test_a_baseline_for_other_inputs_or_none_or_without_a_metric_fails(toy):
    path = toy.root / BASELINE
    good = json.loads(path.read_text())
    other = copy.deepcopy(good)
    other["inputs"]["LOG-REAL-1-LABELS"] = "0" * 64
    path.write_text(json.dumps(other))
    fails(toy.gate(), "input LOG-REAL-1-LABELS: 0+ became [0-9a-f]{64}")
    for value in (None, 0.0):
        hollow = copy.deepcopy(good)
        hollow["result"]["pooled"]["bus"]["rmse"] = value
        path.write_text(json.dumps(hollow))
        fails(toy.gate(), f"bus.rmse: the baseline has no such number: {value}")
    path.unlink()
    fails(toy.gate(), "no baseline at ")


def test_a_missing_or_changed_log_or_label_file_fails(toy, p0_fixture, tmp_path):
    store = tmp_path / "store"
    (store / "logs").mkdir(parents=True)
    fails(toy.gate(PWRDRIVE_FIXTURES=str(store)), "fixture: absent: .*wpilog")
    shutil.copy(p0_fixture("LOG-REAL-1"), store / "logs")
    fails(toy.gate(PWRDRIVE_FIXTURES=str(store)), "fixture: absent: .*labels.json")
    labels = p0_fixture("LOG-REAL-1-LABELS").read_text()
    (store / "logs" / f"{STEM}.labels.json").write_text(labels.replace("1663.681", "1663.701"))
    fails(toy.gate(PWRDRIVE_FIXTURES=str(store)), "fixture: mismatch: .*labels.json")


def test_evidence_is_never_overwritten_and_must_have_a_folder(toy):
    _, _, folder = done = toy.gate()
    passes(done)
    fails(toy.gate(evid=folder.parent), "evidence is never overwritten")
    done = subprocess.run([str(toy.root / SCRIPT), str(toy.home / "nowhere")], env=toy.env,
                          capture_output=True, text=True)  # fmt: skip
    assert done.returncode == 1 and "no evidence folder" in done.stdout


def test_a_simulator_from_another_tree_is_refused(toy):
    (toy.root / "pwrdrive/__init__.py").unlink()
    fails(toy.gate(), r"in \S+/toy, pwrdrive comes from ")


def test_an_unknown_flag_runs_nothing(toy):
    for flags in (["--exactly"], ["--capture", "--exact"]):
        code, out, folder = toy.gate(*flags)
        assert code == 2, out
        assert not folder.exists()


# --- the capture


@pytest.fixture
def repo(toy):
    """A toy whose commit `a22e8e9` plays the baseline, and whose branch has moved on."""
    toy.git("init", "-q")
    toy.git("add", "--all")
    toy.git("commit", "-qm", "the baseline")
    toy.git("branch", "a22e8e9")
    (toy.root / "scripts/later.py").write_text("")
    toy.git("add", "--all")
    toy.git("commit", "-qm", "the branch")
    return toy


def test_capture_writes_what_a22e8e9_and_the_branch_agree_on(repo):
    path = repo.root / BASELINE
    before = json.loads(path.read_text())
    path.unlink()
    done = repo.gate("--capture")
    assert f"wrote {BASELINE}" in passes(done)
    made = json.loads(path.read_text())
    assert made["result"] == before["result"]
    assert made["inputs"] == before["inputs"]
    assert made["captured_from"] == repo.git("rev-parse", "refs/heads/a22e8e9")
    assert made["equal_on"] == repo.git("rev-parse", "HEAD") != made["captured_from"]
    assert {p.name for p in done[2].iterdir()} >= {"export.json", "branch.json"}


def test_capture_refuses_a_branch_that_differs_from_a22e8e9(repo):
    (repo.root / BASELINE).unlink()
    doc = repo.doc()
    node, last = at(doc, "segments.23.metrics.err.vy.rmse")
    node[last] = np.nextafter(node[last], 1.0)
    repo.play(doc)
    fails(repo.gate("--capture"),
          r"a22e8e9 and this branch differ: segments\.23\.metrics\.err\.vy\.rmse")  # fmt: skip
    assert not (repo.root / BASELINE).exists()


def test_a_second_capture_agrees_with_the_first_or_fails_and_never_rewrites_it(repo):
    path = repo.root / BASELINE
    first = path.read_bytes()
    passes(repo.gate("--capture"))
    assert path.read_bytes() == first

    other = json.loads(first)
    other["result"]["pooled"]["err"]["vx"]["rmse"] += 2e-9
    path.write_text(json.dumps(other))
    kept = path.read_bytes()
    fails(repo.gate("--capture"), r"not within 1e-9: pooled\.err\.vx\.rmse")
    assert path.read_bytes() == kept


def test_capture_writes_no_baseline_that_lacks_a_metric(repo):
    (repo.root / BASELINE).unlink()
    doc = repo.doc()
    doc["pooled"]["err"]["vx"]["rmse"] = math.nan
    repo.play(doc)
    repo.git("add", "--all")
    repo.git("commit", "-qm", "both")
    repo.git("branch", "--force", "a22e8e9")
    fails(repo.gate("--capture"), r"err\.vx\.rmse: the baseline has no such number")
    assert not (repo.root / BASELINE).exists()


# --- what the gate cannot see, because it accepts lower errors


def test_the_replay_scores_root_mean_square_differences():
    replay = load("replay", "scripts/sim/replay.py")
    still = np.zeros(4)
    real = {"vx": np.array([1.0, 1.0, 1.0, 1.0]), "vy": still, "omega": still}
    sim = {"vx": np.array([1.0, 1.0, 1.0, 3.0]), "vy": still - 0.5, "omega": still + 2.0}
    err = replay.score(real, real, sim)["err"]
    # Differences 0, 0, 0, 2: the root of their mean square is 1, their mean 0.5.
    assert err["vx"] == {"rmse": 1.0, "max_err": 2.0, "bias": 0.5}
    assert err["vy"] == {"rmse": 0.5, "max_err": 0.5, "bias": -0.5}
    assert err["omega"] == {"rmse": 2.0, "max_err": 2.0, "bias": 2.0}

    bus = replay.bus_stats(np.array([12.0, 10.0]), np.array([12.0, 12.0]), {})
    assert bus["rmse"] == pytest.approx(math.sqrt(2.0), abs=1e-12)
    assert bus["bias"] == -1.0
