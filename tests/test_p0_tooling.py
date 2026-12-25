from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import tomllib
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

FAKE_SIM = """
    from types import SimpleNamespace

    class Sim:
        def __init__(self, config, visual=None):
            self.model = SimpleNamespace(nmesh=0 if visual is None else 218)

        def reset(self, seed):
            return seed

        def step(self, controls):
            return controls
"""


def tool(name: str):
    if str(ROOT / "scripts") not in sys.path:
        sys.path.append(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(f"p0_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


TOY_LEDGER = """
[first_edit]
[inherited]
[[row]]
id = "R-1"
class = "EXISTING"
impl = ["pwrdrive/calc.py:1", "pwrdrive/gains.py:1"]
"""


class Project:
    """A throwaway repo with this repo's conftest and tools."""

    def __init__(self, root: Path, files: dict[str, str] | None = None):
        self.root = root.resolve()
        self.write({"pyproject.toml": '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n',
                    "pwrdrive/__init__.py": "", "pwrdrive/core/__init__.py": "",
                    "pwrdrive/core/sim.py": FAKE_SIM, "tests/ledger.toml": TOY_LEDGER})  # fmt: skip
        self.write(files or {})
        for name in ("tests/conftest.py", "scripts/ledger_mutate.py", "scripts/ledger_check.py",
                     "scripts/fixtures.py"):  # fmt: skip
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / name, self.root / name)

    def write(self, files: dict[str, str]) -> None:
        for name, text in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(textwrap.dedent(text))

    def run(self, *args: str, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, *args], cwd=self.root, capture_output=True, text=True, timeout=300,
            env=dict(os.environ, PYTHONPATH=str(self.root), COLUMNS="500", **env),
        )  # fmt: skip

    def pytest(self, *args: str) -> subprocess.CompletedProcess:
        return self.run("-m", "pytest", "-q", "-rA", "-p", "no:cacheprovider", *args)

    def digests(self) -> dict[str, str]:
        return {p.relative_to(self.root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in self.root.rglob("*") if p.is_file()}  # fmt: skip


def outcomes(done: subprocess.CompletedProcess) -> dict[str, str]:
    lines = re.findall(
        r"^(PASSED|FAILED|ERROR|XFAIL|XPASS) tests/\w+\.py(?:::(\S+))?", done.stdout, re.MULTILINE
    )
    return {test or "module": outcome for outcome, test in lines}


def defect(node: str, assertion: str = "speed was 3", item: str = 'design_item = "F-X"') -> str:
    return f'[[defect]]\nnode = "{node}"\n{item}\nassertion = "{assertion}"\nwhy = "not fixed"\n'


SKIPS = {
    "tests/test_skips.py": """
        import pytest

        @pytest.fixture
        def absent():
            pytest.skip("no asset")

        def test_plain():
            pytest.skip("no asset")

        @pytest.mark.skipif(True, reason="no asset")
        def test_marked():
            pass

        def test_fixture(absent):
            pass

        @pytest.mark.parametrize("x", [])
        def test_empty(x):
            pass

        def test_runs():
            pass
    """,
    "tests/test_module_mark.py": """
        import pytest
        pytestmark = pytest.mark.skipif(True, reason="no asset")

        def test_module_mark():
            pass
    """,
    "tests/test_import.py": """
        import pytest
        pytest.importorskip("a_module_nobody_has")

        def test_never_collected():
            pass
    """,
}


def test_no_skips_turns_every_kind_of_skip_into_a_failure(tmp_path):
    project = Project(tmp_path, SKIPS)
    control = project.pytest()
    assert control.returncode == 0, control.stdout
    assert "1 passed, 6 skipped" in control.stdout

    done = project.pytest("--no-skips", "--continue-on-collection-errors")
    got = outcomes(done)
    assert got.pop("test_runs") == "PASSED"
    assert set(got) == {"module", "test_plain", "test_marked", "test_fixture", "test_empty[NOTSET]",
                        "test_module_mark"}  # fmt: skip
    assert set(got.values()) <= {"FAILED", "ERROR"}, got
    assert "no asset" in done.stdout and "a_module_nobody_has" in done.stdout
    assert done.returncode == 1


def test_a_skipped_module_alone_fails_a_gate_run(tmp_path):
    project = Project(tmp_path, {"tests/test_import.py": SKIPS["tests/test_import.py"]})
    assert project.pytest("--no-skips").returncode == 2
    assert project.pytest("tests/test_import.py").returncode in (0, 5)


def test_no_skips_refuses_every_xfail_outside_the_list(tmp_path):
    project = Project(tmp_path, {"tests/test_x.py": """
        import pytest

        @pytest.mark.xfail
        def test_marked_and_failing():
            assert False

        @pytest.mark.xfail
        def test_marked_and_passing():
            pass

        @pytest.mark.xfail(False, reason="not on this machine")
        def test_marked_but_not_applied():
            pass

        def test_called():
            pytest.xfail("by hand")

        def test_marked_while_running(request):
            request.node.add_marker(pytest.mark.xfail)
            assert False

        def test_marked_while_running_and_passing(request):
            request.node.add_marker(pytest.mark.xfail)
    """})  # fmt: skip
    assert project.pytest().returncode == 0
    done = project.pytest("--no-skips")
    got = outcomes(done)
    assert len(got) == 6 and set(got.values()) <= {"FAILED", "ERROR"}, got
    assert done.returncode == 1


DEFECT_TESTS = """
    import pytest

    @pytest.fixture
    def broken():
        assert False, "speed was 3"

    def test_as_listed():
        assert 3 == 5, "speed was 3"

    def test_passes():
        pass

    def test_other_message():
        assert 3 == 5, "height was 3"

    def test_crashes():
        raise ValueError("speed was 3")

    def test_skips():
        pytest.skip("speed was 3")

    def test_breaks_before_it_starts(broken):
        pass
"""


def test_a_known_defect_failing_as_listed_is_xfailed_and_names_its_design_item(tmp_path):
    node = "tests/test_d.py::test_as_listed"
    project = Project(
        tmp_path, {"tests/test_d.py": DEFECT_TESTS, "tests/known_defects/a.toml": defect(node)}
    )
    assert outcomes(project.pytest(node, "--no-skips")) == {"test_as_listed": "XFAIL"}
    done = project.pytest(node, "--no-skips", "--junit-xml=j.xml")
    assert done.returncode == 0
    assert "F-X: not fixed" in done.stdout
    props = [(p.get("name"), p.get("value"))
             for p in ET.parse(tmp_path / "j.xml").iter("property")]  # fmt: skip
    assert ("known_defect", "F-X") in props


@pytest.mark.parametrize(
    "test", ["passes", "other_message", "crashes", "skips", "breaks_before_it_starts"]
)
def test_a_known_defect_that_does_not_fail_as_listed_breaks_the_run(tmp_path, test):
    node = f"tests/test_d.py::test_{test}"
    project = Project(
        tmp_path, {"tests/test_d.py": DEFECT_TESTS, "tests/known_defects/a.toml": defect(node)}
    )
    done = project.pytest(node)
    assert outcomes(done).get(f"test_{test}") in ("FAILED", "ERROR"), done.stdout
    assert done.returncode == 1
    assert "known defect F-X" in done.stdout


@pytest.mark.parametrize(
    ("entry", "says"),
    [
        (defect("tests/test_d.py::test_as_listed", item=""), "design_item"),
        (defect("tests/test_d.py::test_gone"), "no such test: tests/test_d.py::test_gone"),
        (defect("tests/test_gone.py::test_x"), "no such test: tests/test_gone.py::test_x"),
        (defect("tests/test_d.py::test_as_listed") * 2, "listed twice"),
    ],
    ids=["no_design_item", "gone_test", "gone_file", "twice"],
)
def test_a_bad_entry_in_the_defect_list_stops_the_run(tmp_path, entry, says):
    project = Project(
        tmp_path, {"tests/test_d.py": DEFECT_TESTS, "tests/known_defects/a.toml": entry}
    )
    done = project.pytest()
    assert done.returncode == 4
    assert says in done.stderr


BUILDS = """
    import functools

    import pytest

    @functools.cache
    def shared():
        from pwrdrive.core.sim import Sim
        return Sim(None, visual="cad")

    @pytest.fixture(scope="session")
    def box():
        from pwrdrive.core.sim import Sim
        return Sim(None)

    @pytest.fixture(scope="module")
    def cad():
        from pwrdrive.core.sim import Sim
        return Sim(None, visual="cad")

    @pytest.fixture
    def through(cad):
        return cad

    @pytest.mark.build("box")
    def test_box_first(box): pass

    @pytest.mark.build("box")
    def test_box_again(box): pass

    @pytest.mark.build("cad")
    def test_cad_first(cad): pass

    @pytest.mark.build("cad")
    def test_cad_through_another_fixture(through): pass

    @pytest.mark.build("box", "cad")
    def test_both(box, cad): pass

    def test_fills_the_cache():
        shared()

    @pytest.mark.build("cad")
    def test_steps_a_sim_built_by_an_earlier_test():
        shared().step(None)

    @pytest.mark.build("box")
    def test_wrong_cad(cad): pass

    @pytest.mark.build("cad")
    def test_wrong_box(box): pass

    @pytest.mark.build("box")
    def test_wrong_both(box, cad): pass

    @pytest.mark.build("box")
    def test_wrong_none(): pass

    @pytest.mark.build("boxes")
    def test_wrong_word(box): pass
"""


def test_the_build_marker_fails_exactly_the_tests_that_used_another_build(tmp_path):
    project = Project(tmp_path, {"tests/test_b.py": BUILDS})
    done = project.pytest("--junit-xml=j.xml")
    got = outcomes(done)
    assert len(got) == 12
    for test, outcome in got.items():
        assert outcome == ("FAILED" if "wrong" in test else "PASSED"), (test, done.stdout)

    builds = {case.get("name"): p.get("value")
              for case in ET.parse(tmp_path / "j.xml").iter("testcase")
              for p in case.iter("property") if p.get("name") == "sim_build"}  # fmt: skip
    assert builds["test_box_again"] == "box"
    assert builds["test_cad_through_another_fixture"] == "cad"
    assert builds["test_both"] == "both"
    assert builds["test_wrong_none"] == "none"
    count = Counter(builds.values())
    line = ", ".join(f"{count[k]} {k}" for k in ("box", "cad", "both", "none"))
    assert f"Sim builds by test: {line}" in done.stdout


def test_the_conftest_neither_imports_nor_wraps_sim(tmp_path):
    project = Project(tmp_path, {"tests/test_i.py": """
        import sys

        def test_i():
            assert "pwrdrive" not in sys.modules
            from pwrdrive.core.sim import Sim
            for method in (Sim.__init__, Sim.reset, Sim.step):
                assert method.__code__.co_filename.endswith("pwrdrive/core/sim.py")
                assert not hasattr(method, "__wrapped__")
    """})  # fmt: skip
    done = project.pytest()
    assert done.returncode == 0, done.stdout


def _config():
    from pwrdrive.config.models import Config, RobotEntry

    return Config(robots=(RobotEntry(name="a", start_pose=(2.0, 4.0, 0.0)),))


def _seen(request) -> set[str]:
    return request.config.pluginmanager.get_plugin("build-watch")._used_by(request.node)


@pytest.mark.build("box")
def test_the_real_sim_from_boxes_is_reported_as_box(request):
    from pwrdrive.core.sim import Sim

    assert Sim(_config()).model.nmesh == 0
    assert _seen(request) == {"box"}


@pytest.mark.build("cad")
def test_the_real_sim_with_cad_meshes_is_reported_as_cad(request):
    from pwrdrive.app.cli import _try_build_visual
    from pwrdrive.core.sim import Sim

    config = _config()
    config = config.model_copy(update={"render": config.render.model_copy(update={"meshes": True})})
    visual = _try_build_visual(config)
    assert visual is not None, "assets/build is missing: scripts/fixtures.py install"
    assert Sim(config, visual=visual).model.nmesh > 200
    assert _seen(request) == {"cad"}


CALC = """
    LIMIT = 3

    def clip(x):
        if x > LIMIT:
            return LIMIT
        return x

    def checked(x):
        assert x < 10
        return x
"""

CALC_TESTS = """
    import subprocess
    import sys
    from pathlib import Path

    import pytest

    from pwrdrive.calc import checked, clip

    def test_clips_at_three():
        Path(__file__).with_name("left_behind.txt").write_text("x")
        assert clip(5) == 3

    def test_small_values_pass():
        assert clip(1) == 1

    def test_checked():
        assert checked(5) == 5

    def test_child(tmp_path):
        code = "from pwrdrive.calc import clip; print(clip(5))"
        done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True,
                              text=True)
        assert done.stdout.strip() == "3", done.stderr

    def test_fails_today():
        assert clip(5) == 4

    def test_skips_today():
        pytest.skip("no asset")
"""


def mutation(tests: list[str], old: str, new: str, breaks: str = "something") -> str:
    listed = json.dumps([f"tests/test_calc.py::{t}" for t in tests])
    return (f'[[mutation]]\nrow = "R-1"\ntests = {listed}\nfile = "pwrdrive/calc.py"\n'
            f"old = '''{old}'''\nnew = '''{new}'''\nbreaks = \"{breaks}\"\n\n")  # fmt: skip


VERDICTS = [
    ("CAUGHT", ["test_clips_at_three"], "LIMIT = 3", "LIMIT = 4"),
    ("CAUGHT", ["test_child"], "LIMIT = 3", "LIMIT = 5"),
    ("SURVIVED", ["test_small_values_pass"], "LIMIT = 3", "LIMIT = 6"),
    ("CAUGHT_BY_CRASH", ["test_clips_at_three"], "return LIMIT", "return LIMITS"),
    ("CAUGHT_BY_CRASH", ["test_clips_at_three"], "LIMIT = 3", "LIMIT = 3 +"),
    ("CAUGHT_BY_CRASH", ["test_child"], "return LIMIT", "return LIMITED"),
    ("CAUGHT_BY_CRASH", ["test_checked"], "assert x < 10", "assert x < 1"),
    ("CAUGHT_BY_CRASH", ["test_checked"], "x < 10\n    return x", "x < 10\n    return x[0]"),
    ("INVALID", ["test_clips_at_three"], "LIMIT", "LIMITS"),
    ("INVALID", ["test_clips_at_three"], "LIMIT = 9", "LIMIT = 8"),
    ("INVALID", ["test_fails_today"], "LIMIT = 3", "LIMIT = 7"),
    ("INVALID", ["test_skips_today"], "LIMIT = 3", "LIMIT = 2"),
    ("INVALID", ["test_not_there"], "LIMIT = 3", "LIMIT = 1"),
]


@pytest.fixture(scope="module")
def audited(tmp_path_factory):
    """One run of the mutation tool over every verdict it can give."""
    entries = [mutation(tests, old, new) for _, tests, old, new in VERDICTS]
    project = Project(tmp_path_factory.mktemp("mutate"), {
        "pwrdrive/calc.py": CALC, "tests/test_calc.py": CALC_TESTS,
        "tests/ledger_mutations/demo.toml": "".join(entries)})  # fmt: skip
    project.run("-m", "compileall", "-q", "pwrdrive", "scripts")
    before = project.digests()
    done = project.run("scripts/ledger_mutate.py", "--package", "demo", "--jobs", "2")
    results = json.loads((project.root / "tests/ledger_mutations/results/demo.json").read_text())
    return project, before, done, results["mutations"]


def test_the_mutation_tool_gives_each_verdict_correctly(audited):
    _, _, done, records = audited
    assert len(records) == len(VERDICTS), done.stdout + done.stderr
    for (verdict, tests, _, new), record in zip(VERDICTS, records, strict=True):
        assert record["result"] == verdict, (tests, new, record)
    assert done.returncode == 1


def test_a_test_that_skips_unmutated_is_invalid_in_a_tree_without_the_skip_option(tmp_path):
    project = Project(tmp_path, {
        "pwrdrive/calc.py": CALC, "tests/test_calc.py": CALC_TESTS,
        "tests/ledger_mutations/demo.toml": mutation(["test_skips_today"], "= 3", "= 2"),
    })  # fmt: skip
    (tmp_path / "tests/conftest.py").unlink()
    done = project.run("scripts/ledger_mutate.py", "--package", "demo")
    assert "1 INVALID" in done.stdout, done.stdout + done.stderr


def test_a_caught_mutation_records_the_assertion_that_caught_it(audited):
    _, _, _, records = audited
    got = records[0]["tests"]["tests/test_calc.py::test_clips_at_three"]
    assert got["caught"] and got["how"] == "AssertionError"
    line = 1 + textwrap.dedent(CALC_TESTS).splitlines().index("    assert clip(5) == 3")
    assert got["line"] == f"tests/test_calc.py:{line}: assert clip(5) == 3"


def test_the_mutation_tool_never_edits_the_tree(audited):
    project, before, _, _ = audited
    after = project.digests()
    after.pop("tests/ledger_mutations/results/demo.json")
    assert after == before


def test_every_listed_test_must_catch_a_mutation_of_its_own(tmp_path):
    both = ["test_clips_at_three", "test_small_values_pass"]
    project = Project(tmp_path, {
        "pwrdrive/calc.py": CALC, "tests/test_calc.py": CALC_TESTS,
        "tests/ledger_mutations/idle.toml": mutation(both, "LIMIT = 3", "LIMIT = 4"),
        "tests/ledger_mutations/good.toml": mutation(both, "LIMIT = 3", "LIMIT = 4")
        + mutation(both[1:], "        return LIMIT\n    return x",
                   "        return LIMIT\n    return x + 1")})  # fmt: skip
    idle = project.run("scripts/ledger_mutate.py", "--package", "idle")
    assert "1 CAUGHT" in idle.stdout
    assert "catches no mutation: tests/test_calc.py::test_small_values_pass" in idle.stdout
    assert idle.returncode == 1
    good = project.run("scripts/ledger_mutate.py", "--package", "good")
    assert "2 CAUGHT" in good.stdout
    assert good.returncode == 0, good.stdout


def test_the_mutation_tool_refuses_a_pwrdrive_from_outside_its_copy(tmp_path):
    project = Project(tmp_path / "tree", {
        "tests/test_calc.py": "def test_a():\n    assert True\n",
        "tests/ledger_mutations/demo.toml": mutation(["test_a"], "x", "y")})  # fmt: skip
    shutil.move(project.root / "pwrdrive", tmp_path / "pwrdrive")
    done = subprocess.run(
        [sys.executable, "scripts/ledger_mutate.py", "--package", "demo"], cwd=project.root,
        capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    assert done.returncode == 2
    assert "refusing to run" in done.stderr
    assert not (project.root / "tests/ledger_mutations/results").exists()


def test_a_change_under_a_numba_cache_is_seen(tmp_path):
    project = Project(tmp_path, {
        "pwrdrive/kernel.py": """
            import numba as nb

            from pwrdrive import gains

            @nb.njit(cache=True)
            def push(x):
                return gains.scaled(x)
        """,
        "pwrdrive/gains.py": """
            import numba as nb

            @nb.njit
            def scaled(x):
                return 3 * x
        """,
        "tests/test_calc.py": """
            from pwrdrive.kernel import push

            def test_push():
                assert push(2) == 6
        """,
        "tests/ledger_mutations/demo.toml": mutation(["test_push"], "3 * x", "4 * x").replace(
            "calc.py\"\nold", "gains.py\"\nold")})  # fmt: skip
    warm = project.pytest()
    assert warm.returncode == 0, warm.stdout
    assert list((tmp_path / "pwrdrive" / "__pycache__").glob("*.nbi")), "numba cached nothing"
    done = project.run("scripts/ledger_mutate.py", "--package", "demo")
    assert "1 CAUGHT" in done.stdout, done.stdout + done.stderr


def test_a_run_that_hangs_counts_as_a_crash():
    mutate = tool("ledger_mutate")
    result, per_test, _ = mutate.judge(mutate.Run(seconds=9.0, code=None), ["tests/t.py::test_a"])
    assert result == "CAUGHT_BY_CRASH"
    assert per_test["tests/t.py::test_a"]["how"] == "crash: timeout"


def test_the_audit_table_states_each_result_and_goes_stale_with_the_files(tmp_path):
    one = mutation(["test_clips_at_three"], "LIMIT = 3", "LIMIT = 4", "clips one too high")
    project = Project(tmp_path, {
        "pwrdrive/calc.py": CALC, "tests/test_calc.py": CALC_TESTS,
        "tests/ledger_mutations/demo.toml": one})  # fmt: skip
    early = project.run("scripts/ledger_mutate.py", "--check-audit")
    assert early.returncode == 1 and "no result: demo R-1" in early.stdout
    assert project.run("scripts/ledger_mutate.py", "--all", "--write-audit").returncode == 0
    table = (tmp_path / "tests/MUTATION_AUDIT.md").read_text()
    row = (r"\| `tests/test_calc.py::test_clips_at_three` \| R-1 \| clips one too high \| yes "
           r"\| `tests/test_calc.py:\d+: assert clip\(5\) == 3` \|")  # fmt: skip
    assert re.search(row, table), table
    current = project.run("scripts/ledger_mutate.py", "--check-audit")
    assert current.returncode == 0, current.stdout
    for name in ("tests/test_calc.py", "pwrdrive/calc.py"):
        path = tmp_path / name
        text = path.read_text()
        path.write_text(text + "\n")
        stale = project.run("scripts/ledger_mutate.py", "--check-audit")
        assert stale.returncode == 1 and f"stale, {name} changed since" in stale.stdout
        path.write_text(text)


def test_a_gate_reruns_the_rows_its_phase_edits_and_twenty_others(tmp_path):
    entries, rows = [], []
    for i in range(40):
        file = "pwrdrive/a.py" if i < 5 else "pwrdrive/b.py"
        entries.append(mutation(["test_x"], "p", f"q{i}").replace("R-1", f"R-{i:02}").replace(
            "pwrdrive/calc.py", file))  # fmt: skip
        rows.append(f'[[row]]\nid = "R-{i:02}"\nclass = "EXISTING"\nimpl = ["{file}:7"]\n')
    first = '[first_edit]\n"pwrdrive/a.py" = "P1"\n"pwrdrive/b.py" = "P2"\n'
    Project(tmp_path, {"tests/ledger_mutations/demo.toml": "".join(entries),
                       "tests/ledger.toml": first + "".join(rows)})  # fmt: skip
    mutate = tool("ledger_mutate")

    def chosen(gate: str) -> list[str]:
        return [m.row for m in mutate.select_for_gate(tmp_path, gate, None)[0]]

    g1 = chosen("G1")
    assert g1[:5] == [f"R-{i:02}" for i in range(5)]
    assert len(g1) == 25
    assert chosen("G1") == g1
    assert set(chosen("G2")) > {f"R-{i:02}" for i in range(5, 40)}


def test_a_gate_asks_for_a_mutation_of_each_edited_row_and_each_feature_test_due(tmp_path):
    text = """
        [first_edit]
        "pwrdrive/a.py" = "P1"
        [[row]]
        id = "EDITED"
        class = "EXISTING"
        impl = ["pwrdrive/a.py:1"]
        existing = ["tests/test_a.py::test_old"]
        [[row]]
        id = "UNTOUCHED"
        class = "EXISTING"
        impl = ["pwrdrive/z.py:1"]
        [[row]]
        id = "SURFACE"
        class = "NEW"
        impl = ["pwrdrive/calc.py:1"]
        [[row.new]]
        id = "tests/test_calc.py::test_feature"
        due = "P1"
        kind = "feature"
    """
    old = mutation(["test_old"], "a", "b").replace("R-1", "SURFACE")
    project = Project(tmp_path, {"tests/ledger.toml": text,
                                 "tests/ledger_mutations/demo.toml": old})  # fmt: skip
    mutate = tool("ledger_mutate")
    chosen, _, missing = mutate.select_for_gate(tmp_path, "G1", None)
    assert [m.row for m in chosen] == ["SURFACE"]
    assert missing == [
        "no mutation: EDITED",
        "no mutation runs a test of the row: SURFACE",
        "no mutation runs the feature test: SURFACE tests/test_calc.py::test_feature",
    ]
    assert project.run("scripts/ledger_mutate.py", "--gate", "G1", "--list").returncode == 1


TRANCHES = """
    [meta.mutation_tranches]
    tranche_1 = 4
    tranche_2 = 2
    tranche_2_files_never_edited = 1
    tranche_2_baseline_test_due_P1 = 1
    [first_edit]
    "pwrdrive/a.py" = "P1"
    [inherited]
    "pwrdrive/b.py" = { blob = "0", reason = "merged" }
    [[row]]
    id = "EDITED"
    class = "EXISTING"
    impl = ["pwrdrive/a.py:3"]
    existing = ["tests/test_a.py::test_old"]
    [[row]]
    id = "INHERITED"
    class = "EXISTING"
    impl = ["pwrdrive/b.py:3"]
    existing = ["tests/test_a.py::test_old"]
    [[row]]
    id = "NEW-AT-P0"
    class = "NEW"
    impl = ["pwrdrive/z.py:3"]
    [[row.new]]
    id = "tests/test_a.py::test_new"
    due = "P0"
    [[row]]
    id = "FEATURE"
    class = "NEW"
    impl = ["pwrdrive/a.py:3"]
    existing = ["tests/test_a.py::test_old"]
    [[row.new]]
    id = "tests/test_a.py::test_feature"
    due = "P1"
    kind = "feature"
    [[row]]
    id = "LATE"
    class = "NEW"
    impl = ["pwrdrive/a.py:3"]
    existing = ["tests/test_a.py::test_old"]
    [[row.new]]
    id = "tests/test_a.py::test_late"
    due = "P1"
    [[row]]
    id = "NEVER"
    class = "EXISTING"
    impl = ["pwrdrive/z.py:3"]
    [[row]]
    id = "SAME-BYTES"
    class = "BYTE"
    impl = ["pwrdrive/z.py:3"]
"""


def test_a_tranche_is_computed_from_the_rows_and_names_those_not_audited(tmp_path):
    entries = [mutation(["test_old"], "a", "b").replace("R-1", row).replace("test_calc", test)
               for row, test in (("EDITED", "test_a"), ("INHERITED", "test_other"))]  # fmt: skip
    Project(tmp_path, {"tests/ledger.toml": TRANCHES,
                       "tests/ledger_mutations/demo.toml": "".join(entries)})  # fmt: skip
    mutate = tool("ledger_mutate")
    rows, counted = mutate.membership(mutate.load_ledger(tmp_path))
    assert rows == {1: ["EDITED", "INHERITED", "NEW-AT-P0", "FEATURE"], 2: ["LATE", "NEVER"]}
    assert counted == mutate.load_ledger(tmp_path)["meta"]["mutation_tranches"]
    chosen, missing = mutate.select_for_tranche(tmp_path, 1)
    assert [m.row for m in chosen] == ["EDITED", "INHERITED"]
    assert missing == [
        "no mutation runs a test of the row: INHERITED",
        "no mutation: NEW-AT-P0",
        "no mutation: FEATURE",
    ]


def test_a_test_written_by_the_audit_covers_the_row_it_is_entered_for_and_no_other(tmp_path):
    entries = [mutation(["test_old"], "a", "b").replace("R-1", row).replace("test_calc", "test_x")
               for row in ("EDITED", "INHERITED")]  # fmt: skip
    entered = TRANCHES + '[audit_tests]\nEDITED = ["tests/test_x.py::test_old"]\n'
    Project(tmp_path, {"tests/ledger.toml": entered,
                       "tests/ledger_mutations/demo.toml": "".join(entries)})  # fmt: skip
    _, missing = tool("ledger_mutate").select_for_tranche(tmp_path, 1)
    assert missing == [
        "no mutation runs a test of the row: INHERITED",
        "no mutation: NEW-AT-P0",
        "no mutation: FEATURE",
    ]


@pytest.mark.parametrize("name", ["tranche_1", "tranche_2", "tranche_2_files_never_edited"])
def test_a_tranche_whose_size_differs_from_the_ledger_is_refused(tmp_path, name):
    wrong = re.sub(rf"{name} = \d+", f"{name} = 9", TRANCHES)
    project = Project(tmp_path, {"tests/ledger.toml": wrong})
    done = project.run("scripts/ledger_mutate.py", "--tranche", "1", "--list")
    assert done.returncode == 2
    assert "[meta.mutation_tranches] says" in done.stderr


def test_the_committed_ledger_has_the_tranches_of_the_design():
    mutate = tool("ledger_mutate")
    rows, counted = mutate.membership(mutate.load_ledger(ROOT))
    assert counted == mutate.load_ledger(ROOT)["meta"]["mutation_tranches"]
    first, second = rows.values()
    assert (len(first), len(second)) == (160, 28)
    assert {"PRF-02", "PRF-03", "PRF-09", "PHY-14", "SIM-07", "SIM-08", "PHY-28"} <= set(first)
    assert {"PHY-07", "PHY-10", "PHY-16", "GAME-18", "GAME-20", "GAME-21", "GAME-22"} <= set(second)


def test_a_mutation_outside_its_rows_impl_needs_a_reason_and_the_audit_lists_it(tmp_path):
    one = mutation(["test_clips_at_three"], "LIMIT = 3", "LIMIT = 4")
    far = TOY_LEDGER.replace("calc.py", "other.py")
    project = Project(tmp_path, {
        "pwrdrive/calc.py": CALC, "tests/test_calc.py": CALC_TESTS, "tests/ledger.toml": far,
        "tests/ledger_mutations/demo.toml": one})  # fmt: skip
    bare = project.run("scripts/ledger_mutate.py", "--package", "demo", "--write-audit")
    assert "1 CAUGHT" in bare.stdout and bare.returncode == 1
    assert "no why_elsewhere: R-1 pwrdrive/calc.py" in bare.stdout
    checked = project.run("scripts/ledger_mutate.py", "--check-audit")
    assert "no why_elsewhere: R-1 pwrdrive/calc.py" in checked.stdout
    assert checked.returncode == 1
    one += 'why_elsewhere = "the value is here"\n'
    project.write({"tests/ledger_mutations/demo.toml": one})
    done = project.run("scripts/ledger_mutate.py", "--package", "demo", "--write-audit")
    assert done.returncode == 0, done.stdout
    table = (tmp_path / "tests/MUTATION_AUDIT.md").read_text()
    assert "| R-1 | `pwrdrive/calc.py` | the value is here |" in table
    assert project.run("scripts/ledger_mutate.py", "--check-audit").returncode == 0


def test_a_mutation_of_a_row_the_ledger_does_not_have_is_named(tmp_path):
    other = mutation(["test_x"], "a", "b").replace("R-1", "R-2")
    project = Project(tmp_path, {"tests/ledger_mutations/demo.toml": other})
    done = project.run("scripts/ledger_mutate.py", "--all", "--list")
    assert done.returncode == 1 and "no such ledger row: R-2" in done.stdout


def entry(fixture_id: str, path: str, content: bytes, **more: str) -> str:
    fields = {"id": fixture_id, "what": "w", "kept": "store", "path": path,
              "sha256": hashlib.sha256(content).hexdigest(), "source": "s", "regenerate": "",
              "needed_from": "G-P0", **more}  # fmt: skip
    text = "".join(f"{k} = {json.dumps(v)}\n" for k, v in fields.items())
    return f'\n[[fixture]]\n{text}bytes = {len(content)}\nused_by = ["t"]\n'


class Store:
    def __init__(self, tmp_path: Path, manifest: str = ""):
        self.store = tmp_path / "store"
        (self.store / "logs").mkdir(parents=True)
        (self.store / "logs" / "a.bin").write_bytes(b"alpha")
        (self.store / "b.bin").write_bytes(b"bravo")
        entries = entry("A", "logs/a.bin", b"alpha") + entry("B", "b.bin", b"bravo")
        self.project = Project(
            tmp_path / "tree",
            {"fixtures/MANIFEST.toml": "fixture_version = 1\n" + entries + manifest},
        )

    def __call__(self, *args: str) -> subprocess.CompletedProcess:
        return self.project.run("scripts/fixtures.py", *args, PWRDRIVE_FIXTURES=str(self.store))


def test_fixtures_verify_accepts_an_intact_store_and_counts_it(tmp_path):
    done = Store(tmp_path)("verify", "--gate", "G-P0")
    assert done.returncode == 0, done.stdout
    assert "verified 2 of the 2 that G-P0 requires" in done.stdout


def test_fixtures_verify_rejects_one_changed_byte_and_names_it(tmp_path):
    fixtures = Store(tmp_path)
    (fixtures.store / "b.bin").write_bytes(b"brave")
    done = fixtures("verify")
    assert done.returncode == 1
    assert re.search(r"^ok +A ", done.stdout, re.MULTILINE)
    assert re.search(r"^FAILED +B +mismatch", done.stdout, re.MULTILINE)


def test_fixtures_verify_rejects_a_missing_file_and_names_it(tmp_path):
    fixtures = Store(tmp_path)
    (fixtures.store / "logs" / "a.bin").unlink()
    done = fixtures("verify")
    assert done.returncode == 1
    assert re.search(r"^FAILED +A +absent", done.stdout, re.MULTILINE)


def test_fixtures_verify_fails_a_gate_whose_input_is_pending_or_has_no_entry(tmp_path):
    pending = '\n[[pending]]\nid = "LATER"\nreason = "not driven yet"\nneeded_from = "G1"\n'
    fixtures = Store(tmp_path / "a", pending)
    now = fixtures("verify", "--gate", "G-P0")
    assert now.returncode == 0 and "pending  LATER  from G1: not driven yet" in now.stdout
    later = fixtures("verify", "--gate", "G1")
    assert later.returncode == 1 and re.search(r"^FAILED +LATER", later.stdout, re.MULTILINE)
    missing = Store(tmp_path / "b", '\n[required]\n"G-P0" = ["A", "LABELS"]\n')("verify")
    assert missing.returncode == 1
    assert re.search(r"^FAILED +LABELS +no manifest entry", missing.stdout, re.MULTILINE)


def test_a_folder_hash_changes_with_any_name_or_content_but_not_with_finder_files(tmp_path):
    measure = tool("fixtures").measure
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a").write_bytes(b"1")
    (tmp_path / "b").write_bytes(b"2")
    first = measure(tmp_path)
    assert first[1] == 2
    (tmp_path / "sub" / ".DS_Store").write_bytes(b"finder")
    assert measure(tmp_path) == first
    (tmp_path / "sub" / "a").write_bytes(b"3")
    changed = measure(tmp_path)
    (tmp_path / "sub" / "a").write_bytes(b"1")
    (tmp_path / "sub" / "a").rename(tmp_path / "sub" / "c")
    assert len({first[0], changed[0], measure(tmp_path)[0]}) == 3


def test_fixtures_install_places_files_and_never_overwrites_others(tmp_path):
    fixtures = Store(tmp_path, entry("C", "b.bin", b"bravo", install_to="runs/v3/b.bin"))
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "pyproject.toml").touch()
    assert fixtures("install", str(checkout)).returncode == 0
    placed = checkout / "runs/v3/b.bin"
    assert placed.read_bytes() == b"bravo"
    assert "already there" in fixtures("install", str(checkout)).stdout
    placed.write_bytes(b"mine!")
    refused = fixtures("install", str(checkout))
    assert refused.returncode == 1 and "exists with other content" in refused.stderr
    assert placed.read_bytes() == b"mine!"


def test_fixtures_regenerate_compares_with_the_manifest(tmp_path):
    fixtures = Store(
        tmp_path,
        entry("SAME", "x", b"made\n", regenerate="echo made > {out}")
        + entry("OTHER", "x", b"made\n", regenerate="echo else > {out}"),
    )
    same, other = fixtures("regenerate", "SAME"), fixtures("regenerate", "OTHER")
    assert same.returncode == 0 and "identical  SAME" in same.stdout
    assert other.returncode == 1 and "DIFFERS  OTHER" in other.stdout


def test_fixtures_add_stores_the_file_and_writes_an_entry_that_verifies(tmp_path):
    fixtures = Store(tmp_path)
    new = tmp_path / "labels.json"
    new.write_text("{}")
    args = ("--package", "logs", "--path", "logs/labels.json", "--what", "labels", "--used-by", "C")
    assert fixtures("add", "LABELS", str(new), *args).returncode == 0
    assert (fixtures.store / "logs/labels.json").read_text() == "{}"
    done = fixtures("verify", "--gate", "G-P0")
    assert "verified 3 of the 3" in done.stdout
    again = fixtures("add", "LABELS", str(new), *args)
    assert again.returncode == 1 and "LABELS exists" in again.stderr


def test_p0_fixture_gives_a_checked_path_or_fails_by_name(tmp_path):
    fixtures = Store(tmp_path)
    fixtures.project.write({"tests/test_f.py": """
        def test_reads(p0_fixture):
            assert p0_fixture("B").read_bytes() == b"bravo"

        def test_unknown(p0_fixture):
            p0_fixture("NOPE")
    """})  # fmt: skip
    args = ("-m", "pytest", "-q", "-rA", "-p", "no:cacheprovider")
    good = fixtures.project.run(*args, PWRDRIVE_FIXTURES=str(fixtures.store))
    assert outcomes(good) == {"test_reads": "PASSED", "test_unknown": "FAILED"}
    (fixtures.store / "b.bin").write_bytes(b"brave")
    bad = fixtures.project.run(*args, PWRDRIVE_FIXTURES=str(fixtures.store))
    assert outcomes(bad)["test_reads"] == "FAILED"
    assert "fixture B: mismatch" in bad.stdout


def test_d2_patch_turns_the_base_files_into_those_of_8e3ade5(tmp_path):
    blobs = {
        "assets/field/rebuilt_2026.toml": "1cea452039813188ae290320c4de7c8d2a819697",
        "scripts/gen_field_from_cad.py": "4e319db3147af1c3e90d9f905e74fdb3fdc5b91f",
        "tests/test_field.py": "b933a414f39364b66e1fe54f6b459f2138c2d56f",
    }
    for name in blobs:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        base = subprocess.run(["git", "show", f"a22e8e9:{name}"], cwd=ROOT, capture_output=True)
        (tmp_path / name).write_bytes(base.stdout)
    patch = ROOT / "fixtures/patches/D-2.patch"
    subprocess.run(["git", "apply", str(patch)], cwd=tmp_path, check=True)
    for name, blob in blobs.items():
        data = (tmp_path / name).read_bytes()
        assert hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == blob, name


def ledger(rows: str = "", counts: str = "EXISTING = 1\nNEW = 1\nBYTE = 1\nABSENT = 1") -> str:
    return f"""
[meta]
baseline = "HEAD"
rows = 4
new_tests = 2
baseline_test_nodes = 2
[meta.counts]
{counts}
[meta.new_tests_due]
P0 = 1
unedited = 1
[first_edit]
"pwrdrive/a.py" = "P1"
[inherited]
[[row]]
id = "OLD"
class = "EXISTING"
classification = "PRESERVE"
impl = ["pwrdrive/a.py:3"]
existing = ["tests/test_a.py::test_old"]
[[row]]
id = "NEW"
class = "NEW"
classification = "PRESERVE"
impl = ["pwrdrive/a.py:9"]
existing = []
[[row.new]]
id = "tests/test_a.py::test_new"
due = "P0"
[[row]]
id = "SAME"
class = "BYTE"
classification = "PRESERVE"
impl = ["pwrdrive/b.py:1"]
byte = ["pwrdrive/b.py"]
[[row.new]]
id = "tests/test_a.py::test_later"
due = "unedited"
[[row]]
id = "NONE"
class = "ABSENT"
classification = "ABSENT"
{rows}"""


NODES = ["tests/test_a.py::test_old[1]", "tests/test_a.py::test_new"]


def count_problems(tmp_path: Path, text: str, nodes: list[str], gate: str = "G-P0") -> list[str]:
    (tmp_path / "tests").mkdir(exist_ok=True)
    (tmp_path / "tests/ledger.toml").write_text(text)
    return tool("ledger_check").count_problems(tmp_path, gate, nodes)


def test_counts_accepts_a_ledger_that_agrees_with_its_tests(tmp_path):
    assert count_problems(tmp_path, ledger(), NODES) == []


@pytest.mark.parametrize(
    ("old", "new", "says"),
    [
        ("EXISTING = 1", "EXISTING = 2", "[meta] counts"),
        ("rows = 4", "rows = 5", "[meta] rows"),
        ("new_tests = 2", "new_tests = 3", "[meta] new_tests"),
        ("P0 = 1\n", "P0 = 2\n", "[meta] new_tests_due"),
        (
            'class = "BYTE"',
            'class = "EXISTING"',
            "SAME: class is EXISTING, by precedence it is BYTE",
        ),
        ('"pwrdrive/a.py" = "P1"', '"pwrdrive/b.py" = "P1"', "SAME: its proof is untouched files"),
        ('due = "P0"', 'due = "P1"', "NEW: tests/test_a.py::test_new is due P1, but"),
    ],
    ids=["class_count", "row_count", "new_count", "due_count", "class", "byte_proof", "too_late"],
)
def test_counts_rejects_a_wrong_number_class_or_date(tmp_path, old, new, says):
    text = ledger()
    assert text.count(old) >= 1
    problems = count_problems(tmp_path, text.replace(old, new), NODES)
    assert [p for p in problems if p.startswith(says)], problems


def test_the_timing_tests_run_last_each_after_the_machine_has_settled(tmp_path, monkeypatch):
    check = tool("ledger_check")
    nodes = [
        "tests/test_perf.py::test_a",
        "tests/test_z.py::test_b",
        "tests/test_perf_step5.py::test_c",
    ]
    order, loads = [], [9.0, 3.1, 2.9, 2.9, 8.0, 2.0, 2.0]
    monkeypatch.setattr(check.os, "getloadavg", lambda: (loads.pop(0), 0.0, 0.0))
    monkeypatch.setattr(check.time, "sleep", lambda s: order.append("wait"))

    def run_file(root, out, file, nodes, timeout):
        order.append(file)
        return {"file": file, "xml": tmp_path / "none", "log": "", "code": 0}

    monkeypatch.setattr(check, "_run_file", run_file)
    check.run_inventory(tmp_path, nodes, tmp_path / "out" / "junit.xml", 1, 60)
    assert order == ["tests/test_z.py", "wait", "wait", "tests/test_perf.py", "wait",
                     "tests/test_perf_step5.py"]  # fmt: skip


def test_mutations_of_the_timing_tests_run_last_and_one_at_a_time_on_a_settled_machine(
    tmp_path, monkeypatch
):
    mutate, order = tool("ledger_mutate"), []
    ledger_check = importlib.import_module("ledger_check")
    monkeypatch.setattr(ledger_check, "settle", lambda: order.append("settle"))
    monkeypatch.setattr(mutate, "ScratchCopy", lambda *a: "copy")
    monkeypatch.setattr(mutate.Auditor, "_print", lambda self, record: None)
    monkeypatch.setattr(mutate.Auditor, "_baseline", lambda self, tests: (None, 0.0))
    monkeypatch.setattr(mutate.Auditor, "_mutate", lambda self, job: order.append(job[0].breaks))
    timing = ["tests/test_perf.py::test_a", "tests/test_perf_step5.py::test_b"]
    mutations = [
        mutate.Mutation("p", "R", (test,), "f.py", "a", "b", breaks)
        for test, breaks in [(timing[0], "t1"), ("tests/test_z.py::test_z", "z"), (timing[1], "t2")]
    ]
    records = mutate.Auditor(tmp_path, 4, None).run(mutations)
    assert order == ["z", "settle", "settle", "settle", "t1", "settle", "t2"]
    assert list(records) == [m.key for m in mutations]


def test_settling_gives_up_so_that_the_timing_test_can_say_the_machine_is_busy(monkeypatch):
    check, now = tool("ledger_check"), [0.0]
    monkeypatch.setattr(check.os, "getloadavg", lambda: (50.0, 0.0, 0.0))
    monkeypatch.setattr(check.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(check.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    check.settle(limit=60)
    assert 60 <= now[0] <= 70


def test_counts_rejects_an_audit_test_that_is_gone_or_entered_for_no_row(tmp_path):
    good = NODES[0].partition("[")[0]
    row = tomllib.loads(ledger())["row"][0]["id"]
    text = ledger() + f'\n[audit_tests]\n{row} = ["{good}"]\n'
    assert count_problems(tmp_path, text, NODES) == []
    assert count_problems(tmp_path, text.replace(f"{row} = [", "NO-ROW = ["), NODES) == [
        "[audit_tests] no such row: NO-ROW"
    ]
    assert count_problems(
        tmp_path, text.replace(f'{row} = ["{good}"', f'{row} = ["tests/t.py::gone"'), NODES
    ) == [f"[audit_tests] {row}: does not collect: tests/t.py::gone"]


def test_counts_rejects_a_promised_or_existing_test_that_does_not_collect(tmp_path):
    problems = count_problems(tmp_path, ledger(), [])
    assert problems == [
        "OLD: existing test does not collect: tests/test_a.py::test_old",
        "NEW: due P0, does not exist: tests/test_a.py::test_new",
    ]


def test_the_committed_ledger_is_consistent_with_itself():
    check = tool("ledger_check")
    ledger = check.load_ledger(ROOT)
    rows = ledger["row"]
    assert len(rows) == 202
    every = [t for r in rows for t in r.get("existing", [])]
    every += [n["id"] for r in rows for n in r.get("new", [])]
    every += [t for tests in ledger["audit_tests"].values() for t in tests]
    problems = check.count_problems(ROOT, "G-P0", every)
    assert [p for p in problems if "does not exist: scripts/" not in p] == []


def test_the_committed_baseline_inventories_are_739_and_37_tests():
    baseline = (ROOT / "tests/inventory/baseline.txt").read_text().splitlines()
    bump = (ROOT / "tests/inventory/bump_37.txt").read_text().splitlines()
    assert len(set(baseline)) == len(baseline) == 739
    assert len({n.partition("::")[0] for n in baseline}) == 56
    assert Counter(n.partition("::")[0] for n in bump) == {
        "tests/test_bump_terrain.py": 8, "tests/test_contact_stability.py": 10,
        "tests/test_field.py": 11, "tests/test_wheel_support.py": 8,
    }  # fmt: skip
    assert set(bump) <= set(baseline)


def git(root: Path, *args: str) -> str:
    who = ("-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false")
    done = subprocess.run(
        ["git", *who, *args], cwd=root, check=True, capture_output=True, text=True
    )
    return done.stdout.strip()


def test_base_files_allows_only_what_the_ledger_names(tmp_path):
    files = {"pwrdrive/a.py": "A = 1\n", "pwrdrive/b.py": "B = 1\n", "pwrdrive/c.py": "C = 1\n",
             "README.md": "one\n", "tests/test_a.py": "def test_old():\n    assert 1\n",
             "tests/test_b.py": "def test_b():\n    assert 1\n"}  # fmt: skip
    project = Project(tmp_path, files)
    (tmp_path / "tests/ledger.toml").unlink()
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "base")
    (tmp_path / "README.md").write_text("two\n")
    blob = git(tmp_path, "hash-object", "README.md")
    text = ledger().replace("[inherited]", f"""[inherited]
"README.md" = {{ blob = "{blob}", reason = "the branch's text" }}
[[test_edit]]
file = "tests/test_a.py"
phase = "P0"
how = "adds"
reason = "NEW"
[[test_edit]]
file = "tests/test_b.py"
phase = "P0"
how = "restored"
reason = "taken back"
""")  # fmt: skip
    (tmp_path / "tests/ledger.toml").write_text(text)
    check = tool("ledger_check")

    def problems(gate: str = "G-P0") -> list[str]:
        return check.base_file_problems(tmp_path, "HEAD", gate)[1]

    (tmp_path / "tests/test_a.py").write_text(files["tests/test_a.py"] + "def test_new(): pass\n")
    assert problems() == []

    project.write({"pwrdrive/a.py": "A = 2\n"})
    assert [p.split()[1] for p in problems()] == ["pwrdrive/a.py"]
    assert problems("G1") == []
    project.write({"pwrdrive/b.py": "B = 2\n", "tests/test_b.py": "def test_b(): pass\n"})
    (tmp_path / "pwrdrive/c.py").unlink()
    assert [p.split()[1] for p in problems("G1")] == ["pwrdrive/b.py", "pwrdrive/c.py",
                                                     "tests/test_b.py"]  # fmt: skip
    project.write({**files, "README.md": "three\n", "tests/test_a.py": "def test_old(): pass\n"})
    found = problems()
    assert [p.partition(":")[0] for p in found] == ["README.md", "tests/test_a.py"]
    assert "inherited at blob" in found[0]
    assert found[1].endswith("may only gain tests, but changed: test_old")


GATE_TESTS = {
    "tests/test_a.py": """
        import pytest
        from pwrdrive.core.sim import Sim

        @pytest.mark.parametrize("x", ["a b", "c/d"])
        def test_box(x):
            Sim(None)

        def test_cad():
            Sim(None, visual="cad")
    """,
    "tests/test_b.py": """
        def test_defect():
            assert False, "speed was 3"

        def test_plain():
            pass
    """,
    "tests/known_defects/b.toml": defect("tests/test_b.py::test_defect"),
}


def gate_project(tmp_path: Path, nodes: list[str], files: dict[str, str] | None = None) -> Project:
    text = "\n".join(nodes) + "\n"
    project = Project(tmp_path, {**GATE_TESTS, **(files or {}), "tests/ledger.toml": ledger(),
                                 "tests/inventory/baseline.txt": text,
                                 "tests/inventory/G-P0.txt": text})  # fmt: skip
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "x")
    return project


GATE_NODES = ["tests/test_a.py::test_box[a b]", "tests/test_a.py::test_box[c/d]",
              "tests/test_a.py::test_cad", "tests/test_b.py::test_defect",
              "tests/test_b.py::test_plain"]  # fmt: skip


def test_gate_run_covers_its_inventory_and_writes_what_happened(tmp_path):
    project = gate_project(tmp_path, GATE_NODES)
    args = (
        "scripts/ledger_check.py",
        "run",
        "--gate",
        "G-P0",
        "--junit",
        "out/j.xml",
        "--jobs",
        "2",
    )
    done = project.run(*args)
    assert done.returncode == 0, done.stdout + done.stderr
    names = [c.get("name") for c in ET.parse(tmp_path / "out/j.xml").iter("testcase")]
    assert sorted(names) == [
        "test_box[a b]",
        "test_box[c/d]",
        "test_cad",
        "test_defect",
        "test_plain",
    ]
    summary = json.loads((tmp_path / "out/j.json").read_text())
    assert summary["tests"] == 5
    assert summary["outcomes"] == {"passed": 4, "xfailed": 1}
    assert summary["builds"] == {"box": 2, "cad": 1, "none": 2}
    assert summary["known_defects"] == [
        {"node": "tests/test_b.py::test_defect", "design_item": "F-X"}
    ]
    assert summary["seconds"] > 0
    again = project.run(*args)
    assert again.returncode == 2 and "never overwrites" in again.stderr


def test_only_a_run_of_a_whole_gate_must_hold_every_known_defect(tmp_path):
    defect = "tests/test_b.py::test_defect"
    kept = [n for n in GATE_NODES if n != defect]
    project = gate_project(tmp_path, kept)
    (tmp_path / "tests/inventory/part.txt").write_text("\n".join(kept) + "\n")
    whole = project.run("scripts/ledger_check.py", "run", "--junit", "out/whole.xml")
    assert whole.returncode == 1
    assert f"known defect is not in the inventory: {defect}" in whole.stdout
    part = project.run(
        "scripts/ledger_check.py",
        "run",
        "--inventory",
        "tests/inventory/part.txt",
        "--junit",
        "out/part.xml",
    )
    assert part.returncode == 0, part.stdout + part.stderr


def test_gate_run_fails_on_a_skip_and_on_a_test_that_did_not_run(tmp_path):
    skip = {"tests/test_c.py": "import pytest\ndef test_c():\n    pytest.skip('no asset')\n",
            "tests/test_d.py": "import os\ndef test_d1():\n    pass\n"
                               "def test_d2():\n    os._exit(0)\n"}  # fmt: skip
    nodes = [*GATE_NODES, "tests/test_c.py::test_c", "tests/test_d.py::test_d1",
             "tests/test_d.py::test_d2"]  # fmt: skip
    project = gate_project(tmp_path, nodes, skip)
    done = project.run("scripts/ledger_check.py", "run", "--junit", "out/j.xml")
    assert done.returncode == 1
    assert "failure: tests/test_c.py::test_c: --no-skips" in done.stdout
    assert "did not run: tests/test_d.py::test_d1" in done.stdout
    assert "did not run: tests/test_d.py::test_d2" in done.stdout


def test_inventory_reports_tests_lost_and_tests_unlisted(tmp_path):
    gate_project(tmp_path, GATE_NODES)
    check = tool("ledger_check")
    (tmp_path / "tests/ledger.toml").write_text(
        ledger().replace("baseline_test_nodes = 2", "baseline_test_nodes = 5")
    )
    bump = [f"tests/test_field.py::test_{i}" for i in range(37)]
    stick = ["tests/test_flightstick.py::test_gone"]
    for name in ("baseline", "bump_37", "stick_gate0", "G-P0"):
        listed = {"bump_37": bump, "stick_gate0": stick}.get(name, GATE_NODES)
        (tmp_path / f"tests/inventory/{name}.txt").write_text("\n".join(listed) + "\n")
    lost = check.inventory_problems(tmp_path, "G-P0", GATE_NODES[1:])
    assert "baseline.txt: tests/test_a.py::test_box[a b] is not collected" in lost
    assert "G-P0.txt: tests/test_a.py::test_box[a b] is not collected" in lost
    assert "stick_gate0.txt: tests/test_flightstick.py::test_gone is not collected" in lost
    new = check.inventory_problems(tmp_path, "G-P0",
                                   [*GATE_NODES, *stick, "tests/test_z.py::test_z"])  # fmt: skip
    assert "collected: tests/test_z.py::test_z is not in G-P0.txt" in new
    assert not [p for p in new if "is not collected" in p]


def test_checks_that_are_only_measured_at_a_gate_stay_out_of_its_list(tmp_path):
    gate_project(tmp_path, GATE_NODES)
    check = tool("ledger_check")
    collide = "tests/test_protrusion_collision.py::"
    measured = [f"{collide}test_no_visible_crossing[wall_top]",
                f"{collide}test_a_visible_part_with_no_collider_is_reported_at_its_full_depth",
                "tests/test_outline_matches_drawing.py::test_outline"]  # fmt: skip
    kept = f"{collide}test_every_obstacle_stops_every_protrusion[wall_top]"
    for name in ("baseline", "bump_37", "stick_gate0"):
        (tmp_path / f"tests/inventory/{name}.txt").write_text("")

    def problems(listed: list[str], gate: str = "G-P0") -> list[str]:
        (tmp_path / f"tests/inventory/{gate}.txt").write_text("".join(f"{n}\n" for n in listed))
        found = check.inventory_problems(tmp_path, gate, [kept, *measured])
        return [p for p in found if "::" in p]

    assert problems([kept]) == []
    assert problems([]) == [f"collected: {kept} is not in G-P0.txt"]
    assert problems([kept, *measured]) == [f"G-P0.txt: {n} is only measured here" for n in measured]
    assert f"collected: {measured[2]} is not in G1.txt" in problems([kept], "G1")
