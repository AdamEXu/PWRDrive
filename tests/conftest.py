"""Rules of the suite: a gate run has no skips, a known defect must keep failing the way its list
says, and every test reports whether the Sim it used was built from boxes or with CAD meshes."""

from __future__ import annotations

import functools
import importlib.abc
import importlib.util
import os
import re
import sys
import tomllib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parent
KNOWN_DEFECTS = TESTS / "known_defects"
SIM_MODULE = "pwrdrive.core.sim"
DEFECT_FIELDS = {"node", "design_item", "assertion", "why"}
FAILURES = (AssertionError, pytest.fail.Exception)


@dataclass(frozen=True)
class Defect:
    node: str
    design_item: str
    assertion: str
    why: str
    source: str


def read_defects(folder: Path) -> dict[str, Defect]:
    defects: dict[str, Defect] = {}
    for path in sorted(folder.glob("*.toml")):
        source = f"{folder.name}/{path.name}"
        try:
            entries = tomllib.loads(path.read_text()).get("defect", [])
        except tomllib.TOMLDecodeError as e:
            raise pytest.UsageError(f"{source}: {e}") from e
        for i, entry in enumerate(entries, 1):
            lacking = sorted(f for f in DEFECT_FIELDS if not str(entry.get(f, "")).strip())
            if lacking or set(entry) - DEFECT_FIELDS:
                raise pytest.UsageError(
                    f"{source} entry {i}: needs exactly {sorted(DEFECT_FIELDS)}, lacks {lacking}"
                )
            try:
                re.compile(entry["assertion"])
            except re.error as e:
                raise pytest.UsageError(f"{source} entry {i}: bad assertion regex: {e}") from e
            if entry["node"] in defects:
                raise pytest.UsageError(f"{source} entry {i}: {entry['node']} is listed twice")
            defects[entry["node"]] = Defect(source=source, **entry)
    return defects


class BuildWatch(importlib.abc.MetaPathFinder):
    """Notes each Sim that is built, reset or stepped, through sys.monitoring: Sim itself is not
    wrapped, and it is not imported before a test imports it."""

    def __init__(self) -> None:
        self.scopes: list[set[str]] = [set()]
        self.by_fixture: dict[object, set[str]] = {}
        self.counts: Counter[str] = Counter()
        self._searching = False
        self._tool = next(i for i in (3, 4, 2, 1, 0) if sys.monitoring.get_tool(i) is None)
        sys.monitoring.use_tool_id(self._tool, "pwrdrive-build-watch")
        events = sys.monitoring.events
        sys.monitoring.register_callback(self._tool, events.PY_START, self._used)
        sys.monitoring.register_callback(self._tool, events.PY_RETURN, self._used)
        sys.meta_path.insert(0, self)
        if SIM_MODULE in sys.modules:
            self._arm(sys.modules[SIM_MODULE])

    def find_spec(self, fullname, path, target=None):
        if fullname != SIM_MODULE or self._searching:
            return None
        self._searching = True
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self._searching = False
        if spec is not None and spec.loader is not None:
            load = spec.loader.exec_module

            def load_and_arm(module):
                load(module)
                self._arm(module)

            spec.loader.exec_module = load_and_arm
        return spec

    def _arm(self, module) -> None:
        events = sys.monitoring.events
        for method, event in (("__init__", events.PY_RETURN), ("reset", events.PY_START),
                              ("step", events.PY_START)):  # fmt: skip
            code = getattr(module.Sim, method).__code__
            sys.monitoring.set_local_events(self._tool, code, event)

    def _used(self, code, *_) -> None:
        sim = sys._getframe(1).f_locals[code.co_varnames[0]]
        self.scopes[-1].add("cad" if sim.model.nmesh else "box")

    def _open_scope(self) -> None:
        self.scopes.append(set())

    def _close_scope(self) -> set[str]:
        seen = self.scopes.pop()
        self.scopes[-1] |= seen
        return seen

    def _used_by(self, item: pytest.Item) -> set[str]:
        seen = set(self.scopes[-1])
        request = getattr(item, "_request", None)
        for fixture in request._fixture_defs.values() if request else ():
            seen |= self.by_fixture.get(fixture, set())
        return seen

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_fixture_setup(self, fixturedef):
        self._open_scope()
        try:
            return (yield)
        finally:
            self.by_fixture[fixturedef] = self._close_scope()

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_protocol(self):
        self._open_scope()
        try:
            return (yield)
        finally:
            self.scopes.pop()

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_call(self, item: pytest.Item):
        result = yield
        if mark := item.get_closest_marker("build"):
            wanted = set(mark.args)
            if not wanted or not wanted <= {"box", "cad"} or mark.kwargs:
                pytest.fail(f'use build("box"), build("cad") or build("box", "cad"), not {mark}')
            used = self._used_by(item)
            if used != wanted:
                seen = " and ".join(sorted(used)) or "no Sim in this process (a child is not seen)"
                asked = " and ".join(sorted(wanted))
                pytest.fail(f"marked as a {asked} build but used: {seen}", pytrace=False)
        return result

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_teardown(self, item: pytest.Item):
        used = self._used_by(item)
        kind = "both" if len(used) == 2 else next(iter(used), "none")
        self.counts[kind] += 1
        item.user_properties += [("nodeid", item.nodeid), ("sim_build", kind)]
        return (yield)

    def pytest_terminal_summary(self, terminalreporter) -> None:
        if self.counts.total():
            kinds = ", ".join(f"{self.counts[k]} {k}" for k in ("box", "cad", "both", "none"))
            terminalreporter.write_line(f"Sim builds by test: {kinds}")

    def pytest_unconfigure(self) -> None:
        sys.meta_path.remove(self)
        sys.monitoring.free_tool_id(self._tool)


DEFECTS = pytest.StashKey[dict[str, Defect]]()
DEFECT = pytest.StashKey[Defect]()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--no-skips", action="store_true",
                     help="gate run: a skip fails, and so does an unlisted xfail")  # fmt: skip
    parser.addoption("--field", help='the field a Config has when it names none, e.g. "2026_v2"')


def _default_field(name: str | None) -> pytest.MonkeyPatch:
    patch = pytest.MonkeyPatch()
    if name is not None:
        from pwrdrive.config import models

        path = models._DEFAULT_FIELD.with_name(f"rebuilt_{name}.toml")
        if not path.exists():
            raise pytest.UsageError(f"no field file {path}")
        patch.setattr(models, "_DEFAULT_FIELD", path)
    return patch


def pytest_configure(config: pytest.Config) -> None:
    os.environ.setdefault("PWRDRIVE_MAX_SWAP_GB", "inf")
    os.environ.setdefault("PWRDRIVE_MIN_FREE_GB", "0")
    config.addinivalue_line(
        "markers", 'build("box" | "cad"): fail unless every Sim the test used was built this way;'
        ' build("box", "cad") for a test that uses both')  # fmt: skip
    config.addinivalue_line(
        "markers", "old_intake: robot 0 has the intake, storage and shooter of the other robots")
    config.addinivalue_line(
        "markers", 'field("2026_v2"): a Config that names no field file gets this one')
    config.add_cleanup(_default_field(config.getoption("--field")).undo)
    config.stash[DEFECTS] = read_defects(KNOWN_DEFECTS)
    # Registered apart from this file: pytest does not offer the setup of a session fixture to the
    # conftest of a subfolder.
    config.pluginmanager.register(BuildWatch(), "build-watch")


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    defects = config.stash[DEFECTS]
    by_node = {item.nodeid: item for item in items}
    collected = {node.partition("::")[0] for node in by_node}
    whole = [(config.invocation_params.dir / a).resolve() for a in config.args if "::" not in a]
    missing = []
    for node, defect in defects.items():
        if node in by_node:
            by_node[node].stash[DEFECT] = defect
            continue
        file = node.partition("::")[0]
        path = REPO / file
        if any(path.is_relative_to(w) for w in whole) and (file in collected or not path.exists()):
            missing.append(f"{defect.source}: no such test: {node}")
    if missing:
        raise pytest.UsageError("\n".join(missing))


def _fail(report, why: str) -> None:
    report.outcome = "failed"
    report.longrepr = why
    if hasattr(report, "wasxfail"):
        del report.wasxfail


def _skip_reason(report) -> str:
    return report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)


def _judge_defect(defect: Defect, report, call) -> None:
    name = f"known defect {defect.design_item} ({defect.source})"
    if report.skipped:
        _fail(report, f"{name}: skipped, but it must fail: {_skip_reason(report)}")
        report.known_defect = "different"
    elif report.failed:
        message = call.excinfo.exconly()
        as_listed = call.when == "call" and call.excinfo.errisinstance(FAILURES)
        if as_listed and re.search(defect.assertion, message):
            report.outcome = "skipped"
            report.wasxfail = f"{defect.design_item}: {defect.why}"
            report.known_defect = "as listed"
        else:
            report.sections.append(
                (name, f"must fail on an assertion matching {defect.assertion!r}, not like this")
            )
            report.known_defect = "different"
    elif call.when == "call":
        _fail(report, f"{name}: this test passes now. If the defect is fixed, take the entry out"
                      " of the list")  # fmt: skip
        report.known_defect = "passed"


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_makereport(item: pytest.Item, call):
    report = yield
    no_skips = item.config.getoption("--no-skips")
    marked = call.when == "setup" and item.get_closest_marker("xfail")
    if no_skips and (marked or hasattr(report, "wasxfail")):
        _fail(report, "--no-skips: xfail is only for tests listed in tests/known_defects/")
    elif defect := item.stash.get(DEFECT, None):
        if call.when == "setup":
            item.user_properties.append(("known_defect", defect.design_item))
        _judge_defect(defect, report, call)
    elif no_skips and report.skipped:
        _fail(report, f"--no-skips: skipped: {_skip_reason(report)}")
    return report


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_make_collect_report(collector: pytest.Collector):
    report = yield
    if report.skipped and collector.config.getoption("--no-skips"):
        _fail(report, f"--no-skips: {collector.nodeid} skipped: {_skip_reason(report)}")
    return report


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_protocol(item: pytest.Item):
    if not item.get_closest_marker("old_intake"):
        return (yield)
    from pwrdrive.config.models import OurIntakeConfig, OurShooterConfig
    from pwrdrive.core.sim import Sim

    build = Sim.__init__

    def old(self, config, *args, **kwargs):
        first, *others = config.robots
        update = {
            "our_intake": OurIntakeConfig(enabled=False),
            "our_shooter": OurShooterConfig(enabled=False),
        }
        if first.stores_balls is None:
            update["robots"] = (first.model_copy(update={"stores_balls": True}), *others)
        build(self, config.model_copy(update=update), *args, **kwargs)

    Sim.__init__ = old
    try:
        return (yield)
    finally:
        Sim.__init__ = build


def _marked_field(node):
    mark = node.get_closest_marker("field")
    patch = _default_field(mark.args[0] if mark else None)
    yield
    patch.undo()


@pytest.fixture(scope="module", autouse=True)
def _field_of_the_module(request):
    yield from _marked_field(request.node)


@pytest.fixture(autouse=True)
def _field_of_the_test(request, _field_of_the_module):
    yield from _marked_field(request.node)


def _fixture_tool():
    path = REPO / "scripts" / "fixtures.py"
    spec = importlib.util.spec_from_file_location("pwrdrive_fixture_store", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def p0_fixture():
    """p0_fixture("DRIVER-V3") is the path of that manifest entry, its content checked."""
    tool = _fixture_tool()

    @functools.cache
    def path_of(fixture_id: str) -> Path:
        try:
            return tool.verified_path(fixture_id)
        except tool.FixtureError as e:
            pytest.fail(f"fixture {fixture_id}: {e}", pytrace=False)

    return path_of
