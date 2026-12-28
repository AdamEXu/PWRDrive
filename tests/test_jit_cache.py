"""The kernel cache never runs code that differs from what numba would compile now, and does not
compile again what has not changed. `start` is a start in a process of its own; `load` imports the
kernels afresh in this one, which finds them on disk or compiles them just the same."""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numba
import pytest
from numba.core import event

from pwrdrive import jit_cache

REPO = Path(__file__).resolve().parents[1]

MAIN = '''
    import collections
    import enum

    import numba as nb
    import numpy as np

    from kernels import far
    from kernels.far import scaled, shift

    GAIN = 3.0
    TABLE = np.array([1.0, 2.0, 4.0])
    SPEC = np.dtype([("a", "f8"), ("b", "f8")])
    Pair = collections.namedtuple("Pair", "left right")
    LIMITS = Pair(0.25, 8.0)

    class Column(enum.IntEnum):
        FIRST = 0
        LAST = 2

    def factory(power):
        @nb.njit(cache=True)
        def raised(x):
            return x ** power
        return raised

    squared = factory(2)
    halved = nb.njit(lambda x: x / 2)

    @nb.njit(cache=True, error_model="numpy")
    def ratio(a, b):
        return a / b

    @nb.njit(cache=True)
    def total(x, bias=0.5):
        """Adds it up."""
        out = scaled(x) * GAIN + TABLE[1] + far.OFFSET + bias + squared(x) + halved(x)
        for limit in LIMITS:
            out += min(x, limit)
        out += TABLE[Column.LAST]
        return out + shift(x) + ratio(1.0, x)

    @nb.njit(cache=True)
    def parts(pair, rows):
        return pair.left * 10.0 + pair.right + rows[0].a * 100.0

    @nb.njit("f8(f8)", cache=True)
    def declared(x):
        return scaled(x) + 1.0

    @nb.njit(cache=True, parallel=True)
    def many(xs):
        out = np.zeros(xs.shape[0])
        for i in nb.prange(xs.shape[0]):
            out[i] = total(xs[i])
        return out.sum()

    def everything(threads):
        rows = np.zeros(2, SPEC)
        rows["a"], rows["b"] = 7.0, 9.0
        out = [total(2.0), parts(Pair(1.0, 2.0), rows), declared(2.0)]
        return out + [many(np.arange(1.0, 9.0))] if threads else out
'''

FAR = '''
    import numba as nb
    from numba import types
    from numba.extending import intrinsic

    from kernels import further

    OFFSET = 0.0625

    @intrinsic
    def shift(typingctx, x):
        def codegen(context, builder, sig, args):
            return builder.fadd(args[0], args[0])
        return types.float64(types.float64), codegen

    @nb.njit(cache=True)
    def scaled(x):
        return further.deepest(x) * 5.0
'''

FURTHER = """
    import numba as nb

    @nb.njit
    def deepest(x):
        return x + 1.0
"""

START = """
    import json, sys, warnings
    from numba.core import event
    from pwrdrive import jit_cache

    class Compiles(event.Listener):
        names = []
        def on_start(self, e):
            self.names.append(e.data["dispatcher"].py_func.__name__)
        def on_end(self, e):
            pass

    event.register("numba:compile", Compiles())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        from kernels import main
        result = main.everything(threads=True)
    print(json.dumps([[x.hex() for x in result], Compiles.names, [str(w.message) for w in caught]]))
"""


@dataclass
class Start:
    result: list[str]
    compiled: list[str]
    warnings: list[str]


def tree(root: Path) -> Path:
    package = root / "kernels"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    for name, text in {"main": MAIN, "far": FAR, "further": FURTHER}.items():
        (package / f"{name}.py").write_text(textwrap.dedent(text))
    return root


def popen(root: Path, cache: Path, **env: str) -> subprocess.Popen:
    paths = os.pathsep.join((str(root), str(REPO)))
    return subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(START)], cwd=root, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env=os.environ | {"PYTHONPATH": paths, "NUMBA_CACHE_DIR": str(cache),
                          "PYTHONDONTWRITEBYTECODE": "1", "NUMBA_NUM_THREADS": "2"} | env,
    )  # fmt: skip


def finish(process: subprocess.Popen) -> Start:
    out, err = process.communicate(timeout=300)
    assert process.returncode == 0, err
    return Start(*json.loads(out.splitlines()[-1]))


def start(root: Path, cache: Path, **env: str) -> Start:
    return finish(popen(root, cache, **env))


class Compiles(event.Listener):
    def __init__(self):
        self.names = []

    def on_start(self, e):
        self.names.append(e.data["dispatcher"].py_func.__name__)

    def on_end(self, e):
        pass


def load(root: Path, cache: Path) -> Start:
    compiles = Compiles()
    with (pytest.MonkeyPatch.context() as patch, warnings.catch_warnings(record=True) as caught,
          event.install_listener("numba:compile", compiles)):  # fmt: skip
        warnings.simplefilter("always")
        patch.setattr(jit_cache, "_warned", set())
        patch.setattr(numba.config, "CACHE_DIR", str(cache))
        patch.setattr(sys, "dont_write_bytecode", True)
        patch.syspath_prepend(root)
        for name in ("kernels", "kernels.main", "kernels.far", "kernels.further"):
            sys.modules.pop(name, None)
        result = importlib.import_module("kernels.main").everything(threads=False)
    return Start([x.hex() for x in result], compiles.names, [str(w.message) for w in caught])


@pytest.fixture(scope="module")
def filled(tmp_path_factory):
    home = tmp_path_factory.mktemp("filled")
    first = start(tree(home / "tree"), home / "cache")
    assert first.compiled and not first.warnings
    return home / "cache", first


@pytest.fixture
def cache(filled, tmp_path):
    return shutil.copytree(filled[0], tmp_path / "cache")


def test_another_checkout_compiles_nothing(filled, cache, tmp_path):
    second = start(tree(tmp_path / "elsewhere"), cache)
    assert second == Start(filled[1].result, [], [])


def edit(root: Path, name: str, old: str, new: str) -> None:
    path = root / "kernels" / f"{name}.py"
    text = path.read_text()
    assert text.count(old) == 1, old
    path.write_text(text.replace(old, new))


@pytest.mark.parametrize("name, old, new", [
    ("main", "    out = scaled", "    # a comment\n\n    out = scaled"),
    ("main", "import collections", "# a comment\nimport collections"),
    ("main", "Adds it up.", "Adds everything up."),
    ("further", "    return x + 1.0", "    # a comment\n    return x + 1.0"),
    ("far", "def scaled(x):", "def new(x):\n    return x\n\n@nb.njit(cache=True)\ndef scaled(x):"),
])  # fmt: skip
def test_an_edit_that_changes_no_kernel_compiles_nothing(filled, cache, tmp_path, name, old, new):
    root = tree(tmp_path / "tree")
    edit(root, name, old, new)
    assert load(root, cache) == Start(filled[1].result[:3], [], [])


CHANGES = {
    "own code": ("main", "out += min", "out -= min", "total"),
    "callee in another file": ("far", "* 5.0", "* 6.0", "total"),
    "callee of a callee, two files away": ("further", "x + 1.0", "x + 1.5", "total"),
    "constant": ("main", "GAIN = 3.0", "GAIN = 4.0", "total"),
    "constant read off another module": ("far", "OFFSET = 0.0625", "OFFSET = 0.125", "total"),
    "exponent": ("main", "** power", "** (power * 1.5)", "total"),
    "array constant": ("main", "[1.0, 2.0, 4.0]", "[1.0, 2.5, 4.0]", "total"),
    "tuple constant": ("main", "Pair(0.25, 8.0)", "Pair(0.75, 8.0)", "total"),
    "enum member": ("main", "LAST = 2", "LAST = 1", "total"),
    "closure": ("main", "factory(2)", "factory(3)", "total"),
    "default": ("main", "bias=0.5", "bias=0.75", "total"),
    "intrinsic": ("far", "builder.fadd(args[0], args[0])", "builder.fneg(args[0])", "total"),
    "order of a named tuple's fields": ("main", '"left right"', '"right left"', "parts"),
    "layout of a record": ("main", '[("a", "f8"), ("b", "f8")]', '[("b", "f8"), ("a", "f8")]',
                           "parts"),
    "callee of a kernel with a declared signature": ("further", "x + 1.0", "x + 2.0", "declared"),
}  # fmt: skip


@pytest.mark.parametrize("change", CHANGES)
def test_a_changed_input_is_compiled_again(filled, cache, tmp_path, change):
    name, old, new, kernel = CHANGES[change]
    root = tree(tmp_path / "tree")
    edit(root, name, old, new)
    kept, clean = load(root, cache), load(root, tmp_path / "empty")
    assert kernel in kept.compiled
    assert kept.result == clean.result
    if change not in ("order of a named tuple's fields", "layout of a record"):
        assert kept.result != filled[1].result[:3]
    assert load(root, cache) == Start(clean.result, [], [])


@pytest.mark.parametrize("old, new", [
    ('@nb.njit(cache=True, error_model="numpy")\ndef ratio', "@nb.njit(cache=True)\ndef ratio"),
    ("@nb.njit(cache=True)\ndef total", "@nb.njit(cache=True, fastmath=True)\ndef total"),
    ("@nb.njit(cache=True)\ndef total", '@nb.njit(cache=True, inline="always")\ndef total'),
    ("@nb.njit(cache=True)\ndef total", "@nb.njit(cache=True, boundscheck=True)\ndef total"),
])  # fmt: skip
def test_a_changed_compile_option_is_compiled_again(cache, tmp_path, old, new):
    root = tree(tmp_path / "tree")
    edit(root, "main", old, new)
    assert "total" in load(root, cache).compiled


@pytest.mark.parametrize("setting", [
    {"NUMBA_OPT": "1"}, {"NUMBA_CPU_NAME": "generic", "NUMBA_CPU_FEATURES": ""},
    {"NUMBA_BOUNDSCHECK": "1"}, {"NUMBA_LOOP_VECTORIZE": "0"}])  # fmt: skip
def test_a_changed_numba_setting_is_compiled_again(filled, cache, tmp_path, setting):
    again = start(tree(tmp_path / "tree"), cache, **setting)
    assert set(again.compiled) == set(filled[1].compiled)


def test_the_number_of_threads_is_not_compiled_in(filled, cache, tmp_path):
    again = start(tree(tmp_path / "tree"), cache, NUMBA_NUM_THREADS="3")
    assert again == Start(filled[1].result, [], [])


def test_something_the_key_cannot_describe_is_never_stored(cache, tmp_path):
    root = tree(tmp_path / "tree")
    edit(root, "main", "GAIN = 3.0", """from numba.extending import register_jitable

GAIN = 3.0

@register_jitable
def plain(x):
    return x
""")
    edit(root, "main", "* GAIN", "* plain(GAIN)")
    for _ in range(2):
        again = load(root, cache)
        assert "total" in again.compiled
        assert any("total is compiled anew" in w for w in again.warnings)


@pytest.mark.parametrize("constant", [
    "globals()['TIMES']", "look()['TIMES']", "codegen.__globals__['TIMES']",
    "context.compile_internal(builder, lambda: TIMES, types.float64(), ())"])  # fmt: skip
def test_an_intrinsic_that_reads_what_it_does_not_name_is_never_stored(cache, tmp_path, constant):
    root = tree(tmp_path / "tree")
    edit(root, "far", "OFFSET = 0.0625", "OFFSET = 0.0625\nTIMES = 2.0\nlook = globals")
    if "compile_internal" not in constant:
        constant = f"context.get_constant(types.float64, {constant})"
    edit(root, "far", "builder.fadd(args[0], args[0])", f"builder.fmul(args[0], {constant})")
    first = start(root, cache)
    assert any("total is compiled anew" in w for w in first.warnings)
    edit(root, "far", "TIMES = 2.0", "TIMES = 3.0")
    assert float.fromhex(start(root, cache).result[0]) == float.fromhex(first.result[0]) + 2.0


def test_an_intrinsic_whose_global_was_assigned_to_does_not_spoil_the_cache(cache, tmp_path):
    """Numba keeps what the intrinsic returned for the first kernel that called it."""
    root = tree(tmp_path / "tree")
    edit(root, "far", "OFFSET = 0.0625", "OFFSET = 0.0625\nTIMES = 2.0")
    edit(root, "far", "    def codegen(", "    times = TIMES\n\n    def codegen(")
    edit(root, "far", "builder.fadd(args[0], args[0])",
         "builder.fmul(args[0], context.get_constant(types.float64, times))")  # fmt: skip
    code = """
        import sys
        from pwrdrive.jit_cache import nb
        from kernels import far

        def kernel():
            @nb.njit(cache=True)
            def shifted(x):
                return far.shift(x)
            return shifted

        if sys.argv[1] == "late":
            kernel()(1.0)
        far.TIMES = 3.0
        print(kernel()(1.0))
    """

    def run(when):
        paths = os.pathsep.join((str(root), str(REPO)))
        env = os.environ | {"PYTHONPATH": paths, "NUMBA_CACHE_DIR": str(cache)}
        command = [sys.executable, "-c", textwrap.dedent(code), when]
        done = subprocess.run(command, cwd=root, env=env, text=True, capture_output=True,
                              check=True, timeout=300)  # fmt: skip
        return float(done.stdout)

    assert run("late") == 2.0, "numba itself keeps the first"
    assert run("early") == 3.0


def damage_empty(path):
    path.write_bytes(b"")


def damage_cut(path):
    path.write_bytes(path.read_bytes()[:-100])


def damage_flip(path):
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 1
    path.write_bytes(data)


def damage_valid_sum(path):
    path.write_bytes(hashlib.sha256(b"not a pickle").digest() + b"not a pickle")


@pytest.mark.parametrize("damage", [damage_empty, damage_cut, damage_flip, damage_valid_sum])
def test_a_damaged_file_is_compiled_again_and_replaced(filled, cache, tmp_path, damage):
    for path in cache.rglob("*.kernel"):
        damage(path)
    root = tree(tmp_path / "tree")
    again = load(root, cache)
    assert again.result == filled[1].result[:3]
    assert {"total", "scaled", "parts", "declared"} <= set(again.compiled)
    assert load(root, cache) == Start(filled[1].result[:3], [], [])


def test_a_folder_that_cannot_be_written_to_stops_nothing(filled, tmp_path):
    blocked = tmp_path / "file"
    blocked.touch()
    shutil.copytree(REPO / "pwrdrive", tmp_path / "copy" / "pwrdrive", ignore=lambda d, names: [
        n for n in names if n not in ("jit_cache.py", "__init__.py")])  # fmt: skip
    root = tree(tmp_path / "copy")
    again = start(root, blocked)
    assert again.result == filled[1].result
    assert start(root, blocked).compiled == [], "kept beside the package instead"
    spare = root / "pwrdrive" / "__pycache__" / "kernels"
    shutil.rmtree(spare)
    spare.touch()
    again = start(root, blocked)
    assert again.result == filled[1].result and again.compiled
    assert any("no writable folder" in w for w in again.warnings)


def test_a_folder_that_can_only_be_read_is_still_read(filled, cache, tmp_path):
    folders = [cache, *(p for p in cache.rglob("*") if p.is_dir())]
    for folder in folders:
        folder.chmod(0o555)
    try:
        assert start(tree(tmp_path / "tree"), cache).compiled == []
    finally:
        for folder in folders:
            folder.chmod(0o755)


def test_processes_that_start_together_do_not_mix_up_kernels(filled, tmp_path):
    root, cache = tree(tmp_path / "tree"), tmp_path / "cache"
    for again in [finish(p) for p in [popen(root, cache) for _ in range(3)]]:
        assert again.result == filled[1].result and not again.warnings
    assert start(root, cache) == Start(filled[1].result, [], [])
    assert not list(cache.rglob("*.part"))


ASSIGNED = """
    import sys
    from kernels import further

    if sys.argv[1] == "late":
        from kernels import main
    further.STEP = float(sys.argv[2])
    from kernels import main
    print(main.total(2.0))
"""


def test_a_global_assigned_to_after_a_callee_was_compiled_does_not_spoil_the_cache(tmp_path):
    """Numba itself links the callee as first compiled. That mix has no key, so is not stored."""
    root, cache = tree(tmp_path / "tree"), tmp_path / "cache"
    edit(root, "further", "import numba as nb", "import numba as nb\n\nSTEP = 1.0")
    edit(root, "further", "x + 1.0", "x + STEP")

    def run(*args, cache=cache):
        paths = os.pathsep.join((str(root), str(REPO)))
        env = os.environ | {"PYTHONPATH": paths, "NUMBA_CACHE_DIR": str(cache)}
        code = "from pwrdrive import jit_cache\n" + textwrap.dedent(ASSIGNED)
        done = subprocess.run([sys.executable, "-c", code, *args], cwd=root, env=env, text=True,
                              capture_output=True, check=True, timeout=300)  # fmt: skip
        return float(done.stdout)

    mixed, clean = run("late", "2.0"), run("early", "2.0", cache=tmp_path / "empty")
    assert mixed != clean
    assert run("early", "2.0") == clean


CHAINS = """
    import numpy as np
    from numba import types
    from numba.extending import intrinsic

    import other
    from pwrdrive.jit_cache import nb

    STEP = 1.0
    TIMES = 1.0
    TABLE = np.array([1.0])

    def make_leaf():
        @nb.njit(cache=True)
        def leaf(x):
            return x + STEP
        return leaf

    leaf = make_leaf()

    @nb.njit(cache=True)
    def middle(x):
        return leaf(x) * 10.0

    @nb.njit(cache=True)
    def outer(x):
        return middle(x) + 0.0

    @nb.njit(cache=True)
    def outermost(x):
        return outer(x) - 1.0

    def declared(x):
        @nb.njit("f8(f8)", cache=True)
        def top(x):
            return middle(x) + 2.0
        return top(x)

    @nb.njit
    def far_leaf(x):
        return x + other.STEP

    @nb.njit(cache=True)
    def far_middle(x):
        return far_leaf(x) * 10.0

    @nb.njit(cache=True)
    def far_outer(x):
        return far_middle(x) + 0.0

    @intrinsic
    def times(typingctx, x):
        factor = helper()

        def codegen(context, builder, sig, args):
            return builder.fmul(args[0], context.get_constant(types.float64, factor))
        return types.float64(types.float64), codegen

    def helper():
        return TIMES

    @nb.njit(cache=True)
    def times_middle(x):
        return times(x) * 10.0

    @nb.njit(cache=True)
    def times_outer(x):
        return times_middle(x) + 0.0

    @nb.njit(cache=True)
    def times_again(x):
        return times(x) * 100.0

    @nb.njit(cache=True)
    def times_other(x):
        return times(x) * 1000.0

    @nb.njit(cache=True)
    def times_unknown(x):
        return times(x) + undescribed(x)

    from numba.extending import register_jitable

    @register_jitable
    def undescribed(x):
        return x

    @nb.njit(cache=True)
    def table_middle(x):
        return x + TABLE[0]

    @nb.njit(cache=True)
    def table_outer(x):
        return table_middle(x) * 10.0

    @nb.njit(cache=True)
    def biased(x, bias=1.0):
        return x + bias

    @nb.njit(cache=True)
    def biased_outer(x):
        return biased(x) * 10.0
"""


def run_chain(root: Path, cache: Path, statements: str, kernel: str) -> tuple[float, list[str]]:
    code = f"""
import json
from numba.core import event
import chains as k
import other

compiled = []

class Compiles(event.Listener):
    def on_start(self, e):
        compiled.append(e.data["dispatcher"].py_func.__name__)

    def on_end(self, e):
        pass

event.register("numba:compile", Compiles())
{statements}
print(json.dumps([k.{kernel}(5.123), compiled]))
"""
    paths = os.pathsep.join((str(root), str(REPO)))
    env = os.environ | {"PYTHONPATH": paths, "NUMBA_CACHE_DIR": str(cache),
                        "PYTHONDONTWRITEBYTECODE": "1"}  # fmt: skip
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", code], cwd=root, env=env,
                          text=True, capture_output=True, timeout=300)  # fmt: skip
    assert done.returncode == 0, done.stderr
    return tuple(json.loads(done.stdout.splitlines()[-1]))


STEP_2 = ("chains", "STEP = 1.0", "STEP = 2.0")
TIMES_2 = ("chains", "TIMES = 1.0", "TIMES = 2.0")
MIXES = {
    "callee of a loaded kernel": ("middle", "k.middle(5.123); k.STEP = 2.0", "outer", STEP_2),
    "one kernel further": ("outer", "k.outer(5.123); k.STEP = 2.0", "outermost", STEP_2),
    "one kernel further, only the middle stored":
        ("middle", "k.middle(5.123); k.STEP = 2.0; k.outer(5.123)", "outermost", STEP_2),
    "global of another module":
        ("far_middle", "k.far_middle(5.123); other.STEP = 2.0", "far_outer",
         ("other", "STEP = 1.0", "STEP = 2.0")),
    "declared signature": ("middle", "k.middle(5.123); k.STEP = 2.0", "declared", STEP_2),
    "intrinsic": ("times_middle", "k.times_middle(5.123); k.TIMES = 2.0", "times_outer", TIMES_2),
    "array written to":
        ("table_middle", "k.table_middle(5.123); k.TABLE[0] = 2.0", "table_outer",
         ("chains", "np.array([1.0])", "np.array([2.0])")),
    "assigned to and back, intrinsic run in between":
        ("times_middle",
         "k.times_middle(5.123); k.TIMES = 2.0; k.times_other(5.123); k.TIMES = 1.0",
         "times_again", None),
    "intrinsic run first by a kernel that has no key":
        ("middle", "k.times_unknown(5.123); k.TIMES = 2.0", "times_again", TIMES_2),
    "stale callee replaced by one that is described the same":
        ("middle", "k.leaf(5.123); k.STEP = 2.0; k.middle(5.123); k.leaf = k.make_leaf()", "outer",
         STEP_2),
    "default assigned to":
        ("middle", "k.biased.py_func.__defaults__ = (2.0,)", "biased_outer",
         ("chains", "bias=1.0", "bias=2.0")),
    "return type given at run time":
        ("leaf", "k.middle.compile('f4(f8)')", "outer", None),
}  # fmt: skip


@pytest.mark.parametrize("mix", MIXES)
def test_a_kernel_linked_to_code_its_key_does_not_describe_is_not_stored(tmp_path, mix):
    stored, statements, kernel, change = MIXES[mix]
    root, cache = tmp_path / "tree", tmp_path / "cache"
    root.mkdir()
    (root / "chains.py").write_text(textwrap.dedent(CHAINS))
    (root / "other.py").write_text("STEP = 1.0\n")
    run_chain(root, cache, "", stored)
    mixed, compiled = run_chain(root, cache, statements, kernel)
    if change:
        name, old, new = change
        text = (root / f"{name}.py").read_text()
        assert text.count(old) == 1
        (root / f"{name}.py").write_text(text.replace(old, new))
    clean, _ = run_chain(root, tmp_path / "empty", "", kernel)
    assert mixed != clean, "nothing was mixed"
    assert run_chain(root, cache, "", kernel)[0] == clean
    assert run_chain(root, cache, "", kernel) == (clean, [])


def test_kernels_that_call_each_other_are_not_stored(tmp_path):
    """A stored one would lack the code of the other, and crash."""
    script = tmp_path / "chains.py"
    script.write_text(textwrap.dedent("""
        from pwrdrive.jit_cache import nb

        @nb.njit(cache=True)
        def even(n):
            return True if n < 1.0 else odd(n - 1.0)

        @nb.njit(cache=True)
        def odd(n):
            return False if n < 1.0 else even(n - 1.0)
    """))
    (tmp_path / "other.py").touch()
    for kernel, result in (("even", False), ("odd", True), ("even", False)):
        assert run_chain(tmp_path, tmp_path / "cache", "", kernel)[0] is result


ONE_SYMBOL = """
    import sys
    import numba as nb
    from pwrdrive import jit_cache

    def factory(k):
        @nb.njit
        def inner(x):
            return x + k

        @nb.njit(cache=True)
        def outer(x):
            return inner(x) * 2
        return outer

    kernels = [factory(int(k)) for k in sys.argv[1:]]
    print([f(100) for f in kernels])
    print(sum(f.stats.cache_hits.total() for f in kernels))
    print(len({o.fndesc.mangled_name for f in kernels for o in f.overloads.values()}))
"""


def test_kernels_of_one_name_from_two_processes_have_symbols_of_their_own(tmp_path):
    script = tmp_path / "one_symbol.py"
    script.write_text(textwrap.dedent(ONE_SYMBOL))

    def run(*ks):
        env = os.environ | {"PYTHONPATH": str(REPO), "NUMBA_CACHE_DIR": str(tmp_path / "cache")}
        done = subprocess.run([sys.executable, str(script), *ks], env=env, text=True,
                              capture_output=True, check=True, timeout=300)  # fmt: skip
        return done.stdout.splitlines()

    assert (run("1"), run("2")) == (["[202]", "0", "1"], ["[204]", "0", "1"])
    assert run("1", "2") == ["[202, 204]", "2", "2"]


def test_pruning_drops_the_least_recently_used(tmp_path):
    now = time.time()
    for name, size, age_s in (("new.kernel", 60, 0), ("mid.kernel", 60, 100),
                              ("last.kernel", 1, 5000), ("a.part", 1, 10),
                              ("b.part", 1, 7200)):  # fmt: skip
        (tmp_path / name).write_bytes(b"x" * size)
        os.utime(tmp_path / name, (now - age_s, now - age_s))
    jit_cache.prune(tmp_path, max_bytes=1000, max_age_s=1000)
    assert {p.name for p in tmp_path.iterdir()} == {"new.kernel", "mid.kernel", "a.part"}
    jit_cache.prune(tmp_path, max_bytes=100, max_age_s=1000)
    assert {p.name for p in tmp_path.iterdir()} == {"new.kernel", "a.part"}


def test_every_write_keeps_the_folder_within_the_limit(tmp_path):
    script = """
        import sys
        from pathlib import Path
        from pwrdrive import jit_cache
        jit_cache.MAX_BYTES = int(sys.argv[1])
        folder, sizes = jit_cache.folders()[0], []
        for k in range(6):
            kernel = jit_cache.nb.njit(cache=True)(eval(f"lambda x: x + {k}"))
            assert kernel(1) == 1 + k
            sizes.append(sum(p.stat().st_size for p in folder.iterdir()))
        print(*sizes)
    """

    def sizes(name, limit):
        env = os.environ | {"PYTHONPATH": str(REPO), "NUMBA_CACHE_DIR": str(tmp_path / name)}
        command = [sys.executable, "-c", textwrap.dedent(script), str(limit)]
        done = subprocess.run(command, env=env, text=True, capture_output=True, check=True)
        return [int(x) for x in done.stdout.split()]

    free = sizes("free", 1 << 30)
    assert free == sorted(set(free))
    limit = int(free[0] * 3.5)
    kept = sizes("kept", limit)
    assert kept[2] > free[0] * 2 and max(kept) <= limit


def test_the_cache_is_made_for_the_numba_installed():
    assert numba.__version__ == jit_cache.NUMBA
    assert isinstance(numba.njit(cache=True)(lambda x: x)._cache, jit_cache.KernelCache)


def test_every_kernel_of_the_package_uses_the_cache():
    for path in (REPO / "pwrdrive").rglob("*.py"):
        if path.name != "jit_cache.py":
            own = re.search(r"^import numba|^from numba import .*jit", path.read_text(), re.M)
            assert not own, f"{path}: take nb from pwrdrive.jit_cache"


@pytest.mark.parametrize("path", [
    p.relative_to(REPO) for p in sorted((REPO / "pwrdrive").rglob("*.py"))
    if "pwrdrive.jit_cache import nb" in p.read_text()], ids=str)  # fmt: skip
def test_every_kernel_of_the_package_can_be_described(path):
    module = importlib.import_module(".".join(path.with_suffix("").parts))
    for kernel in vars(module).values():
        if isinstance(kernel, jit_cache.KernelDispatcher):
            jit_cache.Inputs(kernel)


def test_the_package_extends_numba_only_with_intrinsics():
    """An overload or lowering changes the code of kernels that never name it, so no key sees it."""
    allowed = {"numba.extending": {"intrinsic"}}
    for path in (REPO / "pwrdrive").rglob("*.py"):
        text = path.read_text()
        if path.name == "jit_cache.py" or "nb" not in text and "numba" not in text:
            continue
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("numba."):
                names = {a.name for a in node.names}
                assert names <= allowed.get(node.module, set()), f"{path}: {node.module} {names}"
            if isinstance(node, ast.Import):
                assert not any(a.name.startswith("numba.") for a in node.names), path
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                extending = node.value.id in ("nb", "numba") and node.attr in (
                    "extending", "core", "experimental", "typed")  # fmt: skip
                assert not extending, f"{path}: {node.value.id}.{node.attr}"
