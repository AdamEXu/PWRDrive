"""Numba's on-disk cache keyed by what a kernel is compiled from, in one folder for all checkouts.

Numba's own cache keeps a kernel as long as the file it is written in stays the same. That throws
it away for a comment, and keeps it when a function it calls in another file has changed. Here
the key holds the bytecode of the kernel and of everything compiled into it, the values of the
globals, defaults and closures they freeze, the compile options, the argument types, numba's
settings, the versions and the CPU. A kernel that uses anything `Inputs` does not know how to
describe is compiled in every process, with a warning, and never stored.

What a key cannot see is numba's global tables, so the package must not register overloads or
lowerings of its own (tests/test_jit_cache.py checks).

Kernels take `nb` from here, so that none is made before the cache is in place. The package itself
does not import this: `pwrdrive.dash_sim` sets numba's thread count before numba is imported.

The folder is `$NUMBA_CACHE_DIR/pwrdrive-kernels`, or the same name in the user's cache folder.
"""

from __future__ import annotations

import builtins
import contextlib
import dis
import enum
import hashlib
import inspect
import itertools
import os
import pickle
import secrets
import sys
import time
import types as pytypes
import uuid
import warnings
from pathlib import Path

import llvmlite
import numba as nb
import numpy as np
from numba import types
from numba.core import bytecode, config, sigutils
from numba.core.caching import _Cache
from numba.core.compiler import CompileResult
from numba.core.compiler_lock import global_compiler_lock
from numba.core.dispatcher import Dispatcher
from numba.core.errors import NumbaWarning
from numba.core.extending import _Intrinsic
from numba.core.registry import CPUDispatcher
from numba.core.serialize import dumps
from numba.core.target_extension import dispatcher_registry, target_registry
from numba.core.typing.templates import Signature, _IntrinsicTemplate
from numba.misc.appdirs import AppDirs

NUMBA = "0.68.1"
MAX_BYTES = 2 << 30
MAX_AGE_S = 30 * 86400
_LIBRARIES = {"builtins", "math", "cmath", "operator", "numpy", "numba", "llvmlite"}
_NOT_IN_CODE = {"CACHE_DIR", "CACHE_LOCATOR_CLASSES", "DEBUG_CACHE", "NUMBA_NUM_THREADS",
                "NUMBA_DEFAULT_NUM_THREADS", "_NUMBA_NUM_THREADS"}  # fmt: skip
_REACHES_PAST_NAMES = {"globals", "locals", "vars", "eval", "exec", "__import__", "__globals__",
                       "__dict__", "compile_internal", "compile_subroutine"}  # fmt: skip
_BY_NAME = (types.Integer, types.Float, types.Complex, types.Boolean, types.NoneType,
            types.RawPointer, types.UnicodeType, types.SliceType)  # fmt: skip
_VERSIONS = (hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), sys.version,
             nb.__version__, llvmlite.__version__, np.__version__)  # fmt: skip


class Unknown(Exception):
    """Something that may change the machine code and that a key cannot describe."""


def _sha256(described) -> str:
    return hashlib.sha256(repr(described).encode()).hexdigest()


def _is_library(name) -> bool:
    return isinstance(name, str) and name.partition(".")[0] in _LIBRARIES


_intrinsics_run_from: dict[_Intrinsic, set[str | None]] = {}


class Inputs:
    """What a kernel or an intrinsic is made from, as nested tuples of plain values."""

    def __init__(self, root: Dispatcher | _Intrinsic):
        self._kernels: dict[int, tuple[Dispatcher, tuple]] = {}
        self._intrinsics: dict[int, _Intrinsic] = {}
        self._functions: list[tuple[pytypes.FunctionType, bool]] = []
        self._index: dict[tuple[pytypes.FunctionType, bool], int] = {}
        self._refs: list[tuple[pytypes.FunctionType, bool]] = []
        self._own: dict[tuple[pytypes.FunctionType, bool], tuple] = {}
        self._root = root
        self.described, done = self.value(root), 0
        while done < len(self._functions):
            f, host = self._functions[done]
            self._refs = []
            own = self._function(f, host)
            self._own[f, host] = _sha256(own), tuple(self._refs)
            done += 1
        self._settings = _settings()

    def content(self, made: Dispatcher | _Intrinsic) -> str:
        """The key of all that `made`, which is one of these, is made from now."""
        if isinstance(made, _Intrinsic):
            options, start = None, (made._defn, True)
        else:
            options, start = self._kernels[id(made)][1], (made.py_func, False)
        index, found = {start: 0}, [start]
        for function in found:
            for ref in self._own[function][1]:
                if ref not in index:
                    index[ref] = len(found)
                    found.append(ref)
        graph = [(self._own[f][0], [index[r] for r in self._own[f][1]]) for f in found]
        return _sha256((self._settings, options, graph))

    def _ref(self, function, host: bool):
        key = (function, host)
        self._refs.append(key)
        if key not in self._index:
            self._index[key] = len(self._functions)
            self._functions.append((function, host))
        return "function"

    def linked_as_described(self) -> bool:
        """Whether all code in this process that a kernel here may link, compiled or loaded, was
        only ever made from what it is described as now. Numba keeps the code of a callee, and
        what an intrinsic returned, after a global they read has been assigned to. A kernel that
        is still being compiled further up calls this one: its code is not there to be stored."""
        for d, _ in self._kernels.values():
            if not isinstance(d, KernelDispatcher):
                continue
            if d is not self._root and d.is_compiling.counter:
                return False
            if d.built_from - {self.content(d)} or d.overloads and not d.built_from:
                return False
        return all(_intrinsics_run_from.get(i, set()) <= {self.content(i)}
                   for i in self._intrinsics.values())  # fmt: skip

    def _function(self, f, host: bool):
        if host and (past := _names(f.__code__) & _REACHES_PAST_NAMES):
            raise Unknown(f"{', '.join(sorted(past))} in {f.__qualname__}")
        cells = []
        for cell in f.__closure__ or ():
            try:
                cells.append(self.value(cell.cell_contents, host))
            except ValueError:
                raise Unknown(f"an empty closure cell of {f.__qualname__}") from None
        return (
            f.__module__, f.__qualname__, host, _code(f.__code__),
            tuple((path, self._global(f, path, host)) for path in _global_paths(f.__code__)),
            self.value(f.__defaults__, host),
            f.__kwdefaults__ and tuple(
                (k, self.value(v, host)) for k, v in sorted(f.__kwdefaults__.items())),
            tuple(cells),
        )  # fmt: skip

    def _global(self, f, path, host: bool):
        name, *attributes = path
        if name in f.__globals__:
            v = f.__globals__[name]
        elif hasattr(builtins, name):
            v = getattr(builtins, name)
        else:
            raise Unknown(f"the global {name} of {f.__qualname__}, which is not defined")
        library = False
        for a in attributes:
            if not isinstance(v, pytypes.ModuleType):
                break
            library = _is_library(v.__name__)
            try:
                v = getattr(v, a)
            except AttributeError:
                raise Unknown(f"{'.'.join(path)} in {f.__qualname__}") from None
        try:
            return self.value(v, host)
        except Unknown:
            home = getattr(v, "__module__", None)
            if library and not isinstance(v, pytypes.ModuleType) and _is_library(home or "numpy"):
                return "library", path
            raise Unknown(f"{'.'.join(path)} in {f.__qualname__}: {type(v).__name__}") from None

    def value(self, v, host: bool = False):
        kind = type(v)
        if v is None or kind in (bool, int, str, bytes):
            return kind.__name__, repr(v)
        if kind is float:
            return "float", v.hex()
        if kind is complex:
            return "complex", v.real.hex(), v.imag.hex()
        if kind is tuple:
            return "tuple", tuple(self.value(x, host) for x in v)
        if isinstance(v, tuple) and hasattr(kind, "_fields"):
            return self._named_tuple(kind, host), tuple(self.value(x, host) for x in v)
        if isinstance(v, enum.Enum):
            return self._enum(kind), v.name
        if isinstance(v, enum.EnumMeta):
            return self._enum(v)
        if isinstance(v, np.dtype):
            return self._dtype(v)
        if isinstance(v, np.generic):
            return "scalar", self._dtype(v.dtype), v.tobytes()
        if kind is np.ndarray:
            f = v.flags
            layout = (f.c_contiguous, f.f_contiguous, f.aligned, f.writeable)
            data = hashlib.sha256(v.tobytes()).hexdigest()
            return "array", self._dtype(v.dtype), v.shape, v.strides, layout, data
        if isinstance(v, Dispatcher):
            return self._dispatcher(v)
        if isinstance(v, _Intrinsic):
            options = tuple((k, self.value(x, True)) for k, x in sorted(v._ctor_kwargs.items()))
            self._intrinsics[id(v)] = v
            return "intrinsic", v._name, v._prefer_literal, options, self._ref(v._defn, True)
        if isinstance(v, types.ExternalFunction):
            return "external", v.symbol, self.type(v.sig)
        if isinstance(v, (types.Type, Signature)):
            return self.type(v)
        if isinstance(v, type) and issubclass(v, tuple) and hasattr(v, "_fields"):
            return self._named_tuple(v, host)
        if host and isinstance(v, pytypes.FunctionType) and not _is_library(v.__module__):
            return self._ref(v, True)
        home, name = getattr(v, "__module__", None), getattr(v, "__qualname__", None)
        if kind is np.ufunc:
            home, name = "numpy", v.__name__
        if _is_library(home) and name:
            found = sys.modules.get(home)
            for part in name.split("."):
                found = getattr(found, part, None)
            if found is v and not (home == "builtins" and name in _REACHES_PAST_NAMES):
                return "library", home, name
        raise Unknown(repr(v)[:200])

    def _named_tuple(self, cls, host: bool):
        defaults = tuple((k, self.value(x, host)) for k, x in cls._field_defaults.items())
        return "namedtuple", cls.__module__, cls.__qualname__, cls._fields, defaults

    def _enum(self, cls):
        members = tuple((k, self.value(m.value)) for k, m in cls.__members__.items())
        return "enum", cls.__module__, cls.__qualname__, issubclass(cls, enum.IntEnum), members

    def _dtype(self, d):
        if d.hasobject:
            raise Unknown(f"the dtype {d}")
        fields = tuple((n, self._dtype(f[0]), f[1:]) for n, f in (d.fields or {}).items())
        part = d.subdtype and (self._dtype(d.subdtype[0]), d.subdtype[1])
        return "dtype", d.str, d.itemsize, d.alignment, d.isalignedstruct, d.names, fields, part

    def _dispatcher(self, d):
        pipeline = d._compiler.pipeline_class
        if not _is_library(pipeline.__module__):
            raise Unknown(f"the compiler pipeline {pipeline}")
        if not isinstance(d, KernelDispatcher) and not _is_library(d.py_func.__module__):
            raise Unknown(f"{d.py_func.__qualname__}, compiled before this cache was in place")
        # Numba reads the defaults when the dispatcher is made, not when it compiles.
        parameters = d._compiler.pysig.parameters.values()
        options = (
            pipeline.__qualname__,
            tuple((k, self.value(v, True)) for k, v in sorted(d.targetoptions.items())),
            tuple((k, self.type(v)) for k, v in sorted(d.locals.items())),
            tuple((p.name, self.value(p.default)) for p in parameters if p.default is not p.empty),
        )
        self._kernels[id(d)] = d, options
        if d._can_compile:
            declared = getattr(d, "declared", ())
            fixed = [d.overloads[a].signature for a in declared if a in d.overloads]
        else:
            fixed = d.nopython_signatures
        return ("compiled", self._ref(d.py_func, False), options, d._can_compile,
                tuple(map(self.type, fixed)))  # fmt: skip

    def type(self, t):
        kind = type(t)
        name = kind.__name__
        if isinstance(t, Signature):
            if t.recvr is not None:
                raise Unknown(str(t))
            return "signature", self.type(t.return_type), tuple(map(self.type, t.args))
        if isinstance(t, types.Literal):
            return name, self.value(t.literal_value)
        if kind is types.Omitted:
            return name, self.value(t.value)
        if kind in (types.Array, types.NestedArray):
            shape = t.shape if kind is types.NestedArray else None
            return name, self.type(t.dtype), t.ndim, t.layout, t.mutable, t.aligned, shape
        if kind is types.Record:
            fields = tuple((n, self.type(f.type), f.offset, f.alignment, f.title)
                           for n, f in t.fields.items())  # fmt: skip
            return name, fields, t.size, t.aligned
        if kind in (types.Tuple, types.UniTuple):
            return name, tuple(map(self.type, t.types))
        if kind in (types.NamedTuple, types.NamedUniTuple):
            return name, self._named_tuple(t.instance_class, True), tuple(map(self.type, t.types))
        if isinstance(t, (types.EnumMember, types.EnumClass)):
            return name, self._enum(t.instance_class), self.type(t.dtype)
        if kind is types.Optional:
            return name, self.type(t.type)
        if kind is types.NumberClass:
            return name, self.type(t.instance_type)
        if isinstance(t, _BY_NAME):
            return name, str(t)
        raise Unknown(f"the type {t}")


_codes: dict[int, tuple] = {}


def _once(make):
    def made(code):
        key = (make, id(code))
        if key not in _codes:
            _codes[key] = (code, make(code))
        return _codes[key][1]

    return made


@_once
def _code(code):
    """Everything in a code object but file, line numbers and an unused docstring."""
    consts = [_constant(c) for c in code.co_consts]
    if consts and code.co_flags & inspect.CO_NEWLOCALS and isinstance(code.co_consts[0], str):
        read = {i.arg for i in dis.get_instructions(code) if i.opcode in dis.hasconst}
        if 0 not in read:
            consts[0] = "docstring"
    return (code.co_name, code.co_code, tuple(consts), code.co_names, code.co_varnames,
            code.co_freevars, code.co_cellvars, code.co_argcount, code.co_posonlyargcount,
            code.co_kwonlyargcount, code.co_flags, code.co_exceptiontable)  # fmt: skip


def _constant(c):
    if isinstance(c, pytypes.CodeType):
        return _code(c)
    if isinstance(c, (tuple, frozenset)):
        parts = tuple(_constant(x) for x in c)
        return type(c).__name__, parts if isinstance(c, tuple) else tuple(sorted(parts, key=repr))
    if isinstance(c, float):
        return "float", c.hex()
    if isinstance(c, complex):
        return "complex", c.real.hex(), c.imag.hex()
    return type(c).__name__, repr(c)


def _names(code) -> set[str]:
    inner = (_names(c) for c in code.co_consts if isinstance(c, pytypes.CodeType))
    return set(code.co_names).union(*inner)


@_once
def _global_paths(code):
    """The globals a function reads, each with the attributes read straight off it."""
    paths, path = set(), None
    for i in dis.get_instructions(code):
        if i.opname == "EXTENDED_ARG":
            continue
        if i.opname in ("IMPORT_NAME", "LOAD_NAME", "STORE_GLOBAL", "DELETE_GLOBAL"):
            raise Unknown(f"{i.opname} in {code.co_qualname}")
        if i.opname == "LOAD_GLOBAL":
            if path:
                paths.add(path)
            path = (i.argval,)
        elif i.opname == "LOAD_ATTR" and path:
            path = (*path, i.argval)
        elif path:
            paths.add(path)
            path = None
    if path:
        paths.add(path)
    for c in code.co_consts:
        if isinstance(c, pytypes.CodeType):
            paths.update(_global_paths(c))
    return tuple(sorted(paths))


def _settings():
    return tuple(sorted((k, repr(v)) for k, v in vars(config).items()
                        if k.isupper() and k not in _NOT_IN_CODE))  # fmt: skip


def kernel_key(inputs: Inputs, kernel: Dispatcher, sig) -> str:
    args, returns = sigutils.normalize_signature(sig)
    signature = (tuple(map(inputs.type, args)), returns and inputs.type(returns))
    codegen = kernel.targetctx.codegen().magic_tuple()
    return _sha256((_VERSIONS, codegen, signature, inputs.described, inputs.content(kernel)))


def folders() -> list[Path]:
    """Where kernels are looked for; they are written to the first that can be written to."""
    home = config.CACHE_DIR or AppDirs(appname="pwrdrive", appauthor=False).user_cache_dir
    return [Path(home) / "pwrdrive-kernels", Path(__file__).parent / "__pycache__" / "kernels"]


_warned: set[str] = set()


def _warn(message: str) -> None:
    if message not in _warned:
        _warned.add(message)
        warnings.warn(message, NumbaWarning, stacklevel=2)


class KernelCache(_Cache):
    """One file for each kernel and signature: the SHA-256 of the rest, then a pickle."""

    def __init__(self, kernel: Dispatcher):
        self._kernel = kernel
        self._enabled = True
        self._looked_up: dict = {}

    @property
    def cache_path(self):
        return str(folders()[0])

    def enable(self):
        self._enabled = True

    def disable(self):
        self._enabled = False

    def flush(self):
        """Nothing to do: a kernel whose inputs changed has another key."""

    def _key(self, sig) -> tuple[str | None, Inputs | None]:
        try:
            inputs = Inputs(self._kernel)
            return kernel_key(inputs, self._kernel, sig), inputs
        except Unknown as e:
            f = self._kernel.py_func
            _warn(f"{f.__module__}.{f.__qualname__} is compiled anew in every process: {e}")
            return None, None

    def load_overload(self, sig, target_context):
        if not self._enabled:
            return None
        target_context.refresh()
        key = self._looked_up[sig] = self._key(sig)[0]
        if key is None:
            return None
        args, _ = sigutils.normalize_signature(sig)
        for folder in folders():
            path = folder / self._file(key)
            try:
                data = path.read_bytes()
            except OSError:
                continue
            if hashlib.sha256(data[32:]).digest() != data[:32]:
                continue
            try:
                stored, parts = pickle.loads(data[32:])
                if stored != tuple(args):
                    continue
                made = CompileResult._rebuild(target_context, *parts)
            except Exception as e:
                _warn(f"{path} cannot be loaded, compiling instead: {e!r}")
                continue
            with contextlib.suppress(OSError):
                os.utime(path)
            return made
        return None

    def save_overload(self, sig, cres):
        key = self._looked_up.pop(sig, None)
        if not self._enabled or key is None:
            return
        if any(not x.can_cache for x in cres.lifted) or cres.library.has_dynamic_globals:
            f = self._kernel.py_func
            _warn(f"{f.__module__}.{f.__qualname__} is compiled anew in every process: "
                  "it holds an address or a large global array")  # fmt: skip
            return
        # A global that was assigned to while numba compiled may be in the code or not.
        now, inputs = self._key(sig)
        if now != key or not inputs.linked_as_described():
            return
        args, _ = sigutils.normalize_signature(sig)
        data = dumps((tuple(args), cres._reduce()))
        for folder in folders():
            try:
                _write(folder / self._file(key), hashlib.sha256(data).digest() + data)
            except OSError:
                continue
            _keep_within_limit(folder, len(data))
            return
        _warn(f"compiled kernels cannot be kept: no writable folder in {folders()}")

    def _file(self, key: str) -> str:
        return f"{self._kernel.py_func.__name__}-{key}.kernel"


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{uuid.uuid4().hex}.part")
    try:
        part.write_bytes(data)
        os.replace(part, path)
    except OSError:
        part.unlink(missing_ok=True)
        raise


_sizes: dict[Path, int] = {}


def _keep_within_limit(folder: Path, written: int) -> None:
    size = _sizes.get(folder, MAX_BYTES) + written
    _sizes[folder] = prune(folder, MAX_BYTES) if size > MAX_BYTES else size


def prune(folder: Path, max_bytes: int = MAX_BYTES, max_age_s: float = MAX_AGE_S) -> int:
    """Removes the kernels not used for longest, down to `max_bytes`, and any past `max_age_s`.
    Returns the bytes that are left."""
    files = []
    for path in [*folder.glob("*.kernel"), *folder.glob("*.part")]:
        with contextlib.suppress(OSError):
            s = path.stat()
            files.append((s.st_mtime, s.st_size, path))
    now, total, left = time.time(), 0, 0
    for used, size, path in sorted(files, reverse=True):
        total += size
        old = now - used > (3600 if path.suffix == ".part" else max_age_s)
        if old or total > max_bytes:
            with contextlib.suppress(OSError):
                path.unlink()
        else:
            left += size
    return left


def _content_now(made: Dispatcher | _Intrinsic) -> str | None:
    """None, which no content equals, if it cannot be told or older code may be linked."""
    try:
        inputs = Inputs(made)
    except Unknown:
        return None
    return inputs.content(made) if inputs.linked_as_described() else None


class KernelDispatcher(CPUDispatcher):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.built_from: set[str | None] = set()
        self.declared: dict[tuple, None] = {}

    def enable_caching(self):
        self._cache = KernelCache(self)

    def compile(self, sig):
        args, returns = sigutils.normalize_signature(sig)
        args = tuple(args)
        if args in self.overloads:
            return super().compile(sig)
        with global_compiler_lock:
            self.built_from.add(_content_now(self))
            try:
                entry = super().compile(sig)
            finally:
                self.built_from.add(_content_now(self))
            self.declared.pop(args, None)
            if returns is not None:
                self.declared[args] = None
            return entry


def _run_intrinsic(self, args, kws, run=_IntrinsicTemplate.generic):
    intrinsic, call = self.key, (self.context, args, tuple(kws.items()))
    if call in self._impl_cache or _is_library(intrinsic._defn.__module__):
        return run(self, args, kws)
    contents = _intrinsics_run_from.setdefault(intrinsic, set())
    contents.add(_content_now(intrinsic))
    try:
        return run(self, args, kws)
    finally:
        contents.add(_content_now(intrinsic))


def _fresh_symbol_names() -> None:
    """Numba tells two compiled functions of one name apart by a count that starts at 1 in every
    process, so kernels that two processes stored could define one symbol for different code. It
    needs the names to be unique (`numba.core.funcdesc`), so each process counts from its own
    random start."""
    bytecode.FunctionIdentity._unique_ids = itertools.count(secrets.randbits(62))


def _install() -> None:
    """Makes every `njit(cache=True)` from now on use this cache."""
    if nb.__version__ != NUMBA:
        _warn(f"pwrdrive.jit_cache is made for numba {NUMBA}: numba's own cache is used")
        return
    cpu = target_registry["cpu"]
    if dispatcher_registry[cpu] is KernelDispatcher:
        return
    del dispatcher_registry[cpu]
    dispatcher_registry[cpu] = KernelDispatcher
    for template in _IntrinsicTemplate.__subclasses__():
        if template._impl_cache:
            _intrinsics_run_from[template.key] = {None}
    _IntrinsicTemplate.generic = _run_intrinsic
    _fresh_symbol_names()
    os.register_at_fork(after_in_child=_fresh_symbol_names)


_install()
