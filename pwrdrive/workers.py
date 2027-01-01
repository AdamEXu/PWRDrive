"""Pools of worker processes that never outlive the program that started them.

A worker ends as soon as its parent is gone, however it went. A pool does not start while the
machine is short of memory, and holds back its next jobs when that happens later. The limits are
`--max-swap-gb` and `--min-free-gb` where a program has them, else PWRDRIVE_MAX_SWAP_GB and
PWRDRIVE_MIN_FREE_GB.
"""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import os
import signal
import struct
import subprocess
import sys
import termios
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import connection, get_context, parent_process

MAX_SWAP = "PWRDRIVE_MAX_SWAP_GB"
MIN_FREE = "PWRDRIVE_MIN_FREE_GB"
LIMITS = {MAX_SWAP: 2.0, MIN_FREE: 4.0}
CHECK_S = 5.0
REMIND_S = 300.0

_go = None
_first = True


def limit(name: str) -> float:
    return float(os.environ.get(name) or LIMITS[name])


class _Limit(argparse.Action):
    def __call__(self, parser, namespace, value, option=None):
        os.environ[self.const] = str(value)


def add_memory_options(parser: argparse.ArgumentParser) -> None:
    for option, name, text in (
        ("--max-swap-gb", MAX_SWAP, "no new jobs with more swap than this in use"),
        ("--min-free-gb", MIN_FREE, "no new jobs with less memory than this free"),
    ):
        parser.add_argument(
            option, action=_Limit, const=name, type=float, metavar="GB",
            default=argparse.SUPPRESS, help=f"{text} (default {LIMITS[name]:g})",
        )  # fmt: skip


def swap_used_mb() -> float:
    return memory_gb()[1] * 1024


def memory_gb() -> tuple[float, float]:
    """Memory that is free or can be freed at once, and swap in use."""
    if sys.platform != "darwin":
        with open("/proc/meminfo") as f:
            kb = {k: int(v.split()[0]) for k, v in (line.split(":") for line in f)}
        return kb["MemAvailable"] / 2**20, (kb["SwapTotal"] - kb["SwapFree"]) / 2**20
    names = ("hw.memsize", "kern.memorystatus_level", "vm.swapusage")
    size, percent, swap = subprocess.run(
        ["/usr/sbin/sysctl", "-n", *names], capture_output=True, text=True, check=True
    ).stdout.splitlines()
    used = float(swap.split("used = ")[1].split("M")[0])
    return int(size) / 2**30 * int(percent) / 100, used / 1024


def memory_trouble() -> str:
    free, swap = memory_gb()
    found = []
    if swap > limit(MAX_SWAP):
        found.append(f"{swap:.1f} GB of swap in use, the limit is {limit(MAX_SWAP):g}")
    if free < limit(MIN_FREE):
        found.append(f"{free:.1f} GB of memory free, {limit(MIN_FREE):g} needed")
    return " and ".join(found)


def _say(text: str) -> None:
    print(f"{time.strftime('%T')} {text}", file=sys.stderr, flush=True)


def _paused(trouble: str) -> None:
    _say(f"PAUSED, no new jobs start: {trouble}. Goes on by itself once memory is free. "
         f"{MAX_SWAP} and {MIN_FREE} set other limits for a new start.")  # fmt: skip


def _check_before_start() -> None:
    global _first
    trouble = memory_trouble()
    if trouble and _first:
        raise SystemExit(
            f"NOT STARTED: {trouble}. Close something (leftover Python workers?), or set other "
            f"limits with {MAX_SWAP} and {MIN_FREE}."
        )
    _first = False
    while trouble:
        _paused(trouble)
        time.sleep(REMIND_S / 10)
        trouble = memory_trouble()


def exit_with_parent() -> None:
    """Ends this process when the one that started it is gone.

    A thread alone would not do: compiled code can hold the GIL for minutes. The kernel therefore
    also sends SIGIO when the parent's end of the pipe closes, and its handler is libc's _exit.
    """
    pipe = parent_process().sentinel
    libc = ctypes.CDLL(None)
    libc.signal.argtypes, libc.signal.restype = (ctypes.c_int, ctypes.c_void_p), ctypes.c_void_p
    libc.signal(signal.SIGIO, ctypes.cast(libc._exit, ctypes.c_void_p))
    if sys.platform == "darwin":
        # F_SETOWN on a macOS pipe signals the leader of the process group instead.
        fcntl.ioctl(pipe, termios.TIOCSPGRP, struct.pack("i", os.getpid()))
    else:
        fcntl.fcntl(pipe, fcntl.F_SETOWN, os.getpid())
    fcntl.fcntl(pipe, fcntl.F_SETFL, fcntl.fcntl(pipe, fcntl.F_GETFL) | os.O_ASYNC)

    def watch() -> None:
        connection.wait([pipe])
        os._exit(1)

    threading.Thread(target=watch, name="exit with parent", daemon=True).start()


def _start(go, initializer, initargs) -> None:
    global _go
    _go = go
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    exit_with_parent()
    if initializer:
        initializer(*initargs)


def _job(fn, /, *args, **kwargs):
    _go.wait()
    return fn(*args, **kwargs)


class WorkerPool(ProcessPoolExecutor):
    """ProcessPoolExecutor whose workers end with the parent and whose jobs wait for memory.

    Leaving its `with` block by Ctrl-C or SystemExit kills the workers instead of waiting for
    their jobs. SIGTERM keeps its default action: the parent dies, and the workers with it.

    Jobs wait for as long as memory is short, so a caller must not hold large results while it
    waits for the next one: have the jobs write them to files.
    """

    def __init__(self, workers: int, start: str | None = None, initializer=None, initargs=()):
        _check_before_start()
        context = get_context(start)
        self._go = context.Event()
        self._go.set()
        super().__init__(workers, context, _start, (self._go, initializer, initargs))
        self._children = self._processes  # shutdown() drops the executor's own reference
        self._ended = threading.Event()
        self._guard: threading.Thread | None = None

    def submit(self, fn, /, *args, **kwargs):
        future = super().submit(_job, fn, *args, **kwargs)
        if self._guard is None:
            self._guard = threading.Thread(target=self._watch_memory, daemon=True)
            self._guard.start()
        return future

    def _watch_memory(self) -> None:
        said = 0.0
        while not self._ended.wait(CHECK_S):
            trouble = memory_trouble()
            if trouble:
                self._go.clear()
                if not said or time.monotonic() - said > REMIND_S:
                    _paused(trouble)
                    said = time.monotonic()
            elif said:
                self._go.set()
                _say("memory is free again, going on")
                said = 0.0
        self._go.set()

    def kill(self) -> None:
        for process in list(self._children.values()):
            process.kill()

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        super().shutdown(wait, cancel_futures=cancel_futures)
        if wait:
            self._ended.set()

    def __exit__(self, kind, error, trace):
        if kind is not None and not issubclass(kind, Exception):
            self.kill()
        try:
            return super().__exit__(kind, error, trace)
        except BaseException:
            self.kill()
            raise
