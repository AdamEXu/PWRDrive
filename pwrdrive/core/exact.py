"""Compiled maths that gives the same last digit as the Python and numpy it stands in for."""

from __future__ import annotations

import ctypes
import math
from pathlib import Path

import llvmlite.binding as llvm
import mujoco
from numba import types
from numba.extending import intrinsic

from pwrdrive.jit_cache import nb

njit = nb.njit(cache=True, error_model="numpy", nogil=True)

# Under its own name: LLVM makes one call of a sine and a cosine, which rounds the sine differently.
llvm.add_symbol("pwrdrive_sin", ctypes.cast(ctypes.CDLL(None).sin, ctypes.c_void_p).value)
sin = types.ExternalFunction("pwrdrive_sin", types.float64(types.float64))


def mujoco_library() -> ctypes.CDLL:
    """The MuJoCo library Python's own bindings have loaded."""
    here = Path(mujoco.__file__).parent
    return ctypes.CDLL(str(next(p for p in here.glob("libmujoco*") if p.is_file())))


@intrinsic
def fma(typingctx, a, b, c):
    def codegen(context, builder, sig, args):
        return builder.fma(*args)

    return types.float64(types.float64, types.float64, types.float64), codegen


@njit
def python_hypot(x, y):
    """`math.hypot`, which Python does not take from the C library and rounds better."""
    most = max(abs(x), abs(y))
    if most == 0.0:
        return 0.0
    scale = math.ldexp(1.0, -math.frexp(most)[1])
    total, low, lost = 1.0, 0.0, 0.0
    for v in (x * scale, y * scale):
        square = v * v
        low += fma(v, v, -square)
        total, was = total + square, total
        lost += (was - total) + square
    h = math.sqrt(total - 1.0 + (low + lost))
    square = -h * h
    low += fma(-h, h, -square)
    total, was = total + square, total
    lost += (was - total) + square
    return (h + (total - 1.0 + (low + lost)) / (2.0 * h)) / scale
