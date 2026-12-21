"""Numba's parfor pass drops a store at the prange index into an array unpacked from a tuple
argument, and turns later reads of that element into the stored value. With a record dtype the
read then aliases the source record, so `A[q] = S[q]; A[q].rng = 7` writes into S.

    uv run python scripts/numba_prange_tuple_store_repro.py

The cause is `numba.parfors.parfor.remove_dead_parfor` (0.68.1): `_update_parfor_get_setitems`
forwards `A[i] = v; x = A[i]` to `x = v`, and the dead-setitem sweep drops `A[i] = v`, both for
any A that is neither live after the loop nor an alias of an argument. `find_potential_aliases`
in `numba.core.ir_utils` does not follow `exhaust_iter`, the step of `a, b = pair`, so arrays
unpacked from a tuple argument are aliases of nothing (`a = pair[0]` is followed and is safe).
"""

from __future__ import annotations

import numba as nb
import numpy as np

REC = np.dtype([("tick", np.int64), ("rng", np.uint64)])


@nb.njit(parallel=True)
def floats(pair):
    a, _ = pair
    for q in nb.prange(a.shape[0]):
        a[q] = 3.0


@nb.njit(parallel=True)
def records(S, pair):
    a, _ = pair
    for q in nb.prange(S.shape[0]):
        a[q] = S[q]
        a[q].rng = np.uint64(7)


@nb.njit(parallel=True)
def records_passed_alone(S, a):
    for q in nb.prange(S.shape[0]):
        a[q] = S[q]
        a[q].rng = np.uint64(7)


def run() -> None:
    a = np.zeros(4)
    floats((a, a.copy()))
    print(f"floats from a tuple:  a = {a.tolist()}  (expected 3.0 each)")
    for name in ("records_passed_alone", "records"):
        S = np.zeros(4, REC)
        S["tick"], S["rng"] = 5, 1
        A = np.zeros(4, REC)
        if name == "records":
            records(S, (A, A.copy()))
        else:
            records_passed_alone(S, A)
        print(f"{name:20s}  A = {A.tolist()}  S = {S.tolist()}  (expected A (5, 7), S (5, 1))")


if __name__ == "__main__":
    run()
