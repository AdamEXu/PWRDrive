"""Bitwise fingerprint of the batched belief layer, for refactors that must not change it.

    uv run python scripts/belief_diag/equiv.py            # print fingerprint
    uv run python scripts/belief_diag/equiv.py --save ref.json
    uv run python scripts/belief_diag/equiv.py --check ref.json

The fingerprint is a hash of every belief field over the whole run, plus per-world track
counts. Two worlds are driven with different poses and a shared RNG stream, so a change
that silently collapses per-world independence shows up as a hash mismatch AND as identical
per-world counts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from throughput import DT, FIELD_L, FIELD_W, scene, wander  # noqa: E402

from pwrdrive.belief.batched import BatchedBeliefPipeline  # noqa: E402


def fingerprint(worlds=3, robots=4, n_fuel=160, ticks=140, seed=11):
    rng = np.random.default_rng(seed)
    pose0, z, fuel, vis = scene(rng, worlds, robots, n_fuel)
    ego = np.broadcast_to(np.arange(robots), (worlds, robots)).copy()
    pipe = BatchedBeliefPipeline(worlds, robots, ego, FIELD_L, FIELD_W)
    pipe.reset(0.0)

    h = hashlib.blake2b(digest_size=16)
    n_alive = np.zeros((worlds, robots), np.int64)
    conf_sum = 0.0
    for i in range(ticks):
        t = DT * i
        b = pipe.step(t, DT, wander(pose0, t), z, fuel, vis, rng)
        for arr in (b.pos, b.vel, b.conf, b.age, b.identity):
            h.update(np.ascontiguousarray(arr, np.float32).tobytes())
        for arr in (b.kind, b.alive):
            h.update(np.ascontiguousarray(arr).tobytes())
        n_alive += b.alive.sum(-1)
        conf_sum += float(b.conf.sum())
    return {
        "hash": h.hexdigest(),
        "alive_per_world": n_alive.sum(-1).tolist(),
        "conf_sum": round(conf_sum, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--save")
    ap.add_argument("--check")
    args = ap.parse_args()
    fp = fingerprint()
    print(json.dumps(fp, indent=2))
    if args.save:
        Path(args.save).write_text(json.dumps(fp, indent=2))
    if args.check:
        ref = json.loads(Path(args.check).read_text())
        same = ref == fp
        print("BITWISE IDENTICAL" if same else "CHANGED")
        for k in ref:
            if ref[k] != fp[k]:
                print(f"  {k}: {ref[k]} -> {fp[k]}")
        sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
