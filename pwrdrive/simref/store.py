"""Playing scenarios in several processes, and the numbers kept of them."""

from __future__ import annotations

import gzip
import hashlib
import importlib
import json
import math
import os
import re
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .api import run
from .behaviours import ALL, Behaviour
from .scenario import save

HERE = Path(__file__).parent / "reference"
MUJOCO = "pwrdrive.simref.mujoco_sim:MujocoSim"
CHUNK = 25
_sims: dict[tuple[str, str], object] = {}


tell = partial(print, flush=True)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", text.lower()).strip("-")


def simulator(where: str, changes: str = ""):
    module, name = where.split(":")
    make = getattr(importlib.import_module(module), name)
    return make(changes) if changes else make()


def numbers(value) -> list[float]:
    """Six digits of whatever a measurement gave; what is not finite did not happen."""
    flat = np.atleast_1d(np.asarray(value, dtype=float)).ravel()
    return [float(f"{v:.6g}") for v in flat if math.isfinite(v)]


def _quiet() -> None:
    os.nice(max(0, 15 - os.nice(0)))


def _work(where, changes, split, name, condition, seeds, runs, raw):
    if (where, changes) not in _sims:
        _sims.clear()
        _sims[where, changes] = simulator(where, changes)
    sim, b = _sims[where, changes], ALL[name]
    chosen = [s for s in b.scenarios(split, runs) if s.condition == condition]
    out, absent = [], set()
    for k in seeds:
        rec = run(sim, chosen[k])
        got = b.measure(rec)
        absent |= rec.absent
        out.append((k, {m: numbers(got.get(m, math.nan)) for m in b.metrics}))
        if raw:
            folder = Path(raw) / split / slug(name) / slug(condition)
            rec.save(folder / f"{chosen[k].seed}.npz")
    return name, condition, out, sorted(absent)


def _steady(value):
    if isinstance(value, float):
        return round(value, 6) + 0.0
    if isinstance(value, dict):
        return {k: _steady(v) for k, v in value.items()}
    return [_steady(v) for v in value] if isinstance(value, list | tuple) else value


def fingerprint(scenarios) -> str:
    """The same on ARM and x86, whose sines differ in the last digit."""
    text = json.dumps([_steady(s.to_json()) for s in scenarios], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def git(*args) -> str:
    done = subprocess.run(["git", *args], capture_output=True, text=True, cwd=Path(__file__).parent)
    return done.stdout.strip() if done.returncode == 0 else ""


def landed(branch: str) -> bool:
    return any(
        git("rev-parse", "-q", "--verify", r)
        and git("merge-base", r, "HEAD") == git("rev-parse", r)
        for r in (branch, f"origin/{branch}")
    )


def play(
    names,
    *,
    where=MUJOCO,
    changes="",
    split="reference",
    runs=None,
    full=False,
    procs=2,
    raw=None,
    out: Path | None = None,
    say=tell,
) -> dict[str, dict]:
    """The numbers of these behaviours, by name. `full`: as many runs as behaviours that wait for
    another branch should have in the end."""
    began, jobs, results, features = time.time(), [], {}, simulator(where).features
    for name in names:
        b: Behaviour = ALL[name]
        if set(b.needs) - set(features):
            say(f"skipped: {name} (this simulator has no {', '.join(b.needs)})")
            continue
        n = runs or (b.runs if full else None)
        scenarios = b.scenarios(split, n)
        n = len(scenarios) // len(b.conditions)
        if raw:
            save(Path(raw) / split / slug(name) / "scenarios.jsonl.gz", scenarios)
        results[name] = {
            "behaviour": name,
            "split": split,
            "simulator": where,
            "changes": changes,
            "runs": n,
            "commit": git("rev-parse", "--short", "HEAD"),
            "scenarios": fingerprint(scenarios),
            "provisional": [s for s in b.stale if not landed(s)],
            "absent": [],
            "conditions": {c: {m: [None] * n for m in b.metrics} for c in b.conditions},
        }
        size = 1 if scenarios[0].layout == "match" or scenarios[0].ticks > 2000 else CHUNK
        jobs += [
            (
                -scenarios[0].ticks * (100 if size == 1 else 1),
                name,
                c,
                range(k, min(k + size, n)),
                n,
            )
            for c in b.conditions
            for k in range(0, n, size)
        ]
    left = {name: sum(j[1] == name for j in jobs) for name in results}
    with ProcessPoolExecutor(procs, get_context("spawn"), initializer=_quiet) as pool:
        waiting = [
            pool.submit(_work, where, changes, split, name, c, seeds, n, raw)
            for _, name, c, seeds, n in sorted(jobs, key=lambda j: j[0])
        ]
        for f in as_completed(waiting):
            name, c, rows, absent = f.result()
            for k, got in rows:
                for m, v in got.items():
                    results[name]["conditions"][c][m][k] = v
            results[name]["absent"] = sorted({*results[name]["absent"], *absent})
            left[name] -= 1
            if not left[name]:
                if out:
                    write(out, results[name])
                say(f"{time.time() - began:6.0f} s  {name}, {results[name]['runs']} runs each")
    return results


def write(folder: Path, result: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, separators=(",", ":"))
    path = folder / f"{slug(result['behaviour'])}.json.gz"
    path.write_bytes(gzip.compress(text.encode(), mtime=0))


def read(folder: Path) -> dict[str, dict]:
    found = [json.loads(gzip.decompress(p.read_bytes())) for p in sorted(folder.glob("*.json.gz"))]
    return {r["behaviour"]: r for r in found}
