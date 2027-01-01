"""Whole matches of a policy with its driver, each beside the hand-written strategy's on its seed.

    uv run python -m scripts.strategist_v4_test --first 1002100 --seeds 2 --jobs 4 \\
        --policy policy.npz --driver driver.npz --out DIR

The defaults are the settings v4.1 was tested with: MuJoCo, 2.5 balls a second, field 2026_v2 and
its ball map, for both arms. `--gain 0.5` is v4.0's, with which other policies were trained.
Matches already in DIR are not played again, and DIR is refused if they were played by other code,
other files or with other settings. A match that crashes is played once more.
`scripts.strategist_v4_score` compares the two arms.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import traceback
from concurrent.futures import FIRST_COMPLETED, BrokenExecutor, wait
from contextlib import closing
from pathlib import Path

import numpy as np

import pwrdrive
from pwrdrive.fsd.v4_files import GAINS, V4_1, sha, trained_with
from pwrdrive.learned_driving.arena_kernel import OBS_GOAL
from pwrdrive.learned_driving.arena_policy import EGO_COLUMNS
from pwrdrive.strategist import net, stamp
from pwrdrive.strategist.setup import FIELD, SETUPS, SHOTS_PER_S, at_rate, label
from pwrdrive.workers import WorkerPool, add_memory_options
from scripts.strategist_experiment import HAND, UNTIL, V4, told_here
from scripts.strategist_mujoco import WHERE, one

ROOT = Path(__file__).resolve().parents[1]
BREAKS = 3
CODE = ("pwrdrive", "scripts", "assets", "configs", "pyproject.toml", "uv.lock")
GOAL = np.isin(EGO_COLUMNS, OBS_GOAL + np.arange(3))
GOAL_STD = np.array([0.5, 0.1, 0.1], np.float32)  # set by a training on goals to drive through


def drives_through(path) -> bool:
    """Whether the driver was trained to read that its goal is not one to stop at."""
    with np.load(path) as f:
        mean, std = f["norm/mean"][GOAL], f["norm/std"][GOAL]
    return bool((mean == 0.0).all() and np.allclose(std, GOAL_STD))


def check_policy(path, field: str, gain: float | None = None) -> None:
    """Ends the program unless the policy was trained with what the robots are told here, on
    `field` or on the usual one: how it does on a field it does not know can be tested too.
    `trained_with` has the one exception."""
    found = net.stamp_of(path)
    here, usual = (trained_with(told_here(f, gain=gain), path) for f in (field, FIELD))
    stamp.check(found, here if found == here else usual, path)


def _git(root: Path, *a) -> bytes:
    r = subprocess.run(["git", "-C", str(root), *a], capture_output=True)
    if r.returncode:
        raise SystemExit(f"matches need the commit they are played at: {r.stderr.decode()}")
    return r.stdout


def code(root: Path = ROOT) -> dict:
    """The commit that plays, and whether its files were changed since."""
    return {"commit": _git(root, "rev-parse", "HEAD").decode().strip(),
            "dirty": bool(_git(root, "status", "--porcelain", "--", *CODE))}  # fmt: skip


def changes(root: Path = ROOT) -> str:
    """A hash of all that is not committed."""
    h = hashlib.sha256(_git(root, "diff", "HEAD", "--binary", "--", *CODE))
    new = _git(root, "ls-files", "--others", "--exclude-standard", "-z", "--", *CODE)
    for name in filter(None, new.decode().split("\0")):
        h.update(name.encode() + (root / name).read_bytes())
    return h.hexdigest()


def played(jobs, new_pool):
    """(job, row) of each match as it ends. One that crashes is played once more. A process that
    dies takes its pool along, and which match it was cannot be told: all that are left go on in a
    new pool, and after `BREAKS` of these the program ends."""
    left, crashed, breaks = list(jobs), set(), 0
    while left:
        with new_pool() as pool:
            try:
                todo = {pool.submit(one, *j[1]): j for j in left}
                while todo:
                    for f in wait(todo, return_when=FIRST_COMPLETED).done:
                        j = todo.pop(f)
                        try:
                            row = f.result()
                        except BrokenExecutor:
                            raise
                        except Exception:
                            again = j not in crashed
                            print("CRASHED", 2 - again, j[0], j[1][1], traceback.format_exc(),
                                  flush=True)  # fmt: skip
                            crashed.add(j)
                            if again:
                                todo[pool.submit(one, *j[1])] = j
                            else:
                                left.remove(j)
                            continue
                        left.remove(j)
                        yield j, row
            except BrokenExecutor as e:
                breaks += 1
                print("A PROCESS DIED", breaks, e, flush=True)
                if breaks == BREAKS:
                    raise SystemExit("too many died; the same command plays what is left") from e
            finally:
                pool.shutdown(wait=False, cancel_futures=True)


def hashes(policy, driver) -> dict[str, dict]:
    return {HAND: {"policy_sha": None, "driver_sha": None},
            V4: {"policy_sha": sha(policy), "driver_sha": sha(driver)}}  # fmt: skip


def check_kept(rows: list[dict], about: dict, files: dict, path: Path) -> None:
    """Ends the program unless the matches in `path` can stand beside those about to be played."""
    if rows and about["dirty"]:
        raise SystemExit(f"{path} has matches, and nothing tells which uncommitted code they had")
    for r in rows:
        want = about | files.get(r.get("arm"), {})
        for k, v in want.items():
            if r.get(k, "nothing") != v:
                raise SystemExit(f"{path}: {r.get('arm')} {r.get('seed')} has {k} "
                                 f"{r.get(k, 'nothing')}, not {v}")  # fmt: skip


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--first", type=int, required=True, help="the first seed")
    p.add_argument("--seeds", type=int, required=True)
    p.add_argument("--jobs", type=int, required=True)
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--driver", type=Path, required=True)
    p.add_argument("--where", choices=WHERE, default=WHERE[0])
    p.add_argument("--shots", type=float, default=SHOTS_PER_S, help="balls a second")
    p.add_argument("--field", default=FIELD)
    p.add_argument("--gain", type=float, default=GAINS[V4_1], help="of the ball map, both arms")
    p.add_argument("--record", action="store_true", help="for `pwrdrive replay`, MuJoCo only")
    p.add_argument("--forward-camera", action="store_true",
                   help="both arms with a camera the robot does not have (docs/camera_hardware.md)")
    p.add_argument("--arms", nargs="+", choices=(HAND, V4), default=(HAND, V4))
    p.add_argument("--out", type=Path, required=True)
    add_memory_options(p)
    a = p.parse_args(argv)
    if a.record and a.where != "mujoco":
        p.error("--record needs --where mujoco")
    if Path(pwrdrive.__file__).resolve().parents[1] != ROOT:
        raise SystemExit(f"pwrdrive is not that of {ROOT}: the commit would be wrong")
    if not drives_through(a.driver):
        raise SystemExit(f"{a.driver} is not told of goals to drive through")
    check_policy(a.policy, a.field, a.gain)
    setup = SETUPS["real"]
    about = code() | {
        "sim": a.where, "shots": a.shots, "field": a.field,
        "sensors": stamp.tag(told_here(a.field, a.forward_camera, a.gain)), "start": stamp.START,
        "until": UNTIL,
        "setup": label(setup if a.shots == SHOTS_PER_S else at_rate(setup, a.shots)),
    }  # fmt: skip
    files = hashes(a.policy, a.driver)
    (a.out / "traces").mkdir(parents=True, exist_ok=True)
    path = a.out / "matches.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    check_kept(rows, about, files, path)
    done = {(r["arm"], r["seed"]) for r in rows}
    jobs = [(arm, (a.where, s, *with_, str(a.out), a.shots, a.field, a.record,
                   a.forward_camera, a.gain))
            for s in range(a.first, a.first + a.seeds)
            for arm, with_ in ((HAND, (None, None)), (V4, (str(a.policy), str(a.driver))))
            if arm in a.arms and (arm, s) not in done]  # fmt: skip
    for k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS"):  # fmt: skip
        os.environ[k] = "1"
    pool = lambda: WorkerPool(a.jobs, "spawn")  # noqa: E731
    n, was = 0, changes()
    with path.open("a") as fh, closing(played(jobs, pool)) as matches:
        for (arm, args), r in matches:
            now = code() | {k: r[k] for k in about if k in r}
            if now != about or changes() != was or hashes(a.policy, a.driver) != files:
                raise SystemExit(f"code, files or settings changed: {now}, not {about}")
            n += 1
            fh.write(json.dumps(about | files[arm] | r) + "\n")
            fh.flush()
            print(n, len(jobs), arm, args[1], r["for"] - r["against"], r["wall"], flush=True)
    raise SystemExit(n < len(jobs))


if __name__ == "__main__":
    main()
