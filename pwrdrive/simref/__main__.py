"""The reference numbers of the MuJoCo simulator, and how close another one comes to them.

uv run python -m pwrdrive.simref list
uv run python -m pwrdrive.simref starts
uv run python -m pwrdrive.simref score --sim pwrdrive.sim2d.simref:Sim2d
uv run python -m pwrdrive.simref score --changes 'fuel.linear_damping*1.3'
uv run python -m pwrdrive.simref regenerate
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..workers import add_memory_options
from .behaviours import ALL
from .catalogue import text
from .proof import prove
from .score import check_scenarios, failures, score, table
from .starts import bad_starts
from .store import HERE, MUJOCO, landed, play, read

RAW = Path("/Volumes/T9/pwrdrive-work/sim-reference")


def chosen(only: str | None) -> list[str]:
    parts = [p.strip() for p in only.split(",")] if only else [""]
    names = [n for n in ALL if any(p in n for p in parts)]
    if not names:
        sys.exit(f"no behaviour matches {only!r}; see `list`")
    return names


def main() -> None:
    p = argparse.ArgumentParser(
        prog="pwrdrive.simref",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "do",
        choices=("catalogue", "list", "starts", "score", "record", "regenerate", "proof"),
    )
    p.add_argument("--sim", default=MUJOCO, help="module:Class of an api.Simulator")
    p.add_argument("--changes", default="", help="altered MuJoCo: section.name*1.3,module:NAME=2")
    p.add_argument(
        "--only", help="parts of behaviours' names (proof: of alterations'), with commas"
    )
    p.add_argument(
        "--split",
        choices=("reference", "check"),
        default="check",
        help="seeds to run; the reference has its own",
    )
    p.add_argument("--runs", type=int, help="per condition")
    p.add_argument("--procs", type=int, default=2)
    p.add_argument("--from", dest="saved", type=Path, help="score these numbers, run nothing")
    p.add_argument("--out", type=Path, help="keep the numbers here")
    p.add_argument("--raw", type=Path, help="keep every run and its scenario here")
    p.add_argument("--every", action="store_true", help="print every number")
    p.add_argument(
        "--force", action="store_true", help="regenerate before the branches have landed"
    )
    add_memory_options(p)
    a = p.parse_args()
    if a.do == "proof":
        sys.exit(not prove(a.only, a.procs))
    names = chosen(a.only)
    if a.do == "catalogue":
        print(text())
        return
    if a.do == "list":
        for name in names:
            b = ALL[name]
            print(f"{name}: {', '.join(b.conditions)}{'  (*)' if b.stale else ''}")
        return
    if a.do == "starts":
        bad = bad_starts(names, a.runs, a.procs)
        print("\n".join(bad) or "every robot and ball starts clear")
        sys.exit(bool(bad))
    if a.do == "record":
        play(
            names,
            where=a.sim,
            changes=a.changes,
            split=a.split,
            runs=a.runs,
            procs=a.procs,
            raw=a.raw,
            out=a.out or HERE / a.split,
        )
        return
    if a.do == "regenerate":
        names = [n for n in names if ALL[n].stale]
        waiting = sorted({s for n in names for s in ALL[n].stale if not landed(s)})
        if waiting and not a.force:
            sys.exit(f"not in this branch yet: {', '.join(waiting)} (--force to go on)")
        raw = a.raw or (RAW if RAW.parent.exists() else None)
        for split in ("reference", "check"):
            play(
                names,
                split=split,
                runs=a.runs,
                full=True,
                procs=a.procs,
                out=HERE / split,
                raw=raw if split == "reference" else None,
            )
        print(
            table(score(read(HERE / "reference"), read(HERE / "check")), read(HERE / "reference"))
        )
        return
    reference = {k: v for k, v in read(HERE / "reference").items() if k in names}
    check_scenarios(reference)
    got = (
        read(a.saved)
        if a.saved
        else play(
            names,
            where=a.sim,
            changes=a.changes,
            split=a.split,
            runs=a.runs,
            procs=a.procs,
            raw=a.raw,
            out=a.out,
        )
    )
    results = score(reference, {k: v for k, v in got.items() if k in names})
    print(table(results, reference, a.every))
    sys.exit(bool(failures(results, reference)))


if __name__ == "__main__":
    main()
