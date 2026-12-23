"""Does the score notice a simulator that is a little wrong, and only where it is wrong?"""

from __future__ import annotations

from .score import check_scenarios, failures, score, table
from .store import HERE, play, read, tell

# What is changed, the change, the behaviours that must notice it.
ALTERED = [
    ("balls roll 30% less freely", "fuel.linear_damping*1.3", "ball rolling, pushing one ball"),
    ("balls bounce 50% more", "fuel.restitution*1.5", "ball against a wall, ball falling"),
    ("flights take 20% longer", "pwrdrive.core.ballistics:G*0.6944", "standstill, while driving"),
    ("intake catches 15% less often", "intake.capture_rate*0.85", "how soon another robot"),
    ("way through the robot 15% slower", "mechanism.transit_time*1.15", "way through"),
    ("turret 30% slower", "shooter.max_rate*0.7", "while turning, standstill"),
    ("hub gives balls back 30% faster", "recirculation.exit_speed*1.3", "hub giving"),
    ("human player 20% slower", "chute.release_interval*1.2", "human player"),
    ("hub counts for 1.5 s, not 3 s", "pwrdrive.core.match:GRACE_WINDOW*0.5", "clock"),
]
CONTROLS = "ball rolling, ball falling, standstill, hub giving, human player, tilt over a bump"


def names(parts: str, all_names) -> list[str]:
    return [n for n in all_names if any(p.strip() in n for p in parts.split(","))]


def prove(only: str | None = None, procs: int = 2, say=tell) -> bool:
    reference, good = read(HERE / "reference"), True
    check_scenarios(reference)
    chosen = [a for a in ALTERED if not only or names(only, [a[0]])]
    if not chosen:
        raise SystemExit(f"no alteration matches {only!r}")
    for what, changes, parts in chosen:
        hit = names(parts, reference)
        run = sorted({*hit, *names(CONTROLS, reference)})
        got = play(run, changes=changes, split="check", procs=procs, say=lambda _: None)
        results = score(reference, got)
        failed = {r.behaviour for r in failures(results, reference)}
        good &= any(n in failed for n in hit)
        say(f"\n{what} ({changes})\n{table(results, {n: reference[n] for n in run})}")
    return good
