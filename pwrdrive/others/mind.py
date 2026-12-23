"""What tells one driver from the next, and what each of them has in mind during a match."""

from __future__ import annotations

from collections import namedtuple

import numpy as np

SCORER, FEEDER, DEFENDER = range(3)
ROLES = ("scorer", "feeder", "defender")
WAIT, GRAB, GO, DEFEND = range(4)
MEMORY = 30  # ticks of the others' movements a driver may be behind
SPREAD = 0.13  # of the strength, between the drivers of a match

# Roles of a whole alliance and how often it is seen; a partner of a robot this does not drive gets
# two of them, for that one is a scorer.
LINE_UPS = (
    ((SCORER, FEEDER, DEFENDER), 0.5),
    ((SCORER, SCORER, DEFENDER), 0.2),
    ((SCORER, SCORER, FEEDER), 0.2),
    ((SCORER, FEEDER, FEEDER), 0.1),
)

# (weakest, strongest), by skill. m/s, m/s2, s, m.
HABITS = dict(
    top=(1.7, 3.6), accel=(1.8, 5.5), react=(0.42, 0.18), look_s=(0.75, 0.25),
    aim=(0.42, 0.13), throw=(1.2, 0.4), grab=(0.7, 1.35), moving_shot=(0.15, 1.5),
    dither=(0.55, 0.04), pause=(1.8, 0.5), patience=(1.8, 0.7), wander=(0.22, 0.04),
    misjudge=(0.6, 0.12), unclog_s=(6.0, 3.0), room=(1.5, 1.25), hold=(1.0, 0.7),
)  # fmt: skip

# rng: state of the driver's own random numbers. The habits above, one array each. Then what it is
# doing: `look`, the tick of its next look round; `due`, when what it then decided takes effect
# (`next_*`); `seen` what everybody did in the last MEMORY ticks.
DOING = """
look due mode next_mode goal next_goal ball next_ball ban ban_until cmd was_held dry unclog can err
wobble swerve stuck free_until free contact shy_until shy_of prey prey_until home_until away_until
balk beached gave start seen seen_at
"""
Mind = namedtuple("Mind", ["rng", "role", "skill", "way", *HABITS, *DOING.split()])


def mind(worlds: int, robots: int) -> Mind:
    w, n = worlds, max(robots, 1)
    f, i = np.zeros, np.int64
    pairs = ("goal", "next_goal", "err", "free")
    whole = ("role", "way", "look", "due", "mode", "next_mode", "ball", "next_ball", "ban",
             "ban_until", "was_held", "dry", "unclog", "can", "stuck", "free_until", "contact",
             "shy_until", "shy_of", "prey", "prey_until", "home_until", "away_until", "balk",
             "beached", "gave")  # fmt: skip
    a = {k: f((w, n)) for k in Mind._fields}
    a |= {k: f((w, n, 2)) for k in pairs} | {k: f((w, n), i) for k in whole}
    a |= dict(rng=f((w, n), np.uint64), cmd=f((w, n, 3)), seen=f((w, MEMORY, n, 6)),
              seen_at=np.full(w, -1, i))  # fmt: skip
    return Mind(**a)


def _line_up(rng, members, driven) -> dict[int, int]:
    ours = [i for i in members if not driven[i]]
    p = np.array([share for _, share in LINE_UPS])
    roles = list(LINE_UPS[rng.choice(len(LINE_UPS), p=p / p.sum())][0])
    for _ in ours:
        roles.remove(SCORER) if SCORER in roles else roles.pop()
    rng.shuffle(roles)
    mine = [i for i in members if driven[i]]
    return dict(zip(mine, (roles + [FEEDER] * len(mine))[: len(mine)], strict=True))


def deal(m: Mind, w: int, alliance, driven, strength: float, seed: int, top: float) -> None:
    """New drivers for world `w`: `driven` (robots,) are the ones that get one."""
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 2026])
    for k, a in m._asdict().items():
        a[w] = -1 if k in ("ball", "next_ball", "ban", "prey", "shy_of", "seen_at") else 0
    for side in (0, 1):
        members = [i for i in range(len(alliance)) if alliance[i] == side]
        for i, role in _line_up(rng, members, driven).items():
            m.role[w, i] = role
    for i in range(len(alliance)):
        m.rng[w, i] = rng.integers(1, 2**63)
        m.way[w, i] = rng.random() < 0.3
        s = m.skill[w, i] = np.clip(strength + SPREAD * rng.normal(), 0.02, 1.0)
        for k, (low, high) in HABITS.items():
            own = np.clip(s + 0.1 * rng.normal(), 0.0, 1.0)
            getattr(m, k)[w, i] = low + (high - low) * own
        m.top[w, i] = min(m.top[w, i], top)
        m.err[w, i] = rng.normal(size=2)
