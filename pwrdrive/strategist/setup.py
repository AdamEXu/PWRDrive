"""What differs from match to match: our robot from the simulator's, and who plays beside it.

`SHOTS_PER_S` is the one place that says how fast our robot shoots. No log or video of the real one
has more than three balls in a row (2026-12-25): 2.15 to 2.5 a second in matches and for pairs, 3.3
for three preloaded balls, 5 only for two or three; the wheels alone would allow about 4.5."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from pwrdrive.others.mind import DEFENDER, FEEDER, SCORER

SHOTS_PER_S = 2.5
FIELD = "2026_v2"  # as in assets/field
SLOWEST, FASTEST = 1.7, 4.5

# What an alliance is made up of besides the usual line-ups, and how it plays. `traits` are fixed
# numbers in place of those the strength gives; `roles` go to its robots in a drawn order.
HASTY = dict(top=3.5, accel=6.0, react=0.10, look_s=0.15, pause=0.1, grab=1.6, room=0.9, aim=0.10)
STYLES = {
    "usual": {},
    "hasty": dict(traits=HASTY),
    "scorers": dict(roles=(SCORER, SCORER, SCORER)),
    "one dead": dict(dead=1),
    "one defends": dict(roles=(SCORER, FEEDER, DEFENDER), hunt=True),
    "two defend": dict(roles=(DEFENDER, DEFENDER, SCORER), hunt=True, traits=HASTY),
    "feeders": dict(roles=(FEEDER, FEEDER, FEEDER)),
    "clumsy": dict(traits=dict(react=0.6, dither=0.8, misjudge=0.9, room=0.4, look_s=1.0)),
}
UNSEEN = ("two defend", "feeders", "clumsy")  # never in training


@dataclass(frozen=True)
class Setup:
    """Ranges, drawn once a match, the robot's for each of ours."""

    shots: tuple[float, float] = (SHOTS_PER_S, SHOTS_PER_S)  # balls a second
    scatter: tuple[float, float] = (0.0, 0.0)  # of `match_game.SPREAD`
    refuse: tuple[float, float] = (0.0, 0.0)  # share of balls that bounce off the intake
    delay: tuple[int, int] = (1, 1)  # ticks from a command to the wheels
    rough: tuple[float, float] = (1.0, 1.0)  # errors of the robot tracks, of the usual ones
    pose: tuple[float, float] = (1.0, 1.0)  # errors of its own pose, of the drawn ones
    partners: tuple[float, float] = (0.5, 0.5)  # strength
    foes: tuple[float, float] = (0.5, 0.5)
    partner_styles: tuple[tuple[str, float], ...] = (("usual", 1.0),)
    foe_styles: tuple[tuple[str, float], ...] = (("usual", 1.0),)


PLAIN = Setup()
REAL = Setup(scatter=(0.7, 0.7), refuse=(0.1, 0.1), delay=(3, 3))
TRAINING = Setup(
    shots=(SLOWEST, FASTEST), scatter=(0.2, 1.2), refuse=(0.0, 0.25), delay=(1, 6),
    rough=(0.7, 1.5), pose=(0.7, 1.7), partners=(0.2, 0.9), foes=(0.2, 0.9),
    partner_styles=(("usual", 0.7), ("one dead", 0.15), ("scorers", 0.15)),
    foe_styles=(("usual", 0.6), ("hasty", 0.15), ("one defends", 0.15), ("scorers", 0.1)),
)  # fmt: skip
NEW_FOES = replace(REAL, foes=(1.0, 1.0), foe_styles=(("two defend", 1.0),))
NEW_FRIENDS = replace(REAL, partners=(0.1, 0.1), partner_styles=(("clumsy", 1.0),),
                      foe_styles=(("feeders", 1.0),))  # fmt: skip
SETUPS = {"plain": PLAIN, "real": REAL, "training": TRAINING, "new foes": NEW_FOES,
          "new partners": NEW_FRIENDS}  # fmt: skip


def at_rate(setup: Setup, shots: float) -> Setup:
    return replace(setup, shots=(shots, shots))


def label(setup: Setup) -> str:
    """The name of a setup, with its rate if that is not its own, for the rows of matches."""
    for name, s in SETUPS.items():
        if replace(setup, shots=s.shots) == s:
            return name if setup == s else f"{name} at {setup.shots[0]:g}"
    return repr(setup)


def feeds(config):
    """The config with our robot's shooting rate."""
    feed = SHOTS_PER_S * config.fuel.diameter
    ours = config.our_intake.model_copy(update={"turret_feed": feed})
    return config.model_copy(update={"our_intake": ours})


@lru_cache(8)
def config_for(seats: tuple[int, ...], strength: float = 0.5, field: str = FIELD,
               forward: bool = False):
    """The config of a match in which we have the robots `seats`, and where all six start.
    `forward`: with the hypothetical `RobotSightConfig.forward_camera`."""
    from pwrdrive.config.models import OthersConfig, RobotSightConfig
    from pwrdrive.simref.behaviours.matches import match
    from pwrdrive.simref.drivers import config_of

    s = match("fsd", 160)
    robots = [replace(r, drive="fsd" if i in seats else "script",
                      auto="idle" if i in seats else "script")
              for i, r in enumerate(s.robots)]  # fmt: skip
    s = replace(s, robots=robots, ours=seats, rules="manual", field_name=field)
    config = config_of(s).model_copy(update={
        "others": OthersConfig(strength=strength),
        "robot_sight": RobotSightConfig(forward_camera=forward),
    })  # fmt: skip
    return feeds(config), np.array([r.pose for r in s.robots], float)


def _pick(rng, styles) -> str:
    p = np.array([share for _, share in styles])
    return styles[rng.choice(len(styles), p=p / p.sum())][0]


class Dealer:
    """Draws a world's match from its own seed: `before` the simulator's reset, then `after` that
    of the interface."""

    def __init__(self, setup: Setup, play):
        self.setup, self.play = setup, play
        self.drawn: dict[int, tuple] = {}

    def before(self, w: int, seed: int, alliance: int) -> None:
        """`alliance`: whose partners are partners."""
        s, sim = self.setup, self.play.sim
        rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 31])
        G, n = sim.game, sim.robots
        for i in range(n):
            G.rate[w, i] = rng.uniform(*s.shots) / SHOTS_PER_S
            G.scatter[w, i], G.refuse[w, i] = rng.uniform(*s.scatter), rng.uniform(*s.refuse)
            sim.plant.latency[w, i] = rng.integers(s.delay[0], s.delay[1] + 1)
        ours = G.ours[w].astype(bool)
        sim.plant.latency[w, ~ours] = 1
        tracks = self.play.tracks
        tracks.rough[w], tracks.stray[w] = rng.uniform(*s.rough, n), rng.uniform(*s.pose, n)
        styles = []
        for mine, strength, some in ((True, s.partners, s.partner_styles),
                                     (False, s.foes, s.foe_styles)):  # fmt: skip
            who = np.flatnonzero((G.alliance[w] == alliance) == mine)
            style = STYLES[_pick(rng, some)]
            styles.append((who, style))
            sim.others.strength[w, who] = rng.uniform(*strength)
            sim.others.role[w, who] = -1
            if "roles" in style:
                sim.others.role[w, who] = rng.permutation(style["roles"])
        self.drawn[w] = styles, rng, alliance

    def after(self, w: int) -> None:
        styles, rng, alliance = self.drawn.pop(w)
        sim = self.play.sim
        m, driven = sim.others.mind, sim.driven[w]
        for who, style in styles:
            who = [i for i in who if driven[i]]
            for i in who:
                for k, v in style.get("traits", {}).items():
                    getattr(m, k)[w, i] = min(v, sim.others.top) if k == "top" else v
            for i in who[: style.get("dead", 0)]:
                m.top[w, i], m.patience[w, i] = 0.0, 1e9
            prey = np.flatnonzero(~driven & (sim.game.alliance[w] == alliance))
            if style.get("hunt") and who and len(prey) and sim.game.alliance[w, who[0]] != alliance:
                for i in who:
                    if m.role[w, i] == DEFENDER:
                        m.prey[w, i], m.prey_until[w, i] = rng.choice(prey), 1 << 40
