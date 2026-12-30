"""The choices of a policy in one match, for the match runner and the app alike."""

from __future__ import annotations

import numpy as np

from . import kernel as sk
from .net import Player, load
from .watch import Watch

STEERING = ("walls", "aims", "near", "slow", "gaps", "opens", "frees")  # of `Interface`
SPELL = 12  # choices


class Chooser:
    def __init__(self, watch: Watch, policy, seed: int):
        self.watch, self.player = watch, Player(load(policy), watch.static)
        self.start(seed)

    def start(self, seed: int) -> None:
        self.rng, self.count = np.random.default_rng((seed, 5)), 0

    def __call__(self, who) -> None:
        maps, flat, _ = self.watch.observe(who)
        # v4.0 was trained and tested with this extra draw: without it every seed plays another way.
        if self.count % SPELL == 0:
            self.rng.random()
        self.count += 1
        self.scores = self.player.scores(maps, flat, self.rng)
        cell, fuel, cap = (int(np.argmax(s, 1)[0]) for s in self.scores)
        self.watch.play.choose(who, cell, fuel, sk.CAPS[cap])
