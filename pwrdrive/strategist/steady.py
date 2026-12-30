"""The plan shown while a person drives, without the flicker of choosing anew at every look.

An engaged strategist holds a choice for up to 0.48 s. A preview is a first choice, made again ten
times a second, and half of those that differ lead the last one by under 0.5 in log odds. So a goal
stays until another leads clearly or for a few looks in a row, or until it is no longer to be had.
"""

from __future__ import annotations

import math

import numpy as np

from pwrdrive.learned_driving.sweeps import REACHED

from . import heat
from . import kernel as sk

CLEARLY = 1.5  # log odds
IN_A_ROW = 3  # looks
SAME = 0.5  # m
OF_A_PLAN = ("want", "goal", "stop", "fuel", "last", "cap", "there", "ball", "lay", "moved",
             "anchor", "face")  # fmt: skip


class Steady:
    def __init__(self, live):
        self.live = live
        self.forget()

    def forget(self) -> None:
        self.kept, self.beaten = None, 0

    def preview(self):
        """`Live.preview` with the plan that is shown."""
        now = self.live.preview()
        if now is None:
            self.forget()
            return None
        if self.kept is not None and self._stays(now):
            for name, value in self.kept["plan"].items():
                getattr(now.brain, name)[0, now.robot] = value
            return now
        A, i = now.brain, now.robot
        cell, _, cap = (int(s[0].argmax()) for s in now.chooser.scores)
        plan = {name: np.copy(getattr(A, name)[0, i]) for name in OF_A_PLAN}
        self.kept = {"plan": plan, "cell": cell, "cap": cap, "lit": bool(A.lit[0, i])}
        self.beaten = 0
        return now

    def _stays(self, now) -> bool:
        A, i, plan = now.brain, now.robot, self.kept["plan"]
        near = math.dist(A.goal[0, i], plan["goal"]) < SAME
        if near and A.cap[0, i] == plan["cap"]:
            return False
        self.beaten += 1
        if self.beaten >= IN_A_ROW or not self._valid(now):
            return False
        cells, _, caps = (s[0] for s in now.chooser.scores)
        lead = cells.max() - cells[self.kept["cell"]] + caps.max() - caps[self.kept["cap"]]
        return bool(lead < CLEARLY)

    def _valid(self, now) -> bool:
        A, i, plan = now.brain, now.robot, self.kept["plan"]
        if bool(A.lit[0, i]) != self.kept["lit"]:
            return False
        here = float(now.view["x"][i]), float(now.view["y"][i])
        if math.dist(here, plan["goal"]) <= REACHED:
            return False
        if plan["ball"] < 0:
            return True
        amount, x, y = heat.around(now.play.heat, 0, i, *plan["lay"])
        return amount >= heat.GONE and math.dist((x, y), plan["lay"]) <= sk.ROLLED
