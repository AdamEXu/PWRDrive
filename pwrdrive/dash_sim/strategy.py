"""The strategist's decision for our robot (`learned_driving.strategist`), for `debug/strategy`:
shown, not yet driven. FSD's own play still cycles pickup and scoring spots; what the strategist
would make of the spot (`learned_driving.targets`), or that a robot on a tap's target has our
robot waiting beside it, follows the reason after a semicolon.

The simulator's robots score nothing, so the opponents' rates are the strategist's priors. The
hubs take turns only on a practice clock, in an order drawn from the seed; without one both are
always active. Our load and the leg under way are read from FSD's own play: it holds game
pieces on its way to score; while our human drives, no leg is known.
"""

from __future__ import annotations

import json
import math

import numpy as np

from pwrdrive.learned_driving import strategist as sg
from pwrdrive.learned_driving import targets as tg
from pwrdrive.learned_driving.arena_config import MAX_ROBOTS
from pwrdrive.learned_driving.defense import SEEN, passage_table
from pwrdrive.learned_driving.geometry import njit

from .world import PICKUP, SCORE, Mode, SimWorld

UNKNOWN_LEFT = 1e9


@njit
def _inputs(S, F, K, seen, passages, me, opp, offense, errand, left, first_off):
    sg.inputs_of(S[0], F, K, 0, seen, passages, me, opp, offense, errand, left, first_off)


class Strategy:
    def __init__(self, world: SimWorld, seed: int = 0):
        self.world = world
        self.C = sg.params(world.game.name)
        self.st = np.zeros(sg.STATE)
        sg.reset(self.st)
        self.out = np.zeros(sg.OUT_SIZE)
        self.me = np.zeros(len(sg.ME))
        self.opp = np.zeros((sg.N_OPP, len(sg.OPP)))
        self.seen = np.zeros((MAX_ROBOTS, SEEN))
        self.passages = passage_table(world.game)
        self.first_off = float(seed & 1)
        places = world.game.places
        score = places[places[:, 0] == SCORE]
        self.home = score[np.argmax(score[:, 5]), 1:5].reshape(2, 2).mean(0)

    def step(
        self,
        offense: int,
        errand: bool,
        auto: bool,
        left: float | None,
        names: dict[int, str] | None = None,
    ) -> dict | None:
        """Call every loop; the decision as a dict when the strategist evaluated, else None.
        `names` labels robots by world index in the reason, as the dashboard knows them."""
        w = self.world
        first_off = -1.0 if left is None else self.first_off
        left = UNKNOWN_LEFT if left is None else left
        _inputs(w.state, w.F, w.K, self.seen, self.passages, self.me, self.opp, float(offense),
                float(errand), left, first_off)  # fmt: skip
        me = self.me
        me[sg.I_AUTO] = float(auto)
        me[sg.I_LOAD] = 1.0 if w.next_kind == PICKUP else 0.0
        me[sg.I_POINTS] = 0.0
        x, y, _, vx, vy, _ = w.pose()
        me[sg.I_ETA] = math.inf
        if w.mode == Mode.FSD and w.trip is None and w.target is not None:
            tx, ty, _ = w.target
            me[sg.I_ETA] = math.hypot(tx - x, ty - y) / max(math.hypot(vx, vy), 1.0)
        blue = int(w.w["team"][0]) == 0
        hx, hy = self.home
        me[sg.I_HOME_X], me[sg.I_HOME_Y] = (hx, hy) if blue else (w.F.length - hx, w.F.width - hy)
        if not sg.step(self.C, me, self.opp, self.st, self.out):
            return None
        return self.decision(offense, names)

    def decision(self, offense: int, names: dict[int, str] | None = None) -> dict:
        out, opp = self.out, self.opp
        mode, mark = int(out[sg.O_MODE]), int(out[sg.O_MARK])
        reason = sg.explain(out, opp, names)
        code, moved = self.world.target_reason
        if (code == tg.TAP) == (mode == sg.ERRAND) and mode in (sg.OFFENSE, sg.ERRAND):
            target = tg.explain(code, moved)
            reason = f"{reason}; {target}" if target else reason
        return {
            "mode": sg.MODES[mode],
            "mark": int(opp[mark, sg.P_ROBOT]) if mode == sg.DEFENSE else None,
            "reason": reason,
            "v_off": round(float(out[sg.O_V_OFF]), 2),
            "gain": [
                round(float(v), 2) if v > sg.NOT_LEGAL else None
                for v in out[sg.O_GAIN : sg.O_GAIN + sg.N_OPP]
            ],
            "cost": [round(float(v), 2) for v in out[sg.O_COST : sg.O_COST + sg.N_OPP]],
            "opponents": [int(r) for r in opp[:, sg.P_ROBOT]],
            "offense": int(offense),
        }

    @staticmethod
    def wire(decision: dict) -> str:
        return json.dumps(decision, separators=(",", ":"))
