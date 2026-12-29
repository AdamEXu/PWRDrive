"""One whole match of the strategist, or of the hand-written strategy with what a policy is told.

Our robot starts from place seed % 6 of the six, three red and three blue. It stands still in AUTO
and is engaged when TELEOP starts. The other five run the drivers of `pwrdrive.others`. Both arms
have the same camera map, errors of their own pose and of the other robots, opening layout and
memory of it. A match is played until no ball can score any more, and all else is counted to its
end. `scripts.strategist_v4_test` plays the matches.
"""

from __future__ import annotations

import functools
import time

import numpy as np

from pwrdrive.sim2d import match_game as mg
from pwrdrive.sim2d.match import MatchSim
from pwrdrive.sim2d.simref import Sim2d
from pwrdrive.simref.drivers import as_state
from pwrdrive.strategist import kernel as sk
from pwrdrive.strategist import stamp
from pwrdrive.strategist.interface import Interface, foul_points, told_by
from pwrdrive.strategist.net import Player, load
from pwrdrive.strategist.setup import (
    FIELD,
    SETUPS,
    SHOTS_PER_S,
    Dealer,
    at_rate,
    config_for,
    label,
)
from pwrdrive.strategist.teacher import Sighted
from pwrdrive.strategist.watch import Watch

HAND, V4 = "A-real", "v4"
MOVING = 0.15  # m/s
MIDDLE = 1  # of the arm, between `sk.DOWN` and `sk.UP`
UNTIL = mg.MATCH_S + mg.GRACE_S  # s, when the last ball can score
SPELL = 12  # choices
STEERING = ("walls", "aims", "near", "slow", "gaps", "opens", "frees")


@functools.lru_cache(12)
def field_map(me: int, field: str = FIELD):
    from pwrdrive.core.model import build_model
    from pwrdrive.fsd.field_map import FieldMap

    config, _ = config_for((me,), field=field)
    fuel = config.fuel.model_copy(update=dict(pool_size=0, depot_count=0, chute_count=0, preload=0))
    return FieldMap(build_model(config.model_copy(update={"fuel": fuel})))


@functools.lru_cache(2)
def in_2d(me: int, field: str = FIELD):
    """The simulator, and where the six robots start."""
    config, poses = config_for((me,), field=field)
    kit = Sim2d()
    kit.n, kit.pool, kit.sim = len(poses), config.fuel.pool_size, MatchSim(config, 1)
    return kit, poses


class Chooser:
    """The policy's choices in one match."""

    def __init__(self, watch: Watch, policy, seed: int):
        self.watch, self.player = watch, Player(load(policy), watch.static)
        self.rng, self.count = np.random.default_rng((seed, 5)), 0

    def __call__(self, who) -> None:
        maps, flat, _ = self.watch.observe(who)
        # v4.0 was trained and tested with this extra draw: without it every seed plays another way.
        if self.count % SPELL == 0:
            self.rng.random()
        self.count += 1
        cell, fuel, cap = (int(v[0]) for v in self.player(maps, flat, self.rng))
        self.watch.play.choose(who, cell, fuel, sk.CAPS[cap])


def play(seed: int, policy=None, driver=None, shots: float = SHOTS_PER_S, field: str = FIELD,
         ready=in_2d, base=Interface, started=None, ticks: int | None = None) -> dict:  # fmt: skip
    """Without a `policy` the hand-written strategy plays. `ready` gives the simulator and `base`
    is the interface's class for it; `started` is called with the `Watch` before the first tick."""
    t0 = time.perf_counter()
    me, learns = seed % 6, policy is not None
    who = np.arange(6)[None] == me
    kit, poses = ready(me, field)
    sim, G = kit.sim, kit.sim.game
    ours = base(sim, who[0], driver if learns else None, told=learns, sensing="real", seed=seed,
                **dict.fromkeys(STEERING, learns))  # fmt: skip
    setup = SETUPS["real"]
    dealer = Dealer(setup if shots == SHOTS_PER_S else at_rate(setup, shots), ours)
    side = int(G.alliance[0, me])
    dealer.before(0, seed, side)
    sim.reset(poses, np.array([seed], np.uint64))
    sim.start()
    ours.reset()
    dealer.after(0)
    watch = Watch(ours)
    watch.start()
    A, c = ours.brain, sim.command
    A.drives[:], A.fuels[:] = False, False
    remembered = watch.recall(me)
    chooser = Chooser(watch, policy, seed) if learns else None
    pilot = None if learns else Sighted(sim.config, field_map(me, field), me)
    if started:
        started(watch)
    live = engaged = False
    since, seconds, moved = 0, 0, np.zeros(6)
    over, closes = (sim.rules.pause + round(t / mg.TICK) for t in (mg.MATCH_S, UNTIL))
    ticks = closes if ticks is None else ticks
    counts = None
    for tick in range(ticks):
        if tick == over:
            counts = counted(ours, me)
        if tick % sk.DECISION == 0:
            live = mg.state_of(G, 0) == mg.TELEOP and bool(G.running[0])
        c.chassis[0, me], c.intake[0, me], c.extake[0, me] = 0.0, False, False
        c.arm[0, me], c.aim[0, me], c.shoot[0, me] = -1, np.nan, True
        if live:
            if not engaged:
                ours.engage(me, 0, learns, learns)
            if learns:
                if since % sk.DECISION == 0:
                    if A.due[0, me]:
                        chooser(who)
                    ours.drive()
            else:
                state = as_state(kit._frame(), int(G.tick[0]), G.left[0].copy())  # noqa: SLF001
                state = ours.informed(state, me, remembered)
                if not engaged:
                    pilot.engage(state)
                command(c, me, pilot.drive(state), pilot.hub_xy)
            engaged = True
            since += 1
        elif engaged:
            A.drives[:], A.fuels[:] = False, False
        ours.play(1)
        if (tick + 1) % sk.DECISION == 0:
            ours.sense()
            ours.look()
            watch.step()
            remembered = watch.recall(me)  # updates the memory: a policy needs the call too
        if live:
            moved += np.hypot(*sim.state.vel[0, :, :2].T) > MOVING
            seconds += 1
    fuel, fouls = G.fuel_auto[0] + G.fuel_teleop[0], foul_points(sim)[0]
    moved /= max(seconds, 1)
    out = dict(arm=V4 if learns else HAND, seed=seed, me=me,
               choices=chooser.count if learns else 0, wall=round(time.perf_counter() - t0, 1),
               ours=int(fuel[side]), theirs=int(fuel[1 - side]), fouls_for=int(fouls[side]),
               fouls_against=int(fouls[1 - side]),
               penalties=int(sim.fouls.count[0, me].sum()),
               g407=int(sim.fouls.count[0, me, 2]), moving=round(float(moved[me]), 3),
               others_moving=round(float(np.delete(moved, me).mean()), 3))  # fmt: skip
    out |= {"sensors": stamp.tag(ours.stamp), "setup": label(dealer.setup), "start": stamp.START,
            "until": UNTIL}  # fmt: skip
    out |= {"for": out["ours"] + out["fouls_for"], "against": out["theirs"] + out["fouls_against"]}
    return out | (counts or counted(ours, me))


def counted(ours, me: int) -> dict:
    stats = {k: int(v[0, me]) for k, v in ours.stats._asdict().items() if k not in sk.UNCOUNTED}
    return stats | {"damage": float(ours.sim.game.damage[0, me])}


def command(c, me: int, d, hub) -> None:
    """The hand-written strategy's `Drive` as the command of robot `me`, as `fsd.rig.apply`."""
    c.chassis[0, me] = d.vx, d.vy, d.omega
    c.intake[0, me], c.shoot[0, me], c.extake[0, me] = d.intake, d.shoot, d.extake
    c.arm[0, me] = sk.UP if d.lift else MIDDLE if d.fold else sk.DOWN
    c.aim[0, me] = d.aim or hub


def told_here(field: str = FIELD) -> dict:
    """The stamp of what both arms are told on a field."""
    return told_by(config_for((0,), field=field)[0])
