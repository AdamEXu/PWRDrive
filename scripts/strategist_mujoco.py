"""A match of `scripts.strategist_experiment` in MuJoCo or in 2D, with a trace of every tick."""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np

from pwrdrive.strategist.interface import Interface
from pwrdrive.strategist.setup import FIELD, SHOTS_PER_S, config_for
from scripts.strategist_experiment import HAND, V4, in_2d, play

WHERE = ("mujoco", "sim2d")
LIVE = slice(1150, 8150)  # ticks of TELEOP
KEYS = ("tick", "pose", "vel", "tilt", "touch", "goal", "stop", "mix", "over", "kind", "fuel_act",
        "cap", "held", "load", "intake", "fuel", "fouls", "count", "damage", "believed", "pin",
        "pinned", "true_pin", "true_pinned", "touched", "true_touched", "sent")  # fmt: skip
EVENTS = ("change", "calls", "shots")


class Kit:
    """`sim2d.simref.Sim2d` as far as `strategist_experiment.play` uses it."""

    def __init__(self, config):
        from pwrdrive.strategist.mujoco_match import MujocoMatch

        self.sim = MujocoMatch(config)

    def _frame(self):
        return self.sim.frame


@functools.lru_cache(2)
def in_mujoco(me: int, field: str = FIELD, forward: bool = False):
    config, poses = config_for((me,), field=field, forward=forward)
    return Kit(config), poses


def recorded(base, log: dict[str, list]):
    """The interface `base`, writing every tick into `log`."""

    class Recorded(base):
        def __init__(self, sim, learners, *args, **kw):
            super().__init__(sim, learners, *args, **kw)
            self.me = int(np.flatnonzero(learners)[0])
            log.update({k: [] for k in (*KEYS, *EVENTS)})
            self.was = None

        def play(self, ticks: int) -> None:
            G, i = self.sim.game, self.me
            wheels = *G.rpm[0, i], G.rpm_set[0, i]
            super().play(ticks)
            s, A, X, i = self.sim, self.brain, self.tracks, self.me
            S, B, F, G = s.state, s.bots, s.balls, s.game
            v, q = self.V[0, G.alliance[0, i]], B.quat[0]
            up = np.clip(1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1.0, 1.0)
            row = dict(
                tick=G.tick[0], pose=S.pose[0], vel=S.vel[0], tilt=np.degrees(np.arccos(up)),
                touch=B.touch[0], goal=self.turned(i, *A.goal[0, i]), stop=A.stop[0, i],
                mix=A.mix[0, i], over=A.over[0, i], kind=A.kind[0, i], fuel_act=A.fuel[0, i],
                cap=A.cap[0, i], held=G.path_n[0], load=self.heat.load[0, i],
                intake=s.command.intake[0, i],
                fuel=G.fuel_auto[0] + G.fuel_teleop[0], fouls=G.fouls[0],
                count=s.fouls.count[0, i], damage=G.damage[0], believed=v["e_err"][i, :3],
                pin=X.pin[0, i], pinned=X.pinned[0, i], true_pin=v["pin"][i, :6],
                true_pinned=v["pin"][:6, i], touched=X.touch[0, i] == 0.0,
                true_touched=v["touch"][i, :6] == 0.0, sent=A.sent[0, i, 0],
            )  # fmt: skip
            for k, x in row.items():
                x = np.array(x)
                log[k].append(x.astype(np.float32) if x.dtype == np.float64 else x)
            t, book = int(G.tick[0]), s.fouls
            log["calls"] += [(t, *c) for c in book.calls[0, : book.calls_n[0]]]
            for b in np.flatnonzero((G.launched[0] == t - 1) & (G.shot_by[0] == i)):
                log["shots"].append((t, b, G.at_hub[0, b], *G.p0[0, b], *G.v0[0, b],
                                     *s.command.aim[0, i], A.last[0, i], A.fuel[0, i],
                                     *S.pose[0, i], *S.vel[0, i, :2], *G.perr[0, i], *wheels,
                                     G.rpm_set[0, i]))  # fmt: skip
            now = F.state[0]
            if self.was is not None:
                for b in np.flatnonzero(now != self.was):
                    log["change"].append(
                        (
                            t,
                            b,
                            self.was[b],
                            now[b],
                            F.owner[0, b],
                            G.shot_by[0, b],
                            G.at_hub[0, b],
                            *F.pos[0, b],
                        )
                    )
            self.was = now.copy()

    return Recorded


def begins(on: np.ndarray, gap: int = 15) -> int:
    t = np.flatnonzero(on)
    return int(len(t) and 1 + (np.diff(t) > gap).sum())


def spans(on: np.ndarray) -> np.ndarray:
    """How long `on` stays true, each time."""
    edge = np.diff(np.r_[0, on.astype(int), 0])
    return np.flatnonzero(edge == -1) - np.flatnonzero(edge == 1)


def summary(log: dict[str, np.ndarray], me: int) -> dict:
    """What is counted the same way in both simulators, from the trace alone."""
    speed = np.hypot(*log["vel"][LIVE, me, :2].T)
    touch = log["touch"][LIVE, me].astype(int)
    tilt, c = log["tilt"][LIVE, me], log["change"]
    mine = c[c[:, 5] == me] if len(c) else np.zeros((0, 10))
    leaning, waits = spans((touch & 3 > 0) & (speed < 0.15)), spans(speed < 0.15)
    off = np.hypot(*log["believed"][LIVE, :2].T)
    out = dict(
        stuck_s=round(0.02 * float(leaning[leaning >= 50].sum()), 2),
        still_s=round(0.02 * float(waits[waits >= 50].sum()), 2),
        touches_robot=begins(touch & 2 > 0), touches_wall=begins(touch & 1 > 0),
        touch_robot_s=round(0.02 * float((touch & 2 > 0).sum()), 2),
        touch_wall_s=round(0.02 * float((touch & 1 > 0).sum()), 2),
        max_tilt=round(float(tilt.max()), 1), tipped=int(tilt.max() > 60.0),
        tips_all=int((log["tilt"][: LIVE.stop].max(0) > 60.0).sum()),
        mean_speed=round(float(speed.mean()), 3),
        pose_error=round(float(off.mean()), 3),
        steered=round(float((log["mix"][: LIVE.stop] > 0).mean()), 3),
        frame_launched=int((mine[:, 3] == 2).sum()),
        frame_in_hub=int(((mine[:, 2] == 2) & (mine[:, 3] == 4)).sum()),
    )  # fmt: skip
    return {k: v.item() if isinstance(v, np.generic) else v for k, v in out.items()}


def one(where: str, seed: int, policy: str | None, driver: str | None, out: str,
        shots: float = SHOTS_PER_S, field: str = FIELD, record: bool = False,
        forward: bool = False, gain: float | None = None) -> dict:  # fmt: skip
    """The row of a match. Its trace goes to `out`/traces, and with `record` a recording for
    `pwrdrive replay` beside it."""
    ready, base = in_2d, Interface
    if where == "mujoco":
        from pwrdrive.strategist.mujoco_match import MujocoInterface as base  # noqa: N813

        ready = in_mujoco
    me, name = seed % 6, f"{where}_{V4 if policy else HAND}_{seed}"
    recorder = None
    if record:
        from pwrdrive.record.writer import ParquetRecorder

        sim = in_mujoco(me, field, *([True] if forward else []))[0].sim
        path = Path(out) / f"{name}.parquet"
        recorder = sim.recorder = ParquetRecorder(sim.config, path, queue_max=20_000)
    log: dict[str, list] = {}
    try:
        row = play(seed, policy, driver, shots, field, ready, recorded(base, log),
                   forward=forward, gain=gain)
    finally:
        if recorder:
            recorder.close()
            sim.recorder = None
    trace = {k: np.array(v) for k, v in log.items()}
    np.savez_compressed(Path(out) / "traces" / f"{name}.npz", **trace)
    return {"sim": where, "shots": shots, "field": field} | row | summary(trace, me)
