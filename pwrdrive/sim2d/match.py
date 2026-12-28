"""`MatchSim`: many worlds of whole 2026 matches, stepped together.

    sim = MatchSim(config, worlds=1024)          # the robots, balls and rules of a `Config`
    sim.reset(seed=0)                            # stages the balls and lets them settle
    sim.start()                                  # the match clock runs from here
    sim.scripted()                               # commands of the robots with a scripted driver
    sim.command.chassis[:, 0] = ...             # (worlds, robots, 3), field-relative, m/s and rad/s
    sim.step()

Everything is in plain arrays by world: `state.pose`, `bots`, `balls.pos`, `game`,
`fouls` (every robot's penalties and cards, `core.fouls.Book`). The driving-only
simulator (`arena`, `physics`) does not know about this one.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from pwrdrive.config.models import Config, RobotParams
from pwrdrive.core import fouls, strikes

from . import match_config as mc
from . import match_drivers as md
from . import match_field as mf
from . import match_game as mg
from . import match_others as mo
from . import match_physics as mp
from . import physics as ph
from .bumpers import IDLE_AMPS, motor


def drive_state(w: int, r: int) -> tuple[ph.State, ph.Plant]:
    f, rp = np.zeros, RobotParams()
    state = ph.State(
        pose=f((w, r, 3)), vel=f((w, r, 3)), az=f((w, r, 4)), set_az=f((w, r, 4)),
        set_v=f((w, r, 4)), queue=f((w, r, ph.QUEUE, 3)), eff=f((w, r, 3)),
        left=f((w, r), np.int64), held=f((w, r), bool), vbus=np.full((w, r), rp.battery_v_oc),
        brown=f((w, r), bool), recover=f((w, r)), touch=f((w, r), np.uint8), hit=f((w, r)),
        seed=f(w, np.uint64), kind=f((w, r), np.int64), n=np.full(w, r, np.int64),
    )  # fmt: skip
    full = lambda v, *s, t=float: np.full((w, *s), v, t)  # noqa: E731
    plant = ph.Plant(
        mass=full(rp.mass, r), moi=full(rp.moi, r), cof=full(rp.wheel_cof, r),
        efficiency=full(rp.drive_efficiency, r, 4), voc=full(rp.battery_v_oc, r),
        rpack=full(rp.battery_r_pack, r), steer_k=full(rp.steer_k, r, 4), offset=full(0.0, r, 4),
        latency=full(rp.command_latency_ticks, r, t=np.int64), amps=full(IDLE_AMPS, r),
        overrun_p=full(0.0), overrun_mean=full(1.0), overrun_max=full(1, t=np.int64),
        friction=full(0.0),
    )  # fmt: skip
    return state, plant


def bodies(w: int, r: int, balls: int, rest: float) -> tuple[mp.Bots, mp.Balls]:
    f = np.zeros
    level = np.array([1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0])
    bots = mp.Bots(
        pos=np.tile([0.0, 0.0, rest], (w, r, 1)), quat=np.tile([1.0, 0, 0, 0], (w, r, 1)),
        vel=f((w, r, 3)), spin=f((w, r, 3)), seen=np.tile(level, (w, r, 1)),
        seen_z=np.tile([0.0, 0.0, rest], (w, r, 1)), wheel_n=f((w, r, 4)), frame_n=f((w, r)),
        frame_drag=f((w, r)), drag_at=f((w, r, 3)), total=f((w, r)), touched=f((w, r), bool),
        support=np.ones((w, r, 4)),
        arm_pos=f((w, r, 3)), arm_axis=f((w, r, 3)), arm_on=np.ones((w, r), bool),
        wheel_l=f((w, r, 4)), ours=f((w, r), bool), roller=f((w, r, 2)), roller_at=f((w, r, 3)),
        roller_axis=f((w, r, 3)), touch=f((w, r), np.uint8), pairs=f((w, r, r), bool),
        hits=f((w, mp.MAX_HITS, 8)), hits_i=f((w, mp.MAX_HITS, 5), np.int64),
        hits_n=f(w, np.int64), was_pos=f((w, r, 3)),
        was_quat=f((w, r, 4)), was_vel=f((w, r, 3)), was_spin=f((w, r, 3)),
    )  # fmt: skip
    fuel = mp.Balls(
        pos=f((w, balls, 3)), vel=f((w, balls, 3)), spin=f((w, balls, 3)),
        state=np.full((w, balls), mp.WAITING, np.uint8), owner=np.full((w, balls), -1, np.int16),
        still=f((w, balls), np.uint8), let_go=f((w, balls), bool),
    )  # fmt: skip
    return bots, fuel


_BUILT: dict[str, tuple] = {}


def built(config: Config) -> tuple[mp.Scene, mp.Body, strikes.Parts]:
    """The scene, the robot's body and what a ball in the air can strike, compiled once per process
    for each field and robot."""
    parts = ("field_file", "robot_params", "fuel", "our_intake", "solver")
    above = config.shooting.handoff_z - mp.BALL_R
    key = repr([getattr(config, p, None) for p in parts] + [above])
    if key not in _BUILT:
        model = mf.compiled(config)
        _BUILT[key] = (
            mf.scene(model), mf.body(model, config), strikes.parts(model, above)
        )  # fmt: skip
    return _BUILT[key]


@ph.nb.njit(cache=True, nogil=True, error_model="numpy")
def pose_part(W, first, every, S, B, G, K, D, which):
    for w in range(first, S.pose.shape[0], every):
        if which[w]:
            for i in range(S.n[w]):
                mg.pose_arm(B, K.arm, D, w, i, G.wrist[w, i], D.roller)


@ph.nb.njit(cache=True, nogil=True, error_model="numpy")
def ready_part(W, first, every, S, B, F, G, K, which, ready):
    """Wheels at speed and turrets on the hub, as `Sim.reset` leaves them."""
    H, own = K.shooter, np.array([np.nan, np.nan])
    for w in range(first, S.pose.shape[0], every):
        if not which[w]:
            continue
        snap = ready and not G.cold[w]
        for i in range(S.n[w]):
            d, bearing, G.azimuth[w, i] = mg.aim_at(
                G, K, w, i, S.pose[w, i], B.pos[w, i, 2], 0.0, 0.0, 0.0, own
            )
            armed = G.path_n[w, i] > 0
            to = H.base_rpm
            if armed and snap:
                to = ph.clip(H.rpm_per_m * d + H.rpm_intercept, H.min_rpm, H.max_rpm)
            G.rpm_set[w, i], G.rpm[w, i, :] = to, (to if snap else 0.0)
            turret = bearing if snap and (armed or not H.park) else 0.0
            G.turret[w, i] = G.turret_to[w, i] = turret
            idle = K.power.setpoint / (1.0 + K.power.tau * K.power.decay)
            G.flywheel[w, i] = 0.0 if G.cold[w] else idle
            G.inrush[w, i] = K.power.inrush_s
        mg.carry(B, F, G, K, w, S.n[w])


class MatchSim:
    def __init__(self, config: Config, worlds: int = 1, balls: int | None = None,
                 threads: int | None = None):  # fmt: skip
        self.config, self.worlds = config, worlds
        self.robots = n = config.num_robots
        self.pool = p = config.fuel.pool_size if balls is None else max(balls, 1)
        self.scene, self.body, parts = built(config)
        self.rules = mc.rules(config, parts)
        self.motor = motor()
        self.state, self.plant = drive_state(worlds, max(n, 1))
        self.state.n[:] = n
        self.bots, self.balls = bodies(worlds, max(n, 1), p, self.body.rest)
        self.game = mc.game(worlds, max(n, 1), p)
        self.fouls = fouls.book(worlds, max(n, 1), p)
        threads = min(worlds, threads or ph.nb.get_num_threads())
        self.work = [mp.work(p) for _ in range(threads)]
        self._pool = ThreadPoolExecutor(threads) if threads > 1 else None
        r = (worlds, max(n, 1))
        self.command = mg.Command(
            np.zeros((*r, 3)), np.zeros(r, bool), np.zeros(r, bool), np.zeros(r, bool),
            np.full(r, -1, np.int8), np.full((*r, 2), np.nan), np.zeros((*r, 3)),
        )  # fmt: skip
        self.held, self._all = np.full(r, -1, np.int64), np.ones(worlds, bool)
        self.plan, self.script = md.plan(config), md.script(worlds, max(n, 1))
        self.driven = np.zeros(r, bool)
        play = ("scripted", "idle") if config.others.strength > 0.0 else ("scripted",)
        self.driven[:, :n] = [e.control.value in play for e in config.robots]
        self.others = mo.Others(self) if config.others.strength > 0.0 else None
        g = self.game
        for i, e in enumerate(config.robots):
            g.alliance[:, i] = mc.ALLIANCES.index(str(e.alliance.value))
            g.human[:, i] = e.control.value == "human"
            g.auto_idle[:, i] = e.auton_is_idle
            g.stores[:, i] = mc.stores_balls(config, i)
            g.ours[:, i] = self.bots.ours[:, i] = mc.is_ours(config, i)
        g.rate[:] = 1.0
        g.trigger[:] = config.shooting.manual_fire
        g.cold[:] = config.match.practice_mode and not config.match.practice_drive
        self._stage = None

    def reset(self, poses, seed: int | np.ndarray = 0, which=None, stage: bool = True) -> None:
        """Worlds `which` (all) back to the start, robots at `poses` (robots, 3) or by world.
        `seed`: one number, or one for each of those worlds. `stage` False: no balls at all."""
        which = np.ones(self.worlds, bool) if which is None else np.asarray(which, bool)
        at = np.flatnonzero(which)
        S, B, F, G, n = self.state, self.bots, self.balls, self.game, self.robots
        poses = np.broadcast_to(np.asarray(poses, float), (self.worlds, n, 3))[at]
        S.seed[at] = (
            np.asarray(seed, np.uint64) if np.ndim(seed)
            else np.random.SeedSequence(int(seed)).generate_state(len(at), np.uint64)
        )  # fmt: skip
        for a in (S.vel, S.az, S.set_az, S.set_v, S.queue, S.eff, S.left, S.held, S.brown,
                  S.recover, B.vel, B.spin, B.wheel_n, B.frame_n, B.frame_drag, B.drag_at,
                  B.total, B.touched, B.wheel_l, B.roller, F.vel, F.spin, F.still,
                  F.let_go):  # fmt: skip
            a[at] = 0
        S.vbus[at] = self.config.robot_params.battery_v_oc
        keep = ("alliance", "human", "auto_idle", "stores", "ours", "trigger", "cold", "rate",
                "scatter", "refuse")  # fmt: skip
        for k, a in zip(G._fields, G, strict=True):
            if k not in keep:
                a[at] = 0
        for a in (G.clock, G.leader, G.shover, G.dwell_by, G.barred_by, G.arrives):
            a[at] = -1
        G.launched[at] = mg.NEVER
        fouls.clear(self.fouls, at)
        for a in (G.wrist, G.wrist_sp, G.wrist_cmd):
            a[at] = self.rules.arm.u_bottom
        self.script.start_y[at], self.script.last[at] = np.nan, -1
        self.script.turn[at] = -1
        for a in (self.script.stall, self.script.nudge, self.script.unclog):
            a[at] = 0
        if self.others is not None:
            self.others.deal(at)
        self.command.chassis[at] = 0.0
        self.command.arm[at], self.command.aim[at] = -1, np.nan
        for a in (self.command.intake, self.command.extake, self.command.shoot):
            a[at] = False
        S.pose[at, :n] = poses
        B.pos[at, :, 2], B.quat[at], B.support[at] = self.body.rest, 0.0, 1.0
        B.pos[at, :n, :2] = poses[..., :2]
        half = poses[..., 2] / 2.0
        B.quat[at, :, 0] = 1.0
        B.quat[at, :n, 0], B.quat[at, :n, 3] = np.cos(half), np.sin(half)
        self._look(at)
        F.state[at], F.owner[at] = mp.WAITING, -1
        F.pos[at] = self._parked()
        if stage:
            self._put(at, poses)
        self._each(pose_part, S, B, G, self.rules, self.body, which)
        self._physics(which, round(self.config.fuel.settle_time / mg.TICK), False)
        self._each(ready_part, S, B, F, G, self.rules, which, self.config.shooter.start_ready)
        self._look(at)

    def _parked(self) -> np.ndarray:
        b = np.arange(self.pool)
        return np.stack([1.0 + 0.3 * (b % 24), -3.0 - 0.3 * (b // 24), np.full(self.pool, -5.0)], 1)

    def _look(self, at) -> None:
        B = self.bots
        for w in at:
            for i in range(self.robots):
                mp.sh.matrix(B.quat[w, i], B.seen[w, i])
        B.seen_z[at] = B.pos[at]

    def _put(self, at, poses) -> None:
        """The balls where `FuelSystem.reset` puts them. The layout depends on the robots only when
        one stands in it, so it is worked out once for each set of start places."""
        F, G, n = self.balls, self.game, self.robots
        if self._stage is None:
            self._stage = {}
        jitter = self.config.fuel.stage_jitter
        for w, pose in zip(at, poses, strict=True):
            key = pose[:, :2].tobytes()
            if key not in self._stage:
                fuel = self.config.fuel.model_copy(update={"stage_jitter": 0.0})
                s = mc.Staging(self.config.model_copy(update={"fuel": fuel}), n)
                s.reset(None, np.random.default_rng(0), pose[:, :2])
                if len(self._stage) > 4096:
                    self._stage.clear()
                self._stage[key] = s
            s = self._stage[key]
            F.pos[w], F.state[w], F.owner[w] = s.pos, s.state, s.owner
            lying = s.state == mp.FIELD
            rng = np.random.default_rng(self.state.seed[w])
            F.pos[w, lying, :2] += rng.uniform(-jitter, jitter, (int(lying.sum()), 2))
            for end, ids in enumerate(s.chutes):
                G.chute[w, end, : len(ids)], G.chute_n[w, end] = ids, len(ids)
            for i, ids in enumerate(s.hoppers):
                self.load(w, i, ids)

    def load(self, w: int, i: int, ids) -> None:
        """Balls `ids` in robot i, held back until the match starts or the intake runs."""
        G, F, k = self.game, self.balls, len(ids)
        route = self.rules.ours.lane if G.ours[w, i] else self.rules.intake.path
        pitch = self.rules.intake.pitch
        G.path_n[w, i] = k
        G.path[w, i, :k] = ids
        G.path_s[w, i, :k] = min(route.length, (k - 1) * pitch) - np.arange(k) * pitch
        G.path_state[w, i, :k] = mg.STAGED
        G.path_off[w, i], G.path_ds[w, i] = 0.0, 0.0
        F.state[w, ids], F.owner[w, ids] = mp.HELD, i

    def release(self, which=slice(None)) -> None:
        s = self.game.path_state[which]
        self.game.path_state[which] = np.where(s == mg.STAGED, mg.MOVING, s)

    def start(self, which=slice(None)) -> None:
        G = self.game
        G.running[which], G.began[which] = True, G.tick[which]
        self.release(which)

    def scripted(self, who=None) -> None:
        """Commands of the scripted drivers, once a tick: those of `others` if the config gives them
        a strength, else the simple ones. `who` (worlds, robots): all that are `driven`."""
        who = self.driven if who is None else who
        if self.others is not None:
            self._each(mo.drive_part, *self.others.parts(), who)
            return
        self._each(md.drive_part, self.state, self.balls, self.game, self.plan, self.script,
                   self.command, who)  # fmt: skip

    def step(self) -> None:
        S, B, F, G, K, D = self.state, self.bots, self.balls, self.game, self.rules, self.body
        self._each(mg.before_part, S, self.plant, B, F, G, K, D, self.command, self.fouls)
        self._physics(self._all, 1, True)
        self._each(mg.after_part, S, B, F, G, K, self.scene, D, self.command, self.fouls)

    def _physics(self, which, ticks: int, driven: bool) -> None:
        self._each(mp.tick_part, self.state, self.plant, self.motor, self.bots, self.balls,
                   self.scene, self.body, self.command.gated, self.held, which, ticks,
                   driven, self.rules.old)  # fmt: skip

    def _each(self, part, *args) -> None:
        """Run a kernel over all worlds. Numba's own parallel loops take no nested structures."""
        if self._pool is None:
            part(self.work[0], 0, 1, *args)
            return
        k = len(self.work)
        for job in [self._pool.submit(part, self.work[t], t, k, *args) for t in range(k)]:
            job.result()

    def true_fuel(self, viewer: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """What `fuel_map.fast.FastFuelMap.step` takes for the cameras of robot `viewer`: every ball
        on the field or in the air (worlds, balls, 3), NaN for the others; its pose (x, y, yaw,
        pitch, roll, z); the other robots as boxes (x, y, half length, half width, yaw, height)."""
        F, B, n = self.balls, self.bots, self.robots
        seen = (F.state == mp.FIELD) | (F.state == mp.FLYING)
        balls = np.where(seen[..., None], F.pos, np.nan)
        others = [i for i in range(n) if i != viewer]
        boxes = np.empty((self.worlds, n - 1, 6))
        boxes[..., :2], boxes[..., 4] = B.pos[:, others, :2], self.state.pose[:, others, 2]
        boxes[..., 2:4] = self.body.half[:2]
        boxes[..., 5] = self.config.robot_params.robot_height
        return balls, self.pose6(viewer)[:, [0, 1, 5, 4, 3, 2]], boxes

    def pose6(self, i: int = 0) -> np.ndarray:
        w, x, y, z = np.moveaxis(self.bots.quat[:, i], -1, 0)
        roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
        at = self.bots.pos[:, i].copy()
        at[:, 2] -= self.body.rest
        return np.column_stack([at, roll, pitch, self.state.pose[:, i, 2]])

    def nbytes(self) -> int:
        total = 0
        parts = [self.state, self.plant, self.bots, self.balls, self.game, self.command,
                 self.fouls, self.script, *self.work]  # fmt: skip
        for part in parts:
            total += sum(a.nbytes for a in part if isinstance(a, np.ndarray))
        if self.others is not None:
            total += self.others.nbytes()
        return total


__all__ = ["MatchSim", "bodies", "built", "drive_state"]
