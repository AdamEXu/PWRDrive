"""`Interface`: strategists choose, the learned driver drives, in many match worlds at once.

    sim = MatchSim(config, worlds=1024)
    play = Interface(sim, learners, driver="driver.npz", told=True)
    sim.reset(poses, seeds); sim.start(); play.reset()
    while ...:
        cells, fuels = play.masks()                     # where `play.due`
        play.choose(play.due, cell, fuel, cap)
        play.step()                                     # 4 ticks: network, filter, match

Everything between two calls is compiled. A choice is a cell (0..287, in the alliance's own frame),
a fuel action (CLOSED, HUB, LOB + spot) and a speed cap. Robots that are not learners run the
scripted drivers unless `scripted` says otherwise: those of `pwrdrive.others`, which keep moving, if
the config gives them a strength (`sim.driven` has to be off for the learners before the reset).
They choose from the true places of the balls: they stand for human drivers, who see the field.
Nothing of their minds or choices reaches a learner, `watch` or `informed`.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pwrdrive.core import aiming
from pwrdrive.core.model import load_field as load_spec
from pwrdrive.core.passing import PASS_DEPTH, PASS_LONG, PASS_SHORT, PASS_SIDE, gun_of
from pwrdrive.fuel_map import geometry as fg
from pwrdrive.learned_driving import arena_kernel as ak
from pwrdrive.learned_driving import pose_error
from pwrdrive.learned_driving.arena_config import ArenaConfig, arena_kernel_config
from pwrdrive.learned_driving.arena_policy import ArenaPolicy
from pwrdrive.learned_driving.baseline import ARENA_BASELINE
from pwrdrive.learned_driving.baseline import _params as planner_params
from pwrdrive.learned_driving.field import OUR_HALF, load_field
from pwrdrive.learned_driving.human_config import game
from pwrdrive.learned_driving.shield import HISTORY, LIGHT, STATE, Shield, fresh
from pwrdrive.sim2d import match_game as mg
from pwrdrive.sim2d import match_physics as mp
from pwrdrive.sim2d.match import MatchSim, built
from pwrdrive.sim2d.match_others import Others
from pwrdrive.sim2d.robots import load_robots

from . import heat, sight, stamp, steer, tracks
from . import kernel as sk

STATES = ("down", "idle", "stowed")
BRAINS = {"primary": (1.0,), "driver": (1.0,), "defender": (1.0,)}


def foul_points(sim: MatchSim) -> np.ndarray:
    """(worlds, 2): what each alliance was given for the other's fouls. The one place that reads
    them; `sim.fouls` has them by robot and kind."""
    return sim.game.fouls.copy()


def upright(yaw: float, pitch: float, roll: float) -> np.ndarray:
    (cy, cp, cr), (sy, sp, sr) = (
        [f(0.5 * a) for a in (yaw, pitch, roll)] for f in (math.cos, math.sin))  # fmt: skip
    return np.array((cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy))  # fmt: skip


def lob_range(config, robot: int) -> tuple[float, float]:
    """The shortest and longest pass the shooter can make standing still."""
    z, far = 0.25, np.arange(0.5, 16.0, 0.05)
    floor = 0.5 * config.fuel.diameter
    ok = []
    for d in far:
        s = aiming.shot(config, (0.0, 0.0, z, 0.0), (0.0, 0.0, 0.0), (d, 0.0, floor), PASS_SHORT,
                        robot)  # fmt: skip
        ok.append(s.ok or (s.why == aiming.TOO_CLOSE and s.miss < PASS_LONG))
    can = far[np.array(ok)]
    return float(can.min()), float(can.max())


def rule(config, robot: int, field, walls: bool, aims: bool, nose: bool = True) -> sk.Rule:
    spec = load_spec(config.field_file)
    L, W = spec.length, spec.width
    hubs = np.array([(*np.subtract(h["center"], h["half"][:2]), *np.add(h["center"], h["half"][:2]))
                     for h in map(spec.hub, ("blue", "red"))])  # fmt: skip
    scene = built(config)[0]
    roofs = [(*scene.low[o, :2], *scene.high[o, :2])
             for o in range(len(scene.kind)) if scene.kind[o] == mp.CEILING]  # fmt: skip
    face, mid = hubs[0, 2] + sk.OUTSIDE, 0.5 * W
    lobs = [(x, mid + side * off) for x, off in ((PASS_DEPTH, PASS_SIDE), (face, PASS_SIDE / 2))
            for side in (-1.0, 1.0)]  # fmt: skip
    zone = spec.alliance_zone("blue")
    close, far = lob_range(config, robot)
    spots, ok = sk.cell_spots(field, OUR_HALF, walls, nose)
    return sk.Rule(
        length=float(L), width=float(W), line=float(zone[2] - zone[0]), half=OUR_HALF, hubs=hubs,
        roofs=np.array(roofs, float).reshape(-1, 4), lobs=np.array(lobs),
        way=config.feed_times(robot)[0], gap=config.feed_times(robot)[1], far=far, close=close,
        kinds=np.array([load_robots().names.index(f"4765 intake {s}") for s in STATES]),
        spots=spots, ok=ok, aims=aims, gun=gun_of(config, robot), clear=nose,
    )  # fmt: skip


def told_by(config, fuel: str = "map", sensing: str = "real", cameras: str = sight.CAMERAS[0],
            real=tracks.ALL, trust=tracks.TRUST, sees_all: bool = False,
            gain: float | None = None) -> dict:  # fmt: skip
    """The `stamp` of what the learners of an interface with these settings are told."""
    more = {}
    if config.robot_sight.forward_camera:
        from pwrdrive.render.cameras import FORWARD_MOUNT

        more[stamp.FORWARD] = FORWARD_MOUNT
    return stamp.make(
        fuel="truth" if sees_all else fuel, sensing=sensing, cameras=cameras,
        field=config.field_file.stem, sensors=heat.about(gain),
        tracks=dict(real=real, trust=trust, limits=tracks.limits(config.robot_sight).tolist(),
                    errors=tracks.ERRORS.tolist(), speed=(tracks.PARKED_ERROR, tracks.SPEED_ERROR),
                    contact=tracks.about()),
        **more,
    )  # fmt: skip


class Interface:
    def __init__(self, sim: MatchSim, learners, driver: str | Path | None = None, *,
                 told: bool = False, sensed_only: bool | None = None, sensing: str = "true",
                 shield: bool = True, scripted=None, seed: int = 0, walls: bool = True,
                 aims: bool = True, sees_all: bool = False,
                 near: bool = True, nose: bool = True, room: bool = True,
                 lets: bool = False, slow: bool = True, gaps: bool = True, opens: bool = True,
                 frees: bool = True, bumps: bool = True, real=tracks.ALL,
                 trust=tracks.TRUST, balls: str = sight.CAMERAS[0], fuel: str = "map",
                 gain: float | None = None):  # fmt: skip
        """`learners` (robots,) or (worlds, robots). `told`: the driver was trained to read that its
        goal keeps moving. `sensing`: "true"; "trained", with the errors of its own pose and of its
        sightings that the driver was trained with; or "real", with those of its own pose, the
        robots its cameras can follow (`tracks`, where `real` and `trust` are explained) and its
        shots and their lockout by the pose it believes in. `balls`: one of `sight.CAMERAS`.
        `fuel`: "map", the yellow those cameras see (`heat`); or "list", each ball by itself
        (`sight`), which no robot of ours can do, to measure what that is worth. `gain`: the share
        of a cell of the map that one image replaces, if not that of `fuel_map`. Without a `driver`
        the caller sets `brain.held` (m/s, rad/s) every step. `walls`: the cells along
        the walls can be chosen too. `aims`: a robot sent to a cell with its intake open goes for
        the fuel that lies there, and is due again when that is gone. `sees_all`: any ball where it
        truly is. `near`: ordinary
        steering takes over for goals at a wall or under 2 m away (`steer`). `nose`: it
        keeps the lowered intake off walls and structures. `room`: no command closes on a tracked
        robot faster than the way to it allows. `lets`: with "real" sensing it
        backs off an opponent before a pin is counted, and from one that is. `slow`: with `nose`,
        the lowered intake comes slowly to the outer walls. `gaps`: no route passes behind the
        uprights of a tower. `opens`: it does not stay in a trench or before a bump while a partner
        closes the other (`steer.open_gate`). `frees`: a robot that stands although it is sent
        somewhere stops turning, then backs out (`steer.unjam`). `bumps`: a robot whose
        way out is shut, both trenches taken, crosses a bump."""
        W, n = sim.worlds, sim.robots
        self.sim, self.rng = sim, np.random.default_rng(seed)
        who = np.broadcast_to(np.asarray(learners, bool), (W, n)).copy()
        config = sim.config
        robot = int(np.flatnonzero(who[0])[0])
        actual = sensing == "real"
        self.stamp = told_by(config, fuel, sensing, balls, real, trust, sees_all, gain)
        season = config.field_file.stem.removeprefix("rebuilt_")
        g = game(season)
        arena = ArenaConfig(field_path=g.field_path, human_game=season,
                            sensed_only=told or actual if sensed_only is None else sensed_only,
                            physics="mujoco",
                            pose_error=sensing in ("trained", "real"))  # fmt: skip
        self.arena = arena
        way = arena.field_options | {"gaps": gaps}
        self.F = load_field(g.field_path, **way).arrays
        self.K = arena_kernel_config(arena, BRAINS)
        self.bare = load_field(g.field_path, **{**way, "bump_mps": 1.5}).arrays
        self.N = planner_params(replace(ARENA_BASELINE, brake=3.0, pos_gain=3.0))
        self.R = rule(config, robot, self.F, walls, aims, nose)
        guard = Shield(self.F, replace(LIGHT, explain=False), period=arena.decision_dt,
                       max_omega=arena.max_omega, rules=g.rules, mirrored=g.mirrored)  # fmt: skip
        self.P, self.planner, self.shield = guard.params, guard.planner, shield
        self.policy = None if driver is None else ArenaPolicy(driver)
        self.V = np.zeros((W, 2), ak.WORLD)
        self.scripted = ~who if scripted is None else np.broadcast_to(scripted, (W, n)).copy()
        crew = sim.others or Others(sim)
        self.others = (sim.others is not None, crew.map, crew.view, crew.mind, crew.command)
        f, r = np.zeros, (W, n)
        self.brain = sk.Brain(
            learns=who, drives=who.copy(), fuels=who.copy(), told=np.full(r, told),
            goal=f((*r, 2)), stop=f(r, bool), first=np.ones(r, bool), moved=f((*r, 2)),
            anchor=f((*r, 2)), since=f(r, np.int64), due=who.copy(), lit=np.ones(r, bool),
            fuel=f(r, np.int64), cap=np.full(r, sk.CAPS[1]), last=np.full(r, sk.HUB, np.int64),
            home=f(r, bool), open=f(r, bool), held=f((*r, 3)), act=f((*r, 3), np.float32),
            state=f(r, STATE), kind=f(r, np.int64),
            face=np.full(r, np.nan), ball=np.full(r, -1, np.int64), lay=f((*r, 2)),
            there=f(r, bool), sent=f((*r, HISTORY, 3)),
            near=np.full(r, near), nose=np.full(r, nose), slow=np.full(r, slow),
            room=np.full(r, room), wait=f((*r, 1)),
            opens=np.full(r, opens), out=f((*r, 5)),
            ago=np.full((*r, len(self.F.lane) + len(self.F.bump_box)), steer.PARTNER_S),
            frees=np.full(r, frees), jam=f((*r, 8)), asked=f((*r, 2, 2)),
            bumps=np.full(r, bumps), mix=f(r), over=f(r, np.int64),
            shut=f(r, np.int64), since_over=f(r, np.int64), bump=f(r, np.int64), start=f((*r, 2)),
            want=f((*r, 4)), idle=f(r, np.int64),
            felt=f(r, np.int64), jolt=f(r, bool), touch=f((*r, 1), np.uint64),
            dull=np.full((*r, 2), sk.DULL if self.arena.pose_error else (0.0, 0.0)),
        )  # fmt: skip
        self.sight = sight.sight(not sees_all, W, n, sim.balls.state.shape[1], sim.body.half,
                                 config.robot_params.robot_height, seed, balls,
                                 config.field_file, config.robot_sight.forward_camera)  # fmt: skip
        self.tracks = tracks.tracks(actual, config, W, n, sim.body.half, self.sight.static,
                                    self.sight.core, real, trust, lets)  # fmt: skip
        if fuel not in ("map", "list"):
            raise ValueError(f"{fuel!r} is neither 'map' nor 'list'")
        self.heat = heat.heat(fuel == "map" and not sees_all, W, n, sim.balls.state.shape[1],
                              sim.body.half, config.robot_params.robot_height, self.sight.static,
                              balls, config.field_file,
                              config.robot_sight.forward_camera, gain)  # fmt: skip
        self.stats = sk.Stats(*(f(r, np.int64) for _ in sk.Stats._fields))
        self.obs = f((*r, ak.ARENA_OBS_SIZE), np.float32)
        self.act = f((*r, 3), np.float32)
        self.cells = f((*r, sk.CELLS), bool)
        self.fuels = f((*r, sk.FUELS), bool)

    @property
    def due(self) -> np.ndarray:
        return self.brain.due & self.brain.learns

    def reset(self, which=None) -> None:
        """After `sim.reset` and `sim.start` of the worlds `which` (all)."""
        W = self.sim.worlds
        which = np.ones(W, bool) if which is None else np.asarray(which, bool)
        at, G, A = np.flatnonzero(which), self.sim.game, self.brain
        V, n, k = self.V, self.sim.robots, len(at)
        blank = np.zeros((k, 2), ak.WORLD)
        blank["rng"] = self.rng.integers(1, 2**63, (k, 2), np.uint64)
        blank["touch"] = blank["stouch"] = ak.LONG_AGO
        blank["brain"] = blank["mark"] = -1
        blank["half"], blank["behaviour"] = OUR_HALF, ak.PARKED
        blank["plant"] = self.P.plant
        blank["b_mass"], blank["b_moi"] = self.sim.plant.mass[0, 0], self.sim.plant.moi[0, 0]
        for a in (mg.RED, mg.BLUE):
            ours = G.alliance[at] == a
            learns = A.learns[at] & ours
            v = blank[:, a]
            v["n"] = np.where(learns.any(1), n, 0)
            v["team"][:, :n] = ~ours
            v["behaviour"][:, :n] = np.where(learns, ak.BRAIN, ak.PARKED)
            v["brain"][:, :n] = np.where(learns, 0, -1)
            v["max_speed"][:, :n] = A.cap[at]
            if self.arena.pose_error:
                r = self.arena.randomization
                spans = r.other_pos_sigma, r.other_vel_sigma, r.dropout_start
                for name, span in zip(("pos_sigma", "vel_sigma", "drop_p"), spans, strict=True):
                    v[name][:, :n] = self.rng.uniform(*span, (k, n))
            blank[:, a] = v
        V[at] = blank
        for w in at:
            for a in range(2):
                sk.copy_poses(V[w, a], self.sim.state, self.F, w, a)
        for s in self.stats:
            s[at] = 0
        self.stats.had[at] = G.path_n[at]
        self.stats.touched[at] = self.stats.struck_at[at] = -1000
        A.first[at], A.due[at], A.since[at], A.lit[at] = True, A.learns[at], 0, True
        A.fuel[at], A.last[at], A.held[at], A.ball[at] = sk.CLOSED, sk.HUB, 0.0, -1
        A.there[at] = A.stop[at] = A.open[at] = False
        A.lay[at] = 0.0
        A.state[at] = fresh(k * n).reshape(k, n)
        A.sent[at] = A.mix[at] = A.wait[at] = A.out[at] = 0.0
        A.ago[at] = steer.PARTNER_S
        A.jam[at] = A.asked[at] = 0.0
        A.over[at] = A.shut[at] = A.since_over[at] = A.idle[at] = A.felt[at] = 0
        A.jolt[at] = False
        A.touch[at] = self.rng.integers(0, 2**63, (k, n, 1), np.uint64)
        sight.forget(self.sight, at, self.rng)
        heat.forget(self.heat, at, self.rng)
        if self.heat.on[0]:
            self.heat.load[at] = G.path_n[at]
        tracks.forget(self.tracks, at, self.rng)
        self.sense(which, True)
        self.look(which)

    def engage(self, robot: int, world: int = 0, drives: bool = True, fuels: bool = True) -> None:
        """Hands a robot that stands still over, in the middle of a match. What it knows stays as it
        is: another look here would tell a policy more than the hand-written strategy."""
        A, a = self.brain, self.sim.game.alliance[world, robot]
        A.first[world, robot] = A.due[world, robot] = True
        A.drives[world, robot], A.fuels[world, robot] = drives, fuels
        self.V["prev"][world, a, robot] = self.V["past"][world, a, robot] = 0.0
        A.sent[world, robot] = A.mix[world, robot] = A.wait[world, robot] = 0.0
        A.out[world, robot], A.ago[world, robot] = 0.0, steer.PARTNER_S
        A.jam[world, robot] = A.asked[world, robot] = 0.0
        A.over[world, robot] = A.shut[world, robot] = A.idle[world, robot] = 0

    def turned(self, robot: int, x, y, world: int = 0):
        """A point of the field in the frame of the robot's alliance, or back."""
        red = self.sim.game.alliance[world, robot] == mg.RED
        return (self.F.length - x, self.F.width - y) if red else (x, y)

    def informed(self, state, robot: int, remembered=None, world: int = 0):
        """What the robot knows, in the shape of the simulator's `state`, for the hand-written
        strategy: the same pose, tracks, map and guess that a policy is given. `remembered`: points
        of the field from `Watch.recall`. `now`: the pose that shots and their lockout go by. All
        that is not named here is left out. With `sees_all` it is the truth."""
        if not self.sight.on[0]:
            return state
        n, a = self.sim.robots, self.sim.game.alliance[world, robot]
        v, s = self.V[world, a], (-1.0 if a == mg.RED else 1.0)

        def own(x):
            out = np.zeros_like(x)
            out[robot] = x[robot]
            return out

        poses = []
        for lag in (int(v["e_par"][robot, pose_error.LAG]), 0):
            pose, vel = np.zeros((n, 3)), np.zeros((n, 6))
            pose[robot], vel[robot] = state.robot_pose[robot], state.robot_vel[robot]
            if self.arena.pose_error and (lag or self.tracks.on[0]):
                o = v["e_out"][robot, (v["tick"] - lag) % pose_error.RING]
                pose[robot, :2] = self.turned(robot, o[0], o[1], world)
                pose[robot, 2] = math.remainder(o[2] + (math.pi if s < 0 else 0.0), math.tau)
                vel[robot] = s * o[3], s * o[4], 0.0, 0.0, 0.0, o[5]
            poses.append((pose, vel))
        tracks.tell(self.tracks, v, world, robot, tracks.STRATEGIST)
        for j in range(n):
            if j != robot:
                t, lost = v["track"][robot, j], tracks.lost(v, robot, j)
                at = tracks.NOWHERE if lost else self.turned(robot, t[0], t[1], world)
                way = math.atan2(s * t[3], s * t[2]) if math.hypot(t[2], t[3]) > 0.5 else 0.0
                for pose, vel in poses:
                    pose[j], vel[j, :2] = (*at, way), (s * t[2], s * t[3])
        if self.heat.on[0]:
            fuel = heat.known(self.heat, state, robot, world)
        else:
            fuel = sight.known(self.sight, state, robot, world)
        if remembered is not None and len(remembered):
            free = np.flatnonzero(fuel.fuel_state != 0)[: len(remembered)]
            fuel.fuel_pos[free, :2] = remembered[: len(free)]
            fuel.fuel_pos[free, 2], fuel.fuel_state[free] = fg.BALL_R, 0
        match = {k: x for k, x in vars(state.match).items() if k != "match_points"}
        quat = np.tile((1.0, 0.0, 0.0, 0.0), (n, 1))
        quat[robot], high = state.robot_quat[robot], own(state.robot_z)
        if self.heat.on[0] and self.arena.pose_error:
            e = self.heat.prev_est[world, robot]
            yaw, pitch, roll = poses[0][0][robot, 2], e[fg.P_PITCH], e[fg.P_ROLL]
            quat[robot], high[robot] = upright(yaw, pitch, roll), heat.REST_Z + e[fg.P_Z]
        told = dict(
            tick=state.tick, robot_quat=quat, robot_z=high,
            robot_last_controls=own(state.robot_last_controls), robot_hopper=own(fuel.robot_hopper),
            robot_turret=own(state.robot_turret), robot_flywheel_rpm=own(state.robot_flywheel_rpm),
            robot_flywheel_sp=own(state.robot_flywheel_sp),
            robot_shot_exit=own(self.brain.jolt[world]),
            robot_intake_destroyed=own(state.robot_intake_destroyed), fuel_pos=fuel.fuel_pos,
            fuel_vel=fuel.fuel_vel, fuel_state=fuel.fuel_state, match=SimpleNamespace(**match),
        )  # fmt: skip
        published, now = (SimpleNamespace(robot_pose=p, robot_vel=q, **told) for p, q in poses)
        published.now = now
        return published

    def way(self, robot: int, cell: int, world: int = 0) -> np.ndarray:
        """The corners of the route its driver would take to a cell, in the field's frame."""
        v = self.V[world, self.sim.game.alliance[world, robot]]
        to = self.R.spots[cell, :2]
        x, y = v["e_seen"][robot][:2] if self.arena.pose_error else (v["x"][robot], v["y"][robot])
        corners = sk.way_to(self.F, float(x), float(y), *map(float, to))
        return np.column_stack(self.turned(robot, *corners.T, world))

    def sense(self, which=None, first: bool = False) -> None:
        which = np.ones(self.sim.worlds, bool) if which is None else which
        self.sim._each(sk.sense_part, self.sim.state, self.sim.game, self.V, self.K,
                       self.tracks, self.brain, which, first)  # fmt: skip

    def look(self, which=None) -> None:
        """Every learner's cameras, once a decision, in the worlds `which` (all)."""
        s, who = self.sim, self.brain.learns
        if which is not None:
            who = who & np.asarray(which, bool)[:, None]
        if self.heat.on[0]:
            s._each(heat.look_part, s.state, s.bots, s.body, s.balls, s.game, self.heat,
                    self.tracks, self.V, self.F, self.brain, bool(self.arena.pose_error),
                    sk.DECISION * mg.TICK, who)  # fmt: skip
        elif self.sight.on[0]:
            s._each(sight.look_part, s.state, s.bots, s.body, s.balls, s.game, self.sight, who)

    def masks(self) -> tuple[np.ndarray, np.ndarray]:
        s = self.sim
        s._each(sk.mask_part, s.state, s.game, self.V, self.R, self.tracks, self.brain,
                self.cells, self.fuels)  # fmt: skip
        return self.cells, self.fuels

    def choose(self, who, cell=None, fuel=0, cap=1.8, point=None) -> None:
        """`cell` (worlds, robots), or `point` (worlds, robots, 2) in the alliance's own frame."""
        s, r = self.sim, (self.sim.worlds, self.sim.robots)
        wide = lambda v, t: np.broadcast_to(np.asarray(v, t), r).copy()  # noqa: E731
        s._each(
            sk.choose_part, s.state, s.balls, s.game, self.V, self.F, self.R, self.heat,
            self.sight, self.tracks, self.brain, np.asarray(who, bool) & self.brain.learns,
            wide(0 if cell is None else cell, np.int64),
            np.zeros((*r, 2)) if point is None else np.broadcast_to(point, (*r, 2)).copy(),
            wide(fuel, np.int64), wide(cap, float), point is not None,
        )  # fmt: skip

    def drive(self) -> None:
        """The driver's command for the coming decision into `brain.held`."""
        s, A = self.sim, self.brain
        if self.policy is None:
            return
        s._each(sk.around_part, s.state, s.game, self.V, self.F, self.tracks, A)
        s._each(sk.observe_part, s.state, s.game, self.V, self.F, self.K, self.tracks, A, self.obs)
        flat = self.obs.reshape(-1, ak.ARENA_OBS_SIZE)
        self.act[:] = self.policy.act(flat, A.drives.ravel()).reshape(self.act.shape)
        s._each(sk.command_part, s.state, s.game, self.V, self.F, self.K, self.P, self.planner,
                self.tracks, A, s.command, self.obs, self.act, self.shield, self.N,
                self.bare)  # fmt: skip

    def play(self, ticks: int) -> None:
        s = self.sim
        s._each(sk.ticks_part, s.state, s.plant, s.motor, s.bots, s.balls, s.game, s.rules, s.scene,
                s.body, s.plan, s.script, s.command, s.fouls, s.held, s._all, self.scripted,
                self.others, self.V, self.F, self.K, self.R, self.heat, self.sight, self.tracks,
                self.brain, self.stats, ticks)  # fmt: skip

    def step(self) -> None:
        self.drive()
        self.play(sk.DECISION)
        self.sense()
        self.look()
