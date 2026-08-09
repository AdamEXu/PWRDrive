"""`Sim2D` — W worlds x R robots of planar swerve, stepped as one batch.

Vectorization is the core API, not a wrapper: every array is (W, R, ...) float32 and the
per-robot Python loop that the 3D sim needs does not exist here. `SingleSim2D` is a thin
convenience shim on top for interactive use.

Physics above the seam is `pwrdrive.dynamics.step_modules`, which `pwrdrive/core/` also
calls. This file owns only the host's share: the normal-force estimate, semi-implicit
integration, and contact. It runs the core's `drive_law="tracker"` — the identified
surrogate — which is the one remaining difference between the two simulators and is
bounded against the reference law by tests/test_shared_dynamics.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pwrdrive.dynamics import WristParams

from . import dynamics as dyn
from .collide import ContactSolver
from .field2d import Field2D, load_field2d
from .mechanism2d import WRIST_DR_ORDER, IntakeBank, IntakeState
from .params import DR_ORDER, DomainRandomizer, Sim2DParams, default_params, wrist_params

_INTAKE_STREAMS = len(WRIST_DR_ORDER)
_DEFAULT_DR = DomainRandomizer()


@dataclass(slots=True)
class State2D:
    pos: np.ndarray  # (W, R, 2) world
    yaw: np.ndarray  # (W, R) rad
    vel: np.ndarray  # (W, R, 2) world
    omega: np.ndarray  # (W, R) rad/s
    modules: dyn.ModuleBankState
    intake: IntakeState
    accel_body: np.ndarray  # (W, R, 2) previous step's body accel
    accel_lp: np.ndarray  # (W, R, 2) lagged body accel driving the tip diagnostic
    contact: np.ndarray  # (W, R) bool, touched something last step
    intake_damage: np.ndarray  # (W, R) bool, wrist unstowed inside a trench span

    def copy(self) -> State2D:
        return State2D(
            pos=self.pos.copy(),
            yaw=self.yaw.copy(),
            vel=self.vel.copy(),
            omega=self.omega.copy(),
            modules=dyn.ModuleBankState(
                azimuth=self.modules.azimuth.copy(),
                azimuth_cmd=self.modules.azimuth_cmd.copy(),
                speed_cmd=self.modules.speed_cmd.copy(),
                chassis_cmd=self.modules.chassis_cmd.copy(),
                head=self.modules.head.copy(),
            ),
            intake=self.intake.copy(),
            accel_body=self.accel_body.copy(),
            accel_lp=self.accel_lp.copy(),
            contact=self.contact.copy(),
            intake_damage=self.intake_damage.copy(),
        )


class Sim2D:
    """Batched planar simulator.

    Determinism: one `SeedSequence` per instance, spawned into one child stream per
    randomized parameter. Because each parameter owns its own stream and is always drawn
    as a full (W, 1) batch, world 0's parameters do not depend on W — `W=1` and `W=1000`
    produce bit-identical world-0 trajectories.
    """

    def __init__(
        self,
        worlds: int = 1,
        robots: int = 1,
        *,
        seed: int = 0,
        params: dyn.SwerveParams | None = None,
        sim_params: Sim2DParams | None = None,
        intake_params: WristParams | None = None,
        randomizer: DomainRandomizer | None = _DEFAULT_DR,
        field: Field2D | None = None,
        start_poses: np.ndarray | None = None,
    ):
        self.w = int(worlds)
        self.r = int(robots)
        self.base_params = params or default_params()
        self.sp = sim_params or Sim2DParams()
        self.ip = intake_params or wrist_params()
        self.dr = randomizer
        self.field = field or load_field2d()
        self.dt = float(self.sp.dt)
        self.seed = int(seed)

        self.p = self.base_params
        self._start = (
            self._default_start_poses()
            if start_poses is None
            else np.asarray(start_poses, dyn.FLOAT)
        )

        d_cmd = int(np.max(self.base_params.command_latency_ticks))
        d_steer = max(self.dr.steer_delay_ticks) if self.dr else int(
            np.max(self.base_params.steer_delay_ticks)
        )
        batch = (self.w, self.r)
        self.state = State2D(
            pos=np.zeros((*batch, 2), dyn.FLOAT),
            yaw=np.zeros(batch, dyn.FLOAT),
            vel=np.zeros((*batch, 2), dyn.FLOAT),
            omega=np.zeros(batch, dyn.FLOAT),
            modules=dyn.ModuleBankState.zeros(
                batch, self.base_params, d_cmd=d_cmd, d_steer=d_steer
            ),
            intake=IntakeState.zeros(self.w, self.r, self.ip),
            accel_body=np.zeros((*batch, 2), dyn.FLOAT),
            accel_lp=np.zeros((*batch, 2), dyn.FLOAT),
            contact=np.zeros(batch, bool),
            intake_damage=np.zeros(batch, bool),
        )
        self.out = dyn.ModuleBankOutput.zeros(batch, self.base_params)
        self.intake_bank = IntakeBank(self.w, self.r, self.ip)
        self.solver = ContactSolver(self.w, self.r, self.field, self.sp, gates=self.sp.trench_gates)

        self._inv_m = np.zeros(batch, dyn.FLOAT)
        self._inv_i = np.zeros(batch, dyn.FLOAT)
        self._accel_alpha = dyn.FLOAT(1.0 - np.exp(-self.dt / self.sp.load_transfer_tau))
        self.drawn: dict[str, np.ndarray] = {}
        self.reset(seed)

    # ------------------------------------------------------------------ setup

    def _default_start_poses(self) -> np.ndarray:
        """Spread the robots across the centre line, which is the only span of the field
        with no static geometry in it."""
        f = self.field
        poses = np.zeros((self.r, 3), dyn.FLOAT)
        span = f.width - 2.0
        for i in range(self.r):
            frac = 0.5 if self.r == 1 else i / (self.r - 1)
            poses[i] = (f.length / 2.0, 1.0 + span * frac, 0.0)
        return poses

    def _streams(self, seed: int) -> list[np.random.Generator]:
        ss = np.random.SeedSequence(seed)
        return [np.random.default_rng(c) for c in ss.spawn(len(DR_ORDER) + _INTAKE_STREAMS)]

    def reset(self, seed: int | None = None) -> State2D:
        if seed is not None:
            self.seed = int(seed)
        streams = self._streams(self.seed)
        if self.dr is not None:
            self.p, self.drawn = self.dr.apply(self.base_params, self.w, streams[: len(DR_ORDER)])
            self.intake_bank.randomize(streams[len(DR_ORDER):])
        else:
            self.p, self.drawn = self.base_params, {}
        shape = (self.w, self.r)
        self._inv_m[...] = 1.0 / np.broadcast_to(np.asarray(self.p.mass, dyn.FLOAT), shape)
        self._inv_i[...] = 1.0 / np.broadcast_to(np.asarray(self.p.moi, dyn.FLOAT), shape)
        self.reset_worlds(np.ones(self.w, bool))
        return self.state

    def reset_worlds(self, mask: np.ndarray) -> None:
        """In-place reset of the selected worlds. Never reallocates and never masks the
        batch out — a ragged batch destroys the vectorization."""
        m = np.asarray(mask, bool).reshape(self.w, 1)
        s = self.state
        s.pos[...] = np.where(m[..., None], self._start[None, :, :2], s.pos)
        s.yaw[...] = np.where(m, self._start[None, :, 2], s.yaw)
        s.vel[...] = np.where(m[..., None], 0.0, s.vel)
        s.omega[...] = np.where(m, 0.0, s.omega)
        s.accel_body[...] = np.where(m[..., None], 0.0, s.accel_body)
        s.accel_lp[...] = np.where(m[..., None], 0.0, s.accel_lp)
        s.contact[...] = np.where(m, False, s.contact)
        s.intake_damage[...] = np.where(m, False, s.intake_damage)
        full = np.broadcast_to(m, (self.w, self.r))
        s.modules.reset_where(full, self.p)
        self.intake_bank.reset_where(s.intake, full)

    # ------------------------------------------------------------------ step

    def step(self, chassis_cmd: np.ndarray, intake_cmd: np.ndarray | None = None) -> State2D:
        """One 50 Hz control tick for every world.

        `chassis_cmd` is (W, R, 3) FIELD-relative (vx, vy, omega). `omega` is a physical
        CCW rad/s, exactly as in the 3D sim — the robot-code `omega / 0.41309` quirk stays
        out of the simulator so the action space matches.
        """
        s = self.state
        dt = self.dt
        p = self.p
        if intake_cmd is not None:
            s.intake.command[...] = intake_cmd
        self.intake_bank.step(s.intake, dt)

        cy = np.cos(s.yaw)
        sy = np.sin(s.yaw)
        vel_body = np.stack(
            (
                cy * s.vel[..., 0] + sy * s.vel[..., 1],
                -sy * s.vel[..., 0] + cy * s.vel[..., 1],
                s.omega,
            ),
            axis=-1,
        )
        normals = (
            dyn.quasi_static_normals(s.accel_lp, p)
            if self.sp.load_transfer_grip
            else dyn.static_normals((self.w, self.r), p)
        )
        dyn.step_modules(
            s.modules,
            yaw=s.yaw,
            vel_body=vel_body,
            cmd_field=np.asarray(chassis_cmd, dyn.FLOAT),
            normal_force=normals,
            p=p,
            dt=dt,
            new_tick=True,
            out=self.out,
        )
        f_body, tau = dyn.body_wrench(self.out)
        a_body = f_body * self._inv_m[..., None]
        s.accel_body[...] = a_body
        # Load transfer is not instantaneous: a one-pole lag on the accel that drives the
        # normal estimate breaks the explicit feedback loop (accel -> normals -> accel),
        # which otherwise chatters once a module's normal floors at zero. With
        # load_transfer_grip off this feeds only `tip_margin`.
        s.accel_lp += (a_body - s.accel_lp) * self._accel_alpha
        a_world = np.stack(
            (cy * a_body[..., 0] - sy * a_body[..., 1], sy * a_body[..., 0] + cy * a_body[..., 1]),
            axis=-1,
        )
        s.vel += a_world * dt
        s.omega += tau * self._inv_i * dt
        s.pos += s.vel * dt
        s.yaw[...] = dyn.wrap_pi(s.yaw + s.omega * dt)

        if self.sp.collisions:
            # What clears the 0.5652 m ceiling is u <= u_safe = 0.175 rot, NOT "stowed":
            # the CAD sweep puts the wrist AABB top at 0.594 m at TOP (fouls by 29 mm) and
            # 0.240 m at BOTTOM (clears by 325 mm), and the worst pose of all is a HALTED
            # raise at u = 0.282 (fouls by 49 mm). Clearance is not monotonic in u and a
            # retracted intake is the pose that strikes.
            may_pass = self.intake_bank.trench_safe(s.intake)
            s.contact[...], inside_gate = self.solver.solve(
                s.pos, s.yaw, s.vel, s.omega, self._inv_m, self._inv_i, may_pass
            )
            # A robot that raises past u_safe inside a trench span does not get ejected by
            # the ceiling; it destroys its own intake. The gate stays transparent and this
            # is the consequence the reward is supposed to pay for.
            s.intake_damage |= inside_gate & ~may_pass
        return s

    # ------------------------------------------------------------- diagnostics

    def tip_margin(self) -> np.ndarray:  # noqa: D402
        """(W, R) in [0, 1]: 1 = evenly loaded, 0 = a module has unloaded completely.

        2D cannot tip, so it over-rewards ramming and braking-in-turn unless a reward term
        pays for this. The static tip limit g*a/h = 11.46 m/s^2 sits marginally BELOW the
        traction limit mu*g = 11.77, so a fully-gripping robot is already at the boundary.
        """
        n = dyn.quasi_static_normals(self.state.accel_lp, self.p)
        return n.min(-1) / np.maximum(n.mean(-1), 1e-6)

    def chassis_speed(self) -> np.ndarray:
        return np.hypot(self.state.vel[..., 0], self.state.vel[..., 1])


class SingleSim2D:
    """One world, one robot. Convenience only — `Sim2D` is the real interface."""

    def __init__(self, **kwargs):
        kwargs.setdefault("randomizer", None)
        self.sim = Sim2D(worlds=1, robots=1, **kwargs)

    def reset(self, seed: int | None = None):
        self.sim.reset(seed)
        return self

    def step(self, vx: float, vy: float, omega: float, intake: int | None = None):
        cmd = np.array([[[vx, vy, omega]]], dyn.FLOAT)
        ic = None if intake is None else np.full((1, 1), intake, np.int8)
        self.sim.step(cmd, ic)
        return self

    @property
    def pose(self) -> tuple[float, float, float]:
        s = self.sim.state
        return (float(s.pos[0, 0, 0]), float(s.pos[0, 0, 1]), float(s.yaw[0, 0]))

    @property
    def speed(self) -> float:
        return float(self.sim.chassis_speed()[0, 0])
