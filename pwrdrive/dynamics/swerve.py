"""Shared swerve actuator + traction dynamics (docs/sim2d.md §2).

THE SHARED CONTRACT, and the only implementation of it. Imports numpy only: no mujoco, no
``pwrdrive.core``, no ``pwrdrive.config``, no I/O, no RNG, no 2D-or-3D assumption.
``pwrdrive/core/drivetrain.py`` and ``pwrdrive/sim2d/world.py`` both call
``step_modules``; neither has a swerve force law of its own.

Every array carries an arbitrary leading batch shape ``B``. The 2D host calls with
``B = (W, R)`` (worlds x robots) in float32; the 3D host calls with ``B = (N,)`` in
float64. Only the numpy/torch API intersection is used, so a torch backend is an ``xp``
swap.

Two drive-force laws share the rest of the chain, selected by ``SwerveParams.drive_law``:

  ``"torque"`` — the robot's own Phoenix VelocityVoltage loop on the Kraken's torque-speed
  line, bounded by the stator limit, the calibrated supply limit and a pack with internal
  resistance. Acceleration, its droop with speed, terminal velocity, braking authority and
  stall push are OUTCOMES. This is the 3D host's default and the reference law.

  ``"tracker"`` — a finite-stiffness velocity tracker per module whose motor ceiling is the
  identified ``a0 - droop*v`` envelope. It is a SURROGATE for ``"torque"``: eleven fewer
  ``(*B, 4)`` array ops per call, which is what buys the 2D host its batch throughput.
  ``tests/test_shared_dynamics.py::test_the_tracker_surrogate_tracks_the_torque_law``
  bounds the two against each other so the surrogate cannot drift into a second model.

Both are finite-stiffness laws, never a one-step constraint projection. That is
load-bearing in three separate ways and must not be "simplified" back:
  * a wheel that is scrubbing sideways burns its friction budget on lateral force, so a
    90 deg direction change at speed COSTS speed. A projection that slaves the chassis to
    the wheel-implied twist within one dt rotates the velocity vector at constant magnitude
    and teaches a policy that direction changes are free;
  * the applied force depends on state only, never on 1/dt, so dt = 0.004 (a 3D substep)
    and dt = 0.02 (a 2D tick) give the same forces;
  * a blocked robot has v_roll = 0, so the motor cap is evaluated at zero speed and the
    push is the full stall force. An open-loop wheel-speed state instead droops on a speed
    the wheel does not have, and pushes HARDER as the stick is released.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MODULES = 4
# Canonical order FL, FR, RL, RR. This is `pwrdrive/core/drivetrain.py`'s `_r_m` order, and
# therefore the order `obs.py` indexes and `scripts/sim/replay.py` records -- az0..az3 must
# name the same physical module in both simulators. CAN ids are carried separately because
# the robot's own bus order is a different permutation.
MODULE_SIGNS: tuple[tuple[float, float], ...] = ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0))
MODULE_CAN_IDS: tuple[int, int, int, int] = (7, 13, 9, 11)

FLOAT = np.float32


def module_positions(frame: float, dtype=FLOAT) -> np.ndarray:
    """(4, 2) body-frame module positions for a square base of side ``frame``."""
    a = frame / 2.0
    return np.array([(a * sx, a * sy) for sx, sy in MODULE_SIGNS], dtype=dtype)


@dataclass(frozen=True, slots=True)
class SwerveParams:
    """Identified swerve dynamics. Every field is per-robot broadcastable: a scalar, or an
    array shaped to broadcast against the batch, so domain randomization is a shape change
    and not a code change. Built by ``params.default_params`` / ``params.randomize``.

    Broadcast convention for the 2D host: a per-world scalar is shaped ``(W, 1)``. It
    broadcasts against ``(W, R)`` directly and against ``(W, R, 4)`` after ``_e()``.
    """

    module_xy: np.ndarray  # (4, 2) body-frame module positions, canonical order
    mass: np.ndarray | float = 57.0  # kg
    moi: np.ndarray | float = 6.4  # kg m^2 about z -- RobotParams.moi's construction
    cg_height: np.ndarray | float = 0.25  # m, tip diagnostic only -- see quasi_static_normals

    wheel_radius: float = 0.0445  # 0.089 m diameter
    drive_ratio: float = 4.94
    steer_ratio: float = 25.9

    # drive_tau is BOTH the identified closed-loop time constant and the tracker stiffness:
    # k = (m/4)/drive_tau per module makes the four-module chassis response exactly
    # dv/dt = (K*u - v)/drive_tau in the unsaturated regime.
    drive_tau: np.ndarray | float = 0.078  # s     [0.055, 0.110]
    drive_gain: np.ndarray | float = 1.034  #      [0.98, 1.06]
    accel_a0: np.ndarray | float = 7.34  # m/s^2   [6.0, 9.0]
    accel_droop: np.ndarray | float = 1.36  # 1/s  [1.0, 2.0]

    steer_k: np.ndarray | float = 4.0  # 1/s [2.9, 4.3], tau = 1/k = 0.25 s
    steer_rate_cap: float = 6.11  # rad/s = 350 deg/s
    steer_deadband: float = 0.026  # rad; below this the steer loop does not move
    steer_optimize: bool = True
    # ADDITIONAL steer delay on top of command_latency_ticks, which the axis->azimuth path
    # already spends. Total identified steer transport delay is 1-2 ticks (0.02-0.04 s).
    steer_delay_ticks: np.ndarray | int = 0
    steer_quantum: float = 2.0 * np.pi / 4096.0  # encoder LSB, 0.0879 deg
    # Azimuth encoder zero error (CANcoder magnet offset): the steer loop closes on the
    # encoder, the wheel points at azimuth + this. (*B, 4) or a scalar.
    angle_offset: np.ndarray | float = 0.0

    wheel_cof: np.ndarray | float = 1.2

    max_vel: float = 3.5  # m/s PER AXIS (square envelope)
    max_omega: float = np.pi / (0.5842 / 2 * np.sqrt(2.0))  # 7.6051 rad/s = pi / L
    command_latency_ticks: np.ndarray | int = 1

    gravity: float = 9.81

    # --- drive_law = "torque": the Phoenix velocity loop on the Kraken torque-speed line.
    # Nothing here is free: every value is RobotParams'. See `params.from_robot_params`.
    drive_law: str = "tracker"
    motor_kt: float = 7.09 / 366.0  # N.m per stator amp
    motor_ke: float = 12.0 / (6000.0 / 60.0 * 2.0 * np.pi)  # V per rad/s
    motor_resistance: float = 12.0 / 366.0  # ohm
    drive_kp: float = 0.5  # V per wheel-rot/s of error
    drive_ki: float = 0.0  # V per wheel-rot of accumulated error
    drive_kv: float = 0.6  # V per wheel-rot/s of setpoint
    drive_stator_limit: float = 70.0  # A
    drive_supply_limit: float = 14.0  # A
    drive_efficiency: np.ndarray | float = 0.90
    battery_v_oc: np.ndarray | float = 11.42  # V
    battery_r_pack: np.ndarray | float = 0.050  # ohm
    battery_tau: float = 0.040  # s
    battery_v_floor: float = 6.75  # V, the roboRIO brownout trip -- NOT a clamp
    battery_v_recover: float = 7.5  # V, roboRIO output re-enable
    battery_recover_s: float = 0.10  # s above the recover voltage before outputs come back
    battery_v_ceiling: float = 14.6  # V
    # Lateral slip stiffness, N per m/s of scrub. Only its slope near zero slip is free:
    # the force it reaches is the friction circle's.
    module_lat_kp: float = 400.0

    @property
    def sum_r2(self) -> float:
        return float((self.module_xy**2).sum())

    @property
    def module_perp(self) -> np.ndarray:
        """(4, 2) z_hat x r_i — the module velocity direction produced by +1 rad/s of yaw."""
        return np.stack((-self.module_xy[:, 1], self.module_xy[:, 0]), axis=-1)

    @property
    def force_per_amp(self):
        """N of ground force per stator amp, per module (efficiency included)."""
        return self.drive_efficiency * self.motor_kt * self.drive_ratio / self.wheel_radius

    @property
    def volts_per_mps(self) -> float:
        """Back-EMF constant referred to the wheel's rolling speed."""
        return self.motor_ke * self.drive_ratio / self.wheel_radius

    @property
    def gains_per_mps(self) -> tuple[float, float, float]:
        """(kP, kI, kV) converted from Phoenix's per-wheel-rotation units to per (m/s).

        Phoenix's mechanism is the WHEEL (SensorToMechanismRatio = kDriveGearRatio), so the
        conversion is the same pi*kWheelDiameter that setSpeed uses."""
        circ = 2.0 * np.pi * self.wheel_radius
        return self.drive_kp / circ, self.drive_ki / circ, self.drive_kv / circ


@dataclass(slots=True)
class ModuleBankState:
    """Mutable actuator state. Shapes carry a leading batch shape ``B``.

    There is deliberately no wheel-speed state: the wheel's surface speed is slaved to the
    ground through the tire, and carrying it as an open-loop integrator is what let a
    blocked robot droop its own torque away (see the module docstring).
    """

    azimuth: np.ndarray  # (*B, 4) rad, wrapped to (-pi, pi]
    azimuth_cmd: np.ndarray  # (*B, Dsteer + 1, 4) steer transport-delay ring
    speed_cmd: np.ndarray  # (*B, Dsteer + 1, 4) module speed setpoint, same ring
    chassis_cmd: np.ndarray  # (*B, Dcmd + 1, 3) chassis command latency ring
    head: np.ndarray  # () int64, monotone ring write index (uniform across the batch)
    zeta: np.ndarray  # (*B, 4) V, Phoenix Slot0 kI accumulator (drive_law="torque")
    vbus: np.ndarray  # (*B,) V, pack terminal voltage (drive_law="torque")
    browned_out: np.ndarray  # (*B,) bool, roboRIO outputs disabled -- no drive, no accessory
    recover_t: np.ndarray  # (*B,) s left above battery_v_recover before outputs return
    brownout_count: np.ndarray  # (*B,) int64, brownout trips since the last reset

    @classmethod
    def zeros(
        cls,
        batch: tuple[int, ...],
        p: SwerveParams,
        *,
        d_cmd: int | None = None,
        d_steer: int | None = None,
        dtype=FLOAT,
    ) -> ModuleBankState:
        # Explicit ring lengths let the host size for the largest delay its randomizer can
        # ever draw, not merely the one drawn first.
        d_cmd = (int(np.max(p.command_latency_ticks)) if d_cmd is None else d_cmd) + 1
        d_steer = (int(np.max(p.steer_delay_ticks)) if d_steer is None else d_steer) + 1
        return cls(
            azimuth=np.zeros((*batch, MODULES), dtype),
            azimuth_cmd=np.zeros((*batch, d_steer, MODULES), dtype),
            speed_cmd=np.zeros((*batch, d_steer, MODULES), dtype),
            chassis_cmd=np.zeros((*batch, d_cmd, 3), dtype),
            head=np.zeros((), np.int64),
            zeta=np.zeros((*batch, MODULES), dtype),
            vbus=np.zeros(batch, dtype) + np.asarray(p.battery_v_oc, dtype),
            browned_out=np.zeros(batch, bool),
            recover_t=np.zeros(batch, dtype),
            brownout_count=np.zeros(batch, np.int64),
        )

    def reset_where(self, mask: np.ndarray, p: SwerveParams) -> None:
        """Zero the actuator state of the batch elements selected by ``mask`` (shape B).

        The bus is reset to open circuit, not to zero: a pack that starts at 0 V would
        brown the robot out for the first few substeps of every episode."""
        m2 = mask[..., None, None]
        self.azimuth[...] = np.where(mask[..., None], 0.0, self.azimuth)
        self.azimuth_cmd[...] = np.where(m2, 0.0, self.azimuth_cmd)
        self.speed_cmd[...] = np.where(m2, 0.0, self.speed_cmd)
        self.chassis_cmd[...] = np.where(m2, 0.0, self.chassis_cmd)
        self.zeta[...] = np.where(mask[..., None], 0.0, self.zeta)
        self.vbus[...] = np.where(mask, np.asarray(p.battery_v_oc, self.vbus.dtype), self.vbus)
        self.browned_out[...] = np.where(mask, False, self.browned_out)
        self.recover_t[...] = np.where(mask, 0.0, self.recover_t)
        self.brownout_count[...] = np.where(mask, 0, self.brownout_count)


@dataclass(slots=True)
class ModuleBankOutput:
    """Per-module ground reaction. The host turns this into motion however it likes."""

    force_body: np.ndarray  # (*B, 4, 2) N, body frame, applied at module_xy
    module_xy: np.ndarray  # (4, 2) application points (echo)
    slip: np.ndarray  # (*B, 4) bool, friction/torque limit saturated this step
    azimuth_error: np.ndarray  # (*B, 4) rad, wrap(chased setpoint - actual), |.| <= pi/2
    wheel_speed_cmd: np.ndarray  # (*B, 4) m/s commanded surface speed, signed along azimuth
    wheel_speed: np.ndarray  # (*B, 4) m/s implied surface speed (drive-encoder observable)
    # drive_law="torque" only; left at zero under "tracker", which has no bus and no
    # current. Without them a failing acceptance gate cannot say WHICH limit bound.
    stator_current: np.ndarray  # (*B, 4) A
    bus_voltage: np.ndarray  # (*B,) V, the bus THIS step's current was computed from

    @classmethod
    def zeros(cls, batch: tuple[int, ...], p: SwerveParams, dtype=FLOAT) -> ModuleBankOutput:
        return cls(
            force_body=np.zeros((*batch, MODULES, 2), dtype),
            module_xy=p.module_xy,
            slip=np.zeros((*batch, MODULES), bool),
            azimuth_error=np.zeros((*batch, MODULES), dtype),
            wheel_speed_cmd=np.zeros((*batch, MODULES), dtype),
            wheel_speed=np.zeros((*batch, MODULES), dtype),
            stator_current=np.zeros((*batch, MODULES), dtype),
            bus_voltage=np.zeros(batch, dtype),
        )


def _e(x, ndim: int):
    """Append trailing axes until a batched parameter has ``ndim`` dimensions.

    A parameter may be a scalar, batch-shaped (broadcastable against ``B``), or already
    carry the module axis. Expanding to a TARGET rank rather than by a fixed count is what
    lets a per-module array — the 3D host's per-module steer gain, angle offset and drive
    efficiency — travel through the same code as the 2D host's per-world ``(W, 1)``.
    """
    if isinstance(x, np.ndarray) and x.ndim:
        for _ in range(ndim - x.ndim):
            x = x[..., None]
    return x


def wrap_pi(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def clamp_envelope(cmd: np.ndarray, p: SwerveParams, out: np.ndarray | None = None) -> np.ndarray:
    """Per-axis square velocity clamp + omega clamp — the 3D sim's envelope verbatim."""
    out = np.empty_like(cmd) if out is None else out
    np.clip(cmd[..., :2], -p.max_vel, p.max_vel, out=out[..., :2])
    np.clip(cmd[..., 2], -p.max_omega, p.max_omega, out=out[..., 2])
    return out


def drive_stiffness(p: SwerveParams):
    """Per-module tracker stiffness k = (m/4)/drive_tau, in N per m/s of slip."""
    return (p.mass / MODULES) / p.drive_tau


def inverse_kinematics(twist: np.ndarray, module_xy: np.ndarray) -> np.ndarray:
    """(*B, 3) body twist -> (*B, 4, 2) module velocity vectors, v_i = v + omega x r_i."""
    w = twist[..., 2:3]
    vx = twist[..., 0:1] - w * module_xy[:, 1]
    vy = twist[..., 1:2] + w * module_xy[:, 0]
    return np.stack((vx, vy), axis=-1)


def forward_kinematics(
    azimuth: np.ndarray, wheel_speed: np.ndarray, module_xy: np.ndarray, sum_r2: float
) -> np.ndarray:
    """(*B, 4) module state -> (*B, 3) least-squares body twist.

    Exact pseudo-inverse for a module layout with sum(r_i) = 0 (any symmetric base), which
    is the only layout this robot has. Diagnostics and log reconstruction only — it is NOT
    on the force path.
    """
    vx = wheel_speed * np.cos(azimuth)
    vy = wheel_speed * np.sin(azimuth)
    w = (module_xy[:, 0] * vy - module_xy[:, 1] * vx).sum(-1) / sum_r2
    return np.stack((vx.mean(-1), vy.mean(-1), w), axis=-1)


def optimize_azimuth(target: np.ndarray, current: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(setpoint, drive sign). Excursion never exceeds 90 deg — angle optimization is ON,
    verified against ~57k real samples (max |wrap180(requested - current)| = 89.87 deg)."""
    err = wrap_pi(target - current)
    flip = np.abs(err) > (np.pi / 2.0)
    setpoint = np.where(flip, wrap_pi(target + np.pi), target)
    sign = np.where(flip, -np.ones((), target.dtype), np.ones((), target.dtype))
    return setpoint.astype(target.dtype, copy=False), sign.astype(target.dtype, copy=False)


def static_normals(batch: tuple[int, ...], p: SwerveParams, dtype=FLOAT) -> np.ndarray:
    """(*B, 4) evenly shared static load m*g/4 — the default seam value."""
    n = _e(p.mass, len(batch) + 1) * p.gravity / MODULES
    return np.broadcast_to(np.asarray(n, dtype), (*batch, MODULES))


def quasi_static_normals(accel_body: np.ndarray, p: SwerveParams) -> np.ndarray:
    """(*B, 2) body-frame chassis acceleration -> (*B, 4) module normal force.

    N_i = m*g/4 - m*h*(a_x*x_i + a_y*y_i) / (4 a^2), floored at 0. At m=57, h=0.25,
    a_x=7.34 that is +-89.5 N on a 139.8 N static load (64% transfer). The tip signal is
    free: min_i(N_i) -> 0 at g*a/h = 11.46 m/s^2, marginally BELOW mu*g = 11.77.

    DIAGNOSTIC ONLY by default. Feeding this into the per-module friction cap makes the
    front pair saturate at a different force from the rear pair, and the residual torque
    generated 1.94 rad/s of peak yaw and 21 deg of heading drift on a single clean strafe
    with omega_cmd identically zero — all of it produced by cg_height, which is an estimate
    and not identified. `Sim2DParams.load_transfer_grip` turns it back on for anyone who
    identifies cg_height first.
    """
    xy = p.module_xy
    a2 = float(xy[0, 0] ** 2)
    nd = accel_body.ndim
    m = _e(p.mass, nd)
    h = _e(p.cg_height, nd)
    static = m * p.gravity / MODULES
    shift = m * h * (accel_body[..., 0:1] * xy[:, 0] + accel_body[..., 1:2] * xy[:, 1])
    return np.maximum(static - shift / (4.0 * a2), 0.0).astype(accel_body.dtype, copy=False)


def _ring_read(buf: np.ndarray, head: np.ndarray, delay, length: int) -> np.ndarray:
    if not isinstance(delay, np.ndarray) or delay.ndim == 0:
        return buf[..., int(int(head) - int(delay)) % length, :]
    idx = ((int(head) - delay) % length).astype(np.intp)
    idx = np.broadcast_to(idx[..., None, None], (*idx.shape, 1, buf.shape[-1]))
    return np.take_along_axis(buf, idx, axis=-2)[..., 0, :]


def _ring_write(buf: np.ndarray, head: np.ndarray, value: np.ndarray, length: int) -> None:
    buf[..., int(head) % length, :] = value


def _zoh_gain(tau, dt: float):
    """dt-invariance factor for a first-order channel of time constant ``tau``.

    Scaling the tracker demand by tau/dt*(1 - exp(-dt/tau)) makes ``v += F/m*dt`` reproduce
    the EXACT zero-order-hold solution of dv/dt = (u - v)/tau, so the same call at the 3D
    sim's 4 ms substep and the 2D sim's 20 ms tick land on the same trajectory. It tends to
    1 as dt -> 0 and never affects the saturated path, where the caps (which carry no dt)
    are what set the force.
    """
    x = dt / tau
    return (1.0 - np.exp(-x)) / x


def _torque_law(
    state: ModuleBankState,
    v_cmd: np.ndarray,
    v_roll: np.ndarray,
    v_lat: np.ndarray,
    p: SwerveParams,
    dt: float,
    out: ModuleBankOutput,
    accessory: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """(f_long, f_lat) from the robot's own Phoenix VelocityVoltage loop.

    The loop (Slot0 kV/kP/kI, ported at SwerveConstantsTalonFX.java:111-116) sets an
    applied voltage; the Kraken's torque-speed line turns that into stator current against
    the wheel's back-EMF; the two configured current limits bound it; the pack's internal
    resistance bounds the voltage. Everything the identification measured on hardware — the
    ~78 ms rise, the launch acceleration, its droop with speed, the terminal velocity, the
    harder-than-acceleration braking — is an OUTCOME here, not a parameter.

    Feedback is ``v_roll``, the ground speed along the wheel, which on a rolling wheel IS
    the quantity Phoenix closes on (Wheels/*/currentSpeed). No wheel-speed state exists, so
    there is exactly one integration (the host's) and no fictitious steady-state slip. Its
    known cost: when a module's force is traction-clipped the real encoder runs away and
    the real loop backs off, and this one cannot see that.

    Sign symmetry is structural: the only bounds are +-drive_stator_limit and the supply
    quadratic, both of which act on |I|, and I follows the sign of the error. A module
    reversed by optimizeVector gets exactly the same authority as one that is not.

    The supply-current branch is MOTORING-ONLY by construction (it triggers on
    I*V_applied > 0 above the cap). Phoenix's supply limit caps battery DRAW, not regen, so
    braking is stator-limited at every speed while motoring droops — the asymmetry is what
    the log shows (chassis braking median 10.3 m/s^2 vs 5.4 accelerating at the same speeds).

    ``accessory`` (*B,) is every non-drivetrain amp — `pwrdrive.dynamics.power` — and it
    joins the drivetrain's supply current in the same pack. It is a first-class term, not a
    correction: it is what lets the bus reach the brownout trip at all, and the real robot
    reaches it 39 times in one 161 s log while this drivetrain alone bottoms out at 8.68 V.
    """
    nd = v_roll.ndim
    kp_w, ki_w, kv_w = p.gains_per_mps
    r_m = p.motor_resistance
    inv_r = 1.0 / r_m
    i_lim = p.drive_stator_limit
    vb = state.vbus[..., None]
    bemf = p.volts_per_mps * v_roll

    e = v_cmd - v_roll
    v_raw = kv_w * v_cmd + kp_w * e + state.zeta
    v_ctl = np.clip(v_raw, -vb, vb)
    i_stat = np.clip((v_ctl - bemf) * inv_r, -i_lim, i_lim)
    v_app = bemf + i_stat * r_m
    p_lim = p.drive_supply_limit * vb
    over = i_stat * v_app > p_lim
    if over.any():
        sg = np.sign(i_stat)
        b = bemf * sg
        root = sg * (-b + np.sqrt(b * b + 4.0 * r_m * p_lim)) * (0.5 * inv_r)
        i_stat = np.where(over, np.clip(root, -i_lim, i_lim), i_stat)
        v_app = bemf + i_stat * r_m

    # A browned-out roboRIO has no outputs: the Talons go neutral and every mechanism stops
    # drawing. Neutral is COAST, not brake — the alternative would inject a 70 A dynamic
    # brake the robot code never asked for, and the whole point of the trip is that a policy
    # loses authority, not that it gains a stop. Zero load is also what lets the pack come
    # back; a brownout that kept its own draw would be a latch and not a transient.
    live = ~state.browned_out
    if not live.all():
        i_stat = np.where(live[..., None], i_stat, 0.0)
        accessory = np.where(live, accessory, 0.0)
        state.zeta[...] = np.where(live[..., None], state.zeta, 0.0)

    if ki_w:
        # Anti-windup by conditional integration: the accumulator is frozen whenever the
        # loop output is already on a rail AND the error would push it further in. It must
        # NOT be a back-calculation clamp of zeta into [-vb - base, vb - base]: when the
        # feedforward alone exceeds the rail (every full-throttle launch, where
        # kV*v_cmd + kP*e reaches 13.8 V against an 11.5 V bus) both ends of that interval
        # sit on the same side of zero, so the clamp DRIVES the accumulator to cancel the
        # feedforward and the module then coasts in at a few amps.
        hold = (np.abs(v_raw) > vb) & (e * v_raw > 0.0)
        state.zeta += np.where(hold, 0.0, ki_w * e * dt)
        np.clip(state.zeta, -vb, vb, out=state.zeta)

    # Pack terminal voltage, relaxed toward V_oc - R_pack*draw with time constant
    # battery_tau. Signed: regen pushes the bus back up, which is measured.
    #
    # The relaxation is not decoration, and an instantaneous update here is unstable.
    # Whenever the velocity loop is railed at the bus and the supply limit is NOT binding —
    # every full-command run above ~3.5 m/s — the stator current is (V_bus - bemf)/R_m, so
    # a substep's bus error is fed back with gain -4*R_pack/motor_resistance = -6.1 at the
    # shipped constants. Explicit iteration on a gain of -6.1 diverges into a two-substep
    # limit cycle, and it did: the bus alternated 8.62 <-> 14.60 V and the stator current
    # +20.6 <-> -19.9 A at 250 Hz, capping the sim's top speed at an artifact. Damping by
    # alpha = dt/tau is stable for alpha < 2/(1 + 4*R_pack/R_m), i.e. R_pack < 0.164 ohm at
    # the shipped tau, which is the margin any randomization of R_pack has to respect.
    alpha = min(1.0, dt / max(p.battery_tau, dt))
    draw = (i_stat * v_app).sum(-1) / np.maximum(state.vbus, 1e-6) + accessory
    # 0.0, not battery_v_floor. Clamping at the brownout voltage is what USED to stand in
    # for a brownout, and it is a fiction in the one direction that matters: it let a robot
    # asking for more than the pack can give keep every amp it asked for. The trip below is
    # what bounds the sag now, and it bounds it by removing the load, which is the physics.
    target = np.clip(
        _e(p.battery_v_oc, nd - 1) - _e(p.battery_r_pack, nd - 1) * draw,
        0.0,
        p.battery_v_ceiling,
    )
    # Report the bus this step's current was computed FROM, not the relaxed value the next
    # one will see: a debug accessor whose voltage does not reproduce its own current
    # cannot diagnose a failing gate.
    out.bus_voltage[...] = state.vbus
    state.vbus += alpha * (target - state.vbus)
    _step_brownout(state, p, dt)
    out.stator_current[...] = i_stat
    return _e(p.force_per_amp, nd) * i_stat, -p.module_lat_kp * v_lat


def _step_brownout(state: ModuleBankState, p: SwerveParams, dt: float) -> None:
    """Latch the roboRIO brownout on this substep's bus, and un-latch it on recovery.

    Schmitt, not a threshold: the trip is battery_v_floor and the release is
    battery_v_recover, because the instant outputs are cut the load vanishes and the pack
    springs straight back through the trip voltage. A single threshold would chatter at the
    substep rate and a policy would learn to ride it.

    battery_recover_s is a shipped constant and not a measurement. Nothing in either log
    times the return of output authority — BrownedOut is sampled at 20 ms and the DS enable
    cycle behind it is not logged at all — and 0.10 s is Phoenix's own enable-frame timeout,
    which is the slowest link in that chain.
    """
    tripped = (~state.browned_out) & (state.vbus < p.battery_v_floor)
    state.brownout_count += tripped
    state.browned_out |= tripped
    above = state.vbus >= p.battery_v_recover
    state.recover_t[...] = np.where(above, state.recover_t + dt, 0.0)
    state.browned_out &= ~(above & (state.recover_t >= p.battery_recover_s))


def _tracker_law(
    v_cmd: np.ndarray,
    v_g: np.ndarray,
    ca: np.ndarray,
    sa: np.ndarray,
    v_roll: np.ndarray,
    p: SwerveParams,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(f_long, f_lat, motor_cap) from the identified surrogate.

    Slip velocity is the commanded wheel surface velocity minus the ground velocity the
    chassis is actually carrying the module through, times a per-module stiffness
    k = (m/4)/drive_tau that makes the four-module chassis response exactly
    dv/dt = (K*u - v)/drive_tau in the unsaturated regime. ``drive_gain`` is that K, and it
    belongs HERE and not on the setpoint: it is a property of the identified closed loop,
    which under the torque law is an outcome of kV/kP and the bus instead. Scaling the
    published setpoint by it made the 3D host overshoot its own command envelope by 4%.

    dt-invariance: the slip is split into the chassis-inertia channels it drives — a
    common-mode translation, a yaw mode, and a residual that produces no net wrench (pure
    scrub) — and the two that a host integrator will turn into acceleration are
    ZOH-corrected. The motor ceiling droops on the module's ACTUAL ground speed, so it is
    the identified a_max(v) in free acceleration and full stall force when blocked.
    """
    nd = v_roll.ndim
    xy = p.module_xy
    dtype = v_roll.dtype
    u = _e(p.drive_gain, nd) * v_cmd
    d_slip = np.stack((u * ca, u * sa), axis=-1) - v_g
    k = np.asarray(drive_stiffness(p), dtype)
    e_t = d_slip.mean(-2, keepdims=True)
    e_w = (xy[:, 0] * d_slip[..., 1] - xy[:, 1] * d_slip[..., 0]).sum(-1) / p.sum_r2
    yaw_mode = e_w[..., None, None] * p.module_perp
    g_t = np.asarray(_zoh_gain(np.asarray(p.drive_tau, np.float64), dt) - 1.0, dtype)
    g_w = np.asarray(
        _zoh_gain(np.asarray(p.moi, np.float64) / (np.asarray(k, np.float64) * p.sum_r2), dt) - 1.0,
        dtype,
    )
    demand = d_slip + _e(g_t, nd + 1) * e_t + _e(g_w, nd + 1) * yaw_mode
    f = _e(k, nd + 1) * demand
    f_long = f[..., 0] * ca + f[..., 1] * sa
    f_lat = -f[..., 0] * sa + f[..., 1] * ca
    quarter_mass = _e(p.mass, nd) / MODULES
    sf = np.sign(f_long)
    motor_cap = quarter_mass * np.maximum(
        _e(p.accel_a0, nd) - _e(p.accel_droop, nd) * sf * v_roll, 0.0
    )
    return f_long, f_lat, motor_cap


def step_modules(
    state: ModuleBankState,
    *,
    vel_body: np.ndarray,
    yaw: np.ndarray | None = None,
    cmd_field: np.ndarray,
    normal_force: np.ndarray,
    p: SwerveParams,
    dt: float,
    new_tick: bool,
    hold: np.ndarray | None = None,
    yaw_cs: np.ndarray | None = None,
    accessory_current: np.ndarray | float = 0.0,
    out: ModuleBankOutput | None = None,
) -> ModuleBankOutput:
    """Advance the four swerve modules by ``dt`` and return their ground-reaction forces.

    Mutates ``state`` (and ``out`` if given) and touches nothing else.

    ``normal_force`` (*B, 4) is the host's, and is the entire 2D/3D fidelity seam: the 3D
    host fills it from measured MuJoCo contact normals (so weight transfer, airborne state
    and the uprightness taper fall out of real contact), the 2D host from
    ``static_normals``. ``new_tick`` exists because the 3D host calls this five times per
    50 Hz control tick but the transport delays are defined in ticks. ``hold`` (*B,) marks
    robots whose control loop overran this tick: their Talons still hold the setpoint
    pushed last tick, so the setpoint recompute is suppressed for them alone.

    ``accessory_current`` (*B,) amps is every load on the pack that is not a drive module —
    `pwrdrive.dynamics.power` builds it. ``drive_law="tracker"`` ignores it; it has no
    electrical model at all.

    The field->body rotation arrives as either ``yaw`` (*B,) radians or ``yaw_cs`` (*B, 2)
    already resolved to (cos, sin) — the 3D host reads the latter off MuJoCo's body frame.
    Passing the pair is not an optimization: a round trip through ``arctan2`` and back
    perturbs the rotation in the last bits, and since the friction circle is chaotic under
    saturation that grew to 0.18 m/s of difference between two runs of the replay harness's
    window placement that are EXACTLY equal by the square envelope's symmetry group.
    """
    if yaw is None and yaw_cs is None:
        raise ValueError("step_modules needs the field->body rotation: pass yaw or yaw_cs")
    out = (
        ModuleBankOutput.zeros(np.shape(vel_body)[:-1], p, state.azimuth.dtype)
        if out is None
        else out
    )
    xy = p.module_xy
    nd = state.azimuth.ndim
    l_cmd = state.chassis_cmd.shape[-2]
    l_steer = state.azimuth_cmd.shape[-2]

    # 1-5) once per control tick, exactly as SwerveDrive.drive0 runs once per 20 ms: the
    # command latency ring, field -> body, inverse kinematics, azimuth optimization, and
    # the (angle, speed) setpoint pair into the steer transport-delay ring. Holding the
    # PAIR across substeps is what preserves the intra-tick staleness of the field->body
    # rotation, and it is why five 4 ms calls land where one 20 ms call lands.
    if new_tick:
        held = hold is not None and bool(hold.any())
        if held:
            prev_phi = state.azimuth_cmd[..., int(state.head) % l_steer, :].copy()
            prev_spd = state.speed_cmd[..., int(state.head) % l_steer, :].copy()
        state.head += 1
        slot = state.chassis_cmd[..., int(state.head) % l_cmd, :]
        clamp_envelope(cmd_field, p, out=slot)
        cmd = _ring_read(state.chassis_cmd, state.head, p.command_latency_ticks, l_cmd)
        cy, sy = (np.cos(yaw), np.sin(yaw)) if yaw_cs is None else (yaw_cs[..., 0], yaw_cs[..., 1])
        twist = np.stack(
            (
                cy * cmd[..., 0] + sy * cmd[..., 1],
                -sy * cmd[..., 0] + cy * cmd[..., 1],
                cmd[..., 2],
            ),
            axis=-1,
        )
        mv = inverse_kinematics(twist, xy)
        speed = np.hypot(mv[..., 0], mv[..., 1])
        # atan2(0, 0) = 0, not "hold the current azimuth": an all-zero wheel vector is
        # commanded to the fore-aft axis on hardware too (Vec2.java:33), and every one of
        # the 81 zero-speed ticks per module on 2026-08-08_16-55-54 logs requestedAngle at
        # exactly 0 or +-180 deg.
        target = np.arctan2(mv[..., 1], mv[..., 0])
        if p.steer_optimize:
            # WheelMover.optimizeVector, against the SIMULATED azimuth (the real one
            # compares against the measured angle, which lags, so a flip can land mid-slew
            # and reverse the drive sign partway through a turn).
            setpoint, drive_sign = optimize_azimuth(target, state.azimuth)
        else:
            setpoint, drive_sign = target, np.ones((), target.dtype)
        speed = drive_sign * speed
        if held:
            m = hold[..., None]
            setpoint = np.where(m, prev_phi, setpoint)
            speed = np.where(m, prev_spd, speed)
        _ring_write(state.azimuth_cmd, state.head, setpoint, l_steer)
        _ring_write(state.speed_cmd, state.head, speed, l_steer)
    steer_cmd = _ring_read(state.azimuth_cmd, state.head, p.steer_delay_ticks, l_steer)
    v_cmd = _ring_read(state.speed_cmd, state.head, p.steer_delay_ticks, l_steer)

    # The reported error is against the setpoint the module is actually chasing, measured
    # BEFORE this step's integration — that is the pairing the 89.87 deg real-log bound was
    # measured on, and it is what a reward or observation should read.
    err = wrap_pi(steer_cmd - state.azimuth)

    # 6) Steer integration, exact ZOH of theta_dot = K * wrap(err). The exponential form
    # makes dt=0.02 and dt=0.004 agree to machine precision on the unsaturated path.
    d = err * (1.0 - np.exp(-_e(p.steer_k, nd) * dt))
    rate = p.steer_rate_cap * dt
    np.clip(d, -rate, rate, out=d)
    if p.steer_deadband:
        d *= np.abs(err) >= p.steer_deadband
    state.azimuth[...] = wrap_pi(state.azimuth + d)

    # 7) The commanded surface speed is NOT cosine-scaled: force is applied along the
    # ACTUAL azimuth, so its projection on the intended direction is cos(err) by geometry.
    # The steer loop closes on the ENCODER; the wheel points at azimuth + the encoder's own
    # zero error, which is what a mis-set CANcoder magnet offset does.
    off = p.angle_offset
    theta = state.azimuth if isinstance(off, float) and off == 0.0 else state.azimuth + _e(off, nd)
    ca = np.cos(theta)
    sa = np.sin(theta)

    v_g = inverse_kinematics(vel_body, xy)
    v_roll = v_g[..., 0] * ca + v_g[..., 1] * sa
    v_lat = v_g[..., 1] * ca - v_g[..., 0] * sa

    if p.drive_law == "torque":
        f_long, f_lat = _torque_law(state, v_cmd, v_roll, v_lat, p, dt, out, accessory_current)
        motor_cap = None
    else:
        f_long, f_lat, motor_cap = _tracker_law(v_cmd, v_g, ca, sa, v_roll, p, dt)

    # 8) One contact patch transmits ONE ground force, and its magnitude is bounded however
    # that force splits between rolling and sliding. Longitudinal first, lateral gets the
    # remainder: the drive motor asks for a specific torque and the side force is the
    # passive reaction to it, so a scrubbing wheel must lose its side force before it loses
    # its drive. Proportional scaling instead would cut the drive of every saturated module
    # — the "full-throttle launch wanders" failure. Lateral is bounded by grip alone, and
    # that asymmetry is what makes crossed-wheel defense real.
    grip_cap = _e(p.wheel_cof, nd) * normal_force
    long_cap = grip_cap if motor_cap is None else np.minimum(motor_cap, grip_cap)
    f_long_c = np.clip(f_long, -long_cap, long_cap)
    lat_cap = np.sqrt(np.maximum(grip_cap**2 - f_long_c**2, 0.0))
    f_lat_c = np.clip(f_lat, -lat_cap, lat_cap)

    # `np.clip` returns its input unchanged when it is inside the bounds, so inequality is
    # an exact statement that the tire saturated — and a third of the array ops of a
    # magnitude comparison against a tolerance.
    out.slip[...] = (f_long_c != f_long) | (f_lat_c != f_lat)
    out.force_body[..., 0] = f_long_c * ca - f_lat_c * sa
    out.force_body[..., 1] = f_long_c * sa + f_lat_c * ca
    out.azimuth_error[...] = err
    out.wheel_speed_cmd[...] = v_cmd
    # What the drive encoder would read. Under the torque law the loop closes on the ground
    # speed itself, so there is no modelled slip to add; under the tracker the delivered
    # force implies one, and it is zero exactly when the tire is not saturated.
    out.wheel_speed[...] = (
        v_roll if motor_cap is None else v_roll + f_long_c / _e(drive_stiffness(p), nd)
    )
    out.module_xy = xy
    return out


def held_setpoint(state: ModuleBankState, p: SwerveParams) -> tuple[np.ndarray, np.ndarray]:
    """The (azimuth, speed) setpoint pair the modules are chasing right now — i.e. after
    the steer transport delay. Diagnostics and telemetry; the force path reads it itself."""
    length = state.azimuth_cmd.shape[-2]
    return (
        _ring_read(state.azimuth_cmd, state.head, p.steer_delay_ticks, length),
        _ring_read(state.speed_cmd, state.head, p.steer_delay_ticks, length),
    )


def body_wrench(out: ModuleBankOutput) -> tuple[np.ndarray, np.ndarray]:
    """(*B, 2) net body force and (*B,) net yaw torque from the per-module forces."""
    f = out.force_body.sum(-2)
    xy = out.module_xy
    tau = (xy[:, 0] * out.force_body[..., 1] - xy[:, 1] * out.force_body[..., 0]).sum(-1)
    return f, tau


def quantize_azimuth(azimuth: np.ndarray, p: SwerveParams) -> np.ndarray:
    """Observation-only encoder quantization (0.0879 deg). Never feed this back into the
    physics — the 4.39 deg/s differencing noise at 50 Hz is an observation artifact."""
    return np.round(azimuth / p.steer_quantum) * p.steer_quantum

__all__ = [
    "FLOAT",
    "MODULES",
    "MODULE_CAN_IDS",
    "MODULE_SIGNS",
    "ModuleBankOutput",
    "ModuleBankState",
    "SwerveParams",
    "body_wrench",
    "clamp_envelope",
    "drive_stiffness",
    "forward_kinematics",
    "held_setpoint",
    "inverse_kinematics",
    "module_positions",
    "optimize_azimuth",
    "quantize_azimuth",
    "quasi_static_normals",
    "static_normals",
    "step_modules",
    "wrap_pi",
]
