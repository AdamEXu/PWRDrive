"""Swerve motion model (DESIGN §3.5).

Field-relative chassis command (vx, vy, omega) -> command envelope (per-axis velocity
limit -- a field-aligned SQUARE with a max_vel*sqrt(2) diagonal, not a disc -- plus a
yaw-RATE limit; see RobotParams.max_vel/max_omega + anti-windup clamp of the slew TARGET's
lead over the measured velocity + asymmetric accel/decel slew + latency queue) ->
per-module forces applied via xfrc_applied AT EACH MODULE'S CONTACT PATCH -> traction cap:
force magnitude clamped to mu*N (N from current NON-fuel, non-wall contact normal forces,
floored at m*g*cos(tilt) only while near-level, ceilinged at traction_normal_ceiling*m*g),
split across the four modules by measured wheel-ground support, plus a Coulomb brake for
whatever load the frame is carrying instead of the wheels. Command execution and wheel
authority taper with uprightness — a tipping robot stops driving and a tipped one brakes on
a frame-drag surrogate (see
_normal_force/_sample_wheel_support/_add_belly_drag/_apply_module).

Applying at the patch rather than at the CoM is what gives the robot rotational dynamics at
all: braking pitches, cornering rolls, and the moment is resisted by four wheel colliders at
the module track (model.BUMPER_CLEARANCE), whose measured normals ARE the load transfer.
The holonomic "chassis" path below keeps the old CoM application — it is an A/B reference
for the force law, not a physics model.

Two motion models (RobotParams.drive_model):

  "module" (default) — four real module azimuth states driven by a real motor. THIS FILE
  CONTAINS NONE OF THAT MODEL. It is an adapter over ``pwrdrive.dynamics.step_modules``,
  the one implementation of swerve actuator + traction dynamics, which the batched planar
  simulator in ``pwrdrive/sim2d/`` also calls. What this file owns is everything that is
  genuinely 3D: reading the measured contact normals, the uprightness taper, the tipped
  frame-drag surrogate, the command-latency queue and the loop-overrun model, and applying
  the returned per-module forces to MuJoCo. The entire fidelity seam is the
  ``normal_force`` argument — supply it from real contacts and weight transfer, airborne
  state and the taper all fall out of contact rather than being modelled twice.

  "chassis" — the original holonomic tracker (one planar force + one yaw torque, applied
  instantly in the commanded direction) behind the measured accel/decel envelope. Kept as
  the A/B reference behind ``scripts/sim/replay.py --drive-model``; it accelerates sideways
  with no steer cost, which a transfer policy will exploit.

Pure: mujoco + numpy + config + the shared dynamics core.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import replace

import mujoco
import numpy as np

from pwrdrive.config.models import Config, RobotParams
from pwrdrive.core.model import VISUAL_GROUP, belly_drag_at_contact, frame_drag_mu
from pwrdrive.core.randomize import DomainSample, nominal
from pwrdrive.dynamics import (
    ModuleBankOutput,
    ModuleBankState,
    from_robot_params,
    held_setpoint,
    step_modules,
)


def _windup_clamp_target(tgt_xy: np.ndarray, meas_xy: np.ndarray, band: float) -> np.ndarray:
    """Anti-windup clamp on the slew TARGET, along the target's own push direction
    (drive-feel fix, cold-start review).

    A robot stalled against a wall/robot cannot wind up a phantom commanded velocity ahead
    of what it is actually achieving. The clamp limits how far the target LEADS the measured
    velocity *in the direction the target is pushing* to ``band``: project the lead
    ``tgt - measured`` onto the target's own unit direction and pull only that leading
    component in. This catches windup in ANY direction (e.g. the blocked +x push of a robot
    sliding sideways down a wall — that component is perpendicular to the measured slide yet
    still phantom), while leaving the target's magnitude free below measured.

    Crucially it clamps the TARGET, not the integrated command, so the correction is then
    rate-limited by the decel slew: a release (target 0 — no push direction) passes through
    untouched and the command ramps to a stop on the max_decel envelope, letting the velocity
    tracker actively brake instead of teleporting the command onto measured±band (the old
    symmetric ball-clamp snapped the command in one substep → a one-tick applied-force cliff).
    The band exceeds the tracker's force-saturation error, so a HELD stall shove still
    saturates the mu*N cap (defense intact).
    """
    tgt_mag = float(np.hypot(tgt_xy[0], tgt_xy[1]))
    if tgt_mag < 1e-6:
        return tgt_xy  # no push direction (release): nothing to clamp — let it ramp to 0.
    uhat = tgt_xy / tgt_mag
    # Lead of the target over the measured velocity along the push direction.
    lead = float((tgt_xy[0] - meas_xy[0]) * uhat[0] + (tgt_xy[1] - meas_xy[1]) * uhat[1])
    if lead > band:
        return tgt_xy - (lead - band) * uhat
    return tgt_xy


def _windup_clamp_scalar(tgt: float, meas: float, band: float) -> float:
    """Anti-windup clamp for the yaw-rate target (angular analog of the planar clamp).

    Limits the target from leading the measured yaw rate in the direction it is commanding
    (the sign of ``tgt``) beyond the band; a target of zero (release) passes through so the
    commanded omega ramps to zero on the decel slew and the tracker actively brakes the spin.
    """
    if tgt > 0.0:
        return min(tgt, meas + band)
    if tgt < 0.0:
        return max(tgt, meas - band)
    return tgt  # release: ramp to zero via the slew.


def _wrap_pi(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


# Every array a white-box force probe would disturb by calling `apply_substep` out of band.
# Enumerated from the dataclasses so a field added to the shared core cannot silently fall
# out of snapshot/restore; `test_shared_dynamics.py` asserts the coverage.
_BANK_FIELDS = tuple(ModuleBankState.__slots__)
_OUT_FIELDS = tuple(f for f in ModuleBankOutput.__slots__ if f != "module_xy")


# --- Wheel-ground sensing (see SwerveDrivetrain._sample_wheel_support) -----------------
# The probe points sit on the WHEEL CONTACT PLANE (robot_height/2 below the body centre --
# where the wheel spheres' bottom caps are), so a suspension-free wheel is on the ground
# when its gap is zero. `_TREAD_TOUCH` is how far the terrain may fall below that and still
# be touched, because a loaded wheel is squashed into the ground: DERIVED from the model's
# own static sag under m*g/4, 1.77 mm (model.WHEEL_SOLREF). `_SUPPORT_TAPER` fades from
# there to nothing and is ASSUMED. Neither sizes the friction budget -- `_frame_share` does
# -- so the model is not sensitive to either.
_TREAD_TOUCH = 0.002
_SUPPORT_TAPER = 0.005
# Ray origin above the wheel plane: over everything that can be under the chassis (0.16537 m
# crest, 0.0254 m DEPOT curb), under the 0.5652 m TRENCH ceiling.
_RAY_START_H = 0.35
_RAY_DOWN = np.array([0.0, 0.0, -1.0])
# The CAD meshes of the robot itself are on child bodies, which `bodyexclude` lets through.
_RAY_GROUPS = np.array([g != VISUAL_GROUP for g in range(mujoco.mjNGROUP)], np.uint8)
# Below this contact-normal z a contact is a WALL: no vertical support, no traction. A
# 15 deg BUMP ramp reads 0.966, a 45 deg face 0.707.
_MIN_GROUND_NZ = 0.5
_EPS_V = 1e-6  # m/s, rad/s: below this a Coulomb brake has no direction to oppose


class SwerveDrivetrain:
    """Per-Sim drivetrain controller for all robots. Holds the command-latency queues
    and applies traction-capped forces each physics substep. Stateful across substeps
    within a Sim (the latency queue and the accel-limited command carry over)."""

    def __init__(self, model: mujoco.MjModel, config: Config, num_robots: int):
        self._model = model
        self._config = config
        self._rp: RobotParams = config.robot_params
        self._drag_at_contact = belly_drag_at_contact(config)
        self._n = num_robots

        # Cached ids per robot: free-joint qvel address + body id (for xfrc_applied).
        self._body_ids: list[int] = []
        self._dof_adr: list[int] = []
        for i in range(num_robots):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"robot{i}")
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"robot{i}_free")
            self._body_ids.append(bid)
            self._dof_adr.append(int(model.jnt_dofadr[jid]))

        # geom id -> flat module index (robot*4 + module), -1 for everything else. The
        # wheel colliders are the robot's support polygon (model.BUMPER_CLEARANCE), so
        # their measured contact normals ARE the per-module load. Indexing a whole-model
        # array is what keeps the per-substep scan vectorized.
        self._geom_module = np.full(model.ngeom, -1, dtype=np.int64)
        for i in range(num_robots):
            for k in range(4):
                gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"robot{i}_wheel{k}")
                if gid >= 0:
                    self._geom_module[gid] = i * 4 + k
        # The same index for the frame box. Its ground contacts are, by construction, load
        # the wheels are NOT carrying: the box bottom sits model.BUMPER_CLEARANCE above the
        # wheel contact plane, so it only ever touches terrain the wheels are already off.
        self._geom_frame = np.full(model.ngeom, -1, dtype=np.int64)
        for i in range(num_robots):
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"robot{i}_box")
            if gid >= 0:
                self._geom_frame[gid] = i

        # Command-latency queue (DESIGN §3.5, default 1 tick). One queue per robot; each
        # entry is the field-relative (vx, vy, omega) command for a control tick. The depth
        # is per robot because domain randomization draws it per robot.
        self._cmd_queue: list[deque[np.ndarray]] = [deque(maxlen=1) for _ in range(num_robots)]
        # Accel-limited commanded velocity carried across ticks (per robot): (vx, vy, w).
        self._cmd_vel = np.zeros((num_robots, 3))

        # --- Module bank (drive_model="module") ------------------------------------
        # Everything below the seam — azimuth, the steer delay ring, the drive loop's
        # integrator and the pack — is state of the SHARED core, held here only because
        # this host owns the object's lifetime.
        self._module = self._rp.drive_model == "module"
        # The command latency queue and the loop-overrun model stay on this side, so the
        # core's own latency ring is switched off. See the class docstring.
        self._p = from_robot_params(
            self._rp, drive_law="torque", dtype=np.float64, command_latency_ticks=0
        )
        self._bank = ModuleBankState.zeros(
            (num_robots,), self._p, d_cmd=0, d_steer=max(self._rp.steer_delay_ticks, 0),
            dtype=np.float64,
        )
        self._out = ModuleBankOutput.zeros((num_robots,), self._p, np.float64)
        off = self._rp.module_offset
        # Body frame: +x forward, +y left. Order FL, FR, RL, RR — the corner labels are
        # cosmetic here (the four modules are identical and the base is square), but the
        # signs are not: they set each module's lever arm. Must equal the core's own
        # `module_positions`, which `test_shared_dynamics.py` asserts.
        self._r_m = np.array([[off, off], [off, -off], [-off, off], [-off, -off]])
        # Each module's contact patch, as an offset from the body's CENTRE OF MASS. This is
        # where the tractive force is applied, so cg_height below the CoM is exactly the
        # lever arm that turns braking into pitch and cornering into roll.
        self._patch_m = np.concatenate(
            [self._r_m, np.full((4, 1), -self._rp.cg_height)], axis=1
        )
        self._f_cap_m = np.zeros((num_robots, 4))  # this substep's per-module friction cap
        self._wheel_nz = np.zeros((num_robots, 4))  # measured per-wheel normal, world z
        self._frame_nz = np.zeros(num_robots)  # measured frame-box ground normal, world z
        self._frame_share = np.zeros(num_robots)  # of the total, the fraction on the frame
        self._frame_drag = np.zeros(num_robots)  # N, Coulomb brake that normal earns
        self._frame_drag_at = np.zeros((num_robots, 3))  # m from the CoM, where it acts
        self._geom_drag_mu = frame_drag_mu(
            model, self._rp.tipped_drag_mu, self._rp.bump_drag_mu
        )
        self._substep_i = 0
        # Loop-overrun state (domain randomization): ticks left to hold, and the command
        # that is being held. See begin_tick.
        self._hold_left = np.zeros(num_robots, dtype=np.int64)
        self._hold_mask = np.zeros(num_robots, dtype=bool)
        self._effective = np.zeros((num_robots, 3))
        self._rng_tick: np.random.Generator | None = None
        # Per-substep scratch, allocated once (N is fixed for a Sim's lifetime).
        self._m_vel = np.zeros((num_robots, 2))
        self._m_omega = np.zeros(num_robots)
        self._m_cmd = np.zeros((num_robots, 3))
        self._m_vel_body = np.zeros((num_robots, 3))
        self._m_yaw_cs = np.zeros((num_robots, 2))
        self._m_auth = np.zeros(num_robots)
        self._m_normal = np.zeros(num_robots)
        self._m_cy = np.zeros(num_robots)
        self._m_sy = np.zeros(num_robots)
        # Non-drivetrain pack load, amps, refreshed once per control tick by the Sim (the
        # mechanisms it comes from all advance at 50 Hz, so a per-substep refresh would
        # resample nothing). Zero here means a bare drivetrain probe still runs.
        self._accessory_a = np.zeros(num_robots)

        self._g = float(-model.opt.gravity[2])
        # Everything a domain draw can move is held as a per-robot / per-module array and
        # written by set_domain; the nominal sample reproduces the checked-in config
        # exactly, so there is exactly one code path whether or not DR is on.
        self._weight = np.zeros(num_robots)  # N, fallback normal force when grounded
        # Ceiling on the traction-cap normal force (x weight): transient collision
        # normal-force spikes must not inflate the robot's tractive-force authority
        # (see RobotParams.traction_normal_ceiling and _normal_force).
        self._normal_ceiling = np.zeros(num_robots)
        self._tipped_drag = np.zeros(num_robots)  # N, brake-only cap
        self._wheel_cof = np.zeros(num_robots)
        self._mass = np.zeros(num_robots)
        self._moi = np.zeros(num_robots)
        self._lat_depth = np.zeros(num_robots, dtype=np.int64)
        self._domain: DomainSample = nominal(self._rp, config.observation, num_robots)
        self.set_domain(self._domain, None)
        # Fuel bodies (build step 2) are skipped in the normal-force scan: a 0.215 kg
        # ball adds grams to a 57 kg robot's normal force, but a robot plowing a pile
        # touches dozens of balls and per-contact force queries are C-call expensive.
        fuel0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fuel0")
        self._first_fuel_body = fuel0 if fuel0 >= 0 else np.iinfo(np.int32).max
        # Per-substep contact scan cache (filled at the top of apply_substep).
        self._con_body1: np.ndarray | None = None
        self._con_body2: np.ndarray | None = None
        self._con_nz: np.ndarray | None = None
        self._con_module: np.ndarray | None = None
        self._con_frame: np.ndarray | None = None
        self._con_drag_mu: np.ndarray | None = None
        # Resting body-center height (box half-height); used for a robust grounded check
        # so a robot sitting flat on carpet always has traction even before the contact
        # solver reports a measurable normal force.
        self._rest_z = self._rp.robot_height / 2.0
        self._ground_tol = 0.03  # m above rest counts as grounded
        # Uprightness gating (see RobotParams). Precomputed taper endpoints.
        self._up_floor = self._rp.traction_level_floor
        self._up_full = self._rp.traction_upright_full
        self._up_zero = self._rp.traction_upright_zero

        # Wheel-ground support, one value per module, refreshed once per control tick by
        # _sample_wheel_support. Starts fully supported so a probe that reads the cap before
        # the first substep sees the flat-carpet case.
        self._m_support = np.ones((num_robots, 4))
        # Body-frame ray origins: the four wheel contact points, on the wheel colliders'
        # bottom caps (robot_height/2 below the body centre).
        self._probe_modules = np.array([[x, y, -self._rest_z] for x, y in self._r_m])
        self._gaps_modules = np.zeros(4)
        self._ray_pnt = np.zeros(3)
        self._ray_gid = np.zeros(1, dtype=np.int32)

    def set_domain(self, sample: DomainSample, rng: np.random.Generator | None) -> None:
        """Adopt one episode's plant parameters. Call before ``reset``.

        ``rng`` is the per-tick stream the loop-overrun model draws from; it must be a
        stream nothing else consumes, or the overrun pattern would depend on how many balls
        the scene has."""
        self._domain = sample
        self._rng_tick = rng
        self._weight[:] = sample.mass * self._g
        self._normal_ceiling[:] = self._rp.traction_normal_ceiling * self._weight
        self._tipped_drag[:] = self._rp.tipped_drag_mu * self._weight
        self._wheel_cof[:] = sample.wheel_cof
        self._mass[:] = sample.mass
        self._moi[:] = sample.moi
        self._lat_depth[:] = np.maximum(sample.latency_ticks, 0)
        # The draw reaches the shared core as SHAPE, not as a second code path: every field
        # below is per robot (N,) or per module (N, 4) and broadcasts inside `step_modules`.
        self._p = replace(
            self._p,
            mass=sample.mass,
            moi=sample.moi,
            wheel_cof=sample.wheel_cof,
            drive_efficiency=sample.drive_efficiency,
            battery_v_oc=sample.battery_v_oc,
            battery_r_pack=sample.battery_r_pack,
            steer_k=sample.steer_k,
            angle_offset=sample.module_angle_offset,
        )

    def reset(self) -> None:
        # Rebuilt rather than cleared: the depth is per robot and resampled each episode, and
        # a deque's maxlen (depth + 1: `depth` in flight plus the one being pushed) cannot be
        # changed in place.
        self._cmd_queue = [
            deque([np.zeros(3)] * int(d), maxlen=int(d) + 1) if d > 0 else deque(maxlen=1)
            for d in self._lat_depth
        ]
        self._cmd_vel[:] = 0.0
        # Azimuth resets to 0 (straight ahead), which is where a robot that has been
        # sitting still with a zero command ends up on hardware too: an all-zero wheel
        # vector has angle atan2(0, 0) = 0 (Vec2.java:33), so an idle module is commanded
        # to the fore-aft axis. Verified on 2026-08-08_16-55-54: every one of the 81
        # zero-speed ticks per module logs requestedAngle at exactly 0 or +-180 deg.
        self._bank.reset_where(np.ones(self._n, bool), self._p)
        self._bank.head[...] = 0
        self._out.force_body[:] = 0.0
        self._out.stator_current[:] = 0.0
        self._out.bus_voltage[:] = 0.0
        self._out.wheel_speed[:] = 0.0
        self._out.wheel_speed_cmd[:] = 0.0
        self._out.azimuth_error[:] = 0.0
        self._f_cap_m[:] = 0.0
        self._m_support[:] = 1.0
        self._frame_nz[:] = 0.0
        self._frame_share[:] = 0.0
        self._frame_drag[:] = 0.0
        self._frame_drag_at[:] = 0.0
        self._accessory_a[:] = 0.0
        self._substep_i = 0
        self._hold_left[:] = 0
        self._hold_mask[:] = False
        self._effective[:] = 0.0

    def snapshot(self) -> dict:
        """Copy of every piece of drivetrain state a white-box force probe would disturb.

        Probes call ``apply_substep`` out of band to read the force that WOULD be applied.
        With module state that call also advances the azimuth, the steer setpoint FIFO and
        the substep counter, and (unlike the envelope integrator, which a probe used to
        restore by hand) nothing errors when it is missed — the numbers just drift. Pair
        every out-of-band call with ``restore``."""
        return {
            "cmd_vel": self._cmd_vel.copy(),
            "bank": {f: getattr(self._bank, f).copy() for f in _BANK_FIELDS},
            "out": {f: getattr(self._out, f).copy() for f in _OUT_FIELDS},
            "substep_i": self._substep_i,
            "m_support": self._m_support.copy(),
            "frame_share": self._frame_share.copy(),
            "frame_drag": self._frame_drag.copy(),
            "cmd_queue": [[c.copy() for c in q] for q in self._cmd_queue],
            "hold_left": self._hold_left.copy(),
            "hold_mask": self._hold_mask.copy(),
            "effective": self._effective.copy(),
        }

    def restore(self, snap: dict) -> None:
        self._cmd_vel[:] = snap["cmd_vel"]
        for f, v in snap["bank"].items():
            getattr(self._bank, f)[...] = v
        for f, v in snap["out"].items():
            getattr(self._out, f)[...] = v
        self._substep_i = snap["substep_i"]
        self._m_support[:] = snap["m_support"]
        self._frame_share[:] = snap["frame_share"]
        self._frame_drag[:] = snap["frame_drag"]
        self._hold_left[:] = snap["hold_left"]
        self._hold_mask[:] = snap["hold_mask"]
        self._effective[:] = snap["effective"]
        for q, saved in zip(self._cmd_queue, snap["cmd_queue"], strict=True):
            q.clear()
            q.extend(c.copy() for c in saved)

    def _enqueue(self, robot: int, raw_cmd: np.ndarray) -> np.ndarray:
        """Push this tick's raw field-relative command through the latency queue and
        return the command to actually apply this tick."""
        q = self._cmd_queue[robot]
        depth = int(self._lat_depth[robot])
        if depth == 0:
            return raw_cmd
        q.append(raw_cmd.copy())
        # The effective command is the oldest queued command (delayed by `depth` ticks).
        return q[0]

    def _advance_overruns(self) -> None:
        """Roll this tick's loop-overrun state (domain randomization).

        A missed 20 ms deadline is not extra latency — it is a tick that does not happen:
        the DriverStation axes are never sampled, ``drive0`` never runs, and the Talons hold
        the module setpoint they already have. So a held tick freezes the latency queue (the
        commands that arrived during the stall are simply never seen), re-applies the last
        effective command, and suppresses the setpoint recompute in ``_apply_module``.
        Modelling it as one more tick of delay would be wrong in the direction that
        flatters the sim: a delayed command still arrives, a dropped one never does.

        Two draws every tick regardless of outcome, so the stream advances the same way
        whether or not an overrun fires."""
        rng = self._rng_tick
        d = self._domain
        if rng is None or d.tick_overrun_p <= 0.0:
            return
        u = rng.random(self._n)
        length = rng.geometric(1.0 / max(d.tick_overrun_mean, 1.0), size=self._n)
        start = (self._hold_left <= 0) & (u < d.tick_overrun_p)
        self._hold_left = np.where(
            start, np.clip(length, 1, d.tick_overrun_max), self._hold_left
        )
        self._hold_mask = self._hold_left > 0
        self._hold_left = np.maximum(self._hold_left - self._hold_mask, 0)

    def begin_tick(self, controls_cmd: np.ndarray) -> np.ndarray:
        """Advance the latency queue once per control tick (not per substep). Returns the
        (N, 3) array of effective field-relative commands to apply this tick.

        controls_cmd: (N, 3) field-relative (vx, vy, omega)."""
        self._advance_overruns()
        for i in range(self._n):
            if not self._hold_mask[i]:
                self._effective[i] = self._enqueue(i, controls_cmd[i])
        # Marks substep 0, where the module setpoint is recomputed: SwerveDrive.drive0 runs
        # once per 20 ms tick and the module setpoint is a zero-order hold between calls.
        # Recomputing it every 4 ms substep would delete the intra-tick staleness of the
        # field->body rotation, which at 7.6 rad/s is 8.7 deg of chassis yaw per tick.
        self._substep_i = 0
        return self._effective

    def _command_clamp(self, robot: int, target: np.ndarray) -> np.ndarray:
        """Module path: the ONLY command shaping is the robot code's own clamp.

        fromPercentToVelocity (SwerveSubsystem.java:264-271) clamps vx and vy independently
        and omega to its own limit, and that is the whole of it — 2026Rebuilt has no
        SlewRateLimiter and SwerveMoveTeleop sends the velocity straight through. The accel
        envelope the chassis path applies here (max_accel/max_decel/max_alpha, plus the
        anti-windup band that exists to stop its integrator winding up at a wall) is a set of
        MEASURED OUTCOME statistics of the real robot; under the torque law those outcomes
        are produced by the motor instead, and applying both counts the plant twice. There is
        also no commanded-velocity integrator left to wind up: against a wall the module's
        rolling speed is zero, so the loop simply saturates, and on release the error
        vanishes in the same tick."""
        v, w = self._rp.max_vel, self._rp.max_omega
        cur = self._cmd_vel[robot]
        cur[0] = min(max(float(target[0]), -v), v)
        cur[1] = min(max(float(target[1]), -v), v)
        cur[2] = min(max(float(target[2]), -w), w)
        return cur

    def _command_envelope(
        self, robot: int, target: np.ndarray, dt: float, vel_world: np.ndarray, omega: float
    ) -> np.ndarray:
        """Apply the command envelope to the commanded velocity profile (DESIGN §3.5,
        item 2): anti-windup-clamp the slew TARGET, then rate-limit the commanded velocity
        toward it per substep (asymmetric accel/decel) so the command ramps.

        Anti-windup (drive-feel fix): the slew TARGET's lead over the MEASURED velocity is
        clamped to ``envelope_windup_band`` in the target's push direction
        (``_windup_clamp_target`` / ``_windup_clamp_scalar``). A robot stalled against a
        wall/robot cannot wind up a phantom commanded velocity that keeps the tracker
        shoving long after release. Clamping the TARGET (not the integrated command) is
        load-bearing: the correction is then rate-limited by the decel slew, so braking
        rides the max_decel / max_alpha_decel ramp with no single-tick command teleport
        (the old symmetric ball-clamp on the command snapped it onto measured±band in one
        substep → an applied-force cliff on release against resistance; a released rotation
        also just coasted because the command was pinned near the measured yaw rate). The
        band exceeds the tracker's force-saturation error, so a HELD stall shove still
        saturates the traction cap (defense intact).

        Asymmetric slew (drive-feel fix): the ramp rate blends from ``max_accel`` (the
        robot-code slew limit — command changes that speed the robot up) to ``max_decel``
        (wheels-bite braking — changes that OPPOSE the current commanded velocity) by the
        cosine of the angle between the change and the current command. Release/reversal
        brake at ``max_decel`` (angular: ``max_alpha_decel``); a 90° strafe transition lands
        in between, so direction changes are crisp without rubber-banding; accelerating from
        rest is unchanged.
        """
        rp = self._rp
        cur = self._cmd_vel[robot]

        # Clamp target to the velocity envelope. PER AXIS, not a disc: the robot code
        # clamps the x and y percent independently (SwerveSubsystem.java:266-267), so the
        # reachable command set is a square with a max_vel*sqrt(2) diagonal — see
        # RobotParams.max_vel. The square is field-aligned, which is why the harness's
        # window-placement rotation is restricted to the square's own symmetry group.
        tgt = target.copy()
        tgt[0] = float(np.clip(tgt[0], -rp.max_vel, rp.max_vel))
        tgt[1] = float(np.clip(tgt[1], -rp.max_vel, rp.max_vel))
        tgt[2] = float(np.clip(tgt[2], -rp.max_omega, rp.max_omega))

        # Anti-windup TARGET pull (drive-feel fix). The commanded velocity may LEAD the
        # MEASURED velocity by at most ``envelope_windup_band`` *in the direction it is
        # driving*: a robot stalled at a wall/robot cannot wind up a phantom commanded
        # velocity. This clamps the SLEW TARGET (not the commanded velocity itself), so
        # the correction is then RATE-LIMITED by the decel slew below — braking always
        # rides the max_decel ramp instead of teleporting the command onto measured±band
        # (the old symmetric ball-clamp snapped ``cur`` to the band in ONE substep, which
        # the velocity tracker read as a step change in commanded velocity → a one-tick
        # applied-force cliff whenever the measured velocity dropped under the command,
        # e.g. hitting resistance then releasing).
        #
        # Directional, not a symmetric ball: only the component of the target that runs
        # AHEAD of the measured velocity (same sense, beyond the band) is pulled in. A
        # target that is zero or opposes the current motion (a release / reversal) is left
        # free to ramp through the decel slew, so the velocity tracker actively brakes to a
        # stop instead of passively following the measured velocity down. The band still
        # exceeds the tracker's force-saturation error, so a HELD shove saturates the
        # traction cap (defense intact — a wall stall keeps target = measured + band).
        band = rp.envelope_windup_band
        tgt[:2] = _windup_clamp_target(tgt[:2], vel_world, band)

        # Linear slew: blend accel -> decel by how much the change opposes the current
        # commanded velocity (brake fraction = clamped -cos(dv, cur)). Rate-limiting the
        # (windup-clamped) target this way is what keeps release braking a clean ramp.
        dv = tgt[:2] - cur[:2]
        dv_mag = float(np.hypot(dv[0], dv[1]))
        cur_speed = float(np.hypot(cur[0], cur[1]))
        if dv_mag > 1e-9 and cur_speed > 1e-9:
            brake = -(dv[0] * cur[0] + dv[1] * cur[1]) / (dv_mag * cur_speed)
            brake = float(np.clip(brake, 0.0, 1.0))
        else:
            brake = 0.0
        max_dv = (rp.max_accel + (rp.max_decel - rp.max_accel) * brake) * dt
        if dv_mag > max_dv and dv_mag > 0.0:
            dv *= max_dv / dv_mag
        cur[:2] = cur[:2] + dv

        # Angular slew: braking (change opposing the current commanded omega) uses
        # max_alpha_decel; speeding up uses max_alpha. The angular anti-windup mirrors the
        # linear one — a DIRECTIONAL windup clamp on the TARGET (only pull it in when it
        # leads the measured yaw rate in the same sense, beyond the band), then rate-limit
        # via the decel slew. On release (target 0) the commanded omega is now free to ramp
        # to zero on the max_alpha_decel ramp so the tracker actively brakes the spin —
        # symmetric with linear braking — instead of the old post-slew omega±band clamp
        # that pinned the command near the measured yaw rate and left the robot to coast
        # ~40° on its own angular momentum (the tracker had almost no error to act on).
        band_w = rp.envelope_windup_band_omega
        tgt_w = _windup_clamp_scalar(tgt[2], omega, band_w)
        dw = tgt_w - cur[2]
        max_dw = (rp.max_alpha_decel if dw * cur[2] < 0.0 else rp.max_alpha) * dt
        dw = float(np.clip(dw, -max_dw, max_dw))
        cur[2] = cur[2] + dw

        self._cmd_vel[robot] = cur
        return cur

    def apply_substep(self, data: mujoco.MjData, effective_cmd: np.ndarray, dt: float) -> None:
        """Compute and apply traction-capped forces for one physics substep. Mutates
        data.xfrc_applied for each robot body.

        effective_cmd: (N, 3) field-relative (vx, vy, omega) commands (post-latency)."""
        # Vectorized once-per-substep contact scan (the per-robot Python loop over all
        # contacts was O(ncon * N) — untenable with a 504-ball pool).
        ncon = data.ncon
        if ncon > 0:
            geom1 = data.contact.geom1[:ncon]
            geom2 = data.contact.geom2[:ncon]
            self._con_body1 = self._model.geom_bodyid[geom1]
            self._con_body2 = self._model.geom_bodyid[geom2]
            self._con_nz = data.contact.frame[:ncon, 2]
            m1, m2 = self._geom_module[geom1], self._geom_module[geom2]
            self._con_module = np.where(m1 >= 0, m1, m2)
            f1, f2 = self._geom_frame[geom1], self._geom_frame[geom2]
            self._con_frame = np.where(f1 >= 0, f1, f2)
            # The OTHER geom's drag coefficient: what the underside is sliding on.
            self._con_drag_mu = np.where(
                f1 >= 0, self._geom_drag_mu[geom2], self._geom_drag_mu[geom1]
            )
        else:
            self._con_body1 = self._con_body2 = self._con_nz = None
            self._con_module = self._con_frame = self._con_drag_mu = None

        # Wheel-ground support is terrain geometry, not solver state, and it costs rays; it
        # is refreshed on the same once-per-tick cadence as the module setpoint (see
        # begin_tick). 4 ms of chassis motion is at most 14 mm of terrain.
        if self._substep_i == 0:
            self._sample_wheel_support(data)

        if self._module:
            self._apply_module(data, effective_cmd, dt)
        else:
            self._apply_chassis(data, effective_cmd, dt)
        self._substep_i += 1

    def _apply_chassis(self, data: mujoco.MjData, effective_cmd: np.ndarray, dt: float) -> None:
        """Holonomic velocity tracker: one planar force + one yaw torque per robot."""
        rp = self._rp
        gains = rp.gains
        self._load_share(data)  # fills _frame_share; the per-module shares go unused here

        for i in range(self._n):
            bid = self._body_ids[i]
            dof = self._dof_adr[i]

            # Current world-frame planar velocity + yaw rate from qvel (read before the
            # envelope: the anti-windup clamp needs the measured velocity).
            vel_world = np.array([data.qvel[dof + 0], data.qvel[dof + 1]])
            omega = float(data.qvel[dof + 5])

            # Accel/decel-limited commanded chassis velocity (field-relative), clamped
            # to a windup band around the measured velocity.
            cmd = self._command_envelope(i, effective_cmd[i], dt, vel_world, omega)

            # Uprightness authority (RobotParams.traction_*): up_z = world-z component
            # of the body z-axis. A tipping robot loses the ability to EXECUTE commands
            # (its wheels leave the carpet) — the tracked target fades to zero — and
            # what force remains is capped by wheel traction (scaled) plus a
            # frame-on-carpet drag surrogate that only ever brakes.
            up_z = float(data.xmat[bid, 8])
            authority = (up_z - self._up_zero) / (self._up_full - self._up_zero)
            authority = float(np.clip(authority, 0.0, 1.0))
            body_z = float(data.xpos[bid, 2])
            normal = self._normal_force(data, bid, body_z, up_z, i)

            # Velocity-tracking PD in the field (world) frame -> planar force. The
            # target is authority-scaled: at authority 0 this tracks zero velocity,
            # i.e. pure braking (a dragging, tipped chassis), never propulsion.
            v_err = authority * cmd[:2] - vel_world
            force_xy = gains.kp_linear * v_err  # (kd on accel omitted; kd=0 default)

            # Yaw: torque about z tracking commanded omega.
            w_err = authority * cmd[2] - omega
            torque_z = gains.kp_angular * w_err

            # --- Traction cap (DESIGN §3.5 item 1) -------------------------------
            # Grip follows the load measured ON THE WHEELS; the rest is on the frame and
            # brakes below (see _load_share / _add_belly_drag).
            wheels_down = float(self._m_support[i].sum()) > 1e-9
            support = (1.0 - float(self._frame_share[i])) if wheels_down else 0.0
            cap = self._wheel_cof[i] * normal * rp.traction_cap_scale * authority * support
            if normal > 0.0 and authority < 1.0:
                # Grounded but (partially) off the wheels: frame/bumper drag on carpet
                # replaces wheel grip. It is folded into the force cap; the PD target
                # scaling above guarantees the residual force only brakes.
                cap += (1.0 - authority) * self._tipped_drag[i]
            fmag = float(np.hypot(force_xy[0], force_xy[1]))
            if fmag > cap and fmag > 0.0:
                force_xy *= cap / fmag
            # Yaw torque cap: cap force acting at the module lever arm.
            torque_cap = cap * rp.module_lever_arm
            torque_z = float(np.clip(torque_z, -torque_cap, torque_cap))

            # Belly drag (see _add_belly_drag on the module path for the reasoning).
            brake = float(self._frame_drag[i]) * authority if normal > 0.0 else 0.0
            if brake > 0.0:
                speed = float(np.hypot(vel_world[0], vel_world[1]))
                f = min(brake, self._mass[i] * speed / dt) / max(speed, _EPS_V)
                force_xy = force_xy - f * vel_world
                t = min(brake * rp.module_lever_arm, self._moi[i] * abs(omega) / dt)
                torque_z -= t * omega / max(abs(omega), _EPS_V)

            data.xfrc_applied[bid, 0] = force_xy[0]
            data.xfrc_applied[bid, 1] = force_xy[1]
            data.xfrc_applied[bid, 2] = 0.0
            data.xfrc_applied[bid, 3] = 0.0
            data.xfrc_applied[bid, 4] = 0.0
            data.xfrc_applied[bid, 5] = torque_z

    def _apply_module(self, data: mujoco.MjData, effective_cmd: np.ndarray, dt: float) -> None:
        """Adapter over ``pwrdrive.dynamics.step_modules``. Owns only what is 3D.

        Per substep:
          1. per robot: read qvel/xmat, clamp the command, read the traction normal from
             MuJoCo's own contacts and the uprightness taper from the body's z-axis;
          2. hand the core the authority-scaled command, the measured body twist and a
             per-module normal force; it runs the whole actuator chain (drive0's
             decomposition once per tick, angle optimization, the steer delay ring, the
             first-order steer loop, the Phoenix torque law, the lateral slip force and the
             per-module friction circle) and returns four body-frame ground forces;
          3. sum to a body wrench and apply the SAME chassis-level traction cap and
             yaw-torque cap as the holonomic path.

        ``new_tick`` is what makes 4 ms substeps reproduce a 20 ms tick: it fires on substep
        0 only, so the core recomputes the module setpoint exactly when SwerveDrive.drive0
        would and holds it across the other four. Recomputing every substep would delete the
        intra-tick staleness of the field->body rotation, which at 7.6 rad/s is 8.7 deg of
        chassis yaw per tick.

        THE SEAM. ``normal_force`` is the only thing this host tells the core about the
        world, and the core's per-module cap is ``wheel_cof * normal_force``. What is passed
        is each module's share of the CHASSIS budget rather than mu*N/4, which is what keeps
        the tipped frame-drag surrogate reachable: the drag rides inside that budget, so the
        four caps sum to exactly it instead of bounding the sum below it. The shares are
        equal only while all four wheels are down — ``_sample_wheel_support`` zeroes the
        ones whose terrain is out of reach, and that is how the airborne case, the
        high-centred case and weight transfer all arrive through this one number. Under
        ``RobotParams.load_transfer_grip`` the surviving shares are additionally weighted by
        the wheel colliders' MEASURED contact normals; that flag is off by default — see it
        for why an unidentified cg_height does not belong in the force path.

        Force is applied at each module's CONTACT PATCH, cg_height below the CoM, so a
        tractive force generates its real overturning moment (168 N.m at full traction)
        and MuJoCo resolves it against the wheel contacts at the module track (163 N.m of
        restoring moment at the static load). Pitch, roll and load transfer are then one
        mechanism rather than three models: the moment tilts the robot, the tilt shifts the
        measured normals, and the shifted normals are what this method reads back next
        substep for the friction circle.

        cos(azimuth error) force scaling and the sin(error) side force are emergent, which
        is the whole point: the identified law is not a fudge factor but simply "the module
        pushes along the direction it is actually pointing" (verified at chassis level —
        achieved velocity projected on the commanded direction tracks cos(e) to within 0.10
        in every error bin from 0-5 deg down to 60-90 deg, on both logs).

        Both outer caps still run and are redundant by construction once the core's
        per-module circle is in place (|sum f_i| <= cap, |sum r_i x f_i| <= L*cap); they are
        kept because they, not the circle, are what defines the airborne and tipped cases.
        """
        rp = self._rp
        n = self._n
        vel_world, omega, cmd = self._m_vel, self._m_omega, self._m_cmd
        authority, normal, cy, sy = self._m_auth, self._m_normal, self._m_cy, self._m_sy

        for i in range(n):
            bid = self._body_ids[i]
            dof = self._dof_adr[i]
            vel_world[i, 0] = data.qvel[dof + 0]
            vel_world[i, 1] = data.qvel[dof + 1]
            omega[i] = data.qvel[dof + 5]
            cmd[i] = self._command_clamp(i, effective_cmd[i])
            up_z = float(data.xmat[bid, 8])
            a = (up_z - self._up_zero) / (self._up_full - self._up_zero)
            authority[i] = 0.0 if a < 0.0 else (1.0 if a > 1.0 else a)
            normal[i] = self._normal_force(data, bid, float(data.xpos[bid, 2]), up_z, i)
            # Body x-axis projected on the field plane. Normalized because a robot up on the
            # BUMP is tilted and the raw projection is then shorter than 1.
            c, s = float(data.xmat[bid, 0]), float(data.xmat[bid, 3])
            h = math.hypot(c, s)
            cy[i], sy[i] = (c / h, s / h) if h > 1e-9 else (1.0, 0.0)

        # Losing wheels costs FORCE, never intent. Every module chases the same chassis
        # twist and one with no normal force makes no force anyway, so a lifted corner is
        # already free; scaling the target down instead would order the corners that ARE
        # down to brake, which showed up as a -42 A regen spike in module_drive_state every
        # time the BUMP unloaded an axle. What the belly carries is handled after the bank,
        # where it can be made brake-only outright.
        auth = authority[:, None]
        self._m_vel_body[:, 0] = cy * vel_world[:, 0] + sy * vel_world[:, 1]
        self._m_vel_body[:, 1] = cy * vel_world[:, 1] - sy * vel_world[:, 0]
        self._m_vel_body[:, 2] = omega

        # Traction budget, identical to the holonomic path: module targets are
        # authority-scaled, so at authority 0 every module tracks zero speed and the sum is
        # pure braking, which the enlarged cap admits as frame-on-carpet drag.
        #
        # The chassis friction budget is mu times the MEASURED load on the wheels. On carpet
        # no frame contact exists, `_frame_share` is exactly 0 and this is the flat mu*N it
        # always was; astride the BUMP crest the frame carries most of the weight and the
        # wheels get mu times what is left. That load is not credited back to the wheels — it
        # is what high-centres a robot, and `_add_belly_drag` charges friction on it.
        #
        # `_m_support` decides WHICH corners spend the budget, not how big it is, and the
        # budget is spread evenly over the corners that are down: the chassis total is
        # mu*N_wheels however many carry it. The per-corner split by measured normal is
        # `load_transfer_grip`'s job and stays off.
        quarter = 0.25 * self._wheel_cof * normal * rp.traction_cap_scale * authority
        drag = np.where(
            (normal > 0.0) & (authority < 1.0),
            0.25 * (1.0 - authority) * self._tipped_drag,
            0.0,
        )
        # Measured every substep whatever the flag says — wheel_normals() is the load-transfer
        # readout and the tip diagnostics read it. load_transfer_grip only decides whether the
        # FORCE path re-weights by it; off by default, and 4*0.25 = 1.0 is the flat quarter.
        share = self._load_share(data)
        transfer = 4.0 * share if rp.load_transfer_grip else 1.0
        down = self._m_support.sum(axis=1)
        gate = self._m_support * np.where(
            down > 1e-9, 4.0 * (1.0 - self._frame_share) / np.maximum(down, 1e-12), 0.0
        )[:, None]
        self._f_cap_m[:] = quarter[:, None] * transfer * gate + drag[:, None]
        cap = self._f_cap_m.sum(axis=1)

        self._m_yaw_cs[:, 0] = cy
        self._m_yaw_cs[:, 1] = sy
        out = step_modules(
            self._bank,
            vel_body=self._m_vel_body,
            yaw_cs=self._m_yaw_cs,
            cmd_field=auth * cmd,
            normal_force=self._f_cap_m / self._wheel_cof[:, None],
            p=self._p,
            dt=dt,
            new_tick=self._substep_i == 0,  # SwerveDrive.drive0 runs once per control tick
            hold=self._hold_mask,
            accessory_current=self._accessory_a,
            out=self._out,
        )

        # Ground reaction, world frame: horizontal (it is a carpet reaction, so it is the
        # YAW projection of the body frame that rotates it, not the full attitude) but
        # applied at a patch whose offset from the CoM does carry the full attitude.
        fb = out.force_body
        fwx = cy[:, None] * fb[..., 0] - sy[:, None] * fb[..., 1]
        fwy = sy[:, None] * fb[..., 0] + cy[:, None] * fb[..., 1]
        rot = data.xmat[self._body_ids].reshape(n, 3, 3)
        arm = np.einsum("nij,mj->nmi", rot, self._patch_m)
        fx, fy = fwx.sum(-1), fwy.sum(-1)
        # (arm x f) with f_z = 0.
        tau_x = -(arm[..., 2] * fwy).sum(-1)
        tau_y = (arm[..., 2] * fwx).sum(-1)
        tau_z = (arm[..., 0] * fwy - arm[..., 1] * fwx).sum(-1)

        # The chassis force and yaw-torque caps are applied as ONE scale on the four module
        # forces rather than as two independent clips, because the pitch and roll moments
        # are now derived from those same forces: clipping the resultant alone would leave
        # a robot whose overturning moment no longer matches the traction that produced it.
        # Both caps are redundant with the per-module friction circle on the carpet and are
        # kept because they, not the circle, define the airborne and tipped cases.
        fmag = np.hypot(fx, fy)
        tmag = np.abs(tau_z)
        torque_cap = cap * rp.module_lever_arm
        scale = np.minimum(
            np.where(fmag > cap, cap / np.maximum(fmag, 1e-12), 1.0),
            np.where(tmag > torque_cap, torque_cap / np.maximum(tmag, 1e-12), 1.0),
        )
        fx *= scale
        fy *= scale
        tau_x *= scale
        tau_y *= scale
        tau_z *= scale
        # Belly drag is not traction, so it goes on AFTER the cap that bounds traction.
        self._add_belly_drag(
            fx, fy, tau_x, tau_y, tau_z, normal, authority, vel_world, omega, dt
        )

        for i in range(n):
            bid = self._body_ids[i]
            data.xfrc_applied[bid, 0] = fx[i]
            data.xfrc_applied[bid, 1] = fy[i]
            data.xfrc_applied[bid, 2] = 0.0
            data.xfrc_applied[bid, 3] = tau_x[i]
            data.xfrc_applied[bid, 4] = tau_y[i]
            data.xfrc_applied[bid, 5] = tau_z[i]

    def _load_share(self, data: mujoco.MjData) -> np.ndarray:
        """(N, 4) each module's share of the chassis traction budget, from the measured
        normal force on its wheel collider.

        Also fills ``_frame_nz`` / ``_frame_share`` / ``_frame_drag``: the vertical load
        resting on the frame box rather than on the wheels, and the Coulomb brake that load
        earns on the surface it is resting on. The wheel/frame split is what high-centring
        runs on, and it is measured here rather than inferred because the wheel colliders
        make it measurable. Frame contacts are gated the way ``_normal_force`` gates the
        chassis total: non-fuel and normal-z above ``_MIN_GROUND_NZ``, so a robot shoved
        side-on into a wall does not report its bumper as belly load.

        Falls back to an even quarter for any robot whose wheels report nothing this
        substep — airborne, or resting so lightly the solver has not built an impulse yet.
        The chassis-level total (``_normal_force``) keeps its own floor/ceiling/level
        gating; this only redistributes it, so every invariant that total carries survives.
        """
        share = self._wheel_nz
        share[:] = 0.0
        self._frame_nz[:] = 0.0
        self._frame_drag[:] = 0.0
        self._frame_drag_at[:] = 0.0
        cm = self._con_module
        if cm is not None:
            sel = np.flatnonzero(cm >= 0)
            if sel.size:
                # Fuel is excluded here for the same reason it is in `_normal_force`: a
                # robot with a ball under a wheel is not carrying its weight on that wheel.
                mine = np.asarray(self._body_ids)[cm[sel] // 4]
                b1, b2 = self._con_body1[sel], self._con_body2[sel]
                sel = sel[np.where(b1 == mine, b2, b1) < self._first_fuel_body]
            if sel.size:
                force6 = np.zeros(6, dtype=np.float64)
                flat = share.reshape(-1)
                for c in sel:
                    mujoco.mj_contactForce(self._model, data, int(c), force6)
                    flat[cm[c]] += abs(force6[0] * self._con_nz[c])
        cf = self._con_frame
        if cf is not None:
            fsel = np.flatnonzero(cf >= 0)
            if fsel.size:
                mine = np.asarray(self._body_ids)[cf[fsel]]
                b1, b2 = self._con_body1[fsel], self._con_body2[fsel]
                other = np.where(b1 == mine, b2, b1)
                fsel = fsel[
                    (other < self._first_fuel_body)
                    & (np.abs(self._con_nz[fsel]) >= _MIN_GROUND_NZ)
                ]
            if fsel.size:
                force6 = np.zeros(6, dtype=np.float64)
                for c in fsel:
                    mujoco.mj_contactForce(self._model, data, int(c), force6)
                    nz = abs(force6[0] * self._con_nz[c])
                    drag = nz * self._con_drag_mu[c]
                    self._frame_nz[cf[c]] += nz
                    self._frame_drag[cf[c]] += drag
                    if self._drag_at_contact:
                        com = data.xipos[self._body_ids[cf[c]]]
                        self._frame_drag_at[cf[c]] += drag * (data.contact.pos[c] - com)
                self._frame_drag_at /= np.maximum(self._frame_drag, 1e-12)[:, None]
        total = share.sum(-1, keepdims=True)
        grand = total[:, 0] + self._frame_nz
        np.divide(self._frame_nz, np.maximum(grand, 1e-12), out=self._frame_share)
        self._frame_share[grand <= 1e-9] = 0.0
        return np.where(total > 1e-9, share / np.maximum(total, 1e-12), 0.25)

    @property
    def domain(self) -> DomainSample:
        """This episode's sampled plant parameters (nominal when DR is off)."""
        return self._domain

    def set_accessory_current(self, amps: np.ndarray) -> None:
        """(N,) amps of non-drivetrain pack load for the coming control tick.

        The pack is the one place the mechanisms and the drivetrain meet, and this is the
        whole seam: the Sim owns which mechanisms are running, the core owns the bus."""
        self._accessory_a[:] = amps

    def power_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(bus voltage, browned-out, brownout count) as (N,), (N,), (N,) — V, bool, int.
        Debug + validation accessor for the brownout latch; not part of ``State``."""
        return (
            self._bank.vbus.copy(),
            self._bank.browned_out.copy(),
            self._bank.brownout_count.copy(),
        )

    def held_ticks(self) -> np.ndarray:
        """(N,) bool: whose control loop overran this tick and is holding its last
        setpoint. Debug + validation accessor for the latency model."""
        return self._hold_mask.copy()

    def module_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(azimuth, commanded module speed, commanded azimuth) as (N, 4) arrays, body
        frame, radians / m/s. The two commands are the post-steer-delay pair the modules are
        actually chasing. Debug + validation accessor; not part of ``State``."""
        phi, s_cmd = held_setpoint(self._bank, self._p)
        return self._bank.azimuth.copy(), s_cmd.copy(), phi.copy()

    def module_drive_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(rolling speed, stator current, bus voltage) from the last substep — (N, 4),
        (N, 4), (N,) in m/s, A, V. Debug + validation accessor for the torque law; without
        it a failing acceptance gate cannot say WHICH limit bound. Not part of ``State``."""
        return (
            self._out.wheel_speed.copy(),
            self._out.stator_current.copy(),
            self._out.bus_voltage.copy(),
        )

    def wheel_support(self) -> np.ndarray:
        """(N, 4) fraction of nominal wheel-ground support per module, this tick. 1 = the
        corner is on the ground, 0 = its wheel is out of reach of the terrain (airborne, or
        bellied out on something higher). Debug + validation accessor for
        ``_sample_wheel_support``; not part of ``State``."""
        return self._m_support.copy()

    def frame_load_share(self) -> np.ndarray:
        """(N,) measured fraction of each robot's vertical load resting on the FRAME box
        rather than on its four wheel colliders — 0 on carpet, most of the weight when the
        robot is high-centred. Debug + validation accessor; not part of ``State``."""
        return self._frame_share.copy()

    def wheel_normals(self) -> np.ndarray:
        """(N, 4) measured normal force on each wheel collider, world-z, from the last
        substep. This is the load transfer: it is what makes pitch, roll and the tip margin
        one mechanism rather than three models. Whether the friction circle READS it is
        ``RobotParams.load_transfer_grip``. Debug + validation accessor; not part of
        ``State``."""
        return self._wheel_nz.copy()

    def module_ground_force(self) -> tuple[np.ndarray, np.ndarray]:
        """((N, 4, 2) module ground force as (longitudinal, lateral) newtons, (N, 4) the
        friction-circle cap each was held to) from the last substep.

        Debug + validation accessor for the per-module friction circle. Without it the
        friction budget can only be checked at the chassis resultant, where a module
        transmitting more than its contact patch can hold is invisible whenever the sum
        happens to stay under the chassis cap. Not part of ``State``."""
        theta = self._bank.azimuth + self._p.angle_offset
        ux, uy = np.cos(theta), np.sin(theta)
        fx, fy = self._out.force_body[..., 0], self._out.force_body[..., 1]
        return np.stack([fx * ux + fy * uy, fy * ux - fx * uy], axis=-1), self._f_cap_m.copy()

    def _add_belly_drag(
        self,
        fx: np.ndarray,
        fy: np.ndarray,
        torque_x: np.ndarray,
        torque_y: np.ndarray,
        torque_z: np.ndarray,
        normal: np.ndarray,
        authority: np.ndarray,
        vel_world: np.ndarray,
        omega: np.ndarray,
        dt: float,
    ) -> None:
        """Coulomb brake for the share of the chassis load that is riding on the FRAME.

        ``_load_share`` measures the load resting on the frame box instead of on the wheel
        colliders and multiplies it, per contact, by that surface's coefficient — carpet for a
        tipped robot, ``bump_drag_mu`` for the HDPE crest a high-centred one is riding. An
        underside dragged over either is friction, never propulsion. The carpet coefficient is
        ``tipped_drag_mu``, the same one the tipped surrogate uses, and the two do not overlap
        because this term fades out with uprightness exactly as that one fades in.

        Applied here rather than folded into the traction cap because the cap is direction-
        agnostic: inside it, drag would push a beached robot forward at full command. Written
        against the measured twist and clamped to what would bring the chassis to a standstill
        in one substep, so it can slow the robot to a stop but never reverse it. It acts where
        the frame touches: at the centre of mass it would lift the wheels that pull the robot
        off a crest.

        This is the cost of the BUMP that the traction cap alone does not produce: with only
        the cap, two corners on the ramp still carry a robot over the crest at almost no
        speed loss, because half of mu*m*g is still four times the m*g*sin(15 deg) the climb
        needs. It is also what holds a high-centred robot where it beached."""
        brake = np.where(normal > 0.0, self._frame_drag, 0.0) * authority
        if not bool((brake > 0.0).any()):
            return
        speed = np.hypot(vel_world[:, 0], vel_world[:, 1])
        f = np.minimum(brake, self._mass * speed / dt) / np.maximum(speed, _EPS_V)
        bx, by = -f * vel_world[:, 0], -f * vel_world[:, 1]
        fx += bx
        fy += by
        at = self._frame_drag_at
        torque_x -= at[:, 2] * by
        torque_y += at[:, 2] * bx
        torque_z += at[:, 0] * by - at[:, 1] * bx
        # Same brake resisting yaw, at the module lever arm, clamped so one substep cannot
        # spin the chassis backwards.
        t = np.minimum(brake * self._rp.module_lever_arm, self._moi * np.abs(omega) / dt)
        torque_z -= t * omega / np.maximum(np.abs(omega), _EPS_V)

    def _terrain_gaps(
        self,
        data: mujoco.MjData,
        body_id: int,
        rot: np.ndarray,
        pos: np.ndarray,
        local: np.ndarray,
        out: np.ndarray,
    ) -> np.ndarray:
        """Signed distance from each body-frame probe point down to the terrain beneath it.

        Positive = terrain below the point (a gap), negative = terrain above it (the belly
        plane is inside solid geometry). Rays start ``_RAY_START_H`` above the point so a
        probe that is already buried still reports the surface it is buried under, and skip
        the robot's own geoms. A ray that lands on fuel returns infinity: a ball under a
        wheel is not carpet, and the normal-force path excludes fuel contacts for the same
        reason. Rays ignore contype/conaffinity, so this sees geometry the robot is
        deliberately allowed to drive through (the DEPOT curbs) — which is what a wheel
        crossing a 25 mm rail would feel anyway."""
        pnt = self._ray_pnt
        for k in range(len(local)):
            lx, ly, lz = local[k]
            pnt[0] = pos[0] + rot[0] * lx + rot[1] * ly + rot[2] * lz
            pnt[1] = pos[1] + rot[3] * lx + rot[4] * ly + rot[5] * lz
            pnt[2] = pos[2] + rot[6] * lx + rot[7] * ly + rot[8] * lz + _RAY_START_H
            gid = self._ray_gid
            dist = mujoco.mj_ray(self._model, data, pnt, _RAY_DOWN, _RAY_GROUPS, 1, body_id, gid)
            hit = int(gid[0])
            if dist < 0.0 or hit < 0 or self._model.geom_bodyid[hit] >= self._first_fuel_body:
                out[k] = math.inf
            else:
                out[k] = dist - _RAY_START_H
        return out

    def _sample_wheel_support(self, data: mujoco.MjData) -> None:
        """Fill ``_m_support``: which corners have a wheel in reach of the terrain.

        MuJoCo's contact list answers "is the robot touching something", which is not the
        question traction asks — a robot lifted off the carpet and pinned against a wall is
        touching something, and a robot bridging the BUMP crest is touching something, and
        neither has a wheel on the ground. The question is whether the terrain under each
        module reaches that module's own contact point, and that is a downward ray from it.

        This says WHICH corners can spend the friction budget. HOW BIG that budget is comes
        from the measured wheel/frame load split (``_load_share``), so a corner that is
        nominally down but carrying nothing buys nothing.

        Do not reintroduce the belly-line scan that used to infer high-centring from how deep
        the bottom face had sunk into terrain. Its scan line is 1.6x the wheelbase, so its
        ends dip below the carpet under 4 deg of nose-down and it zeroed all four corners
        against a wall; the frame's contact force answers the same question directly.
        """
        for i in range(self._n):
            bid = self._body_ids[i]
            gaps = self._terrain_gaps(
                data, bid, data.xmat[bid], data.xpos[bid], self._probe_modules, self._gaps_modules
            )
            np.clip(
                1.0 - (gaps - _TREAD_TOUCH) / _SUPPORT_TAPER,
                0.0,
                1.0,
                out=self._m_support[i],
            )

    def _normal_force(
        self, data: mujoco.MjData, body_id: int, body_z: float, up_z: float, robot: int
    ) -> float:
        """Vertical support under the CHASSIS, in newtons. Sums measured contact
        normal-force z-components on this body's NON-fuel, non-wall contacts; falls back to
        m*g*cos(tilt) when the body is resting near-level on real ground (so
        weight-transfer/slope still reduce it via measured contacts, but a flat resting
        robot always has full authority).

        This is the load the whole robot is carrying, NOT the load on its wheels: how much
        of it reaches the contact patches is ``_sample_wheel_support``'s answer and is
        applied per module in apply_substep. The two are separate because they fail
        separately — a robot bellied out on the BUMP crest is carrying its full weight on
        geometry that no wheel can reach.

        Returns 0 when the body is clearly airborne (no vertical contact and above ground)
        so a launched robot has no shove authority — this is what keeps BUMP crossings
        honest. A contact whose normal is within ``_MIN_GROUND_NZ`` of horizontal is a WALL
        and counts for nothing: a robot lifted off the carpet and pinned against the
        alliance wall by another robot is touching the field but has no vertical support and
        no traction. Before that filter this method returned a full 559 N — a full m*g of
        shove authority — for a robot parked in mid-air 0.95 m above the carpet.

        Fuel contacts are excluded ENTIRELY — from the force sum (they contribute
        grams; see __init__) and from the grounded check: a robot whose weight is on
        balls is not on its wheels, and letting ball contacts count as "grounded" is
        what powered robots up and over the DEPOT ball pile (they kept full m*g
        authority while climbing). A robot plowing a pile on carpet stays grounded via
        the body-height fallback, so plow authority is unchanged.

        The measured normal is clamped to [weight, traction_normal_ceiling * weight]:
        a hard body-on-body squeeze (two robots wedging, a robot jammed in a corner)
        spikes the measured contact normal to many kN, but the robot's WHEELS still only
        transmit ~mu * (a few * mg) of tractive force. Without the ceiling the cap would
        license the PD tracker to shove with that full spike, which — applied at the box
        centre against a base-pinned contact — is a tipping/launch moment that seeds a
        multi-body solver blow-up. The ceiling keeps the traction cap physical.

        Level gating of the floor (RobotParams.traction_level_floor): the floor applies
        only while near-level (up_z >= 0.95 default — the 15 deg BUMP ramps at cos 15 =
        0.966 keep it), and its value is m*g*up_z, the component of weight normal to the
        surface the chassis is lying on. Tilted beyond that, the cap follows the MEASURED
        heavy-contact normals, so a robot nosing up a ball pile or a depot curb loses
        drive as its weight comes off the carpet instead of powering itself over. The
        uprightness authority taper itself lives in apply_substep.

        The floor ALSO requires all four corners to have terrain in reach. Its job is to
        cover the settling case — a robot resting square on the carpet whose solver impulse
        has not built yet — and that case is exactly "every wheel is down". Without the
        gate the floor is the only thing sizing the budget whenever the measured load is
        zero, which is not the settling case but the AIRBORNE one: crossing the BUMP crest
        the two mid contacts register geometrically and carry 0 N, and the robot claimed a
        full 668 N of traction — m*g of shove with nothing under it, applied at the contact
        patches, i.e. a pitch moment on a body in free flight. `_sample_wheel_support` and
        `_load_share` between them already answer this honestly; the floor was overriding
        both.
        """
        total_nz = 0.0
        contacted = False
        if self._con_body1 is not None:
            b1 = self._con_body1
            b2 = self._con_body2
            mine = (b1 == body_id) | (b2 == body_id)
            if bool(mine.any()):
                other = np.where(b1 == body_id, b2, b1)
                heavy = mine & (other < self._first_fuel_body)
                heavy &= np.abs(self._con_nz) >= _MIN_GROUND_NZ
                if bool(heavy.any()):
                    contacted = True
                    force6 = np.zeros(6, dtype=np.float64)
                    for c in np.flatnonzero(heavy):
                        mujoco.mj_contactForce(self._model, data, int(c), force6)
                        # force6[0]: normal component in the contact frame; project onto
                        # world z via the contact normal's z component.
                        total_nz += abs(force6[0] * self._con_nz[c])

        grounded = contacted or body_z <= (self._rest_z + self._ground_tol)
        if not grounded:
            return 0.0
        # Near-level: floor at the weight component normal to the surface (a flat resting
        # robot has full traction even before the solver reports a force). Tilted: only the
        # measured vertical contact normal supports traction. Ceiling in both cases so a
        # collision-normal spike can't inflate tractive authority.
        square = bool(self._m_support[robot].min() >= 1.0)
        floor = (
            float(self._weight[robot]) * up_z
            if (up_z >= self._up_floor and square)
            else 0.0
        )
        if total_nz < floor:
            return floor
        return min(total_nz, float(self._normal_ceiling[robot]))
