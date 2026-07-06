"""Swerve motion model (DESIGN §3.5).

Field-relative chassis command (vx, vy, omega) -> command envelope (vel limit +
anti-windup clamp of the slew TARGET's lead over the measured velocity +
asymmetric accel/decel slew + latency queue) -> velocity-tracking PD forces in the body
frame applied via
xfrc_applied -> traction cap: planar force magnitude clamped to mu*N (N from current
NON-fuel contact normal forces, floored at m*g only while near-level, ceilinged at
traction_normal_ceiling*m*g); yaw torque clamped via the module lever arm. Command
execution and wheel authority taper with uprightness — a tipping robot stops driving
and a tipped one brakes on a frame-drag surrogate (see _normal_force/apply_substep).

Individual steer/drive motors are not simulated (holonomic swerve); contact fidelity
comes from the rigid body. Pure: mujoco + numpy + config only.
"""

from __future__ import annotations

from collections import deque

import mujoco
import numpy as np

from pwrdrive.config.models import Config, RobotParams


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


class SwerveDrivetrain:
    """Per-Sim drivetrain controller for all robots. Holds the command-latency queues
    and applies traction-capped forces each physics substep. Stateful across substeps
    within a Sim (the latency queue and the accel-limited command carry over)."""

    def __init__(self, model: mujoco.MjModel, config: Config, num_robots: int):
        self._model = model
        self._config = config
        self._rp: RobotParams = config.robot_params
        self._n = num_robots

        # Cached ids per robot: free-joint qvel address + body id (for xfrc_applied).
        self._body_ids: list[int] = []
        self._dof_adr: list[int] = []
        for i in range(num_robots):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"robot{i}")
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"robot{i}_free")
            self._body_ids.append(bid)
            self._dof_adr.append(int(model.jnt_dofadr[jid]))

        # Command-latency queue (DESIGN §3.5, default 1 tick). One queue per robot; each
        # entry is the field-relative (vx, vy, omega) command for a control tick.
        depth = max(self._rp.command_latency_ticks, 0)
        self._cmd_queue: list[deque[np.ndarray]] = [
            deque([np.zeros(3)] * depth, maxlen=depth + 1) if depth > 0 else deque(maxlen=1)
            for _ in range(num_robots)
        ]
        # Accel-limited commanded velocity carried across ticks (per robot): (vx, vy, w).
        self._cmd_vel = np.zeros((num_robots, 3))

        g = float(-model.opt.gravity[2])
        self._weight = self._rp.mass * g  # N, fallback normal force when grounded
        # Ceiling on the traction-cap normal force (x weight): transient collision
        # normal-force spikes must not inflate the robot's tractive-force authority
        # (see RobotParams.traction_normal_ceiling and _normal_force).
        self._normal_ceiling = self._rp.traction_normal_ceiling * self._weight
        # Fuel bodies (build step 2) are skipped in the normal-force scan: a 0.215 kg
        # ball adds grams to a 57 kg robot's normal force, but a robot plowing a pile
        # touches dozens of balls and per-contact force queries are C-call expensive.
        fuel0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fuel0")
        self._first_fuel_body = fuel0 if fuel0 >= 0 else np.iinfo(np.int32).max
        # Per-substep contact scan cache (filled at the top of apply_substep).
        self._con_body1: np.ndarray | None = None
        self._con_body2: np.ndarray | None = None
        self._con_nz: np.ndarray | None = None
        # Resting body-center height (box half-height); used for a robust grounded check
        # so a robot sitting flat on carpet always has traction even before the contact
        # solver reports a measurable normal force.
        self._rest_z = self._rp.robot_height / 2.0
        self._ground_tol = 0.03  # m above rest counts as grounded
        # Uprightness gating (see RobotParams). Precomputed taper endpoints.
        self._up_floor = self._rp.traction_level_floor
        self._up_full = self._rp.traction_upright_full
        self._up_zero = self._rp.traction_upright_zero
        self._tipped_drag = self._rp.tipped_drag_mu * self._weight  # N, brake-only cap

    def reset(self) -> None:
        depth = max(self._rp.command_latency_ticks, 0)
        for q in self._cmd_queue:
            q.clear()
            for _ in range(depth):
                q.append(np.zeros(3))
        self._cmd_vel[:] = 0.0

    def _enqueue(self, robot: int, raw_cmd: np.ndarray) -> np.ndarray:
        """Push this tick's raw field-relative command through the latency queue and
        return the command to actually apply this tick."""
        q = self._cmd_queue[robot]
        depth = max(self._rp.command_latency_ticks, 0)
        if depth == 0:
            return raw_cmd
        q.append(raw_cmd.copy())
        # The effective command is the oldest queued command (delayed by `depth` ticks).
        return q[0]

    def begin_tick(self, controls_cmd: np.ndarray) -> np.ndarray:
        """Advance the latency queue once per control tick (not per substep). Returns the
        (N, 3) array of effective field-relative commands to apply this tick.

        controls_cmd: (N, 3) field-relative (vx, vy, omega)."""
        effective = np.zeros((self._n, 3))
        for i in range(self._n):
            effective[i] = self._enqueue(i, controls_cmd[i])
        return effective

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

        # Clamp target to velocity envelope.
        tgt = target.copy()
        speed = float(np.hypot(tgt[0], tgt[1]))
        if speed > rp.max_vel:
            tgt[:2] *= rp.max_vel / speed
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
        rp = self._rp
        gains = rp.gains

        # Vectorized once-per-substep contact scan (the per-robot Python loop over all
        # contacts was O(ncon * N) — untenable with a 504-ball pool).
        ncon = data.ncon
        if ncon > 0:
            geom1 = data.contact.geom1[:ncon]
            geom2 = data.contact.geom2[:ncon]
            self._con_body1 = self._model.geom_bodyid[geom1]
            self._con_body2 = self._model.geom_bodyid[geom2]
            self._con_nz = data.contact.frame[:ncon, 2]
        else:
            self._con_body1 = self._con_body2 = self._con_nz = None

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

            # Velocity-tracking PD in the field (world) frame -> planar force. The
            # target is authority-scaled: at authority 0 this tracks zero velocity,
            # i.e. pure braking (a dragging, tipped chassis), never propulsion.
            v_err = authority * cmd[:2] - vel_world
            force_xy = gains.kp_linear * v_err  # (kd on accel omitted; kd=0 default)

            # Yaw: torque about z tracking commanded omega.
            w_err = authority * cmd[2] - omega
            torque_z = gains.kp_angular * w_err

            # --- Traction cap (DESIGN §3.5 item 1) -------------------------------
            body_z = float(data.xpos[bid, 2])
            normal = self._normal_force(data, bid, body_z, up_z)
            cap = rp.wheel_cof * normal * rp.traction_cap_scale * authority
            if normal > 0.0 and authority < 1.0:
                # Grounded but (partially) off the wheels: frame/bumper drag on carpet
                # replaces wheel grip. It is folded into the force cap; the PD target
                # scaling above guarantees the residual force only brakes.
                cap += (1.0 - authority) * self._tipped_drag
            fmag = float(np.hypot(force_xy[0], force_xy[1]))
            if fmag > cap and fmag > 0.0:
                force_xy *= cap / fmag
            # Yaw torque cap: cap force acting at the module lever arm.
            torque_cap = cap * rp.module_lever_arm
            torque_z = float(np.clip(torque_z, -torque_cap, torque_cap))

            data.xfrc_applied[bid, 0] = force_xy[0]
            data.xfrc_applied[bid, 1] = force_xy[1]
            data.xfrc_applied[bid, 2] = 0.0
            data.xfrc_applied[bid, 3] = 0.0
            data.xfrc_applied[bid, 4] = 0.0
            data.xfrc_applied[bid, 5] = torque_z

    def _normal_force(
        self, data: mujoco.MjData, body_id: int, body_z: float, up_z: float = 1.0
    ) -> float:
        """Effective normal force for the traction cap. Sums measured contact
        normal-force z-components on this body's NON-fuel contacts; falls back to m*g
        when the body is resting near-level on real ground (so weight-transfer/slope
        still reduce it via measured contacts, but a flat resting robot always has full
        authority).

        Returns 0 when the body is clearly airborne (no heavy contact and above ground)
        so a launched robot has no shove authority — this is what keeps BUMP crossings
        honest.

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

        Level gating of the floor (RobotParams.traction_level_floor): the m*g floor
        applies only while near-level (up_z >= 0.95 default — the 15 deg BUMP ramps at
        cos 15 = 0.966 keep it). Tilted beyond that, the cap follows the MEASURED
        heavy-contact normals, so a robot nosing up a ball pile or a depot curb loses
        drive as its weight comes off the carpet instead of powering itself over. The
        uprightness authority taper itself lives in apply_substep.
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
        # Near-level: floor at weight (a flat robot has full traction). Tilted: only the
        # measured heavy-contact normal supports traction. Ceiling in both cases so a
        # collision-normal spike can't inflate tractive authority.
        if total_nz <= self._weight:
            return self._weight if up_z >= self._up_floor else total_nz
        return min(total_nz, self._normal_ceiling)
