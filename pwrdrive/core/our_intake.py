"""Our robot's intake: a driven compliant roller over the ball, side plates, and one lane inside.

The roller and the plates act on a ball only while they touch it, with forces a spring, Coulomb
friction and the roller's motor allow, and the robot takes the reaction. A ball enters the lane once
the roller holds it against the bumper within the throat; from then on it is carried
(IntakeSystem.place_carried) from the very place it was taken at.

Purity: mujoco + numpy + config only.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from pwrdrive.config.models import Config, OurIntakeConfig
from pwrdrive.core.fuel import FuelState, FuelSystem
from pwrdrive.core.model import our_roller_pose

NEAR = 1.0  # m, from the robot's centre: balls farther off cannot reach the mouth within a tick
SOLID_SPHERE = 0.4


@dataclass
class Mouth:
    """The balls at the mouth, in the robot's frame."""

    ids: np.ndarray
    pos: np.ndarray
    vel: np.ndarray
    gripped: np.ndarray


class OurIntake:
    def __init__(self, config: Config, fuel: FuelSystem, robot: int = 0):
        self.c: OurIntakeConfig = config.our_intake
        self.robot = robot
        self._fuel = fuel
        self._r = config.fuel.diameter / 2.0
        self._m = config.fuel.mass
        self._box_hz = config.robot_params.robot_height / 2.0
        inertia = SOLID_SPHERE * self._m * self._r**2
        self._m_contact = 1.0 / (1.0 / self._m + self._r**2 / inertia)
        model = fuel.model
        self._body = int(model.body(f"robot{self.robot}").id)
        joint = model.joint(f"robot{self.robot}_free")
        self._q, self._v = int(joint.qposadr[0]), int(joint.dofadr[0])
        self.speed = 0.0
        self._drive = 0.0
        self._wrist_u = 0.0
        self._pushed: np.ndarray = np.zeros(0, dtype=np.int64)
        self._near: np.ndarray = np.zeros(0, dtype=np.int64)
        self.offset: dict[int, np.ndarray] = {}

    def reset(self) -> None:
        self.speed = self._drive = 0.0
        self._pushed = self._near = np.zeros(0, dtype=np.int64)
        self.offset.clear()

    def command(self, data: mujoco.MjData, drive: float, wrist_u: float) -> None:
        """Once per tick, before the substeps. `drive`: 1 in, -1 out, 0 braked."""
        self._drive, self._wrist_u = drive, wrist_u
        gap = self._fuel.positions(data) - data.qpos[self._q : self._q + 3]
        close = (np.abs(gap) < NEAR).all(axis=1) & (self._fuel.state == FuelState.IN_PLAY)
        self._near = np.flatnonzero(close)

    def frame(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, data.qpos[self._q + 3 : self._q + 7])
        return data.qpos[self._q : self._q + 3].copy(), rot.reshape(3, 3)

    def _spin_up(self, load: float, dt: float) -> None:
        c = self.c
        want = self._drive * (c.surface_speed if self._drive >= 0.0 else c.reverse_speed)
        push = np.clip(c.roller_mass * (want - self.speed) / dt, -c.roller_force, c.roller_force)
        self.speed += (push - load) * dt / c.roller_mass

    def let_go(self, data: mujoco.MjData) -> None:
        """Take back the last substep's forces on the balls. Every robot's, before any adds its new
        ones: two rollers may hold the same ball."""
        if len(self._pushed):
            data.xfrc_applied[self._pushed] = 0.0
            self._pushed = self._pushed[:0]

    def apply_substep(self, data: mujoco.MjData, dt: float) -> None:
        """Add the roller's and the plates' forces to `xfrc_applied`, after the drivetrain's."""
        fuel, c = self._fuel, self.c
        ids = self._near
        if not len(ids):
            self._spin_up(0.0, dt)
            return
        p0, rot = self.frame(data)
        pos = (fuel.positions(data)[ids] - p0) @ rot
        close = (pos[:, 0] > 0.3) & (pos[:, 0] < 0.8) & (np.abs(pos[:, 1]) < c.half_width + 0.12)
        ids, pos = ids[close], pos[close]
        if not len(ids):
            self._spin_up(0.0, dt)
            return
        base_v = rot.T @ data.qvel[self._v : self._v + 3]
        base_w = data.qvel[self._v + 3 : self._v + 6]
        dofs = np.array([fuel.dof_slice(int(b)).start for b in ids])
        vel = data.qvel[dofs[:, None] + np.arange(3)] @ rot
        spin = np.empty_like(vel)
        for k, b in enumerate(ids):
            q = fuel.qpos_slice(int(b)).start + 3
            world = np.zeros(3)
            mujoco.mju_rotVecQuat(world, data.qvel[dofs[k] + 3 : dofs[k] + 6], data.qpos[q : q + 4])
            spin[k] = world @ rot

        force, torque = np.zeros_like(pos), np.zeros_like(pos)
        load = 0.0

        centre, axis = our_roller_pose(c, self._wrist_u, self._box_hz)
        along = np.clip((pos - centre) @ axis, -c.half_width, c.half_width)
        out = pos - centre - along[:, None] * axis
        dist = np.linalg.norm(out, axis=1)
        n = out / np.maximum(dist, 1e-9)[:, None]
        deep = c.roller_radius + self._r - dist
        hit = deep > 0.0
        if hit.any():
            at = pos - self._r * n
            body = base_v + np.cross(base_w, at)
            wheel = np.cross(axis, n)
            side = np.clip(-pos[:, 1] / c.centring_band, -1.0, 1.0)
            surface = body + self.speed * (wheel + c.centring * side[:, None] * axis)
            skin = vel + np.cross(spin, -self._r * n)
            closing = ((vel - body) * n).sum(axis=1)
            press = np.where(hit, np.maximum(c.stiffness * deep - c.damping * closing, 0.0), 0.0)
            slip = surface - skin
            slip -= (slip * n).sum(axis=1)[:, None] * n
            rate = np.linalg.norm(slip, axis=1)
            grip = np.minimum(c.friction * press, 0.5 * self._m_contact * rate / dt)
            drag = grip[:, None] * slip / np.maximum(rate, 1e-9)[:, None]
            force += press[:, None] * n + drag
            torque += np.cross(-self._r * n, drag)
            load = float((drag * wheel).sum())

        for y in (-c.half_width, c.half_width):
            near = np.column_stack([np.clip(pos[:, 0], c.plate_x[0], c.plate_x[1]),
                                    np.full(len(pos), y)])  # fmt: skip
            gap = pos[:, :2] - near
            d = np.linalg.norm(gap, axis=1)
            deep = c.plate_radius + self._r - d
            m = gap / np.maximum(d, 1e-9)[:, None]
            low = pos[:, 2] < centre[2] + c.roller_radius + self._r
            closing = ((vel - base_v)[:, :2] * m).sum(axis=1)
            press = np.maximum(c.plate_stiffness * deep - c.damping * closing, 0.0)
            force[:, :2] += np.where((deep > 0.0) & low, press, 0.0)[:, None] * m

        self._spin_up(load, dt)
        push = np.abs(force).sum(axis=1) > 0.0
        if not push.any():
            return
        bodies = fuel.ball_bodies[ids[push]]
        data.xfrc_applied[bodies, :3] += force[push] @ rot.T
        data.xfrc_applied[bodies, 3:] += torque[push] @ rot.T
        self._pushed = bodies
        com = data.xipos[self._body] - p0
        arm = pos[push] - com @ rot
        data.xfrc_applied[self._body, :3] -= rot @ force[push].sum(axis=0)
        moment = np.cross(arm, force[push]).sum(axis=0) + torque[push].sum(axis=0)
        data.xfrc_applied[self._body, 3:] -= rot @ moment

    def mouth(self, data: mujoco.MjData) -> Mouth:
        """The balls between the plates, and which of them the roller holds against the bumper."""
        c, fuel = self.c, self._fuel
        p0, rot = self.frame(data)
        ids = np.flatnonzero(fuel.state == FuelState.IN_PLAY)
        pos = (fuel.positions(data)[ids] - p0) @ rot
        keep = (pos[:, 0] > 0.3) & (pos[:, 0] < 0.8) & (np.abs(pos[:, 1]) < c.half_width)
        ids, pos = ids[keep], pos[keep]
        base_v = data.qvel[self._v : self._v + 3]
        vel = (fuel.velocities(data)[ids] - base_v) @ rot
        centre, axis = our_roller_pose(c, self._wrist_u, self._box_hz)
        off = pos - centre
        off -= np.clip(off @ axis, -c.half_width, c.half_width)[:, None] * axis
        gripped = np.linalg.norm(off, axis=1) < c.roller_radius + self._r
        gripped &= (pos[:, 0] < c.throat_x) & (np.abs(pos[:, 1]) < c.throat_half)
        gripped &= np.linalg.norm(vel[:, :2], axis=1) < c.grip_speed
        return Mouth(ids, pos, vel, gripped)
