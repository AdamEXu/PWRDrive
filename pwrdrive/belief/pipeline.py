"""Sensor -> tracker -> encoder, wired together for one ego robot.

This is what an RL env instantiates per agent. It deliberately takes raw arrays rather
than a ``core.sim.State``: the belief package must stay importable (and runnable) without
mujoco so that the same tracker can be dropped onto the robot, and so the fast kinematic
env can use it without dragging the physics engine in. ``adapt_state`` is the one-line
bridge for callers that DO have a State.
"""

from __future__ import annotations

import numpy as np

from pwrdrive.belief.config import BeliefConfig
from pwrdrive.belief.encode import EgoState, MatchObs, ObservationEncoder
from pwrdrive.belief.sensor import CameraSensorModel
from pwrdrive.belief.tracker import MultiTargetTracker
from pwrdrive.belief.types import BeliefSnapshot, DetectionBatch, TargetKind


def adapt_state(state, in_play_value: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``core.sim.State`` -> the four arrays the pipeline needs.

    ``in_play_value`` is ``FuelState.IN_PLAY``; passed in rather than imported so this
    module stays free of the mujoco-backed core package.
    """
    return (
        state.robot_pose,
        state.robot_z,
        state.fuel_pos,
        state.fuel_state == in_play_value,
    )


class BeliefPipeline:
    """One agent's perception -> belief -> observation chain.

    ``step`` is called every control tick. Most ticks it only advances the filter (no
    camera is serviced), which is exactly the regime the policy will live in: at 1.8 Hz
    per camera against a 50 Hz tick, roughly six ticks in seven carry no new information
    at all and the belief is pure extrapolation.
    """

    def __init__(
        self,
        ego: int,
        field_length: float,
        field_width: float,
        config: BeliefConfig | None = None,
        n_levers: int = 1,
        randomise: np.random.Generator | None = None,
    ) -> None:
        cfg = config or BeliefConfig()
        sensor_cfg = cfg.sensor.sample(randomise) if randomise is not None else cfg.sensor
        self.config = cfg
        self.sensor_config = sensor_cfg
        self.ego = ego
        self.field_length = field_length
        self.field_width = field_width
        self.sensor = CameraSensorModel(ego=ego, config=sensor_cfg)
        self.tracker = MultiTargetTracker(cfg.tracker)
        self.encoder = ObservationEncoder(
            field_length=field_length,
            field_width=field_width,
            config=cfg.encoder,
            n_levers=n_levers,
        )
        self.obs_size = self.encoder.size

    def reset(self, t: float = 0.0) -> None:
        self.sensor.reset(t)
        self.tracker.reset(t)

    def step(
        self,
        t: float,
        dt: float,
        robot_pose: np.ndarray,
        robot_z: np.ndarray,
        fuel_pos: np.ndarray,
        fuel_in_play: np.ndarray,
        rng: np.random.Generator,
    ) -> BeliefSnapshot:
        frames = self.sensor.observe(
            t=t,
            dt=dt,
            robot_pose=robot_pose,
            robot_z=robot_z,
            fuel_pos=fuel_pos,
            fuel_visible=fuel_in_play,
            rng=rng,
        )
        if not frames:
            self.tracker.step(max(0.0, t - self.sensor_config.latency_s))
        else:
            for batch, frustum in frames:
                self.tracker.update(self._drop_off_field(batch), frustum)
        return self.tracker.snapshot(t)

    def _drop_off_field(self, batch: DetectionBatch) -> DetectionBatch:
        """Discard detections outside the field. Field geometry is known exactly on the
        real robot, so a track behind the wall is noise nobody has to reason about — and
        false positives at 6 m from a rear camera land there routinely."""
        if batch.pos.shape[0] == 0:
            return batch
        m = self.config.encoder.off_field_margin
        keep = (
            (batch.pos[:, 0] > -m)
            & (batch.pos[:, 0] < self.field_length + m)
            & (batch.pos[:, 1] > -m)
            & (batch.pos[:, 1] < self.field_width + m)
        )
        if keep.all():
            return batch
        return DetectionBatch(
            t_capture=batch.t_capture,
            camera=batch.camera,
            pos=batch.pos[keep],
            cov=batch.cov[keep],
            kind=batch.kind[keep],
            ident=None if batch.ident is None else batch.ident[keep],
            ident_conf=None if batch.ident_conf is None else batch.ident_conf[keep],
        )

    def notify_intake(self, mouth_center: np.ndarray, radius: float = 0.35) -> None:
        """Tell the belief a ball left the floor at the ego's intake mouth.

        Legitimate self-knowledge: the robot's own path occupancy is sensed onboard. Skip
        it and the policy sees a phantom ball parked permanently under its own bumper,
        which it will happily drive circles around.
        """
        self.tracker.suppress_region(mouth_center, radius, int(TargetKind.BALL))

    def encode(
        self,
        snapshot: BeliefSnapshot,
        ego_state: EgoState,
        match: MatchObs,
        levers: np.ndarray,
        is_red: bool,
    ) -> np.ndarray:
        return self.encoder.encode(
            snapshot=snapshot,
            ego=ego_state,
            match=match,
            levers=levers,
            is_red=is_red,
        )
