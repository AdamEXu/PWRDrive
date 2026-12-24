"""Belief layer: ground-truth sim state -> noisy detections -> tracked belief -> observation.

The package exists to answer one question honestly: what does the robot actually KNOW?

``sensor`` is the only sim-only piece. ``tracker`` and ``encode`` run identically against
real detections on the robot, so a policy trained here inherits no belief-layer sim-to-real
gap — only the (explicit, domain-randomised) sensor gap.

Calibrated against docs/depth_calibration_report.md: ~1.8 Hz per camera round-robin,
~143 ms latency, ~18% AbsRel along-ray depth error against ~0.2 deg bearing error.
"""

from pwrdrive.belief.config import (
    BeliefConfig,
    EncoderConfig,
    SensorConfig,
    TrackerConfig,
)
from pwrdrive.belief.encode import EgoState, MatchObs, ObservationEncoder
from pwrdrive.belief.pipeline import BeliefPipeline, adapt_state
from pwrdrive.belief.sensor import CameraSensorModel
from pwrdrive.belief.tracker import MultiTargetTracker
from pwrdrive.belief.types import (
    BeliefSnapshot,
    DetectionBatch,
    FrustumReport,
    TargetKind,
    TrackStatus,
)

__all__ = [
    "BeliefConfig",
    "BeliefPipeline",
    "BeliefSnapshot",
    "CameraSensorModel",
    "DetectionBatch",
    "EgoState",
    "EncoderConfig",
    "FrustumReport",
    "MatchObs",
    "MultiTargetTracker",
    "ObservationEncoder",
    "SensorConfig",
    "TargetKind",
    "TrackStatus",
    "TrackerConfig",
    "adapt_state",
]
