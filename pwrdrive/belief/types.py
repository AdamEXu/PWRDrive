"""Wire types for the belief layer.

``DetectionBatch`` is the only thing crossing the sim/real boundary: synthesised by
``belief.sensor`` in sim, produced by ``perception.fuel_detect`` on the robot. Everything
downstream is identical code in both, so the belief layer has no sim-to-real gap.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

import numpy as np


class TargetKind(enum.IntEnum):
    """Drives the motion model: BALL is damped-CV, ROBOT undamped with large accel noise."""

    BALL = 0
    ROBOT = 1


class TrackStatus(enum.IntEnum):
    TENTATIVE = 0
    CONFIRMED = 1
    COASTING = 2  # unmeasured this cycle; predicted forward. The common case.
    DEAD = 3


@dataclass
class DetectionBatch:
    """One camera frame's detections, in the FIELD frame.

    Positions are back-projected through the ego's *estimated* pose, so pose error is a
    common-mode offset across the batch, not per-target noise.

    ``cov`` is strongly anisotropic (range error >> bearing error); an isotropic blob here
    would be the single biggest realism error available. ``t_capture`` is exposure time,
    not delivery time — the tracker retrodicts to it.
    """

    t_capture: float  # sim seconds at exposure
    camera: int  # index into the ego robot's camera array
    pos: np.ndarray  # (M, 2) float64 field-frame position
    cov: np.ndarray  # (M, 2, 2) float64 field-frame position covariance
    kind: np.ndarray  # (M,) int8 TargetKind
    # Identity is a per-DETECTION observation because that is how it arrives: a number is
    # legible for a moment, then the robot turns. Alliance colour (-> 3 candidates) and a
    # read number (-> 1) differ only in the implied likelihood, so both ride this channel.
    ident: np.ndarray | None = None  # (M,) int16 roster index, -1 unread
    ident_conf: np.ndarray | None = None  # (M,) 0..1

    @classmethod
    def empty(cls, t_capture: float, camera: int) -> DetectionBatch:
        return cls(
            t_capture=t_capture,
            camera=camera,
            pos=np.zeros((0, 2)),
            cov=np.zeros((0, 2, 2)),
            kind=np.zeros(0, dtype=np.int8),
        )

    def __len__(self) -> int:
        return int(self.pos.shape[0])


@dataclass
class FrustumReport:
    """Negative-information channel: what this frame COULD have seen, not what it did.

    A track inside a serviced frustum that produced no detection is evidence of absence;
    a track nobody looked at is not. Without that split the tracker either forgets things
    it can still see or clings to things provably gone.

    ``p_detect_fn`` returns a PROBABILITY, not a boolean. A miss at 5.5 m (detected ~15% of
    the time) is weak evidence; at 1.5 m (~82%) it is strong. Collapsing both to "visible"
    annihilates every distant track in a couple of frames.
    """

    t_capture: float
    camera: int
    # (K, 2) field-frame XY -> (K,) float: P(this frame detects a target there), 0 if
    # out of frustum, out of range, or occluded.
    p_detect_fn: object


@dataclass
class BeliefSnapshot:
    """The tracker's output at one tick — the policy's actual view of the world.

    ``conf`` = existence probability x localisation quality; ``age`` = seconds since the
    last measurement that touched the track.
    """

    t: float
    ball_pos: np.ndarray  # (B, 2)
    ball_vel: np.ndarray  # (B, 2)
    ball_conf: np.ndarray  # (B,)
    ball_age: np.ndarray  # (B,)
    robot_pos: np.ndarray  # (R, 2)
    robot_vel: np.ndarray  # (R, 2)
    robot_conf: np.ndarray  # (R,)
    robot_age: np.ndarray  # (R,)
    # (R, n_identities) belief over the roster. Survives occlusion, degrades in a scrum.
    robot_identity: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    # Diagnostics (not part of the observation; for HUD / debugging / tests).
    meta: dict = field(default_factory=dict)
