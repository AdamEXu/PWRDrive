"""Belief-layer tunables. Sensor numbers are measured, not guessed; sources noted inline."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field


class SensorConfig(BaseModel):
    """Camera detection model (sim-only). Calibrated for perception.fuel_detect.

    Monocular depth was abandoned 2026-07-29. That inverted the camera-count tradeoff:
    depth-bound, 4 cams beat 5 (66% vs 62% confident near-fuel); colour-bound, 5 beats 4
    (81% vs 85%). Studies run against the old defaults reach the wrong answer.
    """

    per_camera_hz: float = 30.0  # fuel_detect: 12 ms/frame, ~85 Hz/cam. Saturates ~5 Hz.
    latency_s: float = 0.04  # detect + back-project, no network inference

    max_range: float = 6.0  # m; ground-plane ranging is metres-per-pixel beyond this
    full_range: float = 3.0  # m; inside this p_detect is at its plateau

    p_detect_ball: float = 0.82
    p_detect_robot: float = 0.90
    frame_gate_pass_rate: float = 0.95  # motion blur / exposure transients

    # sigma_r = absrel * r. Measured 7 cm median at 1-2 m against rendered frames.
    # True error grows as r^2/(h*f); a flat relative sigma under-models past ~4 m, which
    # is why fuel_detect refuses to report beyond 6 m at all.
    depth_absrel: float = 0.06
    pixel_sigma: float = 1.5  # px
    focal_px: float = 455.3  # mean fx, robot_code.md §3
    catastrophic_rate: float = 0.01
    catastrophic_scale: float = 6.0

    # Ego pose error is COMMON MODE across a frame. Modelling it as per-target noise would
    # let the policy average it away by looking twice; in reality it cannot.
    ego_pos_sigma: float = 0.12  # m
    ego_yaw_sigma: float = 0.035  # rad
    ego_drift_tau: float = 4.0  # s, OU correlation time

    robot_occluder_radius: float = 0.6466  # bumper half-diagonal
    global_corruption_occ_frac: float = 0.35
    false_positive_per_frame: float = 0.2

    def sample(self, rng: np.random.Generator) -> SensorConfig:
        """Per-episode domain-randomised variant, so a policy cannot overfit to one
        particular badness of perception."""

        def jitter(v: float, lo: float, hi: float) -> float:
            return float(v * np.exp(rng.uniform(np.log(lo), np.log(hi))))

        return self.model_copy(
            update={
                "per_camera_hz": jitter(self.per_camera_hz, 0.6, 1.4),
                "latency_s": jitter(self.latency_s, 0.7, 1.8),
                "depth_absrel": jitter(self.depth_absrel, 0.6, 1.9),
                "p_detect_ball": float(np.clip(self.p_detect_ball * rng.uniform(0.75, 1.1), 0, 1)),
                "p_detect_robot": float(
                    np.clip(self.p_detect_robot * rng.uniform(0.85, 1.08), 0, 1)
                ),
                "frame_gate_pass_rate": float(
                    np.clip(self.frame_gate_pass_rate * rng.uniform(0.8, 1.7), 0, 1)
                ),
                "ego_pos_sigma": jitter(self.ego_pos_sigma, 0.5, 2.5),
                "catastrophic_rate": float(
                    np.clip(self.catastrophic_rate * rng.uniform(0.4, 2.5), 0, 1)
                ),
                "false_positive_per_frame": jitter(self.false_positive_per_frame, 0.3, 2.5),
            }
        )


class TrackerConfig(BaseModel):
    """Multi-target tracker. PURE — this config and the code it drives run unchanged on
    the real robot, so nothing here may reference sim ground truth."""

    # Ball = damped CV with a bounded POSITION random walk, so an unobserved ball settles
    # to a fixed point. The usual integrated-white-accel model claims a 5 s-old ball track
    # is 7 m uncertain, which makes remembering it pointless.
    ball_pos_rw: float = 0.14  # m / sqrt(s)
    ball_vel_rw: float = 0.25  # (m/s) / sqrt(s)
    ball_vel_tau: float = 0.9  # s, carpet drag
    # Robot = undamped CV at its real 4 m/s^2 envelope, so it keeps extrapolating and
    # decays fast. Both behaviours come from the motion model, not a tuned decay curve.
    robot_accel_sigma: float = 4.0
    robot_vel_tau: float = 1e6

    gate_mahalanobis: float = 3.5
    ambiguity_radius: float = 0.35  # m; >1 candidate this close => association unsure

    p_exist_init: float = 0.45
    p_exist_hit_gain: float = 0.55
    p_exist_floor: float = 0.02
    p_exist_ambiguity_penalty: float = 0.8

    confirm_hits: int = 2
    # Must scale to camera revisit, not a round number. At 1.8 Hz/cam with ~0.28 detection
    # chance per opportunity, two hits take ~4 s; a 1 s window killed every track before it
    # could confirm and the tracker silently reported an empty world.
    tentative_max_age_s: float = 5.0
    max_coast_s: float = 12.0
    max_coast_robot_s: float = 3.0
    prune_confidence: float = 0.04
    conf_ref_sigma: float = 0.5  # m; scale at which position error changes what you'd do

    # Closed-set 6-way identity (FMS gives the roster), not open-set re-ID.
    n_identities: int = 6
    identity_forget_tau: float = 25.0  # s; decays because the ASSOCIATION may be wrong
    # Occlusion does not destroy identity; ambiguous association does. This is where the
    # confidence gets spent.
    identity_swap_radius: float = 1.2  # m
    identity_swap_gain: float = 0.35  # per second, at zero separation

    max_ball_tracks: int = 220  # << pool_size 504: you never track the whole field
    max_robot_tracks: int = 8


class EncoderConfig(BaseModel):
    """Ground-truth-free packing of a BeliefSnapshot into a flat observation vector."""

    top_k_balls: int = 12  # nearest-K by distance; sorted => permutation invariant
    grid_nx: int = 17  # ~1 m cells over the 16.54 m field length
    grid_ny: int = 8  # ~1 m cells over the 8.07 m field width
    max_robot_slots: int = 5  # 2 ally + 3 opponent
    # Canonicalise to blue-origin: mirror the field for a red-alliance ego so the policy
    # only ever learns one side. robot_code.md §2 does exactly this (FIELD_LENGTH - x).
    canonicalise_alliance: bool = True
    # Normalisation scales (keep observations ~unit-variance).
    pos_scale: float = 8.0  # m
    vel_scale: float = 4.0  # m/s
    age_scale: float = 3.0  # s
    # Detections beyond this far outside the field are dropped. Field geometry is known
    # exactly, so a ghost behind the wall is noise the policy should never have to reason
    # about — and rear-camera false positives at 6 m land there routinely.
    off_field_margin: float = 0.5


class BeliefConfig(BaseModel):
    sensor: SensorConfig = Field(default_factory=SensorConfig)
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    encoder: EncoderConfig = Field(default_factory=EncoderConfig)
