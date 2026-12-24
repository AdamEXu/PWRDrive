"""BeliefSnapshot (+ match state + levers) -> flat observation vector.

Three decisions worth stating, because they are the ones that would be annoying to
change later:

*Fuel is encoded twice, at two resolutions.* A top-K nearest list gives the policy the
precision it needs for the ball it is about to eat; a coarse confidence-weighted
occupancy grid gives it the global picture (where the field is dense, where it is picked
clean) that a top-K list structurally cannot. Flattening all 504 pool slots instead would
be 2000 permutation-sensitive dimensions of mostly-irrelevant fuel.

*Top-K is distance-sorted*, which buys permutation invariance for free. The alternative —
an attention/DeepSets encoder over the track set — is better in principle and worth doing
if the sorted list plateaus, but it is not where the first 10x is.

*Everything is canonicalised to blue.* A red-alliance ego gets the field mirrored
(``FIELD_LENGTH - x``, y unchanged) exactly as robot_code.md §2 does on the real robot, so
the policy only ever learns one side of the field and every sample trains both.

Confidence and age are fed as explicit per-target features. Age matters independently of
confidence: two tracks can share a confidence for different reasons (one freshly seen but
far away, one close but stale) and they warrant different behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pwrdrive.belief.config import EncoderConfig
from pwrdrive.belief.types import BeliefSnapshot

_N_MATCH_STATES = 4  # PRE / AUTO / TELEOP / POST
_N_SHIFTS = 5  # 0 (none) + SHIFT1..4
_N_HUB = 5  # HubStatus: NONE / BOTH / ACTIVE / WARNING / INACTIVE
_ROBOT_FEATS = 8  # dx, dy, dvx, dvy, conf, age, valid, is_ally
_BALL_FEATS = 5  # dx, dy, dist, conf, age


@dataclass
class EgoState:
    """The ego's own state — known onboard to good precision (odometry + EKF), so it is
    NOT routed through the belief layer. This is the part of the observation the robot
    genuinely does know."""

    pose: np.ndarray  # (3,) x, y, yaw
    vel: np.ndarray  # (3,) vx, vy, omega (field-relative)
    path_count: int  # balls in the flow-through path
    path_capacity: int
    intake_down: bool


@dataclass
class MatchObs:
    """Slice of core.sim.MatchStateBlock the policy needs, already alliance-resolved."""

    clock: float  # seconds remaining
    match_state: int
    shift: int
    own_hub_status: int
    opp_hub_status: int
    own_points: int
    opp_points: int


class ObservationEncoder:
    """Fixed-width encoder. ``layout`` names every slice so a debugging HUD (or a
    gradient-attribution pass) can say which dimension is which without guessing."""

    def __init__(
        self,
        field_length: float,
        field_width: float,
        config: EncoderConfig | None = None,
        n_levers: int = 1,
    ) -> None:
        self._c = config or EncoderConfig()
        self._L = field_length
        self._W = field_width
        self._n_levers = n_levers
        self.layout = self._build_layout()
        self.size = sum(n for _, n in self.layout)

    def _build_layout(self) -> list[tuple[str, int]]:
        c = self._c
        return [
            ("ego", 8),
            ("match", 2 + _N_MATCH_STATES + _N_SHIFTS + 2 * _N_HUB),
            ("levers", self._n_levers),
            ("robots", c.max_robot_slots * _ROBOT_FEATS),
            ("balls_topk", c.top_k_balls * _BALL_FEATS),
            ("ball_grid", c.grid_nx * c.grid_ny),
        ]

    # -- alliance canonicalisation ------------------------------------------------------

    def _mirror_xy(self, xy: np.ndarray) -> np.ndarray:
        out = np.array(xy, dtype=float, copy=True)
        if out.size:
            out[..., 0] = self._L - out[..., 0]
        return out

    def _mirror_vec(self, v: np.ndarray) -> np.ndarray:
        out = np.array(v, dtype=float, copy=True)
        if out.size:
            out[..., 0] = -out[..., 0]
        return out

    # -- main entry point ---------------------------------------------------------------

    def encode(
        self,
        snapshot: BeliefSnapshot,
        ego: EgoState,
        match: MatchObs,
        levers: np.ndarray,
        is_red: bool,
        ally_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Pack one observation. ``ally_mask`` marks which robot tracks the ego believes
        are allies — on the real robot that comes from alliance-side priors and bumper
        colour, so it is a BELIEF, not a lookup. Pass None to mark every tracked robot
        unknown-affiliation (all zeros), which is the honest default until a bumper-colour
        classifier exists.
        """
        c = self._c
        mirror = self._c.canonicalise_alliance and is_red

        ego_xy = ego.pose[:2]
        ego_yaw = float(ego.pose[2])
        ego_v = ego.vel[:2]
        if mirror:
            ego_xy = self._mirror_xy(ego_xy)
            ego_yaw = np.pi - ego_yaw
            ego_v = self._mirror_vec(ego_v)

        parts: list[np.ndarray] = []

        # --- ego ------------------------------------------------------------------------
        parts.append(
            np.array(
                [
                    ego_xy[0] / self._L,
                    ego_xy[1] / self._W,
                    np.cos(ego_yaw),
                    np.sin(ego_yaw),
                    ego_v[0] / c.vel_scale,
                    ego_v[1] / c.vel_scale,
                    float(ego.vel[2]) / np.pi,
                    ego.path_count / max(1, ego.path_capacity),
                ]
            )
        )

        # --- match ----------------------------------------------------------------------
        m = np.zeros(2 + _N_MATCH_STATES + _N_SHIFTS + 2 * _N_HUB)
        m[0] = np.clip(match.clock / 160.0, 0.0, 1.0)
        m[1] = np.tanh((match.own_points - match.opp_points) / 30.0)
        off = 2
        m[off + int(np.clip(match.match_state, 0, _N_MATCH_STATES - 1))] = 1.0
        off += _N_MATCH_STATES
        m[off + int(np.clip(match.shift, 0, _N_SHIFTS - 1))] = 1.0
        off += _N_SHIFTS
        m[off + int(np.clip(match.own_hub_status, 0, _N_HUB - 1))] = 1.0
        off += _N_HUB
        m[off + int(np.clip(match.opp_hub_status, 0, _N_HUB - 1))] = 1.0
        parts.append(m)

        # --- levers ------------------------------------------------------------------------
        lv = np.zeros(self._n_levers)
        lv[: min(self._n_levers, np.size(levers))] = np.asarray(levers, dtype=float).ravel()[
            : self._n_levers
        ]
        parts.append(lv)

        # --- robot tracks (ego-relative) ---------------------------------------------------
        parts.append(self._encode_robots(snapshot, ego_xy, mirror, ally_mask))

        # --- fuel ---------------------------------------------------------------------------
        ball_xy = snapshot.ball_pos
        if mirror:
            ball_xy = self._mirror_xy(ball_xy)
        parts.append(self._encode_topk(ball_xy, snapshot.ball_conf, snapshot.ball_age, ego_xy))
        parts.append(self._encode_grid(ball_xy, snapshot.ball_conf))

        return np.concatenate(parts).astype(np.float32)

    def _encode_robots(
        self,
        snap: BeliefSnapshot,
        ego_xy: np.ndarray,
        mirror: bool,
        ally_mask: np.ndarray | None,
    ) -> np.ndarray:
        c = self._c
        out = np.zeros((c.max_robot_slots, _ROBOT_FEATS))
        n = int(snap.robot_pos.shape[0])
        if n == 0:
            return out.ravel()
        pos = self._mirror_xy(snap.robot_pos) if mirror else snap.robot_pos
        vel = self._mirror_vec(snap.robot_vel) if mirror else snap.robot_vel
        rel = pos - ego_xy
        # Fill slots by descending confidence: with more tracks than slots (false
        # positives, ghosts) the ones you are surest about are the ones worth reporting.
        order = np.argsort(-snap.robot_conf)[: c.max_robot_slots]
        for slot, i in enumerate(order):
            out[slot] = [
                rel[i, 0] / c.pos_scale,
                rel[i, 1] / c.pos_scale,
                vel[i, 0] / c.vel_scale,
                vel[i, 1] / c.vel_scale,
                snap.robot_conf[i],
                np.tanh(snap.robot_age[i] / c.age_scale),
                1.0,
                float(ally_mask[i]) if ally_mask is not None else 0.0,
            ]
        return out.ravel()

    def _encode_topk(
        self, xy: np.ndarray, conf: np.ndarray, age: np.ndarray, ego_xy: np.ndarray
    ) -> np.ndarray:
        c = self._c
        out = np.zeros((c.top_k_balls, _BALL_FEATS))
        if xy.shape[0] == 0:
            return out.ravel()
        rel = xy - ego_xy
        dist = np.linalg.norm(rel, axis=1)
        # Rank by distance discounted by confidence: a confident ball 3 m away is worth
        # more attention than a 0.1-confidence ghost at 1 m, and plain distance sorting
        # would let clutter crowd the real fuel out of the top-K entirely.
        score = dist / np.maximum(conf, 1e-3) ** 0.5
        order = np.argsort(score)[: c.top_k_balls]
        for slot, i in enumerate(order):
            out[slot] = [
                rel[i, 0] / c.pos_scale,
                rel[i, 1] / c.pos_scale,
                np.tanh(dist[i] / c.pos_scale),
                conf[i],
                np.tanh(age[i] / c.age_scale),
            ]
        return out.ravel()

    def _encode_grid(self, xy: np.ndarray, conf: np.ndarray) -> np.ndarray:
        c = self._c
        grid = np.zeros((c.grid_ny, c.grid_nx))
        if xy.shape[0] == 0:
            return grid.ravel()
        gx = np.clip((xy[:, 0] / self._L * c.grid_nx).astype(int), 0, c.grid_nx - 1)
        gy = np.clip((xy[:, 1] / self._W * c.grid_ny).astype(int), 0, c.grid_ny - 1)
        np.add.at(grid, (gy, gx), conf)
        # Squash: the policy cares about "is there fuel here" far more than about exact
        # counts, and an unsquashed depot cell would dominate the input scale.
        return np.tanh(grid / 3.0).ravel()
