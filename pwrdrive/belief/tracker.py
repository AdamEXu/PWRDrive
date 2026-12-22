"""Multi-target tracker: DetectionBatch -> BeliefSnapshot.

Sim/real shared core: no ground truth, no mujoco, detections only.

Confidence is derived (p_exist x localisation quality), never a tuned half-life, so the
ball/robot decay difference falls out of the motion model alone.
"""

from __future__ import annotations

import numpy as np

from pwrdrive.belief.config import TrackerConfig
from pwrdrive.belief.types import (
    BeliefSnapshot,
    DetectionBatch,
    FrustumReport,
    TargetKind,
)

_NDIM = 4  # [x, y, vx, vy]


def _inv2x2(m: np.ndarray) -> np.ndarray:
    """Batched (...,2,2) inverse; clamps a singular determinant instead of raising."""
    a = m[..., 0, 0]
    b = m[..., 0, 1]
    c = m[..., 1, 0]
    d = m[..., 1, 1]
    det = a * d - b * c
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)
    out = np.empty_like(m)
    out[..., 0, 0] = d / det
    out[..., 0, 1] = -b / det
    out[..., 1, 0] = -c / det
    out[..., 1, 1] = a / det
    return out


class MultiTargetTracker:
    """Filtered state lives at ``t_belief``, one perception latency behind the sim clock;
    ``snapshot`` extrapolates to now so the latency shows up as covariance growth."""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self._c = config or TrackerConfig()
        cap = self._c.max_ball_tracks + self._c.max_robot_tracks
        self._cap = cap

        self.x = np.zeros((cap, _NDIM))  # state
        self.P = np.zeros((cap, _NDIM, _NDIM))  # covariance
        self.p_exist = np.zeros(cap)
        self.kind = np.full(cap, -1, dtype=np.int8)
        self.alive = np.zeros(cap, dtype=bool)
        self.hits = np.zeros(cap, dtype=np.int32)
        self.last_meas_t = np.zeros(cap)
        self.track_id = np.zeros(cap, dtype=np.int64)
        # Per-track categorical belief over the match roster (rows sum to 1).
        self.identity = np.full((cap, self._c.n_identities), 1.0 / self._c.n_identities)

        self._next_id = 0
        self.t_belief = 0.0

    # -- lifecycle -------------------------------------------------------------------------

    def reset(self, t: float = 0.0) -> None:
        self.alive[:] = False
        self.kind[:] = -1
        self.p_exist[:] = 0.0
        self.hits[:] = 0
        self.x[:] = 0.0
        self.P[:] = 0.0
        self.identity[:] = 1.0 / self._c.n_identities
        self._next_id = 0
        self.t_belief = t

    # -- motion model ----------------------------------------------------------------------

    def _motion_params(self, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(is_robot, vel_tau) per selected track, by kind."""
        is_robot = self.kind[idx] == TargetKind.ROBOT
        tau = np.where(is_robot, self._c.robot_vel_tau, self._c.ball_vel_tau)
        return is_robot, tau

    def _predict_arrays(
        self, x: np.ndarray, P: np.ndarray, idx: np.ndarray, dt: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Damped CV. Returns new arrays so ``snapshot`` can extrapolate without
        committing. g = tau*(1-d) -> dt as tau -> inf, so both kinds share one formula."""
        if dt <= 0.0 or idx.size == 0:
            return x, P
        is_robot, tau = self._motion_params(idx)
        d = np.exp(-dt / tau)
        g = np.where(tau > 1e5, dt, tau * (1.0 - d))

        n = idx.size
        F = np.zeros((n, _NDIM, _NDIM))
        F[:, 0, 0] = 1.0
        F[:, 1, 1] = 1.0
        F[:, 0, 2] = g
        F[:, 1, 3] = g
        F[:, 2, 2] = d
        F[:, 3, 3] = d

        # Robot: piecewise-white accel. Ball: bounded position random walk (the accel
        # model's dt^4 term claims a 5 s-old ball is 7 m uncertain, which is nonsense).
        s2 = self._c.robot_accel_sigma**2
        q_pp = np.where(is_robot, s2 * dt**4 / 4.0, (self._c.ball_pos_rw**2) * dt)
        q_pv = np.where(is_robot, s2 * dt**3 / 2.0, 0.0)
        q_vv = np.where(is_robot, s2 * dt**2, (self._c.ball_vel_rw**2) * dt)
        Q = np.zeros((n, _NDIM, _NDIM))
        Q[:, 0, 0] = q_pp
        Q[:, 1, 1] = q_pp
        Q[:, 2, 2] = q_vv
        Q[:, 3, 3] = q_vv
        Q[:, 0, 2] = Q[:, 2, 0] = q_pv
        Q[:, 1, 3] = Q[:, 3, 1] = q_pv

        x_new = x.copy()
        P_new = P.copy()
        x_new[idx] = np.einsum("nij,nj->ni", F, x[idx])
        P_new[idx] = np.einsum("nij,njk,nlk->nil", F, P[idx], F) + Q
        return x_new, P_new

    def _predict_to(self, t: float) -> None:
        dt = t - self.t_belief
        if dt <= 0.0:
            self.t_belief = max(self.t_belief, t)
            return
        idx = np.flatnonzero(self.alive)
        self.x, self.P = self._predict_arrays(self.x, self.P, idx, dt)
        self._decay_identity(dt)
        self._smear_confusable_identities(dt)
        self.t_belief = t

    # -- measurement update ------------------------------------------------------------------

    def update(self, batch: DetectionBatch, frustum: FrustumReport | None = None) -> None:
        """Fold one frame in at its exposure time. Order matters: retrodict, associate,
        then apply misses — reversing the last two penalises tracks about to be matched."""
        self._predict_to(batch.t_capture)
        matched_tracks, matched_dets, ambiguous = self._associate(batch)
        self._apply_hits(batch, matched_tracks, matched_dets, ambiguous)
        self._apply_identity(batch, matched_tracks, matched_dets)
        self._spawn(batch, matched_dets)
        if frustum is not None:
            self._apply_negative_information(frustum, matched_tracks)
        self._prune()
        self._resolve_identity_conflicts()

    def _associate(self, batch: DetectionBatch) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Greedy NN under a Mahalanobis gate. Optimal assignment buys nothing here —
        adjacent balls are interchangeable — but flagging ambiguity does."""
        m = len(batch)
        alive_idx = np.flatnonzero(self.alive)
        if m == 0 or alive_idx.size == 0:
            return (
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=bool),
            )

        # Kind-compatible pairs only.
        compat = batch.kind[:, None] == self.kind[alive_idx][None, :]  # (M, A)

        innov = batch.pos[:, None, :] - self.x[alive_idx][None, :, :2]  # (M, A, 2)
        S = self.P[alive_idx][None, :, :2, :2] + batch.cov[:, None, :, :]  # (M, A, 2, 2)
        Sinv = _inv2x2(S)
        d2 = np.einsum("mai,maij,maj->ma", innov, Sinv, innov)
        d2 = np.where(compat, d2, np.inf)

        gate = self._c.gate_mahalanobis**2
        # Ambiguity: more than one gated candidate within a tight radius of the detection.
        near = np.linalg.norm(innov, axis=-1) < self._c.ambiguity_radius
        n_near = (near & compat & (d2 < gate)).sum(axis=1)

        pairs = np.argwhere(d2 < gate)
        if pairs.size == 0:
            return (
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=bool),
            )
        order = np.argsort(d2[pairs[:, 0], pairs[:, 1]], kind="stable")
        pairs = pairs[order]

        used_det = np.zeros(m, dtype=bool)
        used_trk = np.zeros(alive_idx.size, dtype=bool)
        mt: list[int] = []
        md: list[int] = []
        for di, ai in pairs:
            if used_det[di] or used_trk[ai]:
                continue
            used_det[di] = True
            used_trk[ai] = True
            md.append(int(di))
            mt.append(int(alive_idx[ai]))

        md_arr = np.asarray(md, dtype=np.int64)
        mt_arr = np.asarray(mt, dtype=np.int64)
        amb = n_near[md_arr] > 1 if md_arr.size else np.zeros(0, dtype=bool)
        return mt_arr, md_arr, amb

    def _apply_hits(
        self,
        batch: DetectionBatch,
        trk: np.ndarray,
        det: np.ndarray,
        ambiguous: np.ndarray,
    ) -> None:
        """Vectorised Kalman update over matched pairs (H = [I 0])."""
        if trk.size == 0:
            return
        P = self.P[trk]  # (n, 4, 4)
        R = batch.cov[det]  # (n, 2, 2)
        innov = batch.pos[det] - self.x[trk][:, :2]  # (n, 2)

        S = P[:, :2, :2] + R
        Sinv = _inv2x2(S)
        # K = P H^T S^-1  ->  P[:, :, :2] @ Sinv   (n, 4, 2)
        K = np.einsum("nij,njk->nik", P[:, :, :2], Sinv)

        self.x[trk] = self.x[trk] + np.einsum("nij,nj->ni", K, innov)
        # Joseph-free simple form is adequate here (R is well conditioned); symmetrise to
        # keep it from drifting asymmetric over a 160 s match.
        KH_P = np.einsum("nij,njk->nik", K, P[:, :2, :])  # (n, 4, 4)
        P_new = P - KH_P
        self.P[trk] = 0.5 * (P_new + np.swapaxes(P_new, 1, 2))

        self.hits[trk] += 1
        self.last_meas_t[trk] = batch.t_capture
        pe = self.p_exist[trk]
        pe = pe + (1.0 - pe) * self._c.p_exist_hit_gain
        if ambiguous.size:
            pe = np.where(ambiguous, pe * self._c.p_exist_ambiguity_penalty, pe)
        self.p_exist[trk] = np.clip(pe, 0.0, 1.0)

    # -- identity (re-ID) --------------------------------------------------------------------

    def _apply_identity(self, batch: DetectionBatch, trk: np.ndarray, det: np.ndarray) -> None:
        """Bayes on a legible bumper number. One clear read dominates a uniform prior —
        see it once and the track carries it."""
        if batch.ident is None or trk.size == 0:
            return
        ident = batch.ident[det]
        conf = batch.ident_conf[det] if batch.ident_conf is not None else np.full(det.size, 0.9)
        for t_i, k, c in zip(trk, ident, conf, strict=False):
            self._ident_update(int(t_i), int(k), float(c))

    def _ident_update(self, slot: int, k: int, c: float) -> None:
        """Bayesian identity update for one track from one reading. No-op for k < 0."""
        n = self._c.n_identities
        if k < 0 or k >= n:
            return
        c = float(np.clip(c, 0.0, 0.999))
        like = np.full(n, (1.0 - c) / max(n - 1, 1))
        like[k] = c
        post = self.identity[slot] * like
        s = post.sum()
        if s > 0:
            self.identity[slot] = post / s

    def _decay_identity(self, dt: float) -> None:
        """Relax toward uniform: the robot is still itself, but the association carrying
        its label may not be."""
        if dt <= 0 or self._c.identity_forget_tau <= 0:
            return
        a = float(np.exp(-dt / self._c.identity_forget_tau))
        n = self._c.n_identities
        idx = np.flatnonzero(self.alive & (self.kind == TargetKind.ROBOT))
        if idx.size:
            self.identity[idx] = a * self.identity[idx] + (1.0 - a) / n

    def _smear_confusable_identities(self, dt: float) -> None:
        """Blend identity between robot tracks close enough to have swapped. An occluded
        but isolated track keeps its label; two that tangle come out genuinely unsure."""
        if dt <= 0:
            return
        idx = np.flatnonzero(self.alive & (self.kind == TargetKind.ROBOT))
        if idx.size < 2:
            return
        R = self._c.identity_swap_radius
        p = self.x[idx][:, :2]
        d = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=2)
        for a in range(idx.size):
            for b in range(a + 1, idx.size):
                if d[a, b] >= R:
                    continue
                w = self._c.identity_swap_gain * dt * (1.0 - d[a, b] / R)
                w = float(np.clip(w, 0.0, 0.5))
                ia, ib = idx[a], idx[b]
                pa, pb = self.identity[ia].copy(), self.identity[ib].copy()
                self.identity[ia] = (1.0 - w) * pa + w * pb
                self.identity[ib] = (1.0 - w) * pb + w * pa

    def _resolve_identity_conflicts(self, iters: int = 2) -> None:
        """Sinkhorn-ish push toward doubly stochastic: identifying a robot in one place is
        evidence against it being elsewhere. Approximates a joint assignment cheaply."""
        idx = np.flatnonzero(self.alive & (self.kind == TargetKind.ROBOT))
        if idx.size < 2:
            return
        M = self.identity[idx].copy()
        for _ in range(iters):
            col = M.sum(axis=0, keepdims=True)
            M = M / np.maximum(col, 1e-9)
            row = M.sum(axis=1, keepdims=True)
            M = M / np.maximum(row, 1e-9)
        self.identity[idx] = M

    def _spawn(self, batch: DetectionBatch, matched_det: np.ndarray) -> None:
        """Unmatched detections spawn TENTATIVE tracks; at capacity the lowest-confidence
        track is evicted. Capacity is well below the 504-ball pool on purpose."""
        m = len(batch)
        if m == 0:
            return
        unmatched = np.setdiff1d(np.arange(m), matched_det, assume_unique=False)
        for di in unmatched:
            kind = int(batch.kind[di])
            slot = self._alloc(kind)
            if slot < 0:
                continue
            v0 = 3.0 if kind == TargetKind.ROBOT else 1.0
            self.x[slot] = np.array([batch.pos[di, 0], batch.pos[di, 1], 0.0, 0.0])
            self.P[slot] = np.zeros((_NDIM, _NDIM))
            self.P[slot][:2, :2] = batch.cov[di]
            self.P[slot][2, 2] = v0**2
            self.P[slot][3, 3] = v0**2
            self.kind[slot] = kind
            self.alive[slot] = True
            self.hits[slot] = 1
            self.p_exist[slot] = self._c.p_exist_init
            self.last_meas_t[slot] = batch.t_capture
            self.identity[slot] = 1.0 / self._c.n_identities
            # First sighting is the likeliest clean bumper read; applying identity only to
            # already-matched tracks silently threw away the best reading of the match.
            if batch.ident is not None:
                c = float(batch.ident_conf[di]) if batch.ident_conf is not None else 0.9
                self._ident_update(slot, int(batch.ident[di]), c)
            self.track_id[slot] = self._next_id
            self._next_id += 1

    def _kind_slots(self, kind: int) -> slice:
        if kind == TargetKind.BALL:
            return slice(0, self._c.max_ball_tracks)
        return slice(self._c.max_ball_tracks, self._cap)

    def _alloc(self, kind: int) -> int:
        sl = self._kind_slots(kind)
        free = np.flatnonzero(~self.alive[sl])
        if free.size:
            return int(sl.start + free[0])
        # Evict the weakest track of this kind.
        conf = self._confidence_of(np.arange(sl.start, sl.stop))
        worst = int(sl.start + np.argmin(conf))
        return worst

    def _apply_negative_information(self, frustum: FrustumReport, matched: np.ndarray) -> None:
        """A track we SHOULD have seen and did not is evidence of absence."""
        alive_idx = np.flatnonzero(self.alive)
        if alive_idx.size == 0:
            return
        unmatched = np.setdiff1d(alive_idx, matched, assume_unique=False)
        if unmatched.size == 0:
            return
        p_det = np.asarray(frustum.p_detect_fn(self.x[unmatched][:, :2]), dtype=float)
        seen_chance = p_det > 0.0
        if not seen_chance.any():
            return
        miss = unmatched[seen_chance]
        # Bayes for "I looked and saw nothing", weighted by how likely seeing it was.
        self.p_exist[miss] = np.maximum(
            self.p_exist[miss] * (1.0 - p_det[seen_chance]), self._c.p_exist_floor
        )

    def suppress_region(self, center: np.ndarray, radius: float, kind: int) -> None:
        """Crush existence in a region known to be empty. Legitimate self-knowledge: the
        robot senses its own path occupancy. Without it, a phantom ball parks under the
        bumper forever."""
        idx = np.flatnonzero(self.alive & (self.kind == kind))
        if idx.size == 0:
            return
        d = np.linalg.norm(self.x[idx][:, :2] - np.asarray(center, dtype=float), axis=1)
        hit = idx[d < radius]
        self.p_exist[hit] = self._c.p_exist_floor

    def _prune(self) -> None:
        idx = np.flatnonzero(self.alive)
        if idx.size == 0:
            return
        age = self.t_belief - self.last_meas_t[idx]
        is_robot = self.kind[idx] == TargetKind.ROBOT
        max_coast = np.where(is_robot, self._c.max_coast_robot_s, self._c.max_coast_s)
        dead = (age > max_coast) | (self._confidence_of(idx) < self._c.prune_confidence)
        # A TENTATIVE track that never earns its confirming hit expires — but on the
        # camera-revisit timescale, not a round number of seconds (see config).
        dead |= (self.hits[idx] < self._c.confirm_hits) & (age > self._c.tentative_max_age_s)
        self.alive[idx[dead]] = False
        self.kind[idx[dead]] = -1

    # -- readout ---------------------------------------------------------------------------

    def _confidence_of(self, idx: np.ndarray, P: np.ndarray | None = None) -> np.ndarray:
        """p_exist x loc_quality. Soft in the covariance, so the policy gets a gradient
        rather than a cliff to memorise."""
        Pm = self.P if P is None else P
        var = 0.5 * (Pm[idx, 0, 0] + Pm[idx, 1, 1])
        loc = 1.0 / (1.0 + var / (self._c.conf_ref_sigma**2))
        return self.p_exist[idx] * loc

    def snapshot(self, t_now: float) -> BeliefSnapshot:
        """Belief extrapolated to now on a throwaway copy, so the reported covariance
        includes the cost of covering the perception latency."""
        idx = np.flatnonzero(self.alive)
        dt = max(0.0, t_now - self.t_belief)
        x, P = self._predict_arrays(self.x, self.P, idx, dt)

        conf = self._confidence_of(idx, P)
        age = t_now - self.last_meas_t[idx]
        is_ball = self.kind[idx] == TargetKind.BALL
        b = idx[is_ball]
        r = idx[~is_ball]
        bi = np.flatnonzero(is_ball)
        ri = np.flatnonzero(~is_ball)

        ident = self.identity[r] if r.size else np.zeros((0, self._c.n_identities))
        return BeliefSnapshot(
            t=t_now,
            ball_pos=x[b][:, :2],
            ball_vel=x[b][:, 2:],
            ball_conf=conf[bi],
            ball_age=age[bi],
            robot_pos=x[r][:, :2],
            robot_vel=x[r][:, 2:],
            robot_conf=conf[ri],
            robot_age=age[ri],
            robot_identity=ident,
            meta={
                "n_ball_tracks": int(b.size),
                "n_robot_tracks": int(r.size),
                "t_belief": self.t_belief,
                "latency_covered": dt,
            },
        )

    def step(self, t_now: float) -> None:
        """Advance with no measurement — most ticks."""
        self._predict_to(t_now)
        self._prune()
