"""Bumper detections -> the tracks behind `/dash/robots`.

The filter is ``perception.robot_detect.RobotTracker``: fusion of the cameras' views, one-to-one
association, spawning, and uncertainty clipped to what a robot can reach. Added here: detections
whose colour is not read yet, a posterior floor from each detection's own lasting error, headings
known only up to a quarter or half turn, confidence, and the dashboard's ids.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from pwrdrive.config.models import RobotSightConfig
from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim.perception import IdIssuer
from pwrdrive.perception.robot_detect import RobotDetection, RobotTrack, RobotTracker, TrackerConfig

FULL_TURN = 2 * math.pi
COASTING_S = 0.15
MAX_VOTES = 15
MIN_GAP = 0.5  # m, no two robots' centres come this close
COLOURS = ("unread", "red", "blue")  # RobotTracker fuses only what has the same name


@dataclass(frozen=True)
class BumperDetection(RobotDetection):
    slow: np.ndarray = field(default_factory=lambda: np.zeros((2, 2)))  # error that repeats
    heading: float | None = None  # rad, up to multiples of ``period``
    heading_sigma: float = 0.0
    period: float = 0.0
    colour: int = c.Alliance.UNKNOWN
    robot: int = -1  # whose bumper it really is: for measuring the tracker, which never reads it


@dataclass
class Memory:
    """What a track holds besides RobotTracker's state."""

    exist: float
    id: int = 0  # the dashboard's; 0 until confirmed
    votes: int = 0  # red reads less blue reads
    heading: float = 0.0
    spin: float = 0.0
    period: float = 0.0  # 0: no heading
    heading_t: float = -math.inf
    robot: int = -1  # of the last detection

    def alliance(self, needed: int) -> int:
        if abs(self.votes) < needed:
            return c.Alliance.UNKNOWN
        return c.Alliance.RED if self.votes > 0 else c.Alliance.BLUE


def _at_least(p: np.ndarray, floor: np.ndarray) -> np.ndarray:
    """The smallest covariance above both, along the axes they share."""
    low = np.linalg.cholesky(floor)
    inv = np.linalg.inv(low)
    w, v = np.linalg.eigh(inv @ p @ inv.T)
    half = low @ v
    return (half * np.maximum(w, 1.0)) @ half.T


class SightTracker(RobotTracker):
    def __init__(self, config: RobotSightConfig, length: float, width: float):
        super().__init__(
            TrackerConfig(
                gate_chi2=config.gate_chi2,
                max_coast_s=config.drop_age,
                init_vel_sigma=config.init_vel_sigma,
                spawn_confidence=config.spawn_confidence,
                field=(length, width),
                common_sigma_m=config.pose_sigma,
            )
        )
        self.c = config
        self.ids = IdIssuer()
        self.memory: dict[int, Memory] = {}

    def _advance(self, tr: RobotTrack, t: float) -> None:
        dt = t - tr.t
        if dt <= 0:
            return
        q, tau = self.c.accel_psd, self.c.coast_tau
        coasting = t - tr.t_meas > COASTING_S
        keep = math.exp(-dt / tau) if coasting else 1.0
        reach = tau * (1.0 - keep) if coasting else dt
        f = np.array([[1, 0, reach, 0], [0, 1, 0, reach], [0, 0, keep, 0], [0, 0, 0, keep]])
        pp, pv, vv = q * dt**3 / 3, q * dt**2 / 2, q * dt
        noise = np.array([[pp, 0, pv, 0], [0, pp, 0, pv], [pv, 0, vv, 0], [0, pv, 0, vv]])
        tr.x, tr.P, tr.t = f @ tr.x, f @ tr.P @ f.T + noise, t
        self._clip(tr)

    def _clip(self, tr: RobotTrack) -> None:
        """RobotTracker's limits, reached by scaling axes: capping its entries one by one can
        leave a matrix that is no covariance."""
        age, v = max(tr.age, 0.0), float(np.hypot(*tr.vel))
        reach = min(self.cfg.vmax * age, v * age + self.cfg.amax * age * age / 2)
        place = np.minimum(np.diag(tr.P_meas) + reach**2, np.square(self.cfg.field))
        most = np.append(place, [self.cfg.vmax**2] * 2)
        scale = np.sqrt(np.minimum(1.0, most / np.diag(tr.P)))
        tr.P = scale[:, None] * tr.P * scale

    def predict(self, t: float) -> None:
        for tr in self.tracks:
            if t - tr.t_meas > COASTING_S:
                self.memory[tr.track_id].exist *= math.exp(-max(t - tr.t, 0.0) / self.c.exist_tau)
            self._advance(tr, t)

    def _associate(self, d: BumperDetection, claimed: set[int]) -> RobotTrack | None:
        """The likeliest track, if likelier than a robot not tracked yet: a gate in sigmas alone
        lets a long lost track take over whoever drives by."""
        best, best_score = None, 2.0 * math.log(2 * math.pi * self.c.new_density)
        for tr in self.tracks:
            known = self.memory[tr.track_id].alliance(self.c.colour_votes)
            if tr.track_id in claimed or (known and d.colour and known != d.colour):
                continue
            (a, h), (_, b) = tr.P[:2, :2] + d.cov
            x, y = d.field_xy - tr.x[:2]
            det = a * b - h * h
            far = (b * x * x - 2 * h * x * y + a * y * y) / det
            score = -far - math.log(det)
            if far < self.cfg.gate_chi2 and score > best_score:
                best, best_score = tr, score
        return best

    def _spawn(self, d: BumperDetection, t: float) -> None:
        if any(np.linalg.norm(tr.pos - d.field_xy) < MIN_GAP for tr in self.tracks):
            return
        super()._spawn(d, t)
        tr = self.tracks[-1]
        self.memory[tr.track_id] = Memory(exist=self.c.exist_init)
        self._remember(tr, d, t)

    def _kalman(self, tr: RobotTrack, d: BumperDetection, t: float) -> None:
        gain = tr.P[:, :2] @ np.linalg.inv(tr.P[:2, :2] + d.cov)
        tr.x = tr.x + gain @ (d.field_xy - tr.pos)
        p = tr.P - gain @ tr.P[:2]
        p = (p + p.T) / 2
        p[:2, :2] = _at_least(p[:2, :2], d.slow)
        tr.P, tr.P_meas, tr.t, tr.t_meas = p, p[:2, :2].copy(), t, t
        tr.n_updates += 1
        m = self.memory[tr.track_id]
        m.exist += (1.0 - m.exist) * self.c.exist_gain
        self._remember(tr, d, t)

    def _remember(self, tr: RobotTrack, d: BumperDetection, t: float) -> None:
        m = self.memory[tr.track_id]
        m.robot = d.robot
        if d.colour:
            step = 1 if d.colour == c.Alliance.RED else -1
            m.votes = max(-MAX_VOTES, min(MAX_VOTES, m.votes + step))
        if d.heading is None:
            return
        dt = t - m.heading_t
        if m.period == 0.0 or dt > self.c.heading_s or d.period > m.period:
            if dt > self.c.heading_s:
                m.spin = 0.0
            m.heading, m.period, m.heading_t = d.heading, d.period, t
            return
        ahead = m.heading + m.spin * dt
        off = math.remainder(d.heading - ahead, d.period)
        trust = 0.7 * self.c.heading_floor / max(d.heading_sigma, self.c.heading_floor)
        m.heading = ahead + trust * off
        m.spin = max(-10.0, min(10.0, m.spin + 0.3 * trust * off / max(dt, 0.02)))
        m.heading_t = t

    def _merge(self) -> None:
        """Two cameras' views of one robot can start a track each, which close in on each other
        later. Tracks closer than two robots can be are one robot, unless their colours differ."""
        kept: list[RobotTrack] = []
        for tr in sorted(self.tracks, key=lambda tr: tr.track_id):
            colour = self.memory[tr.track_id].alliance(self.c.colour_votes)
            for old in kept:
                known = self.memory[old.track_id].alliance(self.c.colour_votes)
                if np.linalg.norm(old.pos - tr.pos) < MIN_GAP and not (
                    known and colour and known != colour
                ):
                    self._absorb(old, tr)
                    break
            else:
                kept.append(tr)
        self.tracks = kept

    def _absorb(self, old: RobotTrack, new: RobotTrack) -> None:
        """``old`` keeps its id and takes the surer of the two states."""
        m, other = self.memory[old.track_id], self.memory.pop(new.track_id)
        if np.trace(new.P[:2, :2]) < np.trace(old.P[:2, :2]):
            old.x, old.P, old.P_meas, old.t_meas = new.x, new.P, new.P_meas, new.t_meas
            m.robot = other.robot
        old.n_updates = max(old.n_updates, new.n_updates)
        m.exist = max(m.exist, other.exist)
        m.votes = max(-MAX_VOTES, min(MAX_VOTES, m.votes + other.votes))
        if other.heading_t > m.heading_t:
            m.heading, m.spin = other.heading, other.spin
            m.period, m.heading_t = other.period, other.heading_t
        if other.id:
            if m.id:
                self.ids.drop(other.id, old.t)
            else:
                m.id = other.id

    def cycle(
        self,
        t: float,
        detections: Sequence[BumperDetection],
        expected: Callable[[np.ndarray], np.ndarray],
    ) -> None:
        """One frame of all cameras, exposed at ``t``. ``expected(xy)`` is the chance that a robot
        standing at each point would have been detected in it."""
        self.update(list(detections), t)
        self._merge()
        missed = [tr for tr in self.tracks if tr.t_meas < t]
        if missed:
            chance = expected(np.array([tr.pos for tr in missed]))
            for tr, p in zip(missed, chance, strict=True):
                self.memory[tr.track_id].exist *= 1.0 - self.c.miss_weight * float(p)

    def estimate(self, t: float) -> list[c.DetectedRobot]:
        """Drops what is lost at ``t`` and lists the most confident MAX_ROBOTS confirmed tracks."""
        listed, kept = [], []
        for tr in self.tracks:
            m = self.memory[tr.track_id]
            now = RobotTrack(tr.track_id, tr.alliance, tr.x, tr.P, tr.t, tr.t_meas, tr.n_updates,
                             tr.P_meas)  # fmt: skip
            self._advance(now, t)
            sigma = math.sqrt((now.P[0, 0] + now.P[1, 1]) / 2)
            confirmed = m.id or tr.n_updates >= self.c.confirm_hits
            age = t - tr.t_meas
            if (
                age >= self.c.drop_age
                or sigma > self.c.drop_sigma
                or m.exist < self.c.drop_exist
                or (not confirmed and age > self.c.tentative_s)
            ):
                continue
            kept.append(tr)
            if confirmed:
                listed.append((m, now, sigma, age))
        gone = self.memory.keys() - {tr.track_id for tr in kept}
        for k in sorted(gone):
            if self.memory[k].id:
                self.ids.drop(self.memory[k].id, t)
            del self.memory[k]
        self.tracks = kept

        in_use = {m.id for m in self.memory.values() if m.id}
        for m, *_ in listed:
            if not m.id:
                m.id = self.ids.issue(t, in_use) or 0
                in_use.add(m.id)
        robots = [self._robot(t, *row) for row in listed if row[0].id]
        robots.sort(key=lambda r: -r.conf)
        return robots[: c.MAX_ROBOTS]

    def _robot(self, t: float, m: Memory, tr: RobotTrack, sigma: float, age: float):
        moving = math.sqrt((tr.P[2, 2] + tr.P[3, 3]) / 2) <= self.c.velocity_sigma
        since = t - m.heading_t
        pointed = m.period == FULL_TURN and since <= self.c.heading_s
        return c.DetectedRobot(
            id=m.id,
            alliance=int(m.alliance(self.c.colour_votes)),
            x=float(min(max(tr.x[0], 0.0), self.cfg.field[0])),
            y=float(min(max(tr.x[1], 0.0), self.cfg.field[1])),
            vx=float(tr.x[2]) if moving else None,
            vy=float(tr.x[3]) if moving else None,
            heading=m.heading + m.spin * min(since, COASTING_S) if pointed else None,
            sigma=sigma,
            conf=m.exist / (1.0 + (sigma / self.c.conf_sigma) ** 2),
            age=age,
        )

    def forget(self, t: float) -> None:
        """The world was reset."""
        for m in self.memory.values():
            if m.id:
                self.ids.drop(m.id, t)
        self.tracks, self.memory = [], {}
