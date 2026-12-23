"""`BumperSim`: many worlds of bumpers driving around, fast enough to train in.

Every robot has the drivetrain of the MuJoCo simulator and the outline of a real robot
(`robots.py`). `docs/sim2d.md` lists what is simulated and how far it is from MuJoCo;
`python -m pwrdrive.sim2d.parity` measures that.
"""

from __future__ import annotations

import json
import math
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numba as nb
import numpy as np

from pwrdrive.config.models import DomainRandomization, RobotParams
from pwrdrive.dynamics import from_robot_params

from . import physics as ph
from .robots import Robots, load_robots

REPO = Path(__file__).resolve().parents[2]
FIELD_2026 = REPO / "assets" / "field" / "rebuilt_2026.toml"
BUMP_FIT = Path(__file__).with_name("bump_fit.json")
TICK = ph.DT * ph.SUBSTEPS
# A, what MuJoCo's idle robot draws beside the drive motors, less the load the open-circuit voltage
# was measured under (`Sim.power_state` after a second and a half at rest).
IDLE_AMPS = 9.4606291
CREST = 0.05  # m, half the flat top of MuJoCo's bump
# m, half depth and half width of the real bump: 1.1276 deep, and MuJoCo's is 0.377 too wide.
REAL_BUMP = (0.5638, 0.5 * (2.2333 - 0.377))


def load_bump(path: Path = BUMP_FIT) -> np.ndarray:
    """The parameters `parity.fit_bump` found, in the order of `physics.BUMP_KEYS`."""
    found = json.loads(path.read_text())["parameters"]
    return np.array([found[k] for k in ph.BUMP_KEYS])


def load_field(path: str | Path = FIELD_2026, *, mujoco_bumps: bool = False) -> ph.Field:
    """The field's structures as MuJoCo collides with them. MuJoCo's bumps are 0.21 m too long and
    0.38 m too wide; `mujoco_bumps` keeps them so, to compare the two simulators."""
    from pwrdrive.core.model import trench_legs  # loads MuJoCo, which a trainer does without

    with Path(path).open("rb") as fh:
        raw = tomllib.load(fh)
    length, width = raw["field"]["length"], raw["field"]["width"]
    # The inner faces, as `core.model._build_walls` places them: 0.05 m inside the nominal field.
    skins = [w["half"][1] if w["half"][0] > w["half"][1] else w["half"][0] for w in raw.get("walls", [])]
    x0 = y0 = max(skins, default=0.0)
    x1, y1 = length - x0, width - y0
    t = 0.5
    boxes = [
        (length / 2, y0 - t, length, t), (length / 2, y1 + t, length, t),
        (x0 - t, width / 2, t, width), (x1 + t, width / 2, t, width),
    ]  # fmt: skip
    for key in ("hubs", "towers", "outposts"):
        boxes += [(*e["center"], *e["half"][:2]) for e in raw.get(key, [])]
    gates = []
    for tr in raw.get("trenches", []):
        boxes += [leg[1:] for leg in trench_legs(tr)]
        gates.append((*tr["center"], tr["depth_x"] / 2, tr["clear_span"] / 2))
    bumps, height = [], 0.0
    for b in raw.get("bumps", []):
        height = b["height"]
        run = height / math.tan(math.radians(b["ramp_angle_deg"]))
        half = (run + CREST, b["width_y"] / 2) if mujoco_bumps else REAL_BUMP
        bumps.append((*b["center"], *half))
    solid = ph.solids([ph.box(*b) for b in boxes + gates])
    return ph.Field(*solid, len(boxes), np.array(bumps, float).reshape(-1, 4), float(height), CREST)


def motor() -> ph.Motor:
    p = from_robot_params(RobotParams(), drive_law="torque", dtype=np.float64)
    kp, ki, kv = p.gains_per_mps
    if ki:
        raise NotImplementedError("the drive loop's integral gain is not in the 2D kernel")
    return ph.Motor(
        arm=float(p.module_xy[0, 0]), steer_cap=p.steer_rate_cap, steer_dead=p.steer_deadband,
        kp=kp, kv=kv, resistance=p.motor_resistance, volts_per_mps=p.volts_per_mps,
        newton_per_amp=p.motor_kt * p.drive_ratio / p.wheel_radius, stator=p.drive_stator_limit,
        supply=p.drive_supply_limit, tau=p.battery_tau, floor=p.battery_v_floor,
        v_recover=p.battery_v_recover, t_recover=p.battery_recover_s,
        ceiling=p.battery_v_ceiling, lateral=p.module_lat_kp, max_vel=p.max_vel,
        max_omega=p.max_omega,
    )  # fmt: skip


@dataclass(frozen=True)
class Outlines:
    """What is there to be recognised, for every robot in every world. All in field axes."""

    pose: np.ndarray  # (W, R, 3) x, y, heading
    velocity: np.ndarray  # (W, R, 3)
    size: np.ndarray  # (W, R, 2) length and width over the bumpers
    spans: np.ndarray  # (W, R, S, 4) x0, y0, x1, y1 on the outside of the bumper
    state: np.ndarray  # (W, R, S) robots.GAP, SEEN or BLOCKED; -1 beyond the last span
    present: np.ndarray  # (W, R) bool


@dataclass(frozen=True)
class Detections:
    """What every robot knows of every other: [world, viewer, seen]."""

    pose: np.ndarray  # (W, R, R, 3)
    velocity: np.ndarray  # (W, R, R, 3)
    size: np.ndarray  # (W, R, R, 2)
    valid: np.ndarray  # (W, R, R)
    source: str


def ground_truth(outlines: Outlines) -> Detections:
    """Stands in for the bumper-recognition model: every other robot, exactly, everywhere."""
    w, r = outlines.present.shape
    every = lambda a: np.broadcast_to(a[:, None], (w, r, *a.shape[1:])).copy()  # noqa: E731
    valid = every(outlines.present) & outlines.present[:, :, None] & ~np.eye(r, dtype=bool)
    return Detections(every(outlines.pose), every(outlines.velocity), every(outlines.size), valid,
                      "ground truth")  # fmt: skip


class BumperSim:
    """`worlds` x `robots`, stepped together one 20 ms tick at a time. A world's episode depends on
    its seed alone. `detector` is where the bumper-recognition model goes: `Outlines` in,
    `Detections` out."""

    def __init__(
        self,
        worlds: int = 1,
        robots: int = 6,
        *,
        field: ph.Field | None = None,
        table: Robots | None = None,
        randomize: bool = True,
        bump: np.ndarray | None = None,
        friction: tuple[float, float] = (0.0, 0.0),
        detector: Callable[[Outlines], Detections] = ground_truth,
        threads: int | None = None,
    ):
        """`friction` between bumpers is drawn per world from this range; MuJoCo has none."""
        self.w, self.r = int(worlds), int(robots)
        self.field = field if field is not None else load_field()
        self.table = table if table is not None else load_robots()
        self.randomize, self.friction, self.detector = randomize, friction, detector
        self.threads = threads
        self.motor, self.bump = motor(), bump if bump is not None else load_bump()
        w, r, f = self.w, self.r, np.zeros
        self.state = ph.State(
            pose=f((w, r, 3)), vel=f((w, r, 3)), az=f((w, r, 4)), set_az=f((w, r, 4)),
            set_v=f((w, r, 4)), queue=f((w, r, ph.QUEUE, 3)), eff=f((w, r, 3)),
            left=f((w, r), np.int64), held=f((w, r), bool), vbus=f((w, r)), brown=f((w, r), bool),
            recover=f((w, r)), touch=f((w, r), np.uint8), hit=f((w, r)), seed=f(w, np.uint64),
            kind=f((w, r), np.int64), n=np.full(w, r, np.int64),
        )  # fmt: skip
        self.plant = ph.Plant(
            mass=f((w, r)), moi=f((w, r)), cof=f((w, r)), efficiency=f((w, r, 4)), voc=f((w, r)),
            rpack=f((w, r)), steer_k=f((w, r, 4)), offset=f((w, r, 4)),
            latency=f((w, r), np.int64), amps=f((w, r)), overrun_p=f(w), overrun_mean=f(w),
            overrun_max=f(w, np.int64), friction=f(w),
        )  # fmt: skip
        self._free = np.full((w, r), -1, np.int64)
        self.set_plant()

    def set_plant(self, mask=slice(None), **values) -> None:
        """Our robot as configured, then whatever is given, for the selected worlds."""
        rp, p = RobotParams(), self.plant
        for a, v in (
            (p.mass, rp.mass), (p.moi, rp.moi), (p.cof, rp.wheel_cof),
            (p.efficiency, rp.drive_efficiency), (p.voc, rp.battery_v_oc),
            (p.rpack, rp.battery_r_pack), (p.steer_k, rp.steer_k), (p.offset, 0.0),
            (p.latency, rp.command_latency_ticks), (p.amps, IDLE_AMPS), (p.overrun_p, 0.0),
            (p.overrun_mean, 1.0), (p.overrun_max, 1), (p.friction, 0.0),
        ):  # fmt: skip
            a[mask] = v
        for k, v in values.items():
            getattr(p, k)[mask] = v

    def reset(self, start: np.ndarray, seeds: np.ndarray, mask=None, kinds=None) -> None:
        """Start the selected worlds at `start` (W, R, 3) with everything else drawn from their
        `seeds` (W,): which real robots they are, their plants, delays and overruns."""
        s, p = self.state, self.plant
        chosen = np.arange(self.w) if mask is None else np.flatnonzero(mask)
        start = np.broadcast_to(np.asarray(start, float), (self.w, self.r, 3))
        s.pose[chosen] = start[chosen]
        for a in (s.vel, s.az, s.set_az, s.set_v, s.queue, s.eff, s.left, s.held, s.brown,
                  s.recover, s.touch, s.hit):  # fmt: skip
            a[chosen] = 0
        self.set_plant(chosen)
        for w in chosen:
            self._draw(w, np.random.default_rng((int(seeds[w]), 0x2D)))
        if kinds is not None:
            s.kind[chosen] = np.broadcast_to(kinds, (self.w, self.r))[chosen]
        for a, given in ((p.mass, self.table.mass), (p.moi, self.table.moi)):
            v = given[s.kind[chosen]]
            a[chosen] = np.where(np.isnan(v), a[chosen], v)
        s.vbus[chosen] = p.voc[chosen]

    def _draw(self, w: int, rng: np.random.Generator) -> None:
        s, p, r = self.state, self.plant, self.r
        s.seed[w] = rng.integers(1 << 63)
        s.kind[w] = rng.choice(len(self.table.names), r, p=self.table.weight)
        p.friction[w] = rng.uniform(*self.friction)
        if not self.randomize:
            return
        d = DomainRandomization()
        for a, lohi in ((p.mass, d.mass), (p.moi, d.moi), (p.cof, d.wheel_cof),
                        (p.voc, d.battery_v_oc), (p.rpack, d.battery_r_pack)):  # fmt: skip
            a[w] = rng.uniform(*lohi, r)
        spread = d.drive_efficiency_module_spread
        p.efficiency[w] = rng.uniform(*d.drive_efficiency, r)[:, None] + rng.uniform(
            -spread, spread, (r, 4)
        )
        p.steer_k[w] = rng.uniform(*d.steer_k, (r, 4))
        p.offset[w] = np.deg2rad(rng.uniform(-d.module_angle_deg, d.module_angle_deg, (r, 4)))
        p.latency[w] = rng.integers(d.latency_ticks[0], d.latency_ticks[1] + 1, r)
        p.overrun_p[w], p.overrun_mean[w] = d.tick_overrun_p, d.tick_overrun_mean
        p.overrun_max[w] = d.tick_overrun_max

    def step(self, commands: np.ndarray, held: np.ndarray | None = None) -> ph.State:
        """One tick. `commands` (W, R, 3) are field-relative vx, vy and counter-clockwise omega.
        `held` (W, R) replays known loop overruns (0 or 1) instead of drawing them."""
        cmd = np.ascontiguousarray(commands, np.float64)
        if cmd.shape != (self.w, self.r, 3):
            raise ValueError(f"commands must be ({self.w}, {self.r}, 3), not {cmd.shape}")
        h = self._free if held is None else np.ascontiguousarray(held, np.int64)
        before = nb.get_num_threads()
        if self.threads:
            nb.set_num_threads(self.threads)
        try:
            ph.tick_all(self.state, self.plant, self.motor, self.table.shapes, self.field,
                        self.bump, cmd, h)  # fmt: skip
        finally:
            nb.set_num_threads(before)
        return self.state

    def outlines(self) -> Outlines:
        s, t = self.state, self.table
        c, si = np.cos(s.pose[..., 2]), np.sin(s.pose[..., 2])
        local = t.spans[s.kind]  # (W, R, S, 5)
        out = np.empty((*local.shape[:3], 4))
        for k in (0, 2):
            x, y = local[..., k], local[..., k + 1]
            out[..., k] = s.pose[..., None, 0] + c[..., None] * x - si[..., None] * y
            out[..., k + 1] = s.pose[..., None, 1] + si[..., None] * x + c[..., None] * y
        used = np.arange(local.shape[2]) < t.n_spans[s.kind][..., None]
        return Outlines(
            pose=s.pose.copy(), velocity=s.vel.copy(), size=t.size[s.kind], spans=out,
            state=np.where(used, local[..., 4].astype(np.int8), np.int8(-1)),
            present=np.arange(self.r) < s.n[:, None],
        )  # fmt: skip

    def observe(self) -> Detections:
        return self.detector(self.outlines())
