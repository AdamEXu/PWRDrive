"""Record what the unmodified simulator does, for P1 and P2 to be measured against.

    uv run python scripts/capture_p0_traces.py capture --commit a22e8e9 --to DIR [--only ID ...]

A shared clone of the commit is made in a temp folder and this script runs against it, twice, in
two processes. The two results must be equal, byte for byte, before anything is written. The
scenarios are in tests/scenarios. tests/test_p0_traces.py makes the traces again on the code of the
working tree.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime as dt
import functools
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SCENARIOS = REPO / "tests" / "scenarios"
FIELD = "assets/field/rebuilt_2026.toml"
AS_RECORDED = {"field_file": REPO / FIELD, "robot_params": {"belly_drag_at_contact": False}}
WRISTS = {"AUTO": -1, "BOTTOM": 0, "MIDDLE": 1, "TOP": 2}
# Render groups that hold a collider. The drawn meshes are group 1.
COLLIDERS = np.array([1, 0, 0, 1, 0, 0], np.uint8)

FAR_TOE_X = 5.7
CREST_X = 4.6256
STILL_MPS, STILL_TICKS = 0.05, 100


# --- scenarios ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Case:
    id: str
    ticks: int
    config: dict
    match_start: int | None
    drive: tuple[dict, ...]
    place: tuple[dict, ...]
    extra: dict

    def sim(self, build: str):
        return build_sim(self.config, build)

    def controls(self, tick: int, num_robots: int):
        from pwrdrive.core.sim import Controls

        c = Controls.zeros(num_robots)
        for d in self.drive:
            if tick >= d.get("from", 0):
                i = d["robot"]
                c.chassis[i] = d.get("chassis", (0.0, 0.0, 0.0))
                c.intake_active[i] = d.get("intake", False)
                c.extake[i] = d.get("extake", False)
                c.wrist_cmd[i] = WRISTS[d.get("wrist", "AUTO")]
        return c


def load_cases(name: str) -> dict[str, Case]:
    raw = tomllib.loads((SCENARIOS / f"{name}.toml").read_text())
    cases = {}
    for entry in raw["case"]:
        config = _merge(raw.get("config", {}), entry.get("config", {}))
        known = {"id", "ticks", "config", "match_start", "drive", "place"}
        cases[entry["id"]] = Case(
            id=entry["id"],
            ticks=entry["ticks"],
            config=config,
            match_start=entry.get("match_start"),
            drive=tuple(sorted(entry.get("drive", ()), key=lambda d: d.get("from", 0))),
            place=tuple(entry.get("place", ())),
            extra={k: v for k, v in entry.items() if k not in known},
        )
    return cases


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for key, value in over.items():
        nested = isinstance(value, dict) and isinstance(out.get(key), dict)
        out[key] = _merge(out[key], value) if nested else value
    return out


def config_of(table: dict, build: str):
    from pwrdrive.config.models import Config

    fixed = {"render": {"meshes": build == "cad"}, "match": {"rules": "old"}}
    return Config.model_validate(_merge(_merge(AS_RECORDED, table), fixed))


@functools.cache
def _visual():
    from pwrdrive.app.cli import _try_build_visual

    visual = _try_build_visual(config_of({}, "cad"))
    if visual is None:
        raise FileNotFoundError("assets/build is missing, so there is no CAD build to record")
    return visual


def build_sim(table_or_config, build: str):
    """The simulator as the app builds it: "box" without the CAD scene, "cad" with it."""
    from pwrdrive.core.sim import Sim

    config = table_or_config
    if isinstance(config, dict):
        config = config_of(config, build)
    return Sim(config) if build == "box" else Sim(config, visual=_visual())


def put(sim, robot: int, pose, z: float) -> None:
    """Set a robot down at a pose, at rest."""
    import mujoco

    x, y, yaw = pose
    q, v = sim._qpos_adr[robot], sim._qvel_adr[robot]
    sim._data.qpos[q : q + 7] = [x, y, z, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    sim._data.qvel[v : v + 6] = 0.0
    mujoco.mj_forward(sim.model, sim._data)


# --- what is written down per tick ----------------------------------------------------------


def field_bytes(state, prefix: str = "") -> dict[str, bytes]:
    """Every field of ``State``: type, shape and bytes."""
    out = {}
    for f in dataclasses.fields(state):
        value = getattr(state, f.name)
        if dataclasses.is_dataclass(value):
            out |= field_bytes(value, f"{prefix}{f.name}.")
        elif isinstance(value, str):
            out[prefix + f.name] = value.encode()
        else:
            raw = np.asarray(value)
            out[prefix + f.name] = f"{raw.dtype.str}{raw.shape}".encode() + raw.tobytes()
    return out


def state_digest(state) -> int:
    """64 bits of a SHA-256 over every field of ``State``."""
    h = hashlib.sha256()
    for name, raw in field_bytes(state).items():
        h.update(f"{name}:{len(raw)}:".encode() + raw)
    return int.from_bytes(h.digest()[:8], "little")


class Trace:
    def __init__(self) -> None:
        self.columns: dict[str, list] = defaultdict(list)
        self.events: list[list] = []

    def add(self, sim, sent, state) -> None:
        row = len(self.columns["pose"])
        azimuth, speed, _ = sim.module_state()
        wheel, stator, bus = sim.module_drive_state()
        for name, value in dict(
            sent_chassis=sent.chassis,
            sent_intake=sent.intake_active,
            sent_extake=sent.extake,
            sent_wrist=sent.wrist_cmd,
            applied=state.robot_last_controls,
            match_state=state.match.match_state,
            pose=state.robot_pose,
            z=state.robot_z,
            quat=state.robot_quat,
            vel=state.robot_vel,
            hopper=state.robot_hopper,
            wrist=sim._wrist.u,
            module_azimuth=azimuth,
            module_setpoint=speed,
            wheel_speed=wheel,
            stator_current=stator,
            bus_voltage=bus,
            accessory_current=sim.power_state()[0],
            state_digest=np.uint64(state_digest(state)),
        ).items():
            self.columns[name].append(np.array(value))
        for e in sim.last_events:
            kind = getattr(e, "kind", None) or e.type.value
            self.events.append(
                [row, str(getattr(kind, "value", kind)), int(getattr(e, "robot", -1)), repr(e.data)]
            )

    def note(self, **values) -> None:
        for name, value in values.items():
            self.columns[name].append(np.array(value))

    def __getitem__(self, name: str) -> np.ndarray:
        return np.array(self.columns[name])

    def arrays(self) -> dict[str, np.ndarray]:
        return {name: np.array(column) for name, column in self.columns.items()}

    def when(self, kind: str, robot: int | None = None) -> list[int]:
        return [t for t, k, r, _ in self.events if k == kind and robot in (None, r)]


def play(case: Case, build: str, *, ticks: int | None = None, sim=None, each=None) -> Trace:
    """Run a case with its scripted commands. ``each(sim, trace)`` runs after every tick."""
    sim = sim or case.sim(build)
    sim.reset(sim.config.seed)
    for p in case.place:
        put(sim, p["robot"], p["pose"], p["z"])
    trace = Trace()
    for t in range(case.ticks if ticks is None else ticks):
        if t == case.match_start:
            sim.start_match()
        sent = case.controls(t, sim.config.num_robots)
        trace.add(sim, sent, sim.step(sent))
        if each is not None:
            each(sim, trace)
    return trace


def first_difference(a: np.ndarray, b: np.ndarray) -> int | None:
    """The first tick at which two columns differ in any bit."""
    if a.dtype != b.dtype or a.shape[1:] != b.shape[1:]:
        return 0
    pairs = zip(a, b, strict=False)
    short = min(len(a), len(b)) if len(a) != len(b) else None
    return next((t for t, (x, y) in enumerate(pairs) if x.tobytes() != y.tobytes()), short)


# --- RAYHIT ---------------------------------------------------------------------------------


@contextlib.contextmanager
def ray_calls():
    """Every ray cast while this is open: (geom hit or -1, distance)."""
    import mujoco

    real, calls = mujoco.mj_ray, []

    def cast(model, data, start, direction, groups, static, body, geom, *rest):
        distance = real(model, data, start, direction, groups, static, body, geom, *rest)
        calls.append((int(geom[0]), float(distance)))
        return distance

    mujoco.mj_ray = cast
    try:
        yield calls
    finally:
        mujoco.mj_ray = real


def play_with_rays(case: Case, build: str, *, ticks: int | None = None) -> tuple[Trace, list[str]]:
    """Adds, per tick, robot and wheel: the geom under the wheel, its distance, the support."""
    import mujoco

    sim = case.sim(build)
    names: list[str] = ["nothing"]

    def name(geom: int) -> int:
        text = "nothing"
        if geom >= 0:
            text = mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_GEOM, geom) or f"geom {geom}"
        if text not in names:
            names.append(text)
        return names.index(text)

    with ray_calls() as calls:

        def each(sim, trace) -> None:
            if len(calls) != 4 * len(sim._body_ids):
                raise RuntimeError(f"expected one ray per wheel and tick, saw {len(calls)} rays")
            by_robot = [calls[4 * i : 4 * i + 4] for i in range(len(sim._body_ids))]
            trace.note(
                ray_geom=np.array([[name(g) for g, _ in rows] for rows in by_robot], np.int32),
                ray_distance=[[d for _, d in rows] for rows in by_robot],
                support=sim._drivetrain.wheel_support(),
            )
            calls.clear()

        trace = play(case, build, ticks=ticks, sim=sim, each=each)
    return trace, names


def capture_rayhit(out: Path, build: str) -> None:
    (case,) = load_cases("crest_and_pile").values()
    trace, names = play_with_rays(case, build)
    hits = np.array(names)[trace["ray_geom"]]
    summary = {
        entry["name"]: {
            "wheel_ticks_by_geom": _counts(hits[:, i]),
            "lowest_support": float(trace["support"][:, i].min()),
            "ticks_with_a_wheel_unsupported": int((trace["support"][:, i] < 1).any(axis=1).sum()),
            "rest_pose": trace["pose"][-1, i].tolist(),
        }
        for i, entry in enumerate(case.config["robots"])
    }
    save(out, trace.arrays() | {"geom_names": np.array(names)}, {"build": build, "robots": summary})


def _counts(values: np.ndarray) -> dict[str, int]:
    names, counts = np.unique(values, return_counts=True)
    return {str(n): int(c) for n, c in sorted(zip(names, counts, strict=True))}


# --- LOCKOUT-STRICT -------------------------------------------------------------------------


def play_lockout(case: Case, *, ticks: int | None = None) -> Trace:
    """The app's own polling, with a driver whose stick never moves."""
    from pwrdrive.app import cli
    from pwrdrive.control.keyboard import KeyboardSource
    from pwrdrive.control.source import RobotCommand

    class Held(KeyboardSource):
        def poll(self) -> RobotCommand:
            return RobotCommand(vx=case.extra["held_mps"])

    sim = case.sim("box")
    config = sim.config
    state = sim.reset(config.seed)
    sources = cli._build_sources(config, keyboard=Held(config.robot_params))
    autons = cli._build_auton_sources(config)
    human = cli._auto_human_drive_mask(config, sources)
    trace = Trace()
    for t in range(case.ticks if ticks is None else ticks):
        if t == case.match_start:
            sim.start_match()
        sent = cli._controls_from_sources(sources, state, config.num_robots, autons, human)
        state = sim.step(sent)
        trace.add(sim, sent, state)
    return trace


def capture_lockout(out: Path) -> None:
    arrays, summary = {}, {}
    for case in load_cases("p0_lockout_strict").values():
        trace = play_lockout(case)
        auto = np.flatnonzero(trace["match_state"] == 1)
        held = trace["applied"][auto, 0, 0] == case.extra["held_mps"]
        summary[case.id] = {
            "auto_ticks": [int(auto[0]), int(auto[-1])],
            "auto_ticks_with_the_held_command_applied": auto[held].tolist()[:10],
            "how_many": int(held.sum()),
            "events": trace.events,
        }
        arrays |= {f"{case.id}/{k}": v for k, v in trace.arrays().items()}
    save(out, arrays, {"build": "box", "cases": summary})


# --- REC-LEGACY -----------------------------------------------------------------------------


@contextlib.contextmanager
def _fixed_clock():
    """The recorder writes the time into the header. One fixed time makes two files comparable."""
    from pwrdrive.record import writer

    class Clock(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 1, tzinfo=tz)

    real, writer.datetime = writer.datetime, Clock
    try:
        yield
    finally:
        writer.datetime = real


def record_session(folder: Path, build: str) -> Trace:
    from pwrdrive.record.writer import ParquetRecorder

    (case,) = load_cases("p0_recording").values()
    config = config_of(case.config | {"field_file": FIELD}, build)
    sim = build_sim(config, build)
    with _fixed_clock():
        recorder = ParquetRecorder(config, folder / "session.parquet")

        def each(sim, trace) -> None:
            t = len(trace.columns["pose"]) - 1
            recorder.record(t, sim.state(), case.controls(t, config.num_robots), sim.last_events)

        trace = play(case, build, sim=sim, each=each)
        recorder.close()
    if recorder.dropped_ticks:
        raise RuntimeError(f"the recorder dropped {recorder.dropped_ticks} ticks: record again")
    return trace


def resimulate(session: Path, build: str, *, ticks: int | None = None) -> dict:
    """Step a fresh simulator through a recording's commands and compare every tick's State."""
    from pwrdrive.record.reader import SessionReader

    reader = SessionReader(session)
    sim = build_sim(reader.rebuild_config(), build)
    sim.reset(reader.header.seed)
    position, speed, unequal = [], [], []
    for t in range(reader.num_ticks if ticks is None else ticks):
        if t == reader.header.match_start_tick:
            sim.start_match()
        live, kept = sim.step(reader.controls_at(t)), reader.state_at(t)
        a, b = field_bytes(live), field_bytes(kept)
        unequal.append(sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k)))
        gap = live.robot_pose[:, :2].astype(float) - kept.robot_pose[:, :2].astype(float)
        position.append(float(np.linalg.norm(gap, axis=1).max()))
        gap = live.robot_vel[:, :3].astype(float) - kept.robot_vel[:, :3].astype(float)
        speed.append(float(np.linalg.norm(gap, axis=1).max()))
    wrong = [t for t, fields in enumerate(unequal) if fields]
    return {
        "ticks": len(unequal),
        "ticks_that_differ": len(wrong),
        "first_tick_that_differs": wrong[0] if wrong else None,
        "fields_there": unequal[wrong[0]] if wrong else [],
        "first_tick_1_mm_apart": next((t for t, gap in enumerate(position) if gap > 1e-3), None),
        "position_there_m": position[wrong[0]] if wrong else 0.0,
        "speed_there_mps": speed[wrong[0]] if wrong else 0.0,
        "largest_position_m": max(position),
        "largest_speed_mps": max(speed),
    }


def capture_recording(out: Path, build: str) -> None:
    trace = record_session(out, build)
    results = {f"on the {b} build": resimulate(out / "session.parquet", b) for b in ("box", "cad")}
    about = {"build": build, "events": trace.events, "resimulated": results}
    save(out, trace.arrays(), about)


# --- EN-CONTROLS ----------------------------------------------------------------------------


def nearest_ball_to_mouth(sim, robot: int = 0) -> float:
    """Distance (m) from the centre of the nearest loose ball to the surface of the roller."""
    from pwrdrive.core.fuel import FuelState
    from pwrdrive.core.intake import _dist_to_segment
    from pwrdrive.core.model import INTAKE_RADIUS

    x, y, z, yaw = sim._robot_pose4()[robot]
    balls = sim._fuel.positions(sim._data)[sim._fuel.state == FuelState.IN_PLAY]
    if len(balls) == 0:
        return float("inf")
    c, s = np.cos(yaw), np.sin(yaw)
    d = balls - [x, y, z]
    local = np.stack((c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]), axis=1)
    a, b = sim._intake.roller_segment(sim._wrist.u[robot])
    return float(_dist_to_segment(local, a, b).min() - INTAKE_RADIUS)


def play_enabled(case: Case, *, ticks: int | None = None) -> Trace:
    def each(sim, trace) -> None:
        trace.note(ball_to_mouth=nearest_ball_to_mouth(sim))

    return play(case, "box", ticks=ticks, each=each)


def capture_enable(out: Path) -> None:
    arrays, summary = {}, {}
    for case in load_cases("p0_enable_controls").values():
        trace = play_enabled(case)
        steps = np.linalg.norm(np.diff(trace["pose"][:, 0, :2], axis=0), axis=1)
        summary[case.id] = {
            "launches": trace.when("FIRED"),
            "captures": trace.when("CAPTURE"),
            "extakes": trace.when("EXTAKE"),
            "travelled_m": float(steps.sum()),
            "events": trace.events,
        }
        arrays |= {f"{case.id}/{k}": v for k, v in trace.arrays().items()}
    save(out, arrays, {"build": "box", "cases": summary})


# --- BUMP-OUTCOMES --------------------------------------------------------------------------


def stick_controls(axes: list[int], buttons: list[int]):
    """What the flightstick source and the app make of one report, held: raw 16 bit axes in,
    ``Controls`` out."""
    from pwrdrive.app.cli import _controls_from_sources
    from pwrdrive.config.models import RobotParams
    from pwrdrive.control.flightstick import FlightstickSource
    from pwrdrive.control.stick import BUTTONS_AT, REPORT_ID, REPORT_LEN, decode

    report = bytearray(REPORT_LEN)
    report[0] = REPORT_ID
    report[1:17] = b"".join(a.to_bytes(2, "little") for a in axes)
    report[BUTTONS_AT : BUTTONS_AT + 4] = sum(1 << b for b in buttons).to_bytes(4, "little")
    sample = decode(report, 1)

    class Reader:
        reports = 1

        def clock(self):
            return 1

        def latest(self):
            return sample

        def take(self):
            return [sample]

    source = FlightstickSource(RobotParams(), Reader())
    return _controls_from_sources([source], None, 1)


def bump_stimuli() -> dict[str, dict]:
    out = {}
    for case in load_cases("p0_bump_outcomes").values():
        c = stick_controls(case.extra["axes"], case.extra["buttons"])
        out[case.id] = {
            "chassis": c.chassis[0].tolist(),
            "intake": bool(c.intake_active[0]),
            "extake": bool(c.extake[0]),
            "wrist": next(k for k, v in WRISTS.items() if v == c.wrist_cmd[0]),
        }
    return out


def play_bump(case: Case, stimulus: dict, *, build: str = "box", ticks: int | None = None) -> Trace:
    held = dataclasses.replace(case, drive=({"robot": 0, "from": 0, **stimulus},))
    return play(held, build, ticks=ticks)


def bump_outcome(trace: Trace) -> tuple[str, int]:
    """CROSSED at the first tick past the far toe, having been up on the bump, or STRANDED at the
    first of 100 ticks in which the robot, up on the bump, stays under 0.05 m/s."""
    x, z = trace["pose"][:, 0, 0], trace["z"][:, 0]
    speed = np.linalg.norm(trace["vel"][:, 0, :2], axis=1)
    past = np.flatnonzero(x > FAR_TOE_X)
    if len(past) and z[: past[0]].max() - z[0] > 0.1:
        return "CROSSED", int(past[0])
    still = (speed < STILL_MPS) & (z - z[0] > 0.05) & (np.abs(x - CREST_X) < 0.7)
    run = 0
    for t, s in enumerate(still):
        run = run + 1 if s else 0
        if run == STILL_TICKS:
            return "STRANDED", t - STILL_TICKS + 1
    return "UNDECIDED", len(x)


def capture_bump(out: Path, stimuli: dict) -> None:
    arrays, summary = {}, {}
    for case in load_cases("p0_bump_outcomes").values():
        trace = play_bump(case, stimuli[case.id])
        outcome, tick = bump_outcome(trace)
        summary[case.id] = {
            "axes": case.extra["axes"],
            "buttons": case.extra["buttons"],
            "controls": stimuli[case.id],
            "outcome": outcome,
            "tick": tick,
        }
        arrays |= {f"{case.id}/{k}": v for k, v in trace.arrays().items()}
    save(out, arrays, {"build": "box", "cases": summary})


# --- CADFRAMES ------------------------------------------------------------------------------


def scene_state(sim) -> dict[str, np.ndarray]:
    """Everything a picture of the scene depends on, joints by name."""
    import mujoco

    model = sim.model
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(model.njnt)]
    width = {0: 7, 1: 4, 2: 1, 3: 1}
    qpos = np.zeros((model.njnt, 7))
    for j in range(model.njnt):
        a, w = model.jnt_qposadr[j], width[int(model.jnt_type[j])]
        qpos[j, :w] = sim._data.qpos[a : a + w]
    s = sim.state()
    return {
        "joint_names": np.array(names),
        "joint_type": model.jnt_type.copy(),
        "joint_qpos": qpos,
        "turret": sim._shooting.shooter.turret.copy(),
        "wrist": sim._wrist.u.copy(),
        "robot_pose": s.robot_pose,
        "robot_z": s.robot_z,
        "robot_quat": s.robot_quat,
        "hopper": s.robot_hopper,
        "fuel_pos": s.fuel_pos,
        "state_digest": np.uint64(state_digest(s)),
    }


def render_views(sim) -> dict[str, np.ndarray]:
    from pwrdrive.render.cameras import CAMERA_ORDER, FeedRenderer
    from pwrdrive.render.driver_view import DriverViewRenderer
    from pwrdrive.render.topdown import TopDownRenderer

    out = {}
    with contextlib.closing(TopDownRenderer(sim)) as top:
        out["topdown"] = top.render().copy()
    with contextlib.closing(FeedRenderer(sim, 0)) as feeds:
        out |= {f"feed_{cam}": feeds.render(cam).copy() for cam in CAMERA_ORDER}
    # The driver view sets the model-wide field of view and leaves it so.
    fovy = float(sim.model.vis.global_.fovy)
    with contextlib.closing(DriverViewRenderer(sim, sim.robot_alliance_names[0])) as eye:
        out["driver"] = eye.render().copy()
    sim.model.vis.global_.fovy = fovy
    return out


def capture_frames(out: Path) -> None:
    from PIL import Image

    summary = {}
    for case in load_cases("p0_cad_frames").values():
        sim = case.sim("cad")
        shots = case.extra["frames"]

        def each(sim, trace, case=case, shots=shots) -> None:
            tick = len(trace.columns["pose"])
            if tick not in shots:
                return
            name = f"{case.id}_{tick}"
            state = scene_state(sim)
            np.savez_compressed(out / f"{name}.state.npz", **state)
            for view, rgb in render_views(sim).items():
                Image.fromarray(rgb).save(out / f"{name}.{view}.png")
            summary[name] = {
                "case": case.id,
                "after_ticks": tick,
                "alliance_of_the_camera_robot": sim.robot_alliance_names[0],
                "robots": sim.config.num_robots,
                "wrist": state["wrist"].tolist(),
                "turret": state["turret"].tolist(),
                "hopper": state["hopper"].tolist(),
            }

        play(case, "cad", sim=sim, each=each)
    save(out, {}, {"build": "cad", "states": summary})


# --- BOXCAD-DELTA ---------------------------------------------------------------------------

BUILDS = {
    "box": ("box", False, False),
    "cad": ("cad", False, False),
    "cad, rays on colliders only": ("cad", True, False),
    "cad, no forward pass": ("cad", False, True),
    "cad, neither": ("cad", True, True),
}


@contextlib.contextmanager
def without(rays: bool, forward: bool):
    """Take one or both of the CAD build's two effects out of ``Sim.step``."""
    import mujoco

    real_ray, real_forward = mujoco.mj_ray, mujoco.mj_forward

    def ray(model, data, start, direction, _groups, *rest):
        return real_ray(model, data, start, direction, COLLIDERS, *rest)

    if rays:
        mujoco.mj_ray = ray
    if forward:
        mujoco.mj_forward = lambda _model, _data: None
    try:
        yield
    finally:
        mujoco.mj_ray, mujoco.mj_forward = real_ray, real_forward


def play_build(case: Case, name: str, *, ticks: int | None = None) -> Trace:
    build, rays, forward = BUILDS[name]
    sim = case.sim(build)
    sim.reset(sim.config.seed)
    trace = Trace()
    with without(rays, forward):
        for t in range(case.ticks if ticks is None else ticks):
            sent = case.controls(t, sim.config.num_robots)
            trace.add(sim, sent, sim.step(sent))
    return trace


def apart(a: Trace | dict, b: Trace | dict) -> dict[str, np.ndarray]:
    """Per tick, the largest difference over the robots in position, speed and yaw."""
    pa, pb = a["pose"].astype(float), b["pose"].astype(float)
    va, vb = a["vel"].astype(float), b["vel"].astype(float)
    turn = (pa[..., 2] - pb[..., 2] + np.pi) % (2 * np.pi) - np.pi
    return {
        "position_m": np.linalg.norm(pa[..., :2] - pb[..., :2], axis=2).max(axis=1),
        "speed_mps": np.linalg.norm(va[..., :3] - vb[..., :3], axis=2).max(axis=1),
        "yaw_rad": np.abs(turn).max(axis=1),
    }


def capture_delta(out: Path) -> None:
    arrays, summary = {}, {}
    for case in load_cases("p0_boxcad_delta").values():
        runs = {name: play_build(case, name) for name in BUILDS}
        summary[case.id] = {}
        for name, run in runs.items():
            key = f"{case.id}/{name}"
            arrays |= {f"{key}/{k}": run[k] for k in ("pose", "z", "vel", "state_digest")}
            if name == "box":
                continue
            gap = apart(runs["box"], run)
            arrays |= {f"{key}/{k}": v for k, v in gap.items()}
            first = first_difference(runs["box"]["state_digest"], run["state_digest"])
            summary[case.id][name] = {
                "first_tick_that_differs": first,
                **{f"largest_{k}": float(v.max()) for k, v in gap.items()},
                **{f"last_{k}": float(v[-1]) for k, v in gap.items()},
            }
    save(out, arrays, {"cases": summary})


# --- files ----------------------------------------------------------------------------------


def save(out: Path, arrays: dict[str, np.ndarray], about: dict) -> None:
    from importlib.metadata import version

    if arrays:
        np.savez_compressed(out / "trace.npz", **arrays)
    about = about | {"versions": {p: version(p) for p in ("mujoco", "numpy")}}
    (out / "about.json").write_text(json.dumps(about, indent=1) + "\n")


FIXTURES = {
    "RAYHIT-BOX-V1": functools.partial(capture_rayhit, build="box"),
    "RAYHIT-CAD-V1": functools.partial(capture_rayhit, build="cad"),
    "LOCKOUT-STRICT-V1": capture_lockout,
    "REC-LEGACY-BOX-V1": functools.partial(capture_recording, build="box"),
    "REC-LEGACY-CAD-V1": functools.partial(capture_recording, build="cad"),
    "EN-CONTROLS-V1": capture_enable,
    "BUMP-OUTCOMES-V1": capture_bump,
    "CADFRAMES-V1": capture_frames,
    "BOXCAD-DELTA-V1": capture_delta,
}


def record(args) -> None:
    import pwrdrive

    if Path(pwrdrive.__file__).resolve().parents[1] != args.expect_root.resolve():
        sys.exit(f"recording {pwrdrive.__file__}, not {args.expect_root}")
    more = {}
    if args.id == "BUMP-OUTCOMES-V1":
        more["stimuli"] = json.loads(os.environ["P0_BUMP_STIMULI"])
    args.to.mkdir(parents=True)
    FIXTURES[args.id](args.to, **more)


def checkout(commit: str, folder: Path) -> tuple[Path, str]:
    """The commit in a clone of its own, so that the recorder's header names that commit."""
    tree = folder / "tree"

    def git(*command: str) -> str:
        done = subprocess.run(["git", *command], check=True, capture_output=True, text=True)
        return done.stdout.strip()

    sha = git("-C", str(REPO), "rev-parse", "--verify", f"{commit}^{{commit}}")
    git("clone", "--quiet", "--shared", "--no-checkout", str(REPO), str(tree))
    git("-C", str(tree), "checkout", "--quiet", "--detach", sha)
    (tree / "assets" / "build").symlink_to(REPO / "assets" / "build")
    return tree, sha


def capture(args) -> None:
    stimuli = json.dumps(bump_stimuli())
    with tempfile.TemporaryDirectory(prefix="p0_traces_") as scratch:
        tree, sha = checkout(args.commit, Path(scratch))
        for fixture in args.only or FIXTURES:
            target = args.to / fixture
            if target.exists():
                sys.exit(f"{target} exists. A fixture is never overwritten")
            folders = []
            for seed in ("0", "1"):
                folder = Path(scratch) / seed / fixture
                env = os.environ | {
                    "PYTHONPATH": str(tree),
                    "PYTHONHASHSEED": seed,
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "SDL_VIDEODRIVER": "dummy",
                    "P0_BUMP_STIMULI": stimuli,
                }
                command = [sys.executable, str(Path(__file__).resolve()), "record", fixture]
                command += ["--to", str(folder), "--expect-root", str(tree)]
                done = subprocess.run(command, cwd=tree, env=env, capture_output=True, text=True)
                if done.returncode:
                    sys.exit(f"{fixture} failed:\n{done.stdout[-2000:]}\n{done.stderr[-4000:]}")
                folders.append(folder)
            unequal = [
                p.name
                for p in sorted(folders[0].iterdir())
                if p.read_bytes() != (folders[1] / p.name).read_bytes()
            ]
            if unequal:
                sys.exit(f"{fixture}: two runs differ in {', '.join(unequal)}")
            args.to.mkdir(parents=True, exist_ok=True)
            shutil.copytree(folders[0], target)
            print(f"{fixture}: two equal runs of {sha[:7]} in {target}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("capture")
    p.add_argument("--commit", required=True)
    p.add_argument("--only", nargs="*", choices=FIXTURES)
    p.add_argument("--to", type=Path, required=True)
    p.set_defaults(run=capture)
    p = sub.add_parser("record", help="one run of the code on PYTHONPATH")
    p.add_argument("id", choices=FIXTURES)
    p.add_argument("--to", type=Path, required=True)
    p.add_argument("--expect-root", type=Path, required=True)
    p.set_defaults(run=record)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
