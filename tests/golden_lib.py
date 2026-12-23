"""Golden sessions: scripted runs of the real app loop, digested per tick and per field.

Encoding, file layout and the delta rule are documented in tests/golden/README.md.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import enum
import hashlib
import json
import os
import platform
import struct
import sys
import tempfile
import time
import tomllib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SCENARIOS = REPO / "tests" / "scenarios"
GOLDEN = REPO / "tests" / "golden"
STREAMS = ("D_state", "D_controls", "D_events", "D_drive", "D_ui")
VARIANTS = {"box": "box", "cad": "cadhist_accidental_physics"}

# Control schema V3 without its version string: a later schema adds a stream, not a leaf here.
CONTROL_LEAVES = ("chassis", "intake_active", "extake", "shoot", "wrist_cmd")
DRIVE_LEAVES = (
    "module_state.azimuth",
    "module_state.commanded_speed",
    "module_state.commanded_azimuth",
    "module_drive_state.wheel_speed",
    "module_drive_state.stator_current",
    "module_drive_state.bus_voltage",
    "power_state.accessory_current",
    "power_state.flywheel_rpm",
    "power_state.bus_voltage",
    "power_state.browned_out",
)
# The camera panel exists only with the CAD scene, so these two differ from the box by design.
WINDOW_LEAVES = frozenset({"D_ui.window_size", "D_ui.toasts"})
UI_LEAVES = ("banner", "toasts", "help_visible", "source_labels", "window_size", "shot_message")


def fixture_store() -> Path:
    default = "/Volumes/T9/pwrdrive-work/sim-restoration/fixtures/v1"
    return Path(os.environ.get("PWRDRIVE_FIXTURES", default))


# --- encoding ---------------------------------------------------------------------------


def encode(value) -> bytes:
    if value is None:
        return b"n"
    if isinstance(value, np.ndarray):
        head = f"a{value.dtype.str}{value.shape}|".encode()
        return head + np.ascontiguousarray(value).tobytes()
    if isinstance(value, np.generic):
        return encode(np.asarray(value))
    if isinstance(value, bool):
        return b"b1" if value else b"b0"
    if isinstance(value, enum.Enum):
        return b"e" + encode(value.name)
    if isinstance(value, int):
        return b"i" + struct.pack("<q", value)
    if isinstance(value, float):
        return b"f" + struct.pack("<d", value)
    if isinstance(value, str):
        raw = value.encode()
        return b"s" + struct.pack("<I", len(raw)) + raw
    if isinstance(value, (tuple, list)):
        return b"t" + struct.pack("<I", len(value)) + b"".join(encode(v) for v in value)
    if dataclasses.is_dataclass(value):
        return b"d" + encode([(f.name, getattr(value, f.name)) for f in dataclasses.fields(value)])
    raise TypeError(f"no golden encoding for {type(value)!r}")


def leaves(obj, prefix: str = "") -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    for f in dataclasses.fields(obj):
        value = getattr(obj, f.name)
        if dataclasses.is_dataclass(value):
            out |= leaves(value, f"{prefix}{f.name}.")
        else:
            out[prefix + f.name] = encode(value)
    return out


def _sha(raw: bytes) -> bytes:
    return hashlib.sha256(raw).digest()


class Digests:
    """Full SHA-256 of every leaf on every tick, for the five streams."""

    def __init__(self) -> None:
        self.leaf: dict[str, dict[str, list[bytes]]] = {s: {} for s in STREAMS}

    def add(self, stream: str, encoded: dict[str, bytes]) -> None:
        for name, raw in encoded.items():
            self.leaf[stream].setdefault(name, []).append(_sha(raw))

    def ticks(self, stream: str) -> int:
        lengths = {len(column) for column in self.leaf[stream].values()}
        return lengths.pop() if len(lengths) == 1 else -1


# --- scenarios --------------------------------------------------------------------------


@dataclass(frozen=True)
class Scenario:
    id: str
    ticks: int
    flags: tuple[str, ...]
    base_config: str | None
    config: dict
    pad: bool
    timeline: tuple[tuple, ...]

    @classmethod
    def load(cls, scenario_id: str) -> Scenario:
        name = scenario_id.lower().replace("-", "_").removeprefix("g_")
        path = SCENARIOS / f"golden_{name}.toml"
        raw = tomllib.loads(path.read_text())
        ticks = [entry[0] for entry in raw["timeline"]]
        if raw["id"] != scenario_id or ticks != sorted(ticks) or ticks[-1:] > [raw["ticks"]]:
            raise ValueError(f"{path}: wrong id, or timeline out of order or past the end")
        return cls(
            id=raw["id"],
            ticks=raw["ticks"],
            flags=tuple(raw.get("flags", ())),
            base_config=raw.get("base_config"),
            config=raw.get("config", {}),
            pad=raw.get("pad", False),
            timeline=tuple(tuple(e) for e in raw["timeline"]),
        )

    def resolved_config(self, variant: str, render_fps: int) -> dict:
        import pwrdrive
        from pwrdrive.config import Config

        root = Path(pwrdrive.__file__).resolve().parents[1]
        base = tomllib.loads((root / self.base_config).read_text()) if self.base_config else {}
        merged = _merge(base, self.config)
        render = merged.setdefault("render", {})
        render["fps"] = render["feed_fps"] = render_fps
        if variant == "box":
            render["meshes"] = False
        else:
            render.pop("meshes", None)
        # The sessions were captured with the old intake, which held balls until the trigger, with
        # the shooter every robot had, and on bumps of the wrong size.
        merged["our_intake"] = merged["our_shooter"] = {"enabled": False}
        merged.setdefault("field_file", "assets/field/rebuilt_2026.toml")
        merged.setdefault("robot_params", {}).setdefault("belly_drag_at_contact", False)
        entries = Config.model_validate(merged).robots
        merged["robots"] = [r.model_dump(mode="json", exclude_none=True) for r in entries]
        merged["robots"][0]["stores_balls"] = True
        return merged


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for key, value in over.items():
        nested = isinstance(value, dict) and isinstance(out.get(key), dict)
        out[key] = _merge(out[key], value) if nested else value
    return out


def dump_toml(table: dict, prefix: str = "") -> str:
    scalars, tables = [], []
    for name, value in table.items():
        key = name if name.replace("_", "").replace("-", "").isalnum() else json.dumps(name)
        if isinstance(value, dict):
            tables.append(f"\n[{prefix}{key}]\n" + dump_toml(value, f"{prefix}{key}."))
        elif isinstance(value, list) and value and isinstance(value[0], dict):
            tables += [f"\n[[{prefix}{key}]]\n" + dump_toml(v, f"{prefix}{key}.") for v in value]
        else:
            scalars.append(f"{key} = {json.dumps(value, ensure_ascii=False)}\n")
    return "".join(scalars + tables)


# --- the edge: time, keys and pads ------------------------------------------------------


class _Keys:
    def __init__(self) -> None:
        self.down: set[int] = set()

    def __getitem__(self, key: int) -> bool:
        return key in self.down


class _StubPad:
    """What SDL reports for one wired Xbox pad: triggers rest at -1."""

    def __init__(self) -> None:
        self.axes = [0.0, 0.0, -1.0, 0.0, 0.0, -1.0]
        self.buttons = [0] * 11

    def init(self) -> None: ...
    def get_instance_id(self) -> int:
        return 7

    def get_name(self) -> str:
        return "Xbox Series X Controller"

    def get_guid(self) -> str:
        return "golden-stub"

    def get_numaxes(self) -> int:
        return len(self.axes)

    def get_numbuttons(self) -> int:
        return len(self.buttons)

    def get_axis(self, axis: int) -> float:
        return self.axes[axis]

    def get_button(self, button: int) -> int:
        return self.buttons[button]


class _Edge:
    def __init__(self, scenario: Scenario, ticks: int) -> None:
        import pygame

        self.pg = pygame
        self.now_ms = 0
        self.steps = 0
        self.keys = _Keys()
        self.pad = _StubPad()
        self._last = ticks - 1
        self._script: dict[int, list[tuple]] = {}
        for tick, *action in scenario.timeline:
            self._script.setdefault(tick, []).append(tuple(action))
        self._real_event_get = pygame.event.get

    def _act(self, verb: str, *args) -> None:
        pg = self.pg
        if verb in ("down", "up", "tap"):
            key = pg.key.key_code(args[0])
            if verb != "up":
                pg.event.post(pg.event.Event(pg.KEYDOWN, key=key))
            if verb == "down":
                self.keys.down.add(key)
            else:
                pg.event.post(pg.event.Event(pg.KEYUP, key=key))
                self.keys.down.discard(key)
        elif verb == "plug":
            pg.event.post(pg.event.Event(pg.JOYDEVICEADDED, device_index=0))
        elif verb == "unplug":
            pg.event.post(pg.event.Event(pg.JOYDEVICEREMOVED, instance_id=7))
        elif verb == "axis":
            self.pad.axes[args[0]] = float(args[1])
        elif verb == "button":
            self.pad.buttons[args[0]] = int(args[1])
        else:
            raise ValueError(f"unknown timeline action {verb!r}")

    def event_get(self, *args, **kwargs):
        if not args and not kwargs:
            for action in self._script.pop(self.steps, ()):
                self._act(*action)
            if self.steps == self._last:
                self.pg.event.post(self.pg.event.Event(self.pg.QUIT))
        return self._real_event_get(*args, **kwargs)

    def clock(self):
        edge = self

        class VirtualClock:
            def tick(self, fps: float = 0) -> int:
                step = round(1000 / fps) if fps else 0
                edge.now_ms += step
                return step

        return VirtualClock()


@contextlib.contextmanager
def _patched(*patches):
    saved = [(obj, name, getattr(obj, name)) for obj, name, _ in patches]
    try:
        for obj, name, value in patches:
            setattr(obj, name, value)
        yield
    finally:
        for obj, name, value in reversed(saved):
            setattr(obj, name, value)


@contextlib.contextmanager
def _environment(pad: bool):
    saved = dict(os.environ)
    os.environ["SDL_VIDEODRIVER"] = os.environ["SDL_AUDIODRIVER"] = "dummy"
    if pad:
        os.environ.pop("PWRDRIVE_NO_JOYSTICK", None)
    else:
        os.environ["PWRDRIVE_NO_JOYSTICK"] = "1"
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


# --- the session ------------------------------------------------------------------------


@dataclass
class Session:
    """One finished run: digests, plus the plain values the activity checks read."""

    scenario: Scenario
    variant: str
    digests: Digests = field(default_factory=Digests)
    epochs: list[dict] = field(default_factory=list)
    trace: dict[str, list] = field(default_factory=dict)
    events: list[tuple[int, str, object]] = field(default_factory=list)
    mesh_count: int = -1
    frames_rendered: dict[str, int] = field(default_factory=dict)
    record_path: Path | None = None
    seconds: float = 0.0

    def __getitem__(self, name: str) -> np.ndarray:
        return np.array(self.trace[name])

    def event_ticks(self, kind: str) -> list[int]:
        return [t for t, k, _ in self.events if k == kind]

    def changes(self, name: str) -> list[tuple[int, object]]:
        values = self.trace[name]
        return [(t, values[t]) for t in range(1, len(values)) if values[t] != values[t - 1]]


def _note(session: Session, **values) -> None:
    for name, value in values.items():
        session.trace.setdefault(name, []).append(value)


class _Observer:
    """Wraps the public calls the app makes. Every wrapper calls the real thing."""

    def __init__(self, session: Session, edge: _Edge, render_delay: float) -> None:
        from pwrdrive.core.sim import Sim
        from pwrdrive.render.hud import HudRenderer
        from pwrdrive.render.pipeline import RenderPipeline
        from pwrdrive.render.topdown import TopDownRenderer

        step, reset, start = Sim.step, Sim.reset, Sim.start_match
        pipe_init, publish, close = (
            RenderPipeline.__init__,
            RenderPipeline.publish,
            RenderPipeline.close,
        )
        render_from = TopDownRenderer.render_from
        texts: list[str] = []

        class BannerText(HudRenderer):
            def _banner(self, surf, w, y, lines, accent, *, height=None):
                texts.extend(text for text, *_ in lines)

        def epoch(kind: str, state) -> None:
            chain = _sha(b"".join(leaves(state).values())).hex()
            entry = {"tick": edge.steps, "kind": kind, "sim_tick": state.tick, "state": chain}
            session.epochs.append(entry)

        def seen_reset(sim, seed):
            state = reset(sim, seed)
            session.mesh_count = int(sim.model.nmesh)
            epoch("reset", state)
            return state

        def seen_start(sim):
            was = sim.match_running
            start(sim)
            if sim.match_running and not was:
                epoch("match_start", sim.state())

        def seen_step(sim, controls):
            sent = {name: getattr(controls, name).copy() for name in CONTROL_LEAVES}
            session.digests.add("D_controls", {n: encode(v) for n, v in sent.items()})
            state = step(sim, controls)
            events = list(sim.last_events)
            session.digests.add("D_state", leaves(state))
            session.digests.add("D_events", {"last_events": encode(events)})
            arrays = [*sim.module_state(), *sim.module_drive_state(), *sim.power_state()]
            drive = zip(DRIVE_LEAVES, map(encode, arrays), strict=True)
            session.digests.add("D_drive", dict(drive))
            for ev in events:
                kind = getattr(ev, "kind", None) or ev.type.name
                session.events.append((edge.steps, str(getattr(kind, "value", kind)), ev))
            _note(
                session,
                sim_tick=state.tick,
                pose=state.robot_pose.copy(),
                hopper=state.robot_hopper.copy(),
                applied=state.robot_last_controls.copy(),
                match_state=state.match.match_state,
                period=state.match.period,
                hub_active=state.match.hub_active.copy(),
                points=state.match.match_points.copy(),
                wrist=sim._wrist.u.copy(),
                shot_exit=state.robot_shot_exit.copy(),
                **sent,
            )
            edge.steps += 1
            return state

        def seen_pipe_init(pipeline, *args, **kwargs):
            pipe_init(pipeline, *args, **kwargs)
            self.hud = BannerText()

        def seen_publish(pipeline, state, labels=None, toasts=None, overlay=None):
            snap = publish(pipeline, state, labels=labels, toasts=toasts, overlay=overlay)
            texts.clear()
            self.hud._phase_banner(None, 0, 0, state.match, snap.overlay)
            shown = dict(
                banner=tuple(texts),
                toasts=(*snap.toasts, *snap.overlay.toasts),
                help_visible=snap.overlay.help_visible,
                source_labels=snap.labels,
                window_size=edge.pg.display.get_surface().get_size(),
                shot_message=snap.overlay.shot_msg,
            )
            session.digests.add("D_ui", {name: encode(shown[name]) for name in UI_LEAVES})
            _note(session, **shown)
            return snap

        def seen_close(pipeline):
            close(pipeline)
            session.frames_rendered = pipeline.frame_counts()

        def slow_render(renderer, *args, **kwargs):
            time.sleep(render_delay)
            return render_from(renderer, *args, **kwargs)

        self.patches = [
            (Sim, "step", seen_step),
            (Sim, "reset", seen_reset),
            (Sim, "start_match", seen_start),
            (RenderPipeline, "__init__", seen_pipe_init),
            (RenderPipeline, "publish", seen_publish),
            (RenderPipeline, "close", seen_close),
        ]
        if render_delay:
            self.patches.append((TopDownRenderer, "render_from", slow_render))


def run_session(
    scenario_id: str,
    variant: str = "box",
    *,
    ticks: int | None = None,
    workdir: Path | None = None,
    render_fps: int = 4,
    render_delay: float = 0.0,
) -> Session:
    scenario = Scenario.load(scenario_id)
    ticks = scenario.ticks if ticks is None else ticks
    session = Session(scenario, variant)
    with _environment(scenario.pad), contextlib.ExitStack() as stack:
        import pygame
        from pygame._sdl2 import controller

        from pwrdrive.app import cli

        if workdir is None:
            workdir = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        config = workdir / f"{scenario.id}.toml"
        config.write_text(dump_toml(scenario.resolved_config(variant, render_fps)))
        argv = ["run", "--config", str(config), *scenario.flags]
        if "--record" in argv:
            session.record_path = workdir / f"{scenario.id}.parquet"
            argv.insert(argv.index("--record") + 1, str(session.record_path))
        edge = _Edge(scenario, ticks)
        observer = _Observer(session, edge, render_delay)
        began = time.perf_counter()
        with _patched(
            (pygame.time, "get_ticks", lambda: edge.now_ms),
            (pygame.time, "Clock", edge.clock),
            (pygame.event, "get", edge.event_get),
            (pygame.key, "get_pressed", lambda: edge.keys),
            (pygame.joystick, "init", lambda: None),
            (pygame.joystick, "get_init", lambda: True),
            (pygame.joystick, "get_count", lambda: 0),
            (pygame.joystick, "Joystick", lambda _index: edge.pad),
            (controller, "init", lambda: None),
            (controller, "is_controller", lambda _index: False),
            *observer.patches,
        ):
            code = cli.main(argv)
        session.seconds = time.perf_counter() - began
    lengths = {s: session.digests.ticks(s) for s in STREAMS}
    if code != 0 or set(lengths.values()) != {ticks}:
        raise RuntimeError(f"{scenario.id}: exit code {code}, ticks per stream {lengths}")
    return session


# --- goldens ----------------------------------------------------------------------------


@dataclass
class Golden:
    """A header (TOML) plus, per stream, a truncated digest per tick and per leaf per tick."""

    header: dict
    tick: dict[str, np.ndarray]
    leaf: dict[str, np.ndarray]

    @property
    def label(self) -> str:
        return f"{self.header['id']} ({self.header['variant']})"

    @property
    def ticks(self) -> int:
        return int(self.header["ticks"])

    def leaves(self, stream: str) -> list[str]:
        return list(self.header["streams"][stream]["leaves"])

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        stem = folder / self.header["id"]
        stem.with_suffix(".toml").write_text(dump_toml(self.header))
        arrays = {f"{s}.tick": self.tick[s] for s in STREAMS}
        arrays |= {f"{s}.leaf": self.leaf[s] for s in STREAMS}
        np.savez_compressed(stem.with_suffix(".npz"), **arrays)

    @classmethod
    def load(cls, path: Path) -> Golden:
        header = tomllib.loads(path.with_suffix(".toml").read_text())
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as npz:
            return cls(
                header,
                {s: npz[f"{s}.tick"] for s in STREAMS},
                {s: npz[f"{s}.leaf"] for s in STREAMS},
            )


def freeze(session: Session, like: Golden | None = None, **provenance) -> Golden:
    """Digest a session. With ``like``, streams cover that golden's leaves, in its order."""
    header = {
        "id": session.scenario.id,
        "variant": session.variant,
        "ticks": session.digests.ticks("D_state"),
        **provenance,
        "epochs": session.epochs,
        "events": dict(sorted(Counter(kind for _, kind, _ in session.events).items())),
        "streams": {},
    }
    tick, leaf = {}, {}
    for stream in STREAMS:
        columns = session.digests.leaf[stream]
        names = [n for n in like.leaves(stream) if n in columns] if like else list(columns)
        rows = [_sha(b"".join(row)) for row in zip(*(columns[n] for n in names), strict=True)]
        header["streams"][stream] = {
            "chain": _sha(b"".join(rows)).hex(),
            "leaves": {n: _sha(b"".join(columns[n])).hex() for n in names},
        }
        tick[stream] = np.array([int.from_bytes(r[:4], "little") for r in rows], np.uint32)
        leaf[stream] = np.array([[d[0] for d in columns[n]] for n in names], np.uint8).T
    return Golden(header, tick, leaf)


@dataclass(frozen=True)
class Difference:
    stream: str
    first_tick: int
    last_tick: int
    count: int
    leaves: tuple[str, ...]
    detail: str = ""

    def __str__(self) -> str:
        names = ", ".join(self.leaves) or "a field the 1-byte digests cannot name"
        return (
            f"{self.stream} first differs at tick {self.first_tick} in {names} "
            f"({self.count} ticks differ, last {self.last_tick}){self.detail}"
        )


def compare(
    golden: Golden, live: Golden, *, ignore_leaves: frozenset[str] = frozenset()
) -> list[Difference]:
    """Every stream that differs. A shorter ``live`` is compared over its own length."""
    n = min(golden.ticks, live.ticks)
    whole = golden.ticks == live.ticks
    found = []
    if live.ticks > golden.ticks:
        found.append(Difference("length", n, live.ticks - 1, live.ticks - n, ("ticks",)))
    for stream in STREAMS:
        ours, theirs = golden.leaves(stream), live.leaves(stream)
        shared = [x for x in ours if x in theirs and f"{stream}.{x}" not in ignore_leaves]
        missing = [x for x in ours if x not in theirs]
        if missing:
            found.append(Difference(stream, 0, n - 1, n, tuple(missing), " (field is gone)"))
        if not shared:
            continue
        a = golden.leaf[stream][:n][:, [ours.index(x) for x in shared]]
        b = live.leaf[stream][:n][:, [theirs.index(x) for x in shared]]
        differs = a != b
        rows = differs.any(axis=1)
        if ours == theirs == shared:
            rows |= golden.tick[stream][:n] != live.tick[stream][:n]
        chains = [g.header["streams"][stream]["leaves"] for g in (golden, live)]
        changed = [x for x in shared if whole and chains[0][x] != chains[1][x]]
        if not rows.any() and not changed:
            continue
        ticks = np.flatnonzero(rows)
        if len(ticks) == 0:
            found.append(Difference(stream, -1, -1, 0, tuple(changed), " (chain hash only)"))
            continue
        first = int(ticks[0])
        at_first = tuple(x for x, d in zip(shared, differs[first], strict=True) if d)
        named = at_first or tuple(changed)
        found.append(Difference(stream, first, int(ticks[-1]), len(ticks), named))
    if golden.header["epochs"][: len(live.header["epochs"])] != live.header["epochs"] or (
        whole and len(golden.header["epochs"]) != len(live.header["epochs"])
    ):
        pairs = zip(golden.header["epochs"], live.header["epochs"], strict=False)
        first = next((a["tick"] for a, b in pairs if a != b), n)
        found.append(Difference("epochs", first, n - 1, 1, ("reset or match start",)))
    return found


def report(golden: Golden, differences: list[Difference]) -> str:
    captured = {k: golden.header.get(k) for k in ("commit", "machine", "versions")}
    lines = [f"{golden.label}: {d}" for d in differences]
    return "\n".join([*lines, f"golden: {captured}", f"here: {versions()} on {machine()}"])


def position_gap(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    """Largest distance (m) between any robot and its counterpart, and the tick it is reached."""
    gap = np.linalg.norm(a[..., :2] - b[..., :2], axis=2).max(axis=1)
    return round(float(gap.max()), 6), int(gap.argmax())


def distance_from_capture(session: Session) -> str:
    """How far the robots went from the captured session, for reading a failure."""
    build = max(b for b in physics_builds() if golden_path(b, session).exists())
    path = fixture_store() / "golden" / str(build) / session.variant
    path /= f"{session.scenario.id}.trace.npz"
    if not path.exists():
        return f"no trace at {path}"
    with np.load(path) as trace:
        n = min(len(trace["pose"]), len(session["pose"]))
        gap, tick = position_gap(trace["pose"][:n], session["pose"][:n])
    return f"robots up to {gap:.6f} m from the captured ones, at tick {tick}"


def golden_path(build: int, session: Session, root: Path = GOLDEN) -> Path:
    return root / str(build) / VARIANTS[session.variant] / f"{session.scenario.id}.toml"


def new_leaves(golden: Golden, session: Session) -> list[str]:
    return [
        f"{stream}.{name}"
        for stream in STREAMS
        for name in session.digests.leaf[stream]
        if name not in golden.leaves(stream)
    ]


# --- physics builds and the delta rule ---------------------------------------------------


def physics_builds(root: Path = GOLDEN) -> list[int]:
    return sorted(int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit())


def newest(
    scenario_id: str, variant: str, root: Path = GOLDEN, below: int | None = None
) -> Golden | None:
    for build in reversed(physics_builds(root)):
        path = root / str(build) / VARIANTS[variant] / f"{scenario_id}.toml"
        if (below is None or build < below) and path.exists():
            return Golden.load(path)
    return None


def delta_for(build: int, root: Path = GOLDEN) -> dict | None:
    found = [tomllib.loads(p.read_text()) for p in sorted(root.glob("DELTA-*.toml"))]
    matching = [d for d in found if d["physics_build"] == build]
    if len(matching) > 1:
        raise ValueError(f"physics build {build} has {len(matching)} delta files")
    return matching[0] if matching else None


def _allowed(rule: dict, golden: Golden, difference: Difference) -> bool:
    return (
        rule["scenario"] == golden.header["id"]
        and rule["variant"] == golden.header["variant"]
        and difference.stream in rule["streams"]
        and rule["first_tick"] <= difference.first_tick
        and difference.last_tick <= rule["last_tick"]
    )


def delta_problems(root: Path = GOLDEN) -> list[str]:
    """What is wrong with the goldens of every physics build after the first."""
    problems = []
    for build in physics_builds(root)[1:]:
        delta = delta_for(build, root)
        if delta is None:
            problems.append(f"physics build {build} has no DELTA file")
            continue
        stated = {
            (r["scenario"], r["variant"])
            for r in (*delta.get("may_change", ()), *delta.get("must_not_change", ()))
        }
        first = root / str(physics_builds(root)[0])
        for variant, folder in VARIANTS.items():
            for path in sorted((first / folder).glob("*.toml")):
                if (path.stem, variant) not in stated:
                    problems.append(f"{delta['fix']} says nothing about {path.stem} ({variant})")
            for path in sorted((root / str(build) / folder).glob("*.toml")):
                new, old = Golden.load(path), newest(path.stem, variant, root, below=build)
                if old is None:
                    problems.append(f"{delta['fix']}: {new.label} has no earlier golden")
                    continue
                for d in compare(old, new):
                    if not any(_allowed(r, old, d) for r in delta.get("may_change", ())):
                        problems.append(f"{delta['fix']} does not allow {new.label}: {d}")
                if any(old.leaves(s) != new.leaves(s) for s in STREAMS):
                    problems.append(f"{new.label}: a stream never changes its fields")
    return problems


# --- running one session as a process ---------------------------------------------------


def machine() -> str:
    return f"{platform.system()} {platform.release()} {platform.machine()}"


def versions() -> dict[str, str]:
    import mujoco
    import pygame

    return {
        "python": platform.python_version(),
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
        "pygame": pygame.version.ver,
    }


TRACE = ("pose", "applied", "chassis", "hopper", "wrist", "match_state", "points")


def main() -> None:
    parser = argparse.ArgumentParser(description="run one golden session and save its digests")
    parser.add_argument("scenario")
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("out", type=Path)
    parser.add_argument("--expect-root", type=Path, required=True)
    parser.add_argument("--commit", default="working tree")
    parser.add_argument("--render-fps", type=int, default=4)
    parser.add_argument("--render-delay", type=float, default=0.0)
    args = parser.parse_args()

    import pwrdrive

    root = Path(pwrdrive.__file__).resolve().parents[1]
    if root != args.expect_root.resolve():
        sys.exit(f"pwrdrive was imported from {root}, not from {args.expect_root}")
    session = run_session(
        args.scenario,
        args.variant,
        render_fps=args.render_fps,
        render_delay=args.render_delay,
    )
    provenance = {"commit": args.commit, "machine": machine(), "versions": versions()}
    freeze(session, **provenance).save(args.out)
    np.savez_compressed(
        args.out / f"{args.scenario}.trace.npz", **{name: session[name] for name in TRACE}
    )
    run = {
        "seconds": round(session.seconds, 1),
        "frames_rendered": session.frames_rendered,
        "hash_seed": os.environ.get("PYTHONHASHSEED", "random"),
    }
    print("RUN " + json.dumps(run))


if __name__ == "__main__":
    main()
