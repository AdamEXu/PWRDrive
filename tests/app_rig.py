"""The real ``run_windowed`` loop, fed pygame events and SDL key state, watched from outside."""

from __future__ import annotations

import ctypes
import os
from collections.abc import Callable, Generator
from dataclasses import dataclass, field

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ["PWRDRIVE_NO_JOYSTICK"] = "1"

import numpy as np
import pygame
import pytest

import pwrdrive.app.cli as cli
from pwrdrive.config import load_config
from pwrdrive.config.models import RobotEntry
from pwrdrive.core.sim import Controls, Sim, State
from pwrdrive.render.pipeline import RenderPipeline

PRE, AUTO, TELEOP, POST = 0, 1, 2, 3
Script = Callable[["App"], Generator[int, None, None]]


def box_config(*, robot=None, others: tuple = (), fuel=None, **sections: dict):
    """robot0 on the keyboard, primitives, a 320x180 window, no loose fuel and no jams."""
    config = load_config(None)
    fuel = {"pool_size": 8, "depot_count": 0, "chute_count": 0, "preload": 0} | (fuel or {})
    clean = {"jam_intake_rate": 0.0, "jam_end_rate": 0.0, "jam_shover_rate": 0.0}
    render = {"meshes": False, "width": 320, "height": 180, "fps": 10}
    sections = {"mechanism": clean, "render": render, "fuel": fuel} | sections
    update = {k: getattr(config, k).model_copy(update=v) for k, v in sections.items()}
    entry = {"name": "robot0", "alliance": "blue", "control": "human"} | (robot or {})
    return config.model_copy(update=update | {"robots": (RobotEntry(**entry), *others)})


class _SdlKeys:
    """Writes SDL's own key-state array, which ``pygame.key.get_pressed`` reads: posted events
    do not update it, and the dummy video driver has no keyboard to do it."""

    def __init__(self) -> None:
        lib = ctypes.CDLL(pygame.key.__file__)
        lib.SDL_GetKeyboardState.restype = ctypes.POINTER(ctypes.c_uint8)
        lib.SDL_GetScancodeFromKey.argtypes = [ctypes.c_int32]
        self._state = lib.SDL_GetKeyboardState(None)
        self._scancode = lib.SDL_GetScancodeFromKey

    def set(self, key: int, down: bool) -> None:
        self._state[self._scancode(key)] = int(down)
        assert bool(pygame.key.get_pressed()[key]) is down, "SDL key state did not take"


class VirtualClock:
    """Milliseconds that move only when the loop waits or a test spends them. ``tick`` waits as
    pygame's Clock does: for what is left of the frame since the previous tick, if anything."""

    def __init__(self) -> None:
        self.now = 0.0
        self._last = 0.0
        self.asked: list[int] = []

    def tick(self, fps: int = 0) -> int:
        self.asked.append(fps)
        self.now = max(self.now, self._last + (1000.0 / fps if fps else 0.0))
        elapsed, self._last = self.now - self._last, self.now
        return int(elapsed)


@dataclass
class Tick:
    controls: Controls
    state: State
    events: list[tuple[str, tuple]]
    wrist_u: float
    at_ms: float
    overlay: object = None
    window: tuple[int, int] = (0, 0)


@dataclass
class App:
    clock: VirtualClock = field(default_factory=VirtualClock)
    ticks: list[Tick] = field(default_factory=list)
    resets: list[State] = field(default_factory=list)
    marks: dict[str, int] = field(default_factory=dict)
    steps_after: list[int] = field(default_factory=list)
    _held: set[int] = field(default_factory=set)
    _keys: _SdlKeys | None = None

    @property
    def now(self) -> int:
        """Index of the tick the next loop iteration will produce."""
        return len(self.ticks)

    def mark(self, name: str) -> None:
        self.marks[name] = self.now

    def down(self, *keys: int) -> None:
        for key in keys:
            self._keys.set(key, True)
            self._held.add(key)
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))

    def up(self, *keys: int) -> None:
        for key in keys:
            self._keys.set(key, False)
            self._held.discard(key)
            pygame.event.post(pygame.event.Event(pygame.KEYUP, key=key))

    def tap(self, key: int) -> Generator[int, None, None]:
        self.down(key)
        yield 1
        self.up(key)

    def run(
        self, config, script: Script, *, max_ticks: int = 1500, real_clock: bool = False, **kwargs
    ) -> App:
        app, clock = self, self.clock
        real_step, real_reset, real_publish = Sim.step, Sim.reset, RenderPipeline.publish

        def step(sim, controls):
            state = real_step(sim, controls)
            seen = Controls(**{k: np.copy(v) if isinstance(v, np.ndarray) else v
                               for k, v in vars(controls).items()})  # fmt: skip
            events = [(str(getattr(e, "kind", "")), tuple(e.data)) for e in sim.last_events]
            app.ticks.append(Tick(seen, state.copy(), events, float(sim._wrist.u[0]),
                                  clock.now))  # fmt: skip
            return state

        def reset(sim, seed):
            state = real_reset(sim, seed)
            app.resets.append(state.copy())
            return state

        def publish(pipeline, state, labels=None, toasts=None, overlay=None):
            app.ticks[-1].overlay = overlay
            app.ticks[-1].window = pygame.display.get_surface().get_size()
            return real_publish(pipeline, state, labels=labels, toasts=toasts, overlay=overlay)

        plan = None
        wait = 0

        def between_iterations():
            nonlocal plan, wait
            app.steps_after.append(app.now)
            assert len(app.steps_after) <= max_ticks, "the loop did not end"
            if plan is None:
                plan = script(app)
                wait = next(plan, 0)
            wait -= 1
            while wait <= 0:
                try:
                    wait = next(plan)
                except StopIteration:
                    pygame.event.post(pygame.event.Event(pygame.QUIT))
                    wait = max_ticks

        real = pygame.time.Clock() if real_clock else None

        class Clock:
            def tick(self, fps=0):
                between_iterations()
                return real.tick(fps) if real is not None else clock.tick(fps)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(Sim, "step", step)
            mp.setattr(Sim, "reset", reset)
            mp.setattr(RenderPipeline, "publish", publish)
            mp.setattr(pygame.time, "Clock", Clock)
            if real is None:
                mp.setattr(pygame.time, "get_ticks", lambda: int(clock.now))
            self._keys = _SdlKeys()
            try:
                cli.run_windowed(config, **kwargs)
            finally:
                for key in list(self._held):
                    self._held.discard(key)
                    self._keys._state[self._keys._scancode(key)] = 0
        return self

    def commands(self, start: int = 0, stop: int | None = None) -> np.ndarray:
        return np.array([t.controls.chassis[0] for t in self.ticks[start:stop]])

    def match_states(self, start: int = 0, stop: int | None = None) -> list[int]:
        return [int(t.state.match.match_state) for t in self.ticks[start:stop]]

    def kinds(self, kind: str, start: int = 0, stop: int | None = None) -> list[int]:
        """The tick index of every event of ``kind`` in ``ticks[start:stop]``."""
        return [
            start + i
            for i, t in enumerate(self.ticks[start:stop])
            for k, _ in t.events
            if k == kind
        ]


def first_difference(a: list[State], b: list[State]) -> str | None:
    """Where two runs stop being bit identical, or None. Covers every field of the State."""
    assert len(a) == len(b) > 0
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        for block, p, q in (("", vars(x), vars(y)), ("match.", vars(x.match), vars(y.match))):
            for name in p:
                if name != "match" and not np.array_equal(p[name], q[name]):
                    return f"{block}{name} differs at tick {i}: {p[name]} != {q[name]}"
    return None
