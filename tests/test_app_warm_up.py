"""What the app compiles before its window opens, seen from the argument types it calls with, so
that it does not matter what this process or the cache has compiled already."""

from __future__ import annotations

from collections import defaultdict

import numba
import pygame
import pytest
from app_rig import App, box_config

from pwrdrive.core import fouls, strikes

KERNELS = (strikes, "arc_strike"), (strikes, "in_hexagon"), (fouls, "tick")


@pytest.mark.build("box")
def test_the_first_shot_calls_no_kernel_the_app_has_not_warmed_up(monkeypatch):
    before, during = defaultdict(set), defaultdict(set)
    seen = before

    def watch(module, name):
        real = getattr(module, name)

        def call(*args):
            seen[name].add(tuple(map(numba.typeof, args)))
            return real(*args)

        monkeypatch.setattr(module, name, call)

    for kernel in KERNELS:
        watch(*kernel)
    fouls.compiled.cache_clear()
    open_window = pygame.display.set_mode

    def window(*args, **kwargs):
        nonlocal seen
        seen = during
        return open_window(*args, **kwargs)

    monkeypatch.setattr(pygame.display, "set_mode", window)

    def script(app):
        while not app.kinds("FIRED"):
            yield 5

    App().run(box_config(fuel={"preload": 3}), script, auto_start=True, max_ticks=400)
    for _, name in KERNELS:
        assert during[name], f"{name} was not called"
        assert during[name] <= before[name], name
