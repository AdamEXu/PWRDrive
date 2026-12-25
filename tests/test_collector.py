"""Full garbage collections: long ones only where the window's loop asks for them."""

from __future__ import annotations

import gc
import weakref

import pygame
import pytest
from app_rig import App, box_config

from pwrdrive.app import collector


class Knot:
    def __init__(self) -> None:
        self.me = self


@pytest.fixture(autouse=True)
def nothing_exempt():
    gc.unfreeze()
    yield
    gc.unfreeze()
    gc.collect()


def test_what_is_alive_is_exempt_until_released():
    kept = [Knot() for _ in range(1000)]
    collector.settle()
    assert gc.get_freeze_count() > len(kept)
    assert not any(isinstance(o, Knot) for o in gc.get_objects())
    collector.release()
    assert gc.get_freeze_count() == 0
    assert sum(isinstance(o, Knot) for o in gc.get_objects()) == len(kept)


def test_garbage_is_freed_at_once_and_exempt_objects_when_dropped_by_the_next_settle():
    garbage = weakref.ref(Knot())
    kept = Knot()
    dropped = weakref.ref(kept)
    collector.settle()
    assert garbage() is None
    del kept
    gc.collect()
    assert dropped() is not None
    collector.settle()
    assert dropped() is None


@pytest.mark.build("box")
def test_the_loop_settles_before_its_first_tick_and_at_each_reset_only(monkeypatch):
    app, at, frozen = App(), [], []
    real = collector.settle

    def settle():
        real()
        at.append(app.now)
        frozen.append(gc.get_freeze_count())

    monkeypatch.setattr(collector, "settle", settle)

    def script(app):
        yield 20
        yield from app.tap(pygame.K_m)
        yield 20
        app.mark("reset")
        yield from app.tap(pygame.K_r)
        yield 20

    app.run(box_config(), script)
    assert at == [0, app.marks["reset"]]
    assert min(frozen) > 10_000
    assert gc.isenabled()
    assert gc.get_freeze_count() == 0
