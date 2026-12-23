"""The window's pacing: simulated time follows the wall clock, one step per iteration."""

from __future__ import annotations

import time

import numpy as np
import pytest
from app_rig import App, box_config, first_difference

from pwrdrive.app.pacing import MAX_BEHIND_S, MAX_SPEED_UP, Pacer

HZ, TICK = 50, 0.020
SHORTEST = TICK / MAX_SPEED_UP


class FakeTime:
    """``late`` is by how much of its length each sleep is too long."""

    def __init__(self, late: float = 0.0) -> None:
        self.now, self.late = 100.0, late

    def sleep(self, seconds: float) -> None:
        assert seconds > 0
        self.now += seconds * (1 + self.late)


def starts(work: list[float], late: float = 0.0) -> np.ndarray:
    """When each tick started, in seconds from the first, given the time each one worked."""
    clock = FakeTime(late)
    pacer = Pacer(lambda: clock.now, clock.sleep)
    out = [clock.now]
    for seconds in work:
        clock.now += seconds
        pacer.tick(HZ)
        out.append(clock.now)
    return np.array(out) - out[0]


def behind(at: np.ndarray) -> np.ndarray:
    return at - TICK * np.arange(len(at))


@pytest.mark.parametrize("late", [0.0, 0.2, 0.5])
def test_sleeping_too_long_costs_no_time(late):
    lag = behind(starts([0.010] * 5000, late))
    assert lag.min() > -1e-6, "a tick started early"
    assert lag.max() < 0.001


@pytest.mark.parametrize("slow", [0.030, 0.060, 0.110])
def test_a_slow_tick_is_made_up_by_ticks_that_are_a_little_short(slow):
    at = starts([0.005] * 20 + [slow] + [0.005] * 60)
    assert behind(at).max() == pytest.approx(slow - TICK)
    assert np.diff(at).min() > SHORTEST - 1e-6
    needed = int(np.ceil((slow - TICK) / (TICK - SHORTEST)))
    assert behind(at)[21 + needed :] == pytest.approx(0, abs=1e-6)


def test_a_long_stall_is_given_up_except_for_the_bound():
    at = starts([0.005] * 20 + [3.0] + [0.005] * 100)
    assert np.diff(at).min() > SHORTEST - 1e-6
    assert behind(at)[-1] == pytest.approx(3.0 - TICK - MAX_BEHIND_S)


def test_a_machine_that_cannot_keep_up_runs_evenly_slow_and_owes_only_the_bound():
    at = starts([0.025] * 500 + [0.005] * 100)
    assert np.diff(at)[:500] == pytest.approx(0.025)
    assert np.diff(at)[500:].min() > SHORTEST - 1e-6
    assert behind(at)[500] - behind(at)[-1] == pytest.approx(MAX_BEHIND_S)


@pytest.mark.build("box")
def test_the_loop_steps_once_per_iteration_and_a_slow_one_changes_no_result():
    before, after = 50, 100

    def script(slow_ms):
        def run(app):
            yield before
            app.clock.now += slow_ms
            yield after

        return run

    even = App().run(box_config(), script(0))
    slow = App().run(box_config(), script(70))
    for app in (even, slow):
        assert app.steps_after == list(range(1, before + after + 2))
    assert first_difference([t.state for t in even.ticks], [t.state for t in slow.ticks]) is None
    lag = np.array([t.at_ms for t in slow.ticks]) - [t.at_ms for t in even.ticks]
    assert lag[:before] == pytest.approx(0, abs=1e-6)
    assert lag[before] == pytest.approx(50, abs=1e-6)
    assert (np.diff(lag[before:]) < 1e-6).all()
    assert lag[before + 20 :] == pytest.approx(0, abs=1e-6)


def test_the_real_clock_never_runs_ahead():
    pacer = Pacer()
    began = time.perf_counter()
    for _ in range(50):
        pacer.tick(HZ)
    assert time.perf_counter() - began >= 50 * TICK - 1e-6
