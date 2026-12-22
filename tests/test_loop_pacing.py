"""The base loop's pacing: one step per iteration, and time lost to a slow tick stays lost."""

from __future__ import annotations

import threading
import time

import pytest
from app_rig import App, box_config

TICK_MS = 20
SLOW, TOTAL = 50, 200


@pytest.mark.build("box")
@pytest.mark.parametrize(
    ("slow_ms", "lost_ms"), [(15, 0), (30, 10), (500, 480)], ids=["15ms", "30ms", "500ms"]
)
def test_base_loop_takes_one_step_per_iteration_and_never_catches_up(
    slow_ms, lost_ms, monkeypatch
):
    app = App()
    loop_thread = threading.current_thread()
    for name in ("time", "monotonic", "perf_counter"):
        real = getattr(time, name)
        monkeypatch.setattr(
            time,
            name,
            lambda real=real: app.clock.now / 1000
            if threading.current_thread() is loop_thread
            else real(),
        )

    def script(app):
        yield SLOW
        app.clock.now += slow_ms
        yield TOTAL - SLOW

    app.run(box_config(), script)
    assert app.steps_after == list(range(1, TOTAL + 2)), "an iteration did not take one step"
    assert app.clock.asked == [50] * (TOTAL + 1)
    started = [t.at_ms for t in app.ticks]
    # The slow time is spent after the step of iteration SLOW - 1, before the loop's wait.
    assert started[:SLOW] == [TICK_MS * i for i in range(SLOW)]
    assert started[SLOW:] == [TICK_MS * i + lost_ms for i in range(SLOW, TOTAL + 1)]
    behind = [t.at_ms + TICK_MS - 1000 * t.state.sim_time for t in app.ticks]
    assert behind[:SLOW] == pytest.approx([0] * SLOW, abs=1e-6)
    assert behind[SLOW:] == pytest.approx([lost_ms] * (TOTAL + 1 - SLOW), abs=1e-6)


@pytest.mark.build("box")
def test_the_real_pygame_clock_never_runs_the_sim_ahead_or_makes_up_a_stall():
    def script(app):
        app.t0 = time.perf_counter()
        yield 20
        time.sleep(0.3)
        yield 40
        app.t1 = time.perf_counter()

    app = App().run(box_config(), script, real_clock=True)
    assert app.steps_after == list(range(1, 62))
    # 60 paced iterations and a 300 ms stall inside one of them. Only a lower bound: load can
    # make the loop slower, never faster. pygame's clock truncates to whole ms, so 1 ms each.
    assert app.t1 - app.t0 > 59 * 0.019 + 0.3
