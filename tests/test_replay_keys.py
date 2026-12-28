"""The replay viewer driven by its keys. What it shows is read off its window: the row of the
recording from the playhead, play state and speed from the hint line."""

from __future__ import annotations

import os
from collections.abc import Callable, Generator
from dataclasses import dataclass, field, replace
from pathlib import Path

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ["PWRDRIVE_NO_JOYSTICK"] = "1"

import numpy as np
import pygame
import pytest

import pwrdrive.app.cli as cli
from pwrdrive.config.models import Config, FuelConfig, MatchConfig, RenderConfig, RobotEntry
from pwrdrive.core.sim import Controls, Sim
from pwrdrive.record.reader import SessionReader
from pwrdrive.record.writer import ParquetRecorder

pytestmark = pytest.mark.build("box")

W, H = 960, 540
BAR = slice(H - 14, H)
WHITE = (255, 255, 255)

# Rows of the recording: 30 before the match, then 0.4 s of match time each, then 40 after it.
PERIODS = [
    ("before the match", 0, (70, 70, 78)),
    ("AUTO", 30, (70, 110, 200)),
    ("TRANSITION", 80, (150, 150, 160)),
    ("SHIFT 1", 105, (70, 180, 110)),
    ("SHIFT 2", 167.5, (110, 190, 90)),
    ("SHIFT 3", 230, (170, 190, 70)),
    ("SHIFT 4", 292.5, (200, 170, 60)),
    ("ENDGAME", 355, (210, 100, 60)),
    ("after the match", 430, (70, 70, 78)),
]
ROWS = 470
LAST = ROWS - 1


@pytest.fixture(scope="module")
def recording(tmp_path_factory) -> Path:
    config = Config(
        fuel=FuelConfig(pool_size=1, depot_count=0, chute_count=0, preload=0),
        render=RenderConfig(width=W, height=H),
        match=MatchConfig(rules="old"),
        robots=(RobotEntry(name="r0", start_pose=(6.4, 1.0, 0.0)),),
    )
    path = tmp_path_factory.mktemp("replay") / "match.parquet"
    sim = Sim(config)
    sim.reset(0)
    recorder = ParquetRecorder(config, path)
    controls = replace(Controls.zeros(1), chassis=np.array([[0.4, 0.0, 0.0]]))
    for row in range(ROWS):
        if row == 30:
            sim.start_match()
        elif row > 30:
            sim._match_start_tick -= 19  # noqa: SLF001 (20 ticks of match time a step)
        recorder.record(row, sim.step(controls), controls, sim.last_events)
    recorder.close()
    return path


@dataclass
class Viewer:
    drawn: list[int] = field(default_factory=list)
    fps: list[int] = field(default_factory=list)

    @property
    def window(self) -> np.ndarray:
        return np.transpose(pygame.surfarray.array3d(pygame.display.get_surface()), (1, 0, 2))

    def playhead(self) -> list[int]:
        """The columns that are white over the bar and the 4 pixels above it."""
        return np.flatnonzero((self.window[H - 18 :] == WHITE).all(axis=(0, 2))).tolist()

    @property
    def row(self) -> int:
        columns = self.playhead()
        # 960 columns for 470 rows: a row is 2 columns wide, so the playhead names it exactly.
        middle = 0 if columns[0] == 0 else W - 1 if columns[-1] == W - 1 else columns[1] + 0.5
        row = round(middle / (W - 1) * LAST)
        assert row == self.drawn[-1], "the playhead is not at the row whose state is drawn"
        return row

    def says(self, state: str, speed: str) -> bool:
        text = f"[{state} {speed}x]  tick {self.drawn[-1]}/{LAST}  SPACE"
        font = pygame.font.SysFont("monospace", 15)
        ink = pygame.surfarray.array_alpha(font.render(text, True, WHITE)).T
        h, w = ink.shape
        lit = (self.window[8 : 8 + h, 12 : 12 + w] == (220, 220, 220)).all(axis=2)
        return bool(lit.sum() > 40 and lit[ink == 255].all() and ink[lit].min() > 240)

    def press(self, *keys: int) -> None:
        for key in keys:
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))
            pygame.event.post(pygame.event.Event(pygame.KEYUP, key=key))


def replay(path: Path, script: Callable[[Viewer], Generator[None, None, None]]) -> Viewer:
    """``pwrdrive replay``. ``script`` resumes after every pass of the loop; the window is closed
    when it ends."""
    viewer = Viewer()
    plan = script(viewer)
    real_state_at = SessionReader.state_at

    def state_at(reader, row):
        viewer.drawn.append(row)
        return real_state_at(reader, row)

    class Clock:
        def tick(self, fps=0):
            viewer.fps.append(fps)
            assert len(viewer.fps) < 2000, "closing the window did not end the viewer"
            if next(plan, "ended") == "ended":
                pygame.event.post(pygame.event.Event(pygame.QUIT))

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(SessionReader, "state_at", state_at)
        mp.setattr(pygame.time, "Clock", Clock)
        assert cli.main(["replay", str(path)]) == 0
    return viewer


def test_every_replay_key_under_the_dummy_driver(recording):
    K = pygame
    done = []

    def script(v: Viewer):
        def after(*keys):
            v.press(*keys)
            yield
            return v.row

        def rows(n):
            seen = []
            for _ in range(n):
                yield
                seen.append(v.row)
            return seen

        assert (v.row, v.says("PAUSE", "1")) == (0, True)
        assert (yield from rows(4)) == [0] * 4, "it opens paused"

        assert (yield from after(K.K_RIGHT)) == 1
        assert (yield from after(K.K_RIGHT, K.K_RIGHT)) == 3
        assert (yield from after(K.K_LEFT)) == 2
        assert (yield from rows(3)) == [2] * 3, "a step does not start playing"
        assert (yield from after(K.K_LEFT, K.K_LEFT, K.K_LEFT)) == 0, "LEFT stops at the start"

        assert (yield from after(K.K_UP)) == 50
        assert (yield from after(K.K_UP, K.K_UP)) == 150
        assert (yield from after(K.K_DOWN)) == 100
        assert (yield from after(K.K_DOWN, K.K_DOWN, K.K_DOWN)) == 0, "DOWN stops at the start"
        assert v.says("PAUSE", "1")

        assert (yield from after(K.K_END)) == LAST
        assert (yield from after(K.K_RIGHT)) == LAST, "RIGHT stops at the end"
        assert (yield from after(K.K_LEFT)) == LAST - 1
        assert (yield from after(K.K_UP)) == LAST, "UP stops at the end"
        assert (yield from after(K.K_DOWN)) == LAST - 50
        assert (yield from after(K.K_HOME)) == 0

        assert (yield from after(K.K_SPACE)) == 1
        assert v.says("PLAY", "1")
        assert (yield from rows(5)) == [2, 3, 4, 5, 6]
        assert (yield from after(K.K_SPACE)) == 6
        assert v.says("PAUSE", "1")
        assert (yield from rows(3)) == [6] * 3, "SPACE pauses too"

        v.press(K.K_SPACE)
        ladder = [
            (None, "1", 8),
            (K.K_RIGHTBRACKET, "2", 16),
            (K.K_RIGHTBRACKET, "4", 32),
            (K.K_RIGHTBRACKET, "4", 32),
            (K.K_LEFTBRACKET, "2", 16),
            (K.K_LEFTBRACKET, "1", 8),
            (K.K_LEFTBRACKET, "0.5", 4),
            (K.K_LEFTBRACKET, "0.25", 2),
            (K.K_LEFTBRACKET, "0.25", 2),
            (K.K_RIGHTBRACKET, "0.5", 4),
            (K.K_RIGHTBRACKET, "1", 8),
        ]
        at = 6
        for key, speed, in_8_frames in ladder:
            if key:
                v.press(key)
            seen = yield from rows(8)
            assert v.says("PLAY", speed), speed
            steps = np.diff([at, *seen])
            assert steps.sum() == in_8_frames, f"at {speed}x"
            assert np.ptp(steps) <= 1, "the picture moves evenly"
            at = seen[-1]

        assert (yield from after(K.K_UP)) == at + 51
        assert (yield from after(K.K_DOWN)) == at + 2
        assert (yield from after(K.K_HOME)) == 1
        assert v.says("PLAY", "1"), "jumps do not pause"
        assert (yield from after(K.K_RIGHT)) == 2
        assert v.says("PAUSE", "1"), "RIGHT pauses"
        yield from after(K.K_UP, K.K_SPACE)
        assert (v.row, v.says("PLAY", "1")) == (53, True)
        assert (yield from after(K.K_LEFT)) == 52
        assert v.says("PAUSE", "1"), "LEFT pauses"

        yield from after(K.K_END, K.K_DOWN, K.K_UP, K.K_LEFT, K.K_LEFT, K.K_LEFT, K.K_SPACE)
        assert v.row == LAST - 2
        assert (yield from rows(4)) == [LAST - 1, LAST, LAST, LAST]
        assert v.says("PAUSE", "1"), "playing ends at the last row"
        assert (yield from after(K.K_SPACE)) == LAST, "today SPACE at the end does not start over"
        assert v.says("PAUSE", "1")

        done.append(True)
        v.press(K.K_ESCAPE)
        yield
        yield
        done.append("the loop went on after ESC")

    viewer = replay(recording, script)
    assert done == [True]
    # Today 1x is 60 recorded ticks a second: 1.2 times the speed at which they were driven.
    assert set(viewer.fps) == {60}


def test_the_window_is_drawn_again_only_when_it_has_something_new_to_show(recording):
    done = []

    def script(v: Viewer):
        v.press(pygame.K_UP)
        yield
        want, passes = v.window.astype(int), len(v.drawn)
        for _ in range(5):
            yield
        assert len(v.drawn) == passes, "a paused picture was drawn again"

        for name in ("WINDOWEXPOSED", "WINDOWRESTORED", "WINDOWSHOWN", "WINDOWDISPLAYCHANGED"):
            pygame.display.get_surface().fill((255, 0, 255))
            pygame.event.post(pygame.event.Event(getattr(pygame, name)))
            yield
            assert np.abs(v.window - want).max() <= 2, f"{name} left the window damaged"

        v.press(pygame.K_LEFTBRACKET, pygame.K_LEFTBRACKET)
        yield
        assert v.says("PAUSE", "0.25"), "a paused viewer does not show its new speed"

        passes = len(v.drawn)
        v.press(pygame.K_SPACE)
        for _ in range(8):
            yield
        assert v.says("PLAY", "0.25")
        assert v.drawn[passes:] == [50, 51, 52], "slow motion draws each row once"
        done.append(True)

    replay(recording, script)
    assert done == [True]


def test_today_c_changes_nothing_although_the_viewer_documents_a_feed_panel(recording):
    done = []

    def script(v: Viewer):
        v.press(pygame.K_UP)
        yield
        before = v.window
        v.press(pygame.K_c)
        yield
        yield
        assert v.window.shape == (H, W, 3)
        assert np.array_equal(v.window, before), "C did something"
        done.append(True)

    replay(recording, script)
    assert done == [True]


def test_timeline_bar_period_colours_and_playhead(recording):
    reader = SessionReader(recording)
    assert reader.num_ticks == ROWS
    elapsed = [reader.state_at(r).match.elapsed for r in (29, 30, 230, 429)]
    assert elapsed == pytest.approx([0.0, 0.0, 80.0, 159.6]), "row 230 is where SHIFT 3 starts"
    done = []

    def column(row: float) -> float:
        return row / ROWS * W

    def assert_bar(v: Viewer):
        bar = v.window[BAR]
        head = v.playhead()
        assert (bar == bar[0]).all(), "a column has one colour from top to bottom"
        for (name, start, colour), (_, end, _) in zip(
            PERIODS, [*PERIODS[1:], ("", ROWS, ())], strict=True
        ):
            # A row is 2 columns wide, so an edge is known to 2 columns.
            inside = range(round(column(start)) + 2 * (start > 0), round(column(end)) - 1)
            wrong = [x for x in inside if x not in head and tuple(bar[0, x]) != colour]
            assert not wrong, f"{name}: columns {wrong[:5]} of {inside} are not {colour}"
        above = v.window[H - 15]
        assert not any((above == c).all(axis=1).mean() > 0.05 for *_, c in PERIODS), "14 px tall"

    def script(v: Viewer):
        assert v.playhead() == [0, 1]
        assert_bar(v)
        at = 0
        for _, start, colour in PERIODS[1:]:
            to = int(np.ceil(start))
            v.press(*[pygame.K_RIGHT] * (to - at))
            yield
            at, head = to, v.playhead()
            assert len(head) == 3
            assert head[1] == pytest.approx(to / LAST * (W - 1), abs=1)
            bar = v.window[H - 1]
            assert tuple(bar[head[-1] + 3]) == colour, "the playhead stands where the period starts"
            assert tuple(bar[head[0] - 3]) != colour
            assert_bar(v)
        v.press(pygame.K_END)
        yield
        assert v.playhead() == [W - 2, W - 1]
        assert_bar(v)
        v.press(pygame.K_HOME, pygame.K_SPACE)
        seen = []
        for _ in range(6):
            yield
            seen.append(v.playhead()[1])
        assert seen == pytest.approx([r / LAST * (W - 1) for r in range(1, 7)], abs=1)
        done.append(True)

    replay(recording, script)
    assert done == [True]
