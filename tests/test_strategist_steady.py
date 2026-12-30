"""Which plan is shown while a person drives, when the choice made anew at every look flickers."""

from types import SimpleNamespace

import numpy as np
import pytest

from pwrdrive.strategist import heat, steady
from pwrdrive.strategist import kernel as sk

A, B, C = 30, 100, 200
AT = {A: (2.0, 2.0), B: (8.0, 6.0), C: (12.0, 2.0)}


class Live:
    """Scores in, the double that has just chosen out."""

    def __init__(self):
        self.none, self.lit, self.here, self.ball = False, True, (5.0, 5.0), -1
        self.scores = {}

    def preview(self):
        if self.none:
            return None
        cells, caps = np.full((1, sk.CELLS), -1e9), np.array([[0.0, 1.0, 0.0]])
        for cell, score in self.scores.items():
            cells[0, cell] = score
        goal = np.array(AT[int(cells.argmax())])
        brain = {name: np.zeros((1, 1)) for name in steady.OF_A_PLAN}
        brain |= {"goal": goal[None, None].copy(), "lay": goal[None, None].copy()}
        brain |= {"ball": np.array([[self.ball]]), "lit": np.array([[self.lit]])}
        view = {"x": [self.here[0]], "y": [self.here[1]]}
        return SimpleNamespace(
            brain=SimpleNamespace(**brain), robot=0, view=view, play=SimpleNamespace(heat=None),
            chooser=SimpleNamespace(scores=(cells, np.zeros((1, sk.FUELS)), caps)),
        )  # fmt: skip


@pytest.fixture
def live():
    return Live()


@pytest.fixture
def show(live):
    shown = steady.Steady(live)

    def look(**scores) -> tuple[float, float]:
        live.scores = {globals()[k]: v for k, v in scores.items()}
        return tuple(shown.preview().brain.goal[0, 0])

    look.shown = shown
    return look


def test_a_goal_stays_through_a_flicker(show):
    assert show(A=1.0, B=0.5) == AT[A]
    for _ in range(5):
        assert show(A=1.0, B=1.5) == AT[A]
        assert show(A=1.0, B=0.5) == AT[A]


def test_one_that_leads_clearly_is_shown_at_once(show):
    show(A=1.0, B=0.5)
    assert show(A=1.0, B=1.0 + steady.CLEARLY) == AT[B]


def test_one_beaten_a_few_times_in_a_row_goes(show):
    show(A=1.0, B=0.5)
    shown = [show(A=1.0, B=1.2) for _ in range(steady.IN_A_ROW)]
    assert shown == [AT[A]] * (steady.IN_A_ROW - 1) + [AT[B]]


def test_a_cell_that_may_no_longer_be_chosen_goes_at_once(show):
    show(A=1.0, B=0.5)
    assert show(B=0.5) == AT[B]


def test_a_goal_that_is_reached_goes_at_once(live, show):
    show(A=1.0, B=0.5)
    live.here = AT[A]
    assert show(A=1.0, B=1.2) == AT[B]


def test_it_goes_when_our_hub_changes(live, show):
    show(A=1.0, B=0.5)
    live.lit = False
    assert show(A=1.0, B=1.2) == AT[B]


@pytest.mark.parametrize("amount, moved, stays", [(2.0, 0.0, True), (0.0, 0.0, False),
                                                  (2.0, 2 * sk.ROLLED, False)])  # fmt: skip
def test_it_goes_with_the_balls_it_was_for(live, show, monkeypatch, amount, moved, stays):
    live.ball = 0
    show(A=1.0, B=0.5)
    monkeypatch.setattr(heat, "around", lambda _H, _w, _i, x, y: (amount, x + moved, y))
    assert show(A=1.0, B=1.2) == AT[A if stays else B]


@pytest.mark.parametrize("how", ["forget", "no preview"])
def test_nothing_is_kept_past_a_break(live, show, how):
    show(A=1.0, B=0.5)
    if how == "forget":
        show.shown.forget()
    else:
        live.none = True
        assert show.shown.preview() is None
        live.none = False
    assert show(A=1.0, B=1.2) == AT[B]
