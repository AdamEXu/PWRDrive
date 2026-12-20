"""Geometry and label bookkeeping of the synthetic bumper images that run without Blender."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[1] / "bumper_vision"


@pytest.fixture(autouse=True)
def on_path(monkeypatch):
    before = set(sys.modules)
    for folder in ("robots", "render", "scenes"):
        monkeypatch.syspath_prepend(str(ROOT / folder))
    yield
    for name in set(sys.modules) - before:
        if str(ROOT) in str(getattr(sys.modules[name], "__file__", "")):
            del sys.modules[name]


@pytest.mark.parametrize("name, low, high", [("b0495", 76, 87), ("b0495_wide", 113, 127)])
def test_lens_polynomial_follows_the_model(name, low, high):
    import lenses

    for seed in range(40):
        model = lenses.sample(np.random.default_rng(seed), name)
        assert low < lenses.horizontal_view(model) < high
        assert model["fit_error_px960"] < 3
        half = math.radians(lenses.horizontal_view(model)) / 2
        camera = {"projection": "radial", "distortion": model}
        camera |= {"focal_mm": model["focal_mm"], "sensor_mm": lenses.SENSOR_MM}
        edge = lenses.project(camera, (math.sin(half), 0, -math.cos(half)))[0]
        assert edge == pytest.approx((0.5, 0), abs=0.004)


def test_hidden_share_counts_only_what_stands_in_the_way():
    from field_2026 import match

    camera = {"x": 0.0, "y": 0.0, "z": 0.4}
    robot = match.rectangle(4, 0, 0, 0.45, 0.45, 0.45)
    post = match.rectangle(2, 0.12, 0, 0.05, 0.05, 0.12)
    assert match.hidden_share(camera, robot, []) == 0
    assert 0.35 < match.hidden_share(camera, robot, [(post, 1.0)]) < 0.75
    assert match.hidden_share(camera, robot, [(post, 0.05)]) == 0
    assert match.hidden_share(camera, robot, [(post + (4, 0), 1.0)]) == 0
    assert match.hidden_share(camera, robot, [(match.rectangle(2, 0, 0, 0.1, 0.1, 2), 1.0)]) == 1


def test_visible_fraction_and_what_hides_the_rest():
    import boxes

    whole = np.zeros((20, 40), np.uint8)
    whole[5:15, 10:30] = 0b10
    ids = np.full((20, 40), boxes.COVERS["field"], np.uint8)
    ids[5:15, 10:30] = 2
    ids[5:15, 10:15] = boxes.COVERS["fuel"]
    ids[5:15, 25:30] = boxes.ROBOT_BODY + 1
    share, causes = boxes.hidden_by(ids, whole, 2)
    assert share == 0.5
    assert causes == {"fuel": 0.25, "robot": 0.25}
