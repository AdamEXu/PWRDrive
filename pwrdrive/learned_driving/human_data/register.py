"""Put each event's recorded coordinates onto the season's field.

Every event was surveyed by hand, so its coordinates are turned, sometimes flipped, and off by up
to half a metre with a visible slant. The correction is the projective map under which robots
most often are where they can be and least often inside walls and structures. Behaviour plays no
part in it, so it is fitted to held-out events the same way.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize

from .fields import FEET, Season, blocked, in_box

RECORDED = np.array([54.0, 27.0]) * FEET
CELL = 0.1
BORDER = 0.5  # m outside the field that still count
REACH = 0.40  # m from a surface to the centre of a robot touching it
FULL = 3.0  # samples that make a cell count as visited
MAX_POINTS = 150_000
FLIPS = {"turned": (-1, -1), "turned, y mirrored": (-1, 1), "as is": (1, 1), "x mirrored": (1, -1)}
USUAL = "turned"
FLIP_MARGIN = 0.02  # the 2024 field is nearly the same upside down


def flip(feet: np.ndarray, signs: tuple[int, int]) -> np.ndarray:
    """Recorded feet to metres, with the axes whose sign is -1 reversed."""
    metres = np.asarray(feet, float) * FEET
    return np.where(np.array(signs) < 0, RECORDED - metres, metres)


def warp(points: np.ndarray, params: np.ndarray, size: tuple[float, float]) -> np.ndarray:
    """Projective map near the identity; `params` are metres of movement at the field's edge."""
    half = np.array(size) / 2
    u = (points - RECORDED / 2) / half
    a = params / half[[0, 0, 0, 1, 1, 1, 0, 0]]
    w = 1 + u @ a[6:]
    x = u[..., 0] + a[0] + u @ a[1:3]
    y = u[..., 1] + a[3] + u @ a[4:6]
    return np.stack((x / w, y / w), -1) * half + half


class Template:
    def __init__(self, season: Season):
        self.size = season.size
        self.shape = tuple(int(np.ceil((s + 2 * BORDER) / CELL)) for s in self.size)
        centres = [(np.arange(n) + 0.5) * CELL - BORDER for n in self.shape]
        cells = np.stack(np.meshgrid(*centres, indexing="ij"), -1)
        wall = blocked(season, cells, REACH)
        ledge = np.any([in_box(cells, b) for b in season.ledges], axis=0)
        unknown = blocked(season, cells, REACH, season.crossable) & ~ledge
        # Only the free cells beside a structure tell the map where it is.
        free = ~wall & (gaussian_filter(wall.astype(float), 3.0) > 0.02)
        wall &= ~unknown
        self.weight = free / free.sum() - wall / wall.sum()

    def score(self, points: np.ndarray) -> float:
        """Share of nearby free cells that were visited minus share of blocked ones."""
        ij = ((points + BORDER) / CELL).astype(int)
        ok = ((ij >= 0) & (ij < self.shape)).all(1)
        flat = np.ravel_multi_index(ij[ok].T, self.shape)
        count = np.bincount(flat, minlength=self.weight.size).reshape(self.shape)
        seen = 1 - np.exp(-gaussian_filter(count.astype(float), 1.0) / FULL)
        return float((seen * self.weight).sum())


def fit(feet: np.ndarray, blue_first: np.ndarray, season: Season) -> dict:
    """`feet` are trusted recorded positions, `blue_first` the blue robots' first ones."""
    template = Template(season)
    rng = np.random.default_rng(0)
    if len(feet) > MAX_POINTS:
        feet = feet[rng.choice(len(feet), MAX_POINTS, replace=False)]
    start = np.vstack((np.zeros(8), np.eye(8) * 0.3))
    fits = {}
    for name, signs in FLIPS.items():
        if np.median(flip(blue_first, signs)[:, 0]) > RECORDED[0] / 2:
            continue
        points = flip(feet, signs)
        found = minimize(
            lambda p, points=points: (
                0.02 * float(np.sum(p**2)) - template.score(warp(points, p, season.size))
            ),
            start[0], method="Nelder-Mead",
            options={"initial_simplex": start, "maxfev": 900, "xatol": 2e-3, "fatol": 1e-5},
        )  # fmt: skip
        fits[name] = template.score(warp(points, found.x, season.size)), found.x
    best = max(fits, key=lambda name: fits[name][0] + (FLIP_MARGIN if name == USUAL else 0.0))
    return {
        "flip": best,
        "scores": {name: round(score, 4) for name, (score, _) in fits.items()},
        "warp": fits[best][1].round(4).tolist(),
    }


def apply(feet: np.ndarray, fitted: dict, season: Season) -> np.ndarray:
    return warp(flip(feet, FLIPS[fitted["flip"]]), np.array(fitted["warp"]), season.size)
