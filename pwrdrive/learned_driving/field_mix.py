"""Training worlds on several fields at once, and 2026 fields whose structures are moved and resized
a little, so that a driver learns to see thin structures rather than where they stand. Bumps and
trench openings move with the structures they lie against.

`FieldMix` looks like one `ArenaEnv` to the trainer: its worlds are those of its parts in order.
"""

from __future__ import annotations

import tomllib
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from .arena import ArenaEnv
from .arena_config import ArenaConfig
from .bumper_tick import BUMP_SHAPE
from .field import load_field
from .human_config import PLAY, HumanArrays, game

SHIFT = 0.10  # m, either way, per structure and axis
GROW = (0.85, 1.15)  # factor on a structure's half sizes
THIN = 0.4  # m; a side this short is a trench leg's, and varies more
THIN_GROW = (0.7, 1.4)
WALL = 0.01  # m; a structure this close to the wall stays against it
FACE = 0.05  # m; a bump's or passage's side this close to a structure's face follows it


def jittered_obstacles(raw: dict, rng: np.random.Generator) -> list[dict]:
    length, width = raw["boundary"][2]
    out = []
    for o in raw["obstacles"]:
        v = np.asarray(o["vertices"], float)
        lo, hi = v.min(0), v.max(0)
        centre, half = (lo + hi) / 2 + rng.uniform(-SHIFT, SHIFT, 2), (hi - lo) / 2
        for k in range(2):
            half[k] *= rng.uniform(*(THIN_GROW if 2 * half[k] < THIN else GROW))
        size = np.array((length, width))
        a = np.where(lo <= WALL, 0.0, np.maximum(centre - half, 0.0))
        b = np.where(hi >= size - WALL, size, np.minimum(centre + half, size))
        if np.all(b - a >= 0.05):
            out.append({"name": o["name"], "box": (*a, *b)})
    return out


def _box(v) -> np.ndarray:
    v = np.asarray(v, float)
    return np.r_[v.min(0), v.max(0)]


def _anchors(box: np.ndarray, obstacles: dict[str, np.ndarray], size: np.ndarray) -> list:
    """For each side of `box` (x0, y0, x1, y1): None if it lies on the wall, else the nearest
    parallel face of a structure beside it, as (name, side, offset)."""
    out = []
    for side in range(4):
        axis, value = side % 2, box[side]
        if value <= WALL or value >= size[axis] - WALL:
            out.append(None)
            continue
        other = 1 - axis
        best = None
        for name, b in obstacles.items():
            apart = max(b[other] - box[other + 2], box[other] - b[other + 2], 0.0)
            for face in (axis, axis + 2):
                delta = value - b[face]
                if abs(delta) <= FACE and (best is None or (abs(delta), apart) < best[0]):
                    best = ((abs(delta), apart), (name, face, delta))
        out.append(None if best is None else best[1])
    return out


def _follow(box: np.ndarray, anchors: list, moved: dict[str, np.ndarray]) -> np.ndarray | None:
    out = box.copy()
    for side, anchor in enumerate(anchors):
        if anchor is None:
            continue
        name, face, delta = anchor
        if name not in moved:
            return None
        out[side] = moved[name][face] + delta
    return out if np.all(out[2:] - out[:2] >= 0.05) else None


def jittered_game(source: str, rng: np.random.Generator, folder: Path, tag: str) -> str:
    """Writes a field like `source`'s with every structure moved and resized, and a game file
    that plays on it; returns that file's path, for `human_config.game`."""
    base = game(source)
    raw = tomllib.loads(base.field_path.read_text())
    if raw.get("units", "m") != "m" or any("vertices" not in o for o in raw["obstacles"]):
        raise ValueError(f"{base.field_path}: only fields of boxes in metres can be jittered")
    lines = [
        f'name = "{raw["name"]}_{tag}"',
        'units = "m"',
        f"boundary = {raw['boundary']}",
    ]

    def points(b):
        x0, y0, x1, y1 = b
        return ", ".join(f"[{x:.4f}, {y:.4f}]" for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))

    jittered = jittered_obstacles(raw, rng)
    for o in jittered:
        lines += ["", "[[obstacles]]", f'name = "{o["name"]}"', f"vertices = [{points(o['box'])}]"]
    size = np.asarray(raw["boundary"][2], float)
    before = {o["name"]: _box(o["vertices"]) for o in raw["obstacles"]}
    moved = {o["name"]: np.asarray(o["box"], float) for o in jittered}
    for z in raw.get("terrain", []):
        box = _box(z["vertices"])
        b = _follow(box, _anchors(box, before, size), moved)
        if b is not None:
            lines += ["", "[[terrain]]", f'name = "{z["name"]}"', f'kind = "{z["kind"]}"',
                      f"vertices = [{points(b)}]",
                      *(f"{k} = {z[k]}" for k in BUMP_SHAPE if k in z)]  # fmt: skip
    for q in raw.get("passages", []):
        box = np.asarray(q["rect"], float)
        b = _follow(box, _anchors(box, before, size), moved)
        if b is not None:
            rect = ", ".join(f"{c:.4f}" for c in b)
            lines += ["", "[[passages]]", f'name = "{q["name"]}"', f'axis = "{q["axis"]}"',
                      f"rect = [{rect}]"]  # fmt: skip
    folder.mkdir(parents=True, exist_ok=True)
    field = folder / f"field_{tag}.toml"
    field.write_text("\n".join(lines) + "\n")
    text = (PLAY / f"{source}.toml").read_text().splitlines()
    text = [f'field = "{field.resolve()}"' if s.startswith("field = ") else s for s in text]
    out = folder / f"game_{tag}.toml"
    out.write_text("\n".join(text) + "\n")
    try:
        game(str(out))
        load_field(field)
    except ValueError:
        return jittered_game(source, rng, folder, tag)
    return str(out)


class FieldMix:
    """Parts are `ArenaEnv`s on the "train" split, each on its own field."""

    def __init__(self, parts: Sequence[ArenaEnv]):
        self.parts = list(parts)
        self.sizes = [p.num_worlds for p in self.parts]
        self.num_worlds = sum(self.sizes)
        self.cuts = np.cumsum([0, *self.sizes])
        self.spec = self.parts[0].spec
        first = self.parts[0]
        self._obs = np.zeros((self.num_worlds, *first._obs.shape[1:]), np.float32)
        self._final_obs = np.zeros_like(self._obs)
        self._final_priv = np.zeros((self.num_worlds, *first._priv.shape[1:]), np.float32)
        self._priv = np.zeros_like(self._final_priv)
        self._reward = np.zeros(self._obs.shape[:2], np.float32)
        self._terminated = np.zeros(self._obs.shape[:2], bool)
        self._truncated = np.zeros_like(self._terminated)

    def _slices(self):
        return [slice(a, b) for a, b in zip(self.cuts[:-1], self.cuts[1:], strict=True)]

    @property
    def brain(self) -> np.ndarray:
        return np.concatenate([p.brain for p in self.parts])

    @property
    def role(self) -> np.ndarray:
        return np.concatenate([p.role for p in self.parts])

    def set_brains(self, **weights) -> None:
        for p in self.parts:
            p.set_brains(**weights)

    def reset(self, seed: int) -> np.ndarray:
        for k, (p, s) in enumerate(zip(self.parts, self._slices(), strict=True)):
            self._obs[s] = p.reset(seed * 31 + k)
        return self._obs

    def replace_part(self, k: int, env: ArenaEnv, seed: int) -> None:
        if env.num_worlds != self.sizes[k]:
            raise ValueError("a replacement needs as many worlds")
        self.parts[k] = env
        self._obs[self._slices()[k]] = env.reset(seed)

    def privileged(self) -> np.ndarray:
        for p, s in zip(self.parts, self._slices(), strict=True):
            self._priv[s] = p.privileged()
        return self._priv

    def step(self, actions: np.ndarray):
        done, episodes = [], []
        for p, s in zip(self.parts, self._slices(), strict=True):
            obs, rew, term, trunc, info = p.step(actions[s])
            self._obs[s], self._reward[s] = obs, rew
            self._terminated[s], self._truncated[s] = term, trunc
            self._final_obs[s], self._final_priv[s] = info["final_obs"], info["final_privileged"]
            done.append(info["done"])
            episodes.append(info["episodes"])
        info = {
            "done": np.concatenate(done),
            "final_obs": self._final_obs,
            "final_privileged": self._final_priv,
            "episodes": np.concatenate(episodes),
        }
        return self._obs, self._reward, self._terminated, self._truncated, info


def part(
    game_file: str, worlds: int, config: ArenaConfig, threads: int, humans: HumanArrays | None
) -> ArenaEnv:
    g = game(game_file)
    env = ArenaEnv(worlds, replace(config, field_path=g.field_path, human_game=game_file),
                   threads=threads)  # fmt: skip
    if humans is not None:
        env.set_humans(humans)
    return env
