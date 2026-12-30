"""The strategist's network: a small convolution over the 24 x 12 cells, one logit a cell.

Everything it remembers is in its inputs (`watch`), so it keeps no state. The functions take either
array library: MLX trains them, plain numpy runs them on the robot and in tests. The critic is a
second network of the same kind that also sees the truth."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np

from pwrdrive.learned_driving import mirror

from . import kernel as sk
from . import watch

CELLS, FUELS, CAPS = sk.CELLS, sk.FUELS, len(sk.CAPS)
STATIC = 8
DERIVED = 8
WIDE, CRITIC_WIDE = 48, 32
ENTITY, GLOBAL, HEAD = 32, 128, 128
BUCKET = 256
FORMAT = 1


def _cell_places() -> np.ndarray:
    i, j = np.meshgrid(np.arange(sk.CELLS_X), np.arange(sk.CELLS_Y), indexing="ij")
    return np.stack([(i + 0.5) / sk.CELLS_X, (j + 0.5) / sk.CELLS_Y], -1).astype(np.float32)


PLACES = _cell_places()
SIZE = np.array([16.541, 8.069], np.float32)  # m, near enough to turn shares into distances


def init(rng, critic: bool = False, wide: int | None = None) -> dict[str, np.ndarray]:
    def w(i, o, gain=1.0):
        return (rng.normal(0.0, gain / np.sqrt(i), (i, o))).astype(np.float32)

    wide = wide or (CRITIC_WIDE if critic else WIDE)
    maps = len(watch.MAPS) + STATIC + DERIVED + (len(watch.TRUE_MAPS) if critic else 0)
    entity = len(watch.OTHER) + (len(watch.TRUE_OTHER) if critic else 0)
    flat = len(watch.NUMBERS) + 2 * ENTITY + (len(watch.TRUE_NUMBERS) if critic else 0)
    p = {"e0": w(entity, ENTITY, 1.4), "g0": w(flat, GLOBAL, 1.4), "g1": w(GLOBAL, wide),
         "c0": w(9 * maps, wide, 1.4), "c1": w(9 * wide, wide, 1.4), "c2": w(9 * wide, wide, 1.4),
         "h0": w(2 * wide + GLOBAL, HEAD, 1.4)}  # fmt: skip
    if critic:
        p["value"] = w(HEAD, 1, 0.1)
    else:
        p |= {"cell": w(wide, 1, 0.01), "query": w(HEAD, wide, 0.01),
              "fuel": w(HEAD, FUELS, 0.01), "cap": w(HEAD, CAPS, 0.01)}  # fmt: skip
    biases = {f"{k}_b": np.zeros(v.shape[1], np.float32) for k, v in p.items() if k != "query"}
    return p | biases


def _slow_conv(xp) -> bool:
    """MLX's own convolution takes five times as long to differentiate on a CPU as a product."""
    return xp is np or xp.default_device() == xp.Device(xp.cpu)


def _conv(xp, x, w, b):
    n, wide = x.shape[0], x.shape[-1]
    if not _slow_conv(xp):
        return xp.conv2d(x, xp.transpose(w.reshape(3, 3, wide, -1), (3, 0, 1, 2)), padding=1) + b
    if xp is np:
        pad = np.zeros((n, sk.CELLS_X + 2, sk.CELLS_Y + 2, wide), x.dtype)
        pad[:, 1:-1, 1:-1] = x
    else:
        pad = xp.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    near = xp.concatenate([pad[:, i : i + sk.CELLS_X, j : j + sk.CELLS_Y] for i in range(3)
                           for j in range(3)], -1)  # fmt: skip
    return (near.reshape(-1, 9 * wide) @ w).reshape(n, sk.CELLS_X, sk.CELLS_Y, -1) + b


def _derived(xp, flat):
    """What a cell is to this robot and to its last goal, from the numbers alone."""
    at = lambda k: flat[:, watch.AT[k]][:, None, None]  # noqa: E731
    px, py = xp.array(PLACES[..., 0])[None], xp.array(PLACES[..., 1])[None]
    dx = (px - 0.5 * (at("x") + 1.0)) * float(SIZE[0])
    dy = (py - 0.5 * (at("y") + 1.0)) * float(SIZE[1])
    d = xp.sqrt(dx * dx + dy * dy + 1e-4)
    gx, gy = dx - 8.0 * at("goal_x"), dy - 8.0 * at("goal_y")
    return xp.stack(
        [dx / 8.0, dy / 8.0, d / 8.0, xp.exp(-d), (dx * at("cos") + dy * at("sin")) / (d + 0.3),
         (dx * at("vx") + dy * at("vy")) / (d + 0.3), xp.exp(-(gx * gx + gy * gy)),
         xp.exp(-(gx * gx + gy * gy) / 9.0)], -1,
    )  # fmt: skip


def trunk(xp, p, static, maps, flat, true_maps=None, true_flat=None):
    relu = lambda x: xp.maximum(x, 0.0)  # noqa: E731
    n, k = maps.shape[0], len(watch.NUMBERS)
    numbers, others = flat[:, :k], flat[:, k:].reshape(n, watch.OTHERS, -1)
    here = others[..., :1]
    if true_flat is not None:
        q = len(watch.TRUE_NUMBERS)
        numbers = xp.concatenate([numbers, true_flat[:, :q]], -1)
        others = xp.concatenate([others, true_flat[:, q:].reshape(n, watch.OTHERS, -1)], -1)
        maps = xp.concatenate([maps, true_maps], -1)
    e = relu(others @ p["e0"] + p["e0_b"]) * here
    g = xp.concatenate([numbers, e.max(1), e.sum(1) / watch.OTHERS], -1)
    g = relu(g @ p["g0"] + p["g0_b"])
    field = xp.broadcast_to(static[None], (n, *static.shape))
    x = xp.concatenate([maps, field, _derived(xp, flat)], -1)
    x = relu(_conv(xp, x, p["c0"], p["c0_b"]) + (g @ p["g1"] + p["g1_b"])[:, None, None])
    x = relu(_conv(xp, x, p["c1"], p["c1_b"])) + x
    x = relu(_conv(xp, x, p["c2"], p["c2_b"])) + x
    pooled = xp.concatenate([x.mean((1, 2)), x.max((1, 2)), g], -1)
    return x, relu(pooled @ p["h0"] + p["h0_b"])


def logits(xp, p, static, maps, flat):
    """Of the cells (N, 288), those not allowed at -1e9, of the fuel actions and of the caps."""
    x, h = trunk(xp, p, static, maps, flat)
    n = maps.shape[0]
    cell = (x @ p["cell"])[..., 0] + (x * (h @ p["query"])[:, None, None]).sum(-1)
    may = maps[..., watch.MAPS.index("open")] > 0.5
    cell = xp.where(may, cell, -1e9).reshape(n, CELLS)
    return cell, h @ p["fuel"] + p["fuel_b"], h @ p["cap"] + p["cap_b"]


def value(xp, p, static, maps, flat, true_maps, true_flat):
    _, h = trunk(xp, p, static, maps, flat, true_maps, true_flat)
    return (h @ p["value"] + p["value_b"])[:, 0]


def drawn(rng, scores: np.ndarray, greedy: bool = False) -> np.ndarray:
    """The scores with the draw of a choice in them: the highest is chosen."""
    if greedy:
        return scores
    u = rng.random(scores.shape, np.float32)
    return scores - np.log(-np.log(u + 1e-12) + 1e-12)


def pick(rng, scores: np.ndarray, greedy: bool = False) -> np.ndarray:
    return np.argmax(drawn(rng, scores, greedy), 1)


def save(path: Path, params: dict, **meta) -> None:
    data = io.BytesIO()
    about = {"format": FORMAT, "maps": watch.MAPS, "numbers": watch.NUMBERS, "other": watch.OTHER}
    np.savez(data, **{f"pi/{k}": np.asarray(v) for k, v in params.items()},
             meta=json.dumps(about | meta))  # fmt: skip
    mirror.put(path, data.getvalue())


def load(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as f:
        meta = json.loads(str(f["meta"]))
        for k, now in (("maps", watch.MAPS), ("numbers", watch.NUMBERS), ("other", watch.OTHER)):
            if tuple(meta[k]) != now:
                raise ValueError(f"{path} was trained on other inputs: {k}")
        return {k[3:]: f[k] for k in f.files if k.startswith("pi/")}


def stamp_of(path: str | Path) -> dict | None:
    """What the robots were told that this policy was trained with (`stamp`)."""
    with np.load(path) as f:
        return json.loads(str(f["meta"])).get("stamp")


def rows_to(n: int) -> int:
    """`n` rounded up, so that compiled functions see few shapes."""
    return 16 * -(-n // 16) if n <= BUCKET else BUCKET * -(-n // BUCKET)


class Player:
    """A policy as something that chooses: `player(maps, flat, rng)` -> cell, fuel, cap index."""

    def __init__(self, params: dict, static: np.ndarray, greedy: bool = False):
        self.params, self.static, self.greedy = params, static, greedy

    def logits(self, maps, flat):
        return logits(np, self.params, self.static, maps, flat)

    def scores(self, maps, flat, rng):
        return tuple(drawn(rng, s, self.greedy) for s in self.logits(maps, flat))

    def __call__(self, maps, flat, rng):
        return tuple(np.argmax(s, 1) for s in self.scores(maps, flat, rng))
