"""Spells of the learned defense skill beside the shadow on the same cases, from above: an mp4 and
a still per spell. Needs ffmpeg.

    uv run python -m pwrdrive.learned_driving.defense_video --skill PATH --out DIR

The spells are test cases (`defense_spells.cases`, seed 20261223) picked by a fixed rule: the
first valid case in which the mark is chosen as the shadow would, ours starts more than 4 m away
and the skill denies more than the shadow, the first in which the shadow denies more, and the
first started from where our robot's own play left it. Each plays the 2 s before the spell, the
spell and its 8 s tail.
"""

from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import arena_kernel as ak
from . import defense_skill as ds
from . import defense_spells as sp
from .config import TICK
from .defense import passage_table, settings
from .defense_eval import _kernel_config
from .geometry import njit
from .human_config import game
from .human_sim import DT, SETTLE_TICKS
from .video import BG, FLOOR, INK, MUTED, PANEL, SOLID, SS, font, square

W, H, FPS = 1760, 720, 25
TOP, MARGIN, GAP = 150, 30, 30
LEAD_S = 2.0
OURS, MARK, FOE, MATE, DENY = "#c3202a", "#1458c8", "#9cb8e8", "#eba3a7", "#12915a"
FRAMES = int((LEAD_S + sp.SPELL_S[1] + sp.TAIL_S) / TICK / sp.FRAME_TICKS) + 4


def record(case: dict, arm: str, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    g = game(sp.GAME)
    K = _kernel_config(g, None)
    samples = round((g.teleop[1] - g.teleop[0]) / DT) + SETTLE_TICKS // 5
    S = np.zeros(1, ak.WORLD)
    out, rec = np.zeros(sp.V_SIZE), np.zeros((FRAMES, sp.R_SIZE))
    c = np.array([case[k] for k in ("t0", "pick", "start_m", "spell_s", "ratio")], float)
    _one(S, g.field.arrays, K, settings(), passage_table(g), np.uint64(case["seeds"]), c,
         sp.ARMS[arm], theta if arm == "skill" else ds.NONE, samples, out, rec)  # fmt: skip
    used = rec[:, sp.R_TICK] > 0
    return out, rec[used]


@njit
def _one(S, F, K, P, passages, seed, c, arm, theta, samples, out, rec):
    sp.one_spell(S, 0, F, K, P, passages, seed, c[0], c[1], c[2], c[3], c[4], arm, theta,
                 samples, out, rec, LEAD_S)  # fmt: skip


class Side:
    def __init__(self, left: float, title: str, out: np.ndarray, rec: np.ndarray):
        self.title, self.out, self.rec = title, out, rec
        g = game(sp.GAME)
        self.F = g.field.arrays
        across = (W - 2 * MARGIN - GAP) / 2
        self.scale = across / self.F.length
        self.ox, self.oy = left, TOP + self.scale * self.F.width
        self.box = (left - 8, TOP - 44, left + across + 8, self.oy + 54)

    def px(self, pts):
        return [((self.ox + x * self.scale) * SS, (self.oy - y * self.scale) * SS) for x, y in pts]

    def draw(self, d: ImageDraw.ImageDraw, k: int) -> None:
        F, r = self.F, self.rec[min(k, len(self.rec) - 1)]
        x0, y0, x1, y1 = (v * SS for v in self.box)
        d.rounded_rectangle((x0, y0, x1, y1), 8 * SS, fill=PANEL)
        walls = F.edges[: F.bound.shape[0]]
        d.polygon(self.px([(e[0], e[1]) for e in walls]), fill=FLOOR, outline=SOLID, width=2 * SS)
        for v, count in zip(F.poly_v, F.poly_n, strict=True):
            d.polygon(self.px(v[:count]), fill=SOLID)
        m = int(r[sp.R_MARK])
        dx, dy = r[sp.R_DENY_X], r[sp.R_DENY_Y]
        ring = [(dx + 0.35 * math.cos(a), dy + 0.35 * math.sin(a)) for a in np.linspace(0, 6.3, 24)]
        d.line(self.px(ring), fill=DENY, width=3 * SS)
        first = max(k - 50, 0)
        for j in range(6):
            at = sp.R_POSE + 3 * j
            trail = [(q[at], q[at + 1]) for q in self.rec[first : k + 1]]
            color = OURS if j == 0 else MARK if j == m else MATE if j < 3 else FOE
            if len(trail) > 1:
                d.line(self.px(trail), fill=color, width=2 * SS)
            x, y, yaw = r[sp.R_POSE + 3 * j : sp.R_POSE + 3 * j + 3]
            d.polygon(self.px(square(x, y, yaw, 0.45)), fill=color)
            tip = (x + 0.38 * math.cos(yaw), y + 0.38 * math.sin(yaw))
            d.line(self.px([(x, y), tip]), fill="#ffffff", width=3 * SS)
        t = (r[sp.R_TICK] - self.rec[0, sp.R_TICK]) * TICK - LEAD_S
        start = self.rec[0, sp.R_POINTS]
        state = "defending" if r[sp.R_DEFENDING] else ("before the spell" if t < 0 else "own play")
        d.text((x0 + 14 * SS, y0 + 10 * SS), self.title, font=font(24), fill=INK)
        d.text((x1 - 14 * SS, y0 + 12 * SS), f"{t:+5.1f} s  {state}", font=font(20), fill=MUTED,
               anchor="ra")  # fmt: skip
        note = (f"mark's points since the spell began {r[sp.R_POINTS] - start:4.1f}    "
                f"our fouls {int(r[sp.R_FOULS])}")  # fmt: skip
        d.text((x0 + 14 * SS, y1 - 34 * SS), note, font=font(20), fill=INK)


def frame(title: str, note: str, sides: list[Side], k: int) -> Image.Image:
    im = Image.new("RGB", (W * SS, H * SS), BG)
    d = ImageDraw.Draw(im)
    d.text((MARGIN * SS, 16 * SS), title, font=font(30), fill=INK)
    d.text((MARGIN * SS, 54 * SS), note, font=font(19), fill=MUTED)
    for s in sides:
        s.draw(d, k)
    legend = (
        (OURS, "our robot (red)"), (MARK, "its mark"), (FOE, "other opponents (blue)"),
        (MATE, "teammates"),
        (DENY, "where the mark was last seen scoring"),
    )  # fmt: skip
    x = MARGIN
    for color, text in legend:
        d.rectangle([v * SS for v in (x, H - 30, x + 18, H - 12)], fill=color)
        d.text(((x + 26) * SS, (H - 21) * SS), text, font=font(17), fill=MUTED, anchor="lm")
        x += 50 + d.textlength(text, font=font(17)) / SS
    return im.resize((W, H), Image.Resampling.LANCZOS)


def pick(c: dict, arms: dict[str, np.ndarray]) -> list[tuple[int, str]]:
    none, shadow, skill = arms["none"], arms["shadow"], arms["skill"]

    def mark(o):
        return o[:, sp.V_MARK_SPELL] + o[:, sp.V_MARK_TAIL]

    valid = (none[:, sp.V_VALID] == 1) & (skill[:, sp.V_VALID] == 1)
    rules = (
        ("the skill denies more", (c["pick"] < 0.5) & (c["start_m"] > 4.0)
         & (mark(skill) + 2.0 < mark(shadow))),
        ("the shadow denies more", (c["pick"] < 0.5) & (mark(shadow) + 2.0 < mark(skill))),
        ("started from its own play", (c["pick"] < 0.5) & (c["start_m"] == 0.0)
         & (mark(none) > 6.0)),
    )  # fmt: skip
    found = []
    for why, rule in rules:
        rows = np.flatnonzero(valid & rule)
        if len(rows):
            found.append((int(rows[0]), why))
    return found


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--skill", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cases", type=int, default=600)
    p.add_argument("--seed", type=int, default=20261223)
    args = p.parse_args()
    theta = ds.load(args.skill)
    c = sp.cases(args.cases, args.seed)
    arms = {
        "none": sp.play("none", c),
        "shadow": sp.play("shadow", c),
        "skill": sp.play("skill", c, theta),
    }
    chosen = pick(c, arms)
    args.out.mkdir(parents=True, exist_ok=True)
    video = args.out / "spells.mp4"
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt",
               "yuv420p", "-crf", "20", str(video)]  # fmt: skip
    ffmpeg = subprocess.Popen(command, stdin=subprocess.PIPE)
    for n, (q, why) in enumerate(chosen):
        case = {k: v[q] for k, v in c.items()}
        sides = []
        for left, arm, name in ((MARGIN, "shadow", "Shadow"), (MARGIN + (W - 2 * MARGIN + GAP) / 2,
                                "skill", "Learned skill")):  # fmt: skip
            out, rec = record(case, arm, theta)
            alone = arms["none"][q, sp.V_MARK_SPELL] + arms["none"][q, sp.V_MARK_TAIL]
            denied = alone - out[sp.V_MARK_SPELL] - out[sp.V_MARK_TAIL]
            sides.append(Side(left, f"{name}: denies {denied:.1f} of {alone:.1f}", out, rec))
        frames = max(len(s.rec) for s in sides)
        title = f"Spell {n + 1}: {why}"
        start = arms["none"][q, sp.V_START_M]
        note = (f"A {case['spell_s']:.1f} s spell, pushing force {case['ratio']:.2f} times its "
                f"kind's, starting {start:.1f} m from the mark; then 8 s of our own play. "
                "Denied: the mark's points in spell and tail with nobody defending, less with "
                "this defender. Real time.")  # fmt: skip
        for k in range(frames):
            im = frame(title, note, sides, k)
            ffmpeg.stdin.write(im.tobytes())
            if k == int((LEAD_S + 0.6 * case["spell_s"]) / TICK / sp.FRAME_TICKS):
                im.save(args.out / f"spell{n + 1}.png")
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise SystemExit("ffmpeg failed")
    print(video, [why for _, why in chosen])


if __name__ == "__main__":
    main()
