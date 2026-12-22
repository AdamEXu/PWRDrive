"""Render version 2's held-out episodes from above: an mp4 and one still per chapter. Needs ffmpeg.

    uv run python -m pwrdrive.learned_driving.arena_compare run
    uv run python -m pwrdrive.learned_driving.arena_video

The motion is what `arena_compare` recorded while it measured, so a panel cannot differ from the
episode that was counted. Episodes are taken in seed order: the first of each line-up, then
version 2's first failure in each, then the first in which the three controllers did not all end
the same way.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .arena_compare import CONTROLLERS, OUT
from .arena_config import Behaviour, Role
from .arena_policy import CHECKPOINTS
from .config import Outcome
from .field import load_field
from .video import (
    BAD,
    BG,
    BLOCK,
    EGO,
    FLOOR,
    FOOTER,
    FPS,
    GOOD,
    HOLD_S,
    INK,
    MOVER,
    MUTED,
    PANEL,
    SOLID,
    SS,
    STILL,
    TARGET,
    H,
    Panel,
    W,
    boxes,
    font,
    square,
)  # fmt: skip

LEARNED, ALLY = INK, "#7db0ee"
TITLES = {
    "parked": "Parked robots",
    "mixed": "Mixed traffic",
    "defended": "Scripted defence",
    "unseen": "Unseen defence",
    "duel_strong": "Duel, learned defender",
    "match_strong": "3 v 3, learned defenders",
}
NAMES = {"v2": "version 2", "v1": "version 1", "baseline": "baseline"}
WORDS = {
    Outcome.ARRIVED: "ARRIVED",
    Outcome.HIT_STRUCTURE: "FAILED: hit a structure",
    Outcome.TIMED_OUT: "FAILED: out of time",
}
CAPTION = 60
HIT_RING_S = 0.6


class ArenaPanel(Panel):
    def __init__(self, box, runs: dict, condition: str, who: str, index: int, name_driver: bool):
        data = runs[condition, who]
        self.F = load_field().arrays
        self.world = {k[6:]: v[index] for k, v in data.items() if k.startswith("world/")}
        end = int(np.argmax(data["trace/outcome"][:, index] != 0))
        self.s = {k[6:]: v[: end + 1, index] for k, v in data.items() if k.startswith("trace/")}
        self.times = self.s["tick"] * 0.02
        self.end = float(self.times[-1])
        self.outcome = Outcome(int(self.s["outcome"][-1]))
        self.name = NAMES[who].capitalize() if name_driver else TITLES[condition]
        kinds = {
            Behaviour(b).name.lower().replace("_", " ")
            for b, r in zip(self.world["behaviour"], self.world["role"], strict=True)
            if r == Role.DEFENDER and b != Behaviour.BRAIN
        }
        if name_driver:
            self.name += f", {TITLES[condition].lower()}"
        elif kinds and condition != "match_strong":
            self.name += f": {', '.join(sorted(kinds))}"
        self.box = box
        x0, y0, x1, y1 = box
        self.scale = min((x1 - x0 - 16) / self.F.length, (y1 - y0 - CAPTION - 8) / self.F.width)
        self.ox = (x0 + x1 - self.scale * self.F.length) / 2
        self.oy = y0 + CAPTION + self.scale * self.F.width

    def color(self, j: int) -> str:
        kind, role = self.world["behaviour"][j], self.world["role"][j]
        if kind == Behaviour.BRAIN:
            return LEARNED if role == Role.DEFENDER else ALLY
        if kind == Behaviour.PARKED:
            return STILL
        return BLOCK if role == Role.DEFENDER else MOVER

    def draw(self, d: ImageDraw.ImageDraw, t: float) -> None:
        x0, y0, x1, y1 = (v * SS for v in self.box)
        d.rounded_rectangle((x0, y0, x1, y1), 8 * SS, fill=PANEL)
        F, s = self.F, self.s
        last = len(self.times) - 1
        k = min(int(np.searchsorted(self.times, t, side="right")) - 1, last)
        n = min(k + 1, last)
        span = self.times[n] - self.times[k]
        f = float(np.clip((t - self.times[k]) / span, 0, 1)) if span > 0 else 0.0
        x, y = (s[q][k] + f * (s[q][n] - s[q][k]) for q in ("x", "y"))
        turn = (s["yaw"][n] - s["yaw"][k] + np.pi) % (2 * np.pi) - np.pi
        yaw, half = s["yaw"][k] + f * turn, self.world["half"]
        done = t >= self.end
        failed = done and self.outcome != Outcome.ARRIVED

        walls = F.edges[: F.bound.shape[0]]
        corners = self.px([(e[0], e[1]) for e in walls])
        d.polygon(corners, fill=FLOOR, outline=SOLID, width=2 * SS)
        for v, count in zip(F.poly_v, F.poly_n, strict=True):
            d.polygon(self.px(v[:count]), fill=SOLID)

        tx, ty, tyaw = (float(s[q][0]) for q in ("tx", "ty", "tyaw"))
        goal = square(tx, ty, tyaw, half[0])
        self.line(d, [*goal, goal[0]], TARGET, 3.5)
        nose = (tx + half[0] * np.cos(tyaw), ty + half[0] * np.sin(tyaw))
        self.line(d, [(tx, ty), nose], TARGET, 4)

        back = max(k - 12, 0)
        for j in range(1, int(self.world["n"])):
            past = zip(s["x"][back : k + 1, j], s["y"][back : k + 1, j], strict=True)
            self.line(d, [*past, (x[j], y[j])], self.color(j), 2)
            self.robot(d, x[j], y[j], yaw[j], half[j], self.color(j))
        past = zip(s["x"][: k + 1, 0], s["y"][: k + 1, 0], strict=True)
        self.line(d, [*past, (x[0], y[0])], EGO, 3)
        self.robot(d, x[0], y[0], yaw[0], half[0], EGO, BAD if failed else None)

        hits = s["hard_hits"] + s["hard_taken"]
        recent = int(np.searchsorted(self.times, t - HIT_RING_S))
        if not done and hits[k] > hits[min(recent, k)]:
            (cx, cy), r = self.px([(x[0], y[0])])[0], 0.95 * self.scale * SS
            d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=BAD, width=3 * SS)

        left, right = x0 + 14 * SS, x1 - 14 * SS
        d.text((left, y0 + 8 * SS), self.name, font=font(20), fill=INK)
        word, color = (WORDS[self.outcome], BAD if failed else GOOD) if done else ("", MUTED)
        shown = min(t, self.end)
        d.text(
            (right, y0 + 8 * SS), f"{word}  {shown:.1f} s", font=font(20), fill=color, anchor="ra"
        )
        tally = f"hard hits {hits[k]:.0f}   in contact {s['contact_s'][k]:.1f} s"
        tally += f"   pinned {s['pinned_s'][k]:.1f} s"
        d.text((left, y0 + 33 * SS), tally, font=font(17), fill=MUTED)


def legend(d: ImageDraw.ImageDraw) -> None:
    x, y = 16, H - FOOTER + 14
    items = ((EGO, "driver under test"), (TARGET, "target"), (LEARNED, "learned defender"),
             (BLOCK, "scripted defender"), (ALLY, "other version 2 driver"), (MOVER, "traffic"),
             (STILL, "parked"), (SOLID, "structure"))  # fmt: skip
    for color, text in items:
        box = [v * SS for v in (x, y, x + 22, y + 22)]
        if color == TARGET:
            d.rectangle(box, outline=color, width=4 * SS)
        else:
            d.rectangle(box, fill=color)
        d.text(((x + 30) * SS, (y + 11) * SS), text, font=font(18), fill=MUTED, anchor="lm")
        x += 54 + d.textlength(text, font=font(18)) / SS
    note = "Red ring: hit at 2 m/s or more. Real time."
    d.text(((W - 16) * SS, (y + 11) * SS), note, font=font(18), fill=MUTED, anchor="rm")


def render(title: str, note: str, panels: list[ArenaPanel], t: float) -> Image.Image:
    im = Image.new("RGB", (W * SS, H * SS), BG)
    d = ImageDraw.Draw(im)
    d.text((16 * SS, 14 * SS), title, font=font(32), fill=INK)
    d.text((16 * SS, 56 * SS), note, font=font(20), fill=MUTED)
    for p in panels:
        p.draw(d, t)
    legend(d)
    return im.resize((W, H), Image.Resampling.LANCZOS)


def chapters(runs: dict):
    """Title, note, (condition, controller, world index) of each panel, and whether a panel is
    named after its driver."""
    ends = {key: data["episodes"]["outcome"] for key, data in runs.items()}
    traced = len(next(iter(runs.values()))["world/n"])
    yield (
        "Version 2: the first held-out episode of each line-up",
        "Chosen by seed order, not by result. Contact is legal; driving hard into a structure "
        "or running out of 15 s is a failure.",
        [(c, "v2", 0) for c in TITLES],
        False,
    )
    lost = {c: np.flatnonzero(ends[c, "v2"][:traced] != Outcome.ARRIVED) for c in TITLES}
    shares = ", ".join(
        f"{TITLES[c].split(',')[0].lower()} {100 * np.mean(ends[c, 'v2'] != 1):.0f}%"
        for c in TITLES
    )
    yield (
        "Version 2: its first failure in each line-up",
        f"Every panel is a failure by selection. How often it fails: {shares}.",
        [(c, "v2", int(i[0])) for c, i in lost.items() if len(i)],
        False,
    )
    picks = []
    for c in ("duel_strong", "unseen"):
        won = np.stack([ends[c, who][:traced] == Outcome.ARRIVED for who in CONTROLLERS])
        picks += [(c, who, int(np.argmax(won.any(0) & ~won.all(0)))) for who in CONTROLLERS]
    yield (
        "Same episode, three drivers: a learned defender above, an unseen scripted one below",
        "The first held-out episode of each line-up in which the three did not all arrive or all "
        "fail.",
        picks,
        True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, default=OUT)
    p.add_argument("--out", type=Path, default=CHECKPOINTS / "video" / "held_out_v2.mp4")
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    runs = {}
    for c in TITLES:
        for who in CONTROLLERS:
            with np.load(args.results / f"{c}__{who}.npz") as f:
                runs[c, who] = {k: f[k] for k in f.files}
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20",
               "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
               str(args.out)]  # fmt: skip
    ffmpeg = subprocess.Popen(command, stdin=subprocess.PIPE)
    total = 0
    for i, (title, note, picks, named) in enumerate(chapters(runs), start=1):
        panels = [ArenaPanel(b, runs, *q, named) for b, q in zip(boxes(), picks, strict=False)]
        for q, (condition, who, index) in zip(panels, picks, strict=True):
            seed = q.world["seed"]
            print(f"{i}  {condition:13s}{who:9s} #{index:<4d} seed {seed}  "
                  f"{WORDS[q.outcome]} at {q.end:.1f} s")  # fmt: skip
        length = max(q.end for q in panels) + HOLD_S
        frames = round(length * FPS)
        for k in range(frames):
            ffmpeg.stdin.write(render(title, note, panels, k / FPS).tobytes())
        still = args.out.with_name(f"{args.out.stem}_{i}.png")
        render(title, note, panels, length).save(still)
        print(still)
        total += frames
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise RuntimeError("ffmpeg failed")
    print(f"{args.out}  {total / FPS:.1f} s")


if __name__ == "__main__":
    main()
