"""Films of version 3's final test, seen from above. Needs ffmpeg and `human_compare run`.

    uv run python -m pwrdrive.learned_driving.human_retrain_video

`among_people.mp4` shows version 3 among human-like robots: the first episodes of the conditions in
seed order, then its first failures. `v2_and_v3.mp4` shows the same episodes driven by version 2
above and version 3 below, again the first ones in seed order. The motion is what the test recorded.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .arena_config import Behaviour, Role
from .arena_video import ALLY, CAPTION, LEARNED, WORDS, ArenaPanel
from .config import Outcome
from .field import load_field
from .human_compare import OUT
from .human_population import V3
from .video import (
    BAD,
    BG,
    BLOCK,
    EGO,
    FOOTER,
    FPS,
    GOOD,
    HOLD_S,
    INK,
    MOVER,
    MUTED,
    SOLID,
    SS,
    STILL,
    TARGET,
    H,
    W,
    boxes,
    font,
)  # fmt: skip

TITLES = {
    "human_fitted": "Human-like robots",
    "human_defended": "One of them defends it",
    "human_varied_0": "Unfamiliar habits",
    "human_varied_1": "Unfamiliar habits, others",
    "human_fast_0": "Fast robots",
    "human_fast_1": "Fast robots, others",
    "human_parked": "Some broken down",
    "duel_strong": "Duel, strong learned defender",
}
NAMES = {"v2": "version 2", "v3": "version 3"}
BUMP_RING_S = 0.7


class HumanPanel(ArenaPanel):
    def __init__(self, box, data: dict, title: str, index: int):
        self.F = load_field().arrays
        self.world = {k[6:]: v[index] for k, v in data.items() if k.startswith("world/")}
        end = int(np.argmax(data["trace/outcome"][:, index] != 0))
        self.s = {k[6:]: v[: end + 1, index] for k, v in data.items() if k.startswith("trace/")}
        self.times = self.s["tick"] * 0.02
        self.end = float(self.times[-1])
        self.outcome = Outcome(int(self.s["outcome"][-1]))
        self.name, self.box, self.now = title, box, 0
        self.needless = self.s["bumps"][:, :3].sum(1)
        x0, y0, x1, y1 = box
        self.scale = min((x1 - x0 - 16) / self.F.length, (y1 - y0 - CAPTION - 8) / self.F.width)
        self.ox = (x0 + x1 - self.scale * self.F.length) / 2
        self.oy = y0 + CAPTION + self.scale * self.F.width

    def color(self, j: int) -> str:
        if self.world["behaviour"][j] == Behaviour.PARKED:
            return STILL
        if self.s["role"][self.now, j] == Role.DEFENDER:
            return LEARNED if self.world["behaviour"][j] == Behaviour.BRAIN else BLOCK
        return ALLY if self.world["team"][j] == self.world["team"][0] else MOVER

    def draw(self, d: ImageDraw.ImageDraw, t: float) -> None:
        self.now = k = max(int(np.searchsorted(self.times, t, side="right")) - 1, 0)
        super().draw(d, t)
        recent = int(np.searchsorted(self.times, t - BUMP_RING_S))
        if self.needless[k] > self.needless[min(recent, k)]:
            (cx, cy), r = self.px([(self.s["x"][k, 0], self.s["y"][k, 0])])[0], 34 * SS
            d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=GOOD, width=4 * SS)
        text = f"needless contacts {self.needless[k]:.0f}"
        x1, y0 = self.box[2] - 14, self.box[1] + 33
        d.text((x1 * SS, y0 * SS), text, font=font(17), fill=MUTED, anchor="ra")


def legend(d: ImageDraw.ImageDraw) -> None:
    x, y = 16, H - FOOTER + 14
    items = ((EGO, "driver under test"), (TARGET, "target"), (ALLY, "teammate"),
             (MOVER, "opponent"), (BLOCK, "defending"), (LEARNED, "learned defender"),
             (STILL, "broken down"), (SOLID, "structure"))  # fmt: skip
    for color, text in items:
        box = [v * SS for v in (x, y, x + 22, y + 22)]
        if color == TARGET:
            d.rectangle(box, outline=color, width=4 * SS)
        else:
            d.rectangle(box, fill=color)
        d.text(((x + 30) * SS, (y + 11) * SS), text, font=font(18), fill=MUTED, anchor="lm")
        x += 54 + d.textlength(text, font=font(18)) / SS
    d.ellipse([v * SS for v in (x, y, x + 22, y + 22)], outline=GOOD, width=4 * SS)
    text = "ran into a robot needlessly"
    d.text(((x + 30) * SS, (y + 11) * SS), text, font=font(18), fill=MUTED, anchor="lm")
    x += 54 + d.textlength(text, font=font(18)) / SS
    d.ellipse([v * SS for v in (x, y, x + 22, y + 22)], outline=BAD, width=3 * SS)
    text = "impact at 2 m/s or more"
    d.text(((x + 30) * SS, (y + 11) * SS), text, font=font(18), fill=MUTED, anchor="lm")


def picture(title: str, note: str, panels: list[HumanPanel], t: float) -> Image.Image:
    im = Image.new("RGB", (W * SS, H * SS), BG)
    d = ImageDraw.Draw(im)
    d.text((16 * SS, 14 * SS), title, font=font(32), fill=INK)
    d.text((16 * SS, 56 * SS), note, font=font(20), fill=MUTED)
    for p in panels:
        p.draw(d, t)
    legend(d)
    return im.resize((W, H), Image.Resampling.LANCZOS)


def failures(runs: dict, most: int = 6) -> list[tuple[str, str, int]]:
    """Version 3's first failures in seed order, taking turns between the conditions."""
    found = []
    for c in (c for c in TITLES if c.startswith("human")):
        ends = runs[c, "v3"]["episodes"]["outcome"][: len(runs[c, "v3"]["world/n"])]
        lost = np.flatnonzero(ends != Outcome.ARRIVED)
        found += [(turn, c, "v3", int(i)) for turn, i in enumerate(lost)]
    return [f[1:] for f in sorted(found, key=lambda f: f[0])[:most]]


def film(out: Path, runs: dict, chapters: list, named: bool) -> None:
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "21",
               "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
               str(out)]  # fmt: skip
    ffmpeg = subprocess.Popen(command, stdin=subprocess.PIPE)
    for i, (title, note, picks) in enumerate(chapters, start=1):
        panels = []
        for box, (c, who, index) in zip(boxes(), picks, strict=False):
            name = f"{NAMES[who].capitalize()}, {TITLES[c].lower()}" if named else TITLES[c]
            panels.append(HumanPanel(box, runs[c, who], name, index))
            p = panels[-1]
            what = f"{WORDS[p.outcome]} at {p.end:.1f} s, {p.needless[-1]:.0f} needless"
            print(f"{out.stem} {i}  {c:15s}{who} #{index:<3d} seed {p.world['seed']}  {what}")
        length = max(p.end for p in panels) + HOLD_S
        for k in range(round(length * FPS)):
            ffmpeg.stdin.write(picture(title, note, panels, k / FPS).tobytes())
        for at, tag in ((0.45 * length, "mid"), (length, "end")):
            picture(title, note, panels, at).save(out.with_name(f"{out.stem}_{i}_{tag}.png"))
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise RuntimeError("ffmpeg failed")
    print(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, default=OUT)
    p.add_argument("--out", type=Path, default=V3 / "video")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = {}
    for c in TITLES:
        for who in NAMES:
            with np.load(args.results / f"{c}__{who}.npz") as f:
                runs[c, who] = {k: f[k] for k in f.files}
    note = "The first test episodes of each kind, in seed order and not chosen by result."
    first = ["human_fitted"] * 3 + ["human_defended"] * 3
    other = ["human_varied_0", "human_varied_1", "human_parked"]
    other += ["human_fast_0", "human_fast_1", "human_fast_0"]
    turn = lambda names: [(c, "v3", names[:i].count(c)) for i, c in enumerate(names)]  # noqa: E731
    chapters = [
        ("Version 3 among human-like robots", note, turn(first)),
        ("Version 3 among robots with habits it never met", note, turn(other)),
    ]
    if lost := failures(runs):
        text = "Every panel is a failure by selection: the first in seed order of each kind."
        chapters.append(("Version 3: its first failures among human-like robots", text, lost))
    film(args.out / "among_people.mp4", runs, chapters, named=False)
    chapters = []
    for c in ("human_defended", "human_parked", "duel_strong"):
        picks = [(c, who, i) for who in ("v2", "v3") for i in range(3, 6)]
        chapters.append((f"The same three episodes: {TITLES[c].lower()}", note, picks))
    film(args.out / "v2_and_v3.mp4", runs, chapters, named=True)


if __name__ == "__main__":
    main()
