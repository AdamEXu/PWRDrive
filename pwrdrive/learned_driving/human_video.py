"""A real match beside a simulated one, drawn the same way. Needs ffmpeg.

    uv run python -m pwrdrive.learned_driving.human_video

Both stretches are picked by the rule of `human_data.match_video`, the one with the most defending
and going around, among the development matches and among as many simulated ones as `--matches`.
Labels are put on both by the same rule (`human_data.segments`).
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .human_data import match_video
from .human_data.clean import DT, load_tracks
from .human_data.match_video import AROUND, BLUE, GAMES, RED, TRAIL_S, choose
from .human_data.segments import ENDGAME, Match, label, match_of
from .human_sim import OUT, play, write
from .video import BG, FLOOR, INK, MUTED, PANEL, SOLID, SS, font

W, H, FPS = 1760, 640, 25
MARGIN, GAP, TOP = 30, 30, 118
SECONDS = 12.0


def pick_simulated(tracks) -> tuple[int, int, list[dict]]:
    """(match, first sample, labels) of the busiest stretch, scored like `match_video.choose`."""
    best, top = None, -1.0
    n = int(match_video.SECONDS / DT)
    for i in range(len(tracks.pos)):
        m = match_of(tracks, i)
        found = label(m)
        rows = [r | {"label": name} for name in ("defend", "around_robot") for r in found[name]]
        rows = [r for r in rows if r["end"] <= m.last - ENDGAME]
        for first in {max(int(r["start"]) - 20, 0) for r in rows}:
            shown = [r for r in rows if r["start"] < first + n and r["end"] > first]
            time = {"defend": 0, "around_robot": 0}
            for r in shown:
                time[r["label"]] += min(r["end"], first + n) - max(r["start"], first)
            value = min(time["defend"], 150) + 4 * min(time["around_robot"], 60)
            if value > top:
                best, top = (i, first, shown), value
    return best


class Side:
    """One half of the picture."""

    def __init__(self, left: int, title: str, m: Match, names, first: int, labels: list[dict]):
        self.title, self.m, self.names, self.labels = title, m, names, labels
        length, width = m.rules.size
        across = (W - 2 * MARGIN - GAP) / 2
        self.scale = across / length
        self.ox, self.oy = left, TOP + self.scale * width
        # The busiest part of the longer stretch that the rule looked at.
        n, span = int(SECONDS / DT), int(match_video.SECONDS / DT)
        busy = np.zeros(first + span + 1)
        for w in labels:
            busy[w["start"] : w["end"]] += 1
        total = np.convolve(busy[first:], np.ones(n), "valid")
        self.first = first + int(total.argmax())

    def px(self, points):
        return [((self.ox + x * self.scale) * SS, (self.oy - y * self.scale) * SS)
                for x, y in points]  # fmt: skip

    def at(self, r: int, t: float) -> np.ndarray:
        k = int(t)
        a, b = self.m.pos[r, k], self.m.pos[r, min(k + 1, self.m.pos.shape[1] - 1)]
        return a + (b - a) * (t - k)

    def draw(self, d: ImageDraw.ImageDraw, seconds: float) -> None:
        t = self.first + seconds / DT
        a = self.m.rules.field.arrays
        d.text((self.ox * SS, (TOP - 34) * SS), self.title, font=font(21), fill=INK)
        outline = self.px(a.edges[: len(a.bound), :2])
        d.polygon(outline, fill=PANEL)
        d.line([*outline, outline[0]], fill=SOLID, width=3 * SS)
        for v, n, name in zip(a.poly_v, a.poly_n, self.m.rules.field.obstacle_names, strict=True):
            fill = FLOOR if name in self.m.rules.crossable else SOLID
            d.polygon(self.px(v[:n]), fill=fill, outline=SOLID)
        for r in range(6):
            colour = RED if r < 3 else BLUE
            trail = [self.at(r, u) for u in np.linspace(max(t - TRAIL_S / DT, 0), t, 26)]
            for k, ends in enumerate(zip(trail, trail[1:], strict=False)):
                if np.isfinite(ends).all():
                    share = 0.1 + 0.6 * k / 25
                    fade = tuple(
                        int(255 + (int(colour[c : c + 2], 16) - 255) * share) for c in (1, 3, 5)
                    )
                    d.line(self.px(ends), fill=fade, width=int((2 + 4 * k / 25) * SS))
        active = [w for w in self.labels if w["start"] <= t < w["end"]]
        for w in active:
            ends = np.array([self.at(w[k], t) for k in ("robot", "other")])
            if np.isfinite(ends).all():
                d.line(self.px(ends), fill=INK if w["label"] == "defend" else AROUND, width=3 * SS)
        half = 0.40 * self.scale * SS
        for r in range(6):
            here = self.at(r, t)
            if np.isfinite(here).all():
                x, y = self.px([here])[0]
                d.ellipse((x - half, y - half, x + half, y + half), fill=RED if r < 3 else BLUE,
                          outline="#ffffff", width=2 * SS)  # fmt: skip
                d.text((x, y), self.names[r], font=font(11), fill="#ffffff", anchor="mm")
        used = set()
        for w in sorted(active, key=lambda w: w["label"] != "defend"):
            here = self.at(w["robot"], t)
            if w["robot"] in used or not np.isfinite(here).all():
                continue
            used.add(w["robot"])
            text, colour = (
                ("DEFENDING", INK) if w["label"] == "defend" else ("GOING AROUND", AROUND)
            )
            (x, y), f = self.px([here])[0], font(14)
            wide = d.textlength(text, font=f) / 2 + 7 * SS
            low = (self.ox * SS + wide, (self.ox + self.scale * a.length) * SS - wide)
            # On the side away from the other robot, so that it hides neither.
            over = here[1] >= self.at(w["other"], t)[1]
            over = over and here[1] < a.width - 1.2 or here[1] < 1.2
            x, y = min(max(x, low[0]), low[1]), y - (34 if over else -34) * SS
            d.rounded_rectangle((x - wide, y - 11 * SS, x + wide, y + 11 * SS), 5 * SS, fill=colour)
            d.text((x, y), text, font=f, fill="#ffffff", anchor="mm")


def frame(season: str, sides: list[Side], seconds: float) -> Image.Image:
    image = Image.new("RGB", (W * SS, H * SS), BG)
    d = ImageDraw.Draw(image)
    text = f"{season} {GAMES[season]}: people and simulated robots"
    d.text((MARGIN * SS, 20 * SS), text, font=font(28), fill=INK)
    for x, colour, word in ((W - 330, RED, "red alliance"), (W - 170, BLUE, "blue alliance")):
        d.ellipse((x * SS, 28 * SS, (x + 16) * SS, 44 * SS), fill=colour)
        d.text(((x + 24) * SS, 36 * SS), word, font=font(17), fill=INK, anchor="lm")
    for side in sides:
        side.draw(d, seconds)
    notes = (
        ("Dots are robots seen from above. Tails show the last 2.5 seconds. Grey shapes are field "
         "structures; some real robots can drive over the light ones, simulated ones go around.",
         INK),
        ("Real speed. Both are the busiest stretch found by the same rule. Labels were put on by "
         "a computer rule and are sometimes wrong.", MUTED),
    )  # fmt: skip
    for k, (note, colour) in enumerate(notes):
        d.text((MARGIN * SS, (H - 56 + 24 * k) * SS), note, font=font(16), fill=colour)
    return image.resize((W, H), Image.LANCZOS)


def scenes(matches: int, seed: int) -> list[tuple[str, list[Side]]]:
    out = []
    for season in GAMES:
        event, i, first, labels = choose(season)
        tracks = load_tracks(event)
        names = [str(t)[3:] for t in tracks.teams[i]]
        key = str(tracks.keys[i])
        real = Side(MARGIN, f"REAL: match {key}", match_of(tracks, i), names, first, labels)
        with tempfile.TemporaryDirectory() as folder:
            write(season, play(season, matches, seed), seed, Path(folder) / "film")
            tracks = load_tracks(f"{season}sim", "film", Path(folder))
        i, first, labels = pick_simulated(tracks)
        left = int(MARGIN + (W - 2 * MARGIN - GAP) / 2 + GAP)
        title = f"SIMULATED: match {i + 1} of {matches}, seed {seed}"
        names = ["R1", "R2", "R3", "B1", "B2", "B3"]
        out.append((season, [real, Side(left, title, match_of(tracks, i), names, first, labels)]))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--matches", type=int, default=60)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--out", type=Path, default=OUT / "figures")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "real_and_simulated.mp4"
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
               f"{W}x{H}", "-r", str(FPS), "-i", "-", "-threads", "2", "-c:v", "libx264", "-crf",
               "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]  # fmt: skip
    with subprocess.Popen(command, stdin=subprocess.PIPE) as pipe:
        for season, sides in scenes(args.matches, args.seed):
            for k in range(int(SECONDS * FPS)):
                image = frame(season, sides, k / FPS)
                if k % (4 * FPS) == 2 * FPS:
                    image.save(args.out / f"film_{season}_{k // FPS:02d}.png")
                pipe.stdin.write(image.tobytes())
        pipe.stdin.close()
    if pipe.returncode:
        raise SystemExit("ffmpeg failed")
    print(path.resolve())


if __name__ == "__main__":
    main()
