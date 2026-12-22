"""A short film of real matches from above, with defending and swerving marked. Needs ffmpeg.

    uv run python -m pwrdrive.learned_driving.human_data.match_video

One stretch per season, chosen by rule: of the development matches with all six robots tracked
nearly all the time, the stretch with the most labelled defence and going around.
"""

from __future__ import annotations

import argparse
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from ..video import BG, FLOOR, INK, MUTED, PANEL, SOLID, SS, font
from .clean import DT, PROCESSED, load_tracks
from .segments import Match, match_of, read

W, H, FPS = 1280, 800, 25
SECONDS = 20.0
TRAIL_S = 2.5
RED, BLUE, AROUND = "#d1495b", "#2a78d6", "#12915a"
GAMES = {"2022": "Rapid React", "2023": "Charged Up", "2024": "Crescendo"}
FIELD = (40, 96, W - 40, H - 88)


def choose(season: str) -> tuple[str, int, int, list[dict]]:
    """(event, match, first sample, labels shown) of the busiest stretch."""
    labels = []
    for name in ("defend", "around_robot"):
        table = read(name)
        pick = np.flatnonzero([e.startswith(season) for e in table["event"]] & ~table["endgame"])
        labels += [{c: v[k] for c, v in table.items()} | {"label": name} for k in pick]
    by_match: dict = {}
    for row in labels:
        by_match.setdefault((row["event"], int(row["match"])), []).append(row)
    best, score = None, -1.0
    known: dict = {}
    n = int(SECONDS / DT)
    for (event, i), rows in sorted(by_match.items()):
        if event not in known:
            tracks = load_tracks(event)
            known[event] = tracks.known & tracks.usable[..., None]
        for first in sorted({max(int(r["start"]) - 20, 0) for r in rows}):
            if known[event][i, :, first : first + n].mean() < 0.97:
                continue
            shown = [r for r in rows if r["start"] < first + n and r["end"] > first]
            time = {name: sum(min(r["end"], first + n) - max(r["start"], first)
                              for r in shown if r["label"] == name)
                    for name in ("defend", "around_robot")}  # fmt: skip
            value = min(time["defend"], 150) + 4 * min(time["around_robot"], 60)
            if value > score:
                best, score = (event, i, first, shown), value
    return best


class Scene:
    def __init__(self, season: str):
        self.season = season
        self.event, i, self.first, self.labels = choose(season)
        tracks = load_tracks(self.event)
        self.m: Match = match_of(tracks, i)
        self.key = str(tracks.keys[i])
        self.teams = [str(t)[3:] for t in tracks.teams[i]]
        length, width = self.m.rules.size
        x0, y0, x1, y1 = FIELD
        self.scale = min((x1 - x0) / length, (y1 - y0) / width)
        self.ox = (x0 + x1 - self.scale * length) / 2
        self.oy = (y0 + y1 + self.scale * width) / 2

    def px(self, points):
        return [((self.ox + x * self.scale) * SS, (self.oy - y * self.scale) * SS)
                for x, y in points]  # fmt: skip

    def at(self, r: int, t: float) -> np.ndarray:
        k = int(t)
        a, b = self.m.pos[r, k], self.m.pos[r, min(k + 1, self.m.pos.shape[1] - 1)]
        return a + (b - a) * (t - k)

    def place(self, w: dict) -> tuple[float, float]:
        """Where its tag sits next to the robot: the side that stays clearest of the others."""
        span = slice(w["start"], w["end"])
        others = [r for r in range(6) if r != w["robot"]]
        apart = (self.m.pos[others, span] - self.m.pos[w["robot"], span]) * self.scale
        sides = [(0, 46), (0, -46), (105, 0), (-105, 0)]
        clear = [np.nanmin(np.hypot(*np.moveaxis((apart - s) / (1.6, 1), 2, 0)), 0) for s in sides]
        return sides[int(np.argmax([np.nanmean(np.minimum(c, 90)) for c in clear]))]

    def tag(self, d, w: dict, t: float, text: str, colour: str) -> None:
        here = self.at(w["robot"], t)
        if not np.isfinite(here).all():
            return
        (x, y), f = self.px([here])[0], font(17)
        dx, dy = self.place(w)
        width = d.textlength(text, font=f) / 2 + 8 * SS
        x = min(max(x + dx * SS, width + 12 * SS), W * SS - width - 12 * SS)
        y -= dy * SS
        d.rounded_rectangle((x - width, y - 13 * SS, x + width, y + 13 * SS), 6 * SS, fill=colour)
        d.text((x, y), text, font=f, fill="#ffffff", anchor="mm")

    def frame(self, seconds: float) -> Image.Image:
        image = Image.new("RGB", (W * SS, H * SS), BG)
        d = ImageDraw.Draw(image)
        t = self.first + seconds / DT
        F = self.m.rules.field.arrays
        d.text((40 * SS, 22 * SS), f"{self.season} {GAMES[self.season]}", font=font(28), fill=INK)
        clock = t * DT - self.m.rules.teleop[0]
        d.text((40 * SS, 60 * SS), f"real match {self.key}, {clock:.0f} s into driver control",
               font=font(17), fill=MUTED)  # fmt: skip
        for x, colour, text in ((W - 330, RED, "red alliance"), (W - 170, BLUE, "blue alliance")):
            d.ellipse((x * SS, 30 * SS, (x + 16) * SS, 46 * SS), fill=colour)
            d.text(((x + 24) * SS, 38 * SS), text, font=font(17), fill=INK, anchor="lm")
        outline = self.px([(b[0], b[1]) for b in self._corners(F)])
        d.polygon(outline, fill=PANEL)
        d.line([*outline, outline[0]], fill=SOLID, width=3 * SS)
        for v, n, name in zip(F.poly_v, F.poly_n, self.m.rules.field.obstacle_names, strict=True):
            crossable = name in self.m.rules.crossable
            d.polygon(self.px(v[:n]), fill=FLOOR if crossable else SOLID, outline=SOLID)

        half = 0.40 * self.scale * SS
        for r in range(6):
            colour = RED if r < 3 else BLUE
            start = max(t - TRAIL_S / DT, 0)
            trail = [self.at(r, u) for u in np.linspace(start, t, 26)]
            for k, (a, b) in enumerate(zip(trail, trail[1:], strict=False)):
                if np.isfinite([a, b]).all():
                    fade = tuple(
                        int(255 + (int(colour[c : c + 2], 16) - 255) * (0.1 + 0.6 * k / 25))
                        for c in (1, 3, 5)
                    )
                    d.line(self.px([a, b]), fill=fade, width=int((2 + 5 * k / 25) * SS))
        active = [w for w in self.labels if w["start"] <= t < w["end"]]
        held = [{w["robot"], w["other"]} for w in active if w["label"] == "defend"]
        active = [w for w in active
                  if w["label"] == "defend" or {w["robot"], w["other"]} not in held]  # fmt: skip
        for w in active:
            ends = np.array([self.at(w[k], t) for k in ("robot", "other")])
            if np.isfinite(ends).all():
                colour = INK if w["label"] == "defend" else AROUND
                d.line(self.px(ends), fill=colour, width=3 * SS)
        for r in range(6):
            here = self.at(r, t)
            if np.isfinite(here).all():
                x, y = self.px([here])[0]
                d.ellipse((x - half, y - half, x + half, y + half), fill=RED if r < 3 else BLUE,
                          outline="#ffffff", width=3 * SS)  # fmt: skip
                d.text((x, y), self.teams[r], font=font(13), fill="#ffffff", anchor="mm")
        for w in active:
            defends = w["label"] == "defend"
            text, colour = ("DEFENDING", INK) if defends else ("GOING AROUND", AROUND)
            self.tag(d, w, t, text, colour)
        d.text((40 * SS, (H - 56) * SS),
               "Dots are robots seen from above, with team numbers. Tails show the last 2.5 "
               "seconds. Grey shapes are field structures.",
               font=font(16), fill=INK)  # fmt: skip
        d.text((40 * SS, (H - 32) * SS),
               "Real speed. Labels were put on by a computer rule and are sometimes wrong.",
               font=font(16), fill=MUTED)  # fmt: skip
        return image.resize((W, H), Image.LANCZOS)

    @staticmethod
    def _corners(F) -> np.ndarray:
        """The boundary's edges come first in `edges`, in order."""
        return F.edges[: len(F.bound), :2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stills", action="store_true", help="only write one still per season")
    args = parser.parse_args()
    out = PROCESSED / "development" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    scenes = [Scene(s) for s in GAMES]
    for scene in scenes:
        shown = [w for w in scene.labels if w["label"] == "defend"] or scene.labels
        middle = ((shown[0]["start"] + shown[0]["end"]) / 2 - scene.first) * DT
        scene.frame(float(np.clip(middle, 0, SECONDS))).save(out / f"still_{scene.season}.png")
        print(scene.key, scene.first, [(w["label"], w["start"], w["end"]) for w in scene.labels])
    if args.stills:
        return
    path = out / "real_matches.mp4"
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
               f"{W}x{H}", "-r", str(FPS), "-i", "-", "-threads", "3", "-c:v", "libx264", "-crf",
               "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]  # fmt: skip
    with subprocess.Popen(command, stdin=subprocess.PIPE) as pipe:
        for scene in scenes:
            for k in range(int(SECONDS * FPS)):
                pipe.stdin.write(scene.frame(k / FPS).tobytes())
        pipe.stdin.close()
    if pipe.returncode:
        raise SystemExit("ffmpeg failed")
    print(path.resolve())


if __name__ == "__main__":
    main()
