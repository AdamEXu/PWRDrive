"""Render held-out episodes from above: an mp4 and one still. Needs ffmpeg on the path.

    uv run python -m pwrdrive.learned_driving.compare main --episodes 2000
    uv run python -m pwrdrive.learned_driving.video

Episodes come from the saved `main` comparison by a fixed rule, in seed order: the first
episode of every scenario, then the policy's first failure in every scenario, then the first
parked, crossing and blocking episodes in which exactly one of the two controllers arrived.
"""

from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .compare import CONTROLLERS, OUT
from .config import Outcome, Scenario
from .env import DriveEnv
from .evaluate import load_controller
from .field import REPO_ROOT
from .kernel import BLOCKER, PARKED

W, H, SS = 1920, 820, 2
FPS = 25
HEADER, FOOTER, CAPTION = 92, 52, 40
COLS, ROWS = 3, 2
HOLD_S = 1.4

BG, PANEL, FLOOR, SOLID, INK, MUTED = (
    "#f4f5f7", "#ffffff", "#e9ecf0", "#8b94a3", "#1b2330", "#5c6675",
)  # fmt: skip
EGO, TARGET, MOVER, STILL, BLOCK, BAD, GOOD = (
    "#1769e0", "#12915a", "#e0861a", "#a3937f", "#a23bb8", "#d3262f", "#12915a",
)  # fmt: skip
WORDS = {
    Outcome.ARRIVED: "arrived",
    Outcome.HIT_STRUCTURE: "hit a structure",
    Outcome.HIT_ROBOT: "hit a robot",
    Outcome.HIT_BOTH: "hit a robot and a structure",
    Outcome.TIMED_OUT: "ran out of time",
}


def font(size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size * SS)
    except OSError:
        return ImageFont.load_default(size * SS)


def record(who: str, scenario: Scenario, seed: int) -> tuple[DriveEnv, np.ndarray]:
    """The episode's STATE at the start and after every decision."""
    env = DriveEnv(1, split="held_out", threads=1)
    obs = env.reset(seeds=np.array([seed], np.uint64), scenarios=scenario)
    make = CONTROLLERS[who]
    controller = load_controller(make, env.spec) if isinstance(make, str) else make(env.spec)
    frames = [env.state.copy()]
    while env.state["outcome"][0] == 0:
        obs, *_ = env.step(controller.act(obs, np.ones(1, bool)))
        frames.append(env.state.copy())
    return env, np.concatenate(frames)


def square(x, y, yaw, half):
    c, s = math.cos(yaw) * half, math.sin(yaw) * half
    return [(x + c - s, y + s + c), (x - c - s, y - s + c),
            (x - c + s, y - s - c), (x + c + s, y + s - c)]  # fmt: skip


class Panel:
    def __init__(self, box, who: str, scenario: Scenario, seed: int):
        self.who, self.scenario, self.seed = who, scenario, seed
        env, self.s = record(who, scenario, seed)
        self.F = env.field.arrays
        self.times = self.s["tick"] * 0.02
        self.end = float(self.times[-1])
        self.outcome = Outcome(int(self.s["outcome"][-1]))
        self.box = box
        x0, y0, x1, y1 = box
        self.scale = min((x1 - x0 - 16) / self.F.length, (y1 - y0 - CAPTION - 10) / self.F.width)
        self.ox = (x0 + x1 - self.scale * self.F.length) / 2
        self.oy = y0 + CAPTION + self.scale * self.F.width

    def px(self, pts):
        return [((self.ox + x * self.scale) * SS, (self.oy - y * self.scale) * SS) for x, y in pts]

    def line(self, d, pts, color, width):
        if len(pts) > 1:
            d.line(self.px(pts), fill=color, width=round(width * SS), joint="curve")

    def robot(self, d, x, y, yaw, half, color, outline=None):
        d.polygon(self.px(square(x, y, yaw, half)), fill=color)
        if outline:
            q = square(x, y, yaw, half)
            self.line(d, [*q, q[0]], outline, 3)
        tip = (x + 0.85 * half * math.cos(yaw), y + 0.85 * half * math.sin(yaw))
        self.line(d, [(x, y), tip], "#ffffff", 3)

    def draw(self, d, t: float, label: bool):
        x0, y0, x1, y1 = (v * SS for v in self.box)
        d.rounded_rectangle((x0, y0, x1, y1), 8 * SS, fill=PANEL)
        F, s = self.F, self.s
        k = min(int(np.searchsorted(self.times, t, side="right")), len(s)) - 1
        n = min(k + 1, len(s) - 1)
        span = self.times[n] - self.times[k]
        f = float(np.clip((t - self.times[k]) / span, 0, 1)) if span > 0 else 0.0
        lerp = lambda a, b: a + f * (b - a)  # noqa: E731
        turn = lambda a, b: a + f * ((b - a + math.pi) % (2 * math.pi) - math.pi)  # noqa: E731
        a, b = s[k], s[n]
        done = t >= self.end

        walls = F.edges[: F.bound.shape[0]]
        d.polygon(
            self.px([(e[0], e[1]) for e in walls]),
            fill=FLOOR,
            outline=SOLID,
            width=2 * SS,
        )
        for v, count in zip(F.poly_v, F.poly_n, strict=True):
            d.polygon(self.px(v[:count]), fill=SOLID)

        tx, ty, tyaw, half = (float(a[q]) for q in ("tx", "ty", "tyaw", "half"))
        goal = square(tx, ty, tyaw, half)
        self.line(d, [*goal, goal[0]], TARGET, 3.5)
        self.line(
            d,
            [(tx, ty), (tx + half * math.cos(tyaw), ty + half * math.sin(tyaw))],
            TARGET,
            4,
        )

        now = (lerp(a["x"], b["x"]), lerp(a["y"], b["y"]))
        back = max(k - 12, 0)
        for j in range(int(a["n"])):
            ox, oy = lerp(a["ox"][j], b["ox"][j]), lerp(a["oy"][j], b["oy"][j])
            kind = a["okind"][j]
            color = STILL if kind == PARKED else BLOCK if kind == BLOCKER else MOVER
            tail = list(zip(s["ox"][back : k + 1, j], s["oy"][back : k + 1, j], strict=True))
            self.line(d, [*tail, (ox, oy)], color, 2)
            self.robot(d, ox, oy, turn(a["oyaw"][j], b["oyaw"][j]), a["ohalf"][j], color)
        self.line(d, [*zip(s["x"][: k + 1], s["y"][: k + 1], strict=True), now], EGO, 3.5)
        failed = done and self.outcome != Outcome.ARRIVED
        self.robot(d, *now, turn(a["yaw"], b["yaw"]), half, EGO, BAD if failed else None)

        name = self.scenario.name.capitalize()
        if label:
            name += f", {'learned policy' if self.who == 'policy' else 'baseline'}"
        d.text((x0 + 14 * SS, y0 + 9 * SS), name, font=font(21), fill=INK)
        if done:
            text = f"{WORDS[self.outcome]}, {self.end:.1f} s"
            color = BAD if failed else GOOD
        else:
            text, color = f"{t:.1f} s", MUTED
        d.text((x1 - 14 * SS, y0 + 9 * SS), text, font=font(21), fill=color, anchor="ra")


def boxes():
    pad = 12
    w = (W - pad * (COLS + 1)) / COLS
    h = (H - HEADER - FOOTER - pad * (ROWS - 1)) / ROWS
    for r in range(ROWS):
        for c in range(COLS):
            x, y = pad + c * (w + pad), HEADER + r * (h + pad)
            yield (x, y, x + w, y + h)


def legend(d):
    x, y = 16, H - FOOTER + 14
    items = ((EGO, "robot under test and its path"), (TARGET, "target pose"),
             (MOVER, "moving robot"), (BLOCK, "blocker"),
             (STILL, "parked robot"), (SOLID, "fixed structure"))  # fmt: skip
    for color, text in items:
        box = [v * SS for v in (x, y, x + 22, y + 22)]
        if color == TARGET:
            d.rectangle(box, outline=color, width=4 * SS)
        else:
            d.rectangle(box, fill=color)
        d.text(((x + 32) * SS, (y + 11) * SS), text, font=font(19), fill=MUTED, anchor="lm")
        x += 62 + d.textlength(text, font=font(19)) / SS
    d.text(((W - 16) * SS, (y + 11) * SS), "White tick: front of robot. Real time.",
           font=font(19), fill=MUTED, anchor="rm")  # fmt: skip


def render(title: str, note: str, panels: list[Panel], t: float, label: bool) -> Image.Image:
    im = Image.new("RGB", (W * SS, H * SS), BG)
    d = ImageDraw.Draw(im)
    d.text((16 * SS, 14 * SS), title, font=font(32), fill=INK)
    d.text((16 * SS, 56 * SS), note, font=font(20), fill=MUTED)
    for p in panels:
        p.draw(d, t, label)
    legend(d)
    return im.resize((W, H), Image.Resampling.LANCZOS)


def chapters(main: dict[str, np.ndarray]):
    policy, baseline = main["policy"], main["baseline"]
    won_p, won_b = policy["outcome"] == 1, baseline["outcome"] == 1
    first = {s: policy["seed"][policy["scenario"] == s][0] for s in Scenario}
    lost = {s: policy["seed"][(policy["scenario"] == s) & ~won_p] for s in Scenario}
    yield (
        "Learned policy: the first held-out episode of each scenario",
        "Chosen by seed order, not by result.",
        [("policy", s, int(first[s])) for s in Scenario],
        False,
    )
    yield (
        "Learned policy: its first failure in each scenario",
        f"Failures are {100 * (1 - won_p.mean()):.0f}% of {len(policy)} held-out episodes; "
        "every panel here is one by selection.",
        [("policy", s, int(v[0])) for s, v in lost.items() if len(v)],
        False,
    )
    split = {
        s: int(policy["seed"][(policy["scenario"] == s) & (won_p != won_b)][0])
        for s in (Scenario.PARKED, Scenario.CROSSING, Scenario.BLOCKING)
    }
    yield (
        "Same episode, both controllers: learned policy above, hand-written baseline below",
        "The first held-out episode in each scenario in which exactly one of the two arrived.",
        [(who, s, seed) for who in ("policy", "baseline") for s, seed in split.items()],
        True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, default=OUT / "main.npz")
    p.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "runs/learned_driving/video/held_out.mp4",
    )
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with np.load(args.results) as f:
        results = {k: f[k] for k in f.files}
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.out)]  # fmt: skip
    ffmpeg = subprocess.Popen(command, stdin=subprocess.PIPE)
    total = 0
    for i, (title, note, picks, label) in enumerate(chapters(results)):
        panels = [Panel(b, *pick) for b, pick in zip(boxes(), picks, strict=False)]
        for q in panels:
            saved = results[q.who]
            same = saved[(saved["seed"] == q.seed) & (saved["scenario"] == q.scenario)][0]
            if (same["outcome"], same["tick"]) != (q.s["outcome"][-1], q.s["tick"][-1]):
                raise RuntimeError("the replay does not match the saved evaluation")
            print(f"{title[:24]:26s}{q.who:9s}{q.scenario.name:9s} seed {q.seed}  "
                  f"{WORDS[q.outcome]} at {q.end:.1f} s")  # fmt: skip
        length = max(q.end for q in panels) + HOLD_S
        frames = round(length * FPS)
        for k in range(frames):
            ffmpeg.stdin.write(render(title, note, panels, k / FPS, label).tobytes())
        if i == 0:
            still = args.out.with_suffix(".png")
            render(title, note, panels, length, label).save(still)
        total += frames
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise RuntimeError("ffmpeg failed")
    print(f"{args.out}  {total / FPS:.1f} s\n{still}")


if __name__ == "__main__":
    main()
