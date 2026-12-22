"""Films of the learned driver crashing in the dashboard simulator, with its 3 s predicted path.

    uv run python -m pwrdrive.dash_sim.crash_reel --seeds 80 --out <dir>

Each seed is a `SimWorld` as dash_sim runs it: our human-like driver for `--human` s (the grey
ghost predicted meanwhile), then FSD to its first pickup, ended by its first verdict. Every
100 ms the path is predicted as `SimWorld.predict` does it, tick by tick so that a crash inside
the rollout is seen: that is the predicted contact. Crashes are filmed in seed order, with the
first non-trench crashes swapped in for the last ones if fewer than `--other` are already in.
Writes `crashes_2026.mp4` and `crashes_2026.md`.
"""

from __future__ import annotations

import argparse
import math
import pickle
import statistics
import subprocess
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from pwrdrive.learned_driving import arena_kernel as ak
from pwrdrive.learned_driving.config import TICK
from pwrdrive.learned_driving.human_kernel import M_MAIN_X, M_MAIN_Y, M_YAW
from pwrdrive.learned_driving.video import (
    BAD,
    BG,
    EGO,
    FLOOR,
    INK,
    MUTED,
    PANEL,
    SOLID,
    SS,
    font,
    square,
)

from . import kernel
from .world import ACTIVE, DEFAULT_DRIVER, Mode, SimWorld, Verdict

W, H, FPS = 1920, 1080, 25
SLOW = 0.5
BEFORE_S, HOLD_S = 3.0, 1.5
PATH_TICKS = 5
RED, BLUE = "#eba3ad", "#a9c4ea"
PATH, GHOST, WARN, CHART = "#0b3d91", "#7d8696", "#e8590c", "#6c5ce7"
SHADE = "#fde3d3"
ALARM_STREAK = 3
DISAGREE_ALARM = 0.25


@dataclass
class Trip:
    seed: int
    verdict: int = 0
    end: float = 0.0
    hit: str = ""
    crash_xy: tuple[float, float] = (0.0, 0.0)
    ego: list = field(default_factory=list)
    others: list = field(default_factory=list)
    target: tuple[float, float, float] = (0.0, 0.0, 0.0)
    times: list = field(default_factory=list)
    paths: list = field(default_factory=list)
    contacts: list = field(default_factory=list)
    disagree: list = field(default_factory=list)
    half: float = 0.0
    takeover: float = 0.0
    modes: list = field(default_factory=list)


def predict(world: SimWorld):
    """`SimWorld.predict`, plus the first crash in the rollout: (dt, x, y, yaw) or None."""
    S, F, K = world.state.copy(), world.F, world.K
    obs = np.zeros((1, ak.ARENA_OBS_SIZE), np.float32)
    if world.mode == Mode.HUMAN:
        m = S[0]["hm"][0]
        kernel.ghost(S, F, K, float(m[M_MAIN_X]), float(m[M_MAIN_Y]), float(m[M_YAW]), obs[0])
    else:
        kernel.observe(S, F, K, obs[0])
    own = world.own.copy()
    xy = np.zeros((world.points, 2))
    xy[0] = S[0]["x"][0], S[0]["y"][0]
    contact = None
    for k in range(1, world.horizon + 1):
        if int(S[0]["tick"]) % world.dt_ticks == 0:
            kernel.begin(S, F, K, world.policy.act(obs, ACTIVE)[0], own)
        verdict = int(kernel.tick(S, F, K, *world.scratch))
        w = S[0]
        if verdict == Verdict.CRASHED and contact is None:
            contact = (k * TICK, float(w["x"][0]), float(w["y"][0]), float(w["yaw"][0]))
        if k % world.every == 0:
            xy[k // world.every] = w["x"][0], w["y"][0]
        if int(w["tick"]) % world.dt_ticks == 0:
            kernel.finish(S, F, K, obs[0])
    return xy, contact


def disagreement(old: np.ndarray, new: np.ndarray, shift_s: float, step_s: float) -> float:
    """Mean distance (m) between two consecutive paths over their shared future, each measured
    from where it puts the robot `shift_s` after the older one began."""
    t_old = np.arange(len(old)) * step_s
    t_new = shift_s + np.arange(len(new)) * step_s
    shared = t_new <= t_old[-1] + 1e-9
    ox = np.interp(t_new[shared], t_old, old[:, 0])
    oy = np.interp(t_new[shared], t_old, old[:, 1])
    a = np.stack([ox, oy], 1)
    a -= a[0]
    b = new[shared] - new[0]
    return float(np.linalg.norm(a - b, axis=1).mean())


class Structures:
    def __init__(self, world: SimWorld):
        raw = tomllib.loads(Path(world.game.field_path).read_text())
        self.names = [o["name"] for o in raw.get("obstacles", [])]
        self.F = world.F

    def nearest(self, x: float, y: float) -> str:
        F = self.F
        best, name = min(x, F.length - x, y, F.width - y), "field wall"
        for o, label in enumerate(self.names):
            v = F.poly_v[o, : F.poly_n[o]]
            gap = min(_segment(x, y, v[i], v[(i + 1) % len(v)]) for i in range(len(v)))
            if gap < best:
                best, name = gap, label
        return name


def _segment(x, y, a, b) -> float:
    p, a, b = np.array([x, y]), np.asarray(a), np.asarray(b)
    d = b - a
    t = np.clip(np.dot(p - a, d) / max(np.dot(d, d), 1e-12), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * d)))


def pretty(name: str) -> str:
    """trench_blue_high_leg_lo -> blue high trench's leg; tower_red -> red tower."""
    parts = name.split("_")
    if parts[0] == "trench":
        return f"{parts[1]} {parts[2]} trench's leg"
    if len(parts) == 2:
        return f"{parts[1]} {parts[0]}"
    return name


def is_trench(name: str) -> bool:
    return name.startswith("trench")


def play(seed: int, driver: Path, human_s: float) -> Trip:
    """`human_s` of our human driving with the grey ghost, then FSD until its first verdict."""
    world = SimWorld("2026", driver, seed=seed)
    step_s = world.every * TICK
    w = world.w
    trip = Trip(seed, takeover=round(human_s / TICK) * TICK)
    while True:
        now = world.now
        if world.mode == Mode.HUMAN and now >= trip.takeover - 1e-9:
            world.set_mode(Mode.FSD)
            trip.target = world.target
        tick = int(w["tick"])
        if tick % PATH_TICKS == 0 and now >= trip.takeover - BEFORE_S - 1e-9:
            xy, contact = predict(world)
            same = trip.modes and trip.modes[-1] == world.mode
            trip.disagree.append(
                disagreement(trip.paths[-1], xy, PATH_TICKS * TICK, step_s) if same else math.nan
            )
            trip.times.append(now)
            trip.paths.append(xy)
            trip.contacts.append(contact)
            trip.modes.append(world.mode)
        if now >= trip.takeover - BEFORE_S - 1e-9:
            trip.ego.append((now, *world.pose()[:3]))
            n = int(w["n"])
            trip.others.append(
                np.array(
                    [[w[k][j] for k in ("x", "y", "yaw", "half", "team")] for j in range(1, n)]
                )  # fmt: skip
            )
        event = world.step()
        if event is not None and world.mode == Mode.FSD:
            trip.verdict = {"crashed": Verdict.CRASHED, "arrived": Verdict.ARRIVED}.get(
                event.kind, Verdict.TIMED_OUT
            )
            trip.end = world.now
            trip.crash_xy = (event.x, event.y)
            trip.ego.append((world.now, *world.pose()[:3]))
            trip.others.append(trip.others[-1])
            break
    trip.half = float(w["half"][0])
    return trip


def fsd(trip: Trip) -> list[int]:
    return [i for i, m in enumerate(trip.modes) if m == Mode.FSD]


def ghost_warned(trip: Trip) -> bool:
    """The grey ghost showed a contact in the last second before the takeover."""
    return any(
        trip.contacts[i] is not None
        for i, m in enumerate(trip.modes)
        if m == Mode.HUMAN and trip.times[i] >= trip.takeover - 1.0
    )


def lead(trip: Trip) -> tuple[float, float | None, bool]:
    """(streak lead s, first-ever lead s or None, predicted where it hit)."""
    idx = fsd(trip)
    flags = [trip.contacts[i] is not None for i in idx]
    first = next((idx[j] for j, f in enumerate(flags) if f), None)
    j = len(flags) - 1
    if not flags[j]:
        return 0.0, None if first is None else trip.end - trip.times[first], False
    while j > 0 and flags[j - 1]:
        j -= 1
    i = idx[j]
    c = trip.contacts[i]
    near = math.hypot(c[1] - trip.crash_xy[0], c[2] - trip.crash_xy[1]) <= 0.75
    return trip.end - trip.times[i], trip.end - trip.times[first], near


def rose(trip: Trip, end: float) -> tuple[float, float, bool]:
    idx = fsd(trip)
    t = np.array([trip.times[i] for i in idx])
    d = np.array([trip.disagree[i] for i in idx])
    ok = ~np.isnan(d)
    pre = d[ok & (t >= end - BEFORE_S) & (t < end)]
    base = d[ok & (t < end - BEFORE_S)]
    base_v = float(np.median(base)) if len(base) >= 5 else float("nan")
    peak = float(pre.max()) if len(pre) else 0.0
    up = peak >= DISAGREE_ALARM and (math.isnan(base_v) or peak >= 2 * base_v)
    return peak, base_v, up


def false_alarm(trip: Trip) -> tuple[bool, bool, bool]:
    """(any contact shown, a streak of ALARM_STREAK shown, disagreement over the alarm level)."""
    flags = [trip.contacts[i] is not None for i in fsd(trip)]
    best = longest(flags)
    return any(flags), best >= ALARM_STREAK, peak_fsd(trip) >= DISAGREE_ALARM


def longest(flags: list[bool]) -> int:
    run = best = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def peak_fsd(trip: Trip) -> float:
    d = [trip.disagree[i] for i in fsd(trip)]
    return float(np.nanmax(d)) if not all(math.isnan(v) for v in d) else 0.0


def choose(trips: list[Trip], count: int, other: int) -> list[Trip]:
    crashes = [t for t in trips if t.verdict == Verdict.CRASHED]
    picked = crashes[:count]
    elsewhere = [t for t in crashes if not is_trench(t.hit)]
    missing = [t for t in elsewhere if t not in picked][: max(0, other - sum(
        not is_trench(t.hit) for t in picked))]  # fmt: skip
    for t in missing:
        trench = [p for p in picked if is_trench(p.hit)]
        picked[picked.index(trench[-1])] = t
    return sorted(picked, key=lambda t: t.seed)


class Clip:
    def __init__(self, trip: Trip, world: SimWorld):
        self.trip, self.F = trip, world.F
        self.start = max(trip.takeover - BEFORE_S, trip.end - BEFORE_S)
        self.ego = np.array(trip.ego)
        self.times = np.array(trip.times)
        self.length = (trip.end - self.start) / SLOW + HOLD_S
        F = self.F
        self.box = (24, 110, W - 24, 820)
        x0, y0, x1, y1 = self.box
        self.scale = min((x1 - x0 - 20) / F.length, (y1 - y0 - 20) / F.width)
        self.ox = (x0 + x1 - self.scale * F.length) / 2
        self.oy = (y0 + y1 + self.scale * F.width) / 2
        self.streak, self.first, self.near = lead(trip)
        self.warn_at = trip.end - self.streak if self.streak > 0 else None

    def px(self, pts):
        return [((self.ox + x * self.scale) * SS, (self.oy - y * self.scale) * SS) for x, y in pts]

    def line(self, d, pts, color, width):
        if len(pts) > 1:
            d.line(self.px(pts), fill=color, width=round(width * SS), joint="curve")

    def robot(self, d, x, y, yaw, half, color, outline=None):
        q = square(x, y, yaw, half)
        d.polygon(self.px(q), fill=color)
        if outline:
            self.line(d, [*q, q[0]], outline, 4)
        tip = (x + 0.85 * half * math.cos(yaw), y + 0.85 * half * math.sin(yaw))
        self.line(d, [(x, y), tip], "#ffffff", 3)

    def draw(self, tau: float) -> Image.Image:
        trip, F = self.trip, self.F
        t = min(self.start + tau * SLOW, trip.end)
        im = Image.new("RGB", (W * SS, H * SS), BG)
        d = ImageDraw.Draw(im)
        x0, y0, x1, y1 = (v * SS for v in self.box)
        d.rounded_rectangle((x0, y0, x1, y1), 8 * SS, fill=PANEL)
        walls = F.edges[: F.bound.shape[0]]
        d.polygon(self.px([(e[0], e[1]) for e in walls]), fill=FLOOR, outline=SOLID, width=2 * SS)
        for v, count in zip(F.poly_v, F.poly_n, strict=True):
            d.polygon(self.px(v[:count]), fill=SOLID)

        tx, ty, tyaw = trip.target
        goal = square(tx, ty, tyaw, trip.half)
        self.line(d, [*goal, goal[0]], "#12915a", 3.5)

        k = int(np.clip(np.searchsorted(self.ego[:, 0], t + 1e-9) - 1, 0, len(self.ego) - 1))
        for row in trip.others[k]:
            ox, oy, oyaw, ohalf, team = row
            self.robot(d, ox, oy, oyaw, ohalf, BLUE if int(team) == 0 else RED)
        trail = self.ego[max(0, k - 150) : k + 1, 1:3]
        self.line(d, [tuple(p) for p in trail], EGO, 3.5)

        p = int(np.clip(np.searchsorted(self.times, t + 1e-9) - 1, 0, len(self.times) - 1))
        crashed = t >= trip.end
        human = trip.modes[p] == Mode.HUMAN
        if not crashed:
            path = trip.paths[p]
            ink = GHOST if human else PATH
            self.line(d, [tuple(q) for q in path], ink, 3)
            r = 4 * SS
            for qx, qy in self.px(path[1:]):
                d.ellipse((qx - r, qy - r, qx + r, qy + r), fill=ink)
            c = trip.contacts[p]
            if c is not None:
                cq = square(c[1], c[2], c[3], trip.half)
                self.line(d, [*cq, cq[0]], WARN, 5)
                ((cx, cy),) = self.px([(c[1], c[2])])
                s = 14 * SS
                d.line((cx - s, cy - s, cx + s, cy + s), fill=WARN, width=5 * SS)
                d.line((cx - s, cy + s, cx + s, cy - s), fill=WARN, width=5 * SS)
                note = f"contact in {c[0]:.1f} s"
                box = d.textbbox((cx + 20 * SS, cy - 40 * SS), note, font=font(24))
                d.rectangle((box[0] - 6 * SS, box[1] - 4 * SS, box[2] + 6 * SS, box[3] + 4 * SS),
                            fill="#ffffff")  # fmt: skip
                d.text((cx + 20 * SS, cy - 40 * SS), note, font=font(24), fill=WARN)
        _, ex, ey, eyaw = self.ego[k]
        self.robot(d, ex, ey, eyaw, trip.half, EGO, BAD if crashed else None)

        after = trip.end - trip.takeover
        d.text((24 * SS, 18 * SS), f"Seed {trip.seed}: version 3 hits the {pretty(trip.hit)}, "
               f"{after:.1f} s after taking over", font=font(34), fill=INK)  # fmt: skip
        warn = (
            f"FSD's predicted path first showed this contact {self.streak:.1f} s before it"
            if self.streak > 0
            else "FSD's predicted path never showed this contact"
        )
        d.text((24 * SS, 64 * SS), f"Half speed, 2026 field. {warn}.", font=font(22), fill=MUTED)
        mode = "HUMAN (grey ghost)" if human and not crashed else "FSD"
        clock = f"{mode}   t = {t - trip.takeover:+.2f} s" + (
            "   CRASH" if crashed else f"   crash in {trip.end - t:.2f} s"
        )
        d.text(((W - 24) * SS, 18 * SS), clock, font=font(34), fill=BAD if crashed else INK,
               anchor="ra")  # fmt: skip
        self.chart(d, t, p)
        legend(d)
        return im.resize((W, H), Image.Resampling.LANCZOS)

    def chart(self, d, t: float, p: int):
        trip = self.trip
        x0, y0, x1, y1 = 24, 836, W - 24, 1020
        d.rounded_rectangle([v * SS for v in (x0, y0, x1, y1)], 8 * SS, fill=PANEL)
        lx, rx, ty, by = x0 + 330, x1 - 20, y0 + 22, y1 - 34
        lo, hi = self.start, self.trip.end
        shown = [i for i, s in enumerate(trip.times) if lo - 1e-9 <= s <= hi]
        values = [trip.disagree[i] for i in shown if not math.isnan(trip.disagree[i])]
        top = min(max(0.5, *values), 1.0) if values else 0.5
        X = lambda s: lx + (s - lo) / max(hi - lo, 1e-6) * (rx - lx)  # noqa: E731
        Y = lambda v: by - min(v, top) / top * (by - ty)  # noqa: E731
        if trip.takeover > lo:
            d.rectangle([v * SS for v in (lx, ty, X(trip.takeover), by)], fill="#eef0f3")
            d.text(((lx + 8) * SS, (ty + 4) * SS), "HUMAN, ghost path", font=font(16),
                   fill=MUTED)  # fmt: skip
        for i in shown:
            s = trip.times[i]
            if s <= t and trip.contacts[i] is not None:
                a, b = X(s), X(min(s + PATH_TICKS * TICK, t, hi))
                d.rectangle([v * SS for v in (a, ty, b, by)], fill=SHADE)
        level = Y(DISAGREE_ALARM)
        d.line([v * SS for v in (lx, level, rx, level)], fill="#c9ced6", width=SS)
        run = []
        for i in shown + [None]:
            v = None if i is None or trip.times[i] > t else trip.disagree[i]
            if v is None or math.isnan(v):
                if len(run) > 1:
                    d.line([(a * SS, b * SS) for a, b in run], fill=CHART, width=3 * SS)
                run = []
            else:
                run.append((X(trip.times[i]), Y(v)))
        d.line([v * SS for v in (X(t), ty, X(t), by)], fill=INK, width=2 * SS)
        d.line([v * SS for v in (lx, by, rx, by)], fill=MUTED, width=SS)
        first = math.ceil((lo - trip.takeover) * 2) / 2
        for s in np.arange(first, hi - trip.takeover + 1e-9, 0.5):
            d.text((X(s + trip.takeover) * SS, (by + 6) * SS), f"{s:+.1f} s", font=font(16),
                   fill=MUTED, anchor="ma")  # fmt: skip
        d.text(((lx - 8) * SS, ty * SS), f"{top:.2f} m", font=font(16), fill=MUTED, anchor="ra")
        d.text(((lx - 8) * SS, level * SS), f"{DISAGREE_ALARM:.2f}", font=font(16), fill=MUTED,
               anchor="rm")  # fmt: skip
        now = trip.disagree[p]
        d.text(((x0 + 18) * SS, (y0 + 18) * SS), "Path disagreement", font=font(22), fill=INK)
        d.text(((x0 + 18) * SS, (y0 + 50) * SS), "-" if math.isnan(now) else f"{now:.2f} m",
               font=font(48), fill=CHART)  # fmt: skip
        d.text(((x0 + 18) * SS, (y0 + 112) * SS), "mean gap between this path and the\nlast "
               "one, own motion removed", font=font(16), fill=MUTED)  # fmt: skip


def legend(d):
    x, y = 24, H - 46
    items = ((EGO, "our robot"), (PATH, "FSD's 3 s path, 0.2 s dots"),
             (GHOST, "ghost path before takeover"), (WARN, "predicted contact"),
             (SHADE, "contact shown"),
             (BLUE, "blue robot"), (RED, "red robot"), (SOLID, "field structure"))  # fmt: skip
    for color, text in items:
        d.rectangle([v * SS for v in (x, y, x + 22, y + 22)], fill=color)
        d.text(((x + 30) * SS, (y + 11) * SS), text, font=font(18), fill=MUTED, anchor="lm")
        x += 56 + d.textlength(text, font=font(18)) / SS


def table(trips: list[Trip], chosen: list[Trip]) -> str:
    crashes = [t for t in trips if t.verdict == Verdict.CRASHED]
    calm = [t for t in trips if t.verdict != Verdict.CRASHED]
    rows = ["| seed | crash, s after takeover | hit | lead (s) | first shown (s) | "
            "contact where it hit | peak disagreement 3 s before (m) | earlier median (m) | "
            "rose | ghost showed contact | in film |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    leads = []
    for t in crashes:
        streak, first, near = lead(t)
        peak, base, up = rose(t, t.end)
        leads.append(streak)
        rows.append(
            f"| {t.seed} | {t.end - t.takeover:.1f} | {t.hit} | {streak:.1f} | "
            f"{'-' if first is None else f'{first:.1f}'} | {'yes' if near else 'no'} | "
            f"{peak:.2f} | {'-' if math.isnan(base) else f'{base:.2f}'} | "
            f"{'yes' if up else 'no'} | {'yes' if ghost_warned(t) else ''} | "
            f"{'yes' if t in chosen else ''} |"
        )
    trench = sum(is_trench(t.hit) for t in crashes)
    ups = sum(rose(t, t.end)[2] for t in crashes)
    fa = [false_alarm(t) for t in calm]
    any_c, streak_c, dis_c = (sum(f[i] for f in fa) for i in range(3))
    n = len(calm)
    frames = sum(len(fsd(t)) for t in calm)
    shown = sum(t.contacts[i] is not None for t in calm for i in fsd(t))
    ghost_crash = sum(ghost_warned(t) for t in crashes)
    ghost_calm = sum(ghost_warned(t) for t in calm)
    capped = sum(abs(lead(t)[0] - (t.end - t.takeover)) < 1e-6 for t in crashes)
    caught = sum(lead(t)[0] > 0 for t in crashes)
    out = [
        "# Version 3 crashes on the 2026 field: how early the predicted path showed them",
        "",
        f"{len(trips)} trips (seeds {trips[0].seed}-{trips[-1].seed}): a `SimWorld` as dash_sim "
        f"runs it, our human-like driver for {trips[0].takeover:.0f} s with the grey ghost, then "
        f"FSD until its first verdict. {len(crashes)} crashed "
        f"({100 * len(crashes) / len(trips):.0f}%), {trench} of them into trench legs.",
        "",
        "Predicted contact: the 3 s rollout of `SimWorld.predict`, made every 100 ms, has a crash "
        "verdict in it. Lead time: from the first prediction of the unbroken run of contact "
        "predictions that ends at the crash, to the crash (0 = the last prediction before the "
        "crash showed none). 'First shown': from the first contact prediction of the trip. "
        "'Contact where it hit': that run's first predicted contact within 0.75 m of the crash. "
        f"Disagreement 'rose': its peak in the 3 s before the crash is at least {DISAGREE_ALARM} m "
        "and at least twice its median earlier in the trip (when there are 0.5 s of it).",
        "",
        f"**Median lead time: {statistics.median(leads):.1f} s** over {len(crashes)} crashes "
        f"(mean {statistics.mean(leads):.1f} s); {caught} of {len(crashes)} were shown before "
        f"they happened. In {capped} the lead equals the whole time since takeover: the first FSD "
        "path already showed it. Disagreement rose before "
        f"{ups} of {len(crashes)}. The grey ghost showed a contact in the last second before "
        f"takeover in {ghost_crash} of {len(crashes)} crashes and {ghost_calm} of {len(calm)} "
        "safe trips (it is bound for the human's target, not FSD's).",
        "",
        *rows,
        "",
        f"## False alarms: {n} trips that did not crash (FSD paths only)",
        "",
        f"- showed a contact at least once: {any_c} of {n} ({100 * any_c / max(n, 1):.0f}%)",
        f"- showed a contact for {ALARM_STREAK} predictions in a row (0.3 s): {streak_c} of {n} "
        f"({100 * streak_c / max(n, 1):.0f}%)",
        f"- {shown} of {frames} predictions ({100 * shown / max(frames, 1):.1f}%) showed a contact",
        f"- disagreement reached {DISAGREE_ALARM} m at some point: {dis_c} of {n} "
        f"({100 * dis_c / max(n, 1):.0f}%)",
        "",
        "| seed | ended | after takeover (s) | contacts shown | longest run | "
        "peak disagreement (m) | ghost showed contact |",
        "|---|---|---|---|---|---|---|",
    ]
    for t in calm:
        flags = [t.contacts[i] is not None for i in fsd(t)]
        out.append(f"| {t.seed} | {Verdict.NAMES[t.verdict]} | {t.end - t.takeover:.1f} | "
                   f"{sum(flags)} | {longest(flags)} | {peak_fsd(t):.2f} | "
                   f"{'yes' if ghost_warned(t) else ''} |")  # fmt: skip
    return "\n".join(out) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", type=int, default=80)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--count", type=int, default=7)
    p.add_argument("--other", type=int, default=2, help="non-trench crashes wanted in the film")
    p.add_argument("--driver", type=Path, default=DEFAULT_DRIVER)
    p.add_argument("--human", type=float, default=20.0, help="seconds of HUMAN before FSD")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, help="pickle of the trips, reused if it exists")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.cache and args.cache.exists():
        trips = pickle.loads(args.cache.read_bytes())
    else:
        world = SimWorld("2026", args.driver, seed=0)
        names = Structures(world)
        trips = []
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            trip = play(seed, args.driver, args.human)
            if trip.verdict == Verdict.CRASHED:
                trip.hit = names.nearest(*trip.crash_xy)
            trips.append(trip)
            print(f"seed {seed}: {Verdict.NAMES[trip.verdict]} {trip.end - trip.takeover:.1f} s "
                  f"after takeover {trip.hit}",
                  flush=True)  # fmt: skip
        if args.cache:
            args.cache.write_bytes(pickle.dumps(trips))
    chosen = choose(trips, args.count, args.other)
    (args.out / "crashes_2026.md").write_text(table(trips, chosen))
    world = SimWorld("2026", args.driver, seed=0)
    video = args.out / "crashes_2026.mp4"
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "23",
               "-preset", "slow", "-threads", "3", "-pix_fmt", "yuv420p", "-movflags",
               "+faststart", str(video)]  # fmt: skip
    ffmpeg = subprocess.Popen(command, stdin=subprocess.PIPE)
    for i, trip in enumerate(chosen):
        clip = Clip(trip, world)
        frames = round(clip.length * FPS)
        for k in range(frames):
            im = clip.draw(k / FPS)
            ffmpeg.stdin.write(im.tobytes())
            if k in (round(frames * 0.45), frames - 1):
                stage = "mid" if k < frames - 1 else "end"
                im.save(args.out / f"crash_{i + 1}_seed{trip.seed}_{stage}.png")
        print(f"filmed seed {trip.seed} ({trip.hit})", flush=True)
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise RuntimeError("ffmpeg failed")
    print(video)


if __name__ == "__main__":
    main()
