"""Three figures about how people drive, from the development events.

uv run python -m pwrdrive.learned_driving.human_data.figures
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .clean import PROCESSED, load_tracks
from .segments import label_event, match_of, read
from .split import load
from .stats import LEVELS, transit_rows

OUT = PROCESSED / "development" / "figures"
SEASONS = ("2022", "2023", "2024")
INK, MUTED, RULE, GREY = "#1b2330", "#5c6675", "#c9ced6", "#a7aebb"
OPPONENT, TEAMMATE = "#d1495b", "#2a78d6"
SHADES = {"low": "#9cc3f0", "middle": "#4a90de", "high": "#1b4f94"}


def style(ax, grid="y") -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(RULE)
    ax.tick_params(colors=MUTED, labelsize=10, length=0)
    ax.grid(axis=grid, color="#eceef1", lw=0.8)
    ax.set_axisbelow(True)


def title(ax, text: str, sub: str) -> None:
    ax.set_title(text, loc="left", fontsize=13, color=INK, pad=26, fontweight="bold")
    ax.text(0, 1.025, sub, transform=ax.transAxes, fontsize=10, color=MUTED)


def driving(summary: dict) -> None:
    panels = (
        ("speed_p95", "Top speed", "metres per second, reached 5% of the driving time"),
        ("accel_p95", "Hard acceleration", "metres per second, gained each second"),
        ("cycle", "One round trip", "seconds: fetch a game piece, score it, come back"),
        ("stop_median", "A typical stop", "seconds standing at one place"),
    )
    fig, axes = plt.subplots(1, 4, figsize=(16, 6), layout="constrained")
    for ax, (key, name, sub) in zip(axes, panels, strict=True):
        for s, season in enumerate(SEASONS):
            for k, level in enumerate(LEVELS):
                d = summary[season][level][key]
                x = s + (k - 1) * 0.24
                ax.plot([x, x], [d["p10"], d["p90"]], color=SHADES[level], lw=6, alpha=0.35,
                        solid_capstyle="round")  # fmt: skip
                ax.plot(x, d["p50"], "o", color=SHADES[level], ms=10, mec="white", mew=1.5)
                ax.annotate(f"{d['p50']:.1f}", (x, d["p50"]), xytext=(0, 9), fontsize=9,
                            textcoords="offset points", ha="center", color=INK)  # fmt: skip
        ax.set_xticks(range(3), SEASONS)
        ax.set_ylim(0)
        ax.set_xlim(-0.55, 2.55)
        style(ax)
        title(ax, name, sub)
    marks = [
        plt.Line2D([], [], marker="o", ls="", ms=10, color=SHADES[level], label=text)
        for level, text in zip(
            LEVELS, ("weakest third of teams", "middle third", "strongest third"), strict=True
        )
    ]
    fig.legend(handles=marks, loc="outside upper right", ncols=3, frameon=False, fontsize=11)
    fig.suptitle("Better teams drive faster and finish round trips sooner", x=0.01, ha="left",
                 fontsize=17, color=INK)  # fmt: skip
    fig.supxlabel(
        "Dot: the middle robot. Bar: the middle 80% of robots. A team's strength is its share of "
        "its alliances' scores at that event. In 2022 a round trip is leaving the central hub and "
        "coming back to it.",
        x=0.01, ha="left", fontsize=10, color=MUTED,
    )  # fmt: skip
    fig.savefig(OUT / "1_driving.png", dpi=130)
    plt.close(fig)


def avoiding(curves: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.6), layout="constrained")
    edges = np.array(curves["gap_edges_m"])
    middle = (edges[1:] + edges[:-1]) / 2
    ax = axes[0]
    for who, colour in (("opponents", OPPONENT), ("teammates", TEAMMATE)):
        ratios = []
        for season in SEASONS:
            d = curves[season][who]
            ratios.append(np.array(d["gap_seconds"]) / np.maximum(d["gap_seconds_chance"], 1))
        ratios = np.array(ratios)
        show = (middle > 0.7) & (middle < 3.5)
        ax.fill_between(middle[show], ratios.min(0)[show], ratios.max(0)[show], color=colour,
                        alpha=0.18, lw=0)  # fmt: skip
        ax.plot(middle[show], ratios.mean(0)[show], color=colour, lw=2.5, label=who)
    ax.axhline(1, color=INK, lw=1)
    ax.axvspan(0.7, 1.1, color="#f1f2f5", zorder=0)
    ax.text(0.72, 1.86, "bumpers\ntouching", fontsize=10, color=MUTED, va="top")
    ax.annotate("opponents: in each other's way\nup to 1.6 times as often", (1.12, 1.58),
                xytext=(1.55, 1.66), fontsize=11, color=INK)  # fmt: skip
    ax.annotate("teammates: keep clear", (1.1, 0.85), xytext=(1.3, 0.62), fontsize=11, color=INK)
    ax.text(3.48, 1.03, "what chance would give", fontsize=10, color=MUTED, ha="right")
    ax.set_xlim(0.7, 3.5)
    ax.set_ylim(0, 1.9)
    ax.set_xlabel("distance between the middles of two robots, metres", color=MUTED, fontsize=11)
    style(ax)
    title(ax, "How often two robots are this close", "times as often as by chance")

    ax = axes[1]
    ahead = 2.0 - np.array(curves["approach_s"])
    for who, colour in (("opponents", OPPONENT), ("teammates", TEAMMATE)):
        each = [curves[s][who]["swerving"] for s in SEASONS]
        weight = np.array([e["approaches"] for e in each], float)
        weight /= weight.sum()
        mean = weight @ np.array([e["excess_m"] for e in each]) * 100
        width = np.array([np.subtract(*e["excess_m_ci95"][::-1]) for e in each]) / 2 * 100
        half = np.sqrt((weight**2) @ width**2)
        low, high = mean - half, mean + half
        show = ahead > 0.55
        ax.fill_between(ahead[show], low[show], high[show], color=colour, alpha=0.13, lw=0)
        ax.plot(ahead[show], mean[show], color=colour, lw=2.5, label=who)
    ax.axhline(0, color=INK, lw=1)
    ax.set_xlim(2.0, 0.6)
    ax.set_xlabel("seconds left before they would meet", color=MUTED, fontsize=11)
    ax.legend(frameon=False, fontsize=12, loc="upper left", labelcolor=INK)
    style(ax)
    title(ax, "When people start to steer around a slow robot",
          "extra room they have made beyond chance, centimetres")  # fmt: skip
    fig.suptitle("People steer around teammates early, and run into opponents on purpose",
                 x=0.01, ha="left", fontsize=17, color=INK)  # fmt: skip
    fig.supxlabel(
        "Chance is the same drives played back out of step with each other. Left: line is the mean "
        "of three seasons, band their range. Right: all seasons, band is the 95% interval.\n"
        "Positions are smoothed over 0.7 s, so times are good to about half a second.",
        x=0.01, ha="left", fontsize=10, color=MUTED,
    )  # fmt: skip
    fig.savefig(OUT / "2_avoiding.png", dpi=130)
    plt.close(fig)


def beside(event: str) -> np.ndarray:
    """Where the defender is as seen from its target, with the target's next stop straight up."""
    tracks = load_tracks(event)
    out = []
    matches: dict = {}
    for row in label_event(event, "development")["defend"]:
        if row["endgame"]:
            continue
        i = row["match"]
        m = matches.setdefault(i, match_of(tracks, i))
        goal = m.next_stop(row["other"], row["end"])
        if goal is None:
            continue
        span = slice(row["start"], row["end"])
        me, him = m.pos[row["other"], span], m.pos[row["robot"], span]
        to_goal = goal - me
        far = np.hypot(*to_goal.T)
        unit = to_goal[far > 1] / far[far > 1, None]
        apart = (him - me)[far > 1]
        out.append(np.c_[unit[:, 1] * apart[:, 0] - unit[:, 0] * apart[:, 1],
                         (unit * apart).sum(1)])  # fmt: skip
    return np.concatenate(out) if out else np.zeros((0, 2))


def defending(events: list[str]) -> None:
    with ProcessPoolExecutor(3) as pool:
        where = np.concatenate(list(pool.map(beside, events)))
    where = where[np.isfinite(where).all(1)]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.6), layout="constrained")
    ax = axes[0]
    edges = np.linspace(-2.2, 2.2, 34)
    count, _, _ = np.histogram2d(*where.T, bins=(edges, edges))
    ax.imshow(count.T, origin="lower", extent=(-2.2, 2.2, -2.2, 2.2), cmap="Reds",
              interpolation="bilinear")  # fmt: skip
    ax.add_patch(plt.Rectangle((-0.42, -0.42), 0.84, 0.84, fc=TEAMMATE, ec="white", lw=2))
    ax.text(0, 0, "target", ha="center", va="center", fontsize=10, color="white")
    ax.annotate("", (0, 2.1), (0, 1.55), arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 2})
    ax.text(0.1, 1.95, "where it goes next", fontsize=10, color=INK, va="center")
    ahead = float((np.degrees(np.arctan2(np.abs(where[:, 0]), where[:, 1])) < 60).mean())
    ax.text(-2.1, -2.08, f"in the front third {ahead:.0%} of the time", fontsize=11, color=INK)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_color(RULE)
    title(ax, "Defenders tend to get in front", "darker red: the defender is there more often")

    ax = axes[1]
    table = read("defend")
    for s, season in enumerate(SEASONS):
        pick = np.array([e.startswith(season) for e in table["event"]]) & ~table["endgame"]
        d = np.percentile(table["duration_s"][pick], (10, 25, 50, 75, 90))
        ax.plot([d[0], d[4]], [s, s], color=OPPONENT, lw=6, alpha=0.3, solid_capstyle="round")
        ax.plot([d[1], d[3]], [s, s], color=OPPONENT, lw=12, alpha=0.55, solid_capstyle="butt")
        ax.plot(d[2], s, "o", color=OPPONENT, ms=12, mec="white", mew=2)
        ax.annotate(f"{d[2]:.1f} s", (d[2], s), xytext=(0, 14), textcoords="offset points",
                    ha="center", fontsize=11, color=INK)  # fmt: skip
        ax.text(0.2, s + 0.3, f"{season}  ({pick.sum()} times)", fontsize=11, color=INK)
    ax.set_ylim(2.6, -0.5)
    ax.set_xlim(0)
    ax.set_yticks([])
    ax.set_xlabel("seconds", color=MUTED, fontsize=11)
    style(ax, "x")
    title(ax, "How long one defender sticks to a robot", "dot: middle, bars: middle 50% and 80%")

    ax = axes[2]
    rows = transit_rows("development")
    for s, season in enumerate(("2023", "2024")):
        usual, taken = (np.array([r[k] for r in rows[season]]) for k in (0, 1))
        for k, (values, colour) in enumerate(((usual, GREY), (taken, OPPONENT))):
            x = s + (k - 0.5) * 0.3
            low, mid, high = np.percentile(values, (25, 50, 75))
            ax.bar(x, mid, 0.26, color=colour)
            ax.plot([x, x], [low, high], color=INK, lw=1.5)
            ax.annotate(f"{mid:.1f} s", (x - 0.02, mid), xytext=(-4, 4), fontsize=11, color=INK,
                        textcoords="offset points", ha="right")  # fmt: skip
    ax.set_xticks((0, 1), ("2023", "2024"))
    ax.set_xlim(-0.6, 1.5)
    ax.legend(
        handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (GREY, OPPONENT)],
        labels=["same team, left alone", "with a defender on it"],
        frameon=False, fontsize=11, loc="upper right", labelcolor=INK,
    )  # fmt: skip
    ax.set_ylim(0, 16)
    style(ax)
    title(ax, "What defence costs the target", "seconds for one drive between pickup and scoring")
    fig.suptitle("Defence: get in front, stick for a few seconds, cost the target a few seconds",
                 x=0.01, ha="left", fontsize=17, color=INK)  # fmt: skip
    fig.supxlabel(
        "Only cases where the two moved as one for at least two seconds and it was clear who "
        "defended. Pushing matches in which neither robot moves are not seen.\nBy chance a "
        "defender would be in the front third 33% of the time. Right: thin lines are the middle "
        "50% of drives.",
        x=0.01, ha="left", fontsize=10, color=MUTED,
    )  # fmt: skip
    fig.savefig(OUT / "3_defending.png", dpi=130)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stats = PROCESSED / "development" / "stats"
    driving(json.loads((stats / "summary.json").read_text()))
    avoiding(json.loads((stats / "curves.json").read_text()))
    defending(load("development"))
    for path in sorted(OUT.glob("*.png")):
        print(path.resolve())


if __name__ == "__main__":
    main()
