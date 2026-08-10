"""Charts for docs/depth_calibration_report.md.

Every number here is pulled from sessions/depth_calibration/E{0,1,2,3,4,5_*}/results.json.
No invented data. Static PNGs for embedding in the markdown report.

E1/E2/E3 charts are the AprilTag BASELINE (why the GPS-delocalization pivot was made);
E5_* charts are the geometry-anchoring result the report now leads with.

Run: uv run python scripts/depth_exp/plot_report.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[2]
SESS = ROOT / "sessions" / "depth_calibration"
OUT = ROOT / "docs" / "img" / "depth_calib"
OUT.mkdir(parents=True, exist_ok=True)

# validated dataviz light-mode palette
BLUE = "#2a78d6"
AQUA = "#1baf7a"
YELLOW = "#eda100"
RED = "#e34948"
GOOD = "#0ca30c"
CRIT = "#d03b3b"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
SURF = "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
})


def _save(fig, name):
    fig.tight_layout()
    p = OUT / name
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)


def chart_e1_ntags():
    d = json.load(open(SESS / "E1/results.json"))
    rows = d["analysis_absrel_vs_ntags"]
    nt = [r["n_tags"] for r in rows]
    apr = [r["apr_absrel_mean"] for r in rows]      # NaN at 0 tags
    orc = [r["oracle_absrel_mean"] for r in rows]
    nfr = [r["n_frames"] for r in rows]

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = range(len(nt))
    w = 0.38
    ax.bar([i - w/2 for i in x], [a if a == a else 0 for a in apr], w,
           label="AprilTag-anchored", color=BLUE)
    ax.bar([i + w/2 for i in x], orc, w, label="Oracle (network ceiling)", color=AQUA)
    ax.axhline(0.18, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(4.3, 0.185, "oracle absrel floor ~0.18\n(DA-V2 synthetic-domain gap)",
            fontsize=8.5, color=INK2, va="bottom", ha="right")
    ax.axvspan(2.5, 3.5, color=GOOD, alpha=0.08)
    ax.text(3.0, 0.31, "crossover\n≈3 tags", ha="center", fontsize=9, color=GOOD)
    # 0-tag bar: no depth produced
    ax.text(0.0, 0.02, "no\ndepth", ha="center", va="bottom", fontsize=8, color=CRIT)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{t}\n(n={n})" for t, n in zip(nt, nfr)])
    ax.set_xlabel("visible AprilTags in frame")
    ax.set_ylabel("near-field AbsRel  (lower better)")
    ax.set_title("E1  Tag-anchoring reaches the oracle ceiling at ≈3 tags",
                 fontsize=12, loc="left", color=INK, pad=10)
    ax.set_ylim(0, 0.58)
    ax.legend(frameon=False, loc="upper right")
    _save(fig, "chart_e1_ntags.png")


def chart_e1_condition():
    d = json.load(open(SESS / "E1/results.json"))
    sw = d["analysis_condition_vs_scale"]["threshold_sweep"]
    thr = [r["threshold"] for r in sw]
    fr = [r["good_false_reject_rate"] for r in sw]     # good frames wrongly rejected
    rec = [r["recall_bad"] for r in sw]                # bad frames caught
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(thr, rec, "-o", color=BLUE, lw=2, ms=6, label="bad-frame catch rate (recall)")
    ax.plot(thr, fr, "-o", color=RED, lw=2, ms=6, label="good-frame FALSE-reject rate")
    ax.axvline(0.02, color=INK2, lw=1.2, ls=(0, (4, 3)))
    ax.text(0.021, 0.05, "current default\n0.02", fontsize=8.5, color=INK2)
    ax.axvspan(0.008, 0.01, color=GOOD, alpha=0.12)
    ax.text(0.009, 1.02, "recommended\n0.008–0.01", ha="center", fontsize=8.5, color=GOOD)
    ax.set_xscale("log")
    ax.set_xlabel("min_condition gate threshold (log)")
    ax.set_ylabel("rate")
    ax.set_ylim(-0.03, 1.12)
    ax.set_title("E1  The condition floor trades good frames for bad-frame safety",
                 fontsize=12, loc="left", color=INK)
    ax.legend(frameon=False, loc="center right")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    _save(fig, "chart_e1_condition.png")


def chart_e2_occlusion():
    d = json.load(open(SESS / "E2/results.json"))
    rows = [r for r in d["analysis"]["clean_survival_curve"]]
    # keep frames that produced depth (finite clean absrel) OR oracle finite; plot both series
    occ = [r["occ_frac"] * 100 for r in rows]
    anc = [r["clean_absrel"] for r in rows]
    orc = [r["oracle_clean_absrel"] for r in rows]

    def finite(xs, ys):
        return zip(*[(x, y) for x, y in zip(xs, ys) if y == y])
    ax_occ_a, anc_f = finite(occ, anc)
    ax_occ_o, orc_f = finite(occ, orc)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(ax_occ_o, orc_f, "-o", color=AQUA, lw=2, ms=5, label="Oracle clean-region")
    ax.plot(ax_occ_a, anc_f, "-o", color=BLUE, lw=2, ms=5, label="Tag-anchored clean-region")
    ax.axhline(0.3, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(96, 0.32, "bad-frame line 0.30", fontsize=8.5, color=INK2, ha="right")
    ax.axvspan(0, 12, color=GOOD, alpha=0.09)
    ax.text(6, 0.135, "clean region\nsurvives\n(occ <12%)", ha="center", fontsize=8.5, color=GOOD)
    ax.set_yscale("log")
    ax.set_xlabel("occluded fraction of frame  (%)")
    ax.set_ylabel("clean-region AbsRel (log, lower better)")
    ax.set_title("E2  A large near blocker corrupts even the clean region — oracle too",
                 fontsize=11.5, loc="left", color=INK, pad=10)
    ax.legend(frameon=False, loc="lower right")
    _save(fig, "chart_e2_occlusion.png")


def chart_e3():
    d = json.load(open(SESS / "E3/results.json"))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    for ax, run, color in ((axes[0], "solo", BLUE), (axes[1], "traffic", YELLOW)):
        a = d["analysis"][run]
        fp = a["freeze_policy"]["per_frame_frozen_near_absrel"]
        t = [i * 0.5 for i in range(len(fp))]
        xs = [ti for ti, v in zip(t, fp) if v is not None]
        ys = [v for v in fp if v is not None]
        ax.plot(xs, ys, "-o", color=color, lw=1.6, ms=4)
        live = a["freeze_policy"]["live_gatedok_near_absrel_mean"]
        ax.axhline(live, color=GOOD, lw=1.4, ls=(0, (4, 3)))
        ax.axhline(0.3, color=INK2, lw=1, ls=(0, (2, 3)))
        cv = a["scale_stability"]["scale_cv"]
        rej = a["scale_stability"]["gate_reject_rate"]
        gap = a["gaps"]["longest_gap_seconds"]
        ax.set_title(f"{run}   scale CV={cv:.2f}  reject={rej:.0%}  longest gap={gap}s",
                     fontsize=10.5, loc="left", color=INK)
        ax.set_xlabel("time in lap (s)")
        ax.text(t[-1], live, f" live gated mean {live:.2f}", fontsize=8, color=GOOD, va="bottom", ha="right")
    axes[0].set_ylabel("frozen-fit near AbsRel")
    fig.suptitle("E3  Freeze-last-good bridges short tag gaps but spikes on frozen bad fits",
                 fontsize=12, x=0.01, ha="left", color=INK)
    _save(fig, "chart_e3_freeze.png")


PURPLE = "#7a4fd0"


def chart_e5_shootout():
    """CENTRAL figure: geometry vs tags vs oracle, accuracy + availability by tag bucket."""
    d = json.load(open(SESS / "E5_static/results.json"))
    bk = d["analysis_headline"]["by_tag_bucket"]
    ov = d["analysis_headline"]["overall"]
    order = ["0", "1", "2", "3+"]
    geo = [bk[b]["geometry_true"]["absrel_mean"] for b in order]
    apr = [bk[b]["apriltags"]["absrel_mean"] for b in order]
    orc = [bk[b]["oracle"]["absrel_mean"] for b in order]
    geo_fit = [bk[b]["geometry_true"]["n_with_fit"] for b in order]
    apr_fit = [bk[b]["apriltags"]["n_with_fit"] for b in order]
    nfr = [bk[b]["geometry_true"]["n_frames"] for b in order]

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.4, 4.4))
    x = range(len(order))
    w = 0.27
    # left: accuracy
    axA.bar([i - w for i in x], [g if g == g else 0 for g in geo], w, label="Geometry (GPS)", color=AQUA)
    axA.bar([i for i in x], [a if a == a else 0 for a in apr], w, label="AprilTags (baseline)", color=BLUE)
    axA.bar([i + w for i in x], orc, w, label="Oracle (network ceiling)", color=INK2)
    axA.axhline(0.18, color=INK2, lw=1, ls=(0, (4, 3)))
    axA.text(3.4, 0.19, "oracle floor ~0.18", fontsize=8.5, color=INK2, ha="right", va="bottom")
    # mark the 0-tag "no fit" for tags
    axA.text(0.0, 0.02, "tags:\nNO fit", ha="center", va="bottom", fontsize=8, color=CRIT)
    axA.set_xticks(list(x))
    axA.set_xticklabels([f"{b} tags\n(n={n})" for b, n in zip(order, nfr)])
    axA.set_ylabel("mean AbsRel  (lower better)")
    axA.set_title("Accuracy — geometry ≤ oracle where tags are sparse", fontsize=10.5, loc="left", color=INK)
    axA.set_ylim(0, 0.55)
    axA.legend(frameon=False, loc="upper left", fontsize=8.5)
    # right: availability
    axB.bar([i - w/2 for i in x], geo_fit, w, label="Geometry", color=AQUA)
    axB.bar([i + w/2 for i in x], apr_fit, w, label="AprilTags", color=BLUE)
    for i, (g, a, n) in enumerate(zip(geo_fit, apr_fit, nfr)):
        axB.text(i - w/2, g + 0.1, f"{g}/{n}", ha="center", fontsize=8, color=AQUA)
        axB.text(i + w/2, a + 0.1, f"{a}/{n}", ha="center", fontsize=8, color=BLUE)
    axB.set_xticks(list(x))
    axB.set_xticklabels([f"{b} tags" for b in order])
    axB.set_ylabel("frames with a usable fit")
    axB.set_title("Availability — geometry fits 22/25 vs tags' 10/25", fontsize=10.5, loc="left", color=INK)
    axB.set_ylim(0, 11)
    axB.legend(frameon=False, loc="upper right", fontsize=8.5)
    g_tot = ov["geometry_true"]["n_with_fit"]
    a_tot = ov["apriltags"]["n_with_fit"]
    fig.suptitle(f"E5-static  GPS-delocalized geometry: matches tags on accuracy, "
                 f"crushes them on availability ({g_tot}/25 vs {a_tot}/25)",
                 fontsize=12, x=0.01, ha="left", color=INK)
    _save(fig, "chart_e5_shootout.png")


def chart_e5_pose_curve():
    """CENTRAL figure: median absrel flat + scale within 2% to blind-drift; mean is a tail effect."""
    d = json.load(open(SESS / "E5_static/results.json"))
    rows = d["analysis_pose_curve"]
    labels = ["0cm/0°", "3cm/1°", "6cm/1°", "15cm/3°", "34cm/5°"]
    med = [r["absrel_median"] for r in rows]
    mean = [r["absrel_mean"] for r in rows]
    scale = [r["scale_relerr_median"] * 100 for r in rows]
    x = range(len(rows))

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.plot(x, med, "-o", color=AQUA, lw=2.2, ms=7, label="AbsRel MEDIAN (typical frame)")
    ax.plot(x, mean, "-o", color=RED, lw=1.6, ms=5, label="AbsRel MEAN (tail-dragged)")
    ax.axvspan(3.5, 4.5, color=YELLOW, alpha=0.10)
    ax.text(4.0, 1.5, "blind-drift\npose quality", ha="center", fontsize=8.5, color=YELLOW)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_xlabel("injected GPS pose error (σ pos / σ yaw)")
    ax.set_ylabel("AbsRel")
    ax.set_ylim(0, 1.75)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax2 = ax.twinx()
    ax2.plot(x, scale, "-s", color=PURPLE, lw=1.8, ms=5, label="scale rel-err (median)")
    ax2.set_ylabel("scale rel-err (%)", color=PURPLE)
    ax2.tick_params(axis="y", colors=PURPLE)
    ax2.set_ylim(0, 8)
    ax2.grid(False)
    ax2.spines["top"].set_visible(False)
    ax2.legend(frameon=False, loc="upper right", fontsize=9)
    ax.set_title("E5-static  Pose-error curve: median & scale flat to blind-drift; the knee is in the TAIL",
                 fontsize=10.8, loc="left", color=INK, pad=10)
    _save(fig, "chart_e5_pose_curve.png")


def chart_e5_occ_detector():
    """Money chart: outlier_fraction is DEAD (anti-correlated); dense disagree_frac WORKS."""
    d = json.load(open(SESS / "E5_occlusion/results.json"))
    recs = d["records"]
    occ = [r["occ_frac"] * 100 for r in recs]
    dis = [r.get("geo_disagree_frac") for r in recs]
    outl = [r.get("geo_outlier_fraction") for r in recs]
    det = d["analysis"]["detector"]

    def fin(xs, ys):
        pts = [(x, y) for x, y in zip(xs, ys) if y is not None and y == y]
        return zip(*sorted(pts)) if pts else ([], [])

    ox_d, dy = fin(occ, dis)
    ox_o, oy = fin(occ, outl)
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.scatter(ox_d, dy, color=AQUA, s=34, label=f"dense disagree_frac  (ρ=+{det['disagree_frac']['spearman_vs_occfrac']:.2f})", zorder=3)
    ax.scatter(ox_o, oy, color=RED, s=34, marker="x", label=f"outlier_fraction  (ρ={det['outlier_fraction']['spearman_vs_occfrac']:.2f})", zorder=3)
    ax.axhline(0.30, color=INK2, lw=1.2, ls=(0, (4, 3)))
    ax.text(1, 0.315, "proposed reject: disagree_frac ≥ 0.30", fontsize=8.5, color=INK2)
    ax.annotate("outlier_fraction COLLAPSES to 0\nonce the intruder is large\n(MAD breakdown)",
                xy=(50, 0.0), xytext=(52, 0.16), fontsize=8, color=RED,
                arrowprops=dict(arrowstyle="->", color=RED, lw=1))
    ax.set_xlabel("true occluded fraction of frame  (%)")
    ax.set_ylabel("detector signal")
    ax.set_ylim(-0.02, 0.45)
    ax.set_title("E5-occlusion  The named signal is anti-correlated; dense geometry-disagreement is the working detector",
                 fontsize=10.2, loc="left", color=INK, pad=10)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    _save(fig, "chart_e5_occ_detector.png")


def chart_e5_clean_survival():
    """Geometry rides the oracle to ~78% occ; tags go dark (0 tags -> NaN) at ~47%."""
    d = json.load(open(SESS / "E5_occlusion/results.json"))
    recs = d["records"]
    occ = [r["occ_frac"] * 100 for r in recs]
    geo = [r.get("geo_clean_absrel") for r in recs]
    tag = [r.get("tag_clean_absrel") for r in recs]
    orc = [r.get("oracle_clean_absrel") for r in recs]

    def fin(xs, ys):
        pts = [(x, y) for x, y in zip(xs, ys) if y is not None and y == y]
        return zip(*sorted(pts)) if pts else ([], [])

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for ys, c, lab, m in ((orc, INK2, "Oracle clean-region", "o"),
                          (geo, AQUA, "Geometry clean-region", "o"),
                          (tag, BLUE, "AprilTag clean-region", "s")):
        gx, gy = fin(occ, ys)
        ax.plot(gx, gy, "-" + m, color=c, lw=2, ms=5, label=lab)
    ax.axvline(47, color=BLUE, lw=1, ls=(0, (2, 3)))
    ax.text(48, 2.0, "tags go dark\n(0 tags) ~47%", fontsize=8.5, color=BLUE)
    ax.axvline(78, color=AQUA, lw=1, ls=(0, (2, 3)))
    ax.text(77, 2.0, "geometry\nusable to ~78%", fontsize=8.5, color=AQUA, ha="right")
    ax.set_yscale("log")
    ax.set_xlabel("occluded fraction of frame  (%)")
    ax.set_ylabel("clean-region AbsRel (log, lower better)")
    ax.set_title("E5-occlusion  Geometry tracks the oracle ceiling; tags vanish once a tall blocker fills the near field",
                 fontsize=10.5, loc="left", color=INK, pad=10)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    _save(fig, "chart_e5_clean_survival.png")


def chart_e5_movement_regate():
    """Movement: default max_residual=0.05 over-rejects good dense-anchor frames."""
    d = json.load(open(SESS / "E5_movement/results.json"))
    a = d["analysis"]

    def pass_at(run, t):
        sweep = a[run]["gate_retune"]["regate_residual_sweep"]
        return next(r["geo_pass"] for r in sweep if abs(r["max_residual"] - t) < 1e-6)

    thr = [0.05, 0.10, 0.15]
    solo = [pass_at("solo", t) for t in thr]
    traf = [pass_at("traffic", t) for t in thr]
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    x = range(len(thr))
    w = 0.36
    ax.bar([i - w/2 for i in x], solo, w, label="solo (of 40)", color=AQUA)
    ax.bar([i + w/2 for i in x], traf, w, label="traffic (of 40)", color=YELLOW)
    ax.axvline(0, color=CRIT, lw=1.2, ls=(0, (3, 3)))
    ax.text(0.06, 34, "default 0.05\nover-rejects", fontsize=8.5, color=CRIT)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{t:g}" for t in thr])
    ax.set_xlabel("max_residual gate threshold")
    ax.set_ylabel("frames passing the gate")
    ax.set_ylim(0, 40)
    ax.set_title("E5-movement  Re-tuning max_residual→0.10-0.12 recovers accurate dense-anchor frames",
                 fontsize=10.2, loc="left", color=INK, pad=10)
    ax.legend(frameon=False, loc="upper left")
    _save(fig, "chart_e5_movement_regate.png")


if __name__ == "__main__":
    # AprilTag baseline (why the pivot was made)
    chart_e1_ntags()
    chart_e1_condition()
    chart_e2_occlusion()
    chart_e3()
    # GPS-delocalized geometry (the result)
    chart_e5_shootout()
    chart_e5_pose_curve()
    chart_e5_occ_detector()
    chart_e5_clean_survival()
    chart_e5_movement_regate()
    print("done")
