#!/usr/bin/env python
"""Figure 9 -- the cross-domain control, CIFAR-100 image KD.

    $SCD_PYTHON eval_imgkd_ensemble.py     # makes the CSV
    $SCD_PYTHON make_fig_crossdomain.py    # makes the figure

Different task (image classification), different architecture (RN32x4 -> RN8x4),
different metric (top-1 accuracy), same three arms:

    single student  <  prediction-space pool  >>  weight-space soup

If the ordering reproduces here, the mechanism -- the useful diversity lives
BETWEEN basins, so it survives averaging in prediction space and is destroyed by
averaging in weight space -- is not an artefact of `pearson_delta`.

The soup is a NEGATIVE CONTROL, not a strawman: `wortsman2022soups` requires a
shared pre-trained initialisation for weight averaging to work at all, and these
K students are independently initialised, so a collapse to chance is the
predicted outcome and is reported as such.

The script REFUSES to draw anything unless the CSV says every run reached the
full 240-epoch schedule (`complete`), so a half-trained number cannot reach the
paper by accident.  Pass --force only for a layout dry run; it stamps the figure
PRELIMINARY so the output can never be mistaken for the real one.
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from figstyle import COL, BLUE, VERM, GREY, INK, MUTED, GREY_L, GREY_XL, save

HERE = os.path.dirname(os.path.abspath(__file__))

# TWO CIFAR-100 BEDS EXIST AND THEY ARE NOT INTERCHANGEABLE.
#
#   data/imgkd_ensemble_inshim.csv  single 73.50 +- 0.34 -> pool 76.79, soup 0.97
#   data/imgkd_ensemble.csv         single 76.06 +- 0.15 -> pool 78.48, soup 1.05
#
# The second is the later run at the WKD authors' published configuration, and it
# is now the bed the main paper narrates throughout: its single student lands at
# 76.06 +- 0.15, inside the published 76.77 +- 0.26, and a collaborating site's
# independent six agree at 76.19.  The in-shim bed is kept only because the paper
# reports its own pre-registered invalidation -- its WKD-F arm landed 2.9 low, so
# nothing is quoted from it -- and a figure drawn from it would contradict the
# prose beside it.  Pass --csv data/imgkd_ensemble_inshim.csv to draw that bed.
CSV = os.path.join(HERE, "data", "imgkd_ensemble.csv")
CHANCE = 1.0                       # 100 CIFAR-100 classes


def figure9(csv=CSV, stem="fig9_crossdomain", force=False):
    if not os.path.exists(csv):
        raise SystemExit(
            f"{csv} does not exist yet.\n"
            "The six CIFAR-100 WKD-F students are still training; run\n"
            "  $SCD_PYTHON eval_imgkd_ensemble.py\n"
            "once they reach epoch 240, then re-run this script.")
    df = pd.read_csv(csv)
    complete = bool(df["complete"].iloc[0])
    if not complete and not force:
        eps = sorted(df[df.arm == "single"].epoch.tolist())
        raise SystemExit(
            f"{csv} was written from PARTIAL checkpoints (epochs {eps}, "
            "240 expected).\nRe-run eval_imgkd_ensemble.py when the runs "
            "finish. Use --force only for a layout dry run.")

    sg = df[df.arm == "single"].sort_values("seed")
    single = sg.top1.values
    K = int(df[df.arm == "prediction_pool"].n_models.iloc[0])
    pool = float(df[df.arm == "prediction_pool"].top1.iloc[0])
    soup = float(df[df.arm == "weight_soup"].top1.iloc[0])
    teach = df[df.arm == "teacher"]
    teach = float(teach.top1.iloc[0]) if len(teach) else None
    mu, sd = single.mean(), single.std(ddof=1)
    print(f"  single {mu:.2f} +- {sd:.2f} (n={len(single)}); pool {pool:.2f}; "
          f"soup {soup:.2f}" + (f"; teacher {teach:.2f}" if teach else ""))

    # A broken y-axis is unavoidable: the soup sits at chance and the other two
    # arms are 75 points above it.  Both parts are drawn to the same bar width
    # and the break is marked, so nothing is hidden.
    # Height: this figure sits in the BODY of the main paper (Sec. "Cross-Domain
    # Evidence"), where a single column is ~239 pt wide and every 72 pt of figure
    # height costs a printed line of prose.  2.10 in is the shortest height at
    # which the broken axis, the six seed points and the two-line tick labels all
    # still read at the 7 pt floor; do not raise it without re-paying for it.
    FH = 2.10
    assert FH <= 2.15, "fig9 must stay short enough to fit the 7-page body"
    fig, (axT, axB) = plt.subplots(
        2, 1, sharex=True, figsize=(COL, FH),
        gridspec_kw=dict(height_ratios=[3.05, 1.0], hspace=0.10))

    xs = np.arange(3.0)
    vals = [mu, pool, soup]
    cols = [GREY, BLUE, VERM]
    labs = ["single student\n" f"(mean $\\pm$ sd, $n$={len(single)})",
            f"prediction pool\n(mean softmax, $K$={K})",
            f"weight soup\n(mean weights, $K$={K})"]

    hi = max([mu, pool] + ([teach] if teach else []))
    lo = min(single.min(), mu)
    TOP0, TOP1 = lo - 2.6, hi + 2.4
    BOT0, BOT1 = 0.0, 6.4

    for ax, (y0, y1) in ((axT, (TOP0, TOP1)), (axB, (BOT0, BOT1))):
        for x, v, c in zip(xs, vals, cols):
            ax.bar([x], [v], width=0.56, color=c, lw=0, zorder=3)
        ax.set_ylim(y0, y1)
        ax.yaxis.grid(True, color=GREY_XL, lw=0.5)
        ax.set_axisbelow(True)

    # the six individual students, so the sd is not the only evidence
    axT.scatter(np.full(len(single), xs[0]), single, s=11, facecolor="white",
                edgecolor=INK, lw=0.7, zorder=6)
    axT.errorbar([xs[0]], [mu], yerr=[sd], fmt="none", ecolor=INK,
                 elinewidth=1.0, capsize=2.6, capthick=1.0, zorder=7)

    if teach is not None:
        axT.axhline(teach, color=INK, lw=0.9, ls=(0, (4, 2.2)), zorder=4)
        axT.text(2.42, teach + 0.22, f"teacher RN32x4  {teach:.2f}", ha="right",
                 va="bottom", fontsize=7.0, color=INK)
    axB.axhline(CHANCE, color=GREY, lw=0.8, ls=(0, (2.5, 2)), zorder=4)
    axB.text(2.60, CHANCE + 0.38, "chance", ha="right", va="bottom",
             fontsize=7.0, color=GREY)

    for i, (x, v, c) in enumerate(zip(xs, vals, cols)):
        ax = axB if v < BOT1 else axT
        # the single-model label clears its own seed points
        yv = (single.max() + 0.60) if i == 0 else v + 0.30
        ax.text(x, yv, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6,
                color=c, fontweight="bold", zorder=8)

    # the gain, annotated at the point of comparison the panel exists to show
    axT.annotate("", xy=(1.34, pool), xytext=(1.34, mu),
                 arrowprops=dict(arrowstyle="<->", color=BLUE, lw=0.9,
                                 shrinkA=0, shrinkB=0), zorder=7)
    axT.text(1.40, (pool + mu) / 2, f"$+${pool - mu:.2f} top-1\nfrom pooling\n"
             "PREDICTIONS", ha="left", va="center", fontsize=7.0, color=BLUE)
    # Why the soup collapses is a sentence, and sentences belong in the caption:
    # the panel carries only the number and the chance reference.

    # break marks
    axT.spines["bottom"].set_visible(False)
    axB.spines["top"].set_visible(False)
    axT.tick_params(bottom=False)
    kw = dict(marker=[(-1, -0.6), (1, 0.6)], ms=5, lw=0.8, color=INK,
              mec=INK, mew=0.8, clip_on=False, linestyle="none")
    axT.plot([0, 1], [0, 0], transform=axT.transAxes, **kw)
    axB.plot([0, 1], [1, 1], transform=axB.transAxes, **kw)

    axB.set_xticks(xs)
    axB.set_xticklabels(labs, fontsize=7.0)
    axB.set_xlim(-0.62, 2.62)
    axB.tick_params(axis="x", length=0)
    axB.set_yticks([0, 3, 6])
    axT.set_ylabel("CIFAR-100 test top-1 (%)")
    axT.yaxis.set_label_coords(-0.115, 0.34)

    axT.text(0.0, 1.045, "RN32x4 $\\rightarrow$ RN8x4, WKD-F, 240 epochs, "
             f"{len(single)} seeds", transform=axT.transAxes, fontsize=7.0,
             color=MUTED, ha="left", va="bottom")

    if not complete:
        axT.text(0.5, 0.5, "PRELIMINARY", transform=axT.transAxes, fontsize=22,
                 color=VERM, alpha=0.30, ha="center", va="center",
                 rotation=18, zorder=20, fontweight="bold")

    save(fig, stem, HERE)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=CSV)
    ap.add_argument("--stem", default="fig9_crossdomain")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    figure9(a.csv, a.stem, a.force)
