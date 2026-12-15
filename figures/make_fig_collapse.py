#!/usr/bin/env python
"""FIGURE: four beds, one curve. The generalization claim, shown rather than asserted.

WHY THIS FIGURE AND NOT ANOTHER. The paper's strongest claim is that the pool-size law is the SAME on beds that
share nothing -- a set-valued regression scored by a first-moment correlation, and image classification scored by
top-1, across three architecture families and two training recipes. In the body that claim currently lives as a
table of four fitted coefficient pairs with their R^2, which asks a reader to trust four numbers. A collapse plot
asks them to look once.

THE CONSTRUCTION. Each bed is fitted to deficit(K) = c_inf + v/K, so the rescaled deficit

        y(K) = (deficit(K) - c_inf) / v

must equal 1/K exactly, for every bed, with no free parameter left. Plotting y against 1/K therefore puts all
four beds on the SAME identity line if the law holds and scatters them if it does not. The two fitted constants
per bed are absorbed by construction -- that is the point, and it is also the honest caveat: this figure shows
that the FORM is shared, not that the constants are. The constants differ a great deal (the averageable share
runs 12.1% to 26.4%) and the caption says so.

WHAT THE READER SHOULD TAKE. The form is universal here; the size of the averageable term is not, and it moves
with how much room the student has left -- 12.1% at a 6x capacity gap, 16.0% at 29x, 26.4% on the saturated cell
ladder. Pooling matters most where distillation is hardest.

Emitted at exactly its on-page size (single column, 3.312 in) so LaTeX scales it by 1.00, with the same 7 pt font
floor and Okabe-Ito palette as every other figure here.
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42          # no Type 3
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COL = 3.312                                        # AAAI single column, inches
FS = 7.2                                           # >= the 7 pt floor
OKABE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]

# Measured points. Cells: pearson-delta deficit over DISJOINT pools of 12 members (B200_RUN_LOG.md 6v).
# CIFAR: 100 - top-1, averaged over ALL C(6,K) subsets of six seeded students.
#
# PRECISION NOTE. These are the accuracies as REPORTED, to two decimals, so the constants fitted here differ from
# the main paper's table -- which fits the same curves at full float precision -- in the fourth significant
# figure (e.g. 21.0847 + 2.8864/K here against 21.082 + 2.894/K there; shares 12.0% against 12.1%). The table is
# the authority for the constants. Nothing in this figure depends on the difference: each bed is rescaled by its
# OWN fitted pair, so a common rescaling of both cancels and the collapse is identical either way.
BEDS = [
    ("single-cell, 3.1\\,M student",  [1, 2, 3, 4, 6],
     [0.12568, 0.10955, 0.10340, 0.10104, 0.09791]),
    ("CIFAR-100, $6\\times$ gap (in-shim)", [1, 2, 3, 4, 5, 6],
     [100 - a for a in (73.50, 75.23, 75.90, 76.29, 76.51, 76.79)]),
    ("CIFAR-100, $6\\times$ gap (authors')", [1, 2, 3, 4, 5, 6],
     [100 - a for a in (76.06, 77.42, 77.90, 78.18, 78.38, 78.48)]),
    ("CIFAR-100, $29\\times$ gap, cross-arch", [1, 2, 3, 4, 5, 6],
     [100 - a for a in (68.06, 70.26, 71.19, 71.76, 72.09, 72.42)]),
]
MARKERS = ["o", "s", "^", "D"]


def fit(K, d):
    K = np.asarray(K, float); d = np.asarray(d, float)
    A = np.vstack([np.ones_like(K), 1.0 / K]).T
    (c, v), *_ = np.linalg.lstsq(A, d, rcond=None)
    r2 = 1 - ((d - A @ [c, v]) ** 2).sum() / ((d - d.mean()) ** 2).sum()
    return c, v, r2


def main(stem="fig_collapse"):
    fig, ax = plt.subplots(figsize=(COL, 2.30))
    rows = []
    for i, (name, K, d) in enumerate(BEDS):
        c, v, r2 = fit(K, d)
        x = 1.0 / np.asarray(K, float)
        y = (np.asarray(d, float) - c) / v
        ax.plot(x, y, MARKERS[i], ms=3.4, color=OKABE[i], label=name, zorder=3,
                mfc="none" if i % 2 else OKABE[i], mew=1.0)
        rows.append((name, c, v, r2, v / (c + v)))
    ax.plot([0, 1.05], [0, 1.05], "-", lw=0.9, color="0.45", zorder=1)
    ax.text(0.62, 0.50, r"$y = 1/K$", fontsize=FS, color="0.35", rotation=39,
            ha="center", va="center", rotation_mode="anchor")
    ax.set_xlabel(r"$1/K$   (pool size $K$)", fontsize=FS)
    ax.set_ylabel(r"rescaled deficit $\;(\,d(K)-c_\infty)/v$", fontsize=FS)
    ax.set_xlim(0, 1.06); ax.set_ylim(0, 1.06)
    ax.tick_params(labelsize=FS, length=2.4, width=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=FS, frameon=False, loc="upper left",
              handletextpad=0.4, borderaxespad=0.15, labelspacing=0.25)
    ax.grid(alpha=0.18, lw=0.5, zorder=0)
    fig.tight_layout(pad=0.25)

    # guard: nothing may print below the 7 pt floor
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_text() and t.get_fontsize() < 7.0:
            raise SystemExit(f"font floor violated: {t.get_text()!r} at {t.get_fontsize()} pt")

    for ext in ("pdf", "svg"):
        fig.savefig(os.path.join(HERE, f"{stem}.{ext}"))
    print(f"  wrote {stem}.pdf / {stem}.svg   ({COL:.3f} x 2.300 in)")
    for name, c, v, r2, share in rows:
        print(f"    {name:<38} c={c:<9.4f} v={v:<8.4f} R2={r2:.4f}  share={share*100:.1f}%")
    json.dump({n: dict(c_inf=c, v=v, r2=r2, share=s) for n, c, v, r2, s in rows},
              open(os.path.join(HERE, "data", "kcurve_four_beds.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
