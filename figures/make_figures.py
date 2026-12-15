#!/usr/bin/env python
"""Result figures (2-6) for the AAAI-2027 submission.

    $SCD_PYTHON make_figures.py

Every number is read from, or traceable to, one of:
  * $SCD_RUNS/.../celleval/**/agg_results.csv   (row `mean`)
  * $SCD_RUNS/.../celleval/**/results.csv       (per-perturbation)
  * B200_RUN_LOG.md  -- section 6n ONLY.  6n is the post-audit section and
    supersedes 6d-6m wherever they conflict; superseded values are not plotted.
  * EXPERIMENTS.md   -- section capacity-ladder-P200 (the monolith ladder)

Withdrawn by 6n and deliberately NOT plotted anywhere:
  +0.0195 / 0.9077 and the K=1..5 curve (off-path, pooled control blocks, no
  artifact); heterogeneous K=5 = 0.9032 (no artifact); the calibration fold's
  -0.0126 (superseded by -0.0074); the "excludes +-0.005" band; the budget's
  sqrt() calibration 0.9448 (arithmetic error -- the expression is 0.9565).
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from figstyle import (COL, FULL, BLUE, VERM, GREEN, GREY, INK, MUTED,
                      GREY_L, GREY_XL, save)

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.environ.get("SCD_RUNS", "runs")


def agg(path, stat="mean"):
    d = pd.read_csv(path)
    return d[d.statistic == stat].iloc[0]


def perpert(path):
    return pd.read_csv(path).set_index("perturbation").sort_index()


# ------------------------------------------------------------------ the data
CE = {
    "k1":      f"{RUNS}/ens_official/k1/celleval/distilled_plus_wkdf/agg_results.csv",
    "dupctl":  f"{RUNS}/ens_dupctl/celleval/agg_results.csv",
    "k5":      f"{RUNS}/ens_s5/celleval/agg_results.csv",
}
M = {k: agg(p) for k, p in CE.items()}

# Per-perturbation. `ens_dupctl` is ONE checkpoint's cells duplicated to the
# K=5 cell count; 6n C11 certifies it bit-identical to K=1, and we re-verify
# that per-perturbation below, so it doubles as the K=1 reference on block 0.
PP_CTRL = perpert(f"{RUNS}/ens_dupctl/celleval/results.csv")
PP_K1 = perpert(f"{RUNS}/_validate_regen/celleval/results.csv")   # seed-0 single
PP_K5 = perpert(f"{RUNS}/ens_s5/celleval/results.csv")
assert (PP_K1.index == PP_K5.index).all() and (PP_K1.index == PP_CTRL.index).all()

x1 = PP_K1.pearson_delta.values          # single model, control block 0
xc = PP_CTRL.pearson_delta.values        # matched-cell-count control
x5 = PP_K5.pearson_delta.values          # K=5 prediction ensemble
CTRL_EXACT = float(np.abs(x1 - xc).max())
assert CTRL_EXACT == 0.0, CTRL_EXACT

TT = stats.ttest_rel(x5, x1)
CI = TT.confidence_interval()
D = x5 - x1
NPERT = len(D)
DELTA, DSE, TSTAT = D.mean(), D.std(ddof=1) / np.sqrt(NPERT), abs(TT.statistic)
NIMP = int((D > 0).sum())

# certified n=5 WKD-F baseline (one CSV per seed; each seed is its own eval block)
SEEDS = np.array([float(agg(f"{RUNS}/beyondw_full/distilled_plus_wkdf_seed{s}/"
                            f"celleval/distilled_plus_wkdf/agg_results.csv").pearson_delta)
                  for s in range(5)])
BASE, BASE_SE = SEEDS.mean(), SEEDS.std(ddof=1) / np.sqrt(5)
CEILING = 0.9471                       # run log ceiling-PROBE; 6n C11 reproduces it

print(f"single (block 0)            {x1.mean():.4f}")
print(f"matched-cell-count control  {xc.mean():.4f}   max per-pert |diff| = {CTRL_EXACT:g}")
print(f"ensemble K=5 (block 0)      {x5.mean():.4f}")
print(f"paired D = {DELTA:+.4f}  se {DSE:.4f}  |t| {TSTAT:.1f}  {NIMP}/{NPERT} improved"
      f"  95% CI [{CI.low:+.4f}, {CI.high:+.4f}]")
print(f"certified baseline n=5      {BASE:.4f} +- {BASE_SE:.4f}")


# ============================================================ FIGURE 2 ======
def figure2():
    """Main result, paired per perturbation on ONE control block.

    (a) every one of the 70 perturbations improves; the matched-cell-count
        control lies exactly on y=x, so the gain is not "more cells".
    (b) the paired differences.
    """
    # Page-fit round 3: 2.750 -> 2.150 in; round 4: -> 1.920 in (the body overran page 7 by ~130 words
    # and figure height is the cheapest currency in a two-column layout).  The results tables came back into the
    # body, and full-width figures are what pays for them.  Panel (a) is
    # aspect-equal, so at a shorter canvas its square box no longer needs the
    # width it had -- the width ratio shifts to (b), which loses nothing.
    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(FULL, 1.92), gridspec_kw=dict(width_ratios=[0.86, 1.14]))

    # ---- (a) paired scatter -------------------------------------------------
    lo, hi = 0.66, 0.98
    axA.plot([lo, hi], [lo, hi], color=INK, lw=0.8, zorder=3)
    axA.scatter(x1, xc, s=13, marker="o", facecolor="none", edgecolor=VERM,
                lw=0.8, zorder=4)
    axA.scatter(x1, x5, s=11, color=BLUE, lw=0, alpha=0.85, zorder=5)

    axA.text(0.966, 0.958, "$y=x$", color=INK, fontsize=7.0, ha="center",
             va="top", rotation=45, rotation_mode="anchor")
    axA.text(0.669, 0.972, f"prediction ensemble $K$=5:\n"
             f"{NIMP}/{NPERT} improve",
             fontsize=7.2, color=BLUE, ha="left", va="top")
    # Direct-labelled with a marker key rather than a leader line: the old leader
    # crossed the whole point cloud and the y=x label.
    axA.scatter([0.760], [0.694], s=13, marker="o", facecolor="none",
                edgecolor=VERM, lw=0.8, zorder=6)
    axA.text(0.772, 0.694, "matched-cell-count control\n"
             "(one model, 5$\\times$ cells): on $y{=}x$",
             fontsize=7.0, color=VERM, ha="left", va="center", linespacing=1.30)

    axA.set_xlim(lo, hi)
    axA.set_ylim(lo, hi)
    axA.set_aspect("equal")
    axA.set_xticks(np.arange(0.70, 0.96, 0.05))
    axA.set_yticks(np.arange(0.70, 0.96, 0.05))
    axA.set_xlabel(r"single model, per perturbation")
    axA.set_ylabel(r"pooled prediction, per perturbation")
    axA.grid(True, color=GREY_XL, lw=0.5)
    axA.set_axisbelow(True)
    axA.text(0.0, 1.035, "(a)", transform=axA.transAxes, fontsize=8.5,
             fontweight="bold", va="bottom")

    # ---- (b) paired differences --------------------------------------------
    order = np.argsort(D)
    yy = np.arange(NPERT)
    # the zero line IS the matched-cell-count control: it sits at exactly 0 for
    # all 70 perturbations (verified above, max |diff| = 0).
    axB.axvline(0.0, color=VERM, lw=1.2, zorder=3)
    axB.barh(yy, D[order], height=0.86, color=BLUE, lw=0, alpha=0.85, zorder=4)
    axB.text(-0.0019, NPERT / 2.0,
             "matched-cell-count control: $\\Delta = 0$ for all 70",
             rotation=90, ha="center", va="center", fontsize=7.0, color=VERM)

    axB.errorbar([DELTA], [NPERT + 4.5], xerr=[[DELTA - CI.low], [CI.high - DELTA]],
                 fmt="D", ms=4.2, color=INK, ecolor=INK, elinewidth=1.0,
                 capsize=2.4, capthick=1.0, zorder=6)
    # Set beside the interval, not above it: the shorter canvas has no headroom.
    axB.text(CI.high + 0.0035, NPERT + 4.5,
             f"paired mean {DELTA:+.4f},  95% CI [{CI.low:+.4f}, {CI.high:+.4f}]\n"
             f"$|t|$={TSTAT:.1f},  $n$={NPERT} perturbations",
             ha="left", va="center", fontsize=7.0, color=INK, linespacing=1.3)

    axB.set_ylim(-2.0, NPERT + 9.5)
    axB.set_xlim(-0.0038, 0.064)
    axB.set_yticks([])
    axB.spines["left"].set_visible(False)
    axB.set_xlabel(r"per-perturbation $\Delta$ in $\mathrm{pearson\_delta}$")
    axB.set_ylabel("70 held-out perturbations,\nsorted by $\\Delta$", labelpad=2)
    axB.xaxis.grid(True, color=GREY_XL, lw=0.5)
    axB.set_axisbelow(True)
    axB.text(0.0, 1.035, "(b)", transform=axB.transAxes, fontsize=8.5,
             fontweight="bold", va="bottom")

    # aggregate levels, stated once
    axB.text(0.985, 0.015,
             f"single {x1.mean():.4f}   control {xc.mean():.4f}   $K$=5 {x5.mean():.4f}",
             transform=axB.transAxes, ha="right", va="bottom", fontsize=7.0,
             color=MUTED)

    save(fig, "fig2_ensemble_paired", HERE)


# ============================================================ FIGURE 3 ======
def figure3():
    """The closed loss axis: 95% CIs (t, df = n-1), post-audit verdicts.

    Values are B200_RUN_LOG.md 6n C3 verbatim.  There is no shaded
    "resolvable effect" band: 6n C3 withdraws the claim that a tie excludes
    +-0.005 (no arm's CI does).
    """
    # (label, delta, se, n, ci_lo, ci_hi, verdict, p). Revised values: every interval arm at n=5, re-emitted and
    # re-scored on its own seed block (rebuttal/results/arms.json); SW/shape added under the frozen protocol;
    # the calibration-fold row is the fold's cost and the last row is Eq. (19) implemented.
    rows = [
        (r"CCC (Lin concordance), $\gamma$=0.3", 0.0015, 0.0021, 5, -0.0043, 0.0073, "tie", "0.508"),
        (r"MMD, calibrated bandwidth 3.0", -0.0005, 0.0025, 5, -0.0076, 0.0066, "tie", "0.857"),
        (r"WKD-F ratio = 4 (std-leg de-emphasis)", -0.0008, 0.0021, 5, -0.0065, 0.0050, "tie", "0.735"),
        (r"MMD, default bandwidth 1.0", -0.0036, 0.0048, 5, -0.0168, 0.0097, "tie", "0.498"),
        (r"CCC, $\lambda$=0.5 (precision/accuracy)", -0.0037, 0.0013, 5, -0.0074, -0.0001, "loss", "0.046"),
        (r"Rao–Blackwell exact target", -0.0029, 0.0034, 5, -0.0123, 0.0065, "tie", "0.447"),
        (r"Calibration fold, 10% of train perts", -0.0060, 0.0015, 5, -0.0102, -0.0017, "loss", "0.018"),
        (r"Directional shrinkage (post-hoc)", -0.0081, None, None, None, None, "ramp", "—"),
        (r"Sinkhorn (entropic OT), blur 9", -0.0143, 0.0027, 5, -0.0218, -0.0069, "loss", "0.006"),
        (r"Shape residual (revision)", -0.0194, 0.0026, 5, -0.0265, -0.0123, "loss", "0.002"),
        (r"Sliced W, centred (revision)", -0.0317, 0.0149, 5, -0.0731, 0.0096, "clip", "0.100"),
        (r"CCC + anti-collapse (X-Cell Eq. A34)", -0.2978, None, 1, None, None, "offscale", "—"),
        (r"Offset calibration, Eq. (19)", 0.0145, 0.0016, 5, 0.0102, 0.0188, "gain", "0.001"),
    ]
    SHRINK = [-0.0002, -0.0008, -0.0034, -0.0081]     # alpha = 0.05/0.10/0.20/0.30

    ens = (r"Prediction ensemble, $K$=5", DELTA, DSE, NPERT, CI.low, CI.high, "win", "<0.001")
    allrows = [ens] + rows
    nrow = len(allrows)

    from matplotlib.transforms import blended_transform_factory

    fig, ax = plt.subplots(figsize=(FULL, 3.55), layout="none")
    fig.subplots_adjust(left=0.285, right=0.625, top=0.965, bottom=0.17)
    bt = blended_transform_factory(ax.transAxes, ax.transData)

    XL, XR = -0.0345, 0.0235
    ax.axvline(0.0, color=INK, lw=0.8, zorder=3)
    ysep = nrow - 1.5
    ax.axhline(ysep, color=GREY_L, lw=0.6, ls=(0, (2.5, 2)), zorder=1)

    col = {"win": BLUE, "gain": BLUE, "tie": GREY, "clip": GREY, "loss": VERM, "ramp": GREY, "offscale": VERM}
    ax.text(1.032, nrow - 0.35, r"$\Delta$  [95% CI]", transform=bt, fontsize=7.5,
            color=INK, ha="left", va="bottom", fontweight="bold")
    ax.text(1.647, nrow - 0.35, "$n$", transform=bt, fontsize=7.5, color=INK,
            ha="center", va="bottom", fontweight="bold")
    ax.text(1.735, nrow - 0.35, "$p$", transform=bt, fontsize=7.5, color=INK,
            ha="left", va="bottom", fontweight="bold")

    for i, (lab, d, se, n_, clo, chi, kind, pv) in enumerate(allrows):
        y = nrow - 1 - i
        c = col[kind]
        if kind == "offscale":
            ax.annotate("", xy=(XL + 0.0014, y), xytext=(-0.0215, y),
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=1.0,
                                        mutation_scale=6.5, shrinkA=0, shrinkB=0),
                        zorder=5)
            ax.text(1.032, y, "−0.2978", transform=bt, fontsize=7.0, color=c,
                    ha="left", va="center")
            ax.text(1.647, y, "1", transform=bt, fontsize=7.0, color=c, ha="center",
                    va="center")
            ax.text(1.735, y, "—", transform=bt, fontsize=7.0, color=c, ha="left",
                    va="center")
            continue
        if kind == "ramp":
            ax.plot(SHRINK, [y] * 4, color=c, lw=0.8, zorder=4)
            ax.scatter(SHRINK, [y] * 4, s=8, facecolor="white", edgecolor=c,
                       lw=0.7, zorder=5)
            ax.text(1.032, y, r"−0.0002 $\rightarrow$ −0.0081  ($\alpha$ .05–.30)",
                    transform=bt, fontsize=7.0, color=c, ha="left", va="center")
            ax.text(1.647, y, "—", transform=bt, fontsize=7.0, color=c, ha="center",
                    va="center")
            ax.text(1.735, y, "—", transform=bt, fontsize=7.0, color=c, ha="left",
                    va="center")
            continue
        lo_drawn = max(clo, XL + 0.0010)                 # "clip": interval runs past the axis, drawn with an arrow
        ax.plot([lo_drawn, chi], [y, y], color=c, lw=0.9, solid_capstyle="butt", zorder=4)
        for e in ((chi,) if kind == "clip" else (clo, chi)):
            ax.plot([e, e], [y - 0.15, y + 0.15], color=c, lw=0.9, zorder=4)
        if kind == "clip":
            ax.annotate("", xy=(XL + 0.0003, y), xytext=(XL + 0.0030, y),
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=0.9, mutation_scale=6.0,
                                        shrinkA=0, shrinkB=0), zorder=5)
        ax.scatter([d], [y], s=24 if kind in ("win", "gain") else 17,
                   marker="D" if kind in ("win", "gain") else "o",
                   facecolor=c, edgecolor="white", lw=0.5, zorder=6)
        ax.text(1.032, y, f"{d:+.4f}".replace("-", "−") +
                f"  [{clo:+.4f}, {chi:+.4f}]".replace("-", "−"),
                transform=bt, fontsize=7.0, color=c, ha="left", va="center")
        ax.text(1.647, y, str(n_), transform=bt, fontsize=7.0, color=c, ha="center",
                va="center")
        ax.text(1.735, y, pv, transform=bt,
                fontsize=7.0, color=c, ha="left", va="center")

    ax.set_yticks(range(nrow))
    ax.set_yticklabels([r[0] for r in allrows][::-1], fontsize=7.5)
    ax.set_ylim(-0.75, nrow + 0.10)
    ax.set_xlim(XL, XR)
    ax.set_xticks(np.arange(-0.03, 0.0201, 0.01))
    ax.set_xticklabels(["−0.03", "−0.02", "−0.01", "0", "+0.01", "+0.02"])
    ax.set_xlabel(r"paired mean $\Delta$ in $\mathrm{pearson\_delta}$ vs WKD-F, "
                  "with 95% CI\n"
                  r"($n$ = perturbations for the ensemble, seeds for the rest)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.xaxis.grid(True, color=GREY_XL, lw=0.5)
    ax.set_axisbelow(True)

    ax.text(XL + 0.0008, nrow - 1 + 0.42, "inference-side · paired per perturbation",
            ha="left", va="bottom", fontsize=7.0, color=BLUE, style="italic")
    ax.text(XL + 0.0008, ysep - 0.16, "objective-side", ha="left", va="top",
            fontsize=7.0, color=GREY, style="italic")

    save(fig, "fig3_loss_axis_forest", HERE)


# ============================================================ FIGURE 4 ======
# ############################################################################
# ##  WITHDRAWN -- DO NOT BUILD, DO NOT INCLUDE ANYWHERE.                    ##
# ############################################################################
# This figure draws the five-way error budget 42/26/21/9/3 %, which the
# constants audit RETIRED in full (paper/audit/constants_provenance.md, sec 1):
#
#   * the five shares are shares of a squared-error ENERGY in log1p expression
#     units, not of the 0.1118 pearson_delta deficit the figure stacks them on;
#   * the 3 % plug-in row is 26x wrong (0.0243 printed vs 0.6354 measured);
#   * the two bias rows are not siblings of the other three -- they already
#     partition 100 % on their own -- so the five rows can never sum to 100 %
#     (the printed 101 % is the visible symptom);
#   * its seed-variance row is superseded by the 26 % that Figure 1 and the
#     pool-size curve now carry, which comes from the unbiased DISJOINT-POOL
#     1/K refit over twelve members, not from this table.  The two happen to
#     round to the same 26 %; they are not the same measurement.
#
# The built PDF/SVG have been moved to figures/withdrawn/.  The code is kept
# only so the retirement is auditable; the guard below makes an accidental
# rebuild impossible.  Nothing in the paper may cite fig4_error_budget.
def figure4_error_budget_WITHDRAWN():
    """WITHDRAWN. See the block comment above; this raises rather than draws."""
    raise SystemExit(
        "fig4_error_budget is WITHDRAWN (the five-way error budget was retired "
        "by the constants audit; its 26% seed-variance share is superseded by "
        "the 26% disjoint-pool measurement). It must not be rebuilt or included.")

    deficit = 1.0 - BASE
    names = ["seed variance",
             "perturbation-specific bias",
             "shared-across-pert offset",
             "256-cell plug-in noise",
             "real-cell measurement noise"]
    share = np.array([26, 21, 9, 3, 42], float)     # run log 6d; sums to 101%
    seg = share / share.sum() * deficit
    edges = BASE + np.concatenate([[0.0], np.cumsum(seg)])
    captured = DELTA / seg[0]
    print(f"  deficit {deficit:.4f}; seed-variance channel {seg[0]:.4f}; "
          f"ensembling recovers {DELTA:+.4f} = {captured:.0%} of it")

    fig, ax = plt.subplots(figsize=(COL, 3.00))
    BX0, BX1 = 0.020, 0.155         # the stacked bar
    LX = 0.315                      # right-hand label column
    fills = [BLUE, GREY, GREY_L, GREY_L, "white"]
    inks = [BLUE, GREY, GREY, GREY, INK]

    for i in range(5):
        ax.add_patch(Rectangle((BX0, edges[i]), BX1 - BX0, seg[i], facecolor=fills[i],
                               edgecolor="white", lw=1.1, zorder=3))
    # irreducible: textured + outlined, so it survives greyscale and CVD
    ax.add_patch(Rectangle((BX0, edges[4]), BX1 - BX0, seg[4], facecolor="none",
                           edgecolor=GREY, lw=0.0, hatch="/////", zorder=4))
    ax.add_patch(Rectangle((BX0, edges[4]), BX1 - BX0, seg[4], facecolor="none",
                           edgecolor=INK, lw=0.7, zorder=5))

    label_y = [0.8975, 0.9245, 0.9390, 0.9585, 0.9820]
    for i in range(5):
        mid = edges[i] + seg[i] / 2
        ax.plot([BX1 + 0.075, LX - 0.012], [mid, label_y[i]], color=GREY_L, lw=0.55,
                zorder=2)
        ax.text(LX, label_y[i], f"{int(share[i])}%", ha="left", va="center",
                fontsize=8.0, color=inks[i],
                fontweight="bold" if i in (0, 4) else "normal")
        note = ("\n  no per-step loss sees this\n"
                f"  ensembling recovers {DELTA:+.4f},\n"
                f"  = {captured:.0%} of this channel (dotted)" if i == 0
                else "\n  irreducible" if i == 4 else "")
        ax.text(LX + 0.105, label_y[i], names[i] + note, ha="left", va="center",
                fontsize=7.0, color=BLUE if i == 0 else (INK if i == 4 else GREY))

    # bracket: the part of the seed-variance channel ensembling actually recovers
    top = BASE + DELTA
    ax.add_patch(Rectangle((BX0, BASE), BX1 - BX0, DELTA, facecolor="none",
                           edgecolor="white", lw=0.0, hatch="....", zorder=6))
    ax.plot([BX0, BX1], [top, top], color="white", lw=1.1, zorder=7)

    ax.plot([BX0, 1.0], [BASE, BASE], color=VERM, lw=0.9, zorder=6)
    ax.text(1.0, BASE - 0.0024, f"WKD-F single model  {BASE:.4f}  ($n$=5)",
            ha="right", va="top", fontsize=7.0, color=VERM)
    ax.plot([BX0, 1.0], [CEILING, CEILING], color=INK, lw=0.9, ls=(0, (4, 2.2)),
            zorder=6)
    ax.text(1.0, CEILING + 0.0016, "measured ceiling  0.9471", ha="right",
            va="bottom", fontsize=7.0, color=INK)
    ax.text(BX0, 1.0 + 0.0024, "perfect prediction  1.0000", ha="left", va="bottom",
            fontsize=7.0, color=GREY)

    ax.set_xlim(0, 1.0)
    ax.set_ylim(BASE - 0.013, 1.0 + 0.013)
    ax.set_yticks([0.89, 0.91, 0.93, 0.95, 0.97, 0.99])
    ax.set_ylabel(r"$\mathrm{pearson\_delta}$")
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.yaxis.grid(True, color=GREY_XL, lw=0.5)
    ax.set_axisbelow(True)

    save(fig, "fig4_error_budget", HERE)


# ============================================================ FIGURE 5 ======
def figure6_confound():
    """The cell-count confound, made visible by the matched-count control."""
    sens = [("de_sig_genes_recall", "DE sig-gene\nrecall"),
            ("pr_auc", "PR AUC"),
            ("roc_auc", "ROC AUC"),
            ("overlap_at_100", "overlap\n@100")]
    inv = [("pearson_delta", "pearson\n_delta"),
           ("pearson_edistance", "pearson\nedistance"),
           ("clustering_agreement", "clustering\nagreement"),
           ("de_spearman_lfc_sig", "DE Spear.\nlogFC"),
           ("discrimination_score_l1", "discrim.\nscore $L_1$")]
    metrics = sens + inv
    series = [("single model  (18,120 cells)", "k1", GREY),
              ("matched-cell-count control  (90,600 cells, ONE model)", "dupctl", VERM),
              ("prediction ensemble $K$=5  (90,600 cells, FIVE models)", "k5", BLUE)]

    fig, ax = plt.subplots(figsize=(FULL, 3.25))
    n, bw = len(metrics), 0.26
    xs = np.arange(n, dtype=float)

    for j, (lab, key, c) in enumerate(series):
        vals = [float(M[key][m]) for m, _ in metrics]
        ax.bar(xs + (j - 1) * bw, vals, width=bw * 0.88, color=c, lw=0, zorder=3,
               label=lab)
        # selective direct labels: only the two metrics that carry the argument
        for k in (0, len(sens)):
            ax.text(xs[k] + (j - 1) * bw, vals[k] + 0.014, f"{vals[k]:.3f}",
                    ha="center", va="bottom", fontsize=7.0, color=c, rotation=90)

    xd = len(sens) - 0.5
    ax.axvline(xd, color=GREY_L, lw=0.7, ls=(0, (2.5, 2)), zorder=1)
    ax.text((len(sens) - 1) / 2, 1.185, "moves on cell count alone", ha="center",
            va="center", fontsize=7.8, color=VERM, style="italic")
    ax.text(xd + len(inv) / 2, 1.185,
            "invariant to cell count  (control $=$ single, exactly)", ha="center",
            va="center", fontsize=7.8, color=INK, style="italic")
    for x0, x1, cc in [(-0.5, xd, VERM), (xd, n - 0.5, INK)]:
        ax.plot([x0 + 0.06, x1 - 0.06], [1.142, 1.142], color=cc, lw=0.7,
                clip_on=False, zorder=2)

    a, b = float(M["k1"].de_sig_genes_recall), float(M["dupctl"].de_sig_genes_recall)
    ax.annotate("", xy=(-0.44, b), xytext=(-0.44, a),
                arrowprops=dict(arrowstyle="-|>", color=VERM, lw=1.0,
                                mutation_scale=7, shrinkA=0, shrinkB=0), zorder=6)
    e = float(M["k5"].de_sig_genes_recall)
    ax.text(0.62, 1.115, f"+{b - a:.3f} on DE recall from cell\ncount alone — larger than the\n"
            f"ensemble's own +{e - a:.3f} on the\nsame metric",
            fontsize=7.0, color=VERM, fontweight="bold", ha="left", va="top")

    ax.set_xticks(xs)
    ax.set_xticklabels([lab for _, lab in metrics], fontsize=7.0)
    ax.set_xlim(-0.62, n - 0.38)
    ax.set_ylim(0, 1.14)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("metric value (higher is better)")
    ax.yaxis.grid(True, color=GREY_XL, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    h, lb = ax.get_legend_handles_labels()
    fig.legend(h, lb, loc="outside lower center", ncol=2, columnspacing=2.2)

    save(fig, "fig6_cellcount_confound", HERE)


# ============================================================ FIGURE 6 ======
def figure5_frontier():
    """Parameter count vs accuracy: the matched-parameter fairness argument.

    Monolith ladder from EXPERIMENTS.md capacity-ladder-P200 (same hardened
    protocol: 800k ceiling, patience 200, min-steps 120k, LR-swept).  Parameter
    counts prefer the exact `param_total_m` in summary.json where a run exists
    on this box (6n C10), so 5 x state_xs slightly EXCEEDS state_m -- the match
    is approximate and tilted toward the ensemble, which the figure states.
    """
    XS_P = 3.211472        # summary.json, every state_xs run on this box
    M_P = 15.859664        # summary.json, statem_baseline/state_m_seed0
    S_P = 5.22             # EXPERIMENTS.md capacity ladder; no run on this box
    ladder = [("state_xs", XS_P, 0.886, None),
              ("state_s", S_P, 0.879, [0.8765, 0.8893, 0.8712]),
              ("state_m", M_P, 0.884, [0.8789, 0.8862, 0.8841, 0.8840, 0.8842])]
    ens_p = 5 * XS_P
    ens_y = float(M["k5"].pearson_delta)

    fig, ax = plt.subplots(figsize=(COL, 2.80))

    # the ladder is SATURATED, so show it as a band + points, not as a trend line
    means = [y for _, _, y, _ in ladder]
    ax.axhspan(min(means), max(means), color=GREY_L, alpha=0.35, lw=0, zorder=0)
    ax.text(2.78, 0.9082, "monolith ladder:\nsaturated over 5$\\times$ params",
            fontsize=7.0, color=GREY, ha="left", va="top")
    for _, p_, _, seeds in ladder:
        if seeds:
            ax.scatter([p_] * len(seeds), seeds, s=8, facecolor="none",
                       edgecolor=GREY, lw=0.6, alpha=0.7, zorder=3)
    ax.scatter([p_ for _, p_, _, _ in ladder], means, s=30, marker="o",
               facecolor="white", edgecolor=GREY, lw=1.2, zorder=5)
    for nm, p_, y, _ in ladder:
        # state_m is labelled to the RIGHT: the matched-parameter arrow lands
        # exactly where a below-point label would sit.
        if nm == "state_m":
            ax.annotate(f"{nm}\n{y:.3f}", (p_, y), textcoords="offset points",
                        xytext=(7, 2), ha="left", va="top", fontsize=7.0, color=GREY)
        else:
            ax.annotate(f"{nm}\n{y:.3f}", (p_, y), textcoords="offset points",
                        xytext=(0, -11), ha="center", va="top", fontsize=7.0,
                        color=GREY)

    ax.scatter([ens_p], [ens_y], s=46, marker="D", color=BLUE, lw=0, zorder=6)
    ax.annotate(f"$K$=5 prediction\nensemble  {ens_y:.4f}", (ens_p, ens_y),
                textcoords="offset points", xytext=(7, 1), ha="left", va="bottom",
                fontsize=7.2, color=BLUE)

    ax.annotate("", xy=(M_P * 0.855, ens_y), xytext=(M_P * 0.855, 0.884),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8,
                                shrinkA=0, shrinkB=0), zorder=6)
    ax.text(M_P * 0.805, (ens_y + 0.884) / 2, f"+{ens_y - 0.884:.4f}\nat matched\n"
            "inference\nparameters", ha="right", va="center", fontsize=7.0, color=INK)

    ax.set_xscale("log")
    ax.set_xticks([3, 5, 10, 16])
    ax.set_xticklabels(["3", "5", "10", "16"])
    ax.minorticks_off()
    ax.set_xlim(2.68, 34)
    ax.set_ylim(0.8660, 0.9100)
    ax.set_xlabel("inference parameters (M, log scale)")
    ax.set_ylabel(r"$\mathrm{pearson\_delta}$")
    ax.yaxis.grid(True, color=GREY_XL, lw=0.5)
    ax.set_axisbelow(True)
    ax.text(33.0, 0.8666, "5$\\times$3.21M = 16.06M $>$ state_m's 15.86M",
            ha="right", va="bottom", fontsize=7.0, color=MUTED)

    save(fig, "fig5_param_frontier", HERE)




# ============================================================ FIGURE 7 ======
# The seven points are REAL measurements on one shared control block and are
# drawn as measured.  What the figure must NOT do is fit anything to them or
# derive a share from them: b200/kcurve.sh builds each point from a NESTED
# PREFIX of one fixed member order (`${MEM[*]:0:$K}`), so K=1 is seed 0, K=2 is
# seeds {0,1}, and so on -- and seed 0 is the BEST of all twelve members scored
# on this block (0.88468 vs a twelve-member mean of 0.87598).  Selecting the
# best member as the K=1 point flattens the curve and biases v DOWNWARD: the
# nested fit gives deficit(K) = 0.0928 + 0.0225/K, i.e. a 20 % share, whereas
# the unbiased refit over all C(5,K) subsets on the same control block gives
# deficit(K) = 0.0926 + 0.0332/K, R^2 = 0.9994, i.e. v/(c_inf+v) = 26.4 % -> 26 %
# (paper/verify/constants.json: kcurve_unbiased_fit, seed_variance_share; an
# independent two-point fit over twelve members vs three disjoint four-member
# pools agrees at v = 0.0329).  So: points yes, fitted line no, share label no.
KCURVE = f"{RUNS}/kcurve"
KS = [1, 2, 3, 5, 8, 10, 14]

# Shares that must never be printed on this figure again: 26 % is the withdrawn
# five-way error budget's row, 20 % is the biased nested-prefix fit.
STALE_SHARES = ("20%", "20 %", "25%", "25 %")


def _kcurve_data():
    """Read the ON-PATH K-curve and prove, from the artifacts, that it is on one
    fixed control block.

    The earlier 6d K-curve was withdrawn by 6n C10 because it pooled control
    BLOCKS as well as cells and left no artifact.  This one is regenerated
    through m7's own emit path at --seed 0 for every K, so:
      * every point has a real celleval/agg_results.csv on disk;
      * K=1 must reproduce the certified single model bit-for-bit;
      * K=5 must reproduce ens_s5 bit-for-bit;
      * the control block (provenance.npz `gsel` / `ctrl_te_n`) must be
        byte-identical across all K.
    All four are asserted below, so the figure cannot silently regress to the
    withdrawn version.
    """
    import hashlib
    pp, ag, prov = {}, {}, {}
    for k in KS:
        d = f"{KCURVE}/K{k}/celleval"
        ag[k] = agg(f"{d}/agg_results.csv")
        pp[k] = perpert(f"{d}/results.csv")
        z = np.load(f"{KCURVE}/K{k}/provenance.npz", allow_pickle=True)
        prov[k] = (hashlib.md5(z["gsel"].tobytes()).hexdigest(),
                   hashlib.md5(z["ctrl_te_n"].tobytes()).hexdigest())
    assert len(set(prov.values())) == 1, f"K-curve control block differs: {prov}"
    v = {k: pp[k].pearson_delta.values for k in KS}
    for k in KS:
        assert (pp[k].index == PP_K1.index).all()
        assert abs(float(ag[k].pearson_delta) - v[k].mean()) < 1e-12
    assert np.abs(v[1] - x1).max() == 0.0, "kcurve K=1 != the certified single model"
    assert np.abs(v[5] - x5).max() == 0.0, "kcurve K=5 != ens_s5"
    return v, prov[1]


def figure7_kcurve():
    """The saturation curve, on-path and on ONE fixed control block.

    Paired per perturbation against K=1, which is the same 70 held-out
    perturbations and the same control block, so the error bars are the CI of a
    paired difference -- the only inference the design supports.
    """
    v, phash = _kcurve_data()
    mean = np.array([v[k].mean() for k in KS])
    lo, hi, nimp = [], [], []
    for k in KS:
        d = v[k] - v[1]
        if k == 1:
            lo.append(0.0); hi.append(0.0); nimp.append(0)
            continue
        ci = stats.ttest_rel(v[k], v[1]).confidence_interval()
        lo.append(ci.low); hi.append(ci.high); nimp.append(int((d > 0).sum()))
    lo, hi = np.array(lo), np.array(hi)
    base = mean[0]
    kbest = int(np.array(KS)[np.argmax(mean)])
    print(f"  K-curve (control-block md5 {phash[0][:10]}/{phash[1][:10]}):")
    for k, m_, l_, h_, n_ in zip(KS, mean, lo, hi, nimp):
        print(f"    K={k:<3d} {m_:.6f}   D={m_ - base:+.4f}  "
              f"CI[{l_:+.4f},{h_:+.4f}]  {n_}/{NPERT}")

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(FULL, 2.60))

    # ---- (a) the level, with the measured ceiling for scale ------------------
    axA.axhline(CEILING, color=INK, lw=0.9, ls=(0, (4, 2.2)), zorder=3)
    axA.text(14.4, CEILING + 0.0012, "measured metric ceiling  0.9471",
             ha="right", va="bottom", fontsize=7.0, color=INK)
    axA.text(14.4, CEILING - 0.0016, "split-half upper bound on ANY predictor",
             ha="right", va="top", fontsize=7.0, color=MUTED)
    axA.axhline(base, color=VERM, lw=0.9, zorder=3)
    axA.text(0.6, base - 0.0013, f"single model, $K$=1   {base:.4f}",
             ha="left", va="top", fontsize=7.0, color=VERM)

    axA.errorbar(KS, mean, yerr=[mean - (base + lo), (base + hi) - mean],
                 fmt="none", ecolor=BLUE, elinewidth=1.0, capsize=2.4,
                 capthick=1.0, zorder=5)
    axA.plot(KS, mean, color=BLUE, lw=1.3, zorder=6)
    axA.scatter(KS, mean, s=22, color=BLUE, lw=0, zorder=7)

    axA.annotate("saturates by $K\\approx$8:\n$K$=8/10/14 lie within 0.0009",
                 xy=(10, mean[KS.index(10)]), xytext=(7.6, 0.8925),
                 fontsize=7.0, color=BLUE, ha="center", va="top",
                 arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.6,
                                 shrinkA=2, shrinkB=3))
    axA.set_xlim(0.0, 15.0)
    axA.set_ylim(0.8790, 0.9535)
    axA.set_xticks(KS)
    axA.set_yticks(np.arange(0.88, 0.9501, 0.02))
    axA.set_xlabel("$K$  (independently trained models pooled)")
    axA.set_ylabel(r"$\mathrm{pearson\_delta}$")
    axA.yaxis.grid(True, color=GREY_XL, lw=0.5)
    axA.set_axisbelow(True)
    axA.text(0.0, 1.035, "(a)", transform=axA.transAxes, fontsize=8.5,
             fontweight="bold", va="bottom")
    # Provenance of the POINTS: one shared control block, two bit-identity
    # anchors -- and the fact that the sequence is a nested prefix, which the
    # reader needs in order not to fit a 1/K law to it by eye.
    axA.text(7.5, 0.9385,
             "NESTED PREFIX of one fixed member order, on ONE control\n"
             "block: $K$=1 is seed 0, $K$=2 is seeds {0,1}, and so on;\n"
             "$K$=1 reproduces the certified single model bit-for-bit",
             ha="center", va="top", fontsize=7.0, color=MUTED, linespacing=1.30)
    # ...and why no line is fitted to them.  The defensible share is the 26 %
    # DISJOINT-POOL refit, NOT the 20 % this nested-prefix curve would give.
    # (An intermediate C(5,K) refit once gave 25 %; it is superseded and is on
    # the STALE_SHARES forbidden list above.)
    axA.text(7.5, 0.9205,
             "No $1/K$ law is fitted here: a nested prefix biases it low.\n"
             "The unbiased 26% share is measured on disjoint pools (Fig. S2b).",
             ha="center", va="top", fontsize=7.0, color=INK, linespacing=1.30)

    # ---- (b) the paired differences, per perturbation ------------------------
    for j in range(NPERT):
        axB.plot(KS, [v[k][j] - v[1][j] for k in KS], color=GREY, lw=0.35,
                 alpha=0.20, zorder=2)
    axB.axhline(0.0, color=VERM, lw=1.0, zorder=3)
    axB.errorbar(KS, mean - base, yerr=[(mean - base) - lo, hi - (mean - base)],
                 fmt="D", ms=3.6, color=INK, ecolor=INK, elinewidth=1.0,
                 capsize=2.4, capthick=1.0, zorder=6)
    axB.plot(KS, mean - base, color=INK, lw=1.1, zorder=5)
    for k, m_, n_ in zip(KS, mean, nimp):
        if k in (2, 5, 14):
            axB.text(k, -0.0132, f"{n_}/{NPERT}", ha="center", va="bottom",
                     fontsize=7.0, color=INK)
    axB.text(2.0, -0.0165, "perturbations improved", ha="left", va="bottom",
             fontsize=7.0, color=MUTED)
    axB.text(0.6, 0.0335, "70 held-out perturbations, each\n"
             "traced across $K$ (paired)", fontsize=7.0, color=GREY,
             ha="left", va="top")

    axB.set_xlim(0.0, 15.0)
    axB.set_ylim(-0.019, 0.036)
    axB.set_xticks(KS)
    axB.set_xlabel("$K$  (independently trained models pooled)")
    axB.set_ylabel(r"per-perturbation $\Delta$ vs $K$=1", labelpad=2)
    axB.yaxis.grid(True, color=GREY_XL, lw=0.5)
    axB.set_axisbelow(True)
    axB.text(0.0, 1.035, "(b)", transform=axB.transAxes, fontsize=8.5,
             fontweight="bold", va="bottom")

    # ---- guard: no fitted line, no stale share, and the disclosure is there --
    drawn = " ".join(t.get_text() for t in list(axA.texts) + list(axB.texts))
    for s in STALE_SHARES:
        assert s not in drawn, (
            f"fig7: stale seed-variance share {s!r} is drawn. The nested-prefix "
            "curve gives 20% and a superseded C(5,K) refit gave 25%; the only "
            "defensible number is the 26% DISJOINT-POOL measurement over "
            "twelve members.")
    assert "NESTED PREFIX" in drawn and "No $1/K$ law is fitted" in drawn, (
        "fig7: the nested-prefix disclosure is missing -- without it a reader "
        "may fit a 1/K law to a curve whose K=1 point is a selected member.")
    # Nothing may be drawn at an x other than a measured K (axhlines live in
    # axes coords and read as x in {0,1}).  A fitted 1/K curve would be sampled
    # densely between the K's and is caught here.
    ok = set(KS) | {0.0, 1.0}
    for a, tag in ((axA, "a"), (axB, "b")):
        for ln in a.get_lines():
            stray = sorted(set(np.asarray(ln.get_xdata(), float).tolist()) - ok)
            assert not stray, (
                f"fig7({tag}): a line artist is drawn at x={stray[:4]}, which "
                "are not measured K values -- a fitted curve must not be added "
                "to a nested-prefix sequence.")

    save(fig, "fig7_kcurve", HERE)


# ============================================================ FIGURE 8 ======
# Every training run writes its full per-eval validation history to
# summary.json: convergence.<arm>.val_trace (one entry per --eval_every step,
# index i <-> step i*eval_every), plus protocol.arms.<arm>.{best_step,
# stop_step, early_stopped, undertrained}.  No W&B parsing is needed, and the
# W&B streams for EXP-1 were offline-then-synced anyway.
ARMS = [
    ("WKD-F  (baseline)", BLUE, "distilled_plus_wkdf",
     [f"beyondw_full/distilled_plus_wkdf_seed{s}" for s in range(5)]),
    (r"CCC, $\gamma$=0.3", GREEN, "distilled_plus_wkdf_ccc",
     ["ccc_calib/ccc0.3_dn0_seed0", "ccc_seeds/abs_ccc0.3_dn0_seed1",
      "ccc_seeds/abs_ccc0.3_dn0_seed2", "tie_escalation/ccc03_seed3",
      "tie_escalation/ccc03_seed4"]),
    ("MMD, bandwidth 3.0", GREY, "distilled_plus_wkdf_mmd",
     ["beyondw_mmdbw/mmd_bw3.0_seed0", "beyondw_mmdbw/mmd_bw3.0_seed1",
      "beyondw_mmdbw/mmd_bw3.0_seed2", "tie_escalation/mmdbw3_seed3",
      "tie_escalation/mmdbw3_seed4"]),
    ("Sinkhorn, blur 9", VERM, "distilled_plus_wkdf_sinkhorn",
     [f"beyondw_full/distilled_plus_wkdf_sinkhorn_seed{s}" for s in range(5)]),
]
STATEM = ("state_m  (capacity ladder)", MUTED, "distilled_plus_wkdf",
          [f"statem_baseline/state_m_seed{s}" for s in range(3)])


def _run(d, armkey):
    import json
    j = json.load(open(f"{RUNS}/{d}/summary.json"))
    c = j["convergence"][armkey]
    pa = j["protocol"]["arms"][armkey]
    t = np.asarray(c["val_trace"], float)
    ee = int(j["eval_every"])
    steps = np.arange(len(t)) * ee
    assert int(np.argmax(t)) * ee == pa["best_step"], d
    return dict(step=steps, val=t, ee=ee, best_step=pa["best_step"],
                best_val=float(c["best_val"]), stop=pa["stop_step"],
                es=bool(pa["early_stopped"]), under=bool(pa["undertrained"]),
                patience=int(j["early_stop_patience"]),
                min_steps=int(j["early_stop_min_steps"]),
                ceiling=int(pa["ceiling"]))


def _ema(y, a=0.14):
    out = np.empty_like(y)
    m = y[0]
    for i, v in enumerate(y):
        m = a * v + (1 - a) * m
        out[i] = m
    return out


def figure8_training():
    """Are the arms trained to convergence, or stopped early to manufacture a tie?

    (a) the five baseline seeds' full validation histories, with the best-val
        checkpoint -- the one that is actually scored -- marked, and the tail
        the run spent AFTER its peak shaded;
    (b) all four arms on one axis, so the reader can see they plateau at the
        same level and Sinkhorn plateaus lower;
    (c) a convergence certificate for every run in (a)+(b) plus the capacity
        ladder: bar = steps run, marker = best-val step, light segment = the
        post-peak tail.  Exactly one run on this box hit the 800k ceiling
        without early-stopping; it is state_m seed 1, it is flagged
        `undertrained` by the protocol guard, and it enters no comparison.
    """
    D = {lab: [_run(d, key) for d in dirs] for lab, _, key, dirs in ARMS}
    D[STATEM[0]] = [_run(d, STATEM[2]) for d in STATEM[3]]
    R0 = D[ARMS[0][0]][0]
    tails = [(r["stop"] - r["best_step"]) / r["ee"]
             for lab, _, _, _ in ARMS for r in D[lab]]
    print(f"  training curves: patience {R0['patience']} evals "
          f"(= {R0['patience'] * R0['ee'] // 1000}k steps), min-steps "
          f"{R0['min_steps'] // 1000}k, ceiling {R0['ceiling'] // 1000}k; "
          f"median post-peak tail {int(np.median(tails))} evals")

    fig, (axA, axB, axC) = plt.subplots(
        1, 3, figsize=(FULL, 3.05),
        gridspec_kw=dict(width_ratios=[1.00, 1.00, 1.18]))
    KSTEP = 1e-3

    # ---- (a) the baseline, all five seeds ------------------------------------
    for r in D[ARMS[0][0]]:
        axA.plot(r["step"] * KSTEP, r["val"], color=BLUE, lw=0.4, alpha=0.22,
                 zorder=2)
        axA.plot(r["step"] * KSTEP, _ema(r["val"]), color=BLUE, lw=0.9,
                 alpha=0.85, zorder=4)
        axA.axvspan(r["best_step"] * KSTEP, r["stop"] * KSTEP, color=GREY_XL,
                    alpha=0.35, lw=0, zorder=1)
        axA.scatter([r["best_step"] * KSTEP], [r["best_val"]], marker="*", s=42,
                    color=INK, zorder=6)
    axA.text(0.985, 0.245, "$\\star$ = best-val checkpoint\n(the one that is scored)",
             transform=axA.transAxes, ha="right", va="bottom", fontsize=7.0,
             color=INK, linespacing=1.3)
    axA.text(0.985, 0.985, "WKD-F baseline, 5 seeds", transform=axA.transAxes,
             ha="right", va="top", fontsize=7.4, color=BLUE)
    axA.text(0.985, 0.045, "shaded: steps run AFTER the peak",
             transform=axA.transAxes, ha="right", va="bottom", fontsize=7.0,
             color=GREY)
    axA.set_xlim(0, 440)
    axA.set_ylim(0.30, 0.715)
    axA.set_xlabel("training step (thousands)")
    axA.set_ylabel(r"validation $\mathrm{pearson\_delta}$")
    axA.yaxis.grid(True, color=GREY_XL, lw=0.5)
    axA.set_axisbelow(True)
    axA.text(0.0, 1.035, "(a)", transform=axA.transAxes, fontsize=8.5,
             fontweight="bold", va="bottom")

    # ---- (b) every arm, seed-mean over the common prefix ---------------------
    for lab, col, _, _ in ARMS:
        rs = D[lab]
        n = min(len(r["val"]) for r in rs)
        m = np.mean([r["val"][:n] for r in rs], axis=0)
        st = rs[0]["step"][:n] * KSTEP
        axB.plot(st, m, color=col, lw=0.4, alpha=0.25, zorder=2)
        axB.plot(st, _ema(m), color=col, lw=1.2, zorder=4, label=lab)
        axB.scatter([st[-1]], [_ema(m)[-1]], s=12, color=col, lw=0, zorder=5)
    axB.legend(loc="lower right", fontsize=7.0, borderaxespad=0.35)
    axB.set_xlim(0, 360)
    axB.set_ylim(0.520, 0.705)
    axB.set_xlabel("training step (thousands)")
    axB.set_ylabel(r"validation $\mathrm{pearson\_delta}$" "\n(mean of 5 seeds)",
                   labelpad=1)
    axB.yaxis.grid(True, color=GREY_XL, lw=0.5)
    axB.set_axisbelow(True)
    axB.text(0.0, 1.035, "(b)", transform=axB.transAxes, fontsize=8.5,
             fontweight="bold", va="bottom")
    axB.text(0.5, 0.985, "all four plateau; only Sinkhorn lower",
             transform=axB.transAxes, ha="center", va="top", fontsize=7.0,
             color=INK)

    # ---- (c) the convergence certificate ------------------------------------
    groups = [(lab, col, D[lab]) for lab, col, _, _ in ARMS]
    groups.append((STATEM[0], STATEM[1], D[STATEM[0]]))
    y = 0
    yt, ytl = [], []
    for lab, col, rs in groups:
        y0 = y
        for r in rs:
            axC.plot([0, r["best_step"] * KSTEP], [y, y], color=col, lw=1.6,
                     solid_capstyle="butt", zorder=4)
            axC.plot([r["best_step"] * KSTEP, r["stop"] * KSTEP], [y, y],
                     color=col, lw=1.6, alpha=0.30, solid_capstyle="butt",
                     zorder=4)
            axC.scatter([r["best_step"] * KSTEP], [y], marker="|", s=26,
                        color=col, lw=1.1, zorder=6)
            if not r["es"]:
                axC.scatter([r["stop"] * KSTEP], [y], marker="x", s=22,
                            color=VERM, lw=1.2, zorder=7)
            y -= 1
        yt.append((y0 + y + 1) / 2.0)
        ytl.append(lab)
        y -= 0.9
    axC.axvline(R0["min_steps"] * KSTEP, color=GREY_L, lw=0.7, ls=(0, (2.5, 2)),
                zorder=2)
    axC.text(R0["min_steps"] * KSTEP + 7, 0.85, "min-steps 120k", fontsize=7.0,
             color=GREY, ha="left", va="center")
    axC.axvline(R0["ceiling"] * KSTEP, color=INK, lw=0.7, ls=(0, (4, 2.2)),
                zorder=2)
    axC.text(R0["ceiling"] * KSTEP - 9, 0.85, "800k ceiling", fontsize=7.0,
             color=INK, ha="right", va="center")
    axC.text(855, y + 0.45, r"$\times$ = hit the 800k ceiling, flagged undertrained",
             fontsize=7.0, color=VERM, ha="right", va="center")

    axC.set_yticks(yt)
    axC.set_yticklabels(ytl, fontsize=7.0)
    axC.set_ylim(y - 0.9, 1.55)
    axC.set_xlim(0, 860)
    axC.set_xlabel("training step (thousands)")
    axC.tick_params(axis="y", length=0)
    axC.spines["left"].set_visible(False)
    axC.xaxis.grid(True, color=GREY_XL, lw=0.5)
    axC.set_axisbelow(True)
    axC.text(0.0, 1.035, "(c)", transform=axC.transAxes, fontsize=8.5,
             fontweight="bold", va="bottom")
    axC.text(1.0, 1.035, "solid = up to the peak,  faded = after it",
             transform=axC.transAxes, ha="right", va="bottom", fontsize=7.0,
             color=INK)

    save(fig, "fig8_training_curves", HERE)


if __name__ == "__main__":
    print("figures ->", HERE)
    figure2()
    figure3()
    # figure4_error_budget_WITHDRAWN()  <- retired; see the block comment above
    figure5_frontier()
    figure6_confound()
    figure7_kcurve()
    figure8_training()
