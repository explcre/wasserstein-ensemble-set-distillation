#!/usr/bin/env python
"""Figure 1 -- the method figure, as a left-to-right WORKFLOW.

    $SCD_PYTHON make_fig1_method.py

Five stages, read left to right:

  1 DISTILL    one frozen teacher supplies SET-valued targets; the student is a
               set-to-set map, so its output is a distribution over cells.
  2 K SEEDS    K independent runs -- same data, same loss, same architecture --
               settle in DIFFERENT basins of the loss surface.
  3 CELL SETS  each run emits its own 256-cell set; the sets overlap heavily but
               their MEANS scatter around the truth.  That scatter is the signal.
  4 AGGREGATE  the fork.  Averaging in PREDICTION space pools the K sets into a
               mixture whose first moment is the W2 barycentre's (measured gap
               3e-05).  Averaging in WEIGHT space puts theta-bar on the ridge
               between basins and destroys the diversity instead of pooling it.
  5 SCORE      the metric collapses each set to its per-gene mean, so only the
               first moment survives -- which is exactly why between-run (not
               within-set) diversity is the only kind that can move it.

The three things the figure must make obvious, and where:
  (a) set-valued task, first-moment metric      -> stage 3 inset + stage 5 inset
  (b) between-basin diversity survives pooling  -> stages 2 -> 3 -> 4a, where the
      barycentre of the K means lands inside the MEAN single-model error (the
      dashed circle) -- which is the honest claim, not "beats every member"
  (c) weight averaging destroys it              -> stage 4b, drawn on the SAME
      loss surface as stage 2, with theta-bar on the ridge.

THE MECHANISM IS ARCHITECTURE-INDEPENDENT, and the figure says so rather than
drawing a network.  The student box is labelled "set-to-set student ... any
architecture": nothing in stages 2-5 depends on what is inside G_theta, and the
same ordering (pool > single >> soup) reproduces on ResNet32x4 -> ResNet8x4 on
CIFAR-100 (Figure 9).  Drawing the student's actual set transformer here would
wrongly imply the result is a property of that network.  Do not add one.

Wording follows B200_RUN_LOG.md section 6n (post-audit):
  * C8 -- pooling gives a MIXTURE that shares its first moment with the W2
    barycenter.  We do NOT claim "the OT-optimal aggregation".  The 3e-05 gap is
    measured here: ens_bary 0.9025167 vs ens_s5 0.9025489.
  * C11 -- duplicating cells moves pearson_delta by 0.0e+00.
  * C2  -- the headline is the paired +0.0179 over 70/70 perturbations, K=5 vs
    K=1 on one fixed control block.
  * The loss surfaces are SCHEMATIC and say so in-panel.  The weight-space arm
    has no scRNA artifact on disk; it is measured on CIFAR-100 in the
    cross-domain figure.

The seed-variance share is 26%, MEASURED -- not the withdrawn five-way error
budget's row (which rounds to the same number but is a different quantity) and
NOT the 20% of the nested-prefix K-curve fit.  Source:
paper/verify/constants.json -> kcurve_unbiased_fit / seed_variance_share, i.e.
deficit(K) = 0.0926 + 0.0332/K (R^2 = 0.9994) fitted to DISJOINT pools over
twelve independently seeded members on one control block (12 pools of 1, 6 of
2, 4 of 3, 3 of 4, 2 of 6), so no member is counted twice at any K;
v/(c_inf+v) = 26.4%.  An independent two-point fit, twelve members vs three
disjoint four-member pools, agrees at v = 0.0329.  The nested prefix curve in
runs/kcurve (supplement Figure S1) is biased low because its K=1 point is
seed 0, the best of all twelve members.  Reasoning:
paper/audit/constants_provenance.md section 1.

Two build-time guards: the shared 7pt font floor (figstyle.check_font_floor)
and the layout guard at the bottom, which fails the build if any text leaves
its stage.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse

from figstyle import (FULL, BLUE, VERM, GREY, INK, MUTED, GREY_L, GREY_XL,
                      FC_BLUE, FC_VERM, FC_GREY, rbox, arrow, cell_set_motif,
                      SET_OFFS_5, blob, save)

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- canvas -----------------------------------------------------------------
# The page-fitting pass needs height back, so this figure has been re-laid-out
# twice: 7.000 x 4.013 in -> 7.000 x 3.080 in (-23%), and now -> 7.000 x 2.590 in
# (-35% against the original).  Round 3 paid for bringing the two results TABLES
# back into the body.  What shrank: both schematic loss-surface panels, the cell
# clouds, the header-to-content padding, the body linespacing (1.34 -> 1.22 --
# the 7 pt FONT floor is untouched, only the leading), and the in-panel prose,
# which is cut to the minimum that carries the claim because the paper's text
# carries the detail.  All five stages are kept -- none is dropped.
DX, DY = 150.0, 50.0
FW = FULL
FH = FW * DY / DX                     # 2.590 in
UPT = FW / DX * 72.0                  # points per data unit == 3.36
assert FH <= 2.34 + 1e-9, f"fig1 is {FH:.3f} in tall; the budget is 2.34 in"

FS_HEAD = 7.6
FS_SUB = 7.0
FS_BODY = 7.0
FS_MATH = 7.3
FS_TINY = 7.0
LSP = 1.22                            # leading, not size: the 7 pt floor holds

fig = plt.figure(figsize=(FW, FH), layout=None)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, DX)
ax.set_ylim(0, DY)
ax.axis("off")
rng = np.random.default_rng(11)

# ---- the five stages --------------------------------------------------------
W = [24.5, 26.0, 25.5, 38.2, 25.0]          # sums to 139.2
GAP = 2.2
_x = (DX - (sum(W) + (len(W) - 1) * GAP)) / 2
CX, L, R = [], [], []
for w in W:
    CX.append(_x + w / 2)
    L.append(_x)
    R.append(_x + w)
    _x += w + GAP

BY, BH = 27.75, 52.3
TOP, BOT = BY + BH / 2, BY - BH / 2          # 53.9 / 1.6
PAD = 1.5
CT = 47.2                                    # first free y below a stage header

HEADS = ["1  DISTILL", "2  $K$ SEEDS", "3  CELL SETS",
         "4  AGGREGATE", "5  SCORE"]
SUBS = ["set-valued targets",
        "independent runs",
        "one set per model",
        "two places to average",
        "the metric sees the mean"]
ECS = [GREY_L, GREY_L, BLUE, GREY_L, GREY_L]
FILLS = ["white", "white", FC_BLUE, "white", "white"]

for i in range(5):
    rbox(ax, CX[i], BY, W[i], BH, ec=ECS[i], fc=FILLS[i], lw=0.9, r=0.02, z=1)
    ax.text(L[i] + PAD, TOP - 1.4, HEADS[i], fontsize=FS_HEAD, color=INK,
            fontweight="bold", ha="left", va="top")
    ax.text(L[i] + PAD, TOP - 4.0, SUBS[i], fontsize=FS_SUB, color=MUTED,
            ha="left", va="top", style="italic")


def txt(i, y, lines, fs=FS_BODY, color=INK, dx=PAD, ha="left", ls=LSP, **kw):
    s = lines if isinstance(lines, str) else "\n".join(lines)
    return ax.text(L[i] + dx, y, s, fontsize=fs, color=color, ha=ha, va="top",
                   linespacing=ls, **kw)


def rule(i, y, c=GREY_XL):
    ax.plot([L[i] + PAD, R[i] - PAD], [y, y], color=c, lw=0.6, zorder=4)


# ---- the shared, SCHEMATIC loss surface -------------------------------------
# Three wells in a triangle, so the centroid of the three minima falls on the
# ridge between them.  Drawn twice -- stage 2 and stage 4b -- so the reader sees
# the same surface in both places and the contrast is unmistakable.
WELLS = np.array([[0.21, 0.70], [0.50, 0.22], [0.80, 0.69]])
WAMP = np.array([1.00, 0.95, 0.92])
WSIG = 0.135
LSCAPE_CMAP = LinearSegmentedColormap.from_list("ll", ["#c2c2c2", "#ffffff"])


def _loss(u, v):
    z = 0.90 * ((u - 0.5) ** 2 + (v - 0.5) ** 2)
    for (mu, mv), a in zip(WELLS, WAMP):
        z = z - a * np.exp(-(((u - mu) ** 2 + (v - mv) ** 2) / (2 * WSIG ** 2)))
    return z


def landscape(ax, x0, y0, w, h, z=2):
    """Filled contours of the schematic loss surface, mapped onto a rect.

    Returns a mapper from unit coords to data coords, so both copies place
    their markers at the same points on the same surface.
    """
    u = np.linspace(0.02, 0.98, 150)
    Uu, Vv = np.meshgrid(u, u)
    Z = _loss(Uu, Vv)
    X, Y = x0 + Uu * w, y0 + Vv * h
    ax.contourf(X, Y, Z, levels=9, cmap=LSCAPE_CMAP, zorder=z)
    ax.contour(X, Y, Z, levels=9, colors=[GREY_L], linewidths=0.28, zorder=z + 1)
    ax.add_patch(plt.Rectangle((x0, y0), w, h, facecolor="none", edgecolor=GREY_L,
                               lw=0.6, zorder=z + 2))
    return lambda uv: np.array([x0 + uv[0] * w, y0 + uv[1] * h])


# =========================================================== 1  DISTILL ======
c = 0
rbox(ax, CX[c], 44.9, 19.0, 4.4, ec=GREY, fc=FC_GREY, lw=0.8, r=0.02, z=3)
ax.text(CX[c], 44.9, "teacher  (frozen)", fontsize=FS_TINY, color=INK,
        ha="center", va="center", zorder=4)

arrow(ax, CX[c], 42.4, CX[c], 40.4, color=VERM, lw=1.0, mut=7, z=5)
ax.text(CX[c] + 0.9, 41.4, r"$\mathcal{L}_{\mathrm{KD}}$", fontsize=FS_TINY,
        color=VERM, ha="left", va="center")

blob(ax, rng, CX[c], 37.3, 2.6, 1.15, 170, GREY, rot=-0.30, s=1.0, alpha=0.55)
ax.text(CX[c], 32.8, r"target $Y^{T}_{d}$: a SET", fontsize=FS_TINY, color=GREY,
        ha="center", va="center")

arrow(ax, CX[c], 31.0, CX[c], 29.4, color=GREY, lw=0.9, mut=7, z=5)

rbox(ax, CX[c], 25.6, 15.0, 7.0, ec=BLUE, fc="white", lw=1.0, r=0.02, z=3)
cell_set_motif(ax, CX[c], 25.6, 1.9, 1.65, SET_OFFS_5, BLUE, rad=0.42,
               node_lw=0.6, z=6)
# The claim is architecture-INDEPENDENT: the student is any set-to-set map.
ax.text(CX[c], 20.4, r"set-to-set student $G_\theta$", fontsize=FS_TINY,
        color=BLUE, ha="center", va="center")
ax.text(CX[c], 18.2, "any architecture, 3.21 M", fontsize=FS_TINY, color=MUTED,
        ha="center", va="center", style="italic")

rule(c, 16.7)
txt(c, 15.7, [r"$\hat{Y} = G_\theta(Y_{\mathrm{ctrl}},\, d)$"], fs=FS_MATH)
txt(c, 12.3, [r"$\in \mathbb{R}^{256\times G}$,  $G$ = 2000"], fs=FS_MATH)
txt(c, 8.7, ["Target and prediction",
             "are SETS, not points."], fs=FS_BODY)

# ============================================================ 2  K SEEDS =====
c = 1
to_xy = landscape(ax, L[c] + 1.3, 38.7, W[c] - 2.6, 8.5, z=2)
for uv, lab in zip(WELLS, [r"$\theta_1$", r"$\theta_2$", r"$\theta_K$"]):
    p = to_xy(uv)
    ax.scatter([p[0]], [p[1]], s=16, facecolor="white", edgecolor=BLUE, lw=1.0,
               zorder=8)
    up = uv[1] < 0.5
    ax.text(p[0], p[1] + (1.5 if up else -1.5), lab, fontsize=FS_TINY, color=BLUE,
            ha="center", va="bottom" if up else "top", zorder=9)
ax.text(R[c] - PAD, 37.8, "loss surface (schematic)", fontsize=FS_TINY,
        color=MUTED, ha="right", va="top")

rule(c, 35.0)
txt(c, 34.1, [r"$\theta_k = \arg\min_\theta \mathcal{L}(\theta;\, \xi_k)$"],
    fs=FS_MATH)
txt(c, 30.7, [r"$k = 1 \ldots K$;  $\xi_k$ = seed"], fs=FS_TINY, color=MUTED)

txt(c, 27.8, ["Same data, same loss,",
              "same architecture;",
              "only the seed differs,",
              "so basins DIFFER."], fs=FS_BODY)

rbox(ax, CX[c], 10.4, W[c] - 2.2, 10.6, ec=BLUE, fc=FC_BLUE, lw=0.8, r=0.02, z=3)
ax.text(CX[c], 13.0, "between-run variance", fontsize=FS_TINY, color=BLUE,
        ha="center", va="center", fontweight="bold", zorder=5)
# 26%: v/(c_inf+v) from the DISJOINT-POOL 1/K fit, measured not refitted (constants.json
# kcurve_unbiased_fit).  NOT the withdrawn budget's 26%, NOT the nested-prefix
# curve's 20%.
ax.text(CX[c], 8.2, "26% of the residual error;\nno per-step loss sees it",
        fontsize=FS_TINY, color=INK, ha="center", va="center", linespacing=LSP,
        zorder=5)

# ========================================================== 3  CELL SETS =====
c = 2
TRUTH = np.array([CX[c] + 0.3, 43.0])
MU_UV = np.array([[-3.6, 2.2], [3.0, 3.0], [3.4, -2.4], [-2.6, -3.0], [2.2, -0.7]])
MU = TRUTH + MU_UV * np.array([0.95, 0.42])

for j, m in enumerate(MU[:3]):
    blob(ax, rng, m[0], m[1], 2.3, 1.1, 110, BLUE, rot=0.55 * j - 0.55, s=0.8,
         alpha=0.30, z=3)
    ax.add_patch(Ellipse(tuple(m), 9.6, 4.6, angle=np.degrees(0.55 * j - 0.55),
                         facecolor="none", edgecolor=BLUE, lw=0.45, alpha=0.55,
                         ls=(0, (2.0, 1.6)), zorder=4))
for m in MU:
    ax.scatter([m[0]], [m[1]], s=13, facecolor="white", edgecolor=BLUE, lw=0.85,
               zorder=7)
ax.scatter([TRUTH[0]], [TRUTH[1]], marker="*", s=52, color=INK, zorder=9)

ax.text(L[c] + PAD, 38.2, r"$\circ$ = $\hat{\mu}_k$,   $\star$ = truth $\Delta$",
        fontsize=FS_TINY, color=INK, ha="left", va="top")

rule(c, 35.0)
txt(c, 34.1, [r"$\hat{Y}_k = G_{\theta_k}(Y_{\mathrm{ctrl}},\, d)$"], fs=FS_MATH)
txt(c, 30.7, [r"$\hat{\mu}_k = \frac{1}{n}\sum_i \hat{y}_{k,i}$"], fs=FS_MATH)

txt(c, 26.9, ["Sets overlap; their MEANS",
              r"scatter around $\Delta$ —",
              "what $K$ basins buy."], fs=FS_BODY)

rbox(ax, CX[c], 10.4, W[c] - 2.0, 10.6, ec=VERM, fc=FC_VERM, lw=0.8, r=0.02, z=3)
ax.text(CX[c], 13.0, "within-set spread is free",
        fontsize=FS_TINY, color=VERM, ha="center", va="center",
        fontweight="bold", zorder=5)
ax.text(CX[c], 8.2, "duplicating cells moves\nthe score by 0.0e+00",
        fontsize=FS_TINY, color=INK, ha="center", va="center", linespacing=LSP,
        zorder=5)

# ========================================================= 4  AGGREGATE ======
c = 3
AY, AH = 36.65, 21.1         # prediction space:  26.1 .. 47.2
BY_, BH_ = 13.15, 23.1       # weight space:       1.6 .. 24.7
rbox(ax, CX[c], AY, W[c] - 2.6, AH, ec=BLUE, fc=FC_BLUE, lw=1.0, r=0.02, z=2)
rbox(ax, CX[c], BY_, W[c] - 2.6, BH_, ec=VERM, fc=FC_VERM, lw=1.0, r=0.02, z=2)

# ---- 4a  prediction space: the sets pool, the K means collapse -------------
ax.text(L[c] + PAD + 0.5, 46.5, r"$\checkmark$  PREDICTION SPACE",
        fontsize=FS_SUB, color=BLUE, ha="left", va="top", fontweight="bold",
        zorder=6)

T2 = np.array([L[c] + 6.6, 37.4])
# The K means are drawn off-centre so BOTH markers are legible; the barycentre
# still lands well inside the dashed circle, which is the MEAN single-model
# error.  That -- not "beats every member" -- is the claim the geometry makes.
MU2 = T2 + (MU_UV + np.array([2.0, 1.8])) * np.array([0.60, 0.38])
blob(ax, rng, T2[0], T2[1], 1.4, 0.9, 210, BLUE, rot=0.2, s=0.8, alpha=0.26, z=3)
BAR = MU2.mean(axis=0)
RAD = float(np.mean(np.hypot(*(MU2 - T2).T)))
ax.add_patch(plt.Circle(tuple(T2), RAD, facecolor="none", edgecolor=GREY,
                        lw=0.55, ls=(0, (2.2, 1.8)), zorder=5))
for m in MU2:
    arrow(ax, m[0], m[1], BAR[0], BAR[1], color=BLUE, lw=0.5, mut=4, z=6,
          alpha=0.85)
    ax.scatter([m[0]], [m[1]], s=9, facecolor="white", edgecolor=BLUE, lw=0.75,
               zorder=7)
ax.scatter([T2[0]], [T2[1]], marker="*", s=34, color=INK, zorder=8)
ax.scatter([BAR[0]], [BAR[1]], s=14, marker="D", color=BLUE, lw=0, zorder=9)
ax.text(BAR[0] + 0.7, BAR[1] - 0.4, r"$\bar{\mu}$", fontsize=FS_TINY, color=BLUE,
        ha="left", va="center", zorder=9)

AXR = L[c] + 13.0
ax.text(AXR, 44.2, r"$\bar{P} = \frac{1}{K}\sum_k \hat{P}_k$", fontsize=FS_MATH,
        color=INK, ha="left", va="top", zorder=6)
ax.text(AXR, 40.7, r"$\bar{\mu} = \frac{1}{K}\sum_k \hat{\mu}_k$",
        fontsize=FS_MATH, color=INK, ha="left", va="top", zorder=6)
ax.text(AXR, 37.1, "Pooling gives a MIXTURE;\n"
        r"its 1st moment is the $W_2$" "\nbarycentre's, to 3e-05.",
        fontsize=FS_TINY, color=INK, ha="left", va="top", linespacing=LSP,
        zorder=6)
ax.text(L[c] + PAD + 0.5, 28.9, r"dashed: mean $|\hat{\mu}_k - \Delta|$;  "
        r"$\bar{\mu}$ is inside it", fontsize=FS_TINY, color=BLUE, ha="left",
        va="top", zorder=6)

# ---- 4b  weight space: the same surface, and theta-bar on the ridge ---------
ax.text(L[c] + PAD + 0.5, 24.0, r"$\times$  WEIGHT SPACE", fontsize=FS_SUB,
        color=VERM, ha="left", va="top", fontweight="bold", zorder=6)

to_xy2 = landscape(ax, L[c] + 2.0, 10.0, 9.0, 7.6, z=3)
for uv in WELLS:
    p_ = to_xy2(uv)
    ax.scatter([p_[0]], [p_[1]], s=11, facecolor="white", edgecolor=GREY, lw=0.7,
               zorder=8)
pbar = to_xy2(WELLS.mean(axis=0))
ax.scatter([pbar[0]], [pbar[1]], s=26, marker="X", color=VERM, lw=0, zorder=9)
ax.text(pbar[0] + 0.9, pbar[1] + 0.2, r"$\bar{\theta}$", fontsize=FS_TINY,
        color=VERM, ha="left", va="center", zorder=9)
ax.text(L[c] + 6.5, 9.2, "as in stage 2", fontsize=FS_TINY, color=MUTED,
        ha="center", va="top")

BXR = L[c] + 13.5
ax.text(BXR, 21.5, r"$\bar{\theta} = \frac{1}{K}\sum_k \theta_k$",
        fontsize=FS_MATH, color=INK, ha="left", va="top", zorder=6)
ax.text(BXR, 17.9, "Independently trained\nruns are not linearly\n"
        r"mode-connected: $\bar{\theta}$" "\nlands BETWEEN basins.",
        fontsize=FS_TINY, color=INK, ha="left", va="top", linespacing=LSP,
        zorder=6)
ax.text(L[c] + PAD + 0.5, 6.4, "Diversity DESTROYED, not pooled.",
        fontsize=FS_TINY, color=VERM, ha="left", va="top", fontweight="bold",
        zorder=6)
ax.text(L[c] + PAD + 0.5, 3.9, "schematic; measured on CIFAR-100",
        fontsize=FS_TINY, color=MUTED, ha="left", va="top", zorder=6)

# ============================================================= 5  SCORE ======
c = 4
sx, sy = L[c] + 6.0, 41.4
blob(ax, rng, sx, sy, 1.8, 1.0, 180, BLUE, rot=0.35, s=0.9, alpha=0.45, z=3)
ax.add_patch(Ellipse((sx, sy), 8.2, 5.0, facecolor="none",
                     edgecolor=GREY, lw=0.6, ls=(0, (2.2, 1.8)), zorder=5))
ax.scatter([sx], [sy], marker="+", s=26, color=INK, lw=1.0, zorder=8)
ax.plot([sx - 3.6, sx + 0.4], [sy + 3.0, sy - 3.0], color=VERM, lw=1.1, zorder=9)

arrow(ax, sx + 4.6, sy, sx + 6.6, sy, color=INK, lw=1.0, mut=7, z=6)
ax.text(sx + 5.6, sy + 0.5, "mean", fontsize=FS_TINY, color=INK, ha="center",
        va="bottom")

hx = sx + 7.4 + np.arange(9) * 0.70
hh = np.array([1.7, -0.7, 2.2, 0.5, -1.4, 1.0, 1.9, -0.4, 0.8])
for xx, hv in zip(hx, hh):
    ax.plot([xx, xx], [sy, sy + hv], color=BLUE, lw=1.0, solid_capstyle="butt",
            zorder=6)
ax.plot([hx[0] - 0.5, hx[-1] + 0.5], [sy, sy], color=INK, lw=0.6, zorder=6)
ax.text((hx[0] + hx[-1]) / 2, 44.4, r"$\hat{\Delta}$ per gene", fontsize=FS_TINY,
        color=BLUE, ha="center", va="bottom")

ax.text(L[c] + PAD, 36.6, "2nd moment discarded", fontsize=FS_TINY, color=VERM,
        ha="left", va="top", fontweight="bold")

rule(c, 33.8)
txt(c, 32.9, [r"$\hat{\Delta} = \bar{\mu} - \mu_{\mathrm{ctrl}}$"], fs=FS_MATH)
txt(c, 29.5, [r"$\mathrm{pearson\_delta} =$"], fs=FS_MATH)
txt(c, 26.1, [r"$\mathrm{corr}_g(\hat{\Delta},\, \Delta)$"], fs=FS_MATH,
    dx=PAD + 2.2)

txt(c, 22.4, ["One correlation across",
              "the $G$ genes reads only",
              "the FIRST MOMENT, so",
              "pooling can help only",
              "by moving the mean."], fs=FS_BODY, ls=1.16)

rbox(ax, CX[c], 5.8, W[c] - 2.0, 8.4, ec=BLUE, fc="white", lw=1.0, r=0.02, z=6)
ax.text(CX[c], 8.0, r"$+0.0179$", fontsize=9.6, color=BLUE, ha="center",
        va="center", fontweight="bold", zorder=7)
ax.text(CX[c], 4.1, "$K$=5 vs $K$=1,  70/70\nCI [+0.0152, +0.0205]",
        fontsize=FS_TINY, color=INK, ha="center", va="center", linespacing=LSP,
        zorder=7)

# ---- stage-to-stage arrows --------------------------------------------------
for i in (0, 1):
    arrow(ax, R[i] + 0.2, BY, L[i + 1] - 0.2, BY, color=INK, lw=1.2, mut=8, z=10)
# stage 3 FORKS: the same K sets go to prediction space and to weight space
arrow(ax, R[2] + 0.2, BY + 2.6, L[3] - 0.2, AY + 1.2, color=BLUE, lw=1.2, mut=8,
      z=10, conn="arc3,rad=-0.16")
arrow(ax, R[2] + 0.2, BY - 2.6, L[3] - 0.2, BY_ + 3.4, color=VERM, lw=1.2, mut=8,
      z=10, conn="arc3,rad=0.16")
# only the prediction-space branch reaches the metric
arrow(ax, R[3] + 0.2, AY - 1.2, L[4] - 0.2, 41.4, color=BLUE, lw=1.2, mut=8,
      z=10, conn="arc3,rad=0.10")

# ---- layout guard: no text may leave its stage ------------------------------
fig.canvas.draw()
inv = ax.transData.inverted()
bad = []
for t in ax.texts:
    bb = t.get_window_extent(fig.canvas.get_renderer())
    (xa, ya), (xb, yb) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
    for i in range(5):
        if L[i] - 1.2 <= (xa + xb) / 2 <= R[i] + 1.2:
            if xa < L[i] - 0.30 or xb > R[i] + 0.30 or ya < BOT - 0.30 or yb > TOP + 0.30:
                bad.append((HEADS[i], repr(t.get_text())[:46],
                            f"L{xa - L[i]:+.2f} R{xb - R[i]:+.2f} "
                            f"B{ya - BOT:+.2f} T{yb - TOP:+.2f}"))
            break
if bad:
    print("  LAYOUT OVERFLOW (negative L / positive R / negative B / positive T):")
    for b in bad:
        print("   ", b)
    raise SystemExit("fig1: text leaves its stage -- shorten the lines above")
print("  layout guard: all text inside its stage")
print(f"  canvas {FW:.3f} x {FH:.3f} in   ({UPT:.2f} pt per data unit)")

save(fig, "fig1_method", HERE)
