"""Shared style, palette and block-diagram helpers for the AAAI-2027 figures.

Palette and the rbox/arrow/cell_set_motif helpers are carried over from
report/make_fig_method.py so this paper's figures read as one system with the
existing report figures.

The Okabe-Ito subset in use here was re-checked with the dataviz skill's six
computable checks (all-pairs, light mode, white surface):
    worst CVD dE 11.0  |  worst normal-vision dE 18.7  |  all >= 3:1 contrast
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

# ---- Okabe-Ito, as in report/make_fig_method.py ----------------------------
BLUE = "#0072B2"    # our method / the student
VERM = "#D55E00"    # the WKD-F baseline, and losses
GREEN = "#009E73"   # third categorical slot
GREY = "#5A5A5A"
INK = "#1a1a1a"
MUTED = "#6b6b6b"
GREY_L = "#c6c6c6"
GREY_XL = "#e8e8e8"
FC_BLUE = "#e8f2f8"
FC_VERM = "#fdf0e8"
FC_GREY = "#f2f2f2"
CONTAINER = "#f4f6f8"

# AAAI 2027: \textwidth 7.0in, \columnsep 0.375in  =>  \columnwidth 3.3125in
COL, FULL = 3.3125, 7.0

RC = {
    "font.family": "serif",
    # Nimbus Roman is metrically compatible with Times, which AAAI uses.
    "font.serif": ["Nimbus Roman", "Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.6, "ytick.major.size": 2.6,
    "lines.linewidth": 1.4,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "legend.handletextpad": 0.55,
    "legend.labelspacing": 0.35,
    "legend.borderpad": 0.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
    # NOT "tight": every figure is emitted at EXACTLY its declared figsize, so
    # \includegraphics[width=\columnwidth] / [width=\textwidth] scales by 1.00
    # and the 7pt font floor is what actually prints.
    "savefig.bbox": None,
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.015,
    "figure.constrained_layout.w_pad": 0.015,
    "figure.constrained_layout.hspace": 0.02,
    "figure.constrained_layout.wspace": 0.02,
    "pdf.fonttype": 42,     # embed TrueType; AAAI forbids Type-3
    "ps.fonttype": 42,
    "svg.fonttype": "none",  # keep <text> editable in the .svg source
}
plt.rcParams.update(RC)


MIN_PT = 7.0        # the submission's floor: no text below 7pt at final size


def check_font_floor(fig, stem):
    """Fail the build if any text would print below MIN_PT.

    The figures are authored at their final \includegraphics size (no LaTeX
    scaling), so a matplotlib point IS an on-page point.
    """
    small = []
    for a in fig.findobj(match=lambda o: hasattr(o, "get_fontsize")):
        try:
            fs = a.get_fontsize()
        except Exception:
            continue
        txt = getattr(a, "get_text", lambda: "")()
        if fs < MIN_PT - 1e-9 and str(txt).strip():
            small.append((round(fs, 2), repr(str(txt))[:46]))
    if small:
        print(f"  FONT FLOOR VIOLATION in {stem} (min {MIN_PT}pt):")
        for v in sorted(set(small)):
            print("   ", v)
        raise SystemExit(f"{stem}: text below {MIN_PT}pt")


def save(fig, stem, outdir):
    import os
    check_font_floor(fig, stem)
    for ext in ("svg", "pdf"):
        fig.savefig(os.path.join(outdir, f"{stem}.{ext}"))
    plt.close(fig)
    print(f"  wrote {stem}.svg / {stem}.pdf")


# ---- block-diagram helpers (from report/make_fig_method.py) ----------------
def rbox(ax, cx, cy, w, h, ec, fc="white", lw=1.0, r=0.03, z=2, ls="-"):
    """Rounded box centred at (cx, cy), in the host axes' data coords."""
    p = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                       boxstyle=f"round,pad=0.02,rounding_size={r * 40}",
                       linewidth=lw, edgecolor=ec, facecolor=fc,
                       linestyle=ls, zorder=z, mutation_aspect=1.0)
    ax.add_patch(p)
    return p


def arrow(ax, x0, y0, x1, y1, color=INK, lw=1.1, z=3, ls="-", style="-|>",
          mut=8, conn="arc3,rad=0.0", alpha=1.0):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style,
                        mutation_scale=mut, lw=lw, color=color, zorder=z,
                        linestyle=ls, connectionstyle=conn, alpha=alpha,
                        shrinkA=0, shrinkB=0, capstyle="round")
    ax.add_patch(a)
    return a


# Fixed "constellation" offsets -> the cells read as an unordered BAG, not a row.
SET_OFFS_5 = [(-1.02, 0.28), (-0.38, 1.02), (0.72, 0.86),
              (1.00, -0.40), (-0.60, -0.92)]


def cell_set_motif(ax, cx, cy, rx, ry, offs, color, rad=0.62, edge_lw=0.4,
                   node_lw=0.8, hi=(0, 1), z=6):
    """An unordered set of cell tokens with all-pairs attention edges -- the
    visual signature of a set transformer (permutation-equivariant, no order)."""
    P = np.array([(cx + ox * rx, cy + oy * ry) for ox, oy in offs])
    n = len(P)
    for i in range(n):
        for j in range(i + 1, n):
            emph = (i, j) == tuple(hi)
            arrow(ax, P[i, 0], P[i, 1], P[j, 0], P[j, 1], color=color,
                  lw=0.9 if emph else edge_lw, style="-", z=z - 1,
                  alpha=0.95 if emph else 0.30)
    for (x, y) in P:
        ax.add_patch(Circle((x, y), rad, facecolor="white", edgecolor=color,
                            lw=node_lw, zorder=z))
    return P


def blob(ax, rng, cx, cy, sx, sy, n, color, rot=0.0, s=1.5, alpha=0.55, z=4):
    """A small scatter cloud, used to make the set-valued prediction vivid."""
    zs = np.clip(rng.normal(0, 1, (n, 2)), -2.1, 2.1)   # no point escapes its block
    p = zs * np.array([sx, sy])
    c, s_ = np.cos(rot), np.sin(rot)
    p = p @ np.array([[c, -s_], [s_, c]])
    ax.scatter(p[:, 0] + cx, p[:, 1] + cy, s=s, color=color, lw=0, alpha=alpha,
               zorder=z, rasterized=False)
    return p + np.array([cx, cy])
