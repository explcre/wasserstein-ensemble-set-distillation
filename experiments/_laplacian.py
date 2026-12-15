"""§laplacian -- gene co-expression MANIFOLD graph-Laplacian smoothness regularizer (design/gene_manifold_laplacian.md).

The SHARED, dependency-light (numpy-only) math imported VERBATIM by BOTH the pre-GPU spectral gate
(`experiments/_laplacian_gate.py`) and the m7 arm (`experiments/m7_fewshot_distill.py::build_gene_laplacian`), so
the graph the gate VALIDATES and the graph the student is REGULARIZED on are built by the IDENTICAL code (DRY + a
test can pin the arm's L / Dirichlet energy against this oracle).

THE MECHANISM (design §The idea). WKD-F treats genes as INDEPENDENT (a diagonal Gaussian). But co-regulated genes
move together: a true perturbation delta is SMOOTH on the gene-gene co-expression graph. Build the graph G from a
symmetric k-NN on the gene-gene correlation of CONTROL+TRAIN cells (the firewall -- eval cells never enter), take
its Laplacian L = D - W (or the normalized L_sym = I - D^-1/2 W D^-1/2), and add a Dirichlet-energy smoothness
penalty on the student's per-pert mean-delta:

    L_total = WKD-F(mean, std)  +  lambda * delta^T L delta,     delta = student per-pert mean-delta.

delta^T L delta = sum_{ij} W_ij (delta_i - delta_j)^2 (combinatorial L) is the graph DIRICHLET ENERGY: SMALL when
co-expressed genes (high W_ij) share similar delta values (smooth) and LARGE for a high-frequency delta. This is a
FUNCTION-SPACE prior (Belkin-Niyogi-Sindhwani 2006 manifold regularization; Shuman et al. 2013 graph signal
processing; Coifman-Lafon diffusion geometry), a DIFFERENT mechanism from target-cleaning: §corr-teacher-GPU-RESULT
showed the small student SELF-DENOISES the target, so target-quality levers do not transfer -- but a prior on the
student's OUTPUT FUNCTION does not go through the target and could still shape the hypothesis toward generalization.
"""
from __future__ import annotations

import numpy as np


def gene_correlation(X, eps: float = 1e-8):
    """Per-gene Pearson correlation matrix (G, G) over the cells of `X` (n_cells, G). float64 for stability.

    A zero-variance gene (constant across cells) gets a 0 off-diagonal (it correlates with nothing) and a 1 on the
    diagonal -- it becomes an isolated node in the graph rather than dividing by zero. Symmetric by construction."""
    X = np.asarray(X, dtype=np.float64)
    Xc = X - X.mean(0, keepdims=True)
    ss = np.sqrt((Xc * Xc).sum(0))                      # (G,) un-normalized column norm = sqrt(sum of squares)
    denom = np.outer(ss, ss)
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.where(denom > eps, (Xc.T @ Xc) / np.where(denom > eps, denom, 1.0), 0.0)
    np.fill_diagonal(C, 1.0)
    return 0.5 * (C + C.T)                              # symmetrize away any float asymmetry


def knn_graph(C, k: int):
    """Symmetric k-NN adjacency (G, G) from a gene-gene correlation matrix `C`. Each gene is connected to its `k`
    most-CORRELATED other genes, edge weight = the (nonneg-clipped) correlation. Symmetrized by MAX (an undirected
    edge exists if EITHER endpoint lists the other), so W = W^T >= 0 and W is a valid graph. No self-loops.

    Correlation is the similarity (higher = more co-expressed); anti-correlated pairs (corr < 0) get NO edge (the
    clip), so the Dirichlet energy penalizes disagreement only between genes the data says move TOGETHER."""
    C = np.array(C, dtype=np.float64, copy=True)
    G = C.shape[0]
    if not 1 <= k <= G - 1:
        raise ValueError(f"knn_graph: need 1 <= k <= G-1 (G={G}), got k={k}")
    np.fill_diagonal(C, -np.inf)                        # exclude self from every gene's neighbor ranking
    nn = np.argpartition(-C, kth=k - 1, axis=1)[:, :k]  # indices of the k largest correlations per row (gene)
    W = np.zeros((G, G))
    rows = np.repeat(np.arange(G), k)
    cols = nn.reshape(-1)
    W[rows, cols] = np.clip(C[rows, cols], 0.0, None)   # nonneg weights (anti-correlated -> weight 0 -> no edge)
    W = np.maximum(W, W.T)                              # symmetric UNION of the two directed k-NN sets
    np.fill_diagonal(W, 0.0)
    return W


def graph_laplacian(W, normalized: bool = True, eps: float = 1e-8):
    """Graph Laplacian of a symmetric nonneg adjacency `W` (G, G).

    normalized=True (DEFAULT) -> L_sym = I - D^-1/2 W D^-1/2, eigenvalues in [0, 2], robust to genes of very
        different degree (the shared "loud" genes do not dominate the spectrum). Isolated nodes (degree 0) get a
        clean unit diagonal and no edges.
    normalized=False           -> the combinatorial L = D - W, whose quadratic form is exactly
        sum_{ij} W_ij (x_i - x_j)^2 (the textbook Dirichlet energy)."""
    W = np.asarray(W, dtype=np.float64)
    d = W.sum(1)
    if not normalized:
        return np.diag(d) - W
    dinv2 = np.zeros_like(d)                            # isolated node (degree 0) -> 0 (no div-by-zero warning)
    m = d > eps
    dinv2[m] = 1.0 / np.sqrt(d[m])
    L = np.eye(W.shape[0]) - (dinv2[:, None] * W * dinv2[None, :])
    return 0.5 * (L + L.T)                              # symmetrize away float asymmetry (eigh assumes exact sym)


def gene_graph_laplacian(X, k: int = 15, normalized: bool = True):
    """CONVENIENCE: cells `X` (n_cells, G) -> gene-gene correlation -> symmetric k-NN graph -> Laplacian L (G, G).

    THE ONE function m7 and the gate both call, so the graph the student is regularized on IS the graph the gate
    validated. `X` MUST be CONTROL+TRAIN cells only (the firewall; the caller asserts it)."""
    return graph_laplacian(knn_graph(gene_correlation(X), k), normalized=normalized)


def dirichlet_energy(delta, L):
    """The graph Dirichlet energy delta^T L delta of a signal `delta` (G,) on Laplacian `L` (G, G) -- the EXACT
    quantity the regularizer penalizes, and the numpy ORACLE the torch trainer leg is pinned against. float64."""
    delta = np.asarray(delta, dtype=np.float64)
    return float(delta @ (np.asarray(L, dtype=np.float64) @ delta))


def rayleigh_quotient(delta, L, eps: float = 1e-12):
    """Normalized Dirichlet energy delta^T L delta / (delta^T delta) -- the scale-free SMOOTHNESS of `delta` on `L`
    (its graph-frequency Rayleigh quotient). SMALL = smooth (signal energy in the low-frequency eigenvectors),
    LARGE = rough. The gate's primary statistic: real deltas smooth (low R) vs a gene-permuted null (R ~ the mean
    eigenvalue). Returns 0.0 for a ~zero signal (no direction to score), matching `pearson_delta_1`'s dead-signal 0."""
    delta = np.asarray(delta, dtype=np.float64)
    nrm = float(delta @ delta)
    return dirichlet_energy(delta, L) / nrm if nrm > eps else 0.0


def tikhonov_smooth(delta, L, lam: float):
    """Graph Tikhonov smoother argmin_x ||x - delta||^2 + lam * x^T L x = (I + lam L)^-1 delta -- the MAP estimate
    under the Gaussian smoothness prior exp(-lam x^T L x), i.e. EXACTLY the smoothing the regularizer implies at
    weight `lam`. A low-pass graph filter (eigenvalues 1/(1+lam*mu) in (0,1]): the smooth/DC part is preserved, the
    high-frequency part shrunk. The gate uses it for the carrier-preservation check (does smoothing at a candidate
    lam BLUR the high-|delta| correlation carriers?). Accepts a (G,) vector or a (P, G) stack (each row smoothed)."""
    delta = np.asarray(delta, dtype=np.float64)
    A = np.eye(L.shape[0]) + float(lam) * np.asarray(L, dtype=np.float64)
    if delta.ndim == 1:
        return np.linalg.solve(A, delta)
    return np.linalg.solve(A, delta.T).T                # A symmetric => solves (I+lam L) x = delta per row
