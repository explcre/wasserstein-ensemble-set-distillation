"""Distributional metric suite for single-cell perturbation distillation kill-tests.

Every metric here answers one axis of the program (see ../RECOMMENDATION.md):
  * MEAN axis (a mean-regressor can win) -> `de_overlap`, `de_sign_accuracy`, `pearson_delta`, `mean_l2`
  * JOINT-STRUCTURE axis (mode-collapse floor; a mean+noise baseline must FAIL) ->
      `energy_distance`, `mmd_rbf`, `c2st_auc`, `cov_bures` (cov-2-Wasserstein)
  * HETEROGENEITY axis -> `subpop_recall`, `spread_ratio`

All operate on point clouds X (n_pred, d) vs Y (n_true, d) in a shared latent (PCA) space,
except the DE metrics which take gene-space mean shifts. Pure numpy/scipy/torch — no geomloss
dependency (energy distance implemented directly), so it runs in the `NT` env unchanged.
"""
from __future__ import annotations
import numpy as np
from scipy import linalg
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score


# ----------------------------------------------------------------------------- #
#  JOINT-STRUCTURE / mode-collapse-floor metrics
# ----------------------------------------------------------------------------- #
def _pairwise_sqdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances between rows of A (n,d) and B (m,d) -> (n,m)."""
    a2 = (A * A).sum(1)[:, None]
    b2 = (B * B).sum(1)[None, :]
    return np.maximum(a2 + b2 - 2.0 * A @ B.T, 0.0)


def energy_distance(X: np.ndarray, Y: np.ndarray) -> float:
    """Szekely-Rizzo energy distance E = 2 E||X-Y|| - E||X-X'|| - E||Y-Y'||.

    Equals MMD^2 with the negative-Euclidean kernel (Sejdinovic 2013); this is the
    set-level object STATE/X-Cell train under. 0 iff the two samples share a law.
    """
    dxy = np.sqrt(_pairwise_sqdist(X, Y) + 1e-12).mean()
    dxx = np.sqrt(_pairwise_sqdist(X, X) + 1e-12).mean()
    dyy = np.sqrt(_pairwise_sqdist(Y, Y) + 1e-12).mean()
    return float(2.0 * dxy - dxx - dyy)


def energy_distance_unbiased(X: np.ndarray, Y: np.ndarray) -> float:
    """UNBIASED (U-statistic) energy distance: within-set terms EXCLUDE self-distances.

    `energy_distance` above is the V-statistic: it averages the full n x n matrix, whose zero diagonal
    drags E||x-x'|| down by a factor (1-1/n), so E_hat carries a POSITIVE bias ~ (Exx/n + Eyy/m). Because
    that bias scales like 1/n, comparing a full-size measurement against `energy_floor` (which splits the
    true cloud into HALVES, so ~2x the bias) makes the "excess" spuriously NEGATIVE -- the spurious
    "below the true-vs-true floor" effect. The U-statistic below is unbiased for every n:
    E(X,Y) -> 0 in expectation when X and Y share a law, so no floor subtraction is needed.
    See Bińkowski et al., ICLR 2018 (KID) for the same fix applied to MMD.
    """
    n, m = len(X), len(Y)
    if n < 2 or m < 2:
        return float("nan")
    dxy = np.sqrt(_pairwise_sqdist(X, Y) + 1e-12).mean()
    dxx = np.sqrt(_pairwise_sqdist(X, X) + 1e-12)
    dyy = np.sqrt(_pairwise_sqdist(Y, Y) + 1e-12)
    exx = (dxx.sum() - np.trace(dxx)) / (n * (n - 1))
    eyy = (dyy.sum() - np.trace(dyy)) / (m * (m - 1))
    return float(2.0 * dxy - exx - eyy)


def mmd_rbf(X: np.ndarray, Y: np.ndarray, gamma: float | None = None) -> float:
    """Squared MMD with an RBF kernel; gamma defaults to the median-heuristic bandwidth."""
    if gamma is None:
        d2 = _pairwise_sqdist(X, Y)
        med = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
        gamma = 1.0 / (med + 1e-12)
    kxy = np.exp(-gamma * _pairwise_sqdist(X, Y)).mean()
    kxx = np.exp(-gamma * _pairwise_sqdist(X, X)).mean()
    kyy = np.exp(-gamma * _pairwise_sqdist(Y, Y)).mean()
    return float(kxx + kyy - 2.0 * kxy)


def c2st_auc(X: np.ndarray, Y: np.ndarray, seed: int = 0) -> float:
    """Classifier two-sample test AUC with a NONLINEAR classifier (gradient boosting).

    ~0.5 => indistinguishable (predicted matches the true post-perturbation distribution);
    ->1.0 => detectable difference (mean collapse, wrong covariance, non-Gaussian mismatch).
    A nonlinear classifier is required so the test sees higher-moment / multimodal structure a
    linear probe misses; a tiny jitter guards degenerate (zero-variance) predicted clouds so an
    all-identical "mean_perfect" cloud reads as trivially separable (AUC->1), not a CV artifact.
    Held-out AUC via stratified 3-fold to avoid train-on-test optimism.
    """
    rng = np.random.default_rng(seed)
    n = min(len(X), len(Y))
    if n < 20:
        return float("nan")
    Xi = X[rng.choice(len(X), n, replace=False)].astype(np.float64)
    Yi = Y[rng.choice(len(Y), n, replace=False)].astype(np.float64)
    # jitter to de-degenerate zero-variance clouds (scale = 1e-3 of the pooled per-dim std)
    scale = 1e-3 * (np.vstack([Xi, Yi]).std(0, keepdims=True) + 1e-9)
    Xi = Xi + rng.normal(size=Xi.shape) * scale
    Yi = Yi + rng.normal(size=Yi.shape) * scale
    Z = np.vstack([Xi, Yi]); lab = np.r_[np.zeros(n), np.ones(n)]
    aucs = []
    for tr, te in StratifiedKFold(3, shuffle=True, random_state=seed).split(Z, lab):
        clf = HistGradientBoostingClassifier(max_iter=150, max_depth=4, random_state=seed)
        clf.fit(Z[tr], lab[tr])
        p = clf.predict_proba(Z[te])[:, 1]
        aucs.append(roc_auc_score(lab[te], p))
    return float(np.mean(aucs))


def energy_floor(Y: np.ndarray, seed: int = 0) -> float:
    """Finite-sample energy-distance FLOOR: split the TRUE cloud in half and measure E(Y1,Y2).

    This is the irreducible energy any perfect predictor pays at this sample size; a student's
    energy is only meaningful RELATIVE to this floor. Reported alongside every energy_distance.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(Y)); h = len(Y) // 2
    if h < 5:
        return float("nan")
    return energy_distance(Y[idx[:h]], Y[idx[h:2 * h]])


def cov_bures(X: np.ndarray, Y: np.ndarray) -> float:
    """Bures / covariance-2-Wasserstein distance between the two point clouds' covariances.

    W2^2 between two zero-mean Gaussians reduces to the Bures metric on covariances:
      B(S1,S2) = tr(S1 + S2 - 2 (S1^{1/2} S2 S1^{1/2})^{1/2}).
    Captures whether the student preserves the SPREAD/covariance (heterogeneity), a
    second-moment object a mean-regressor cannot match. Returns sqrt(max(B,0)).
    """
    S1 = np.cov(X, rowvar=False)
    S2 = np.cov(Y, rowvar=False)
    s1sqrt = linalg.sqrtm(S1)
    inner = s1sqrt @ S2 @ s1sqrt
    inner = linalg.sqrtm(inner)
    if np.iscomplexobj(inner):
        inner = inner.real
    b = np.trace(S1) + np.trace(S2) - 2.0 * np.trace(inner)
    return float(np.sqrt(max(b, 0.0)))


def spread_ratio(X: np.ndarray, Y: np.ndarray) -> float:
    """Ratio of total variance (trace of covariance): pred spread / true spread.

    <1 => the predictor UNDER-disperses (mode collapse); the required-to-fail anisotropic
    over-dispersion control targets this. 1.0 is ideal.
    """
    vx = np.trace(np.cov(X, rowvar=False))
    vy = np.trace(np.cov(Y, rowvar=False))
    return float(vx / (vy + 1e-12))


# ----------------------------------------------------------------------------- #
#  MEAN-axis metrics (a mean-regressor can win these -> "we-do-not-lose", never headline)
# ----------------------------------------------------------------------------- #
def de_metrics(delta_pred: np.ndarray, delta_true: np.ndarray, k: int = 50) -> dict:
    """Differential-expression agreement between predicted and true mean shifts (gene space).

    delta_* : per-gene mean log-fold-change (perturbed_mean - control_mean), shape (n_genes,).
    Returns DE-sign accuracy and top-k DE-gene overlap on the true top-k |delta| genes,
    plus Pearson of the delta vectors. These are MEAN statistics by construction.
    """
    true_top = np.argsort(-np.abs(delta_true))[:k]
    pred_top = np.argsort(-np.abs(delta_pred))[:k]
    de_overlap = len(set(true_top) & set(pred_top)) / float(k)
    sign_acc = float((np.sign(delta_pred[true_top]) == np.sign(delta_true[true_top])).mean())
    if delta_pred.std() < 1e-9 or delta_true.std() < 1e-9:
        pear = 0.0
    else:
        pear = float(np.corrcoef(delta_pred, delta_true)[0, 1])
    return {"de_overlap_topk": de_overlap, "de_sign_acc_topk": sign_acc, "pearson_delta": pear}


def mean_l2(X: np.ndarray, Y: np.ndarray) -> float:
    """L2 between the two clouds' means (the pure mean-matching axis)."""
    return float(np.linalg.norm(X.mean(0) - Y.mean(0)))


# ----------------------------------------------------------------------------- #
#  Aggregate battery
# ----------------------------------------------------------------------------- #
def full_battery(X_pred: np.ndarray, Y_true: np.ndarray) -> dict:
    """Compute the joint-structure + heterogeneity + mean battery on latent point clouds.

    `energy_floor` is the true-vs-true finite-sample floor; `energy_excess` = energy_distance -
    floor is the honest headline (0 == matches the true distribution to sampling noise).
    """
    ed = energy_distance(X_pred, Y_true)
    fl = energy_floor(Y_true)
    # UNBIASED headline. `energy_excess = ed - fl` compares a FULL-n biased V-statistic against a floor
    # estimated on HALVES (~2x the bias), so it goes spuriously NEGATIVE -- the "below the true-vs-true
    # floor" artifact documented at the top of this file. The U-statistic is unbiased at every n, so its
    # true-vs-true value is ~0 and NO floor subtraction is needed: `energy_unbiased` IS the excess.
    # Use energy_unbiased as the headline; the biased pair is kept only for continuity with older runs.
    eu = energy_distance_unbiased(X_pred, Y_true)
    return {
        "energy_distance": ed,                               # biased V-stat (legacy, do not headline)
        "energy_floor": fl,                                  # floor for the biased stat (legacy)
        "energy_excess": ed - fl,                            # LEGACY headline -- spuriously negative
        "energy_unbiased": eu,                               # HEADLINE: 0 == indistinguishable, >0 == worse
        "mmd_rbf": mmd_rbf(X_pred, Y_true),                  # joint
        "c2st_auc": c2st_auc(X_pred, Y_true),                # mode-collapse floor (nonlinear)
        "cov_bures": cov_bures(X_pred, Y_true),              # heterogeneity (2nd moment)
        "spread_ratio": spread_ratio(X_pred, Y_true),        # under-dispersion probe
        "mean_l2": mean_l2(X_pred, Y_true),                  # mean axis
    }
