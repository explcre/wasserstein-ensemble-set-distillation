"""Well-calibrated perturbation metrics — Mejia/Miller/Leblanc/Bo Wang/Swain/de Lima Camillo,
"Diversity by Design / Needles in the Haystack", ICML 2025, arXiv:2506.22641.

Thin wrapper that USES THE AUTHORS' OWN metric code (repos/ICML2025_pertmodel_metrics/analyses/common.py):
  - `wmse` and `r2_score_on_deltas` are imported VERBATIM from their module (not reimplemented).
  - `deg_weights` reproduces their WMSE-weight normalization, which in their code lives INLINE inside
    initialize_analysis() (common.py: abs(scores) -> min-max to [0,1] -> nan_to_num(0) -> square). It is not a
    standalone function there, so it is copied faithfully here with line attribution.
  - `mu_all` implements the paper's control-bias fix: reference deltas to mu_all (mean of per-pert means),
    NOT the control.

CONVENTION WARNING (audited 2026-07-13, `experiments/tests/test_metric_and_models.py`). The paper's Eq. (6)
subtracts ONE shared reference from BOTH sides: Delta = mu_p - mu_all and Delta_hat = muhat_p - mu_all, with
mu_all computed from REAL cells. Our experiment scripts (m5.self_referenced_deltas, m2d, m3, m4,
linear_vs_state) instead reference EACH PREDICTOR to ITS OWN mu_all. That is a deliberate deviation -- it
removes the constant frame offset that otherwise charges STATE R2_w = -20.8 -- and it is safe (the tests show
no mode-collapsed or direction-free predictor can score above the mean baseline under it, and it uses zero
information about the ground truth). But it is NOT the published metric: our R2_w is invariant to a constant
per-gene bias in a predictor and the published one is not, so our numbers are NOT comparable, gene for gene,
with numbers computed under Eq. (6).
"""
from __future__ import annotations
import os, sys
import numpy as np

_CANON = os.environ.get("SCD_REPO", ".") + "/repos/ICML2025_pertmodel_metrics/analyses"
_LOCAL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "repos/ICML2025_pertmodel_metrics/analyses")
for _p in (_LOCAL, _CANON):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
try:
    from common import wmse, r2_score_on_deltas  # noqa: E402  (authors' EXACT functions)
except ModuleNotFoundError as _e:  # the authors' repo is VENDORED, not pip-installable, and is not in git
    # DEFERRED, NOT SUBSTITUTED. `wmse` / `r2_score_on_deltas` are the paper's own functions and must never be
    # reimplemented (module docstring). But they are reached ONLY through r2_w / wmse_metric, i.e. the R2_w
    # metric path (m5_fair_distillation:801-802) -- while m7_fewshot_distill.py imports this module only
    # transitively (m5 -> here) and computes cell-eval `pearson_delta`, never R2_w. Raising at import time
    # therefore blocks every distillation arm over a dependency none of them use. So: bind a raiser instead of
    # a substitute -- any caller that actually wants R2_w still fails loudly, naming what to vendor, and no
    # number anywhere changes. Drop `repos/ICML2025_pertmodel_metrics` in place and the real functions load.
    _WHY = (f"{_e}. The ICML'25 well-calibrated-metric functions live in the AUTHORS' vendored repo, which is "
            f"not in this checkout. Vendor it at {_LOCAL} (or {_CANON}) -- do NOT reimplement wmse / "
            f"r2_score_on_deltas: the module contract is that they are the authors' verbatim code.")

    def wmse(*_a, **_k):                # noqa: D103
        raise ModuleNotFoundError(_WHY)

    def r2_score_on_deltas(*_a, **_k):  # noqa: D103
        raise ModuleNotFoundError(_WHY)


def deg_weights(scores) -> np.ndarray:
    """DEG weights per the paper (common.py, inside initialize_analysis, the vsrest block):
    abs(scores) -> min-max normalize to [0,1] -> nan->0 -> square. `scores` = per-gene DE score for ONE
    perturbation (their `scores_df_vsrest[pert]`, i.e. scanpy rank_genes_groups vs-rest t-scores).

    LATENT NaN HAZARD, kept deliberately (tests/test_eval_wellcalibrated.py pins it as "faithful to authors").
    np.min/np.max PROPAGATE a NaN, so ONE NaN DE score makes mn = mx = NaN, `mx == mn` False, and EVERY weight
    NaN -> 0 -- an all-zero weight vector, not just a zeroed gene. Downstream, r2_w then raises
    ZeroDivisionError("Weights sum to zero"), so it FAILS LOUDLY rather than corrupting a median -- which is
    why it is safe to leave faithful. Nothing in this repo triggers it today anyway (m5/m3/m4 pre-clean with
    `np.nan_to_num(vsrest_t(...), nan=0.0)`; linear_vs_state's `_welch_t` clamps its variances so `se` is
    finite). Any NEW caller passing raw DE scores must nan_to_num first."""
    abs_scores = np.abs(np.asarray(scores, dtype=float))
    mn, mx = np.min(abs_scores), np.max(abs_scores)
    if mx == mn:
        w = np.zeros_like(abs_scores) if mx == 0 else np.ones_like(abs_scores)
    else:
        w = (abs_scores - mn) / (mx - mn)
    w = np.nan_to_num(w, nan=0.0)
    return np.square(w)


def r2_w(delta_true, delta_pred, weights) -> float:
    """Weighted delta-R^2 (the paper's R2_w) via the authors' r2_score_on_deltas
    (= sklearn r2_score with sample_weight). delta_* are per-gene delta vectors for one perturbation."""
    return r2_score_on_deltas(np.asarray(delta_true, dtype=float),
                              np.asarray(delta_pred, dtype=float),
                              weights=np.asarray(weights, dtype=float))


def mu_all(pert_means) -> np.ndarray:
    """Reference profile = mean of per-perturbation means (the paper's mu_all; replaces the control mean to
    remove control bias). `pert_means` = iterable of per-gene mean vectors, one per perturbation."""
    return np.mean(np.stack([np.asarray(m, dtype=float) for m in pert_means]), axis=0)


def wmse_metric(true_profile, pred_profile, weights) -> float:
    """Weighted MSE via the authors' `wmse` (weights are internally L1-normalized by their code)."""
    return float(wmse(true_profile, pred_profile, weights))
