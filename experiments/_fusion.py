"""§fusion -- BIAS-AWARE TEACHER+REAL TARGET FUSION (design/bias_aware_fusion.md).

The SHARED, dependency-free (numpy-only) math for the fusion idea, imported VERBATIM by BOTH the pre-GPU gate
(`experiments/_fusion_gate.py`) and the m7 arm (`experiments/m7_fewshot_distill.py::build_fusion_shift`), so the
target the gate scores and the target the student trains on are constructed by the IDENTICAL code (DRY + a test
can pin the arm's target against this oracle).

THE MECHANISM (design §The idea). `distilled_plus_wkdf` (dps) distils the WKD-F mean leg to the CELL-COUNT pool
of teacher_cells u real_cells per TRAIN pert:

    mu_pool = (n_t*mu_teacher + n_r*mu_real) / (n_t + n_r),     n_t (300-1000) >> n_r (few)

so the abundant BIASED teacher cells drown out the few UNBIASED real cells. Model the two sources as

    real:    mu_real    = D* + eps_r,      Var(mu_real)    = s_r^2 / n_r          (UNBIASED, high variance)
    teacher: mu_teacher = D* + b + eps_t,  Var(mu_teacher) = s_t^2 / n_t          (BIASED by b, low variance)

and replace the count pool with a bias-variance-aware per-(pert,gene) fusion toward the unbiased real signal:

    mu_hat = mu_teacher + w * (mu_real - mu_teacher),        w in [0, 1] per gene.

Two principled, parameter-LIGHT choices for w (both from the per-gene variances WKD-F's std leg already needs):
  * inverse_variance_weight  -- Gauss-Markov precision weight of the two estimators (no bias term).
  * bias_aware_weight        -- James-Stein / empirical-Bayes flavour: inflate w toward 1 where the teacher/real
                                DISAGREEMENT exceeds the combined noise s.d. (teacher-bias DETECTED), keep it at
                                the inverse-variance floor where they agree within noise (no bias, variance rules).

SANITY / REDUCTION TO dps (the audit's requirement). `count_pool_weight` returns w = n_r/(n_t+n_r); feeding it to
`fuse_mean` reproduces `mu_pool` EXACTLY -- i.e. dps IS this fusion at the cell-count weight. The whole idea is
that the count weight is far too small (the real leg is unbiased and carries D*), so a variance/bias-aware weight
puts back the ground-truth signal the count pool discards. `test_fusion_reduces_to_count_pool` pins this.
"""
from __future__ import annotations

import numpy as np

FUSION_MODES = ("off", "iv", "ba", "ba_dn")   # the env-knob values; "off" => the arm never appears (byte-identical)


def _mean_se2(var, n, eps=1e-8):
    """Per-gene squared standard error of a sample MEAN: Var(mean) = sigma^2 / n. `var` is the per-gene sample
    variance (sigma^2), `n` the cell count. `eps` floors it so a zero-variance gene never divides by zero."""
    return np.asarray(var, dtype=np.float64) / max(int(n), 1) + eps


def inverse_variance_weight(var_teacher, n_teacher, var_real, n_real, eps=1e-8):
    """Per-gene inverse-variance (precision) weight on the UNBIASED real correction (design choice A).

    Optimal linear combination of two UNBIASED Gaussian estimators (Gauss-Markov): the weight on `mu_real` is its
    precision over the total precision. With se_t^2 = var_teacher/n_teacher and se_r^2 = var_real/n_real,

        w = (1/se_r^2) / (1/se_r^2 + 1/se_t^2) = se_t^2 / (se_t^2 + se_r^2)   in [0, 1] per gene.

    This is the variance-fair weight on real, which is FAR larger than the cell-count weight n_r/(n_t+n_r) because
    it depends on n only through se^2 = sigma^2/n (a much gentler dependence than the raw count ratio). Returns a
    (G,) array. NOTE: assumes the teacher is UNBIASED (no bias term); `bias_aware_weight` adds the bias correction.
    """
    se_t2 = _mean_se2(var_teacher, n_teacher, eps)
    se_r2 = _mean_se2(var_real, n_real, eps)
    return np.clip(se_t2 / (se_t2 + se_r2), 0.0, 1.0)


def bias_aware_weight(mu_teacher, mu_real, var_teacher, n_teacher, var_real, n_real, eps=1e-8):
    """Per-gene BIAS-AWARE (James-Stein flavour) weight on the real correction (design choice B).

    Where the teacher and real means DISAGREE by more than the combined noise s.d. -- a signature of teacher BIAS
    b -- trust the unbiased real (w -> 1); where they agree within noise (no detectable bias) fall back to the
    inverse-variance weight (variance rules). With the per-gene disagreement d = mu_real - mu_teacher and the
    variance of that difference noise^2 = se_t^2 + se_r^2,

        shrink = clip( (d^2 - noise^2)_+ / d^2 , 0, 1 )          (0 where d^2 <= noise^2; -> 1 as d^2 >> noise^2)
        w_ba   = clip( max(shrink, w_iv) , 0, 1 )

    (d^2 - noise^2)_+ / d^2 is the classic "signal fraction" of a noisy observation (the James-Stein/empirical-Bayes
    shrink applied to the DISAGREEMENT rather than to a mean toward zero): it estimates what share of the observed
    teacher/real gap is real bias rather than sampling noise, and hands exactly that share of the correction to the
    unbiased real leg. Flooring at `w_iv` guarantees w_ba >= w_iv everywhere (bias-awareness only ever ADDS real
    weight over the pure variance argument). Returns a (G,) array.
    """
    mu_teacher = np.asarray(mu_teacher, dtype=np.float64)
    mu_real = np.asarray(mu_real, dtype=np.float64)
    w_iv = inverse_variance_weight(var_teacher, n_teacher, var_real, n_real, eps)
    d2 = (mu_real - mu_teacher) ** 2
    noise2 = _mean_se2(var_teacher, n_teacher, eps) + _mean_se2(var_real, n_real, eps)
    shrink = np.where(d2 > eps, np.clip((d2 - noise2), 0.0, None) / np.maximum(d2, eps), 0.0)
    return np.clip(np.maximum(shrink, w_iv), 0.0, 1.0)


def count_pool_weight(n_teacher, n_real):
    """The CELL-COUNT weight w = n_r / (n_t + n_r) -- the (scalar) weight `fuse_mean` needs to reproduce dps's
    count-pooled mean EXACTLY. This exists so the reduction-to-dps sanity check is a literal one-liner: dps ==
    fuse_mean(..., count_pool_weight(n_t, n_r))."""
    return float(n_real) / float(max(int(n_teacher) + int(n_real), 1))


def fuse_mean(mu_teacher, mu_real, w):
    """The fused per-gene mean mu_hat = mu_teacher + w*(mu_real - mu_teacher). `w` is a per-gene (G,) array
    (from inverse_variance_weight/bias_aware_weight) OR a scalar (e.g. count_pool_weight). Pure; no side effects."""
    mu_teacher = np.asarray(mu_teacher, dtype=np.float64)
    mu_real = np.asarray(mu_real, dtype=np.float64)
    return mu_teacher + np.asarray(w) * (mu_real - mu_teacher)


def fusion_weight(mode, mu_teacher, mu_real, var_teacher, n_teacher, var_real, n_real, eps=1e-8):
    """Dispatch the per-gene fusion weight for a FUSION_MODE. `iv` -> inverse_variance_weight; `ba`/`ba_dn` ->
    bias_aware_weight (the low-rank denoise of mu_real in `ba_dn` is applied to the DELTA MATRIX by the caller
    BEFORE this is called, so the weight rule is identical -- only the `mu_real` fed in differs). `off` is not a
    valid weight request (the arm never fuses when off); a bad mode is a hard error, never a silent fallback."""
    if mode == "iv":
        return inverse_variance_weight(var_teacher, n_teacher, var_real, n_real, eps)
    if mode in ("ba", "ba_dn"):
        return bias_aware_weight(mu_teacher, mu_real, var_teacher, n_teacher, var_real, n_real, eps)
    raise ValueError(f"fusion_weight: mode must be one of {('iv', 'ba', 'ba_dn')} (got {mode!r})")
