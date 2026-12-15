"""WKD-F (Wasserstein Distance KD, feature branch) -- NeurIPS 2024 -- ported for cell-cloud distillation.

WHY THIS FILE EXISTS (design/prior_art_grounding.md §7). WKD (Lv et al., *Wasserstein Distance Rivals KL
Divergence for Knowledge Distillation*, NeurIPS 2024, arXiv 2412.08139) already occupies part of the position
VISReg claims. Its FEATURE branch models each feature map as a **diagonal** Gaussian over the spatial
positions, so the closed-form 2-Wasserstein between two diagonal Gaussians

    W_2^2(N(mu_s, diag(sig_s^2)), N(mu_t, diag(sig_t^2))) = ||mu_s - mu_t||^2 + ||sig_s - sig_t||^2

collapses to MSE(mean) + MSE(std). VERBATIM from their official code
(github.com/JiamingLv/WKD, `mdistiller/distillers/WKD.py::wkd_feature_loss`, the `grid == 1` branch):

    def wkd_feature_loss(f_s, f_t, eps=1e-5, grid=1):
        if grid == 1:
            f_s_avg, f_t_avg = f_s.mean(dim=(-1,-2)), f_t.mean(dim=(-1,-2))
            f_s_std, f_t_std = torch.sqrt(f_s.var(dim=(-1,-2)) + eps), torch.sqrt(f_t.var(dim=(-1,-2)) + eps)
            mean_loss = F.mse_loss(f_s_avg, f_t_avg, reduction='sum') / f_s.size(0)
            cov_loss  = F.mse_loss(f_s_std, f_t_std, reduction='sum') / f_s.size(0)
        ...
        return mean_loss, cov_loss

and, in `WKD.forward_train`,   `loss_wkd_feat = MEAN_COV_RATIO * mean_loss + cov_loss`
(`cfg.WKD.MEAN_COV_RATIO` = 2.0 default / 4.0 in their CIFAR wkd_f yaml; `cfg.WKD.EPS` = 1e-5;
`SPATIAL_GRID: 1` in `configs/cifar100/wkd_f/res32x4_res8x4.yaml`).

THE TRANSLATION TO CELL CLOUDS -- the only thing this port decides, and it is forced, not chosen.
Their tensor is `(batch, channel, H, W)`; the SET the Gaussian is fitted over is the **spatial positions**
`(H, W)`, and the statistic is per `(batch, channel)`. Our object is a perturbation-response CLOUD `(n_cells,
n_genes)`: the set is the **cells**, the statistic is per **gene**. So a cloud `A (n,d)` maps onto their layout
as `batch = 1`, `channel = d` genes, spatial `= (n, 1)` cells, i.e. `f = A.T.reshape(1, d, n, 1)`. Under that
reshape this module's `wkd_feature_loss_cloud` is BIT-FOR-BIT their `wkd_feature_loss(..., grid=1)`
(`tests/test_wkd_baseline.py` asserts it against a verbatim transcription of their function, across shapes and
dtypes). `grid > 1` (their `adaptive_avg_std_pool2d`) has no cell analogue -- there is no spatial axis to
sub-divide -- so only the `grid == 1` branch is ported, which is the branch their own CIFAR wkd_f config uses.
Their `ConvReg`/`ConvRegBottleNeck` projector is likewise not ported: it exists to align a student's CHANNEL
count to the teacher's, and here student and teacher clouds already live in the SAME 2000-gene space.

TWO CONVENTIONS ARE THEIRS AND ARE KEPT DELIBERATELY, because they are what makes this a faithful port rather
than a re-derivation:
  * `torch.var` is called with its DEFAULT `unbiased=True` (the n-1 denominator);
  * the reduction is `mse_loss(..., reduction='sum') / batch`, i.e. a SUM over channels (here: over the d
    genes), NOT a mean.

RELATION TO `energy.variance_match_sq` (the honest overlap, quantified). Our variance leg is
`mean_g (sqrt(Var_g[A]+eps) - sqrt(Var_g[B]+eps))^2`. Their `cov_loss` is `sum_g (...)^2` -- the SAME summand.
With matched conventions the two are EXACTLY proportional:

    cov_loss(A, B; eps, unbiased=False)  ==  d * variance_match_sq(A, B; eps)          (d = n_genes)

pinned by `tests/test_wkd_baseline.py::test_sigma_leg_is_variance_match_sq`. A constant factor `d` is not a
methodological difference (it is absorbed by the leg weight, and entirely by Adam when the leg is the whole
loss). So: **VISReg's variance leg IS WKD-F's covariance leg.** What WKD-F does NOT contain is the energy
distance (a full MMD -- all moments, not the first two) and the centred sliced-Wasserstein sketch (the whole
1-D marginal shape along random directions, decoupled from scale). That difference is the only thing the
`distilled_wkdf` vs `distilled_shapevar` comparison in `experiments/m7_fewshot_distill.py` can vindicate.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def cosine_decay_weight(weight: float, step: int, total_steps: int, decay_start_frac: float) -> float:
    """WKD's OWN leg schedule, transcribed from their code and re-expressed in STEPS instead of epochs.

    WHY THIS EXISTS (§6gz-combined-fixes F2). `design/loss_balancing_prior_art.md` §4 found that the KD field
    does not gradient-balance -- what it uses is a SCHEDULE, and WKD-F's own official CIFAR config
    (`repos/WKD/configs/cifar100/wkd_f/res32x4_res8x4.yaml`) sets `COSINE_DECAY_EPOCH: 150` of `EPOCHS: 240`,
    i.e. **the parent method decays its own feature leg to zero over the last 37.5 % of training**. Our
    `§6gz-combined-diagnosis` §A3 measured the shape leg's gradient share swinging **127x** inside 1000 steps
    (`||grad wkdf||` falls 33x while `||grad SW||` rises 3.9x), so a leg weight fixed at step 1 governs nothing
    afterwards -- a decay is the measured countermeasure AND the one the parent method ships.

    VERBATIM from `repos/WKD/mdistiller/distillers/WKD.py:203-208` (`forward_train`):

        decay_start_epoch = self.loss_cosine_decay_epoch
        if kwargs['epoch'] > decay_start_epoch:
            self.wkd_feature_loss_weight_1 = 0.5*self.wkd_feature_loss_weight*(1+math.cos(
                (kwargs['epoch']-decay_start_epoch)/(self.cfg.SOLVER.EPOCHS-decay_start_epoch)*math.pi))
        else:
            self.wkd_feature_loss_weight_1 = self.wkd_feature_loss_weight

    The ONLY translation is epoch -> step (this trainer has a step ceiling, not epochs) and
    `decay_start_epoch = decay_start_frac * total_steps`, so `decay_start_frac = 150/240 = 0.625` reproduces
    their CIFAR schedule exactly. The `>` (not `>=`) and the `0.5*(1+cos)` shape are theirs, unchanged.

    NOTE ON WHICH LEG IS DECAYED. WKD decays the leg it ADDS to a CE base. In the combined cell objective the
    WKD-F moment loss is the BASE and the shape leg is the addition, so this schedule is applied to the SHAPE
    leg: decaying the base instead would GROW the shape share, which is the direction §6gz-combined-diagnosis
    measured to be harmful.

    `decay_start_frac <= 0` (DEFAULT everywhere) returns `weight` UNCHANGED -- the schedule is off and the
    caller's arithmetic is bit-identical. `decay_start_frac >= 1` likewise never fires.
    """
    if decay_start_frac <= 0.0 or total_steps <= 0:
        return weight
    start = decay_start_frac * float(total_steps)
    if float(step) <= start or float(total_steps) <= start:
        return weight
    return 0.5 * weight * (1.0 + math.cos((float(step) - start) / (float(total_steps) - start) * math.pi))


def wkd_feature_loss_cloud(A: torch.Tensor, B: torch.Tensor, eps: float = 1e-5,
                           unbiased: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """WKD-F's `(mean_loss, cov_loss)` for two point clouds A (n,d), B (m,d). Their `grid == 1` branch, verbatim.

    The clouds play the role of their `(batch=1, channel=d, spatial=n)` feature map: the Gaussian is fitted over
    the ROWS (cells / spatial positions) and the statistics are per COLUMN (gene / channel). Returns

        mean_loss = sum_g (mean_g[A] - mean_g[B])^2
        cov_loss  = sum_g (sqrt(Var_g[A] + eps) - sqrt(Var_g[B] + eps))^2

    which together are the closed-form squared 2-Wasserstein between the two diagonal Gaussians -- exactly what
    their `F.mse_loss(..., reduction='sum') / f_s.size(0)` computes at batch size 1. `unbiased=True` (DEFAULT)
    reproduces their call (`torch.var`'s n-1 default); `unbiased=False` switches to the n denominator our
    `energy.variance_match_sq` uses, which is what makes the two legs exactly comparable (see the test).

    Unlike their 4-D function this accepts n != m (the statistics are per-gene, so unequal cloud sizes are
    well-defined); their MSE-of-stats would also be fine, only the 4-D reshape would not be. Fully
    differentiable in A (the student's cloud); B (the teacher) is normally a no-grad target.
    """
    if A.dim() != 2 or B.dim() != 2 or A.shape[1] != B.shape[1]:
        raise ValueError(f"wkd_feature_loss_cloud needs (n,d),(m,d) with equal d; got {tuple(A.shape)},{tuple(B.shape)}")
    a_avg, b_avg = A.mean(dim=0), B.mean(dim=0)                                   # (d,) per-gene mean
    a_std = torch.sqrt(A.var(dim=0, unbiased=unbiased) + eps)                      # (d,) per-gene std
    b_std = torch.sqrt(B.var(dim=0, unbiased=unbiased) + eps)
    mean_loss = ((a_avg - b_avg) ** 2).sum()
    cov_loss = ((a_std - b_std) ** 2).sum()
    return mean_loss, cov_loss


def wkdf_loss(A: torch.Tensor, B: torch.Tensor, ratio: float = 2.0, eps: float = 1e-5,
              unbiased: bool = True) -> torch.Tensor:
    """The scalar WKD-F objective: `ratio * mean_loss + cov_loss` (their `WKD.forward_train`, `enable_wkdf`).

    `ratio` is their `cfg.WKD.MEAN_COV_RATIO` (2.0 = the repo default and their ImageNet wkd_f yaml; 4.0 in
    their CIFAR-100 wkd_f yaml). `eps` is their `cfg.WKD.EPS` (1e-5). Their total training loss is
    `CE_WEIGHT * CE + WKD_FEAT_WEIGHT * (ratio * mean + cov)`; in the teacher-only cell arms there is no CE term
    (no real labels are consumed), so this IS the arm's whole loss and `WKD_FEAT_WEIGHT` becomes a bare loss
    rescale -- which Adam is invariant to, so the baseline carries no hidden tuning knob.
    """
    mean_loss, cov_loss = wkd_feature_loss_cloud(A, B, eps=eps, unbiased=unbiased)
    return ratio * mean_loss + cov_loss


def wkdf_huber_loss(A: torch.Tensor, B: torch.Tensor, huber_delta: float = 0.90, ratio: float = 2.0,
                    eps: float = 1e-5, unbiased: bool = True) -> torch.Tensor:
    """WKD-F with a ROBUST HUBER mean leg replacing the MSE(mean) leg (§6gz-wkdf-battery `huber_mean`).

    Identical to `wkdf_loss` EXCEPT the per-gene mean leg `ratio * sum_g (mu_s - mu_t)^2` is replaced by a
    robust Huber leg, keeping the std leg C = `sum_g (sigma_s - sigma_t)^2` unchanged (dropping the std leg
    HURT in the screen -- `wkdf_meanonly`). With `r = mu_s - mu_t` the per-gene mean residual, this returns

        ratio * 2 * HuberLoss_delta_h(mu_s, mu_t, reduction="sum")  +  sum_g (sigma_s - sigma_t)^2

    which is BIT-FOR-BIT the screen's `battery_loss(arm="huber_mean")`
    (`ratio * 2.0 * F.huber_loss(mu_p, mu_t, delta=dh, reduction="sum") + C`).

    WHY HUBER (mechanism, design/huber_wkdf.md). torch's `HuberLoss_delta = 0.5*r^2` for |r|<=delta and
    `delta*(|r| - 0.5*delta)` beyond, so its gradient is `r` inside the band and CAPPED at `delta*sign(r)`
    outside: the loudest (outlier) genes' gradient is clipped, yielding a MORE UNIFORM per-gene gradient -- what
    the cross-gene-correlation metric `pearson_delta` rewards (it weights genes uniformly over the complement of
    the scale direction, so plain MSE's over-weighting of high-magnitude genes is mis-aligned).

    delta_h -- THE MAKE-OR-BREAK KNOB -- is CALIBRATED per batch, NOT guessed: it is the `huber_delta`-quantile
    of `|r|` (the screen's `huber_q`, default 0.90 => only the top 10% loudest-residual genes enter the LINEAR
    robust regime; the other 90% stay quadratic == WKD-F-like). A robust scale of the per-gene mean error that
    adapts as the residual shrinks. `r.detach()` => the quantile carries no gradient and is deterministic;
    leak-free because r is the residual to the arm's TRAINING target only (B), never a held-out cell.

    Two INERT LIMITS (both test-pinned): `huber_delta >= 1.0` => delta_h = max|r| => every gene is quadratic =>
    `2*HuberLoss = sum r^2` => this returns EXACTLY `wkdf_loss(A, B, ratio, eps, unbiased)`. (The arm-level inert
    path is `huber_gamma == 0`, where the trainer never calls this function at all.)

    Fully differentiable in A (the student cloud); B (the target) is normally a no-grad target. `ratio`/`eps`/
    `unbiased` carry the same meaning and defaults as `wkdf_loss` (their repo conventions).
    """
    if A.dim() != 2 or B.dim() != 2 or A.shape[1] != B.shape[1]:
        raise ValueError(f"wkdf_huber_loss needs (n,d),(m,d) with equal d; got {tuple(A.shape)},{tuple(B.shape)}")
    if not (0.0 < huber_delta):
        raise ValueError(f"huber_delta (the |residual| quantile for delta calibration) must be > 0; got {huber_delta}")
    a_avg, b_avg = A.mean(dim=0), B.mean(dim=0)                                    # (d,) per-gene mean
    a_std = torch.sqrt(A.var(dim=0, unbiased=unbiased) + eps)                      # (d,) per-gene std
    b_std = torch.sqrt(B.var(dim=0, unbiased=unbiased) + eps)
    r = (a_avg - b_avg).detach()                                                  # per-gene mean residual (no grad)
    q = min(float(huber_delta), 1.0)                                              # quantile in [0,1]; >=1 => max|r|
    dh = torch.quantile(r.abs(), q).clamp_min(1e-6)                               # calibrated Huber transition point
    mean_loss = 2.0 * F.huber_loss(a_avg, b_avg, delta=float(dh), reduction="sum")
    cov_loss = ((a_std - b_std) ** 2).sum()
    return ratio * mean_loss + cov_loss
