"""Tests for the §6gz-combined-fixes primitives: F1 `fit_gene_gain`, F2 `cosine_decay_weight`,
F3 `sliced_shape_distance` / `_cramer_sq_1d` / `_w2_sq_1d_debiased`.

Each fix targets a DIFFERENT measured defect of the refuted combined objective, so each one's test has to pin
the PROPERTY that makes it a fix -- not merely that the function runs:

  F1  the bed that collapsed normalises nothing, the bed that behaved BatchNorms the student. The property is
      that the gain is the guarded DIAGONAL whitener (bounded, so the retired §6dz z-score pathology -- dropout
      genes amplified ~1000x -- is structurally impossible).
  F2  the parent method cosine-decays its own feature leg. The property is that the schedule is BIT-FOR-BIT
      WKD's own formula, and OFF by default.
  F3  43.6 %/80.6 % of the shape leg is finite-sample FLOOR. The property is that the new estimators have a
      NULL EXPECTATION OF ZERO where `W2^2` sits on a strictly positive floor -- measured here, not asserted.

Every test names the mutation it kills (`finding_tests_pass_but_dont_constrain`); the mutation harness is
`set_distill/tests/mutate_shape_estimators.sh`. All CPU, seconds, tiny synthetic clouds.
"""
from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from energy import (energy_distance_torch, fit_gene_gain, fit_whitener,  # noqa: E402
                    sliced_shape_distance, sliced_wasserstein_sq, sliced_wasserstein_sq_standardized,
                    _cramer_sq_1d, _w2_sq_1d, _w2_sq_1d_debiased)
from wkd_baseline import cosine_decay_weight  # noqa: E402


def _gen(seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return g


# =============================================================================================================
# F3 -- the estimator knob REDUCES to the published legs, so nothing already measured can have moved.
# =============================================================================================================
def test_reduces_to_published_legs():
    """KILLS: the new entry point re-implements the leg / swaps the two modes / consumes a different number of
    RNG draws (which would silently move every seeded shape run)."""
    torch.manual_seed(0)
    A, B = torch.randn(40, 6), torch.randn(35, 6) * 1.3 + 0.4
    assert torch.equal(sliced_shape_distance(A, B, n_proj=7, generator=_gen(11)),
                       sliced_wasserstein_sq(A, B, n_proj=7, generator=_gen(11)))
    assert torch.equal(sliced_shape_distance(A, B, n_proj=7, generator=_gen(11), mode="standardized"),
                       sliced_wasserstein_sq_standardized(A, B, n_proj=7, generator=_gen(11)))
    # the two modes are genuinely different objects -- a mode that is ignored would pass the two lines above
    assert not torch.equal(sliced_shape_distance(A, B, n_proj=7, generator=_gen(11)),
                           sliced_shape_distance(A, B, n_proj=7, generator=_gen(11), mode="standardized"))
    # RNG consumption: after either call the generator must be in the SAME state as after the published leg.
    g1, g2 = _gen(5), _gen(5)
    sliced_shape_distance(A, B, n_proj=7, generator=g1, estimator="cramer")
    sliced_wasserstein_sq(A, B, n_proj=7, generator=g2)
    assert torch.equal(g1.get_state(), g2.get_state())


def test_cramer_is_half_the_1d_energy_distance():
    """KILLS: the 0.5 factor dropped/doubled, a sign flip, or the cross term not doubled. The Cramer distance
    IS half the energy distance in 1-D (Szekely-Rizzo; Bellemare et al. 2017 §2) -- checked against this repo's
    OWN `energy_distance_torch` (V-statistic, diagonal included), which is what `unbiased=False` matches."""
    torch.manual_seed(1)
    a, b = torch.randn(30, 1), torch.randn(24, 1) * 1.5 + 0.6
    got = float(_cramer_sq_1d(a, b, unbiased=False)[0])
    want = 0.5 * float(energy_distance_torch(a, b))
    assert got == pytest.approx(want, abs=1e-4)
    assert got > 0.0


def test_cramer_unbiased_differs_from_v_statistic_by_the_diagonal_correction():
    """KILLS: `unbiased` silently ignored (the U- and V-statistics would then be equal). The gap is exactly the
    n/(n-1) reweighting of the two intra-cloud terms, which is the O(1/n) floor itself."""
    torch.manual_seed(2)
    a, b = torch.randn(20, 3), torch.randn(20, 3)
    u = _cramer_sq_1d(a, b, unbiased=True)
    v = _cramer_sq_1d(a, b, unbiased=False)
    assert not torch.allclose(u, v)
    n, m = a.shape[0], b.shape[0]
    aa_v = (a.unsqueeze(1) - a.unsqueeze(0)).abs().sum(dim=(0, 1)) / (n * n)
    bb_v = (b.unsqueeze(1) - b.unsqueeze(0)).abs().sum(dim=(0, 1)) / (m * m)
    expected_gap = 0.5 * (aa_v * (1.0 - n / (n - 1.0)) + bb_v * (1.0 - m / (m - 1.0)))
    assert torch.allclose(u - v, expected_gap, atol=1e-6)
    assert float((u - v).mean()) < 0.0          # the correction REMOVES mass -- it lowers the floor


# -------------------------------------------------------------------------------------------------------------
# THE FIX'S REASON TO EXIST: the null (finite-sample) FLOOR. This is the measurement, run as a test.
# -------------------------------------------------------------------------------------------------------------
def _null_floor(estimator, n=64, d=5, n_proj=16, reps=40, seed=0, mode="centred", centre=True):
    """Mean +- se of a leg between two DISJOINT halves of ONE sample -- the §6gz-combined-diagnosis §D protocol.

    `centre` reproduces the TRAINER's preprocessing (each cloud minus its OWN mean). It is separated out because
    it is not part of the estimator: it is a data-dependent map applied before the estimator sees the samples,
    and it has its own (measured, negative) effect on the null -- see
    `test_the_legs_own_centring_adds_a_negative_offset_to_the_debiased_estimators`.
    """
    vals = []
    g0 = torch.Generator(); g0.manual_seed(seed)
    for r in range(reps):
        X = torch.randn(2 * n, d, generator=g0)
        A, B = X[:n], X[n:]
        if centre:
            A = A - A.mean(0, keepdim=True)
            B = B - B.mean(0, keepdim=True)
        vals.append(float(sliced_shape_distance(A, B, n_proj=n_proj, generator=_gen(1000 + r),
                                                mode=mode, estimator=estimator)))
    t = torch.tensor(vals)
    return float(t.mean()), float(t.std() / (len(vals) ** 0.5))


def test_w2_leg_has_a_strictly_positive_finite_sample_floor():
    """KILLS: any 'fix' that is compared against a floor of zero. This pins the DEFECT F3 attacks -- two
    disjoint halves of ONE law already pay a large, many-se-positive `W2^2`."""
    for centre in (True, False):
        mean, se = _null_floor("w2", centre=centre)
        assert mean > 8 * se, f"the W2 floor must be many se above 0; got {mean:.5g} +- {se:.5g}"


@pytest.mark.parametrize("estimator", ["cramer", "debiased"])
def test_debiased_estimators_have_a_null_expectation_of_zero(estimator):
    """KILLS: the U-statistic diagonal correction dropped (cramer), the self-terms not subtracted or subtracted
    at the WRONG sample size (debiased). Either mutation puts the null mean many se away from 0 -- and this is
    the whole point of F3 (Bellemare et al. 2017 Thm 2; Feydy et al. AISTATS 2019), so it is asserted as a
    two-sided bound on the ESTIMATOR, with the trainer's own centring held off (that map is tested separately)."""
    mean, se = _null_floor(estimator, reps=80, centre=False)
    w2_mean, _ = _null_floor("w2", reps=80, centre=False)
    assert abs(mean) < 4 * se, f"{estimator} null mean {mean:.5g} is {abs(mean) / max(se, 1e-12):.1f} se from 0"
    assert abs(mean) < 0.10 * w2_mean, f"{estimator} floor {mean:.5g} vs W2 floor {w2_mean:.5g}"


def test_the_legs_own_centring_adds_a_negative_offset_to_the_CRAMER_leg():
    """RECORDS A REAL PROPERTY, and KILLS any claim that BOTH F3 options are floor-free AS USED.

    The shape leg feeds each cloud MINUS ITS OWN MEAN. Centring is data-dependent: it removes the sampling
    fluctuation of the mean DIFFERENCE from the cross term but not from the two intra-cloud terms, so the
    U-statistic -- which is exactly unbiased on RAW samples -- lands strictly BELOW 0. There is no self term in
    the Cramer form to re-balance, so this offset is intrinsic to `cramer` and has to be reported, not hidden.
    `debiased` does have self terms and DOES re-balance (next test), which is the discriminating difference
    between the two literature options on THIS leg."""
    raw, raw_se = _null_floor("cramer", reps=80, centre=False)
    cen, cen_se = _null_floor("cramer", reps=80, centre=True)
    assert cen < raw - 3 * (raw_se + cen_se), f"cramer: centred null {cen:.5g} not below raw null {raw:.5g}"
    assert cen < 0.0
    w2_cen, _ = _null_floor("w2", reps=80, centre=True)
    assert w2_cen > 0.0 and abs(cen) < w2_cen        # still a much smaller |offset| than the W2 floor


def test_debiased_survives_the_legs_own_centring_because_its_halves_are_RE_centred():
    """KILLS: dropping the per-half re-centring in `_w2_sq_1d_debiased`. Without it the six terms stop being
    exchangeable under the leg's own centring and the null lands MANY se below 0 -- measured at ~31 se here --
    which would silently reintroduce a floor of the same order as the one F3 exists to remove."""
    cen, cen_se = _null_floor("debiased", reps=80, centre=True)
    assert abs(cen) < 4 * cen_se, f"debiased null under the leg's centring is {cen:.5g} +- {cen_se:.5g}"
    # the naive (not re-centred) construction, computed here, must FAIL that same bar
    naive = []
    for r in range(80):
        X = torch.randn(128, 5, generator=_gen(4000 + r))
        A, B = X[:64], X[64:]
        A, B = A - A.mean(0, keepdim=True), B - B.mean(0, keepdim=True)
        th = torch.randn(5, 16, generator=_gen(50 + r))
        th = th / th.norm(dim=0, keepdim=True)
        pa, pb = A @ th, B @ th
        h = 32
        a1, a2, b1, b2 = pa[:h], pa[h:2 * h], pb[:h], pb[h:2 * h]
        cross = 0.25 * (_w2_sq_1d(a1, b1) + _w2_sq_1d(a1, b2) + _w2_sq_1d(a2, b1) + _w2_sq_1d(a2, b2))
        naive.append(float((cross - 0.5 * _w2_sq_1d(a1, a2) - 0.5 * _w2_sq_1d(b1, b2)).mean()))
    nt = torch.tensor(naive)
    n_se = float(nt.std() / len(naive) ** 0.5)
    assert float(nt.mean()) < -5 * n_se, \
        f"the NOT-re-centred construction should be many se below 0; got {float(nt.mean()):.5g} +- {n_se:.2g}"


def test_debiasing_at_mismatched_sample_sizes_over_subtracts():
    """KILLS: `_w2_sq_1d_debiased` computing its cross term on the FULL clouds while the self terms come from
    HALVES -- the obvious two-line version of the Sinkhorn construction. `E[W2^2]` shrinks with n, so a
    full-size cross term minus half-size self terms is systematically NEGATIVE. This test exhibits that the
    naive form fails while the implemented (size-matched) one does not."""
    naive, matched = [], []
    for r in range(40):
        X = torch.randn(128, 4, generator=_gen(700 + r))
        A, B = X[:64] - X[:64].mean(0, keepdim=True), X[64:] - X[64:].mean(0, keepdim=True)
        th = torch.randn(4, 16, generator=_gen(1))
        th = th / th.norm(dim=0, keepdim=True)
        pa, pb = A @ th, B @ th
        h = pa.shape[0] // 2
        naive.append(float((_w2_sq_1d(pa, pb) - 0.5 * _w2_sq_1d(pa[:h], pa[h:2 * h])
                            - 0.5 * _w2_sq_1d(pb[:h], pb[h:2 * h])).mean()))
        matched.append(float(_w2_sq_1d_debiased(pa, pb).mean()))
    nt, mt = torch.tensor(naive), torch.tensor(matched)
    n_se = float(nt.std() / len(naive) ** 0.5)
    assert float(nt.mean()) < -3 * n_se, f"the naive form should over-subtract; got {float(nt.mean()):.5g}"
    assert abs(float(mt.mean())) < abs(float(nt.mean())), "the size-matched form must be closer to 0 than naive"


@pytest.mark.parametrize("estimator", ["w2", "cramer", "debiased"])
@pytest.mark.parametrize("mode", ["centred", "standardized"])
def test_every_estimator_still_sees_a_REAL_shape_gap(estimator, mode):
    """KILLS: an estimator that debiases itself into always returning its null (a leg that cannot see anything
    is not a fix, it is a deletion). Bimodal (+-1) vs Gaussian at matched mean AND matched variance is a PURE
    shape gap -- invisible to WKD-F's two moments, and exactly what this leg exists to carry. d = 2 so the
    projection preserves it: at larger d the CLT re-Gaussianises INDEPENDENT per-gene non-Gaussianity (the F7 /
    Nadjahi et al. NeurIPS 2021 limit that this project already measured), which is a property of SLICING, not
    of the estimator, and is not what this test is about."""
    n, d, reps = 256, 2, 12
    vals = []
    g0 = _gen(3)
    for r in range(reps):
        A = torch.randn(n, d, generator=g0)
        B = (torch.rand(n, d, generator=g0) < 0.5).float() * 2 - 1       # +-1: same mean, same variance
        A = A - A.mean(0, keepdim=True)
        B = B - B.mean(0, keepdim=True)
        vals.append(float(sliced_shape_distance(A, B, n_proj=8, generator=_gen(9 + r),
                                                mode=mode, estimator=estimator)))
    gap = float(torch.tensor(vals).mean())
    floor, floor_se = _null_floor(estimator, n=n, d=d, n_proj=8, reps=reps, seed=77, mode=mode)
    assert gap > floor + 20 * max(floor_se, 1e-9), \
        f"{estimator}/{mode}: gap {gap:.5g} not above its own null {floor:.5g}"


@pytest.mark.parametrize("estimator", ["w2", "cramer", "debiased"])
@pytest.mark.parametrize("mode", ["centred", "standardized"])
def test_every_estimator_is_differentiable_in_the_student(estimator, mode):
    """KILLS: an estimator whose gradient is detached, all-zero or non-finite -- it would silently turn the leg
    into a no-op inside the trainer while every value-level test still passed."""
    A = torch.randn(48, 5, requires_grad=True)
    B = torch.randn(48, 5) * 1.4 + 0.3
    v = sliced_shape_distance(A - A.mean(0, keepdim=True), B - B.mean(0, keepdim=True),
                              n_proj=8, generator=_gen(4), mode=mode, estimator=estimator)
    (gr,) = torch.autograd.grad(v, A)
    assert torch.isfinite(gr).all() and float(gr.abs().sum()) > 0


def test_unknown_mode_or_estimator_raises():
    """KILLS: a silent fallback to the default leg when a caller mistypes the knob -- which would make a whole
    arm secretly the baseline."""
    A, B = torch.randn(20, 3), torch.randn(20, 3)
    with pytest.raises(ValueError):
        sliced_shape_distance(A, B, mode="nope")
    with pytest.raises(ValueError):
        sliced_shape_distance(A, B, estimator="nope")
    with pytest.raises(ValueError):
        _w2_sq_1d_debiased(torch.randn(3, 2), torch.randn(3, 2))     # < 4 rows cannot be split into halves


# =============================================================================================================
# F1 -- per-gene feature normalisation
# =============================================================================================================
def test_gene_gain_is_the_diagonal_whitener():
    """KILLS: a re-derived formula that drifts from the §6gw whitener (dropped ridge, wrong sqrt, no clip).
    For a DIAGONAL second moment the whitener's operator W must be exactly `diag(fit_gene_gain(var))`."""
    torch.manual_seed(6)
    var = torch.rand(12).double() * 4 + 0.01
    W = fit_whitener(torch.diag(var), rank=12, shrink=0.05, gmin=0.2, gmax=3.0)
    g = fit_gene_gain(var, shrink=0.05, gmin=0.2, gmax=3.0)
    assert torch.allclose(torch.diagonal(W), g, atol=1e-10)
    assert torch.allclose(W - torch.diag(torch.diagonal(W)), torch.zeros_like(W), atol=1e-10)


def test_gene_gain_bounds_a_dropout_gene_instead_of_amplifying_it():
    """KILLS: removing the clip / the ridge -- i.e. re-creating the RETIRED §6dz `zscore` pathology in which
    27.9 % zero-SD genes were amplified ~1000x and the loss collapsed onto genes that are 0 in every cell."""
    var = torch.tensor([0.0, 1e-12, 30.0, 100.0])     # mean variance 32.5
    g = fit_gene_gain(var)
    assert float(g[0]) == pytest.approx(3.0)          # dead gene: CLIPPED, not 1000x
    assert float(g[1]) == pytest.approx(3.0)
    assert float(g[3]) < float(g[2]) < 3.0            # the loud gene is DOWN-weighted relative to the quiet one
    assert float(g[3]) == pytest.approx(float((var.mean() / (var[3] + 0.05 * var.mean())).sqrt()), rel=1e-6)
    assert bool((g >= 0.2).all()) and bool((g <= 3.0).all())


def test_gene_gain_is_a_uniform_scale_when_all_genes_have_equal_variance():
    """KILLS: a gain that depends on gene ORDER or on the absolute variance scale. Equal variances carry no
    per-gene information, so the map must be a single global constant -- which leaves the RATIO of two
    degree-2-homogeneous legs untouched."""
    for s in (1e-3, 1.0, 1e3):
        g = fit_gene_gain(torch.full((9,), s))
        assert torch.allclose(g, g[0].expand(9))
    assert torch.allclose(fit_gene_gain(torch.full((9,), 1.0)), fit_gene_gain(torch.full((9,), 7.0)))


def test_gene_gain_rejects_bad_inputs():
    """KILLS: silently accepting a (d,d) covariance (the whitener's input) or an inverted clip range."""
    with pytest.raises(ValueError):
        fit_gene_gain(torch.rand(4, 4))
    with pytest.raises(ValueError):
        fit_gene_gain(torch.rand(4), gmin=3.0, gmax=0.2)


def test_gene_gain_changes_the_per_gene_weighting_of_the_wkdf_leg():
    """KILLS: a gain that is applied but has no effect (e.g. returned as all-ones). Under the gain the WKD-F sum
    must re-weight genes -- that IS the fix -- while a UNIFORM gain only rescales it."""
    from wkd_baseline import wkdf_loss
    torch.manual_seed(8)
    A = torch.randn(40, 6) * torch.tensor([10.0, 10.0, 1.0, 1.0, 0.1, 0.1])
    B = A + torch.randn(40, 6) * 0.3
    var = torch.cat([A, B]).var(0, unbiased=False)
    g = fit_gene_gain(var)
    raw = float(wkdf_loss(A, B))
    normed = float(wkdf_loss(A * g, B * g))
    assert normed != pytest.approx(raw)
    uni = fit_gene_gain(torch.ones(6))
    assert float(wkdf_loss(A * uni, B * uni)) == pytest.approx(raw * float(uni[0]) ** 2, rel=1e-4)


# =============================================================================================================
# F2 -- WKD's own cosine decay
# =============================================================================================================
def test_cosine_decay_matches_wkds_own_formula():
    """KILLS: any drift from `repos/WKD/mdistiller/distillers/WKD.py:203-208`. The expected value is recomputed
    here from THEIR expression (epoch -> step), not from ours."""
    import math
    w, total, frac = 53000.0, 240.0, 150.0 / 240.0
    start = frac * total
    for step in (1, 100, 150, 151, 180, 239, 240):
        got = cosine_decay_weight(w, step, int(total), frac)
        if step > start:
            want = 0.5 * w * (1 + math.cos((step - start) / (total - start) * math.pi))
        else:
            want = w
        assert got == pytest.approx(want, rel=1e-12), f"step {step}"


def test_cosine_decay_is_off_by_default_and_bit_identical():
    """KILLS: a schedule that fires when it is disabled -- which would move every existing arm's numbers."""
    for frac in (0.0, -1.0):
        for step in (1, 500, 199999, 200000):
            assert cosine_decay_weight(53000.0, step, 200000, frac) == 53000.0
    assert cosine_decay_weight(30.0, 5, 0, 0.625) == 30.0          # no ceiling => nothing to decay against


def test_cosine_decay_is_flat_then_monotone_to_zero():
    """KILLS: decaying from step 1 (a warm-DOWN, not WKD's schedule) or never reaching 0 at the ceiling."""
    w, total, frac = 1.0, 1000, 0.625
    vals = [cosine_decay_weight(w, s, total, frac) for s in range(1, total + 1)]
    assert all(v == w for v in vals[:625])                          # FLAT over the first 62.5 %
    tail = vals[625:]
    assert all(b <= a + 1e-15 for a, b in zip(tail, tail[1:]))      # then non-increasing
    assert vals[-1] == pytest.approx(0.0, abs=1e-12)                # and exactly 0 at the ceiling
