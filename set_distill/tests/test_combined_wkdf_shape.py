"""TEST 7: the COMBINED objective (§6gz-combined) is mathematically what `design/combined_wkdf_shape.md` claims.

The design doc asserts a decomposition and then builds a loss on it. This file EXECUTES the maths rather than
trusting the prose, and pins every reduction to a `torch.equal` / 0.0-relative-error standard:

  7a  THE IDENTITY.  W2^2(a,b) == (dmu)^2 + (dsig)^2 + sig_a*sig_b*W2^2(a_std,b_std), on empirical samples,
      across Gaussian / Gamma / bimodal / heavy-tailed pairs, in float64.  <- the whole framing rests on this
  7b  the SLICED MEAN term is WKD-F's mean leg over d:  E_theta[(theta.dmu)^2] == ||dmu||^2 / d.
      (So CENTRING the clouds removes precisely and only the part of SW that duplicates WKD-F.)
  7c  CENTRED SW is NOT the residual: it equals the sliced SCALE term PLUS the residual. The honest weaker
      claim of design 4.4, executed -- and it has TEETH (the two differ by a measurable amount).
  7d  the STANDARDISED leg is SCALE-FREE (invariant to A -> s*A + c) and is zero iff the shapes match.
  7e  REDUCTION 1: combined with gamma_s == 0 is `torch.equal` to `wkdf_loss` (parent 1).
  7f  REDUCTION 2: combined with gamma_w == 0 is `torch.equal` to the pure shape objective (parent 2).
  7g  GRADIENT reaches BOTH legs (neither is detached, and the combined gradient equals neither parent's).
  7h  REFACTOR NO-OP: `sliced_wasserstein_sq` returns values captured BEFORE `_unit_directions` was extracted.
  7i  the WKD-F leg is blind to a shape difference the SW leg sees (the counterexample of design 2, executed):
      a bimodal cloud and a Gaussian cloud with identical per-gene mean AND std give wkdf_loss ~= 0 while the
      shape leg is strictly positive. This is WHY the combination can, in principle, know more.

Run: `~/envs/tx1/bin/python set_distill/tests/test_combined_wkdf_shape.py` (CPU; also collected by pytest).
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from energy import (  # noqa: E402
    energy_distance_torch,
    sliced_wasserstein_sq,
    sliced_wasserstein_sq_standardized,
)
from wkd_baseline import wkdf_loss  # noqa: E402


# =============================================================================================================
# The combined objective, written ONCE here in the form the design doc states, so every reduction below is a
# statement about THE OBJECTIVE and not about a copy of it. It calls the two verified implementations verbatim.
# =============================================================================================================
def combined_loss(A, B, gamma_w=1.0, gamma_s=1.0, ratio=2.0, eps=1e-5, mode="centred", n_proj=32,
                  generator=None):
    """`gamma_w * wkdf_loss(A,B) + gamma_s * SW_mode(centred A, centred B)` -- the §6gz-combined objective.

    Mirrors the arithmetic the m7 trainer performs for the `distilled_wkdf_shape` arm (WKD-F chosen as the base
    discrepancy, shape term ADDED), so the reductions proven here are the reductions that hold in training.
    """
    loss = gamma_w * wkdf_loss(A, B, ratio=ratio, eps=eps)
    if gamma_s > 0:
        ac = A - A.mean(0, keepdim=True)
        bc = B - B.mean(0, keepdim=True)
        sw = sliced_wasserstein_sq(ac, bc, n_proj=n_proj, generator=generator) if mode == "centred" \
            else sliced_wasserstein_sq_standardized(ac, bc, n_proj=n_proj, generator=generator)
        loss = loss + gamma_s * sw
    return loss


def _w2_sq_1d_sorted(a, b):
    """Empirical 1-D W2^2 between equal-size samples: mean squared difference of the SORTED values."""
    return ((a.sort().values - b.sort().values) ** 2).mean()


def _samples(kind, n, g, dtype=torch.float64):
    """One 1-D sample of `n` draws from a named law -- the shape zoo test 7a sweeps."""
    if kind == "gauss":
        return torch.randn(n, generator=g, dtype=dtype) * 1.7 + 0.4
    if kind == "gamma":
        return torch.distributions.Gamma(2.0, 1.0).sample((n,)).to(dtype) * 0.8 - 0.3
    if kind == "bimodal":
        s = torch.randn(n, generator=g, dtype=dtype) * 0.25
        return s + torch.where(torch.rand(n, generator=g, dtype=dtype) < 0.5, -1.0, 1.0)
    if kind == "heavy":
        return torch.distributions.StudentT(3.0).sample((n,)).to(dtype)
    raise ValueError(kind)


def test_w2_decomposition_is_exact():
    """7a THE IDENTITY the whole design rests on: W2^2 = (dmu)^2 + (dsig)^2 + sig_a*sig_b*W2^2(standardised)."""
    g = torch.Generator().manual_seed(0)
    kinds = ["gauss", "gamma", "bimodal", "heavy"]
    worst = 0.0
    for ka in kinds:
        for kb in kinds:
            a, b = _samples(ka, 4000, g), _samples(kb, 4000, g)
            lhs = _w2_sq_1d_sorted(a, b)
            mu_a, mu_b = a.mean(), b.mean()
            s_a = a.var(unbiased=False).sqrt()
            s_b = b.var(unbiased=False).sqrt()
            resid = _w2_sq_1d_sorted((a - mu_a) / s_a, (b - mu_b) / s_b)
            rhs = (mu_a - mu_b) ** 2 + (s_a - s_b) ** 2 + s_a * s_b * resid
            worst = max(worst, float((lhs - rhs).abs() / lhs.abs().clamp_min(1e-30)))
    assert worst < 1e-12, f"the W2^2 decomposition is NOT exact: worst relative error {worst:.3e}"
    return worst


def test_sliced_mean_term_is_the_wkdf_mean_leg_over_d():
    """7b E_theta[(theta.dmu)^2] == ||dmu||^2/d -- so centring removes exactly the SW part that duplicates WKD-F."""
    g = torch.Generator().manual_seed(1)
    d, k = 128, 200000
    dmu = torch.randn(d, generator=g, dtype=torch.float64)
    th = torch.randn(d, k, generator=g, dtype=torch.float64)
    th = th / th.norm(dim=0, keepdim=True)
    lhs = float(((dmu @ th) ** 2).mean())
    rhs = float(dmu @ dmu) / d
    rel = abs(lhs - rhs) / abs(rhs)
    assert rel < 5e-3, f"sliced mean term != ||dmu||^2/d (rel {rel:.3e}); the centring argument would be wrong"
    return lhs, rhs


def test_centred_sw_is_scale_plus_residual_not_residual_alone():
    """7c the HONEST weaker claim (design 4.4): centred SW keeps the SCALE term, so it is NOT the residual.

    Teeth: two clouds that differ ONLY in scale must give centred-SW > 0 and standardised-SW ~= 0. If centred-SW
    were the residual, the first would be 0 too."""
    g = torch.Generator().manual_seed(2)
    A = torch.randn(4000, 8, generator=g)
    B = 3.0 * torch.randn(4000, 8, generator=g)          # same (Gaussian) SHAPE, different SCALE
    g1 = torch.Generator().manual_seed(7)
    cen = float(sliced_wasserstein_sq(A - A.mean(0, keepdim=True), B - B.mean(0, keepdim=True),
                                      n_proj=64, generator=g1))
    g1 = torch.Generator().manual_seed(7)
    std = float(sliced_wasserstein_sq_standardized(A - A.mean(0, keepdim=True), B - B.mean(0, keepdim=True),
                                                   n_proj=64, generator=g1))
    assert cen > 0.1, f"centred SW should be LARGE on a pure scale difference; got {cen:.3e}"
    assert std < 0.01 * cen, (f"standardised SW should be ~0 on a pure scale difference; got {std:.3e} "
                              f"vs centred {cen:.3e} -- the scale-free property is broken")
    return cen, std


def test_standardized_leg_is_scale_free_and_shape_sensitive():
    """7d standardised SW is invariant to A -> s*A + c, and strictly positive when the SHAPES differ."""
    g = torch.Generator().manual_seed(3)
    A = torch.randn(2000, 6, generator=g)
    B = torch.randn(2000, 6, generator=g) * 2.0 + 5.0
    g1 = torch.Generator().manual_seed(11)
    v0 = float(sliced_wasserstein_sq_standardized(A, B, n_proj=64, generator=g1))
    g1 = torch.Generator().manual_seed(11)
    v1 = float(sliced_wasserstein_sq_standardized(3.0 * A + 9.0, B, n_proj=64, generator=g1))
    assert abs(v0 - v1) < 1e-6, f"standardised leg is NOT scale-free: {v0:.6g} vs {v1:.6g}"
    # shape sensitivity, with teeth: a COHERENT bimodal cloud (one latent responder/non-responder switch shared
    # by all genes -- the structure that survives projection, see 7i) vs a Gaussian one must NOT read as 0.
    sw = torch.where(torch.rand(2000, 1, generator=g) < 0.5, -1.0, 1.0)
    bim = sw.expand(2000, 6) + 0.15 * torch.randn(2000, 6, generator=g)
    g1 = torch.Generator().manual_seed(11)
    vs = float(sliced_wasserstein_sq_standardized(bim, A, n_proj=64, generator=g1))
    assert vs > 20 * max(v0, 1e-8), f"standardised leg cannot see a bimodal-vs-Gaussian shape gap ({vs:.3e})"
    return v0, v1, vs


def test_reduction_to_wkdf_when_shape_weight_is_zero():
    """7e REDUCTION 1: gamma_s == 0 makes the combined loss `torch.equal` to wkdf_loss (parent 1, unmixed)."""
    g = torch.Generator().manual_seed(4)
    A = torch.randn(256, 64, generator=g)
    B = torch.randn(256, 64, generator=g) * 1.3 + 0.2
    for ratio in (2.0, 4.0):
        for gw in (1.0, 0.37):
            got = combined_loss(A, B, gamma_w=gw, gamma_s=0.0, ratio=ratio)
            ref = gw * wkdf_loss(A, B, ratio=ratio)
            assert torch.equal(got, ref), f"gamma_s=0 is not EXACTLY wkdf_loss (ratio {ratio}, gamma_w {gw})"
    return True


def test_reduction_to_shape_objective_when_wkdf_weight_is_zero():
    """7f REDUCTION 2: gamma_w == 0 leaves EXACTLY the shape objective (parent 2), for both modes.

    The m7 trainer's parent-2 arm is `energy_KD + gamma_s*SW`; here the base term is `0 * wkdf_loss`, so the
    reduction to prove is that the shape leg is untouched by the presence of a zero-weighted WKD-F term."""
    for mode in ("centred", "standardized"):
        g = torch.Generator().manual_seed(5)
        A = torch.randn(128, 32, generator=g)
        B = torch.randn(128, 32, generator=g) * 0.8
        ac, bc = A - A.mean(0, keepdim=True), B - B.mean(0, keepdim=True)
        gs = 7.5
        gp = torch.Generator().manual_seed(99)
        got = combined_loss(A, B, gamma_w=0.0, gamma_s=gs, mode=mode, generator=gp)
        gp = torch.Generator().manual_seed(99)
        sw = sliced_wasserstein_sq(ac, bc, n_proj=32, generator=gp) if mode == "centred" \
            else sliced_wasserstein_sq_standardized(ac, bc, n_proj=32, generator=gp)
        ref = 0.0 * wkdf_loss(A, B) + gs * sw
        assert torch.equal(got, ref), f"gamma_w=0 is not EXACTLY the shape objective (mode {mode})"
    return True


def test_gradient_reaches_both_legs():
    """7g both legs carry gradient into the student cloud, and the combined gradient equals NEITHER parent's."""
    g = torch.Generator().manual_seed(6)
    B = torch.randn(200, 16, generator=g) * 1.4 + 0.5

    def grad_of(gw, gs):
        A = torch.randn(200, 16, generator=torch.Generator().manual_seed(0), requires_grad=True)
        gp = torch.Generator().manual_seed(3)
        combined_loss(A, B, gamma_w=gw, gamma_s=gs, generator=gp).backward()
        return A.grad.clone()

    g_w, g_s, g_c = grad_of(1.0, 0.0), grad_of(0.0, 50.0), grad_of(1.0, 50.0)
    assert torch.isfinite(g_c).all() and float(g_c.abs().sum()) > 0, "combined gradient is not finite/non-zero"
    assert not torch.allclose(g_c, g_w), "the shape leg contributes NO gradient (combined == wkdf-only)"
    assert not torch.allclose(g_c, g_s), "the wkdf leg contributes NO gradient (combined == shape-only)"
    assert torch.allclose(g_c, g_w + g_s, atol=1e-5), "the combined gradient is not the SUM of the two legs'"
    return float(g_w.abs().sum()), float(g_s.abs().sum())


def test_sliced_wasserstein_sq_unchanged_by_refactor():
    """7h NO-OP PROOF for extracting `_unit_directions`: values captured BEFORE the refactor, reproduced exactly.

    (`feedback_prove_transforms_are_noops`: if code rewrites its input before measuring, EXECUTE the no-op.)"""
    golden = [0.41167089343070984, 0.48237863183021545, 0.42383888363838196]
    got = []
    for seed, (n, m, d, k) in enumerate([(64, 64, 50, 17), (37, 53, 11, 7), (128, 128, 2000, 50)]):
        g = torch.Generator().manual_seed(seed)
        A = torch.randn(n, d, generator=g)
        B = torch.randn(m, d, generator=g) * 1.5 + 0.3
        g2 = torch.Generator().manual_seed(1234 + seed)
        got.append(float(sliced_wasserstein_sq(A, B, n_proj=k, generator=g2)))
    assert got == golden, f"the _unit_directions extraction MOVED sliced_wasserstein_sq: {got} != {golden}"
    g = torch.Generator().manual_seed(9)
    A = torch.randn(40, 13, generator=g, dtype=torch.float64)
    B = torch.randn(40, 13, generator=g, dtype=torch.float64)
    g2 = torch.Generator().manual_seed(5)
    assert float(sliced_wasserstein_sq(A, B, n_proj=9, generator=g2)) == 0.1589703003798037, \
        "float64 path moved under the refactor"
    return got


def test_wkdf_is_blind_to_a_shape_gap_the_leg_sees():
    """7i THE COUNTEREXAMPLE (design 2) *and* its limit (design F7), both executed on moment-matched clouds.

    Three clouds, all standardised to per-gene mean 0 / std 1, so `wkdf_loss` is ~0 against the Gaussian in
    EVERY case -- a diagonal Gaussian model cannot tell them apart, by construction:
      * a second Gaussian cloud            -> the sliced leg's Monte-Carlo/finite-sample FLOOR;
      * COHERENT bimodality (one latent responder/non-responder switch shared by all genes: the single-cell
        structure the teacher is supposed to know) -> the leg sees it, and by a wide margin;
      * INDEPENDENT per-gene bimodality    -> the leg is nearly BLIND, because a random projection sums d
        independent coordinates and the CLT re-Gaussianises the marginal. This is a real limitation of ANY
        sliced method in high dimension and it is asserted here so it cannot be forgotten (design 5, F7).
    """
    g = torch.Generator().manual_seed(8)
    n, d = 6000, 12

    def _std(X):
        X = X - X.mean(0, keepdim=True)
        return X / X.std(0, unbiased=True, keepdim=True)

    gau = _std(torch.randn(n, d, generator=g))
    gau2 = _std(torch.randn(n, d, generator=g))                                     # the floor
    indep = _std(torch.where(torch.rand(n, d, generator=g) < 0.5, -1.0, 1.0))       # per-gene bimodal
    switch = torch.where(torch.rand(n, 1, generator=g) < 0.5, -1.0, 1.0)
    coh = _std(switch.expand(n, d) + 0.15 * torch.randn(n, d, generator=g))         # coherent subpopulation

    out = {}
    for name, X in (("floor", gau2), ("independent", indep), ("coherent", coh)):
        assert float(wkdf_loss(X, gau, ratio=2.0)) < 1e-6, \
            f"{name} was supposed to be moment-matched, so INVISIBLE to WKD-F"
        gp = torch.Generator().manual_seed(21)
        out[name] = float(sliced_wasserstein_sq_standardized(X, gau, n_proj=64, generator=gp))
    assert out["coherent"] > 50 * out["floor"], \
        f"the shape leg must SEE coherent subpopulation structure: {out['coherent']:.3e} vs floor {out['floor']:.3e}"
    assert out["independent"] < 0.1 * out["coherent"], \
        ("the CLT blind spot (design F7) is supposed to be REAL: independent per-gene bimodality should be nearly "
         f"invisible to a sliced leg, but got {out['independent']:.3e} vs coherent {out['coherent']:.3e}")
    # the energy distance -- the other 'all moments' leg -- must see the coherent gap too (sanity on the setup)
    assert float(energy_distance_torch(coh, gau)) > 1e-3
    return out


def main():
    checks = [
        ("7a  W2^2 decomposition is EXACT", test_w2_decomposition_is_exact),
        ("7b  sliced mean term == ||dmu||^2/d", test_sliced_mean_term_is_the_wkdf_mean_leg_over_d),
        ("7c  centred SW = scale + residual (NOT residual)", test_centred_sw_is_scale_plus_residual_not_residual_alone),
        ("7d  standardised leg scale-free + shape-sensitive", test_standardized_leg_is_scale_free_and_shape_sensitive),
        ("7e  REDUCTION gamma_s=0 == wkdf_loss", test_reduction_to_wkdf_when_shape_weight_is_zero),
        ("7f  REDUCTION gamma_w=0 == shape objective", test_reduction_to_shape_objective_when_wkdf_weight_is_zero),
        ("7g  gradient reaches BOTH legs", test_gradient_reaches_both_legs),
        ("7h  _unit_directions refactor is a NO-OP", test_sliced_wasserstein_sq_unchanged_by_refactor),
        ("7i  WKD-F blind to a shape gap the leg sees", test_wkdf_is_blind_to_a_shape_gap_the_leg_sees),
    ]
    ok = True
    for name, fn in checks:
        try:
            out = fn()
            print(f"[{name}] PASS  {out}")
        except AssertionError as e:
            ok = False
            print(f"[{name}] FAIL  {e}")
    print("TEST 7:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
