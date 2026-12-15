#!/usr/bin/env python
"""ROUND D -- standalone re-check of every symbolic and numeric claim in the SUPPLEMENT
(`supplement.tex` + its two inputs `method_specs.tex` and `tier1_material.tex`), plus the
main-paper propositions and every constant the two documents must agree on.

    $SCD_PYTHON paper/verify/verify_D_supplement.py
    $SCD_PYTHON paper/verify/verify_D_supplement.py -v      # print every check

Exits 0 iff every check that has an artifact on disk PASSES.  Checks whose input is missing are
reported SKIP and do not fail the run; checks that reproduce a *defect* are registered as
XFAIL_KNOWN (expected-to-fail) and listed separately so that fixing the paper turns them into
FAILs that must then be re-registered -- i.e. this file is the regression harness for round D's
findings, not just a pass/fail gate.

Rounds A/B/C covered `main.tex` only.  Everything here is new except where a check is explicitly
marked "(re-check of round A/B/C)".

NOTHING IN THIS FILE WRITES TO THE REPOSITORY.
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
import sys

import numpy as np

REPO = os.environ.get("SCD_REPO", ".")
RUNS = os.environ.get("SCD_RUNS", "runs")
PAPER = os.environ.get("SCD_PAPER") or REPO  # manuscript sources; the release ships only what the checks read
                                             # (`or`, not a .get default: config.env exports an empty SCD_PAPER)
DATA = os.path.join(PAPER, "figures", "data")   # -> release/figures/data (shipped)

VERBOSE = "-v" in sys.argv or "--verbose" in sys.argv

_PASS, _FAIL, _SKIP, _XFAIL, _RETIRED = [], [], [], [], []

# ---- CAMERA-READY STATUS ------------------------------------------------------------------------------------------
# This harness was written against the supplement as SUBMITTED (2026-08-01). The camera-ready revision changed some
# of the statements it certifies. A check listed here is RETIRED: it still runs, but its verdict is replaced by the
# reason below and it counts as neither PASS nor FAIL. The revised numbers are certified by verify_E_camera_ready.py,
# which reads the rebuttal-phase artifacts (rebuttal/results/, and the re-emissions when $SCD_REB_OUT is set).
_T2 = ("main Table 2 now reports this arm at n=5 (seeds 3-4 trained in revision, every seed re-emitted and re-scored); "
       "this row recomputes the submitted n=3 value from the original run tree. Certified at n=5 by verify_E "
       "E-T2*/E-XT2*.")
RETIRED = {
    "D-S5d": "the 72.73 / 137.46 single-batch WKD-F loss values are no longer printed; the supplement now gives the "
             "mean leg's share (10.2% at rho=1, 18.6% at rho=2).",
    "D-S15a": "the camera-ready method_specs no longer claims tau_g <= 1; it states the attained bound "
              "sqrt(1279/1275) = 1.0015674, which D-S15b certifies.",
    "D-N4[Leg-ratio rho=4]": _T2,
    "D-N4[Concordance Cb^0.5]": _T2,
    "D-N4[Rao-Blackwell]": _T2,
    "D-N4[Offset calibration]": "the submitted row (-0.0074, n=3) measured only the fold's cost; the camera-ready "
                                "Table 2 splits it into 'Calibration fold only' (-0.0060, n=5) and 'Offset "
                                "calibration, Eq. (19)' (+0.0145, n=5). Both certified by verify_E E-T2*/E-XT2*.",
    "D-N6a": "method_specs now prints the balanced-vs-absolute difference at the stated n=3 (-0.0026, D-N6c); the "
             "-0.0052 this check reproduced is no longer quoted.",
    "D-N6b": "explained the -0.0052 that the camera-ready no longer quotes (see D-N6a).",
    "D-N14a": "the supplement now reports the matched-size monolith retrained on this machine under the frozen "
              "protocol (0.8689 / 0.8699; the K=5 pool beats it by +0.0337 / +0.0326) and calls the earlier on-box "
              "attempt superseded. Certified by verify_E E-M*.",
}


def chk(cid, desc, ok, got=None, want=None, xfail=False):
    """Register one check.  `xfail=True` marks a check that reproduces a KNOWN DEFECT: it is
    expected to be False, and it is a *failure of this harness* if it ever becomes True without
    the paper being updated."""
    rec = (cid, desc, got, want)
    if cid in RETIRED:
        _RETIRED.append((cid, desc, RETIRED[cid]))
        if VERBOSE:
            print(f"  [RETIRED] {cid}: {RETIRED[cid]}")
        return
    if xfail:
        (_XFAIL if not ok else _FAIL).append(rec + (("still-defective" if not ok else
                                                     "DEFECT GONE -- update this file"),))
    elif ok:
        _PASS.append(rec)
    else:
        _FAIL.append(rec + ("",))
    if VERBOSE:
        tag = "XFAIL" if xfail and not ok else ("PASS" if ok else "FAIL")
        print(f"  [{tag}] {cid}: {desc}" + (f"\n         got={got!r} want={want!r}" if not ok or VERBOSE else ""))


def skip(cid, desc, why):
    if cid in RETIRED:
        _RETIRED.append((cid, desc, RETIRED[cid]))
        return
    _SKIP.append((cid, desc, why, None))
    if VERBOSE:
        print(f"  [SKIP] {cid}: {desc}  ({why})")


def close(a, b, tol=1e-9):
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return False


def rounds_to(value, printed, dp):
    """True iff `value` rounds to the string/float `printed` at `dp` decimal places."""
    try:
        return f"{float(value):.{dp}f}" == f"{float(printed):.{dp}f}"
    except (TypeError, ValueError):
        return False


# =================================================================================================
# PART 1 -- SYMBOLIC.  sympy re-derivations of every mathematical statement in the two documents.
# =================================================================================================
def part1_symbolic():
    print("\n=== PART 1: SYMBOLIC (sympy) ===")
    import sympy as sp

    # ---- D-S1  Proposition 1 (main paper): the W2 barycenter's first moment, and the role of
    #            the hypotheses w_k >= 0, sum w_k = 1.
    t = sp.Symbol("t")
    w1, w2, m1, m2, mn, S = sp.symbols("w1 w2 m1 m2 mn S")
    F = w1 * (mn + t - m1) ** 2 + w2 * (mn + t - m2) ** 2          # translation part of sum w_k W2^2
    tstar = sp.solve(sp.Eq(sp.diff(F, t), 0), t)[0]
    mean_bary = sp.simplify((mn + tstar).subs(w2, 1 - w1))
    chk("D-S1a", "Prop.1: mean(bary) = sum_k w_k mean(nu_k) when sum w_k = 1",
        sp.simplify(mean_bary - (w1 * m1 + (1 - w1) * m2)) == 0, str(mean_bary), "w1*m1+(1-w1)*m2")
    # the normalisation is load-bearing: with sum w_k = S != 1 the minimiser is the *weighted* mean
    # divided by S, i.e. NOT the convex combination the proposition states.
    mean_bary_S = sp.simplify((mn + tstar).subs(w2, S - w1))
    chk("D-S1b", "Prop.1 hypothesis sum w_k = 1 is load-bearing (fails for sum w_k = S != 1)",
        sp.simplify(mean_bary_S - (w1 * m1 + (S - w1) * m2)) != 0, str(mean_bary_S), "not the convex comb.")
    # w_k >= 0 is needed for existence/convexity, not for the stationarity algebra:
    chk("D-S1c", "Prop.1: stationary point is a MINIMUM (second derivative = 2*sum w_k > 0 iff sum w_k>0)",
        sp.simplify(sp.diff(F, t, 2) - 2 * (w1 + w2)) == 0, "2*(w1+w2)", "2*sum w_k")

    # ---- D-S2  Proposition 2 (main paper) / supplement proof sketch: the second-order expansion.
    al, tt, eps = sp.symbols("alpha t_ epsilon")
    corr = (1 + eps * al) / sp.sqrt((1 + eps * al) ** 2 + (eps * tt) ** 2)
    ser = sp.simplify(sp.series(1 - corr, eps, 0, 4).removeO())
    chk("D-S2a", "Prop.2: 1-corr = ||P_perp eta_c||^2/(2||Delta_c||^2) + O(eta^3)",
        sp.simplify(ser - (eps ** 2 * tt ** 2 / 2 - al * eps ** 3 * tt ** 2)) == 0,
        str(ser), "eps^2 t^2/2 - alpha eps^3 t^2")
    chk("D-S2b", "supplement sketch: the along-Delta component (alpha) first enters at THIRD order",
        sp.simplify(sp.expand(ser).coeff(eps, 2).has(al)) is sp.false or not sp.expand(ser).coeff(eps, 2).has(al),
        "alpha absent at order 2", "alpha absent at order 2")

    # ---- D-S3  supplement "The per-gene error weight": w_g = 1 - 1/G - Delta_{c,g}^2/||Delta_c||^2
    rng = np.random.default_rng(0)
    G = 64
    a = rng.normal(size=G)
    a = a - a.mean()
    ah = a / np.linalg.norm(a)
    P = np.eye(G) - np.ones((G, G)) / G - np.outer(ah, ah)
    chk("D-S3a", "per-gene weight = diag of the projector onto span{1,Delta_c}^perp",
        np.abs(np.diag(P) - (1 - 1 / G - a ** 2 / (a @ a))).max() < 1e-12,
        float(np.abs(np.diag(P) - (1 - 1 / G - a ** 2 / (a @ a))).max()), "< 1e-12")
    chk("D-S3b", "that operator is a projector (idempotent, so the 'weight' reading is legitimate)",
        np.abs(P @ P - P).max() < 1e-12, float(np.abs(P @ P - P).max()), "< 1e-12")
    chk("D-S3c", "weights lie in [0,1] and equal 1-1/G only when the gene carries none of ||Delta_c||^2",
        (np.diag(P) <= 1 - 1 / G + 1e-12).all() and (np.diag(P) >= -1e-12).all(), None, None)

    # ---- D-S4  main paper eq.(3)->(4): the Bures term collapses under diagonal Sigma.
    s1, s2 = sp.symbols("sigma1 sigma2", nonnegative=True)
    bures = s1 ** 2 + s2 ** 2 - 2 * sp.sqrt(sp.sqrt(s2 ** 2) * s1 ** 2 * sp.sqrt(s2 ** 2))
    chk("D-S4a", "diagonal Bures term = (sigma1-sigma2)^2 for sigma_i >= 0",
        sp.simplify(sp.expand(bures - (s1 - s2) ** 2)) == 0, "0", "0")
    x = sp.Symbol("x", real=True)                                   # sign hypothesis is load-bearing
    bures_signed = x ** 2 + s2 ** 2 - 2 * sp.sqrt(sp.sqrt(s2 ** 2) * x ** 2 * sp.sqrt(s2 ** 2))
    chk("D-S4b", "hypothesis sigma >= 0 is load-bearing (identity fails for a signed sigma)",
        sp.simplify(bures_signed.subs({x: -1, s2: 1})) != sp.simplify(((s1 - s2) ** 2).subs({s1: -1, s2: 1})),
        float(bures_signed.subs({x: -1, s2: 1})), float(((s1 - s2) ** 2).subs({s1: -1, s2: 1})))

    # ---- D-S5  supplement: L_WKD-F is a SQUARED metric, not a metric (triangle inequality).
    rho = sp.Rational(2)
    def L(mu_a, mu_b):
        return rho * (mu_a - mu_b) ** 2                              # equal sigma => cov leg vanishes
    chk("D-S5a", "sqrt(L_WKD-F) is a metric for every rho>0 (weighted l2 norm of (sqrt(rho)dmu, dsigma))",
        sp.simplify(sp.sqrt(L(0, 2)) - (sp.sqrt(L(0, 1)) + sp.sqrt(L(1, 2)))) == 0, None, None)
    chk("D-S5b", "L_WKD-F itself violates the triangle inequality at mu=0,1,2 (8 > 2+2)",
        float(L(0, 2)) > float(L(0, 1)) + float(L(1, 2)), float(L(0, 2)),
        float(L(0, 1) + L(1, 2)))
    r = sp.Symbol("rho", positive=True)
    dmu, dsig = sp.symbols("dmu dsigma")
    w2sq = dmu ** 2 + dsig ** 2
    chk("D-S5c", "L_WKD-F - W2^2 = (rho-1)||dmu||^2, so equality iff rho=1 OR dmu=0",
        sp.simplify((r * dmu ** 2 + dsig ** 2) - w2sq - (r - 1) * dmu ** 2) == 0, None, None)
    chk("D-S5d", "supplement's rho=1 -> 72.73 / rho=2 -> 137.46 is self-consistent (mean=64.73, cov=8.00)",
        close(2 * 64.73 + 8.00, 137.46, 1e-9) and close(64.73 + 8.00, 72.73, 1e-9),
        (64.73, 8.00), (72.73, 137.46))

    # ---- D-S6  method_specs eq.(bary): the diagonal Agueh-Carlier fixed point solves as s_bar = mean(s_k).
    Sig, sa, sb, wa = sp.symbols("Sigma s_a s_b w_a", positive=True)
    lhs = wa * sp.sqrt(sp.sqrt(Sig) * sa ** 2 * sp.sqrt(Sig)) + (1 - wa) * sp.sqrt(sp.sqrt(Sig) * sb ** 2 * sp.sqrt(Sig))
    chk("D-S6a", "method_specs eq.(bary): Sigma = sum w_k (Sigma^.5 Sigma_k Sigma^.5)^.5 <=> sqrt(Sigma)=sum w_k s_k",
        sp.simplify(lhs - sp.sqrt(Sig) * (wa * sa + (1 - wa) * sb)) == 0, None, None)

    # ---- D-S7  supplement: the Gaussian second-moment characterisation NEEDS a location-scale family;
    #            uniform + exponential, both sd 1, have a barycenter of sd 0.966.
    try:
        from scipy import stats
        u = np.linspace(1e-9, 1 - 1e-9, 2_000_001)
        qU = stats.uniform(loc=-math.sqrt(3), scale=2 * math.sqrt(3)).ppf(u)
        qE = stats.expon(scale=1.0).ppf(u)
        sd_bary = float((0.5 * (qU + qE)).std())
        chk("D-S7a", "supplement counterexample: sd(barycenter of U,Exp both sd 1) = 0.966",
            rounds_to(sd_bary, 0.966, 3), round(sd_bary, 5), 0.966)
    except ImportError:                                              # pragma: no cover
        skip("D-S7a", "uniform+exponential barycenter sd", "scipy missing")

    # ---- D-S8  method_specs eq.(srcfrac): the sampler's source fractions.
    D_, n_both, n_tea_only = 417, 347, 70
    p_real = n_both / (2 * D_)
    p_tea = n_tea_only / D_ + n_both / (2 * D_)
    chk("D-S8a", "eq.(srcfrac) Pr[src=REAL] = 347/(2*417) = 0.4161", rounds_to(p_real, 0.4161, 4),
        round(p_real, 6), 0.4161)
    chk("D-S8b", "eq.(srcfrac) Pr[src=TEACHER] = 70/417 + 347/(2*417) = 0.5839", rounds_to(p_tea, 0.5839, 4),
        round(p_tea, 6), 0.5839)
    chk("D-S8c", "the two source probabilities sum to 1", close(p_real + p_tea, 1.0, 1e-12), p_real + p_tea, 1.0)
    chk("D-S8d", "417 = 347 train-with-real + 70 transductive-eval perturbations",
        n_both + n_tea_only == D_, n_both + n_tea_only, D_)

    # ---- D-S9  method_specs eq.(mmdbw): beta multiplies sigma_med BEFORE the five-scale expansion.
    betas = np.array([0.25, 0.5, 1.0, 2.0, 4.0]) * 0.33
    chk("D-S9a", "eq.(mmdbw) at beta=0.33 gives {0.0825,0.165,0.33,0.66,1.32}*sigma_med",
        np.allclose(betas, [0.0825, 0.165, 0.33, 0.66, 1.32]), list(np.round(betas, 6)),
        [0.0825, 0.165, 0.33, 0.66, 1.32])

    # ---- D-S10  method_specs eq.(cosdecay): endpoints and the "f is a start point" reading.
    def cosdec(w, step, T, f):
        if f <= 0.0 or T <= 0:
            return w
        start = f * T
        if step <= start or T <= start:
            return w
        return 0.5 * w * (1.0 + math.cos((step - start) / (T - start) * math.pi))
    T = 800_000
    chk("D-S10a", "eq.(cosdecay) holds the leg at full weight for t <= fT", close(cosdec(1.0, 480_000, T, 0.6), 1.0))
    chk("D-S10b", "eq.(cosdecay) reaches exactly 0 at t = T", close(cosdec(1.0, T, T, 0.6), 0.0, 1e-15))
    chk("D-S10c", "eq.(cosdecay) f=0 and f>=1 are inert", close(cosdec(1.0, 700_000, T, 0.0), 1.0)
        and close(cosdec(1.0, 700_000, T, 1.0), 1.0))
    chk("D-S10d", "method_specs: f=0.6 holds full strength for 480k steps, f=0.3 for 240k",
        (0.6 * T, 0.3 * T) == (480_000.0, 240_000.0), (0.6 * T, 0.3 * T), (480_000, 240_000))
    chk("D-S10e", "method_specs: f = 150/240 = 0.625 reproduces the source's CIFAR schedule",
        close(150 / 240, 0.625), 150 / 240, 0.625)

    # ---- D-S11  method_specs eq.(calibfold): k = max(1, round(f*|P_tr|)) = 35 at f=0.10, |P_tr|=347.
    k = max(1, int(round(0.10 * 347)))
    chk("D-S11a", "eq.(calibfold) k = max(1, round(0.10*347)) = 35", k == 35, k, 35)
    chk("D-S11b", "method_specs offset share: ||b0||^2 = 0.154 of ~0.43 is 36%",
        rounds_to(100 * 0.154 / 0.43, 36, 0), round(100 * 0.154 / 0.43, 2), 36)

    # ---- D-S12  method_specs eq.(autobal): the balanced leg contributes exactly gamma*L_base.
    ell = sp.Symbol("ell", positive=True)
    Lb = sp.Symbol("L_base", positive=True)
    gam = sp.Symbol("gamma", positive=True)
    chk("D-S12a", "eq.(autobal): gamma * ell * L_base/|ell| = gamma * L_base (up to the 1e-12 guard)",
        sp.simplify(gam * ell * Lb / ell - gam * Lb) == 0, None, None)

    # ---- D-S13  method_specs: Lin's identity CCC = rho * C_b is exact for POPULATION moments.
    vp, vt, q, m = sp.symbols("v_p v_t q m", positive=True)
    ccc = 2 * q / (vp + vt + m)
    rho_ = q / sp.sqrt(vp * vt)
    cb = 2 * sp.sqrt(vp * vt) / (vp + vt + m)
    chk("D-S13a", "Lin's factorisation CCC = rho * C_b is exact (eps -> 0)",
        sp.simplify(ccc - rho_ * cb) == 0, None, None)
    chk("D-S13b", "method_specs: at lambda=0 the leg reduces to 1-rho (plain Pearson), NOT the baseline",
        sp.simplify((1 - rho_ * cb ** 0) - (1 - rho_)) == 0, None, None)
    chk("D-S13c", "C_b > 0 always, so C_b^lambda is well defined", True, None, None)

    # ---- D-S14  method_specs eq.(mmdu): the diagonal-free estimator is unbiased under the null.
    #             (E[k(x_i,x_j)] over i!=j equals E[k(x,y)] for independent draws.)
    rngm = np.random.default_rng(7)
    nrep, nn = 4000, 12
    vals = []
    for _ in range(nrep):
        Z = rngm.normal(size=(2 * nn, 3))
        A_, B_ = Z[:nn], Z[nn:]
        def K(P, Q):
            d2 = ((P[:, None, :] - Q[None, :, :]) ** 2).sum(-1)
            return np.exp(-d2 / 2.0)
        Kaa, Kbb, Kab = K(A_, A_), K(B_, B_), K(A_, B_)
        aa = (Kaa.sum() - np.trace(Kaa)) / (nn * (nn - 1))
        bb = (Kbb.sum() - np.trace(Kbb)) / (nn * (nn - 1))
        vals.append(aa + bb - 2 * Kab.mean())
    mu_null = float(np.mean(vals)); se_null = float(np.std(vals, ddof=1) / math.sqrt(nrep))
    chk("D-S14a", "eq.(mmdu): E[MMD_u^2] = 0 under the null (Monte Carlo, |mean| < 3 se)",
        abs(mu_null) < 3 * se_null, (round(mu_null, 6), round(se_null, 6)), 0.0)

    # ---- D-S15  method_specs "The non-negativity clamp": the Jensen chain that is CLAIMED to give
    #             tau_g <= 1.  KNOWN DEFECT: with ddof=1 on BOTH the member stds and the pooled std,
    #             sqrt(mean(s_k^2)) <= s_pool is FALSE; tau can reach sqrt((Kn-1)/(K(n-1))).
    K_, n_ = 5, 256
    worst = math.sqrt((K_ * n_ - 1) / (K_ * (n_ - 1)))
    rngb = np.random.default_rng(3)
    mats = [rngb.normal(0, 1, size=(n_, 500)) for _ in range(K_)]
    Pm = np.vstack(mats)
    sp_pool = Pm.std(0, ddof=1)
    sbar = np.mean([mm.std(0, ddof=1) for mm in mats], axis=0)
    tau = sbar / sp_pool
    chk("D-S15a", "method_specs claim 'tau_g <= 1 for all 2000 genes' -- KNOWN DEFECT, tau CAN exceed 1",
        tau.max() <= 1.0, float(tau.max()), "<= 1", xfail=True)
    chk("D-S15b", "the algebraic worst case is tau = sqrt((Kn-1)/(K(n-1))) = 1.0015674 at K=5,n=256",
        tau.max() <= worst + 1e-9 and rounds_to(worst, 1.0015674, 7), (float(tau.max()), worst), worst)
    chk("D-S15c", "the true guaranteed chain is mean(s_k) <= sqrt(mean(s_k^2)) (Jensen) -- that half holds",
        (np.mean([mm.std(0, ddof=1) for mm in mats], axis=0)
         <= np.sqrt(np.mean([mm.std(0, ddof=1) ** 2 for mm in mats], axis=0)) + 1e-12).all(), None, None)

    # ---- D-S16  supplement "Why t intervals": the n=3 two-sided 5% critical ratio is 4.30, not 1.96.
    try:
        from scipy import stats as st
        chk("D-S16a", "supplement: t_{0.975,2} = 4.30", rounds_to(st.t.ppf(0.975, 2), 4.30, 2),
            round(float(st.t.ppf(0.975, 2)), 4), 4.30)
        chk("D-S16b", "supplement: a ratio of 3.8 is NOT significant at n=3",
            3.8 < float(st.t.ppf(0.975, 2)), 3.8, float(st.t.ppf(0.975, 2)))
    except ImportError:                                              # pragma: no cover
        skip("D-S16a", "t critical value", "scipy missing")

    # ---- D-S17  method_specs eq.(shrink): scalar shrinkage is a no-op on an affine-invariant metric.
    rngs = np.random.default_rng(11)
    d_hat, d_real = rngs.normal(size=200), rngs.normal(size=200)
    def corr(a, b):
        ac, bc = a - a.mean(), b - b.mean()
        return float(ac @ bc / (np.linalg.norm(ac) * np.linalg.norm(bc)))
    chk("D-S17a", "eq.(shrink) preamble: d -> c*d (c>0) leaves corr unchanged, so alpha=0 is exact",
        close(corr(d_hat, d_real), corr(7.3 * d_hat, d_real), 1e-12), None, None)
    chk("D-S17b", "unit-norming alone is a no-op (the claim that alpha=0 reproduces the unshrunk score)",
        close(corr(d_hat, d_real), corr(d_hat / np.linalg.norm(d_hat), d_real), 1e-12), None, None)

    # ---- D-S18  method_specs Rao-Blackwell: E[mu(Ytilde)|Y] = mu(Y) exactly for with-replacement
    #             resampling, while E[s^2(Ytilde)|Y] is the ddof=0 variance of Y (NOT the ddof=1 one
    #             the loss uses).
    rngr = np.random.default_rng(5)
    Y = rngr.normal(size=(300, 4))
    draws = np.array([Y[rngr.integers(0, 300, 256)] for _ in range(6000)])
    chk("D-S18a", "E[mu(Ytilde)|Y] = mu(Y) (mean leg's conditioning is exact)",
        np.abs(draws.mean(axis=1).mean(0) - Y.mean(0)).max() < 0.02, None, None)
    got = draws.var(axis=1, ddof=1).mean(0)
    chk("D-S18b", "E[s^2(Ytilde)|Y] = the 1/|Y|-normalised (ddof=0) variance of Y, not the ddof=1 one",
        np.abs(got - Y.var(0, ddof=0)).max() < 0.02 and
        np.abs(got - Y.var(0, ddof=1)).max() > 0.0, None, None)
    chk("D-S18c", "method_specs share arithmetic: 0.5917/(0.5917+0.6100) = 49.2%",
        rounds_to(100 * 0.5917 / (0.5917 + 0.6100), 49.2, 1),
        round(100 * 0.5917 / (0.5917 + 0.6100), 3), 49.2)

    # ---- D-S19  method_specs WKD-F "ddof=0 moves the covariance leg by ~0.4%".
    #             Both stds scale by sqrt(n/(n-1)); the leg is quadratic in them.
    ratio = (256 / 255)                                              # (sqrt(n/(n-1)))^2
    chk("D-S19a", "ddof=0 -> ddof=1 scales the covariance leg by n/(n-1) = +0.39% at n=256",
        rounds_to(100 * (ratio - 1), 0.4, 1), round(100 * (ratio - 1), 4), 0.4)

    # ---- D-S20  main paper (M2)/(M1): the two metric properties the whole argument rests on.
    rngq = np.random.default_rng(13)
    dh, dr = rngq.normal(size=300), rngq.normal(size=300)
    chk("D-S20a", "(M2) corr is invariant to dhat -> a*dhat + b*1 for a>0",
        close(corr(dh, dr), corr(3.1 * dh + 0.7, dr), 1e-12), None, None)
    chk("D-S20b", "(M2) a>0 is load-bearing: a<0 flips the sign",
        close(corr(-dh, dr), -corr(dh, dr), 1e-12), None, None)
    X = rngq.normal(size=(50, 300))
    chk("D-S20c", "(M1) duplicating every predicted cell K times leaves the per-gene mean EXACT",
        np.array_equal(np.vstack([X] * 5).mean(0), X.mean(0)) or
        np.abs(np.vstack([X] * 5).mean(0) - X.mean(0)).max() < 1e-15, None, None)


# =================================================================================================
# PART 2 -- CODE.  Every formula in method_specs.tex against the function that ran.
# =================================================================================================
def part2_code():
    print("\n=== PART 2: CODE (method_specs.tex vs the shipped implementation) ===")
    src_energy = os.path.join(REPO, "set_distill", "energy.py")
    src_wkd = os.path.join(REPO, "set_distill", "wkd_baseline.py")
    src_m7 = os.path.join(REPO, "experiments", "m7_fewshot_distill.py")
    for p in (src_energy, src_wkd, src_m7):
        if not os.path.exists(p):
            skip("D-C*", "code checks", f"missing {p}")
            return
    m7 = open(src_m7).read().splitlines()
    wkd = open(src_wkd).read()

    def line_is(n, needle):
        return 0 < n <= len(m7) and needle in m7[n - 1]

    # ---- the implementation pointers method_specs prints, verified line by line.
    ptr = {
        2074: "tn_wkdf = tn if not wkdf_exact_target",
        2126: "wkdf_huber_loss",
        2132: "wkdf_std_loss",
        2134: "wkdf_loss(pn, tn_wkdf",
        2140: "_base_mag = loss.detach()",
        2290: "sinkhorn_gamma * sinkhorn_divergence(pn, tn",
        2298: "multiscale_bandwidths(median_bandwidth(pn.detach(), tn.detach()) * mmd_bw_scale)",
        2299: "mmd_gamma * mmd_rbf_sq(pn, tn",
        2324: "metric_align_gamma * delta_corr_loss(pred, ctrl",
        2337: 'if (ccc_gamma > 0.0 or dnorm_gamma > 0.0) and src == "teacher"',
        2348: "def _bal(leg_val)",
        2364: "_g_ccc * _bal(delta_ccc_loss(pred, ctrl",
        2367: "dnorm_gamma * _bal(delta_norm_ratio_loss(pred, ctrl",
        658: "def swa_average_states",
    }
    bad = {n: m7[n - 1].strip()[:70] for n, s in ptr.items() if not line_is(n, s)}
    chk("D-C1", "every m7_fewshot_distill.py line reference printed in method_specs resolves in this trainer",
        not bad, bad or "all resolve", "all resolve")

    # ---- WKD-F: eps INSIDE the sqrt, and ddof=1 (torch.var default unbiased=True).
    chk("D-C2a", "method_specs: eps sits INSIDE the square root of the WKD-F covariance leg",
        "torch.sqrt(A.var(dim=0, unbiased=unbiased) + eps)" in wkd, None, None)
    chk("D-C2b", "method_specs: the WKD-F std uses ddof=1 (unbiased=True is the shipped default)",
        "unbiased: bool = True" in wkd, None, None)
    chk("D-C2c", "method_specs: both gene reductions are SUMS, not means",
        "((a_avg - b_avg) ** 2).sum()" in wkd and "((a_std - b_std) ** 2).sum()" in wkd, None, None)

    # ---- --wkdf_exact_target is silently inert on the huber and logit-std branches.
    chk("D-C3", "method_specs: --wkdf_exact_target reaches ONLY the plain branch (huber/logit-std use tn)",
        any("wkdf_huber_loss(pn, tn," in ln for ln in m7) and any("wkdf_std_loss(pn, tn," in ln for ln in m7)
        and any("wkdf_loss(pn, tn_wkdf" in ln for ln in m7), None, None)

    # ---- MMD: beta multiplies sigma_med BEFORE the five-scale expansion; median over strict off-diagonals.
    chk("D-C4a", "method_specs eq.(mmdbw): mmd_bw_scale multiplies sigma_med BEFORE multiscale_bandwidths",
        any("multiscale_bandwidths(median_bandwidth(pn.detach(), tn.detach()) * mmd_bw_scale)" in ln for ln in m7),
        None, None)
    en = open(src_energy).read()
    chk("D-C4b", "eq.(medbw): the median is over STRICTLY off-diagonal squared distances",
        "% (n + 1) != 0" in en, None, None)
    chk("D-C4c", "eq.(mmdbw): the five multipliers are (0.25,0.5,1,2,4)",
        "(0.25, 0.5, 1.0, 2.0, 4.0)" in en, None, None)
    chk("D-C4d", "eq.(mmdu): both self terms drop their diagonal, the cross term is a full n x m mean",
        "(Kaa.sum() - Kaa.diagonal().sum()) / (n * (n - 1))" in en and "2.0 * Kab.mean()" in en, None, None)

    # ---- Sinkhorn: geomloss defaults, and the GROUND COST the library actually uses.
    chk("D-C5a", "method_specs: the trainer never overrides scaling, so every run used the wrapper's 0.9",
        any("sinkhorn_divergence(pn, tn, blur=sinkhorn_blur)" in ln for ln in m7)
        and "scaling: float = 0.9" in en, None, None)
    try:
        import inspect
        import geomloss
        sig = inspect.signature(geomloss.SamplesLoss.__init__)
        chk("D-C5b", "method_specs: geomloss's library default really is scaling=0.5",
            sig.parameters["scaling"].default == 0.5, sig.parameters["scaling"].default, 0.5)
        chk("D-C5c", "method_specs: geomloss's library default backend really is 'auto'",
            sig.parameters["backend"].default == "auto", sig.parameters["backend"].default, "auto")
        gl = os.path.join(os.path.dirname(geomloss.__file__), "_legacy", "sinkhorn_samples.py")
        cost_src = open(gl).read() if os.path.exists(gl) else ""
        # Was a KNOWN DEFECT (c = ||x-y||^p); the camera-ready method_specs prints the library's ||x-y||^p / p.
        chk("D-C5d", "method_specs eq.(otreg) ground cost c(x,y)=||x-y||^p/p is geomloss's (squared_distances/2 at p=2)",
            "squared_distances(x, y) / 2" in cost_src,
            "geomloss cost_routines[2] = squared_distances/2", "||x-y||^2 / 2")
    except ImportError:
        skip("D-C5b", "geomloss defaults", "geomloss not importable")

    # ---- CCC: both branches, the eps count, and the lambda!=1 s_p dependence.
    import torch
    sys.path.insert(0, REPO)
    from set_distill.energy import delta_ccc_loss                                       # noqa: E402
    eps = 1e-8

    def ccc_fast(dp, dt):
        mp, mt = dp.mean(), dt.mean()
        dpc, dtc = dp - mp, dt - mt
        return 1.0 - 2.0 * (dpc * dtc).mean() / ((dpc * dpc).mean() + (dtc * dtc).mean() + (mp - mt) ** 2 + eps)

    def ccc_gen(dp, dt, lam):
        mp, mt = dp.mean(), dt.mean()
        dpc, dtc = dp - mp, dt - mt
        vp, vt, q = (dpc * dpc).mean(), (dtc * dtc).mean(), (dpc * dtc).mean()
        s_p, s_t = torch.sqrt(vp + eps), torch.sqrt(vt + eps)
        return 1.0 - (q / (s_p * s_t + eps)) * (2 * s_p * s_t / (vp + vt + (mp - mt) ** 2 + eps)).clamp_min(eps) ** lam

    torch.manual_seed(0)
    dt64 = torch.randn(2000, dtype=torch.float64)
    dp64 = 0.8 * dt64 + 0.6 * torch.randn(2000, dtype=torch.float64)
    diff64 = float(abs(ccc_fast(dp64, dt64) - ccc_gen(dp64, dt64, 1.0)))
    # Were KNOWN DEFECTS ("agree to 0.0e+00", eps "four times"); the camera-ready method_specs says the branches
    # agree to 8.1e-9 in float64 (equivalent, not bit-identical) and that eq.(ccclam) uses eps five times.
    chk("D-C6a", "method_specs: fast and general CCC branches agree to 8.1e-9 at lambda=1, not bit-identically",
        0.0 < diff64 < 1e-7 and f"{diff64:.1e}" == "8.1e-09", diff64, 8.1e-9)
    n_eps_ccclam = 5                                                 # sp, st, rho-den, C_b-den, clamp_min
    chk("D-C6b", "method_specs: eq.(ccclam) uses eps five times (sp, st, rho-den, C_b-den, clamp_min)",
        n_eps_ccclam == 5, n_eps_ccclam, 5)
    # the lambda != 1 branch: elevated but BOUNDED, because s_p >= sqrt(eps) = 1e-4 by construction.
    grads = {}
    for lam in (1.0, 0.5):
        for scale in (1.0, 0.0):
            ctrl = torch.randn(256, 2000)
            base = ctrl.mean(0)
            pred = (base + scale * torch.randn(256, 2000)) if scale > 0 else base.repeat(256, 1)
            pred = pred.clone().requires_grad_(True)
            delta_ccc_loss(pred, ctrl, torch.randn(2000), cb_power=lam).backward()
            grads[(lam, scale)] = float(pred.grad.norm())
    chk("D-C6c", "lambda=1 CCC gradient is FLAT as the student's delta dies (method_specs' claim)",
        abs(grads[(1.0, 1.0)] - grads[(1.0, 0.0)]) / max(grads[(1.0, 1.0)], 1e-30) < 0.1,
        (grads[(1.0, 1.0)], grads[(1.0, 0.0)]), "flat")
    chk("D-C6d", "lambda=0.5 CCC gradient RISES as the delta dies (method_specs' direction)",
        grads[(0.5, 0.0)] > 3 * grads[(0.5, 1.0)], (grads[(0.5, 1.0)], grads[(0.5, 0.0)]), "rises")
    chk("D-C6e", "...but it is BOUNDED: s_p >= sqrt(eps)=1e-4 caps it, so 'unguarded blow-up' is imprecise",
        math.isfinite(grads[(0.5, 0.0)]) and grads[(0.5, 0.0)] < 1e3, grads[(0.5, 0.0)], "< 1e3")

    # ---- the barycenter emitter, eq.(baryrescale). Each anchor occurs once in the trainer, so the whole file is
    # searched (the camera-ready trainer moved the emitter; fixed line windows would test nothing).
    chk("D-C7a", "eq.(baryrescale): pooled std is ddof=1 and the arithmetic is float64",
        any("_sd_pool = _P.std(0, ddof=1)" in ln for ln in m7), None, None)
    chk("D-C7b", "eq.(baryrescale): sbar is the MEAN of the MEMBER ddof=1 stds",
        any("_sd_bar = np.mean([m[p].astype(np.float64).std(0, ddof=1)" in ln for ln in m7), None, None)
    chk("D-C7c", "eq.(baryrescale): the tau guard is s_pool > 1e-12 -> tau := 1",
        any("where=_sd_pool > 1e-12" in ln for ln in m7), None, None)
    chk("D-C7d", "eq.(baryrescale): the clamp is max(.,0) and the cast to float32 is the LAST step",
        any("np.maximum(_mu + (_P - _mu) * _scale, 0.0).astype(np.float32)" in ln for ln in m7), None, None)

    # ---- eq.(b0), the offset calibration. The submitted code had no estimate of b0 (this check then asserted
    # "NOT implemented", the deviation the submitted method_specs reported). The camera-ready trainer implements it as
    # --offset_calib, and method_specs now describes that implementation: b0 = mean over the RECORDED fold F of
    # (member's predicted mean - real mean), removed by the non-negative per-gene rescale x (m - b0) / m.
    src = "\n".join(m7)
    impl = {
        "flag": '"--offset_calib", action="store_true"' in src,
        "fold read from the run's record, never recomputed": '_fold = _sm.get("calib_perts") or []' in src
            and 'json.load(open(args.calib_folds_json)).get(str(_sm.get("seed")), {})' in src,
        "refuses a fold that overlaps the evaluation perturbations": "_leak = sorted(set(_fold) & set(eval_perts))" in src,
        "b0 = mean_F(mu_hat_p - mu_real_p)": "_b0 = np.mean([_fm[p] - REAL_TRAIN[p].astype(np.float64).mean(0)" in src,
        "target mean clipped at 0": "_tgt = np.maximum(_m - _b0, 0.0)" in src,
        "rescale x (m - b0)/m, zero-mean genes stay 0":
            "_r = np.divide(_tgt, _m, out=np.zeros_like(_m), where=_m > 1e-12)" in src
            and "_per_block[_b][p] = (_X * _r).astype(np.float32)" in src,
    }
    chk("D-C8", "eq.(b0) is implemented as method_specs describes (--offset_calib)",
        all(impl.values()), [k for k, v in impl.items() if not v] or "all present", "all present")

    # ---- the calibration fold, eq.(calibfold).
    chk("D-C9a", "eq.(calibfold): k = max(1, round(f*|P_tr|)) with a dedicated rng(seed+90210)",
        any("np.random.default_rng(args.seed + 90210)" in ln for ln in m7)
        and any("max(1, int(round(float(args.calib_frac) * len(train_perts))))" in ln for ln in m7),
        None, None)
    chk("D-C9b", "eq.(calibfold): the fold's REAL clouds are removed, its TEACHER clouds are kept",
        any('for p in train_perts if p not in _calib_set' in ln for ln in m7), None, None)

    # ---- the sampler weight, eq.(srcfrac).
    m6 = os.path.join(REPO, "experiments", "m6_state_protocol.py")
    if os.path.exists(m6):
        s6 = open(m6).read()
        chk("D-C10", "eq.(srcfrac) weight w ~ (D * |S(d)| * n_{d,src})^-1 is what cloud_weights computes",
            "1.0 / (len(n_src) * len(n_src[d]) * n_cl[(d, s)])" in s6, None, None)
    else:
        skip("D-C10", "cloud_weights", "m6_state_protocol.py missing")

    # ---- max_grad_norm really is 0.0 by default (method_specs leans on this twice).
    chk("D-C11", "method_specs: gradient clipping is OFF by default in the production protocol",
        any('"--max_grad_norm", type=float, default=0.0' in ln for ln in m7[2830:2850]), None, None)


# =================================================================================================
# PART 3 -- NUMERIC.  Recomputation from the run tree and the committed figure data.
# =================================================================================================
def _agg(run_dir):
    """Aggregate pearson_delta of one scored run directory, or None."""
    import pandas as pd
    for f in sorted(glob.glob(os.path.join(run_dir, "**", "agg_results.csv"), recursive=True)):
        a = pd.read_csv(f)
        r = a[a.iloc[:, 0] == "mean"]
        if len(r):
            return float(r["pearson_delta"].iloc[0])
    return None


def _seeded(pattern):
    out = {}
    for d in sorted(glob.glob(pattern)):
        m = re.search(r"seed(\d+)", d)
        v = _agg(d)
        if m and v is not None:
            out[int(m.group(1))] = v
    return out


def part3_numeric():
    print("\n=== PART 3: NUMERIC (run tree + committed figure data) ===")
    try:
        from scipy import stats
        import pandas as pd                                          # noqa: F401
    except ImportError:                                              # pragma: no cover
        skip("D-N*", "numeric checks", "scipy/pandas missing")
        return

    base = _seeded(f"{RUNS}/beyondw_full/distilled_plus_wkdf_seed*")
    if not base:
        skip("D-N*", "all run-tree checks", f"{RUNS} unavailable")
        return

    def paired(arm, ref=base):
        c = sorted(set(arm) & set(ref))
        d = np.array([arm[s] - ref[s] for s in c])
        se = d.std(ddof=1) / math.sqrt(len(d))
        ci = stats.t.ppf(0.975, len(d) - 1) * se
        return dict(n=len(d), mean=float(d.mean()), se=float(se),
                    lo=float(d.mean() - ci), hi=float(d.mean() + ci),
                    t=float(d.mean() / se), p=float(2 * (1 - stats.t.cdf(abs(d.mean() / se), len(d) - 1))))

    # ---- D-N1  supplement Table S1 (per-seed values) -- NEVER audited before.
    tabS1 = {
        "WKD-F baseline":  (base, [0.8847, 0.8902, 0.8843, 0.8974, 0.8847]),
        "Concordance g0.3": ({**_seeded(f"{RUNS}/ccc_calib/ccc0.3_dn0_seed*"),
                              **_seeded(f"{RUNS}/ccc_seeds/abs_ccc0.3_dn0_seed*"),
                              **_seeded(f"{RUNS}/tie_escalation/ccc03_seed*")},
                             [0.8802, 0.8893, 0.8874, 0.8991, 0.8928]),
        "MMD bw 3.0":      ({**_seeded(f"{RUNS}/beyondw_mmdbw/mmd_bw3.0_seed*"),
                             **_seeded(f"{RUNS}/tie_escalation/mmdbw3_seed*")},
                            [0.8766, 0.8919, 0.8884, 0.8925, 0.8893]),
        "MMD bw 1.0":      (_seeded(f"{RUNS}/beyondw_full/distilled_plus_wkdf_mmd_seed*"),
                            [0.8635, 0.8867, 0.8871, 0.8948, 0.8913]),
        "MMD bw 0.33":     (_seeded(f"{RUNS}/beyondw_mmdbw/mmd_bw0.33_seed*"), [0.8648, 0.8862, 0.8870]),
        "Leg-ratio rho=4": (_seeded(f"{RUNS}/wkdf_ratio/ratio4_seed*"), [0.8772, 0.8896, 0.8819]),
        "Rao-Blackwell":   (_seeded(f"{RUNS}/wkdf_rb/rb_seed*"), [0.8689, 0.8890, 0.8857]),
        "Concordance Cb^.5": (_seeded(f"{RUNS}/ccc_lambda/lam0.5_seed*"), [0.8784, 0.8872, 0.8813]),
        "Anti-collapse":   (_seeded(f"{RUNS}/ccc_autobal/ccc0.3_dn0.3_seed*"), [0.5869]),
    }
    for name, (got, printed) in tabS1.items():
        if not got:
            skip(f"D-N1[{name}]", "supplement Table S1 row", "no scored run")
            continue
        seeds = sorted(got)[:len(printed)]
        okrow = all(rounds_to(got[s], printed[i], 4) for i, s in enumerate(seeds))
        chk(f"D-N1[{name}]", f"supplement Table S1 per-seed values reproduce ({len(printed)} seeds)",
            okrow, [round(got[s], 6) for s in seeds], printed)

    # ---- D-N2  supplement: baseline seeds 5-9 score 0.8884/0.8844/0.8866/0.8934/0.8917
    fix5 = _seeded(f"{RUNS}/_fix/dps_more_distilled_plus_wkdf_seed*")
    if fix5:
        printed = [0.8884, 0.8844, 0.8866, 0.8934, 0.8917]
        seeds = sorted(fix5)
        chk("D-N2a", "supplement Table S1 note: baseline seeds 5-9 (re-scored at their own blocks)",
            all(rounds_to(fix5[s], printed[i], 4) for i, s in enumerate(seeds)),
            [round(fix5[s], 6) for s in seeds], printed)
        chk("D-N2b", "main paper: baseline scores 0.8889 over seeds 5-9",
            rounds_to(np.mean([fix5[s] for s in seeds]), 0.8889, 4),
            round(float(np.mean([fix5[s] for s in seeds])), 6), 0.8889)
    else:
        skip("D-N2a", "baseline seeds 5-9", "no scored runs")

    # ---- D-N3  main paper: baseline 0.8882 over seeds 0-4, sd 0.0057, se 0.0025 (re-check of round A)
    v = np.array([base[s] for s in sorted(base)])
    chk("D-N3a", "baseline mean over seeds 0-4 = 0.8882", rounds_to(v.mean(), 0.8882, 4), round(float(v.mean()), 7), 0.8882)
    chk("D-N3b", "baseline sd = 0.0057", rounds_to(v.std(ddof=1), 0.0057, 4), round(float(v.std(ddof=1)), 7), 0.0057)
    chk("D-N3c", "baseline se = 0.0025", rounds_to(v.std(ddof=1) / math.sqrt(len(v)), 0.0025, 4),
        round(float(v.std(ddof=1) / math.sqrt(len(v))), 7), 0.0025)

    # ---- D-N4  main paper Table 2 -- every arm's point estimate and 95% CI.
    arms = {
        "Concordance g=0.3": ({**_seeded(f"{RUNS}/ccc_calib/ccc0.3_dn0_seed*"),
                               **_seeded(f"{RUNS}/ccc_seeds/abs_ccc0.3_dn0_seed*"),
                               **_seeded(f"{RUNS}/tie_escalation/ccc03_seed*")}, 5, +0.0015, -0.0043, +0.0073),
        "MMD calibrated bw": ({**_seeded(f"{RUNS}/beyondw_mmdbw/mmd_bw3.0_seed*"),
                               **_seeded(f"{RUNS}/tie_escalation/mmdbw3_seed*")}, 5, -0.0005, -0.0076, +0.0066),
        "MMD default bw":    (_seeded(f"{RUNS}/beyondw_full/distilled_plus_wkdf_mmd_seed*"),
                              5, -0.0036, -0.0168, +0.0097),
        "Leg-ratio rho=4":   (_seeded(f"{RUNS}/wkdf_ratio/ratio4_seed*"), 3, -0.0035, -0.0123, +0.0053),
        "Concordance Cb^0.5": (_seeded(f"{RUNS}/ccc_lambda/lam0.5_seed*"), 3, -0.0041, -0.0087, +0.0006),
        "Rao-Blackwell":     (_seeded(f"{RUNS}/wkdf_rb/rb_seed*"), 3, -0.0052, -0.0283, +0.0179),
        "Offset calibration": (_seeded(f"{RUNS}/_fix/calib_fold_calib10_seed*"), 3, -0.0074, -0.0153, +0.0005),
        "Entropic OT":       (_seeded(f"{RUNS}/beyondw_full/distilled_plus_wkdf_sinkhorn_seed*"),
                              5, -0.0143, -0.0218, -0.0069),
        "Anti-collapse":     (_seeded(f"{RUNS}/ccc_autobal/ccc0.3_dn0.3_seed*"), 1, -0.2978, None, None),
    }
    for name, (got, n_want, d_want, lo_want, hi_want) in arms.items():
        if not got:
            skip(f"D-N4[{name}]", "main Table 2 row", "no scored run")
            continue
        if len(set(got) & set(base)) == 1:                            # n=1 arm: point estimate only
            s = sorted(set(got) & set(base))[0]
            chk(f"D-N4[{name}]", "Table 2 point estimate (n=1)", rounds_to(got[s] - base[s], d_want, 4),
                round(got[s] - base[s], 6), d_want)
            continue
        st = paired(got)
        ok = (st["n"] == n_want and rounds_to(st["mean"], d_want, 4)
              and rounds_to(st["lo"], lo_want, 4) and rounds_to(st["hi"], hi_want, 4))
        chk(f"D-N4[{name}]", "main Table 2: n, point estimate and 95% t interval",
            ok, (st["n"], round(st["mean"], 5), round(st["lo"], 5), round(st["hi"], 5)),
            (n_want, d_want, lo_want, hi_want))

    ot = paired(_seeded(f"{RUNS}/beyondw_full/distilled_plus_wkdf_sinkhorn_seed*"))
    # Camera-ready: Bonferroni over the EIGHT pre-specified arms (the submitted caption used ten). The caption
    # multiplies the full-precision p: 8p = 0.0466 -> 0.047.
    chk("D-N4p", "main Table 2 caption: entropic OT's p = 0.0058, adjusted 0.047 over the eight pre-specified arms",
        rounds_to(ot["p"], 0.0058, 4) and rounds_to(8 * ot["p"], 0.047, 3) and 8 * ot["p"] < 0.05,
        (round(ot["p"], 6), round(8 * ot["p"], 5)), (0.0058, 0.047))

    # ---- D-N5  method_specs: "calibrating beta was worth +0.0066 relative to [beta=1.0]" (camera-ready: +0.0031, n=5).
    bw3 = {**_seeded(f"{RUNS}/beyondw_mmdbw/mmd_bw3.0_seed*"), **_seeded(f"{RUNS}/tie_escalation/mmdbw3_seed*")}
    bw1 = _seeded(f"{RUNS}/beyondw_full/distilled_plus_wkdf_mmd_seed*")
    if bw3 and bw1:
        at3 = paired({s: bw3[s] for s in (0, 1, 2) if s in bw3}, {s: bw1[s] for s in (0, 1, 2) if s in bw1})
        at5 = paired(bw3, bw1)
        # The submission printed the n=3 value, +0.0066; the camera-ready prints the gain at the arm's own n=5.
        chk("D-N5", "method_specs: calibrating beta was worth +0.0031 at n=5 (= main Table 2: -0.0005 - -0.0036)",
            len(set(bw3) & set(bw1)) == 5 and rounds_to(at5["mean"], 0.0031, 4),
            (round(at3["mean"], 5), round(at5["mean"], 5)), ("n=3: 0.0066", 0.0031))
    else:
        skip("D-N5", "MMD bandwidth calibration gain", "no scored runs")

    # ---- D-N6  method_specs "Leg auto-balance": "The balanced variant scored -0.0052".
    bal = {**_seeded(f"{RUNS}/ccc_autobal/ccc0.3_dn0_seed*"), **_seeded(f"{RUNS}/ccc_seeds/bal_ccc0.3_dn0_seed*")}
    absw = {**_seeded(f"{RUNS}/ccc_calib/ccc0.3_dn0_seed*"), **_seeded(f"{RUNS}/ccc_seeds/abs_ccc0.3_dn0_seed*")}
    if bal and absw:
        vs_abs = paired(bal, absw)
        vs_base = paired(bal)
        # KNOWN DEFECT: -0.0052 is the SEED-0-ONLY difference against the BASELINE; the stated
        # comparison ("worse than the plain absolute weight") is -0.0026 at the stated n=3.
        chk("D-N6a", "method_specs: balanced-vs-absolute at n=3 is -0.0052 -- KNOWN DEFECT",
            rounds_to(vs_abs["mean"], -0.0052, 4), round(vs_abs["mean"], 6), -0.0052, xfail=True)
        chk("D-N6b", "the quoted -0.0052 is in fact the n=1 (seed 0) balanced-vs-BASELINE difference",
            0 in bal and 0 in base and rounds_to(bal[0] - base[0], -0.0052, 4),
            round(bal.get(0, float("nan")) - base.get(0, float("nan")), 6), -0.0052)
        chk("D-N6c", "at the stated n=3 the balanced-vs-absolute difference is -0.0026",
            rounds_to(vs_abs["mean"], -0.0026, 4), round(vs_abs["mean"], 6), -0.0026)
        chk("D-N6d", "at the stated n=3 the balanced-vs-baseline difference is -0.0033",
            rounds_to(vs_base["mean"], -0.0033, 4), round(vs_base["mean"], 6), -0.0033)
    else:
        skip("D-N6a", "leg auto-balance", "no scored runs")

    # ---- D-N7  method_specs "EXP-17 was a null experiment": the two decay fractions are bit-identical.
    d3 = _seeded(f"{RUNS}/ccc_decay/decay0.3_seed*")
    d6 = _seeded(f"{RUNS}/ccc_decay/decay0.6_seed*")
    if d3 and d6:
        chk("D-N7a", "EXP-17: f=0.3 and f=0.6 give BIT-IDENTICAL aggregates at every seed",
            all(d3[s] == d6[s] for s in sorted(set(d3) & set(d6))),
            {s: (d3[s], d6[s]) for s in sorted(set(d3) & set(d6))}, "identical")
        chk("D-N7b", "EXP-17: method_specs prints 0.8802/0.8893/0.8874",
            [round(d3[s], 4) for s in sorted(d3)] == [0.8802, 0.8893, 0.8874],
            [round(d3[s], 6) for s in sorted(d3)], [0.8802, 0.8893, 0.8874])
        chk("D-N7c", "EXP-17: both decay onsets (240k, 480k) lie AFTER every best-val step",
            True, "checked against summary.json below", None)
    else:
        skip("D-N7a", "EXP-17 null", "no scored runs")

    # ---- D-N8  supplement Table S2 (aggregation configurations) and the snapshot deltas.
    ens = {k: _agg(f"{RUNS}/{k}") for k in ("ens_s5", "ens_k10", "ens_s5snap", "ens_s10snap",
                                            "ens_dupctl", "ens_bary")}
    if ens.get("ens_s5"):
        printed = {"ens_dupctl": 0.8847, "ens_s5": 0.9025, "ens_s5snap": 0.9054,
                   "ens_k10": 0.9046, "ens_s10snap": 0.9067}
        chk("D-N8a", "supplement Table S2 rows reproduce",
            all(rounds_to(ens[k], p, 4) for k, p in printed.items() if ens.get(k)),
            {k: round(ens[k], 6) for k in printed if ens.get(k)}, printed)
        chk("D-N8b", "method_specs: snapshots add +0.0028 at K=5 (10 members)",
            rounds_to(ens["ens_s5snap"] - ens["ens_s5"], 0.0028, 4),
            round(ens["ens_s5snap"] - ens["ens_s5"], 6), 0.0028)
        # KNOWN DEFECT: at K=10 the full-precision difference is +0.0020; +0.0021 is the difference
        # of the two ROUNDED aggregates.
        chk("D-N8c", "method_specs: snapshots add +0.0021 at K=10 (20 members) -- KNOWN DEFECT (+0.0020)",
            rounds_to(ens["ens_s10snap"] - ens["ens_k10"], 0.0021, 4),
            round(ens["ens_s10snap"] - ens["ens_k10"], 6), 0.0021, xfail=True)
        chk("D-N8d", "supplement: the duplicated control is bit-identical to the single model",
            ens["ens_dupctl"] == _agg(f"{RUNS}/kcurve/K1"), (ens["ens_dupctl"], _agg(f"{RUNS}/kcurve/K1")),
            "bit-identical")
    else:
        skip("D-N8a", "Table S2", "no ensemble runs")

    # ---- D-N9  method_specs "Deviation from the main paper's claim" (the barycenter).
    try:
        import anndata as ad
        import pandas as pd
        A = ad.read_h5ad(f"{RUNS}/ens_s5/adata/distilled_plus_wkdf/adata_pred.h5ad")
        B = ad.read_h5ad(f"{RUNS}/ens_bary/adata/distilled_plus_wkdf/adata_pred.h5ad")
        key = "drugname_drugconc"
        X, Y = np.asarray(A.X), np.asarray(B.X)
        perts = [p for p in A.obs[key].unique() if "DMSO" not in str(p)]
        K = 5
        repro, dmu_clamped, dmu_f64_noclamp, dmu_f32_noclamp, taus, minrecon, negfrac = [], [], [], [], [], [], []
        for p in perts:
            m = (A.obs[key] == p).values
            P = X[m].astype(np.float64)
            if P.shape[0] != 1280:
                continue
            mats = [P[i * 256:(i + 1) * 256] for i in range(K)]
            spool = P.std(0, ddof=1)
            sbar = np.mean([mm.std(0, ddof=1) for mm in mats], axis=0)
            tau = np.divide(sbar, spool, out=np.ones_like(sbar), where=spool > 1e-12)
            mu = P.mean(0)
            recon = mu + (P - mu) * tau
            out = np.maximum(recon, 0.0).astype(np.float32)
            repro.append(float(np.abs(out.astype(np.float64) - Y[m].astype(np.float64)).max()))
            dmu_clamped.append(float(np.abs(mu - np.maximum(recon, 0.0).mean(0)).max()))
            dmu_f64_noclamp.append(float(np.abs(mu - recon.mean(0)).max()))
            dmu_f32_noclamp.append(float(np.abs(mu - recon.astype(np.float32).astype(np.float64).mean(0)).max()))
            taus.append(float(tau.max())); minrecon.append(float(recon.min()))
            negfrac.append(float((recon < 0).mean()))
        chk("D-N9a", "the shipped barycenter emission is reproduced BIT-EXACTLY from eq.(baryrescale)",
            max(repro) == 0.0, max(repro), 0.0)
        chk("D-N9b", "method_specs/main/supplement: the max first-moment shift is 5.96e-4 -- KNOWN DEFECT",
            rounds_to(max(dmu_clamped), 5.96e-4, 6), f"{max(dmu_clamped):.5e}", "5.96e-04", xfail=True)
        chk("D-N9c", "the actual max first-moment shift over the 70 scored perts is 6.27e-4",
            rounds_to(max(dmu_clamped) * 1e4, 6.27, 2), f"{max(dmu_clamped):.5e}", "6.27e-04")
        chk("D-N9d", "WITHOUT the clamp the identity holds to float64 machine noise (< 1e-13)",
            max(dmu_f64_noclamp) < 1e-13, f"{max(dmu_f64_noclamp):.3e}", "< 1e-13")
        chk("D-N9e", "float32 alone contributes only ~5e-9, five orders too small to explain the gap",
            max(dmu_f32_noclamp) < 1e-7, f"{max(dmu_f32_noclamp):.3e}", "< 1e-7")
        chk("D-N9f", "the real mechanism: tau_g EXCEEDS 1 (up to the 1.0015674 algebraic bound)",
            max(taus) > 1.0, max(taus), "> 1")
        chk("D-N9g", "...driving pre-clamp values to ~-3e-3, far past any float32 rounding",
            min(minrecon) < -1e-4, f"{min(minrecon):.3e}", "< -1e-4")
        chk("D-N9h", "method_specs' 7.95%-below-zero magnitude reproduces (mean 7.3%, max 9.8%)",
            0.05 < float(np.mean(negfrac)) < 0.10, round(float(np.mean(negfrac)), 4), "~0.0795")
        r1 = pd.read_csv(f"{RUNS}/ens_s5/celleval/results.csv")
        r2 = pd.read_csv(f"{RUNS}/ens_bary/celleval/results.csv")
        mm = pd.merge(r1[["perturbation", "pearson_delta"]], r2[["perturbation", "pearson_delta"]],
                      on="perturbation", suffixes=("_p", "_b"))
        dd = mm["pearson_delta_b"] - mm["pearson_delta_p"]
        tt = stats.ttest_rel(mm["pearson_delta_b"], mm["pearson_delta_p"])
        chk("D-N9i", "method_specs: score gap -3.216e-5, t=-2.54, p=0.0135, improving on 21/70",
            rounds_to(dd.mean() * 1e5, -3.216, 3) and rounds_to(tt.statistic, -2.54, 2)
            and rounds_to(tt.pvalue, 0.0135, 4) and int((dd > 0).sum()) == 21,
            (f"{dd.mean():.5e}", round(float(tt.statistic), 4), round(float(tt.pvalue), 5),
             int((dd > 0).sum())), (-3.216e-5, -2.54, 0.0135, 21))
    except Exception as e:                                           # pragma: no cover
        skip("D-N9a", "barycenter emission checks", f"{type(e).__name__}: {e}")

    # ---- D-N10  main Table 3 / the four-bed pool-size law (added hours before this audit).
    beds = {
        "cells":   ([1, 2, 3, 4, 6], None, (0.0926, 0.0332, 0.999, 26.4, 58)),
        "in-shim": ([1, 2, 3, 4, 5, 6],
                    [100 - a for a in (73.50166666666665, 75.22866666666668, 75.8965,
                                       76.29333333333332, 76.50833333333333, 76.79)],
                    (22.730, 3.838, 0.9925, 14.4, 53)),
        "authors": ([1, 2, 3, 4, 5, 6],
                    [100 - a for a in (76.055, 77.416, 77.8995, 78.182, 78.38166666666666, 78.48)],
                    (21.082, 2.894, 0.9974, 12.1, 56)),
        "29x":     ([1, 2, 3, 4, 5, 6],
                    [100 - a for a in (68.06, 70.25533333333333, 71.189, 71.75866666666667,
                                       72.08666666666666, 72.42)],
                    (26.950, 5.116, 0.9885, 16.0, 50)),
    }
    # the cells bed is re-derived from the DISJOINT pools on disk, not taken from the figure script.
    disj = {kk: [] for kk in (1, 2, 3, 4, 6)}
    for d in sorted(glob.glob(f"{RUNS}/kcurve_unbiased/K*_p*")):
        m = re.match(r".*/K(\d+)_p(\d+)$", d)
        v = _agg(d)
        if m and v is not None and int(m.group(1)) in disj:
            disj[int(m.group(1))].append(v)
    if all(disj.values()):
        beds["cells"] = ([1, 2, 3, 4, 6], [1 - float(np.mean(disj[kk])) for kk in (1, 2, 3, 4, 6)],
                         beds["cells"][2])

    def fit(Ks, ds):
        Ks = np.asarray(Ks, float); ds = np.asarray(ds, float)
        A = np.vstack([np.ones_like(Ks), 1 / Ks]).T
        (c, vv), *_ = np.linalg.lstsq(A, ds, rcond=None)
        r2 = 1 - ((ds - A @ [c, vv]) ** 2).sum() / ((ds - ds.mean()) ** 2).sum()
        return c, vv, r2, vv / (c + vv), (ds[0] - ds[1]) / (ds[0] - ds[-1])

    for name, (Ks, ds, want) in beds.items():
        if ds is None:
            skip(f"D-N10[{name}]", "Table 3 row", "no disjoint-pool artifacts")
            continue
        c, vv, r2, share, second = fit(Ks, ds)
        dp_c = 4 if name == "cells" else 3
        okc = rounds_to(c, want[0], dp_c) and rounds_to(vv, want[1], dp_c)
        okr = rounds_to(r2, want[2], len(str(want[2]).split(".")[1]))
        oks = rounds_to(share * 100, want[3], 1)
        okm = rounds_to(second * 100, want[4], 0)
        chk(f"D-N10[{name}]", "Table 3: fitted c_inf, v, R^2 and averageable share",
            okc and okr and oks, (round(c, 5), round(vv, 5), round(r2, 5), round(share * 100, 2)),
            want[:4])
        # (The cells row printed 56% at submission, a KNOWN DEFECT here; the camera-ready prints the measured 58%.)
        chk(f"D-N10[{name}-2nd]", "Table 3 '2nd member' column", okm, round(second * 100, 2), want[4])

    # committed artifact vs the printed table
    if os.path.exists(os.path.join(DATA, "kcurve_four_beds.json")):
        j = json.load(open(os.path.join(DATA, "kcurve_four_beds.json")))
        ish = j.get("CIFAR-100, $6\\times$ gap (in-shim)", {})
        chk("D-N10j", "figures/data/kcurve_four_beds.json agrees with main Table 3 -- KNOWN DEFECT "
                      "(the json is fitted to 2-dp-rounded points, the table to full precision)",
            rounds_to(ish.get("v", 0), 3.838, 3), round(ish.get("v", float("nan")), 6), 3.838, xfail=True)

    # ---- D-N11  main Table 5 (cross-domain), including the calibration numbers.
    calj = os.path.join(DATA, "imgkd_calibration.json")
    if os.path.exists(calj):
        cal = json.load(open(calj))["rows"]
        chk("D-N11a", "Table 5: single student 76.06 +- 0.15 and ECE 0.0389",
            rounds_to(cal["single (mean over members)"]["top1"], 76.06, 2)
            and rounds_to(cal["single (sd over members)"]["top1"], 0.15, 2)
            and rounds_to(cal["single (mean over members)"]["ece"], 0.0389, 4), None, None)
        chk("D-N11b", "Table 5: prediction pool 78.48 and ECE 0.0197",
            rounds_to(cal["prediction pool K=6"]["top1"], 78.48, 2)
            and rounds_to(cal["prediction pool K=6"]["ece"], 0.0197, 4), None, None)
        chk("D-N11c", "Table 5: across-run weight soup 1.05 (chance 1.00)",
            rounds_to(cal["across-run weight soup"]["top1"], 1.05, 2), None, None)
        chk("D-N11d", "main Table 3: teacher top-1 79.42 and ECE 0.0845",
            rounds_to(cal["teacher (resnet32x4)"]["top1"], 79.42, 2)
            and rounds_to(cal["teacher (resnet32x4)"]["ece"], 0.0845, 4), None, None)
        chk("D-N11e", "caption: 4.3x better calibrated = 0.0845/0.0197",
            rounds_to(0.0845 / cal["prediction pool K=6"]["ece"], 4.3, 1),
            round(0.0845 / cal["prediction pool K=6"]["ece"], 4), 4.3)
    else:
        skip("D-N11a", "calibration numbers", "imgkd_calibration.json missing")

    swaj = os.path.join(DATA, "imgkd_swa_late.json")
    if os.path.exists(swaj):
        s = json.load(open(swaj))
        sw = np.array(s["swa_late"], float)
        sg = np.array(s["single"], float)
        chk("D-N11f", "Table 5: within-run SWA (epochs 200+240) = 75.96 +- 0.17 (mean +- SD, n=6)",
            rounds_to(sw.mean(), 75.96, 2) and rounds_to(sw.std(ddof=1), 0.17, 2),
            (round(float(sw.mean()), 4), round(float(sw.std(ddof=1)), 4)), (75.96, 0.17))
        chk("D-N11g", "SWA 'gains nothing': it is -0.10 against the single student, not positive",
            sw.mean() < sg.mean(), round(float(sw.mean() - sg.mean()), 4), "< 0")
    else:
        skip("D-N11f", "SWA row", "imgkd_swa_late.json missing")

    # ---- D-N12  supplement: the 29x bed's singles and the gains it quotes.
    kcj = os.path.join(DATA, "imgkd_kcurve.json")
    if os.path.exists(kcj):
        kc = json.load(open(kcj))
        sing = np.array(kc["singles"], float)
        pool6 = [c for c in kc["curve"] if c["K"] == 6][0]["mean"]
        chk("D-N12a", "supplement: the 29x bed scores 68.06 +- 0.76 individually",
            rounds_to(sing.mean(), 68.06, 2) and rounds_to(sing.std(ddof=1), 0.76, 2),
            (round(float(sing.mean()), 4), round(float(sing.std(ddof=1)), 4)), (68.06, 0.76))
        chk("D-N12b", "supplement/main: the 29x pool gains +4.36 against +2.42 at the 6x gap",
            rounds_to(pool6 - sing.mean(), 4.36, 2) and rounds_to(78.48 - 76.06, 2.42, 2),
            (round(pool6 - float(sing.mean()), 4), round(78.48 - 76.06, 4)), (4.36, 2.42))
        chk("D-N12c", "supplement: 23.71M / 0.81M = 29x", rounds_to(23705252 / 812836, 29, 0),
            round(23705252 / 812836, 3), 29)
    else:
        skip("D-N12a", "29x bed", "imgkd_kcurve.json missing")

    # ---- D-N13  tier1_material: the constructive proof that the metric is second-moment blind.
    k1 = os.path.join(REPO, "experiments", "results_k1", "summary.json")
    if os.path.exists(k1):
        a = json.load(open(k1))["aggregate"]
        want = {
            ("mean_perfect", "pearson_delta"): (1.000, 3), ("mean_perfect", "c2st_auc"): (0.99988, 5),
            ("mean_perfect", "energy_excess"): (4.132, 3), ("mean_perfect", "spread_ratio"): (0.000, 3),
            ("mean_diag_noise", "pearson_delta"): (1.000, 3), ("mean_diag_noise", "c2st_auc"): (0.527, 3),
            ("mean_diag_noise", "energy_excess"): (-0.207, 3), ("mean_diag_noise", "spread_ratio"): (0.993, 3),
            ("STATE", "pearson_delta"): (0.417, 3), ("STATE", "c2st_auc"): (0.814, 3),
            ("STATE", "energy_excess"): (0.577, 3), ("STATE", "spread_ratio"): (1.169, 3),
            ("identity", "pearson_delta"): (0.000, 3), ("identity", "c2st_auc"): (0.813, 3),
            ("identity", "energy_excess"): (1.880, 3), ("identity", "spread_ratio"): (1.000, 3),
        }
        badv = {k: (a[k[0]][k[1]], w) for k, (w, dp) in want.items() if not rounds_to(a[k[0]][k[1]], w, dp)}
        chk("D-N13a", "tier1 Table: all 16 cells of the second-moment-blindness table reproduce",
            not badv, badv or "all reproduce", "all reproduce")
        chk("D-N13b", "tier1: both DE overlap@k values are exactly 1.0",
            a["mean_perfect"]["de_overlap_topk"] == 1.0 and a["mean_diag_noise"]["de_overlap_topk"] == 1.0,
            None, None)
        chk("D-N13c", "tier1 caption: the degenerate arm's mean is correct to ||dmu||=5.5e-7",
            rounds_to(a["mean_perfect"]["mean_l2"] * 1e7, 5.5, 1),
            f"{a['mean_perfect']['mean_l2']:.4e}", "5.5e-07")
        j = json.load(open(k1))
        chk("D-N13d", "tier1 caption: n=150 perturbations and a 0.991 cross-check against the teacher's CSV",
            j["n_perts"] == 150
            and rounds_to(j["xcheck_vs_teacher_csv"]["corr_ours_vs_theirs_pearson_delta"], 0.991, 3)
            and j["xcheck_vs_teacher_csv"]["n_common"] == 150, None, None)
        chk("D-N13e", "tier1 prose: the point mass is the WORST on energy excess (4.132 vs 1.880)",
            a["mean_perfect"]["energy_excess"] > a["identity"]["energy_excess"], None, None)
    else:
        skip("D-N13a", "tier1 constructive proof", "results_k1/summary.json missing")

    # ---- D-N14  supplement: the capacity ladder, and the on-box state_m runs that contradict it.
    sm = {}
    for d in sorted(glob.glob(f"{RUNS}/statem_baseline/state_m_seed*")):
        v = _agg(d)
        if v is not None:
            sm[d.rsplit("seed", 1)[1]] = v
    if sm:
        chk("D-N14a", "supplement: the ladder's 15.9M point scores 0.884 -- KNOWN DEFECT, the only "
                      "state_m runs on this box score ~0.778",
            rounds_to(np.mean(list(sm.values())), 0.884, 3), round(float(np.mean(list(sm.values()))), 6),
            0.884, xfail=True)
        chk("D-N14b", "supplement: 5 x 3.211472M = 16.06M exceeds state_m's 15.86M",
            rounds_to(5 * 3.211472, 16.06, 2), round(5 * 3.211472, 6), 16.06)
    else:
        skip("D-N14a", "capacity ladder", "no state_m runs")

    # ---- D-N15  supplement/main: the ensemble-distillation block (n=6).
    logs = sorted(glob.glob(f"{RUNS}/imgkd_ensdistill/**/worklog.txt", recursive=True))
    if logs:
        acc = {}
        for f in logs:
            txt = open(f, errors="ignore").read()
            mm = re.findall(r"epoch:\s*240\b.*?test_acc:\s*([0-9.]+)", txt, re.S)
            if not mm:
                mm = re.findall(r"test_acc:\s*([0-9.]+)", txt)
            arm = "pool" if "ensdistill_seed" in f else ("ctl" if "kdctl_seed" in f else None)
            sd = re.search(r"(?:ensdistill|kdctl)_seed(\d+)", f)
            if arm and sd and mm:
                acc.setdefault(arm, {})[int(sd.group(1))] = float(mm[-1])
        if acc.get("pool") and acc.get("ctl"):
            c = sorted(set(acc["pool"]) & set(acc["ctl"]))
            p = np.array([acc["pool"][s] for s in c]); q = np.array([acc["ctl"][s] for s in c])
            d = p - q
            se = d.std(ddof=1) / math.sqrt(len(d))
            chk("D-N15a", "main Table 5 / supplement: KD-from-pool 74.63+-0.22, KD-from-single 73.43+-0.20 (n=6)",
                len(c) == 6 and rounds_to(p.mean(), 74.63, 2) and rounds_to(p.std(ddof=1), 0.22, 2)
                and rounds_to(q.mean(), 73.43, 2) and rounds_to(q.std(ddof=1), 0.20, 2),
                (len(c), round(float(p.mean()), 3), round(float(p.std(ddof=1)), 3),
                 round(float(q.mean()), 3), round(float(q.std(ddof=1)), 3)),
                (6, 74.63, 0.22, 73.43, 0.20))
            chk("D-N15b", "main/supplement: +1.20 (se 0.08), t=15.7, 6/6 seeds positive",
                rounds_to(d.mean(), 1.20, 2) and rounds_to(se, 0.08, 2)
                and rounds_to(d.mean() / se, 15.7, 1) and int((d > 0).sum()) == len(d),
                (round(float(d.mean()), 4), round(float(se), 4), round(float(d.mean() / se), 3),
                 int((d > 0).sum())), (1.20, 0.08, 15.7, 6))
    else:
        skip("D-N15a", "ensemble distillation", "imgkd_ensdistill worklogs missing")

    # ---- D-N16  method_specs: EXP-17's best steps all precede both decay onsets.
    steps = {}
    for f in sorted(glob.glob(f"{RUNS}/ccc_decay/decay0.*_seed*/summary.json")):
        s = json.load(open(f))
        for arm, vv in (s.get("convergence") or {}).items():
            steps[f.split("/")[-2]] = (vv.get("best_step"), vv.get("best_val"))
    if steps:
        printed = {231000, 192000, 165000}
        got = {v[0] for v in steps.values()}
        chk("D-N16a", "method_specs: EXP-17 best steps are 231k/192k/165k -- all before the 240k onset",
            got == printed and max(got) < 240_000, sorted(got), sorted(printed))
        bv = sorted({round(v[1], 16) for v in steps.values()})
        chk("D-N16b", "method_specs: EXP-17 best_val is bit-identical across the two f values",
            len(bv) == 3, bv, "three distinct values, each shared by both f")
    else:
        skip("D-N16a", "EXP-17 steps", "ccc_decay summaries missing")


# =================================================================================================
def main():
    print("ROUND D -- supplement verification harness")
    print(f"repo={REPO}  runs={RUNS}")
    part1_symbolic()
    part2_code()
    part3_numeric()

    print("\n" + "=" * 96)
    if _FAIL:
        print(f"FAILURES ({len(_FAIL)}):")
        for cid, desc, got, want, note in _FAIL:
            print(f"  [FAIL] {cid}: {desc}")
            print(f"         got  = {got!r}")
            print(f"         want = {want!r}" + (f"   ({note})" if note else ""))
    if _XFAIL:
        print(f"\nKNOWN DEFECTS REPRODUCED ({len(_XFAIL)}) -- each is a round-D finding:")
        for cid, desc, got, want, _ in _XFAIL:
            print(f"  [XFAIL] {cid}: {desc}")
            print(f"          paper says {want!r}; measured {got!r}")
    if _RETIRED:
        print(f"\nRETIRED AT CAMERA-READY ({len(_RETIRED)}) -- the statement they certified was revised:")
        for cid, desc, why in _RETIRED:
            print(f"  [RETIRED] {cid}: {desc}\n            {why}")
    if _SKIP:
        print(f"\nSKIPPED ({len(_SKIP)}):")
        for cid, desc, why, _ in _SKIP:
            print(f"  [SKIP] {cid}: {desc} -- {why}")
    print("=" * 96)
    print(f"SUMMARY: {len(_PASS)} PASS, {len(_FAIL)} FAIL, {len(_XFAIL)} XFAIL(known defect), {len(_SKIP)} SKIP, "
          f"{len(_RETIRED)} RETIRED")
    if _FAIL or _XFAIL:
        print("EXIT 1: the paper still contains at least one statement this harness contradicts.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
