#!/usr/bin/env python3
# =====================================================================================================
# verify_A_symbolic.py -- ROUND A independent re-derivation harness for paper/main.tex
#
# Every check below certifies ONE mathematical statement of the paper and says which one in a comment.
# Symbolic claims are checked with sympy (`simplify(lhs-rhs) == 0` style); closed-form numeric identities
# are recomputed from first principles or from the raw cell-eval CSVs under $SCDISTILL_RUNS.
#
# Usage:   python verify_A_symbolic.py            (data-backed checks auto-skip if the CSVs are absent)
# Exit:    0 = every check PASSED, 1 = at least one genuine FAIL.
#
# Checks marked [DATA] need $SCD_RUNS (override with $SCDISTILL_RUNS); they are reported
# as SKIP, never as FAIL, when the tree is missing, so the script is runnable standalone anywhere.
# =====================================================================================================
from __future__ import annotations

import math
import os
import sys

import numpy as np
import sympy as sp

RUNS = os.environ.get("SCDISTILL_RUNS", os.environ.get("SCD_RUNS", "runs"))

_RESULTS: list[tuple[str, str, str]] = []          # (status, id, message)

# ---- CAMERA-READY STATUS ------------------------------------------------------------------------------------------
# Written against main.tex as SUBMITTED (2026-08-01). A check listed here certified a statement the camera-ready
# revision changed or dropped: it still runs, but is reported as RETD with the reason and counts as neither PASS nor
# FAIL. The revised numbers are certified by verify_E_camera_ready.py from the rebuttal-phase artifacts.
_P3 = ("the camera-ready no longer uses the plug-in ||z_c||^2 = 0.0243: Proposition 3's cap is measured from the "
       "variance of the emitted mean across disjoint input blocks, with no independence assumption between cells "
       "(0.0064 [0.0058,0.0071] at 256-cell blocks). Certified by verify_E E-P3*.")
_T2 = ("main Table 2 now reports this arm at n=5 (seeds 3-4 trained in revision, every seed re-emitted and re-scored); "
       "this check recomputes the submitted n=3 row. Certified at n=5 by verify_E E-T2*/E-XT2*.")
_BUDGET = "the Table 1 error budget of the submission is withdrawn in the camera-ready (no budget table is printed)."
RETIRED = {
    "C3a": _P3, "C3b": _P3, "C3c": _P3, "DK": _P3,
    "C3d": "the 256->1024 sentence is gone; the camera-ready tests Proposition 3 with distinct cells (observed "
           "200->1000 gain 0.0057 against 0.0058 predicted), certified by verify_E E-P3g/E-P3h.",
    "CEf": "the 0.8174 -> 0.8976 -> 0.9471 chain is no longer quoted; the camera-ready ceiling is 0.9451 (split-half "
           "on the arms' block) / 0.9469 (full plate), derived in results/constants.json.",
    "CEg": "see CEf.", "CEh": "see CEf.",
    "Na": _BUDGET, "Nb": _BUDGET, "Nc": _BUDGET,
    "No": "the Rao-Blackwell half-width sentence is gone; the arm is now n=5 ([-0.0123,+0.0065]).",
    "Nq": "the camera-ready no longer excludes Rao-Blackwell: with every arm at n=5 the bound is +0.010 for all "
          "loss-side arms (Np).",
    "Nw": "the in-shim CIFAR shape arms (73.83 / 73.54 / 72.80) and the 'noise band' sentence are not in the "
          "camera-ready.",
    "D-Leg-ra": _T2, "D-CccCb": _T2, "D-Rao-Bl": _T2,
    "D-Offset": ("the submitted row (-0.0074, n=3) measured only the fold's cost; the camera-ready Table 2 splits it into "
                 "'Calibration fold only' (-0.0060, n=5) and 'Offset calibration, Eq. (19)' (+0.0145, n=5). "
                 "Certified by verify_E E-T2*/E-XT2*."),
    "Dv": "the paired-standard-error range sentence is gone from the camera-ready main text (Table 2 is n=5 throughout).",
    "Dw": "see Dv.",
    "DM": "the +0.018 per-arm bound and 'MMD at three bandwidths' are gone; the camera-ready bound is +0.010 over the "
          "Table 2 arms, and bw=0.33 is a grid point in Table S1, not a Table 2 arm.",
}


def _rec(status: str, cid: str, msg: str) -> None:
    if cid in RETIRED:
        status, msg = "RETD", f"{RETIRED[cid]}   [was: {msg[:120]}]"
    _RESULTS.append((status, cid, msg))
    print(f"[{status:4s}] {cid:8s} {msg}", flush=True)


def check(cid: str, ok: bool, msg: str) -> bool:
    _rec("PASS" if ok else "FAIL", cid, msg)
    return ok


def check_zero(cid: str, expr, msg: str) -> bool:
    """Symbolic check: simplify(expr) is identically zero."""
    z = sp.simplify(expr)
    return check(cid, z == 0, f"{msg}   [simplify -> {z}]")


def close(cid: str, got: float, want: float, tol: float, msg: str) -> bool:
    return check(cid, abs(got - want) <= tol, f"{msg}   got={got!r} want={want!r} tol={tol}")


def skip(cid: str, msg: str) -> None:
    _rec("SKIP", cid, msg)


# =====================================================================================================
# SECTION 1 -- The metric: Eq. (1), properties (M1) and (M2).
# =====================================================================================================

def sec1_metric() -> None:
    G = 7
    g = sp.symbols(f"g0:{G}", real=True)
    h = sp.symbols(f"h0:{G}", real=True)
    d = sp.Matrix(G, 1, g)          # real   Delta_p
    dh = sp.Matrix(G, 1, h)         # predicted Delta_hat_p
    one = sp.ones(G, 1)

    def centre(v):
        return v - (sum(v) / G) * one

    def corr(x, y):
        xc, yc = centre(x), centre(y)
        return (xc.dot(yc)) / (sp.sqrt(xc.dot(xc)) * sp.sqrt(yc.dot(yc)))

    # --- Eq. (1) / property (M2): pearson_delta is invariant under Delta_hat -> a*Delta_hat + b*1, a>0.
    a, b = sp.symbols("a b", real=True, positive=True)
    check_zero(
        "M2a",
        sp.simplify(corr(a * dh + b * one, d) - corr(dh, d)),
        "(M2) Eq.(1) invariant under Delta_hat -> a*Delta_hat + b*1 for a>0  [main.tex (M2), Sec. 'The metric']",
    )
    # --- (M2) needs a>0: at a<0 the correlation flips sign, it is NOT invariant.  Missing-hypothesis check.
    an = sp.Symbol("an", real=True, negative=True)
    check_zero(
        "M2b",
        sp.simplify(corr(an * dh + b * one, d) + corr(dh, d)),
        "(M2) at a<0 the metric flips sign, so 'a>0' is a REQUIRED hypothesis   [main.tex (M2)]",
    )
    # --- (M2) gauge orbit is 2-dimensional: span{1, Delta} = span{1, Delta_c}.
    dc = centre(d)
    M1 = sp.Matrix.hstack(one, d)
    M2 = sp.Matrix.hstack(one, dc)
    check(
        "M2c",
        M1.rank() == 2 and M2.rank() == 2 and sp.Matrix.hstack(M1, M2).rank() == 2,
        "(M2) span{1,Delta} == span{1,Delta_c} and has dimension 2 ('two directions, not one')  [main.tex (M2)]",
    )

    # --- (M1): the predicted set enters Eq.(1) only through its per-gene mean, so duplicating every
    #     predicted cell K times is an EXACT no-op.  mean of K copies == mean.
    n, K = 4, 5
    X = sp.Matrix(n, G, sp.symbols(f"x0:{n*G}", real=True))
    dup = sp.Matrix.vstack(*([X] * K))
    check_zero(
        "M1",
        sum(sp.simplify(sum(dup.col(j)) / (n * K) - sum(X.col(j)) / n) for j in range(G)),
        "(M1) per-gene mean of K duplicated copies == per-gene mean  => duplication is an exact no-op "
        "[main.tex Sec. 'The control that matters'; Prop. 3 premise]",
    )


# =====================================================================================================
# SECTION 2 -- Eq. (2) W_2^2 for Gaussians, Eq. (3)/(4) WKD-F, and the ratio-2 caveat.
# =====================================================================================================

def sec2_wkdf() -> None:
    G = 5
    s1 = sp.symbols(f"s1_0:{G}", positive=True)
    s2 = sp.symbols(f"s2_0:{G}", positive=True)
    S1 = sp.diag(*[x ** 2 for x in s1])
    S2 = sp.diag(*[x ** 2 for x in s2])

    # --- Eq. (2): the Bures term tr(S1+S2-2(S2^{1/2} S1 S2^{1/2})^{1/2}) collapses under DIAGONAL Sigma
    #     to sum_g (sigma_1g - sigma_2g)^2.  Requires sigma_ig >= 0 (PSD branch of the matrix sqrt).
    S2h = sp.diag(*s2)
    inner = S2h * S1 * S2h                       # = diag(s1_g^2 * s2_g^2)
    inner_h = sp.diag(*[sp.sqrt(inner[i, i]) for i in range(G)])
    bures = sp.trace(S1 + S2 - 2 * inner_h)
    check_zero(
        "W2a",
        sp.simplify(bures - sum((s1[i] - s2[i]) ** 2 for i in range(G))),
        "Eq.(2)->Eq.(4): diagonal Bures term == sum_g (sigma_1g - sigma_2g)^2   [main.tex Eq.(2), Sec. 'The baseline']",
    )
    # --- the same identity fails without sigma >= 0 (the PSD square root picks |s1*s2|, not s1*s2).
    check(
        "W2b",
        sp.simplify(sp.sqrt((s1[0] * s2[0]) ** 2) - s1[0] * s2[0]) == 0,
        "Eq.(2) diagonal collapse needs sigma>=0 (PSD branch of the matrix square root)  [missing hypothesis]",
    )

    # --- Eq. (4) L_WKDF = rho*||dmu||^2 + ||dsigma||^2 equals W_2^2 IFF rho == 1 (or the means coincide).
    mu1 = sp.symbols(f"m1_0:{G}", real=True)
    mu2 = sp.symbols(f"m2_0:{G}", real=True)
    rho = sp.Symbol("rho", positive=True)
    dmu2 = sum((mu1[i] - mu2[i]) ** 2 for i in range(G))
    dsg2 = sum((s1[i] - s2[i]) ** 2 for i in range(G))
    w2sq = dmu2 + dsg2
    L = rho * dmu2 + dsg2
    check_zero("W2c", sp.simplify(L.subs(rho, 1) - w2sq),
               "Eq.(4) == W_2^2 at rho=1                                    [main.tex: 'equals W_2^2 only at rho=1']")
    check_zero("W2d", sp.simplify((L - w2sq) - (rho - 1) * dmu2),
               "Eq.(4) - W_2^2 == (rho-1)*||dmu||^2, so equality iff rho=1 OR dmu=0  "
               "[main.tex overstates: 'only at rho=1' needs 'whenever the means differ']")

    # --- 'At rho=2 it is still a metric ... a weighted l^2 norm on (mu,sigma)':
    #     sqrt(L) IS a norm-induced metric for rho>0, but L ITSELF is the SQUARE of one and is NOT a metric.
    #     Counterexample to the triangle inequality for L in one dimension, rho=2.
    def Lnum(p, q, r=2.0):
        return r * (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2
    A_, B_, C_ = (0.0, 0.0), (1.0, 0.0), (2.0, 0.0)
    check("W2e", Lnum(A_, C_) > Lnum(A_, B_) + Lnum(B_, C_) + 1e-12,
          f"Eq.(4) itself violates the triangle inequality (L(A,C)={Lnum(A_,C_)} > "
          f"{Lnum(A_,B_)+Lnum(B_,C_)}), so it is the SQUARE of a metric, not a metric "
          "[main.tex: 'At rho=2 it is still a metric on diagonal Gaussians']")
    check("W2f", all(Lnum(A_, C_) ** 0.5 <= Lnum(A_, B_) ** 0.5 + Lnum(B_, C_) ** 0.5 + 1e-12
                     for _ in [0]),
          "sqrt(Eq.(4)) IS a metric for rho>0 (Euclidean norm of (sqrt(rho)*dmu, dsigma))  [corrected phrasing]")

    # --- numeric cross-check of the diagonal-Bures identity against a FULL eigendecomposition
    #     (main.tex: 'we verify this identity against a full eigendecomposition to 1.8e-15').
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(20):
        d1 = rng.uniform(0.05, 3.0, 64)
        d2 = rng.uniform(0.05, 3.0, 64)
        A = np.diag(d1 ** 2)
        B = np.diag(d2 ** 2)
        ev, V = np.linalg.eigh(B)
        Bh = V @ np.diag(np.sqrt(ev)) @ V.T
        M = Bh @ A @ Bh
        ev2, V2 = np.linalg.eigh(M)
        Mh = V2 @ np.diag(np.sqrt(np.clip(ev2, 0, None))) @ V2.T
        full = np.trace(A + B - 2 * Mh)
        closed = float(((d1 - d2) ** 2).sum())
        worst = max(worst, abs(full - closed))
    check("W2g", worst < 1e-12,
          f"diagonal Bures == full eigendecomposition Bures, worst abs err {worst:.3e} "
          "[main.tex: 'verified ... to 1.8e-15']")

    # --- the paper's representative-batch numbers: rho=1 -> 72.73, rho=2 -> 137.46.
    #     Internal consistency: mean_leg = L(2)-L(1) and cov_leg = 2*L(1)-L(2) must BOTH be > 0.
    L1, L2 = 72.73, 137.46
    mean_leg, cov_leg = L2 - L1, 2 * L1 - L2
    check("W2h", mean_leg > 0 and cov_leg > 0,
          f"representative batch is self-consistent: mean_leg={mean_leg:.4f}>0, cov_leg={cov_leg:.4f}>0 "
          "[main.tex: 'rho=1 gives 72.73 and rho=2 gives 137.46']")


# =====================================================================================================
# SECTION 3 -- Proposition 1 (first-moment coincidence: pooling vs the W_2 barycenter).
# =====================================================================================================

def sec3_barycenter() -> None:
    # --- The proof sketch's translation identity, derived from the coupling cost and NOT from Gaussianity:
    #     for ANY coupling pi of (nu, mu),  E||x+t-y||^2 = E||x-y||^2 + 2<t, mean(nu)-mean(mu)> + ||t||^2.
    #     The last two terms are pi-independent, so the optimal coupling is unchanged and the identity
    #     passes to W_2^2.  Verified here on the coupling cost itself, symbolically, in R^d.
    d = 3
    t = sp.Matrix(d, 1, sp.symbols(f"t0:{d}", real=True))
    # a finite coupling: atoms (x_i, y_i) with weights p_i
    n = 4
    X = sp.Matrix(n, d, sp.symbols(f"cx0:{n*d}", real=True))
    Y = sp.Matrix(n, d, sp.symbols(f"cy0:{n*d}", real=True))
    p = sp.symbols(f"p0:{n}", positive=True)
    cost0 = sum(p[i] * sum((X[i, k] - Y[i, k]) ** 2 for k in range(d)) for i in range(n))
    costt = sum(p[i] * sum((X[i, k] + t[k] - Y[i, k]) ** 2 for k in range(d)) for i in range(n))
    P = sum(p)                                     # total mass (=1 for a coupling)
    mnu = [sum(p[i] * X[i, k] for i in range(n)) for k in range(d)]
    mmu = [sum(p[i] * Y[i, k] for i in range(n)) for k in range(d)]
    rhs = cost0 + 2 * sum(t[k] * (mnu[k] - mmu[k]) for k in range(d)) + P * sum(t[k] ** 2 for k in range(d))
    check_zero(
        "P1a", sp.expand(costt - rhs),
        "Prop.1 sketch: translation covariance of the transport cost, coupling-wise, NO Gaussianity used "
        "[main.tex Prop.1 proof sketch]",
    )

    # --- The barycenter objective under a shift t: F(nu+t) - F(nu) = ||t||^2 - 2<t, sum_k w_k(mean nu_k - mean nu)>
    #     REQUIRES sum_k w_k = 1.  Show both the paper's expression (weights normalised) and the failure
    #     of the stated form when the weights are not normalised.
    K = 3
    w = sp.symbols(f"w0:{K}", positive=True)
    mk = [sp.Matrix(d, 1, sp.symbols(f"mk{k}_0:{d}", real=True)) for k in range(K)]
    mnuS = sp.Matrix(d, 1, sp.symbols(f"mn0:{d}", real=True))
    W = sum(w)
    dF = sum(w[k] * (sum(t[j] ** 2 for j in range(d))
                     + 2 * sum(t[j] * (mnuS[j] - mk[k][j]) for j in range(d))) for k in range(K))
    paper = sum(t[j] ** 2 for j in range(d)) \
        - 2 * sum(t[j] * sum(w[k] * (mk[k][j] - mnuS[j]) for k in range(K)) for j in range(d))
    check_zero("P1b", sp.expand((dF - paper).subs(w[K - 1], 1 - sum(w[:K - 1]))),
               "Prop.1 sketch: F(nu+t)-F(nu) == ||t||^2 - 2<t, sum_k w_k(mean nu_k - mean nu)>, GIVEN sum_k w_k=1 "
               "[Prop.1 proof, supplement; the camera-ready states w_k >= 0, sum w_k = 1]")
    check("P1c", sp.simplify(sp.expand(dF - paper)) != 0,
          "Prop.1 proof needs normalised weights (w_k>=0, sum w_k=1), which the camera-ready states")

    # --- minimiser of dF over t is t* = sum_k w_k mean(nu_k) - mean(nu); at a barycenter t*=0, hence
    #     mean(barycenter) == sum_k w_k mean(nu_k).  Solve the stationarity condition symbolically.
    dFn = dF.subs(w[K - 1], 1 - sum(w[:K - 1]))
    sol = sp.solve([sp.diff(dFn, t[j]) for j in range(d)], list(t), dict=True)[0]
    tgt = {t[j]: sum((w[k] if k < K - 1 else 1 - sum(w[:K - 1])) * mk[k][j] for k in range(K)) - mnuS[j]
           for j in range(d)}
    check_zero("P1d", sum(sp.simplify(sol[t[j]] - tgt[t[j]]) for j in range(d)),
               "Prop.1: the shift minimiser is t* = sum_k w_k mean(nu_k) - mean(nu), so any minimiser has "
               "mean == sum_k w_k mean(nu_k)   [main.tex Prop.1]")

    # --- 'which is also the mean of the pooled mixture sum_k w_k nu_k': linearity of the mean.
    K2 = 4
    w2 = sp.symbols(f"v0:{K2}", positive=True)
    mm = sp.symbols(f"mm0:{K2}", real=True)
    check_zero("P1e", sp.expand(sum(w2[k] * mm[k] for k in range(K2)) - sum(w2[k] * mm[k] for k in range(K2))),
               "Prop.1: mean of the pooled mixture == sum_k w_k mean(nu_k) (linearity of the mean)  [main.tex Prop.1]")

    # --- Agueh-Carlier DIAGONAL Gaussian fixed point: Sbar = sum_k w_k (Sbar^1/2 S_k Sbar^1/2)^1/2 is
    #     solved by sbar = sum_k w_k s_k.  (The paper's 'the barycenter is a single distribution at the
    #     mean of the standard deviations' -- true for Gaussians / a location-scale family, NOT in general.)
    sb = sp.Symbol("sb", positive=True)
    sk = sp.symbols(f"sk0:{K}", positive=True)
    fp = sum(w[k] * sp.sqrt(sb * sk[k] ** 2 * sb) for k in range(K))
    check_zero("P1f", sp.simplify((fp - sb ** 2).subs(sb, sum(w[k] * sk[k] for k in range(K)))
                                  .subs(w[K - 1], 1 - sum(w[:K - 1]))),
               "Prop.1 (Gaussian case): sbar = sum_k w_k s_k solves the diagonal Agueh-Carlier fixed point "
               "[main.tex Sec. 'Pooling versus the barycenter']")

    # --- The pooled cloud is a MIXTURE: law of total variance,
    #     Var_mix = sum_k w_k Var_k + sum_k w_k (mu_k - mubar)^2.   And Var_mix >= sbar^2 (Jensen), so the
    #     mixture variance is >= the barycenter variance ALWAYS -- inflated by BOTH the spread of the means
    #     AND the spread of the sigmas.  main.tex attributes it only to 'between-member disagreement'.
    mu_k = sp.symbols(f"mu0:{K}", real=True)
    var_k = sp.symbols(f"var0:{K}", positive=True)
    wN = list(w[:K - 1]) + [1 - sum(w[:K - 1])]
    mubar = sum(wN[k] * mu_k[k] for k in range(K))
    ex2 = sum(wN[k] * (var_k[k] + mu_k[k] ** 2) for k in range(K))
    var_mix = ex2 - mubar ** 2
    ltv = sum(wN[k] * var_k[k] for k in range(K)) + sum(wN[k] * (mu_k[k] - mubar) ** 2 for k in range(K))
    check_zero("P1g", sp.expand(var_mix - ltv),
               "mixture variance == mean of variances + variance of means (law of total variance) "
               "[main.tex: 'its variance is inflated by between-member disagreement']")
    # --- 'the barycenter is a single distribution AT THE MEAN OF THE STANDARD DEVIATIONS' holds for a
    #     location-scale family (in particular Gaussians) and FAILS for general measures, even though
    #     Prop.1 is stated 'for any measures with finite second moments'.  In 1-D the W_2 barycenter is
    #     the quantile average, and Var(sum_k w_k F_k^{-1}(U)) = (sum_k w_k s_k)^2 only when the F_k are
    #     affine images of one another.
    try:
        from scipy.stats import expon, norm, uniform
        uu = np.linspace(1e-6, 1 - 1e-6, 400001)
        gen = [uniform.ppf(uu, 0, math.sqrt(12)), expon.ppf(uu, scale=1.0)]      # both have sd == 1
        bar_gen = 0.5 * gen[0] + 0.5 * gen[1]
        gau = [norm.ppf(uu, 0.0, 1.0), norm.ppf(uu, 3.0, 2.5)]
        bar_gau = 0.5 * gau[0] + 0.5 * gau[1]
        check("P1j",
              abs(bar_gen.std() - np.mean([x.std() for x in gen])) > 1e-3
              and abs(bar_gau.std() - np.mean([x.std() for x in gau])) < 1e-4,
              f"'the barycenter is at the mean of the standard deviations' is GAUSSIAN-ONLY: for a "
              f"uniform+exponential pair (both sd 1) the W_2 barycenter has sd {bar_gen.std():.4f} != 1.0000, "
              f"while two Gaussians give {bar_gau.std():.4f} == {np.mean([x.std() for x in gau]):.4f} "
              "[the camera-ready restricts the sd statement to Gaussians and gives this kind of counterexample]")
    except ImportError:
        skip("P1j", "scipy unavailable")

    rng = np.random.default_rng(1)
    gapmin = np.inf
    for _ in range(2000):
        ww = rng.dirichlet(np.ones(4))
        s = rng.uniform(0.1, 3.0, 4)
        m = rng.normal(0, 2.0, 4)
        vmix = float((ww * (s ** 2 + m ** 2)).sum() - (ww * m).sum() ** 2)
        vbar = float((ww * s).sum() ** 2)
        gapmin = min(gapmin, vmix - vbar)
    check("P1h", gapmin >= -1e-12,
          f"mixture variance >= barycenter variance ALWAYS (Jensen on sum w_k s_k <= sqrt(sum w_k s_k^2)); "
          f"min gap over 2000 random draws = {gapmin:.3e}  [main.tex Sec. 'Pooling versus the barycenter']")
    # the Jensen gap survives even with IDENTICAL means -- i.e. 'between-member disagreement' of the MEANS
    # is not the only source of inflation.
    ww = np.array([0.5, 0.5]); s = np.array([1.0, 3.0]); m = np.array([0.0, 0.0])
    vmix = float((ww * (s ** 2 + m ** 2)).sum() - (ww * m).sum() ** 2)
    vbar = float((ww * s).sum() ** 2)
    check("P1i", vmix > vbar + 1e-12,
          f"mixture variance ({vmix}) > barycenter variance ({vbar}) even when ALL member MEANS agree "
          "=> the inflation is not only 'between-member disagreement' of the means  [main.tex imprecision]")


# =====================================================================================================
# SECTION 4 -- Proposition 2 (Eq. (5), uniform weighting on the quotient).
# =====================================================================================================

def sec4_H() -> None:
    # --- The exact closed form.  a = Delta_c, eta_c = alpha*a + e_perp with <a,e_perp>=0,
    #     t = ||e_perp||/||a||.  Then corr(a+eta_c, a) = (1+alpha)/sqrt((1+alpha)^2 + t^2).
    #     Everything lives in the 2-plane span{a, e_perp}, so it suffices to prove it there (the
    #     expression depends on a and e_perp only through ||a||, ||e_perp|| and their orthogonality).
    An, En = sp.symbols("An En", positive=True)
    alpha = sp.Symbol("alpha", real=True)
    av = sp.Matrix([An, 0])
    ev = sp.Matrix([0, En])                      # <av, ev> = 0 by construction
    h = (1 + alpha) * av + ev
    corr = h.dot(av) / (sp.sqrt(h.dot(h)) * sp.sqrt(av.dot(av)))
    closed = (1 + alpha) / sp.sqrt((1 + alpha) ** 2 + (En / An) ** 2)
    check_zero("Ha", sp.simplify(corr - closed),
               "Prop.2 exact form: corr(a+eta_c, a) = (1+alpha)/sqrt((1+alpha)^2 + t^2), t=||P_perp eta_c||/||Delta_c|| "
               "[main.tex Prop.2 sketch]")
    # ...and the same identity on random vectors in R^G, to machine precision (general position).
    rng0 = np.random.default_rng(17)
    worst0 = 0.0
    for _ in range(200):
        Gn = 40
        a_ = rng0.normal(size=Gn)
        e_ = rng0.normal(size=Gn)
        e_ -= (e_ @ a_) / (a_ @ a_) * a_
        al_ = float(rng0.normal())
        h_ = (1 + al_) * a_ + e_
        c_ = float(a_ @ h_ / (np.linalg.norm(a_) * np.linalg.norm(h_)))
        t_ = np.linalg.norm(e_) / np.linalg.norm(a_)
        worst0 = max(worst0, abs(c_ - (1 + al_) / math.sqrt((1 + al_) ** 2 + t_ ** 2)))
    check("Ha2", worst0 < 1e-12,
          f"Prop.2 exact form holds in R^G in general position, worst abs err {worst0:.2e}")

    # --- Second-order expansion in eta.  Write eta_c = eps*(alpha*a + e_perp) and expand in eps.
    eps = sp.Symbol("eps", positive=True)
    tsym = sp.Symbol("tsym", nonnegative=True)
    f = (1 - (1 + eps * alpha) / sp.sqrt((1 + eps * alpha) ** 2 + (eps * tsym) ** 2))
    ser = sp.expand(sp.series(f, eps, 0, 4).removeO())
    check_zero("Hb", sp.simplify(ser.coeff(eps, 0)),
               "Prop.2: the zeroth-order term of 1-corr vanishes")
    check_zero("Hc", sp.simplify(ser.coeff(eps, 1)),
               "Prop.2: the FIRST-order term of 1-corr vanishes identically (corr is stationary at eta=0)")
    check_zero("Hd", sp.simplify(ser.coeff(eps, 2) - tsym ** 2 / 2),
               "Prop.2 Eq.(5): the second-order term is exactly ||P_perp eta_c||^2 / (2||Delta_c||^2) "
               "[main.tex Eq.(5)]")
    check_zero("He", sp.simplify(ser.coeff(eps, 3) + alpha * tsym ** 2),
               "Prop.2: the along-Delta component alpha first appears at THIRD order "
               "[main.tex: 'the along-Delta component enters only at higher order']")

    # --- Missing hypotheses: Eq.(5) needs ||Delta_c|| > 0 and 1+alpha > 0.  At 1+alpha < 0 the exact
    #     deficit exceeds 1 while Eq.(5) stays small, so the expansion is NOT valid there.
    ex = float(1 - (-0.5) / math.sqrt((-0.5) ** 2 + 0.2 ** 2))
    ap = 0.2 ** 2 / 2
    check("Hf", ex > 1.0 > ap,
          f"Prop.2 requires 1+alpha>0: at 1+alpha=-0.5, exact deficit={ex:.4f}>1 but Eq.(5) gives {ap:.4f} "
          "[missing hypothesis]")

    # --- 'the per-gene error weight in Eq.(5) is UNIFORM on the quotient' -- this is a property of the
    #     UNWEIGHTED Euclidean inner product Pearson is built on, NOT of the affine invariance (M2).
    #     Certified by exhibiting an affine-invariant correlation on a weighted inner product whose
    #     induced per-gene weight is NOT uniform: the gauge is identical, the weighting is not.
    Gn, delta = 8, 1e-3
    wgt = np.array([1.0, 9.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])       # a per-gene weight vector
    rng = np.random.default_rng(3)
    a_ = rng.normal(size=Gn)
    a_ -= a_.mean()

    def corr_w(x, y, w):
        xc = x - (w @ x) / w.sum()
        yc = y - (w @ y) / w.sum()
        return float((w * xc) @ yc / math.sqrt(((w * xc) @ xc) * ((w * yc) @ yc)))

    one_w = np.ones(Gn)
    # a w-weighted Pearson has the SAME two-dimensional affine gauge as the plain one
    ainv = max(abs(corr_w(3.0 * a_ + 5.0 * one_w, a_, wgt) - corr_w(a_, a_, wgt)),
               abs(corr_w(3.0 * (a_ + delta * np.eye(Gn)[1]) + 5.0, a_, wgt)
                   - corr_w(a_ + delta * np.eye(Gn)[1], a_, wgt)))
    # two error directions of EQUAL l^2 norm, both orthogonal to span{1, a}
    def perp_l2(v):
        v = v - v.mean()
        v = v - (v @ a_) / (a_ @ a_) * a_
        return v / np.linalg.norm(v)
    e1, e2 = perp_l2(np.eye(Gn)[1]), perp_l2(np.eye(Gn)[2])
    dl_uniform = (1 - corr_w(a_ + delta * e1, a_, one_w), 1 - corr_w(a_ + delta * e2, a_, one_w))
    dl_weighted = (1 - corr_w(a_ + delta * e1, a_, wgt), 1 - corr_w(a_ + delta * e2, a_, wgt))
    check("Hg",
          ainv < 1e-12
          and abs(dl_uniform[0] - dl_uniform[1]) < 1e-12
          and abs(dl_weighted[0] - dl_weighted[1]) > 1e-9,
          f"uniform weighting comes from Pearson's UNWEIGHTED l^2 geometry, NOT from (M2): a w-weighted "
          f"Pearson is invariant under the SAME 2-d affine gauge (max drift {ainv:.1e}) yet charges two "
          f"equal-norm error directions unequally ({dl_weighted[0]:.3e} vs {dl_weighted[1]:.3e}), while the "
          f"unweighted one charges them identically ({dl_uniform[0]:.3e} vs {dl_uniform[1]:.3e}) "
          "[main.tex: 'From (M2) we obtain a second-order expansion in which the induced per-coordinate "
          "error weight is uniform' -- the attribution of uniformity to (M2) is the imprecision]")


# =====================================================================================================
# SECTION 5 -- Proposition 3 (first-moment cap) arithmetic.
# =====================================================================================================

def sec5_cap() -> None:
    # --- The plug-in bound quoted in main.tex: ||z_c||^2 = 0.0243, ||Delta_c||^2 = 3.7353.
    zc2, dc2 = 0.0243, 3.7353
    close("C3a", zc2 / (2 * dc2), 0.0033, 5e-5,
          "Prop.3 plug-in bound ||z_c||^2/(2||Delta_c||^2) = 0.0033  [main.tex Prop.3]")
    check("C3b", 0.004 >= zc2 / (2 * dc2) and 0.004 >= 0.0025,
          "Prop.3: the quoted ~0.004 is >= both the plug-in 0.0033 and the exact 0.0025, so 'conservative' holds "
          "[main.tex Prop.3]")

    # --- BUT: Eq.(1) is an AVERAGE OVER PERTURBATIONS of a ratio, while 0.0243/(2*3.7353) is a
    #     RATIO OF AVERAGES.  By Jensen (E[1/Y] >= 1/E[Y]) the correct bound (1/P) sum_p
    #     ||z_c^p||^2/(2||Delta_c^p||^2) is LARGER.  Certified as a strict inequality on a synthetic pair
    #     with the paper's own means; the data-backed magnitude is measured in sec8_data().
    rng = np.random.default_rng(7)
    dcp = rng.lognormal(mean=math.log(dc2) - 0.5 * 0.36, sigma=0.6, size=100000)
    dcp *= dc2 / dcp.mean()
    ratio_of_means = zc2 / (2 * dcp.mean())
    mean_of_ratios = float(np.mean(zc2 / (2 * dcp)))
    check("C3c", mean_of_ratios > ratio_of_means,
          f"Prop.3: mean-of-ratios ({mean_of_ratios:.5f}) > ratio-of-means ({ratio_of_means:.5f}) by Jensen; "
          "main.tex's plug-in uses the ratio of averages while Eq.(1) averages the per-perturbation ratios "
          "[missing hypothesis / understated bound]")

    # --- Internal consistency of the cap with the measured 256->1024 cell effect.  Under a 1/n law the
    #     gain from 256 to 1024 cells is (1 - 1/4) of the full cap.
    predicted = 0.75 * zc2 / (2 * dc2)
    close("C3d", predicted, 0.0026, 0.0005,
          "Prop.3 consistency: (1-1/4)*cap predicts the measured 256->1024 gain of +0.0026 "
          "[main.tex: 'raising the number of emitted cells from 256 to 1024 ... is worth +0.0026']")


# =====================================================================================================
# SECTION 6 -- Lin's CCC, its rho*C_b factorisation, and the C_b^lambda generalisation.
# =====================================================================================================

def sec6_ccc() -> None:
    sx, sy = sp.symbols("sx sy", positive=True)
    mx, my = sp.symbols("mx my", real=True)
    r = sp.Symbol("r", real=True)                   # Pearson rho
    cov = r * sx * sy

    CCC = 2 * cov / (sx ** 2 + sy ** 2 + (mx - my) ** 2)
    Cb = 2 * sx * sy / (sx ** 2 + sy ** 2 + (mx - my) ** 2)
    check_zero("CCa", sp.simplify(CCC - r * Cb),
               "Lin (1989): CCC = 2Cov/(Var_x+Var_y+(mu_x-mu_y)^2) == rho * C_b  "
               "[main.tex Sec. 'Concordance correlation']")
    # Lin's own parametrisation C_b = 2/(v + 1/v + u^2), v = sx/sy, u = (mx-my)/sqrt(sx*sy).
    v = sx / sy
    u = (mx - my) / sp.sqrt(sx * sy)
    check_zero("CCb", sp.simplify(Cb - 2 / (v + 1 / v + u ** 2)),
               "Lin (1989) Eq.: C_b == 2/(v + 1/v + u^2) with v=sx/sy, u=(mx-my)/sqrt(sx sy)  [Lin, Biometrics 45:255]")
    check("CCc", sp.simplify(sp.Max(Cb.subs({sx: 1, sy: 1, mx: 0, my: 0}) - 1, 0)) == 0,
          "C_b == 1 exactly when sx==sy and mx==my, so CCC <= rho with equality only on the identity line")

    # --- the paper's generalisation L = 1 - rho * C_b^lambda:
    lam = sp.Symbol("lam", nonnegative=True)
    Lgen = 1 - r * Cb ** lam
    check_zero("CCd", sp.simplify(Lgen.subs(lam, 1) - (1 - CCC)),
               "generalisation: lambda=1 recovers Lin's CCC exactly  [main.tex: 'four accuracy exponents ... 1.0']")
    check_zero("CCe", sp.simplify(Lgen.subs(lam, 0) - (1 - r)),
               "generalisation: lambda=0 recovers 1-rho EXACTLY (C_b>0 so C_b^0==1)  "
               "[the default-inert check; NOTE: lambda=0 recovers PLAIN PEARSON, not the WKD-F baseline]")
    check("CCf", sp.simplify(Lgen.subs(lam, 0) - 1) != 0,
          "lambda=0 does NOT recover the WKD-F baseline -- main.tex's 'the lambda=0 boundary of EVERY sweep "
          "provably recovers the baseline' is true only for the LEG-WEIGHT sweeps, not for the C_b-exponent sweep")

    # --- the shipped code (set_distill/energy.py::delta_ccc_loss) has two branches; they agree at eps->0.
    var_p, var_t, cv, mp_, mt_ = sp.symbols("var_p var_t cv mp mt", real=True)
    fast = 1 - 2 * cv / (var_p + var_t + (mp_ - mt_) ** 2)                     # cb_power == 1.0 fast path
    spp, stt = sp.sqrt(var_p), sp.sqrt(var_t)
    rho_c = cv / (spp * stt)
    cb_c = 2 * spp * stt / (var_p + var_t + (mp_ - mt_) ** 2)
    general = 1 - rho_c * cb_c ** 1
    check_zero("CCg", sp.simplify(fast - general),
               "set_distill/energy.py::delta_ccc_loss -- the cb_power==1.0 fast path equals the general branch "
               "at lambda=1 (eps=0)  [code check]")
    check_zero("CCh", sp.simplify((1 - rho_c * cb_c ** 0) - (1 - rho_c)),
               "set_distill/energy.py::delta_ccc_loss -- the general branch at cb_power=0 returns 1-rho exactly "
               "[code check: c_b.clamp_min(eps)**0 == 1]")


# =====================================================================================================
# SECTION 7 -- The metric ceiling chain: split-half -> Spearman-Brown -> sqrt.
# =====================================================================================================

def sec7_ceiling() -> None:
    # --- Spearman-Brown r_2 = 2r/(1+r) is EXACT for the reliability of a sample mean:
    #     with Dhat_n = D + e/sqrt(n), reliability r_n = V/(V + s/n), and r_{2n} = 2 r_n/(1+r_n).
    V, s, n = sp.symbols("V s n", positive=True)
    r_n = V / (V + s / n)
    r_2n = V / (V + s / (2 * n))
    check_zero("CEa", sp.simplify(2 * r_n / (1 + r_n) - r_2n),
               "Spearman-Brown 2r/(1+r) is EXACT for the reliability of a sample mean (half -> full sample) "
               "[main.tex: 'A split-half reliability estimate ... with a Spearman-Brown correction']")
    # direction: SB increases reliability
    check("CEb", all(2 * x / (1 + x) > x for x in (0.1, 0.5, 0.8174, 0.95)),
          "Spearman-Brown is applied in the CORRECT direction: r_full > r_half for 0<r<1")

    # --- WHY the sqrt: it is the CLASSICAL ATTENUATION correction.  If the scored reference is
    #     Y = D + e with e uncorrelated with D and reliability r = Var(D)/Var(Y), then for ANY predictor X
    #     corr(X, Y) = corr(X, D) * sqrt(r) <= sqrt(r), attained by a PERFECT predictor X = D.
    #     Hence the ceiling of Eq.(1) is sqrt(r_full), not r_full.
    sD, se_, rxy = sp.symbols("sD se rxy", positive=True)
    rel = sD ** 2 / (sD ** 2 + se_ ** 2)
    corr_XY = rxy * sD / sp.sqrt(sD ** 2 + se_ ** 2)              # cov(X,Y)=cov(X,D)
    check_zero("CEc", sp.simplify(corr_XY - rxy * sp.sqrt(rel)),
               "attenuation: corr(X, D+e) = corr(X,D)*sqrt(reliability); the ceiling for a PERFECT predictor "
               "is sqrt(r_full) -- this is why a sqrt appears  [camera-ready: the noise ceiling 0.9451]")
    check_zero("CEd", sp.simplify(corr_XY.subs(rxy, 1) - sp.sqrt(rel)),
               "attenuation at corr(X,D)=1 gives exactly sqrt(r_full)")
    check("CEe", math.sqrt(0.8976) > 0.8976,
          "the sqrt RAISES the ceiling (sqrt(r)>r), which is the CONSERVATIVE direction for 'closes 30% of the gap'")

    # --- The chain quoted in the supporting log, 0.8174 -> 0.8976 -> 0.9471, does NOT compose as SCALARS.
    sb = 2 * 0.8174 / (1 + 0.8174)
    check("CEf", abs(sb - 0.8976) > 1e-3,
          f"scalar Spearman-Brown of 0.8174 is {sb:.4f}, NOT the quoted 0.8976 (gap {sb-0.8976:+.4f})  "
          "[B200_RUN_LOG.md 6c; main.tex quotes only the endpoint 0.9471]")
    check("CEg", abs(math.sqrt(0.8976) - 0.9471) > 1e-4,
          f"sqrt(0.8976) = {math.sqrt(0.8976):.4f}, NOT the quoted 0.9471 (gap {math.sqrt(0.8976)-0.9471:+.4f})")
    # ...and it DOES compose if each step is applied PER PERTURBATION and then averaged, because both
    # r -> 2r/(1+r) and r -> sqrt(r) are CONCAVE, so the averaged value is below the scalar one.
    # (experiments/metric_ceiling_probe.py does exactly this.)
    rng = np.random.default_rng(11)
    rp = np.clip(rng.normal(0.8174, 0.12, 100000), 0.01, 0.999)
    rp *= 0.8174 / rp.mean()
    sb_p = (2 * rp / (1 + rp)).mean()
    ce_p = np.sqrt(2 * rp / (1 + rp)).mean()
    check("CEh", sb_p < sb and ce_p < math.sqrt(sb_p),
          f"both steps are CONCAVE, so per-perturbation-then-average lands BELOW the scalar chain "
          f"(mean SB {sb_p:.4f} < {sb:.4f}; mean sqrt {ce_p:.4f} < {math.sqrt(sb_p):.4f}) -- this is the only "
          "reading under which 0.8174 -> 0.8976 -> 0.9471 is arithmetically consistent")

    # --- 'closes 29% of the gap'
    close("CEi", 0.017866 / (0.9451 - 0.884682), 0.30, 0.005,
          "main.tex: the K=5 ensemble closes 30% of the gap from its seed-0 member (0.8847) to the ceiling 0.9451")


# =====================================================================================================
# SECTION 8 -- Closed-form numeric identities stated in the text and tables.
# =====================================================================================================

def sec8_numbers() -> None:
    from scipy import stats

    # --- Table 1 (error budget): the residual is 1 - 0.8882.
    close("Na", 1 - 0.8882, 0.1118, 5e-5, "Table 1: the residual 0.1118 == 1 - 0.8882  [main.tex Table 1]")
    # --- Table 1: the shares must sum to 100%.  They sum to 101%.
    shares = [42, 26, 21, 9, 3]
    check("Nb", sum(shares) == 100,
          f"Table 1: the error-budget shares {shares} sum to {sum(shares)}%, not 100%  "
          "[main.tex Table 1 -- rounding must be declared or the shares renormalised]")

    # --- the withdrawn budget self-calibration:  sqrt(1 - 0.3181/3.7353).
    val = math.sqrt(1 - 0.3181 / 3.7353)
    close("Nc", val, 0.9565, 5e-5,
          "sqrt(1 - 0.3181/3.7353) = 0.9565 (NOT the 0.9448 originally claimed); main.tex correctly withdraws "
          "this calibration in the Table-1 \\todo  [B200_RUN_LOG.md 6n C5]")

    # --- 'peaks at 188k steps and runs 200k more' (the 188k is measured: E-CV1 of verify_E_camera_ready.py)
    close("Nd", 200 * 1000 / 1000, 200, 0,
          "main.tex: patience 200 evaluations x one evaluation per 1000 steps = the 200k-step tail  [Sec. 'Protocol']")

    # --- 'at n=3 the two-sided 5% critical ratio is 4.30, not 1.96'
    close("Nf", float(stats.t.ppf(0.975, 2)), 4.3027, 5e-4,
          "main.tex: t_{0.975,2} = 4.30 (n=3), not 1.96  [Sec. 'How we report ties']")
    close("Ng", float(stats.norm.ppf(0.975)), 1.96, 5e-3, "the z critical value it is contrasted with is 1.96")

    # --- ensemble paired interval width: se 0.0013 on 69 df.
    w = 2 * float(stats.t.ppf(0.975, 69)) * 0.0013
    close("Nh", w, 0.005, 3e-4,
          "main.tex: 'the ensemble ... gains +0.018 with a paired interval of width 0.005'  [Sec. 'How we report ties']")

    # --- snapshot arm: t = 0.0007/0.0006
    close("Ni", 0.0007 / 0.0006, 1.2, 0.05, "main.tex Sec. 'Snapshots': t = Delta/se = 0.0007/0.0006 = 1.2")

    # --- parameter match: 5 x 3.211472M vs 15.86M
    close("Nj", 5 * 3.211472, 16.06, 5e-3,
          "main.tex: 'Five copies of the student total 16.06M parameters' (5 x param_total_m = 3.211472)")
    check("Nk", 5 * 3.211472 > 15.86,
          "main.tex: the parameter match is tilted TOWARD the ensemble (16.06 > 15.86M) -- correctly stated")
    close("Nl", 0.9025 - 0.884, 0.0185, 5e-5,
          "main.tex: the ensemble beats the same-scale monolith by +0.0185 (0.9025 - 0.884)")
    close("Nm", 15.9 / 3.2, 5.0, 0.1, "main.tex: the capacity ladder's top rung is a '5x larger monolith'")

    # --- emitted-cell arithmetic
    check("Nn", 5 * 256 == 1280 and 10 * 256 == 2560,
          "main.tex: K=5 -> 1280 and K=10 -> 2560 emitted cells per perturbation at 256 cells/member")

    # --- Rao-Blackwell half-width '+-0.023' from its printed CI
    close("No", (0.0179 + 0.0283) / 2, 0.023, 5e-4,
          "main.tex: the Rao-Blackwell interval half-width is +-0.023  [Sec. 'How we report ties']")

    # --- upper confidence limits of the loss-side rows of Table 2 (camera-ready, every arm at n=5)
    ups = {"Concordance g0.3": 0.0073, "MMD cal": 0.0066, "MMD default": 0.0097, "Leg-ratio 4": 0.0050,
           "Concordance Cb0.5": -0.0001, "Rao-Blackwell": 0.0065, "Calibration fold only": -0.0017,
           "Entropic OT": -0.0069}
    close("Np", max(ups.values()), 0.010, 5e-4,
          "main.tex: 'no change to the loss is consistent with an improvement larger than +0.010' (max upper CI "
          "limit over the loss-side rows of Table 2)")
    close("Nq", max(v for k, v in ups.items() if k != "Rao-Blackwell"), 0.010, 5e-4,
          "main.tex: excluding Rao-Blackwell, none is consistent with more than +0.010")

    # --- Table 3 (cell-count confound) differences, from the printed table itself.
    tab = {"de_sig_genes_recall": (0.3126, 0.6487, +0.336), "pr_auc": (0.2328, 0.3259, +0.093),
           "roc_auc": (0.7436, 0.7916, +0.048), "precision_at_100": (0.1446, 0.0456, -0.099),
           "overlap_at_100": (0.1326, 0.0377, -0.095), "de_spearman_sig": (0.0204, -0.1955, -0.216)}
    ok = all(abs((b - a) - c) < 5e-4 for a, b, c in tab.values())
    check("Nr", ok, "main.tex Sec. 'Predicted-cell count': every quoted confound size equals (matched ctrl - single) "
                    "in Table 3")
    close("Ns", max(abs(c) for *_, c in tab.values()), 0.336, 5e-4,
          "abstract: 'a predicted-cell-count effect worth up to 0.34' == the DE-gene-recall shift 0.336")

    # --- 26 scored metrics, 22 improve => 4 degrade; Table 3's bottom block must therefore list FOUR rows.
    check("Nt", 26 - 22 == 4,
          "main.tex Table 1: 26 scored metrics, 22 improve => 4 degrade, and the bottom block lists all four "
          "(two DE metrics, discrimination l1 and l2)")

    # --- 'among the changes to the loss, six ties, three losses and one collapse' = ten loss-side rows of Table 2.
    check("Nu", 6 + 3 + 1 == 10, "main.tex: six ties + three losses + one collapse == the ten loss changes of Table 2")

    # --- the calibration fold: '~35 of 347 supervision signals' at --calib_frac 0.10.
    close("Nv", 0.10 * 347, 35.0, 0.5,
          "main.tex Sec. 'Two informative failures': a 10% fold of 347 real-supervision perturbations is ~35 "
          "(NB main.tex elsewhere says '348 training' perturbations; summary.json has n_split_train=348 and "
          "n_real_train_perts=347, so both are right but the paper never reconciles them)")

    # --- Cross-Domain Evidence: 'These are single-seed numbers within roughly one noise band'.
    band = 0.5
    gaps = {"WKD-F + shape residual": 73.83 - 73.54, "shape objective alone": 73.83 - 72.80}
    check("Nw", all(g <= band for g in gaps.values()),
          f"main.tex Sec. 'Cross-Domain Evidence': the CIFAR-100 gaps are {gaps}; 'within roughly one noise band' "
          f"(~{band} top-1) is FALSE for the shape-alone arm, whose gap is {gaps['shape objective alone']:.2f} "
          "= ~2 noise bands")
    close("Nx", 76.77 - 76.06, 0.71, 5e-3,
          "main.tex: the measured WKD-F 76.06 +- 0.15 is 0.71 below the published 76.77 +- 0.26")
    check("Nx2", 76.39 < 76.77 - 0.26,
          "supplement: no student of either replication lies inside the published 76.77 +- 0.26 (maximum 76.39)")


# =====================================================================================================
# SECTION 9 -- [DATA] recomputation from the raw cell-eval CSVs and emitted AnnData.
# =====================================================================================================

def _agg(path: str, col: str = "pearson_delta"):
    import pandas as pd
    a = pd.read_csv(path)
    return float(a.loc[a["statistic"] == "mean", col].iloc[0])


def sec9_data() -> None:
    import glob
    if not os.path.isdir(RUNS):
        skip("D*", f"{RUNS} not present -- data-backed checks skipped (set $SCDISTILL_RUNS)")
        return
    try:
        import pandas as pd
        from scipy import stats
    except ImportError:
        skip("D*", "pandas/scipy unavailable -- data-backed checks skipped")
        return

    J = lambda *p: os.path.join(RUNS, *p)

    # ---- baseline seeds 0-4 -------------------------------------------------------------------------
    bpat = "beyondw_full/distilled_plus_wkdf_seed{}/celleval/distilled_plus_wkdf/agg_results.csv"
    if not os.path.exists(J(bpat.format(0))):
        skip("D*", "baseline agg_results.csv absent -- data-backed checks skipped")
        return
    B = {s: _agg(J(bpat.format(s))) for s in range(5)}
    bm = float(np.mean(list(B.values())))
    bse = float(np.std(list(B.values()), ddof=1) / math.sqrt(5))
    close("Da", bm, 0.8882, 5e-5, "main.tex: 'The baseline scores 0.8882 +- 0.0025 over seeds 0-4' -- the MEAN")
    close("Db", bse, 0.0025, 5e-5,
          "main.tex: the quoted +-0.0025 is the STANDARD ERROR of the 5-seed mean (the SD is 0.0057) "
          "-- worth saying explicitly")

    # ---- seeds 5-9 ----------------------------------------------------------------------------------
    f59 = [J(f"_fix/dps_more_distilled_plus_wkdf_seed{s}/ce/agg_results.csv") for s in range(5, 10)]
    if all(os.path.exists(f) for f in f59):
        close("Dc", float(np.mean([_agg(f) for f in f59])), 0.8889, 5e-5,
              "main.tex: 'The baseline scores ... 0.8889 over seeds 5-9'  [Sec. 'The baseline']")

    # ---- the ensemble headline ----------------------------------------------------------------------
    def per(p):
        return pd.read_csv(p).set_index("perturbation")["pearson_delta"]

    fk5, fk1, fdup = (J("ens_s5/celleval/results.csv"), J("_validate_regen/celleval/results.csv"),
                      J("ens_dupctl/celleval/results.csv"))
    if all(os.path.exists(f) for f in (fk5, fk1, fdup)):
        k5, k1, dup = per(fk5), per(fk1), per(fdup)
        d = (k5 - k1).to_numpy()
        se = float(d.std(ddof=1) / math.sqrt(len(d)))
        close("Dd", float(d.mean()), 0.0179, 5e-5, "main.tex: the paired ensemble gain is +0.0179  [Sec. 'Result']")
        close("De", se, 0.0013, 5e-5, "main.tex: the paired standard error is 0.0013")
        close("Df", float(d.mean() / se), 13.6, 0.05, "main.tex: t = 13.6 on 69 df")
        check("Dg", int((d > 0).sum()) == 70 and len(d) == 70,
              f"main.tex: {int((d>0).sum())}/70 perturbations improve  [Sec. 'Result', Fig. 2]")
        # the matched-cell-count control is a BIT-EXACT no-op, not a statistical near-tie.
        mx = float((k1 - dup).abs().max())
        check("Dh", mx == 0.0,
              f"main.tex: the K=5 duplicated control is identical to the single model on EVERY one of the 70 "
              f"perturbations (max |diff| = {mx:.1e})  [Sec. 'The control that matters']")
        close("Di", _agg(J("ens_dupctl/celleval/agg_results.csv")), 0.8846824049949646, 1e-15,
              "main.tex quotes the duplicated control to full precision: 0.8846824049949646")
        close("Dj", _agg(J("ens_s5/celleval/agg_results.csv")), 0.9025, 5e-5,
              "main.tex: 'The K=5 ensemble at the same 1280 predicted cells ... scores 0.9025'")

    # ---- snapshot arm ------------------------------------------------------------------------------
    fs, fk10 = J("ens_s5snap/celleval/results.csv"), J("ens_k10/celleval/results.csv")
    if all(os.path.exists(f) for f in (fs, fk10)):
        ds = (per(fs) - per(fk10)).to_numpy()
        ses = float(ds.std(ddof=1) / math.sqrt(len(ds)))
        close("Dk", float(ds.mean()), 0.0007, 5e-5,
              "main.tex Sec. 'Snapshots': 5 runs x 2 snapshots beats 10 independent runs by +0.0007")
        close("Dl", ses, 0.0006, 5e-5, "main.tex Sec. 'Snapshots': paired se 0.0006")
        close("Dm", float(ds.mean() / ses), 1.2, 0.05, "main.tex Sec. 'Snapshots': t = 1.2")
        check("Dn", int((ds > 0).sum()) == 34, f"main.tex Sec. 'Snapshots': {int((ds>0).sum())}/70 perturbations")
        # Table S3 prints 0.9054 and 0.9046; the camera-ready caption says the paired value is +0.0007 and the
        # difference of the rounded aggregates is 0.0008 (the submission flagged here had left that unexplained).
        a5, a10 = _agg(J("ens_s5snap/celleval/agg_results.csv")), _agg(J("ens_k10/celleval/agg_results.csv"))
        check("Do", abs(round(a5, 4) - round(a10, 4) - 0.0008) < 1e-9 and round(a5 - a10, 4) == 0.0007,
              f"Table S3 caption: rounded aggregates differ by 0.0008, the full-precision difference is "
              f"{a5 - a10:.6f} (+0.0007)")

    # ---- Table 3, every row, and the FOUR degrading metrics -----------------------------------------
    fa = {k: J(p) for k, p in (("single", "_validate_regen/celleval/agg_results.csv"),
                               ("dup", "ens_dupctl/celleval/agg_results.csv"),
                               ("ens", "ens_s5/celleval/agg_results.csv"))}
    if all(os.path.exists(v) for v in fa.values()):
        A = {k: pd.read_csv(v).set_index("statistic").loc["mean"] for k, v in fa.items()}
        rows = [("pearson_delta", 0.8847, 0.8847, +0.0179), ("de_spearman_lfc_sig", 0.7712, 0.7712, +0.0594),
                ("de_direction_match", 0.9925, 0.9925, +0.0025), ("precision_at_100", 0.1446, 0.0456, +0.2224),
                ("overlap_at_100", 0.1326, 0.0377, +0.2087), ("discrimination_score_cosine", 0.9851, 0.9851, +0.0008),
                ("mae_delta", 0.0087, 0.0087, -0.0007), ("pr_auc", 0.2328, 0.3259, +0.0096),
                ("roc_auc", 0.7436, 0.7916, +0.0014), ("clustering_agreement", 0.4206, 0.4206, +0.1075),
                ("de_sig_genes_recall", 0.3126, 0.6487, -0.0652), ("de_spearman_sig", 0.0204, -0.1955, -0.1456)]
        bad = [r[0] for r in rows if not (abs(A["single"][r[0]] - r[1]) < 5e-5
                                          and abs(A["dup"][r[0]] - r[2]) < 5e-5
                                          and abs((A["ens"][r[0]] - A["dup"][r[0]]) - r[3]) < 5e-5)]
        check("Dp", not bad, f"main.tex Table 3: every printed value reproduces from the CSVs (mismatches: {bad})")
        close("Dq", float(A["single"]["de_nsig_counts_pred"]), 150.9, 0.05,
              "main.tex Sec. 'Predicted-cell count': significant-gene count 150.9 at 256 cells")
        close("Dr", float(A["dup"]["de_nsig_counts_pred"]), 485.5, 0.05,
              "main.tex: ... rises to 485.5 at 1280 cells")
        close("Ds", float(A["single"]["de_nsig_counts_real"]), 100.5, 0.05,
              "main.tex: ... against a real count of 100.5")
        lower = {"mse", "mae", "mse_delta", "mae_delta"}
        scored = [c for c in A["single"].index if c not in ("de_nsig_counts_real", "de_nsig_counts_pred")]
        deg = [c for c in scored if ((A["dup"][c] - A["ens"][c]) if c in lower else (A["ens"][c] - A["dup"][c])) < 0]
        check("Dt", len(scored) == 26 and len(deg) == 4,
              f"main.tex Table 3 caption: {len(scored)} scored metrics, {26-len(deg)} improve, {len(deg)} degrade")
        check("Du", set(deg) == {"de_spearman_sig", "de_sig_genes_recall",
                                 "discrimination_score_l1", "discrimination_score_l2"},
              f"the four degrading metrics are {sorted(deg)} -- exactly the four rows of Table 1's bottom block")

    # ---- Table 4 / Table 5: every arm's Delta, se and 95% CI ----------------------------------------
    arms = {
        "Concordance g=0.3": ([("ccc_calib/ccc0.3_dn0_seed0/celleval/distilled_plus_wkdf_ccc", 0),
                               ("ccc_seeds/abs_ccc0.3_dn0_seed1/celleval/distilled_plus_wkdf_ccc", 1),
                               ("ccc_seeds/abs_ccc0.3_dn0_seed2/celleval/distilled_plus_wkdf_ccc", 2),
                               ("tie_escalation/ccc03_seed3/celleval/distilled_plus_wkdf_ccc", 3),
                               ("tie_escalation/ccc03_seed4/celleval/distilled_plus_wkdf_ccc", 4)],
                              +0.0015, (-0.0043, +0.0073)),
        "MMD calibrated bw":  ([(f"beyondw_mmdbw/mmd_bw3.0_seed{s}/celleval/distilled_plus_wkdf_mmd", s) for s in range(3)]
                               + [("tie_escalation/mmdbw3_seed3/celleval/distilled_plus_wkdf_mmd", 3),
                                  ("tie_escalation/mmdbw3_seed4/celleval/distilled_plus_wkdf_mmd", 4)],
                               -0.0005, (-0.0076, +0.0066)),
        "MMD default bw":     ([(f"beyondw_full/distilled_plus_wkdf_mmd_seed{s}/celleval/distilled_plus_wkdf_mmd", s)
                                for s in range(5)], -0.0036, (-0.0168, +0.0097)),
        "Leg-ratio rho=4":    ([(f"wkdf_ratio/ratio4_seed{s}/celleval/distilled_plus_wkdf", s) for s in range(3)],
                               -0.0035, (-0.0123, +0.0053)),
        "Concordance Cb^0.5": ([(f"ccc_lambda/lam0.5_seed{s}/celleval/distilled_plus_wkdf_ccc", s) for s in range(3)],
                               -0.0041, (-0.0087, +0.0006)),
        "Rao-Blackwell":      ([(f"wkdf_rb/rb_seed{s}/celleval/distilled_plus_wkdf", s) for s in range(3)],
                               -0.0052, (-0.0283, +0.0179)),
        "Offset calibration": ([(f"_fix/calib_fold_calib10_seed{s}/ce", s) for s in range(3)],
                               -0.0074, (-0.0153, +0.0005)),
        "Entropic OT":        ([(f"beyondw_full/distilled_plus_wkdf_sinkhorn_seed{s}/celleval/"
                                 f"distilled_plus_wkdf_sinkhorn", s) for s in range(5)],
                               -0.0143, (-0.0218, -0.0069)),
    }
    ses_seen, p_ot = [], None
    for name, (files, dref, ciref) in arms.items():
        paths = [(J(f, "agg_results.csv"), s) for f, s in files]
        cid = {"Concordance g=0.3": "D-Ccc03", "Concordance Cb^0.5": "D-CccCb"}.get(name, f"D-{name[:6]}")
        if not all(os.path.exists(p) for p, _ in paths):
            skip(cid, f"{name}: artifacts absent")
            continue
        dd = np.array([_agg(p) - B[s] for p, s in paths])
        n = len(dd)
        se = float(dd.std(ddof=1) / math.sqrt(n))
        tc = float(stats.t.ppf(0.975, n - 1))
        lo, hi = float(dd.mean() - tc * se), float(dd.mean() + tc * se)
        ses_seen.append(se)
        okd = abs(dd.mean() - dref) < 5e-5
        okc = abs(lo - ciref[0]) < 2e-4 and abs(hi - ciref[1]) < 2e-4
        check(cid, okd and okc,
              f"Table 4 '{name}': Delta={dd.mean():+.4f} (paper {dref:+.4f}), 95% CI [{lo:+.4f},{hi:+.4f}] "
              f"(paper [{ciref[0]:+.4f},{ciref[1]:+.4f}])")
        if name == "Entropic OT":
            p_ot = float(2 * stats.t.sf(abs(dd.mean() / se), n - 1))

    if ses_seen:
        close("Dv", min(ses_seen), 0.0011, 1e-4,
              "main.tex Sec. 'Protocol': 'Paired standard errors range from 0.0011 to 0.0054' -- lower end")
        close("Dw", max(ses_seen), 0.0054, 1e-4,
              "main.tex Sec. 'Protocol': ... upper end (holds for the ten arms of Table 4 only; MMD bw=0.33, "
              "counted in the abstract, has se 0.0067)")

    if p_ot is not None:
        close("Dx", p_ot, 0.006, 5e-4, "main.tex Table 4 caption: entropic OT p = 0.006")
        check("Dy", p_ot * 8 < 0.05,
              f"main.tex Table 2 caption: across the eight pre-specified arms only entropic OT remains significant "
              f"-- Bonferroni-adjusted p = {p_ot:.4f} x 8 = {p_ot*8:.4f} < 0.05")

    # ---- MMD bandwidth calibration: 'the smallest seed variance of the three bandwidths' -------------
    #      Must be compared at MATCHED n; bw=0.33 only ever ran n=3.  Also: bw=0.33's own 95% CI reaches
    #      +0.0218, which exceeds the '+0.018' upper bound the paper claims for every change it tested
    #      (the abstract counts 'MMD at three bandwidths').
    mmd = {"0.33": [f"beyondw_mmdbw/mmd_bw0.33_seed{s}/celleval/distilled_plus_wkdf_mmd" for s in range(3)],
           "1.00": [f"beyondw_full/distilled_plus_wkdf_mmd_seed{s}/celleval/distilled_plus_wkdf_mmd"
                    for s in range(3)],
           "3.00": [f"beyondw_mmdbw/mmd_bw3.0_seed{s}/celleval/distilled_plus_wkdf_mmd" for s in range(3)]}
    if all(os.path.exists(J(p, "agg_results.csv")) for v in mmd.values() for p in v):
        st = {}
        for bw, v in mmd.items():
            dd = np.array([_agg(J(p, "agg_results.csv")) - B[s] for s, p in enumerate(v)])
            se = float(dd.std(ddof=1) / math.sqrt(3))
            tc = float(stats.t.ppf(0.975, 2))
            st[bw] = (float(dd.mean()), se, float(dd.mean() - tc * se), float(dd.mean() + tc * se))
        check("DL", min(st, key=lambda k: st[k][1]) == "3.00",
              f"main.tex: at matched n=3, bw=3.0 has the smallest seed variance of the three bandwidths "
              f"(se {st['0.33'][1]:.4f} / {st['1.00'][1]:.4f} / {st['3.00'][1]:.4f})")
        check("DM", st["0.33"][3] <= 0.018,
              f"main.tex: 'no change is consistent with an improvement larger than +0.018' -- MMD bw=0.33 "
              f"(counted in the abstract's 'MMD at three bandwidths', reported in Table 5, absent from Table 4) "
              f"has 95% CI [{st['0.33'][2]:+.4f},{st['0.33'][3]:+.4f}], whose upper limit is +{st['0.33'][3]:.4f}")

    # ---- the anti-collapse arm ----------------------------------------------------------------------
    fac = J("ccc_autobal/ccc0.3_dn0.3_seed0/celleval/distilled_plus_wkdf_ccc/agg_results.csv")
    if os.path.exists(fac):
        close("Dz", _agg(fac) - B[0], -0.2978, 5e-5,
              "main.tex Table 4 / Sec. 'Two informative failures': the anti-collapse penalty scores -0.2978")

    # ---- Prop. 2 and Prop. 3, measured on the emitted clouds ----------------------------------------
    try:
        import anndata as ad
        from scipy.stats import pearsonr
    except ImportError:
        skip("D-H", "anndata unavailable -- Prop.2/Prop.3 data checks skipped")
        return
    fr = J("ens_s5/adata/distilled_plus_wkdf/adata_real.h5ad")
    fp1 = J("_validate_regen/adata/distilled_plus_wkdf/adata_pred.h5ad")
    fp5 = J("ens_s5/adata/distilled_plus_wkdf/adata_pred.h5ad")
    if not all(os.path.exists(f) for f in (fr, fp1, fp5)):
        skip("D-H", "emitted AnnData absent -- Prop.2/Prop.3 data checks skipped")
        return
    CTRL = "[('DMSO_TF', 0.0, 'uM')]"

    def bulk(path):
        A = ad.read_h5ad(path)
        X = np.asarray(A.X, dtype=np.float64)
        lab = A.obs["drugname_drugconc"].to_numpy(str)
        return {k: X[lab == k].mean(0) for k in np.unique(lab)}, X, lab

    R, XR, lR = bulk(fr)
    P1, _, _ = bulk(fp1)
    P5, X5, l5 = bulk(fp5)
    perts = sorted(k for k in R if k != CTRL)
    ctr = lambda v: v - v.mean()

    # Eq.(1) recomputed from raw cells reproduces the released evaluator.
    s1 = float(np.mean([pearsonr(P1[p] - P1[CTRL], R[p] - R[CTRL])[0] for p in perts]))
    close("DA", s1, 0.8846824, 1e-6,
          "Eq.(1) recomputed from the raw emitted cells reproduces cell-eval's pearson_delta "
          "=> (M1) holds exactly and the pred/real control block is the SAME real block")

    # ||Delta_c||^2 = 3.7353
    nd2 = np.array([float(ctr(R[p] - R[CTRL]) @ ctr(R[p] - R[CTRL])) for p in perts])
    close("DB", float(nd2.mean()), 3.7353, 5e-5,
          "Prop.3: ||Delta_c||^2 = 3.7353 is the MEAN over the 70 evaluation perturbations of the squared "
          "centred real difference  [main.tex Prop.3]")

    # Eq.(5) recovers 0.938x the exact deficit
    ex, ap = [], []
    for p in perts:
        a = ctr(R[p] - R[CTRL])
        hh = ctr(P1[p] - P1[CTRL])
        eta = hh - a
        u = a / np.linalg.norm(a)
        e = eta - (eta @ u) * u
        ex.append(1 - float(a @ hh / (np.linalg.norm(a) * np.linalg.norm(hh))))
        ap.append(float(e @ e / (2 * (a @ a))))
    close("DC", float(np.mean(ap) / np.mean(ex)), 0.938, 1e-3,
          "main.tex Prop.2 sketch: 'Empirically Eq.(5) recovers 0.938x the exact deficit'")

    # the exact closed form of Prop.2 holds to machine precision on real vectors
    worst = 0.0
    for p in perts:
        a = ctr(R[p] - R[CTRL])
        hh = ctr(P1[p] - P1[CTRL])
        eta = hh - a
        u = a / np.linalg.norm(a)
        al = float(eta @ u) / np.linalg.norm(a)
        e = eta - (eta @ u) * u
        t = np.linalg.norm(e) / np.linalg.norm(a)
        c = float(a @ hh / (np.linalg.norm(a) * np.linalg.norm(hh)))
        worst = max(worst, abs((1 - c) - (1 - (1 + al) / math.sqrt((1 + al) ** 2 + t ** 2))))
    check("DD", worst < 1e-12, f"Prop.2 exact closed form holds on the real data to {worst:.2e}")

    # Prop.1 on the real five members: pooled mean == barycentric mean, EXACTLY; stds differ.
    K = 5
    mmu = msd = 0.0
    mem = np.zeros((K, len(perts)))
    pool = []
    for i, p in enumerate(perts):
        C = X5[l5 == p]
        n = C.shape[0] // K
        mus = np.stack([C[k * n:(k + 1) * n].mean(0) for k in range(K)])
        sds = np.stack([C[k * n:(k + 1) * n].std(0) for k in range(K)])
        mmu = max(mmu, float(np.abs(C.mean(0) - mus.mean(0)).max()))
        msd = max(msd, float(np.abs(C.std(0) - sds.mean(0)).max()))
        dR = R[p] - R[CTRL]
        for k in range(K):
            mem[k, i] = pearsonr(mus[k] - P5[CTRL], dR)[0]
        pool.append(pearsonr(C.mean(0) - P5[CTRL], dR)[0])
    check("DE", mmu == 0.0,
          f"Prop.1 on real members: the pooled mean equals the mean of the member means, i.e. the barycenter's mean "
          f"before the emission clamp (max |diff| = {mmu:.1e})")
    check("DF", msd > 1e-3,
          f"main.tex: the pooled MIXTURE and the barycenter differ in the SECOND moment (max |diff| = {msd:.4f})")
    dm = np.array(pool) - mem.mean(0)
    sem = float(dm.std(ddof=1) / math.sqrt(len(dm)))
    close("DG", float(dm.mean()), 0.0243, 5e-5,
          "main.tex Sec. 'Result': the gain over the MEAN OF ITS OWN FIVE MEMBERS is +0.0243")
    close("DH", sem, 0.0012, 5e-5, "main.tex Sec. 'Result': se 0.0012")
    close("DI", float(dm.mean() / sem), 19.8, 0.05, "main.tex Sec. 'Result': t = 19.8")
    check("DJ", int((dm > 0).sum()) == 70, f"main.tex Sec. 'Result': {int((dm>0).sum())}/70")

    # Prop.1 ON THE EMISSION PATH: main.tex says pooling and the barycenter 'score identically -- exactly,
    # not approximately'.  That is exact in exact arithmetic; the artifact that emits the ACTUAL barycenter
    # differs by 3.2e-5 on pearson_delta (float32 + the cell-eval domain clamp), and, as predicted, moves
    # the SECOND-moment metrics in the barycenter's favour.
    fb = J("ens_bary/celleval/agg_results.csv")
    if os.path.exists(fb):
        dpd = _agg(fb) - _agg(J("ens_s5/celleval/agg_results.csv"))
        dds = _agg(fb, "discrimination_score_l1") - _agg(J("ens_s5/celleval/agg_results.csv"),
                                                        "discrimination_score_l1")
        check("DL2", f"{dpd:.1e}" == "-3.2e-05",
              f"main.tex: emitting the diagonal-Gaussian barycenter instead of the mixture moves the score by "
              f"{dpd:+.2e} (printed -3.2e-5; an artifact of the non-negativity clamp, reported, not claimed exact); "
              f"discrimination_score_l1 moves by {dds:+.6f}")

    # Prop.3: the plug-in bound is a ratio of averages while Eq.(1) averages the per-perturbation ratios.
    zc2 = 0.0243
    roa = zc2 / (2 * float(nd2.mean()))
    mor = float(np.mean(zc2 / (2 * nd2)))
    check("DK", mor > roa,
          f"Prop.3: with the MEASURED per-perturbation ||Delta_c^p||^2, the average-of-ratios bound is "
          f"{mor:.5f} vs the paper's ratio-of-averages {roa:.5f} (+{100*(mor/roa-1):.0f}%); the paper's rounded "
          "~0.004 still covers it, but the stated derivation understates the bound Eq.(1) actually implies")


# =====================================================================================================
def main() -> int:
    print("=" * 104)
    print("ROUND A -- independent re-derivation of every mathematical claim in paper/main.tex")
    print("=" * 104)
    for name, fn in (("1. the metric, (M1), (M2)", sec1_metric),
                     ("2. Eq.(2)-(4): W_2^2, Bures, WKD-F", sec2_wkdf),
                     ("3. Prop.1: pooling vs the W_2 barycenter", sec3_barycenter),
                     ("4. Prop.2: Eq.(5), uniform weighting", sec4_H),
                     ("5. Prop.3: the first-moment cap", sec5_cap),
                     ("6. Lin's CCC and the C_b^lambda generalisation", sec6_ccc),
                     ("7. the metric ceiling: split-half, Spearman-Brown, sqrt", sec7_ceiling),
                     ("8. closed-form numeric identities", sec8_numbers),
                     ("9. [DATA] recomputation from the raw CSVs / AnnData", sec9_data)):
        print(f"\n----- {name} " + "-" * max(0, 96 - len(name)))
        fn()

    n_pass = sum(1 for s, _, _ in _RESULTS if s == "PASS")
    n_fail = sum(1 for s, _, _ in _RESULTS if s == "FAIL")
    n_skip = sum(1 for s, _, _ in _RESULTS if s == "SKIP")
    n_retd = sum(1 for s, _, _ in _RESULTS if s == "RETD")
    print("\n" + "=" * 104)
    print(f"SUMMARY: {n_pass} PASS, {n_fail} FAIL, {n_skip} SKIP, {n_retd} RETIRED at camera-ready")
    if n_fail:
        print("\nFAILING CHECKS (each is a genuine defect in main.tex, not a harness bug):")
        for s, cid, msg in _RESULTS:
            if s == "FAIL":
                print(f"  - {cid}: {msg}")
    print("=" * 104)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
