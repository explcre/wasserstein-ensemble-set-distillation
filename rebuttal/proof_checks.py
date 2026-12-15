"""Numerical checks of every identity and inequality used in the proofs of Propositions 1-4 (supplement).

Each check prints the largest violation over many random instances; all must be at float precision (or, for the
Monte-Carlo statements, within sampling error). This does not replace the proofs; it guards against algebra slips.

    python rebuttal/proof_checks.py
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

rng = np.random.default_rng(20261028)


def w2sq(x, y):
    """Exact squared 2-Wasserstein distance between two uniform empirical measures of equal size (assignment)."""
    c = ((x[:, None, :] - y[None, :, :]) ** 2).sum(-1)
    r, k = linear_sum_assignment(c)
    return c[r, k].mean()


def prop1():
    """Step 1: W2^2(nu^t, nu_k) = W2^2(nu, nu_k) + 2<t, mean(nu)-mean(nu_k)> + |t|^2.
    Step 3: a 1-D barycenter (quantile average) has mean equal to the weighted mean of the member means."""
    worst1 = 0.0
    for _ in range(200):
        n, d = 12, 3
        nu, nuk, t = rng.normal(size=(n, d)), rng.normal(size=(n, d)) * 2 + 1, rng.normal(size=d)
        lhs = w2sq(nu + t, nuk)
        rhs = w2sq(nu, nuk) + 2 * t @ (nu.mean(0) - nuk.mean(0)) + t @ t
        worst1 = max(worst1, abs(lhs - rhs))
    worst3 = 0.0
    for _ in range(200):
        K, n = 4, 50
        members = [np.sort(rng.gamma(rng.uniform(0.5, 3), size=n) + rng.normal()) for _ in range(K)]
        w = rng.dirichlet(np.ones(K))
        bary = sum(wk * m for wk, m in zip(w, members))   # 1-D W2 barycenter of equal-size samples = quantile average
        worst3 = max(worst3, abs(bary.mean() - sum(wk * m.mean() for wk, m in zip(w, members))))
    print(f"Prop 1  step 1 translation identity  max |err| = {worst1:.2e}")
    print(f"Prop 1  barycenter mean = weighted mean   max |err| = {worst3:.2e}")


def prop2():
    """corr = 1/sqrt(1+r^2) exactly; r^2/2 - 3 r^4/8 <= 1-corr <= r^2/2; diag(P_perp) = 1 - 1/G - a_g^2/|a|^2."""
    worst_id, worst_lo, worst_hi, worst_diag = 0.0, 0.0, 0.0, 0.0
    for _ in range(2000):
        G = int(rng.integers(5, 300))
        delta = rng.normal(size=G) * rng.uniform(0.2, 3)
        pred = delta + rng.normal(size=G) * rng.uniform(0.01, 1.5) + rng.normal()   # + a shared offset (M2)
        a = delta - delta.mean()
        eta = (pred - pred.mean()) - a
        alpha = eta @ a / (a @ a)
        if 1 + alpha <= 0:
            continue
        e = eta - alpha * a
        corr = np.corrcoef(pred, delta)[0, 1]
        r2 = (e @ e) / ((1 + alpha) ** 2 * (a @ a))
        worst_id = max(worst_id, abs(corr - 1 / np.sqrt(1 + r2)))
        worst_lo = max(worst_lo, (r2 / 2 - 3 * r2 ** 2 / 8) - (1 - corr))   # must be <= 0
        worst_hi = max(worst_hi, (1 - corr) - r2 / 2)                       # must be <= 0
        u1, u2 = np.ones(G) / np.sqrt(G), a / np.linalg.norm(a)
        P = np.eye(G) - np.outer(u1, u1) - np.outer(u2, u2)
        worst_diag = max(worst_diag, np.abs(np.diag(P) - (1 - 1 / G - a ** 2 / (a @ a))).max())
        assert np.abs(P @ eta - e).max() < 1e-9
    print(f"Prop 2  exact identity corr = 1/sqrt(1+r^2)   max |err| = {worst_id:.2e}")
    print(f"Prop 2  lower bound violated by at most {max(worst_lo, 0):.2e};  upper bound by at most {max(worst_hi, 0):.2e}")
    print(f"Prop 2  per-gene weight = diag(P_perp)   max |err| = {worst_diag:.2e}")


def prop3():
    """E|P(b+z)|^2 = |Pb|^2 + E|Pz|^2 when E[z]=0 (Monte Carlo, correlated z), and |Pz| <= |z| always."""
    G = 50
    a = rng.normal(size=G); a -= a.mean()
    u1, u2 = np.ones(G) / np.sqrt(G), a / np.linalg.norm(a)
    P = np.eye(G) - np.outer(u1, u1) - np.outer(u2, u2)
    b = rng.normal(size=G)
    L = rng.normal(size=(G, G)) / np.sqrt(G)                 # correlated noise: no independence across genes
    z = rng.normal(size=(200000, G)) @ L.T
    z -= z.mean(0)                                           # exact mean zero over the sample
    lhs = (((b + z) @ P.T) ** 2).sum(1).mean()
    rhs = ((P @ b) ** 2).sum() + ((z @ P.T) ** 2).sum(1).mean()
    proj_ok = ((z @ P.T) ** 2).sum(1) <= (z ** 2).sum(1) + 1e-12
    print(f"Prop 3  cross term vanishes: |lhs - rhs| = {abs(lhs - rhs):.2e} (relative {abs(lhs - rhs) / rhs:.1e})")
    print(f"Prop 3  |P z| <= |z| on all {proj_ok.size} draws: {bool(proj_ok.all())}")


def prop4():
    """(1/K) sum |u_k|^2 - |u_bar|^2 = (1/K) sum |u_k - u_bar|^2 (exact ambiguity identity)."""
    worst = 0.0
    for _ in range(2000):
        K, G = int(rng.integers(2, 15)), int(rng.integers(3, 200))
        u = rng.normal(size=(K, G)) + rng.normal(size=G)
        ub = u.mean(0)
        worst = max(worst, abs((u ** 2).sum(1).mean() - ub @ ub - ((u - ub) ** 2).sum(1).mean()))
    print(f"Prop 4  ambiguity identity   max |err| = {worst:.2e}")


if __name__ == "__main__":
    prop1(); prop2(); prop3(); prop4()
