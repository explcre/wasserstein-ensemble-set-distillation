"""§corr-teacher PRE-GPU SELF-CONSISTENCY GATE for the correlation-consistent-teacher idea
(design/correlation_consistent_teacher.md). Decides — with NO GPU and NO training — whether optimal low-rank
shrinkage of the teacher delta matrix removes NOISE (good) or SIGNAL (bad), before any expensive run.

PROTOCOL (null-safe by construction — cross-validated denoising):
  * Build the teacher delta matrix over TRAIN perts ONLY (firewall: eval/val perts never enter the SVD), in the
    SAME 2000-HVG space the WKD-F loss + cell-eval use (obsm["X_hvg"]). Delta_p = mean(pert_p cells) - mean(ctrl).
  * Split each pert's cells (AND the control cells) into two INDEPENDENT halves A, B -> D_A, D_B in R^{P x G}.
  * BASELINE  c0 = mean_p corr_genes(D_A[p], D_B[p])   (the raw target's self-consistency; teacher-lever measured ~0.74)
  * DENOISE half A (truncated-SVD rank r, fit on A only), then measure corr with the INDEPENDENT raw half B:
        c(r) = mean_p corr_genes( denoise_r(D_A)[p], D_B[p] )
    B is independent, so spurious low-rank structure in A CANNOT raise c(r) -- this is the "generic smoothing" guard.
    If max_r c(r) > c0 at an INTERIOR rank, the removed components were noise => the denoised target is a strictly
    better estimate of the true delta => training on it should RAISE pearson_delta. That is the go/no-go for GPU.
  * Symmetrise (denoise B predict A) and average. Also the Gavish-Donoho (2017) parameter-free optimal shrinker.
  * NEGATIVE control: a random orthonormal subspace of the same rank (should NOT beat c0) -- confirms the gain is
    the DATA's low-rank structure, not projection onto any r-dim subspace.
"""
from __future__ import annotations
import os, sys
import numpy as np

import anndata as ad

# The three firewall pieces, inlined VERBATIM from the audited m7 path (values, not a reimplementation of logic):
#   CONTROL     == m1_drug_blindness.CONTROL
#   split       == m7.load_fewshot_split (reads Arc's generalization.toml [fewshot."tahoe_holdout.C32"])
#   TRAIN set   == m7.partition_perts: present - TEST - VAL - {CONTROL}, TEST wins a tie (conservative)
CONTROL = "[('DMSO_TF', 0.0, 'uM')]"


def load_fewshot_split(toml_path, line, dataset="tahoe_holdout"):
    try:
        import tomllib as _toml
        cfg = _toml.loads(open(toml_path, "rb").read().decode())
    except ModuleNotFoundError:
        import tomli as _toml
        cfg = _toml.load(open(toml_path, "rb"))
    fs = cfg.get("fewshot", {}); key = f"{dataset}.{line}"
    if key not in fs:
        raise SystemExit(f"FATAL: {toml_path!r} has no [fewshot.\"{key}\"] (has {sorted(fs)})")
    test, val = set(fs[key].get("test", [])), set(fs[key].get("val", []))
    if not test:
        raise SystemExit("FATAL: empty test list")
    return test, val


def partition_train(present, test, val, control=CONTROL):
    present = set(present) - {control}
    TEST = present & set(test)
    VAL = (present & set(val)) - TEST
    TRAIN = present - TEST - VAL
    if TRAIN & (TEST | VAL):
        raise RuntimeError("SPLIT IS NOT A PARTITION")
    if not TEST:
        raise SystemExit("FATAL: no test pert present")
    return sorted(TRAIN)

SIM = os.environ.get("SIM", os.environ.get("SCD_DATA", "data") + "/scdistill_fewshot/C32_simulated_fewshot.h5ad")
TOML = os.environ.get("TOML", os.environ.get("SCD_DATA", "data") + "/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml")
LINE = os.environ.get("LINE", "C32")
SEED = int(os.environ.get("SEED", "0"))


def _corr_rows(A, B):
    """mean over rows of Pearson corr across columns (the pearson_delta geometry)."""
    A = A - A.mean(1, keepdims=True); B = B - B.mean(1, keepdims=True)
    num = (A * B).sum(1)
    den = np.sqrt((A * A).sum(1) * (B * B).sum(1)) + 1e-12
    return float(np.mean(num / den))


def _truncate(D, r):
    """rank-r truncated SVD reconstruction of D (fit on D itself)."""
    U, s, Vt = np.linalg.svd(D, full_matrices=False)
    s2 = s.copy(); s2[r:] = 0.0
    return (U * s2) @ Vt


def _gavish_donoho(D):
    """parameter-free Frobenius-optimal singular-value shrinkage (Gavish & Donoho 2017), unknown noise level.
    beta = min/max shape; noise sigma estimated from the median singular value via the MP median."""
    m, n = D.shape
    beta = min(m, n) / max(m, n)
    U, s, Vt = np.linalg.svd(D, full_matrices=False)
    # MP median (Gavish-Donoho 2014 eq. for mu_beta), numerically
    def mp_median(beta):
        lo, hi = (1 - np.sqrt(beta))**2, (1 + np.sqrt(beta))**2
        xs = np.linspace(lo, hi, 20001)
        pdf = np.sqrt(np.maximum((hi - xs) * (xs - lo), 0)) / (2 * np.pi * beta * xs)
        cdf = np.cumsum(pdf) * (xs[1] - xs[0])
        return xs[np.searchsorted(cdf, 0.5)]
    sigma = np.median(s) / np.sqrt(max(m, n) * mp_median(beta))
    y = s / (sigma * np.sqrt(max(m, n)))
    with np.errstate(invalid="ignore"):
        eta = np.where(y > 1 + np.sqrt(beta), np.sqrt(np.maximum((y**2 - beta - 1)**2 - 4 * beta, 0)) / y, 0.0)
    s_shrunk = eta * sigma * np.sqrt(max(m, n))
    return (U * s_shrunk) @ Vt, int((s_shrunk > 0).sum())


def build_delta_halves(rng):
    print(f"[load] {SIM}", flush=True)
    S = ad.read_h5ad(SIM)
    X = np.asarray(S.obsm["X_hvg"] if "X_hvg" in S.obsm else S.X, dtype=np.float32)
    drug = S.obs["drugname_drugconc"].astype(str).values
    present = sorted(set(drug))
    test, val = load_fewshot_split(TOML, LINE)
    train = partition_train(present, test, val)                # TRAIN perts only -- the firewall
    print(f"[firewall] {len(train)} TRAIN perts (eval/val excluded); CONTROL={CONTROL!r}; G={X.shape[1]}", flush=True)

    def halfmean(mask):
        idx = np.where(mask)[0]; rng.shuffle(idx)
        h = len(idx) // 2
        return X[idx[:h]].mean(0), X[idx[h:]].mean(0)
    cA, cB = halfmean(drug == CONTROL)                          # independent control halves
    DA, DB = [], []
    for p in train:
        mA, mB = halfmean(drug == p)
        DA.append(mA - cA); DB.append(mB - cB)
    return np.asarray(DA), np.asarray(DB)


def main():
    rng = np.random.default_rng(SEED)
    DA, DB = build_delta_halves(rng)
    P = DA.shape[0]
    c0 = 0.5 * (_corr_rows(DA, DB) + _corr_rows(DB, DA))
    print(f"\n[baseline] raw half-split self-consistency c0 = {c0:.4f}  (P={P})", flush=True)

    ranks = sorted(set([1, 2, 3, 5, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128, min(P - 1, 200), P - 1]))
    ranks = [r for r in ranks if 1 <= r < P]
    print("[rank sweep] r : c(r)=mean_p corr(denoise_r(A), B) symmetrised   (want an INTERIOR peak > c0)")
    best = (0, c0)
    for r in ranks:
        cr = 0.5 * (_corr_rows(_truncate(DA, r), DB) + _corr_rows(_truncate(DB, r), DA))
        flag = "  <-- peak" if cr > best[1] else ""
        if cr > best[1]:
            best = (r, cr)
        print(f"   r={r:4d} : {cr:.4f}{flag}", flush=True)

    gdA, kA = _gavish_donoho(DA); gdB, kB = _gavish_donoho(DB)
    c_gd = 0.5 * (_corr_rows(gdA, DB) + _corr_rows(gdB, DA))
    print(f"\n[Gavish-Donoho optimal shrink] c_GD = {c_gd:.4f}  (auto-rank A={kA}, B={kB})", flush=True)

    # NEGATIVE control: random r*-dim subspace (not the data's) must NOT beat c0
    r_star = best[0] if best[0] > 0 else 16
    Q = np.linalg.qr(rng.standard_normal((DA.shape[1], r_star)))[0]
    crandA = _corr_rows((DA @ Q) @ Q.T, DB); crandB = _corr_rows((DB @ Q) @ Q.T, DA)
    c_rand = 0.5 * (crandA + crandB)
    print(f"[neg-control] random {r_star}-dim subspace c_rand = {c_rand:.4f}  (must stay <= c0)", flush=True)

    dpp = best[1] - c0
    print("\n================= VERDICT =================")
    print(f"  raw c0={c0:.4f} | best rank r*={best[0]} c*={best[1]:.4f} (Δ={dpp:+.4f}) | GD={c_gd:.4f} | rand={c_rand:.4f}")
    if dpp > 0.01 and best[0] < P - 1 and c_rand <= c0 + 0.005:
        print("  PASS: low-rank denoising RAISES self-consistency at an interior rank, and a random subspace does")
        print("        NOT -> the teacher delta is low-rank signal + full-rank noise. GO for GPU (corr-consistent teacher).")
    else:
        print("  FAIL/WEAK: denoising does not cleanly beat raw (or the random subspace matches it) -> the low-rank")
        print("        premise is not supported; do NOT spend GPU. The idea is refuted cheaply.")
    print("===========================================")


if __name__ == "__main__":
    main()
