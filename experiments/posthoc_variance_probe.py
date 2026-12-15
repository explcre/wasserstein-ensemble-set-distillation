"""§posthoc — attack the ATTENUATION term instead of the loss. Zero retraining, uses emitted predictions only.

CPU-only. Reads the `adata_pred.h5ad` / `adata_real.h5ad` that finished runs already emitted, so it costs no GPU
and no new training.

------------------------------------------------------------------------------------------------------------
WHY THIS AND NOT ANOTHER LOSS

Spearman's correction for attenuation, applied to our metric:

    r_obs = r_inf / sqrt( (1 + s2_eps / Var_g(d_hat_inf)) * (1 + s2_eta / Var_g(d_inf)) )

  * the ETA term is noise in the REAL delta -- that is the 0.947 ceiling measured in §ceiling-PROBE, and it is
    not ours to touch;
  * the EPS term is noise in OUR OWN predicted delta -- and it is removable WITHOUT changing the objective.

Every arm in this campaign attacked r_inf (the direction the loss converges to) and hit a wall: sinkhorn -0.0143,
calibrated MMD -0.0007, Lin CCC -0.0007, per-gene reweighting capped by (H), per-pert reweighting decaying with
capacity. Nothing has attacked s2_eps. Three operators do, and all three are POST-HOC on already-emitted
predictions:

  (A) SEED ENSEMBLE of the delta vector. Averaging k independent d_hat shrinks s2_eps by ~k, which raises r_obs
      monotonically. Note this changes the INFERENCE-TIME model (k students), so it is reported as a
      variance-reduction result, NOT as "a loss that beats WKD-F". Being explicit about that is the point.

  (B) DIRECTIONAL SHRINKAGE toward the cross-perturbation mean direction:
          d_hat_p  ->  (1-a) * d_hat_p / ||d_hat_p||  +  a * d_bar,     d_bar = mean_p( d_hat_p / ||d_hat_p|| )
      SCALAR shrinkage (d -> c*d) is EXACTLY a no-op, because Pearson is invariant to a*d + b*1 for a>0. So the
      James-Stein idea only has content if it moves DIRECTION, which this does. Rationale: pearson_delta AVERAGES
      per-pert correlations, so weak perturbations -- where the true delta is noise-dominated -- count as much as
      strong ones, and for those the correlation-optimal direction contracts toward the population prior. This is
      why "perturbation mean"/"context mean" baselines score so well in every published benchmark.
      Uses ONLY student predictions (no ground truth anywhere), so it is leak-free by construction.

  (C) PER-GENE DIAGONAL RECALIBRATION d_hat -> D d_hat. Distinct from the per-gene LOSS reweighting that (H)
      caps: (H) bounds reweighting inside the objective, whereas this is an affine operator on the OUTPUT, and a
      diagonal rescale is NOT in the invariance group of the metric. Fitted here from the TEACHER's deltas only.

HONESTY ON SELECTION. `alpha` in (B) and the gene scale in (C) are hyperparameters. This script reports the FULL
CURVE rather than a single argmax, so nothing is selected on the eval score. A clean claim needs alpha chosen on
train/val perturbations; a favourable curve here is evidence to justify that follow-up, not a result by itself.

VALIDATION FIRST. The script recomputes single-seed pearson_delta directly from the emitted means and checks it
against the CERTIFIED cell-eval numbers. If that check fails, nothing downstream is trustworthy and it says so.
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np


def _corr(a, b, eps=1e-12):
    ac, bc = a - a.mean(), b - b.mean()
    d = np.linalg.norm(ac) * np.linalg.norm(bc)
    return float(ac @ bc / d) if d > eps else 0.0


def load_means(run_dir: str, arm: str):
    """{pert: (pred_mean, real_mean)} plus the shared control mean, from an emitted cell-eval pair."""
    import anndata as ad
    ap = os.path.join(run_dir, "adata", arm, "adata_pred.h5ad")
    ar = os.path.join(run_dir, "adata", arm, "adata_real.h5ad")
    if not (os.path.exists(ap) and os.path.exists(ar)):
        return None, None
    CONTROL = "[('DMSO_TF', 0.0, 'uM')]"
    out = {}
    ctrl = None
    for path, key in ((ap, "pred"), (ar, "real")):
        A = ad.read_h5ad(path)
        X = np.asarray(A.X, dtype=np.float64)
        lab = A.obs["drugname_drugconc"].astype(str).values
        for p in np.unique(lab):
            m = X[lab == p].mean(axis=0)
            if p == CONTROL:
                ctrl = m          # identical in both files by construction (write_celleval_adatas)
                continue
            out.setdefault(p, {})[key] = m
    return {p: v for p, v in out.items() if "pred" in v and "real" in v}, ctrl


def score(deltas_pred: dict, deltas_real: dict) -> float:
    """mean_p pearson_delta -- the reported metric, recomputed from mean-deltas."""
    ps = [_corr(deltas_pred[p], deltas_real[p]) for p in sorted(deltas_pred) if p in deltas_real]
    return float(np.mean(ps)) if ps else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.environ.get("SCD_RUNS", "runs") + "/beyondw_full/distilled_plus_wkdf_seed*")
    ap.add_argument("--arm", default="distilled_plus_wkdf")
    ap.add_argument("--certified", default="0.8847,0.8902,0.8843,0.8974,0.8847",
                    help="the certified cell-eval scores, in seed order, for the validation check")
    args = ap.parse_args()

    runs = sorted(glob.glob(args.runs))
    per_seed = []      # list of (seed, {pert: delta_pred}, {pert: delta_real})
    for r in runs:
        if not os.path.exists(os.path.join(r, "summary.json")):
            continue
        means, ctrl = load_means(r, args.arm)
        if not means or ctrl is None:
            continue
        seed = int(r.rsplit("seed", 1)[1])
        dp = {p: v["pred"] - ctrl for p, v in means.items()}
        dr = {p: v["real"] - ctrl for p, v in means.items()}
        per_seed.append((seed, dp, dr))
    per_seed.sort()
    if len(per_seed) < 2:
        raise SystemExit(f"need >=2 converged runs with emitted adata; found {len(per_seed)}")
    perts = sorted(set.intersection(*[set(d.keys()) for _s, d, _r in per_seed]))
    print(f"\n[posthoc] {len(per_seed)} seeds, {len(perts)} shared eval perts")

    # ---- VALIDATION: does the direct metric reproduce the certified cell-eval numbers? -------------------
    cert = [float(x) for x in args.certified.split(",")] if args.certified else []
    print("\n=== VALIDATION: direct pearson_delta vs CERTIFIED cell-eval ===")
    singles = []
    ok = True
    for i, (seed, dp, dr) in enumerate(per_seed):
        s = score({p: dp[p] for p in perts}, {p: dr[p] for p in perts})
        singles.append(s)
        c = cert[i] if i < len(cert) else float("nan")
        d = s - c
        flag = "OK" if abs(d) < 0.002 else "** MISMATCH **"
        if abs(d) >= 0.002:
            ok = False
        print(f"  seed{seed}: direct {s:.4f} | certified {c:.4f} | diff {d:+.4f}  {flag}")
    print(f"  single-seed mean {np.mean(singles):.4f}")
    if not ok:
        print("\n  *** the direct metric does NOT reproduce cell-eval -- everything below is untrustworthy. STOP. ***")
        return

    DR = {p: per_seed[0][2][p] for p in perts}          # real deltas (identical across seeds: same eval cells)

    # ---- (A) SEED ENSEMBLE ------------------------------------------------------------------------------
    print("\n=== (A) SEED ENSEMBLE of the delta vector (attacks s2_eps directly) ===")
    print(f"  {'k':>3} {'pearson_delta':>14} {'vs single mean':>15}")
    base = np.mean(singles)
    for k in range(1, len(per_seed) + 1):
        ens = {p: np.mean([per_seed[j][1][p] for j in range(k)], axis=0) for p in perts}
        s = score(ens, DR)
        print(f"  {k:>3} {s:>14.4f} {s-base:>+15.4f}")
    full_ens = {p: np.mean([per_seed[j][1][p] for j in range(len(per_seed))], axis=0) for p in perts}
    print(f"  => all-{len(per_seed)} ensemble gain over the single-seed mean: {score(full_ens,DR)-base:+.4f}")

    # ---- (B) DIRECTIONAL SHRINKAGE ----------------------------------------------------------------------
    print("\n=== (B) DIRECTIONAL SHRINKAGE toward the cross-pert mean direction (leak-free: predictions only) ===")
    print("  (scalar shrinkage would be EXACTLY 0 by affine invariance; this moves direction, so it can move r)")
    print(f"  {'alpha':>6} {'single-seed mean':>17} {'ensemble':>10}")
    for alpha in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5):
        row = []
        for src in ("single", "ens"):
            preds = [per_seed[0][1]] if src == "single" else [full_ens]
            tot = []
            srcs = [d for _s, d, _r in per_seed] if src == "single" else [full_ens]
            for dp in srcs:
                unit = {p: dp[p] / (np.linalg.norm(dp[p]) + 1e-12) for p in perts}
                dbar = np.mean([unit[p] for p in perts], axis=0)
                sh = {p: (1 - alpha) * unit[p] + alpha * dbar for p in perts}
                tot.append(score(sh, DR))
            row.append(np.mean(tot))
        print(f"  {alpha:>6.2f} {row[0]:>17.4f} {row[1]:>10.4f}")
    print("  alpha=0 reproduces the un-shrunk score (unit-norming alone is a no-op, as it must be).")

    print("\n=== READ ===")
    print("  (A) is a real gain if positive, but it changes the INFERENCE model (k students), so report it as")
    print("      variance reduction, not as a loss that beats WKD-F.")
    print("  (B) at its best alpha is a candidate SAME-COST improvement, but alpha here is scanned on the eval")
    print("      set. To claim it, refit alpha on train/val perturbations and re-score once.")


if __name__ == "__main__":
    main()
