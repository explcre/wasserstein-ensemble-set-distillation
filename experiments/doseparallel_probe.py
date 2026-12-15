"""§doseparallel-PROBE — is the DOSE axis a usable prior? (CPU, training-free, leak-free)

WHY THIS AXIS, AFTER EVERYTHING ELSE FAILED
-------------------------------------------
The refutation history is a closed argument about ONE framework: "make the student's per-pert delta vector match
a fixed target vector, under some reweighting." Within it:
  * PER-GENE reweighting is capped by §6gz-beatwkdf-design (H): the metric weights genes UNIFORMLY over the
    complement of the single scale direction, so Huber / Mahalanobis / precision / DE-weighting cannot help.
  * PER-DIRECTION (affine/correlation) is worth O(1/G)=0.05%; §6gz-metalign-SCREEN measured +0.0075 ± 0.0067.
  * PER-PERT reweighting (§pertnorm-PROBE, this repo) helps only under SEVERE capacity limits and decays to
    0.0000 by rank 12 — and the student is task-bound, not capacity-bound (§capacity-ladder-P200).
  * TARGET QUALITY (teacher-lever n1000, corr-teacher low-rank denoise) is FULLY ABSORBED once real labels are
    present (§corr-teacher-CONVERGED-2x2: dps 0.886 -> 0.886).
So the remaining move is not another weighting: it is to change WHAT IS ESTIMATED, using structure the task has
and the loss ignores.

THE STRUCTURE. The 1138 perturbations are not 1138 independent objects: they are ~380 DRUGS x 3 DOSES
(0.05 / 0.5 / 5.0 uM). Under any single-target pharmacological response model (Hill / Emax with one dominant
response axis), raising the dose of one drug scales the response along a SHARED direction rather than rotating
it: Δ(drug, dose) ≈ s(dose) · v(drug), with s a scalar dose-response and v the drug's response direction.

WHY THAT MATTERS *SPECIFICALLY* FOR THIS METRIC. `pearson_delta` is per-pert affine-invariant: it scores the
DIRECTION of the delta and discards its magnitude. So if dose-parallelism holds, the only scored quantity --
the direction v(drug) -- is SHARED by 3 perturbations, and can be estimated from ~3x the cells. That is a
variance reduction on exactly the scored object, obtained from structure rather than new data. It is a prior on
the ESTIMATOR/hypothesis class, not a reweighting of the loss, so it sits outside the capped space above.
(Contrast the gene-manifold Laplacian, which already failed: that is a prior across GENES, i.e. inside the
per-gene family (H) rules out. This is a prior across PERTURBATIONS.)

WHAT IS MEASURED. Purely descriptive, on REAL held-out deltas, no training and no student:
  (1) SAME-DRUG cross-dose direction agreement  corr_g(Δ_{d,i}, Δ_{d,j})   -- how parallel are doses?
  (2) DIFFERENT-DRUG agreement (the null band)  corr_g(Δ_{d}, Δ_{d'})      -- is (1) merely a global stress axis?
  (3) The decisive quantity: does POOLING a drug's doses beat the single-dose estimate at predicting a HELD-OUT
      dose of that same drug? Pool doses {i != k} -> predict dose k, versus using one other dose alone.
      If pooling wins, the shared-direction prior carries usable information.

(1) alone is NOT sufficient: a large (1) with an equally large (2) means every drug pushes cells along one
common stress axis and the "prior" carries no drug-specific content. The gap (1)-(2) is the real signal, and
test (3) is the one that decides usability.
"""
from __future__ import annotations

import argparse
import ast
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _parse_pert(name: str):
    """'[(\"DrugName\", 0.05, \"uM\")]' -> ('DrugName', 0.05). Returns (None, None) if unparseable."""
    try:
        lit = ast.literal_eval(name)
        if isinstance(lit, list) and lit and isinstance(lit[0], (tuple, list)) and len(lit[0]) >= 2:
            return str(lit[0][0]), float(lit[0][1])
    except Exception:
        pass
    return None, None


def _centred(v):
    return v - v.mean()


def _corr(a, b, eps=1e-12):
    ac, bc = _centred(a), _centred(b)
    den = np.linalg.norm(ac) * np.linalg.norm(bc)
    return float(ac @ bc / den) if den > eps else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ssd", default=os.environ.get("SCD_DATA", "data"))
    ap.add_argument("--min_cells", type=int, default=50, help="min real cells for a (drug,dose) to enter")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import teacher_dispersion_probe as P
    P.SSD = args.ssd
    P.TRUTH = f"{args.ssd}/arc_data/tahoe_holdout_h5ad/c26.h5ad"
    P.TOML = f"{args.ssd}/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml"
    P.SIM = f"{args.ssd}/scdistill_fewshot/C32_simulated_fewshot.h5ad"
    P.MIN_CELLS = args.min_cells

    eval_perts, REAL, SIM = P.load_eval_clouds()
    import beyond_teacher_probe as B
    B.TRUTH, B.TOML, B.SIM = P.TRUTH, P.TOML, P.SIM
    _plates, ctrl = B.per_plate_ctrl_means()
    ctrl = np.asarray(ctrl, dtype=np.float64).ravel()

    # ---- real mean-delta per pert, grouped by drug ---------------------------------------------------------
    by_drug = defaultdict(dict)
    for p in eval_perts:
        drug, dose = _parse_pert(p)
        if drug is None:
            continue
        cloud = np.asarray(REAL[p], dtype=np.float64)
        d = (cloud.mean(axis=0) if cloud.ndim == 2 else cloud) - ctrl
        if np.linalg.norm(_centred(d)) < 1e-9:
            continue
        by_drug[drug][dose] = _centred(d)

    multi = {d: v for d, v in by_drug.items() if len(v) >= 2}
    print(f"\n[probe] {len(eval_perts)} held-out perts -> {len(by_drug)} drugs, "
          f"{len(multi)} with >=2 doses present ({sum(len(v) for v in multi.values())} perts)")
    if not multi:
        raise SystemExit("No drug has >=2 doses among the held-out eval perts on this plate -- "
                         "this probe needs multi-dose coverage; try --min_cells lower or the TRAIN perts.")

    # ---- (1) same-drug cross-dose agreement, (2) different-drug null band ---------------------------------
    same = [_corr(v[a], v[b]) for v in multi.values()
            for i, a in enumerate(sorted(v)) for b in sorted(v)[i + 1:]]
    rng = np.random.default_rng(args.seed)
    drugs = sorted(multi)
    diff = []
    for _ in range(2000):
        d1, d2 = rng.choice(len(drugs), size=2, replace=False)
        v1, v2 = multi[drugs[d1]], multi[drugs[d2]]
        diff.append(_corr(v1[rng.choice(sorted(v1))], v2[rng.choice(sorted(v2))]))
    same, diff = np.array(same), np.array(diff)
    print("\n=== (1)/(2) DIRECTION AGREEMENT of real mean-deltas (corr across genes) ===")
    print(f"  SAME drug, different dose : mean {same.mean():+.4f}  median {np.median(same):+.4f}  n={len(same)}")
    print(f"  DIFFERENT drugs (null band): mean {diff.mean():+.4f}  median {np.median(diff):+.4f}  n={len(diff)}")
    gap = same.mean() - diff.mean()
    print(f"  GAP (drug-specific content) = {gap:+.4f}")
    print("  A gap near 0 would mean the agreement is a single shared stress axis, NOT drug identity => prior useless.")

    # ---- (3) THE DECISIVE TEST: does pooling a drug's other doses beat a single other dose? ---------------
    print("\n=== (3) DECISIVE — predict a held-out dose of the SAME drug ===")
    pooled_s, single_s = [], []
    for v in multi.values():
        doses = sorted(v)
        if len(doses) < 3:
            continue
        for k in doses:
            others = [d for d in doses if d != k]
            tgt = v[k]
            pooled = np.mean([v[o] / np.linalg.norm(v[o]) for o in others], axis=0)  # direction-only pooling
            pooled_s.append(_corr(pooled, tgt))
            single_s.append(float(np.mean([_corr(v[o], tgt) for o in others])))
    if pooled_s:
        pooled_s, single_s = np.array(pooled_s), np.array(single_s)
        d = pooled_s - single_s
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
        print(f"  n = {len(d)} held-out (drug,dose) targets, drugs with >=3 doses")
        print(f"  pooled other doses : {pooled_s.mean():.4f}")
        print(f"  single other dose  : {single_s.mean():.4f}")
        print(f"  paired Δ           : {d.mean():+.4f} ± {se:.4f}  ({abs(d.mean())/se:.1f} se)" if se == se else "")
    else:
        print("  SKIPPED: no drug has >=3 doses among the held-out perts (need 3 to hold one out and pool 2).")

    print("\n=== VERDICT ===")
    if gap < 0.05:
        print(f"  FAIL: same-drug agreement is not drug-specific (gap {gap:+.4f}). The dose prior is a shared")
        print("  stress axis, carries no per-drug information => do NOT build it. Report the negative.")
    elif pooled_s is not None and len(pooled_s) and d.mean() > 0 and abs(d.mean()) / se > 2:
        print(f"  PASS: doses are drug-specifically parallel (gap {gap:+.4f}) AND pooling doses beats a single")
        print(f"  dose by {d.mean():+.4f} ({abs(d.mean())/se:.1f} se) at predicting a held-out dose.")
        print("  => a shared-direction-per-drug prior carries real, usable information the loss ignores.")
    else:
        print(f"  PARTIAL: drug-specific parallelism exists (gap {gap:+.4f}) but pooling does not clearly beat a")
        print("  single dose, so the variance-reduction argument is unproven. Weak basis for GPU.")


if __name__ == "__main__":
    main()
