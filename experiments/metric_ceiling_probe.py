"""§ceiling-PROBE — how much room is there ABOVE dps at all? The measurement-noise ceiling of `pearson_delta`.

CPU-only, training-free, leak-free. This does not propose a loss. It asks the prior question that the whole
beat-WKD-F campaign has been assuming an answer to.

------------------------------------------------------------------------------------------------------------
THE ARGUMENT

Every fair reshaping of the loss lands on the same score: dps 0.8882 (n=5, certified), sinkhorn -0.0143,
calibrated MMD -0.0007, calibrated CCC -0.0007, and the (H)-derived per-gene / per-direction / per-pert
reweightings are capped or decay to zero. Meanwhile the student at 0.8882 already BEATS ITS OWN TEACHER
(0.8472, measured on the same 70 perts), so it is not teacher-fidelity-limited either.

That pattern is what you see when the binding constraint is not the objective but the RULER. The metric is

    pearson_delta_p = corr_g( D_hat_p , D_real_p )        with   D_real_p = D_true_p + eps_p

where D_real_p is a MEAN over a finite number of real cells, so eps_p is sampling noise. A predictor that
recovered D_true_p EXACTLY would therefore not score 1.0 -- it would score sqrt(r), where r is the reliability
of D_real_p as an estimate of D_true_p. If sqrt(r) is near 0.89, then dps is already at the ceiling and every
tie we measured is FORCED, not a failure of imagination.

------------------------------------------------------------------------------------------------------------
HOW RELIABILITY IS MEASURED (split-half + Spearman-Brown)

For each eval pert p, split its real cells into two disjoint halves A, B and form two independent delta
estimates. Their agreement is the reliability of a HALF-sized estimate:

    r_half(p) = corr_g( D_A , D_B )

Spearman-Brown then gives the reliability of the FULL-sized estimate, and the attenuation formula gives the
ceiling for a perfect predictor scored against that noisy estimate:

    r_full = 2 r_half / (1 + r_half)                CEILING = sqrt(r_full)

THE CONTROL REFERENCE, and why the bias direction is the safe one. Both halves are referenced to the SAME
control mean -- exactly what `pearson_delta` does -- so they share that control's error, which makes them agree
MORE than two truly independent estimates would. r_half is therefore an OVER-estimate and CEILING is an UPPER
bound. That is the conservative direction for this argument: if dps already sits at an over-estimated ceiling,
the "we are at the ruler's limit" reading is strengthened, not weakened.

CAVEAT, stated plainly. Split-half reliability measures only SAMPLING noise in the real cells. It does not
capture systematic error (batch/plate effects, the log1p transform, the HVG restriction), which would lower the
true ceiling further. So `CEILING` here is an UPPER bound on what any predictor can score. A student at the
ceiling is proof there is no headroom; a student below it does NOT prove headroom exists.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _corr(a, b, eps=1e-12):
    ac, bc = a - a.mean(), b - b.mean()
    d = np.linalg.norm(ac) * np.linalg.norm(bc)
    return float(ac @ bc / d) if d > eps else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ssd", default=os.environ.get("SCD_DATA", "data"))
    ap.add_argument("--reps", type=int, default=20, help="random split-half repetitions per pert")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dps", type=float, default=0.8882, help="the certified dps score to compare against")
    ap.add_argument("--out", default=None,
                    help="write the result as JSON here.  Without this the probe only prints, and the "
                         "0.9471 quoted in the paper has no artifact behind it (audit C, B6).")
    args = ap.parse_args()

    import teacher_dispersion_probe as P
    P.SSD = args.ssd
    P.TRUTH = f"{args.ssd}/arc_data/tahoe_holdout_h5ad/c26.h5ad"
    P.TOML = f"{args.ssd}/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml"
    P.SIM = f"{args.ssd}/scdistill_fewshot/C32_simulated_fewshot.h5ad"

    eval_perts, REAL, SIM = P.load_eval_clouds()
    import beyond_teacher_probe as B
    B.TRUTH, B.TOML, B.SIM = P.TRUTH, P.TOML, P.SIM
    _plates, ctrl_cells = B.per_plate_ctrl_means()
    ctrl_mean = np.asarray(ctrl_cells, dtype=np.float64).ravel()

    rng = np.random.default_rng(args.seed)
    rows = []
    for p in eval_perts:
        C = np.asarray(REAL[p], dtype=np.float64)
        if C.ndim != 2 or C.shape[0] < 8:
            continue
        n = C.shape[0]
        sh = []
        for _ in range(args.reps):
            idx = rng.permutation(n)
            A, Bh = C[idx[: n // 2]], C[idx[n // 2:]]
            # SHARED control mean -- exactly what `pearson_delta` computes for both sides. Both halves carry the
            # same ctrl error, which makes them agree MORE than truly independent estimates would, so r_half here
            # is an OVER-estimate and the resulting ceiling is an UPPER bound. That is the conservative direction
            # for the no-headroom argument, so the shared form is reported and no split-control variant is needed.
            sh.append(_corr(A.mean(0) - ctrl_mean, Bh.mean(0) - ctrl_mean))
        rows.append((p, n, float(np.mean(sh))))
    if not rows:
        raise SystemExit("no eval pert had enough real cells")

    ns = np.array([r[1] for r in rows])
    rh = np.array([r[2] for r in rows])
    rfull = 2 * rh / (1 + rh)
    ceil = np.sqrt(np.clip(rfull, 0, 1))

    print(f"\n[ceiling] {len(rows)} eval perts | real cells/pert: median {int(np.median(ns))} "
          f"(min {ns.min()}, max {ns.max()}) | {args.reps} split-half reps each")
    print("\n=== SHARED-control split-half (what `pearson_delta` literally computes; ceiling OVER-estimated) ===")
    print(f"  r_half  (half-sample reliability) : mean {rh.mean():.4f}  median {np.median(rh):.4f}")
    print(f"  r_full  (Spearman-Brown)          : mean {rfull.mean():.4f}")
    print(f"  CEILING = sqrt(r_full)            : mean {ceil.mean():.4f}  median {np.median(ceil):.4f}")
    print(f"\n  dps (certified n=5)               : {args.dps:.4f}")
    gap = ceil.mean() - args.dps
    print(f"  HEADROOM (ceiling - dps)          : {gap:+.4f}")
    print()
    if gap < 0.01:
        print("  => dps is AT the measurement-noise ceiling. There is no room for ANY loss to win, and every")
        print("     tie measured in this campaign is FORCED by the ruler rather than by a failure of the")
        print("     objective. This is the mechanism-level explanation of 'WKD-F unbeaten'.")
    elif gap < 0.05:
        print(f"  => headroom {gap:+.4f} is BELOW the >0.05 a win must clear, so no loss change can produce a")
        print("     reportable beat even if it captured ALL remaining signal. Same conclusion, weaker form.")
    else:
        print(f"  => headroom {gap:+.4f} EXCEEDS the win bar, so the ceiling does NOT explain the ties and a")
        print("     better objective could in principle still win. The negative results stand on their own.")
    print("\n  Note the bias direction: sharing one control mean across both halves inflates r_half, so this")
    print("  ceiling is an OVER-estimate. The true ceiling is lower, which strengthens the no-headroom reading.")
    print("  Split-half also captures ONLY sampling noise -- systematic error (plate/batch, log1p, HVG) would")
    print("  lower it further. So CEILING is an upper bound on what any predictor can score.")

    if args.out:
        rec = {
            "ceiling": float(ceil.mean()),
            "ceiling_median": float(np.median(ceil)),
            "r_half_mean": float(rh.mean()),
            "r_half_median": float(np.median(rh)),
            "r_full_spearman_brown_mean": float(rfull.mean()),
            "dps_reference": float(args.dps),
            "headroom": float(ceil.mean() - args.dps),
            "n_perts": len(rows),
            "reps_per_pert": int(args.reps),
            "seed": int(args.seed),
            "real_cells_per_pert": {"median": int(np.median(ns)), "min": int(ns.min()), "max": int(ns.max())},
            "per_pert": [{"pert": p, "n_cells": int(n), "r_half": float(r),
                          "r_full": float(2 * r / (1 + r)), "ceiling": float(np.sqrt(max(2 * r / (1 + r), 0.0)))}
                         for (p, n, r) in rows],
            "estimator": (
                "For each of the 70 eval perts: split its real cells into random disjoint halves, form two "
                "delta estimates against a SHARED control mean (the mean of every C32 plate10 DMSO cell in "
                "c26.h5ad), correlate them across genes, average over reps -> r_half(p).  Spearman-Brown "
                "r_full = 2r/(1+r) and the attenuation correction ceiling = sqrt(r_full) are applied PER "
                "PERTURBATION and only then averaged over perts.  The chain does NOT compose as scalars: "
                "both maps are concave, so the averaged value sits below the value of the averaged inputs."),
            "caveats": [
                "UPPER bound: both halves share one control mean, which inflates r_half.",
                "Sampling noise only: systematic error (plate/batch, log1p, HVG) would lower the true ceiling.",
                "Control-block dependent: this uses the FULL-plate control mean, not the 1000-cell "
                "seed-derived block cell-eval scores against.  Recomputing on the block-0 control gives "
                "a different value; see paper/verify/constants.json.",
            ],
            "sources": [P.TRUTH, P.TOML, P.SIM],
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(rec, fh, indent=2)
        print(f"\n  [artifact] wrote {args.out}")


if __name__ == "__main__":
    main()
