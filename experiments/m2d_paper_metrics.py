"""M2d: re-score the generator arms on the PAPER's metrics (R2_w / WMSE / DE), not on distributional shape.

WHY. Judging perturbation generators by c2st / marginal_W1 against an `identity` baseline (copy real control
cells) is the wrong bar: identity inherits REAL marginals for free, so it is near-unbeatable on shape metrics
while predicting ZERO perturbation effect (our M1a battery: identity de_overlap 0.01, de_sign_acc 0.00,
pearson_delta 0.00). The quantity that matters is the mu_all-referenced DELTA, scored with the
well-calibrated R2_w / WMSE of Mejia/Wang et al. (ICML 2025) -- exactly what `eval_wellcalibrated.py`
(authors' code, audited, 18/18 tests) computes, and what STATE's own paper reports on.

Design (one held-out cell line, e.g. C32, full X_hvg gene space):
  * mu_all  = mean of per-drug real means over the line's drugs (paper's reference; removes control bias)
  * weights = DEG weights from an INDEPENDENT vs-rest DE t-statistic on REAL cells (paper's protocol).
              NEVER |delta_true| -- that is the circular weight that once flipped our headline -0.50 -> +0.44.
  * arms    = identity (control cells) | energy | sliced (axis+max-sliced) | critic_onpol
              each trained per drug on the TRAIN half of the real perturbed cells (via m2b trainers)
  * score   = R2_w and WMSE of delta_pred vs delta_true on the HELD-OUT half, plus DE overlap/sign/pearson.

Identity should now score ~0 / negative (it predicts no effect); a loss that learns the shift should win.
This is the adjudication that actually answers "is the distilled/generated model better?".

Usage: <tx1-python> m2d_paper_metrics.py --line C32 --n_drugs 8 --steps 2000
"""
from __future__ import annotations
import argparse, csv, json, os, sys
import numpy as np
import h5py
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import metrics as M  # noqa: E402
import eval_wellcalibrated as E  # noqa: E402  (authors' wmse / r2_score_on_deltas, audited)
from m1_drug_blindness import _cat_codes, _read_rows, CONTROL, PLATE_DIR  # noqa: E402
from m2b_residual_generator import train_energy, train_sliced, train_critic, _gen  # noqa: E402


def vsrest_t(target_cells: np.ndarray, rest_cells: np.ndarray) -> np.ndarray:
    """Per-gene Welch t-statistic of one drug's real cells vs ALL OTHER drugs' real cells (scanpy
    rank_genes_groups 'vs rest' analogue). This is the paper's DE score used to build DEG weights.
    It is a function of the REAL data only -- independent of any model's prediction -- and is NOT
    |delta_true| (which would be circular)."""
    m1, m2 = target_cells.mean(0), rest_cells.mean(0)
    v1, v2 = target_cells.var(0, ddof=1), rest_cells.var(0, ddof=1)
    n1, n2 = len(target_cells), len(rest_cells)
    se = np.sqrt(v1 / n1 + v2 / n2) + 1e-12
    return (m1 - m2) / se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plate", default=os.path.join(PLATE_DIR, "holdout_plate10.h5"))
    ap.add_argument("--line", default="C32")
    ap.add_argument("--n_drugs", type=int, default=8, help="0 = all")
    ap.add_argument("--min_cells", type=int, default=400)
    ap.add_argument("--n_cells", type=int, default=800)
    ap.add_argument("--n_ctrl", type=int, default=2000)
    ap.add_argument("--dim", type=int, default=2000, help="top-d most-variable genes (2000 = full X_hvg)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arms", default="energy,sliced,critic_onpol")
    ap.add_argument("--state_sim", default="", help="STATE infer output h5ad -> adds the TEACHER arm")
    ap.add_argument("--out", default=os.environ.get("SCD_REPO", ".") + "/experiments/results_m2d")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[device] {device}", flush=True)
    rng = np.random.default_rng(args.seed)
    want = [a.strip() for a in args.arms.split(",") if a.strip()]

    f = h5py.File(args.plate, "r")
    cn_cats, cn_codes = _cat_codes(f, "cell_name")
    dg_cats, dg_codes = _cat_codes(f, "drugname_drugconc")
    lc = cn_cats.index(args.line); line_mask = cn_codes == lc
    ctrl_code = dg_cats.index(CONTROL)

    drug_idx = {}
    for dci, dname in enumerate(dg_cats):
        if dname == CONTROL:
            continue
        ii = np.where(line_mask & (dg_codes == dci))[0]
        if len(ii) >= args.min_cells:
            drug_idx[dname] = ii[:args.n_cells]
    all_drugs = list(drug_idx)
    drugs = all_drugs[: args.n_drugs] if args.n_drugs > 0 else all_drugs
    ctrl_ii = np.where(line_mask & (dg_codes == ctrl_code))[0]
    ctrl_ii = ctrl_ii if len(ctrl_ii) <= args.n_ctrl else np.sort(rng.choice(ctrl_ii, args.n_ctrl, replace=False))

    Xh = f["obsm"]["X_hvg"]
    need = np.unique(np.concatenate([ctrl_ii] + [drug_idx[d] for d in all_drugs]))
    block = _read_rows(Xh, need).astype(np.float32)
    pos = {int(g): k for k, g in enumerate(need)}
    getX = lambda ii: block[[pos[int(x)] for x in ii]]
    Xctrl = getX(ctrl_ii)

    # gene subspace + mu_all over ALL drugs of this line (the paper's reference)
    pooled = np.vstack([getX(drug_idx[d]) for d in all_drugs])
    gsel = np.argsort(-pooled.var(0))[: args.dim]
    per_drug_mean = {d: getX(drug_idx[d])[:, gsel].mean(0) for d in all_drugs}
    MU = E.mu_all([per_drug_mean[d] for d in all_drugs])
    Xc = Xctrl[:, gsel]
    hc = len(Xc) // 2
    ctrl_tr, ctrl_te = Xc[:hc], Xc[hc:]
    print(f"[data] line={args.line} drugs_scored={len(drugs)} (mu_all over {len(all_drugs)}) dim={args.dim}", flush=True)

    # optional TEACHER arm: STATE's predicted cells (from `state tx infer`), same gene subspace
    SIM = None; MU_STATE = None
    if args.state_sim:
        import anndata as ad
        S = ad.read_h5ad(args.state_sim)
        SIM = (np.asarray(S.obsm["X_hvg"], dtype=np.float32)[:, gsel],
               S.obs["drugname_drugconc"].astype(str).values)
        # CRITICAL: STATE's deltas must be referenced to STATE's OWN mu_all (mean of ITS per-drug means),
        # not the real mu_all -- otherwise a constant offset (mu_real - mu_state) is charged to the teacher
        # and R2_w collapses spuriously. This mirrors drug_distill_flagship.py (mu_p for pred, mu_r for real).
        sm_means = [SIM[0][SIM[1] == d].mean(0) for d in all_drugs if (SIM[1] == d).sum() >= 20]
        MU_STATE = E.mu_all(sm_means) if sm_means else None
        print(f"[teacher] STATE sim {SIM[0].shape}, {len(set(SIM[1]))} perts, "
              f"mu_state over {len(sm_means)} drugs; ||mu_real-mu_state||={np.linalg.norm(MU - MU_STATE):.4f}", flush=True)

    rows = []
    for dname in drugs:
        X = getX(drug_idx[dname])[:, gsel]
        h = len(X) // 2
        tr, te = X[:h], X[h:2 * h]
        # independent DEG weights: vs-rest t-stat on REAL cells (train half only -> no eval leakage)
        rest = np.vstack([getX(drug_idx[d])[:, gsel] for d in all_drugs if d != dname])
        w = E.deg_weights(np.nan_to_num(vsrest_t(tr, rest), nan=0.0))
        delta_true = te.mean(0) - MU                      # scored on the HELD-OUT half

        preds = {"identity": ctrl_te[rng.integers(0, len(ctrl_te), size=len(te))],
                 # mean baseline: predict mu_all (zero delta) -> the paper's trivial reference
                 "mean_baseline": np.tile(MU, (len(te), 1))}
        if SIM is not None and MU_STATE is not None:
            sm = SIM[0][SIM[1] == dname]
            if len(sm) >= 20:
                # re-reference STATE into the real frame: subtract ITS mu_all, add the real mu_all
                preds["STATE_teacher"] = sm[rng.integers(0, len(sm), size=len(te))] - MU_STATE + MU
        trainers = {
            "energy": lambda: train_energy(tr, ctrl_tr, args.dim, args.steps, args.bs, device, args.seed, args.hidden),
            "sliced": lambda: train_sliced(tr, ctrl_tr, args.dim, args.steps, args.bs, device, args.seed, args.hidden),
            "critic_onpol": lambda: train_critic(tr, ctrl_tr, args.dim, args.steps, args.bs, device, args.seed, args.hidden, True),
        }
        for m in [a for a in want if a in trainers]:
            G = trainers[m]()
            with torch.no_grad():
                preds[m] = _gen(G, ctrl_te, len(te), device, np.random.default_rng(args.seed)).cpu().numpy()

        for m, samp in preds.items():
            dp = np.asarray(samp, np.float64).mean(0) - MU
            r = {"drug": dname, "method": m,
                 "r2_w": E.r2_w(delta_true, dp, w),
                 "wmse": E.wmse_metric(delta_true, dp, w),
                 "spread_ratio": M.spread_ratio(np.asarray(samp, np.float64), te.astype(np.float64))}
            r.update(M.de_metrics(dp, delta_true))
            rows.append(r)
        got = {r["method"]: r["r2_w"] for r in rows if r["drug"] == dname}
        print(f"  {dname[:24]:24} R2_w " + " ".join(f"{m}={v:+.3f}" for m, v in got.items()), flush=True)

    keys = ["r2_w", "wmse", "de_overlap_topk", "de_sign_acc_topk", "pearson_delta", "spread_ratio"]
    names = [m for m in ["STATE_teacher", "energy", "sliced", "critic_onpol", "identity", "mean_baseline"]
             if any(r["method"] == m for r in rows)]
    agg = {m: {k: float(np.nanmedian([r[k] for r in rows if r["method"] == m])) for k in keys} for m in names}
    with open(os.path.join(args.out, "per_drug.csv"), "w", newline="") as fh:
        w_ = csv.DictWriter(fh, fieldnames=["drug", "method"] + keys); w_.writeheader()
        for r in rows:
            w_.writerow({k: r.get(k) for k in ["drug", "method"] + keys})
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"line": args.line, "n_drugs": len(drugs), "dim": args.dim, "aggregate": agg}, fh, indent=2)

    print(f"\n==== M2d: PAPER metrics (median over {len(drugs)} drugs). R2_w higher=better, WMSE lower=better ====")
    print(f"{'method':14} {'R2_w':>8} {'WMSE':>10} {'DE_overlap':>11} {'DE_sign':>8} {'pearson_d':>10} {'spread':>7}")
    for m in names:
        a = agg[m]
        print(f"{m:14} {a['r2_w']:+8.3f} {a['wmse']:10.4f} {a['de_overlap_topk']:11.3f} "
              f"{a['de_sign_acc_topk']:8.3f} {a['pearson_delta']:+10.3f} {a['spread_ratio']:7.2f}")
    trained = [m for m in names if m in ("energy", "sliced", "critic_onpol")]
    if trained:
        best = max(trained, key=lambda m: agg[m]["r2_w"])
        print(f"\n[M2d] best trained arm = {best} (R2_w {agg[best]['r2_w']:+.3f})")
        for ref in ("identity", "mean_baseline", "STATE_teacher"):
            if ref in agg:
                d = agg[best]["r2_w"] - agg[ref]["r2_w"]
                print(f"   vs {ref:14} {agg[ref]['r2_w']:+.3f}  -> student {'BEATS' if d > 0 else 'loses to'} it by {abs(d):.3f}")
    print(f"[done] wrote {args.out}/summary.json")


if __name__ == "__main__":
    main()
