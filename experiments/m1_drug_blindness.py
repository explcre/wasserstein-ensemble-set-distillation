"""M1 (go/no-go): is the fixed-kernel energy/MMD loss BLIND to broken joint structure on DRUG?

The decisive kill-test for thesis T1 (learned-critic distributional distillation). On Tahoe DRUG
held-out cell lines (the regime where STATE has proven real signal, R2_w +0.385), we ask whether
the set-level object STATE trains and is evaluated under -- energy distance / MMD -- can even SEE a
surrogate that matches the mean and per-gene marginals but DESTROYS the gene-gene joint structure,
which a nonlinear classifier (C2ST) separates trivially.

Surrogates vs the real perturbed cloud (all in the model's own X_hvg -> PCA-50 latent):
  * mean_perfect    : real mean, zero spread            (mode-collapse null)
  * mean_diag_noise : real mean + per-dim Gaussian       (diagonal Gaussian; breaks correlations, Gaussianizes marginals)
  * coord_shuffle   : real cloud, each coord independently row-permuted
                      (EXACT same mean + EXACT same marginals; ONLY the joint dependence is destroyed -- the purest test)
  * identity        : control cells unchanged            (no-effect null; sanity)

GO (T1 has legs) if, aggregated over drugs: the structure-broken surrogates (esp. coord_shuffle)
sit near the true-vs-true energy_floor (energy_excess ~ 0, mmd ~ 0 => energy is BLIND) while
c2st_auc -> ~1.0 (a classifier CATCHES the broken structure). NO-GO if energy_excess is large for
coord_shuffle too (energy is NOT blind on drug) -> no learned-critic motivation; fall back to a
benchmark paper. Pure numpy/sklearn battery (experiments/metrics.py); reads only obsm['X_hvg'] from
Arc's held-out Tahoe plates -- NO STATE inference required for the go/no-go.

Usage: <tx1-python> m1_drug_blindness.py --line C32 --n_drugs 8 --n_cells_pert 300   (dry run)
       ... --n_drugs 0 (all drugs) --lines all                                        (full run)
"""
from __future__ import annotations
import argparse, csv, json, os, sys
import numpy as np
import h5py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics as M  # noqa: E402

CONTROL = "[('DMSO_TF', 0.0, 'uM')]"
PLATE_DIR = os.environ.get("SCD_DATA", "data") + "/arc_data/tahoe_data"


def _cat_codes(f, col):
    """Return (categories:list[str], codes:np.ndarray) for a categorical obs column."""
    g = f["obs"][col]
    cats = [c.decode() if isinstance(c, bytes) else str(c) for c in g["categories"][:]]
    codes = g["codes"][:]
    return cats, codes


def _read_rows(dset, idx):
    """Read rows `idx` (any order) from an h5py 2-D dataset; h5py needs increasing order."""
    idx = np.asarray(idx)
    order = np.argsort(idx)
    out = dset[np.sort(idx), :]
    inv = np.empty_like(order); inv[order] = np.arange(len(order))
    return out[inv]


def run_line(f, line, drugs_wanted, args, rng, pca_ref=None):
    """Score all surrogates for one held-out cell line; returns (rows, pca) . One plate handle f."""
    from sklearn.decomposition import PCA
    cn_cats, cn_codes = _cat_codes(f, "cell_name")
    dg_cats, dg_codes = _cat_codes(f, "drugname_drugconc")
    if line not in cn_cats:
        return [], pca_ref
    lc = cn_cats.index(line)
    line_mask = cn_codes == lc
    if CONTROL not in dg_cats:
        raise ValueError(f"control label {CONTROL} not in drug categories")
    ctrl_code = dg_cats.index(CONTROL)

    # per-drug indices within this line, drugs with enough cells
    drug_idx = {}
    for dci, dname in enumerate(dg_cats):
        if dname == CONTROL:
            continue
        if drugs_wanted and dname not in drugs_wanted:
            continue
        ii = np.where(line_mask & (dg_codes == dci))[0]
        if len(ii) >= args.min_cells:
            drug_idx[dname] = ii
    ctrl_ii = np.where(line_mask & (dg_codes == ctrl_code))[0]
    if len(ctrl_ii) < args.min_cells or not drug_idx:
        print(f"[{line}] insufficient (ctrl={len(ctrl_ii)}, drugs={len(drug_idx)}) -- skip", flush=True)
        return [], pca_ref

    # subsample to keep the read + battery cheap
    def sub(ii, n):
        return ii if len(ii) <= n else ii[rng.choice(len(ii), n, replace=False)]
    ctrl_ii = sub(ctrl_ii, args.n_ctrl)
    for d in list(drug_idx):
        drug_idx[d] = sub(drug_idx[d], args.n_cells_pert)

    # gather the union of rows we need and read X_hvg once
    Xh = f["obsm"]["X_hvg"]
    all_idx = np.concatenate([ctrl_ii] + [drug_idx[d] for d in drug_idx])
    uniq = np.unique(all_idx)
    block = _read_rows(Xh, uniq).astype(np.float32)
    pos = {int(g): k for k, g in enumerate(uniq)}
    getX = lambda ii: block[[pos[int(x)] for x in ii]]

    Xctrl = getX(ctrl_ii)
    # legacy PCA latent (only when no --dims sweep is requested)
    pca = pca_ref
    if not args.dims and pca_ref is None:
        pool = [Xctrl] + [getX(drug_idx[d]) for d in drug_idx]
        Xfit = np.vstack(pool)
        if len(Xfit) > 20000:
            Xfit = Xfit[rng.choice(len(Xfit), 20000, replace=False)]
        pca = PCA(n_components=args.n_pcs, random_state=args.seed).fit(Xfit)
    ctrl_mean_g = Xctrl.mean(0)
    # dimension sweep in the RAW (correlated) gene space: top-d genes by variance across this line's
    # real cells. NO PCA -- PCA decorrelates coords, which would erase the very joint structure the
    # high-dimension-blindness thesis is about. dims=[] falls back to PCA-n_pcs (legacy).
    dims = [int(x) for x in args.dims.split(",")] if args.dims else []
    Xr_all = np.vstack([getX(drug_idx[d]) for d in drug_idx])
    gene_var = Xr_all.var(0)
    gene_order = np.argsort(-gene_var)   # most-variable genes first

    rows = []
    for d, ii in drug_idx.items():
        Xr_full = getX(ii); n = len(Xr_full)
        delta_true = Xr_full.mean(0) - ctrl_mean_g
        spaces = []
        if dims:
            for dd in dims:
                gsel = gene_order[:dd]
                spaces.append((f"g{dd}", Xr_full[:, gsel], Xctrl[:, gsel]))
        else:
            Zr = pca.transform(Xr_full); Zc = pca.transform(Xctrl)
            spaces.append((f"pca{args.n_pcs}", Zr, Zc))
        for sp, Zr, Zc in spaces:
            dcur = Zr.shape[1]
            tmean = Zr.mean(0); tvar = Zr.var(0)
            Zshuf = np.empty_like(Zr)                       # coord_shuffle: same marginals, joint destroyed
            for j in range(dcur):
                Zshuf[:, j] = Zr[rng.permutation(n), j]
            preds = {
                "mean_perfect":    np.tile(tmean, (n, 1)),
                "mean_diag_noise": tmean + rng.normal(size=(n, dcur)) * np.sqrt(tvar),
                "coord_shuffle":   Zshuf,
                "identity":        Zc[rng.choice(len(Zc), n, replace=True)],
            }
            for name, Z in preds.items():
                b = M.full_battery(Z.astype(np.float64), Zr.astype(np.float64))
                b.update({"line": line, "pert": d, "baseline": name, "space": sp, "dim": dcur, "n_cells": int(n)})
                rows.append(b)
    print(f"[{line}] scored {len(drug_idx)} drugs x {len(spaces)} space(s)", flush=True)
    return rows, pca


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plate", default=os.path.join(PLATE_DIR, "holdout_plate10.h5"))
    ap.add_argument("--line", default="C32")
    ap.add_argument("--lines", default="", help="comma list or 'all' (overrides --line)")
    ap.add_argument("--n_drugs", type=int, default=8, help="0 = all drugs")
    ap.add_argument("--min_cells", type=int, default=50)
    ap.add_argument("--n_cells_pert", type=int, default=300)
    ap.add_argument("--n_ctrl", type=int, default=2000)
    ap.add_argument("--n_pcs", type=int, default=50)
    ap.add_argument("--dims", default="25,50,100,200,500,1000,2000",
                    help="raw-gene-space dimension sweep (top-d most-variable genes); '' = legacy PCA")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.environ.get("SCD_REPO", ".") + "/experiments/results_m1")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    f = h5py.File(args.plate, "r")
    cn_cats, _ = _cat_codes(f, "cell_name")
    if args.lines == "all":
        lines = cn_cats
    elif args.lines:
        lines = [x for x in args.lines.split(",") if x in cn_cats]
    else:
        lines = [args.line]

    drugs_wanted = None
    if args.n_drugs > 0:
        dg_cats, _ = _cat_codes(f, "drugname_drugconc")
        pool = [d for d in dg_cats if d != CONTROL]
        rng.shuffle(pool)
        drugs_wanted = set(pool[: args.n_drugs])

    all_rows = []
    for ln in lines:
        r, _ = run_line(f, ln, drugs_wanted, args, rng)
        all_rows += r

    keys = ["energy_distance", "energy_floor", "energy_excess", "mmd_rbf", "c2st_auc",
            "cov_bures", "spread_ratio", "mean_l2"]
    names = ["mean_perfect", "mean_diag_noise", "coord_shuffle", "identity"]
    dims_present = sorted({r["dim"] for r in all_rows})
    # energy DETECTION POWER, normalized so it's comparable across dims:
    #   e_ratio = energy_excess / energy_floor  (how many "true-vs-true" units the surrogate is off)
    agg = {}
    for dd in dims_present:
        agg[dd] = {}
        for name in names:
            sub = [r for r in all_rows if r["baseline"] == name and r["dim"] == dd]
            if sub:
                a = {k: float(np.nanmean([r[k] for r in sub])) for k in keys}
                fl = a["energy_floor"] if abs(a["energy_floor"]) > 1e-9 else 1e-9
                a["e_ratio"] = a["energy_excess"] / fl
                agg[dd][name] = a

    allkeys = keys + ["e_ratio"]
    with open(os.path.join(args.out, "per_pert.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["line", "pert", "baseline", "space", "dim", "n_cells"] + keys)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r.get(k) for k in ["line", "pert", "baseline", "space", "dim", "n_cells"] + keys})
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"lines": lines, "n_rows": len(all_rows), "dims": dims_present, "aggregate_by_dim": agg}, fh, indent=2)

    # the money table: for coord_shuffle (same marginals, ONLY joint broken), does energy's power
    # DECAY with dimension while the classifier keeps catching it?
    print("\n==== M1: high-dimension blindness sweep (coord_shuffle vs real; mean over drugs) ====")
    print(f"{'dim':>6s} {'energy_excess':>14s} {'e_ratio(/floor)':>16s} {'mmd_rbf':>10s} {'c2st_auc':>10s}")
    print("-" * 60)
    for dd in dims_present:
        if "coord_shuffle" in agg[dd]:
            a = agg[dd]["coord_shuffle"]
            print(f"{dd:6d} {a['energy_excess']:14.4f} {a['e_ratio']:16.3f} {a['mmd_rbf']:10.4f} {a['c2st_auc']:10.3f}")
    print("\n(also mean_diag_noise c2st_auc by dim:",
          {dd: round(agg[dd].get('mean_diag_noise', {}).get('c2st_auc', float('nan')), 3) for dd in dims_present}, ")")
    # verdict at the highest dim
    hi = max(dims_present)
    if "coord_shuffle" in agg.get(hi, {}):
        cs = agg[hi]["coord_shuffle"]
        blind = abs(cs["e_ratio"]) < 0.5           # energy within half a floor-unit => can't tell it apart
        caught = cs["c2st_auc"] > 0.8
        print(f"\n[M1 VERDICT @ d={hi}] energy e_ratio={cs['e_ratio']:.3f} (blind if <0.5) | "
              f"c2st_auc={cs['c2st_auc']:.3f} (caught if >0.8)")
        print(f"  => {'GO: energy blind + classifier catches => learned-critic (T1) motivated on drug' if (blind and caught) else 'NO-GO / INSPECT: not the clean high-D blindness pattern'}")
    print(f"[done] wrote {args.out}/summary.json")


if __name__ == "__main__":
    main()
