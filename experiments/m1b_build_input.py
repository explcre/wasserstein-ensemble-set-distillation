"""M1b step 1: extract one held-out line's DMSO CONTROL cells from a Tahoe plate into an
infer-ready .h5ad for `state tx infer` (which clones controls and applies every perturbation).

Writes X (full-gene sparse, required by anndata IO), obsm['X_hvg'] (STATE's embed-key), and obs
columns drugname_drugconc (all = control) + cell_name (= the line). Reuses the plate-reading
helpers from m1_drug_blindness. See reference_state_infer_recipe (memory) for the infer command.

Usage: <tx1-python> m1b_build_input.py --line C32 --n_ctrl 300 --out <input.h5ad>
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import h5py
from scipy import sparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m1_drug_blindness import _cat_codes, CONTROL, PLATE_DIR  # noqa: E402


def _read_csr_rows(f, idx):
    """Read rows `idx` from an AnnData CSR X stored as X/{data,indices,indptr}. Returns csr_matrix."""
    idx = np.sort(np.asarray(idx))
    Xg = f["X"]; data = Xg["data"]; indices = Xg["indices"]; indptr = Xg["indptr"][:]
    n_var = int(f["var/gene_name/codes"].shape[0]) if "var/gene_name" in f and isinstance(f["var/gene_name"], h5py.Group) else None
    if n_var is None:  # fall back to max index + 1
        n_var = int(indices[-100:].max()) + 1 if len(indices) else 0
    rows = []
    for i in idx:
        s, e = indptr[i], indptr[i + 1]
        rows.append(sparse.csr_matrix((data[s:e], indices[s:e], [0, e - s]), shape=(1, n_var)))
    return sparse.vstack(rows).tocsr(), n_var


def main():
    ap = argparse.ArgumentParser()
    # =========================================================================================================
    # 6dx -- THE SPACE BUG. This defaulted to `holdout_plate10.h5`, which is **LINEAR (raw counts, max 58.9)**.
    # STATE was trained on **log1p** (Arc's c26.h5ad: max 4.81), and cell-load's `is_log1p` default is True.
    # So `state tx infer` was CONDITIONED ON OUT-OF-DISTRIBUTION CONTROL CELLS, and every prediction in
    # C32_simulated.h5ad -- **the file every distilled student learns from** -- is a degraded prediction from a
    # corrupted input. Its tail is inflated 3x (max 14.0 vs Arc's 4.81).
    #
    # This is why the SAME checkpoint reads pearson_delta 0.64 under ARC'S OWN eval and ~0.29 in our pipeline.
    # We were crippling the teacher at its input and then concluding the teacher was weak.
    # =========================================================================================================
    ap.add_argument("--plate", default=os.path.join(PLATE_DIR, "..", "tahoe_holdout_h5ad", "c26.h5ad"),
                    help="ARC's own file, in ARC's (log1p) space. NEVER holdout_plate10.h5 -- that is LINEAR (6dx).")
    ap.add_argument("--plate_filter", default="plate10",
                    help="restrict to one plate: kills the drug~plate batch shortcut (6dt) and keeps the "
                         "identical 150,646 cells we have always used.")
    ap.add_argument("--line", default="C32")
    ap.add_argument("--n_ctrl", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    import anndata as ad
    import pandas as pd
    f = h5py.File(args.plate, "r")
    cn_cats, cn_codes = _cat_codes(f, "cell_name")
    dg_cats, dg_codes = _cat_codes(f, "drugname_drugconc")
    lc = cn_cats.index(args.line); ctrl_code = dg_cats.index(CONTROL)
    sel = (cn_codes == lc) & (dg_codes == ctrl_code)
    if args.plate_filter and "plate" in f["obs"]:
        pl_cats, pl_codes = _cat_codes(f, "plate")
        if args.plate_filter not in pl_cats:
            raise SystemExit(f"--plate_filter {args.plate_filter!r} not in {pl_cats}")
        sel = sel & (pl_codes == pl_cats.index(args.plate_filter))
        print(f"[plate] restricted to {args.plate_filter!r} (6dt: 86% of drugs sit on one plate)", flush=True)
    ii = np.where(sel)[0]
    if len(ii) > args.n_ctrl:
        ii = np.sort(rng.choice(ii, args.n_ctrl, replace=False))
    print(f"[{args.line}] {len(ii)} DMSO control cells", flush=True)

    Xhvg = f["obsm"]["X_hvg"][np.sort(ii), :].astype(np.float32)
    X, n_var = _read_csr_rows(f, ii)
    genes = [g.decode() if isinstance(g, bytes) else str(g) for g in f["var/gene_name/categories"][:]] \
        if isinstance(f["var/gene_name"], h5py.Group) else [str(i) for i in range(n_var)]
    if isinstance(f["var/gene_name"], h5py.Group):
        codes = f["var/gene_name/codes"][:]
        var_names = [genes[c] for c in codes]
    else:
        var_names = genes[:n_var]

    obs = pd.DataFrame({
        "drugname_drugconc": pd.Categorical([CONTROL] * len(ii)),
        "cell_name": pd.Categorical([args.line] * len(ii)),
    })
    A = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=var_names[:X.shape[1]]))
    A.obsm["X_hvg"] = Xhvg
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    # ---- THE GUARD THAT WOULD HAVE CAUGHT 6dx ON DAY ONE ----------------------------------------------------
    # cell-eval itself rejects anything above 15.0 as "not log1p". STATE is trained on log1p. If the control
    # cells we hand the teacher are in a different space than the one it predicts in, its inputs are
    # out-of-distribution and every downstream cell is garbage -- silently, with no error, for weeks.
    mx = float(A.obsm["X_hvg"].max())
    if mx > 15.0:
        raise SystemExit(
            f"FATAL (6dx): control cells are NOT log1p -- max={mx:.2f} (cell-eval's own bound is 15.0).\n"
            f"       Source: {args.plate!r}. STATE predicts in log1p; conditioning it on raw counts feeds it\n"
            f"       OUT-OF-DISTRIBUTION inputs and corrupts every predicted cell we distil from.\n"
            f"       Use ARC's own file (arc_data/tahoe_holdout_h5ad/c26.h5ad), not holdout_plate10.h5."
        )
    print(f"[space] control cells are log1p (max={mx:.2f} <= 15.0) -- same space STATE predicts in.", flush=True)

    A.write_h5ad(args.out)
    print(f"[done] wrote {args.out}  shape={A.shape} obsm['X_hvg']={A.obsm['X_hvg'].shape}", flush=True)


if __name__ == "__main__":
    main()
