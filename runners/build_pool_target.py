#!/usr/bin/env python
"""§cell-ensdistill  BUILD THE ENSEMBLE-DISTILLATION TARGET on the CELL side.

WHAT THIS IS. `experiments/m7_fewshot_distill.py --teacher_sim <h5ad>` reads its distillation target from ONE
file: a cloud of predicted cells per perturbation, in the STATE teacher's `state tx infer` output format. The
`distilled_plus_wkdf` arm distils from whatever that file contains. So the ENSEMBLE-DISTILLATION experiment
("train a fresh student on K members' POOLED prediction instead of the teacher's") needs NO change to the
training loop at all -- it needs a DIFFERENT FILE, in exactly that format, whose cells are the pooled members'
predictions. This script writes that file.

WHY NOT `--ensemble_from`. m7 already has a prediction-pooling path, but it lives in the EMISSION block and it
emits `eval_perts` ONLY (m7:4833) -- the 70 held-out perts that get scored. A distillation TARGET must cover
every perturbation the trainer supervises on, which is `sup_perts = train_perts | eval_perts` = ALL 417 (m7:3747,
transductive default). So this script reuses m7's model construction (`make_student`) and its emission call
(`G(ctrl, didx[p])`) verbatim, but sweeps the FULL supervising set.

THE INDEX MAP IS THE THING THAT CAN SILENTLY GO WRONG. The student conditions on a drug via `didx[p]`, an index
into `all_perts = sorted(eval_perts | train_perts)`. If this script's reconstruction of the split drifted from
m7's by even one perturbation, every member would be evaluated at the WRONG drug and the file would still train
fine -- the exact silent failure to avoid. Three independent guards:
  (1) the split is rebuilt with m7's OWN helpers (`load_fewshot_split`, `partition_perts`, `_cat_codes`),
  (2) the resulting counts are asserted against the members' own `summary.json` (n_eval_perts / n_drugs), and
  (3) `n_drugs` is asserted against the CHECKPOINT's `core.pert_encoder.0.weight` second dimension -- the
      members' own record of how many drug slots they were trained with. A mismatch raises.

CONDITIONING INPUT. Every member is run on the SAME control block the STATE teacher itself was conditioned on:
`C32_ctrl.h5ad` (300 plate10 C32 DMSO controls, log1p X_hvg), the input `regen_teacher_sim.sh` handed
`state tx infer`. That makes this file a drop-in analogue of the teacher's: same conditioning cells, same 300
predictions per member per pert, and -- like the teacher's file -- SEED-INDEPENDENT, so all three training seeds
read an identical target. Note the student is a SET model (StateSetStudent attends over the control cells), so
every member must see the WHOLE 300-cell block; any subsampling happens AFTER the forward pass.

POOLING. `--n_per_pert 0` writes the full K x 300 MIXTURE (the operator `--ensemble_from` validated: vstack the
members' predicted cells). `--n_per_pert 300` writes a MEMBER-STRATIFIED subsample (300/K cells from each
member's 300, disjoint) so the cloud has exactly the teacher's 300 cells/pert -- the cell-count-matched control,
which matters because `--val_frac 0.15` carves the validation set out of the cloud ITSELF (m7:1655), so a 5x
larger cloud would also hand the arm a 5x larger val set and confound "better target" with "better selection".

X IS A DELIBERATE PLACEHOLDER. The teacher's file carries an unused 62498-gene sparse `X` alongside the
2000-gene `obsm/X_hvg` that m7 actually reads (m7:3744, `S.obsm["X_hvg"] if "X_hvg" in S.obsm else S.X`), and
that file's `var_names` are the stringified integers "0".."62497", i.e. they carry no gene identity and there is
no recoverable HVG->transcriptome map. So `X` is written as an all-zero CSR of the identical shape/dtype to keep
the schema byte-comparable, and `uns` records that it is a placeholder. Nothing reads it.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from collections import Counter

import numpy as np
import h5py
import torch

REPO = os.environ.get("SCD_REPO", ".")
M7 = os.path.join(REPO, "experiments", "m7_fewshot_distill.py")


def load_m7():
    """Import m7 as a module (it guards its own `main()` and fixes up sys.path on import)."""
    spec = importlib.util.spec_from_file_location("m7_fewshot_distill", M7)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["m7_fewshot_distill"] = mod
    spec.loader.exec_module(mod)
    return mod


def rebuild_split(m7, truth, line, plate_filter, split_toml, train_plates, min_cells):
    """Rebuild m7's split EXACTLY as main() does (m7:3568-3625), returning the pieces the emission needs.

    Copied structurally from main() and using m7's own helpers, so it cannot drift on the parsing rules; the
    caller asserts the resulting counts against the members' summary.json and checkpoint shapes."""
    test_names, val_names = m7.load_fewshot_split(split_toml, line)
    f = h5py.File(truth, "r")
    cn_cats, cn_codes = m7._cat_codes(f, "cell_name")
    dg_cats, dg_codes = m7._cat_codes(f, "drugname_drugconc")
    pl_cats, pl_codes = m7._cat_codes(f, "plate")
    line_mask = cn_codes == cn_cats.index(line)
    eval_plate = pl_cats.index(plate_filter)
    eval_mask = line_mask & (pl_codes == eval_plate)

    present = {dg_cats[c] for c in np.unique(dg_codes[line_mask])}
    split = m7.partition_perts(present, test_names, val_names)

    def perts_with_cells(mask, names, n_min):
        cnt = Counter(dg_codes[mask].tolist())
        out = {}
        for c, n in cnt.items():
            nm = dg_cats[c]
            if nm in names and n >= n_min:
                out[nm] = np.where(mask & (dg_codes == c))[0]
        return out

    eval_perts = sorted(perts_with_cells(eval_mask, split["TEST"], min_cells))
    train_mask = line_mask if train_plates == "all" else eval_mask
    train_perts = sorted(perts_with_cells(train_mask, split["TRAIN"], min_cells))
    # THE invariant, re-run here with m7's own guard: no TEST/VAL pert may enter the training set.
    m7.assert_no_test_leak(train_perts, split, "the REAL-cell training set (pool-target builder)")
    f.close()

    all_perts = sorted(set(eval_perts) | set(train_perts))
    return {"split": split, "eval_perts": eval_perts, "train_perts": train_perts,
            "all_perts": all_perts, "didx": {p: i for i, p in enumerate(all_perts)},
            "test_names": test_names, "val_names": val_names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", required=True, help="comma-separated member run dirs")
    ap.add_argument("--arm", default="distilled_plus_wkdf")
    ap.add_argument("--out", required=True, help="output h5ad (teacher_sim format)")
    ap.add_argument("--ctrl", default=os.environ.get("SCD_DATA", "data") + "/scdistill_m1b_v2/C32_ctrl.h5ad",
                    help="the control block, i.e. the SAME input the STATE teacher was conditioned on")
    ap.add_argument("--ref", default=os.environ.get("SCD_DATA", "data") + "/scdistill_fewshot/C32_simulated_fewshot.h5ad",
                    help="the teacher's file -- the schema this output must match")
    ap.add_argument("--truth", default=os.environ.get("SCD_DATA", "data") + "/arc_data/tahoe_holdout_h5ad/c26.h5ad")
    ap.add_argument("--split_toml",
                    default=os.environ.get("SCD_DATA", "data") + "/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml")
    ap.add_argument("--line", default="C32")
    ap.add_argument("--plate_filter", default="plate10")
    ap.add_argument("--train_plates", default="all")
    ap.add_argument("--min_cells", type=int, default=100)
    ap.add_argument("--student_arch", default="state_xs")
    ap.add_argument("--dim", type=int, default=2000)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--n_per_pert", type=int, default=0,
                    help="0 = the full K x n_ctrl mixture; N = member-stratified subsample to N cells/pert")
    ap.add_argument("--subsample_seed", type=int, default=20260729)
    args = ap.parse_args()

    if os.path.exists(args.out):
        raise SystemExit(f"FATAL: {args.out} exists (no-clobber)")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m7 = load_m7()
    members = [d.strip() for d in args.members.split(",") if d.strip()]
    K = len(members)
    print(f"[pool] K={K} members, arm={args.arm}, device={dev}", flush=True)

    # ---- 1. the split / index map, rebuilt with m7's own helpers -------------------------------------------
    S = rebuild_split(m7, args.truth, args.line, args.plate_filter, args.split_toml,
                      args.train_plates, args.min_cells)
    eval_perts, train_perts, all_perts, didx = (S["eval_perts"], S["train_perts"], S["all_perts"], S["didx"])
    n_drugs = len(all_perts)
    # `sup_perts` is EXACTLY what m7:3747 supervises on in the transductive default.
    sup_perts = sorted(set(train_perts) | set(eval_perts))
    print(f"[split] EVAL {len(eval_perts)} | REAL-TRAIN {len(train_perts)} | n_drugs {n_drugs} "
          f"| supervising set {len(sup_perts)}", flush=True)

    # ---- 2. GUARD: the index map must match what the members were TRAINED with ------------------------------
    for d in members:
        sj = os.path.join(d, "summary.json")
        if os.path.exists(sj):
            js = json.load(open(sj))
            for key, got in (("n_drugs", n_drugs), ("n_eval_perts", len(eval_perts))):
                if key in js and int(js[key]) != int(got):
                    raise SystemExit(f"FATAL INDEX-MAP DRIFT: {d}/summary.json {key}={js[key]} but this builder "
                                     f"reconstructed {got}. Every member would be conditioned on the WRONG drug.")
    print(f"[guard] index map agrees with every member's summary.json "
          f"(n_drugs={n_drugs}, n_eval_perts={len(eval_perts)})", flush=True)

    # ---- 3. the control block: the SAME cells the STATE teacher was conditioned on --------------------------
    with h5py.File(args.ctrl, "r") as cf:
        ctrl = np.asarray(cf["obsm/X_hvg"][:], dtype=np.float32)
    m7.assert_log1p(ctrl, "the CONTROL block handed to the members")
    n_ctrl = len(ctrl)
    if ctrl.shape[1] != args.dim:
        raise SystemExit(f"FATAL: control block is {ctrl.shape[1]}-dim but --dim {args.dim}")
    cte = torch.tensor(ctrl, device=dev)
    print(f"[ctrl] {args.ctrl}: {n_ctrl} cells x {ctrl.shape[1]} genes (log1p, max {ctrl.max():.2f})", flush=True)

    # ---- 4. run every member over EVERY supervising pert ---------------------------------------------------
    G = m7.make_student(args.student_arch, n_drugs, args.dim, args.hidden).to(dev)
    n_per_member = n_ctrl
    mats = []                                            # mats[k][p] = (n_ctrl, dim) member-k prediction
    for k, d in enumerate(members):
        cp = os.path.join(d, f"resume_{args.arm}.pt")
        if not os.path.exists(cp):
            raise SystemExit(f"FATAL: no {cp}")
        st = torch.load(cp, map_location="cpu", weights_only=False)
        bs_ = (st.get("best") or {}).get("state")
        if bs_ is None:
            raise SystemExit(f"FATAL: {cp} has no best-val state")
        # GUARD (3): the checkpoint's own drug-embedding width is the members' record of the index map.
        pe = bs_.get("core.pert_encoder.0.weight")
        if pe is not None and int(pe.shape[1]) != n_drugs:
            raise SystemExit(f"FATAL INDEX-MAP DRIFT: {cp} was trained with {int(pe.shape[1])} drug slots but "
                             f"this builder reconstructed {n_drugs}.")
        G.load_state_dict({kk: vv.to(dev) for kk, vv in bs_.items()})
        G.eval()
        with torch.no_grad():
            mats.append({p: G(cte, didx[p]).cpu().numpy().astype(np.float32) for p in sup_perts})
        print(f"[member {k}] {d} (best-val step {st['best']['step']}) -> "
              f"{len(sup_perts)} clouds x {n_per_member} cells", flush=True)
        del st, bs_

    # ---- 5. pool -------------------------------------------------------------------------------------------
    sub = None
    if args.n_per_pert and args.n_per_pert != K * n_per_member:
        if args.n_per_pert % K:
            raise SystemExit(f"--n_per_pert {args.n_per_pert} is not divisible by K={K}; a member-stratified "
                             f"subsample must take an equal count from each member.")
        per = args.n_per_pert // K
        srng = np.random.default_rng(args.subsample_seed)
        # ONE fixed stratification, shared by every pert: member k contributes its rows `sub[k]`. Disjoint across
        # members by construction (they are different members), balanced (per cells each), and drawn once so the
        # pooled cloud is a deterministic function of the members.
        sub = [np.sort(srng.choice(n_per_member, per, replace=False)) for _ in range(K)]
        print(f"[pool] MEMBER-STRATIFIED subsample: {per} of {n_per_member} cells per member "
              f"-> {args.n_per_pert} cells/pert (cell-count-matched to the teacher)", flush=True)
    else:
        print(f"[pool] FULL MIXTURE: {K} x {n_per_member} = {K * n_per_member} cells/pert", flush=True)

    def pooled(p):
        if sub is None:
            return np.vstack([mats[k][p] for k in range(K)])
        return np.vstack([mats[k][p][sub[k]] for k in range(K)])

    n_cells_pp = len(pooled(sup_perts[0]))
    X_hvg = np.empty((len(sup_perts) * n_cells_pp, args.dim), dtype=np.float32)
    codes = np.empty(len(sup_perts) * n_cells_pp, dtype=np.int64)
    for i, p in enumerate(sup_perts):
        X_hvg[i * n_cells_pp:(i + 1) * n_cells_pp] = pooled(p)
        codes[i * n_cells_pp:(i + 1) * n_cells_pp] = i
    del mats
    m7.assert_log1p(X_hvg, "the POOLED ENSEMBLE's predicted cells")
    print(f"[pool] X_hvg {X_hvg.shape} float32 | min {X_hvg.min():.3f} max {X_hvg.max():.3f} "
          f"| sparsity {(X_hvg == 0).mean():.4f}", flush=True)

    # ---- 6. write, in the teacher's schema ------------------------------------------------------------------
    import anndata as ad
    import pandas as pd
    import scipy.sparse as sps
    with h5py.File(args.ref, "r") as rf:
        var_index = np.array([x.decode() if isinstance(x, bytes) else x
                              for x in rf["var/_index"][:]], dtype=object)
        ref_index_name = rf["var"].attrs.get("_index", "_index")
    n_obs, n_var = len(X_hvg), len(var_index)
    obs = pd.DataFrame(
        {"drugname_drugconc": pd.Categorical.from_codes(codes, categories=list(sup_perts)),
         "cell_name": pd.Categorical([args.line] * n_obs, categories=[args.line])},
        index=[str(i) for i in range(n_obs)])
    var = pd.DataFrame(index=pd.Index(var_index, name=(ref_index_name if ref_index_name != "_index" else None)))
    A = ad.AnnData(X=sps.csr_matrix((n_obs, n_var), dtype=np.float32), obs=obs, var=var,
                   obsm={"X_hvg": X_hvg})
    A.uns["scdistill_pool_target"] = json.dumps({
        "what": "ENSEMBLE-DISTILLATION target: the POOLED prediction of K member students, in the STATE "
                "teacher_sim format so m7 --teacher_sim reads it with no code change.",
        "K": K, "members": members, "arm": args.arm, "control_block": args.ctrl,
        "n_cells_per_pert": int(n_cells_pp), "n_perts": len(sup_perts),
        "n_per_member_before_pool": int(n_per_member),
        "stratified_subsample": None if sub is None else int(args.n_per_pert // K),
        "subsample_seed": args.subsample_seed if sub is not None else None,
        "X_placeholder": "X is an all-zero CSR of the reference file's shape/dtype. m7 reads obsm/X_hvg only "
                         "(m7:3744); the reference's var_names are stringified integers carrying no gene "
                         "identity, so there is no recoverable 2000-HVG -> 62498-transcriptome map to fill.",
        "n_drugs_index_map": n_drugs, "n_eval_perts": len(eval_perts), "n_train_perts": len(train_perts)})
    A.write_h5ad(args.out)
    print(f"[write] {args.out}  ({os.path.getsize(args.out) / 1e9:.2f} GB)", flush=True)

    # `"fewshot": true` ARMS m7's 6ea guard (m7:3501-3509) for this file exactly as it is armed for the
    # teacher's. The members were distilled from the FEWSHOT teacher, so a student distilled from their pooled
    # prediction inherits the same constraint: it may only be scored on Arc's 735-pert TEST list. Without this
    # key the guard would be silent here (the filename has no "fewshot" in it) while firing for the control --
    # an asymmetry between the two arms' safety rails, which is exactly what a matched comparison must not have.
    json.dump({"fewshot": True, "line": args.line, "split_toml": args.split_toml,
               "K": K, "members": members, "arm": args.arm, "control_block": args.ctrl,
               "n_perts": len(sup_perts), "n_cells_per_pert": int(n_cells_pp),
               "n_drugs_index_map": n_drugs, "n_eval_perts": len(eval_perts),
               "n_train_perts": len(train_perts), "out": os.path.abspath(args.out)},
              open(args.out + ".provenance.json", "w"), indent=2)
    print("BUILD_POOL_TARGET_DONE", flush=True)


if __name__ == "__main__":
    main()
