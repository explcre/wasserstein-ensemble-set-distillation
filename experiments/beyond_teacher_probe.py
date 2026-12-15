#!/usr/bin/env python
"""BEYOND-TEACHER feasibility probe (CPU-only, leak-free): is the STATE fewshot teacher's
per-pert MEAN-delta error correctable by a map FIT ON TRAIN PERTS ONLY and applied to the
held-out EVAL perts -- i.e. can a leak-free correction beat the teacher's 0.8488 pearson_delta?

WHY THIS IS THE DECISIVE TEST (design/beyond_teacher.md, branch A).
  The eval is the 70 plate10 TEST perts (transductive KD). `pearson_delta` is a MEAN statistic
  (corr across genes of mean-delta_pred vs mean-delta_real). To BEAT the teacher on an eval pert
  the student needs better-than-teacher information about THAT pert. The leakage firewall forbids
  real cells of eval perts. So the ONLY leak-free route is a correction of the teacher's error that
  is SYSTEMATIC across perts (learnable from train perts, applicable to eval). This probe measures
  exactly that: fit teacher_delta -> real_delta on TRAIN perts, apply to EVAL, score pearson_delta.
    corrected_eval > 0.8488  => a leak-free global corrector beats the teacher => branch A is REAL
    corrected_eval ~ 0.8488  => the teacher error is idiosyncratic per-pert => teacher-bounded, drop A

REUSE (no reimplementation): PROBE.load_eval_clouds (the m7-faithful eval clouds + teacher clouds),
  m7.pearson_delta_1 / pearson_delta_over_perts (Arc's delta, verbatim), partition_perts / the split
  parser (the firewall). Everything runs in delta space so only per-pert MEANS are needed.

CPU-only, run inline:  $SCD_PYTHON beyond_teacher_probe.py
"""
from __future__ import annotations
import os, sys, time
from collections import Counter
import numpy as np
import h5py

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import teacher_dispersion_probe as PROBE          # noqa: E402  faithful eval-cloud loader
from m1_drug_blindness import _cat_codes, _read_rows, CONTROL  # noqa: E402
from m7_fewshot_distill import (load_fewshot_split, partition_perts,  # noqa: E402
                                pearson_delta_1, pearson_delta_over_perts)

TRUTH = PROBE.TRUTH; TOML = PROBE.TOML; SIM = PROBE.SIM
LINE = PROBE.LINE; PLATE = PROBE.PLATE_FILTER; DIM = PROBE.DIM
N_CELLS = 300          # train-pert real cloud (matches m7 REAL_TRAIN / meancorr)
RIDGE = 1e-2           # per-gene affine ridge (train perts are the only samples; regularise)
RNG = np.random.default_rng(0)


def per_plate_ctrl_means():
    """Mean X_hvg of C32 DMSO control cells, per plate. Returns {plate_name: (2000,)}, plus the
    plate10 (eval) control mean used as the scoring reference (m7's ctrl_te)."""
    f = h5py.File(TRUTH, "r")
    cn_cats, cn_codes = _cat_codes(f, "cell_name")
    dg_cats, dg_codes = _cat_codes(f, "drugname_drugconc")
    pl_cats, pl_codes = _cat_codes(f, "plate")
    lm = cn_codes == cn_cats.index(LINE)
    cc = dg_cats.index(CONTROL)
    xh = f["obsm"]["X_hvg"]; assert xh.shape[1] == DIM
    out = {}
    for pl in pl_cats:
        ii = np.where(lm & (pl_codes == pl_cats.index(pl)) & (dg_codes == cc))[0]
        if ii.size:
            out[pl] = _read_rows(xh, ii).astype(np.float64).mean(0)
    f.close()
    return out, out[PLATE]


def real_train_means(eval_perts):
    """{pert: (mean(2000,), plate_name)} for every C32 pert EXCEPT the eval perts, from its
    dominant-plate first-N_CELLS real cells -- byte-identical selection to m7 REAL_TRAIN."""
    f = h5py.File(TRUTH, "r")
    cn_cats, cn_codes = _cat_codes(f, "cell_name")
    dg_cats, dg_codes = _cat_codes(f, "drugname_drugconc")
    pl_cats, pl_codes = _cat_codes(f, "plate")
    lm = cn_codes == cn_cats.index(LINE)
    present = {dg_cats[c] for c in np.unique(dg_codes[lm])}
    targets = sorted(present - set(eval_perts) - {CONTROL})
    xh = f["obsm"]["X_hvg"]
    rows, plate_of = {}, {}
    for p in targets:
        c = dg_cats.index(p)
        ii = np.where(lm & (dg_codes == c))[0]
        if ii.size == 0:
            continue
        pl = Counter(pl_codes[ii].tolist()).most_common(1)[0][0]
        ii = ii[pl_codes[ii] == pl][:N_CELLS]
        if ii.size:
            rows[p] = ii; plate_of[p] = pl_cats[pl]
    allrows = np.unique(np.concatenate(list(rows.values())))
    block = _read_rows(xh, allrows).astype(np.float64)
    f.close()
    pos = {int(g): k for k, g in enumerate(allrows)}
    return {p: (block[[pos[int(x)] for x in ii]].mean(0), plate_of[p]) for p, ii in rows.items()}


def teacher_means_all():
    """{pert: mean teacher X_hvg (2000,)} over ALL perts the fewshot SIM covers (train + eval).
    Streamed per-pert from the h5ad obs labels; the teacher is always plate10-conditioned."""
    import anndata as ad
    S = ad.read_h5ad(SIM)
    X = np.asarray(S.obsm["X_hvg"], dtype=np.float64)
    sp = S.obs["drugname_drugconc"].astype(str).values
    out = {}
    for p in np.unique(sp):
        m = sp == p
        if int(m.sum()) >= PROBE.MIN_SIM_CELLS:
            out[p] = X[m].mean(0)
    del X, S
    return out


def fit_apply_pergene(td_tr, rd_tr, td_ev, ridge=RIDGE, gain_only=False):
    """Per-gene affine corrector real_i ~ a_i*teacher_i (+ b_i), fit by ridge LS across TRAIN perts,
    applied to EVAL teacher deltas. td_*: (n_pert, 2000) teacher deltas; rd_tr: real train deltas.
    Returns corrected eval deltas (n_ev, 2000)."""
    Xt = td_tr; nG = Xt.shape[1]
    a = np.ones(nG); b = np.zeros(nG)
    for i in range(nG):
        x = Xt[:, i]; y = rd_tr[:, i]
        if gain_only:
            denom = (x @ x) + ridge
            a[i] = (x @ y) / denom if denom > 0 else 1.0
        else:
            # ridge on slope only (keep intercept unpenalised); 2x2 normal equations
            sxx = x @ x; sx = x.sum(); sy = y.sum(); sxy = x @ y; n = len(x)
            A = np.array([[sxx + ridge, sx], [sx, n]]); rhs = np.array([sxy, sy])
            try:
                a[i], b[i] = np.linalg.solve(A, rhs)
            except np.linalg.LinAlgError:
                a[i], b[i] = 1.0, 0.0
    return td_ev * a + b


def score(delta_by_pert, real_delta_by_pert):
    """pearson_delta over perts, in delta space: mean_p corr(pred_delta[p], real_delta[p])."""
    ps = [float(np.corrcoef(delta_by_pert[p], real_delta_by_pert[p])[0, 1])
          for p in delta_by_pert if p in real_delta_by_pert]
    return float(np.mean(ps)), len(ps)


def main():
    t0 = time.time()
    print("[load] eval clouds (m7-faithful) ...", flush=True)
    eval_perts, REAL_EVAL, SIM_EVAL = PROBE.load_eval_clouds()
    ctrl_by_plate, ctrl10 = per_plate_ctrl_means()
    scored_ev = [p for p in eval_perts if p in SIM_EVAL]

    # ---- eval deltas relative to plate10 control (exactly m7's scoring reference) ----
    rd_ev = {p: REAL_EVAL[p].astype(np.float64).mean(0) - ctrl10 for p in scored_ev}
    td_ev = {p: SIM_EVAL[p].astype(np.float64).mean(0) - ctrl10 for p in scored_ev}

    # ---- GATE: reproduce the 0.8488 teacher ceiling from mean-deltas + firewall check ----
    base, n = score(td_ev, rd_ev)
    print(f"\n[GATE] teacher eval pearson_delta (mean-delta form) = {base:.4f} over {n} eval perts "
          f"(m7 ceiling 0.8488)", flush=True)

    # ---- train pairs (the ONLY cells the reward/corrector may see) ----
    print("[load] real train means ...", flush=True)
    rtm = real_train_means(eval_perts)
    print("[load] teacher means (all perts, streaming the sim) ...", flush=True)
    tm = teacher_means_all()

    # firewall: train perts fed to the corrector must be DISJOINT from eval perts
    test_names, val_names = load_fewshot_split(TOML, LINE)
    f = h5py.File(TRUTH, "r"); cn_cats, cn = _cat_codes(f, "cell_name"); dgc, dgcodes = _cat_codes(f, "drugname_drugconc")
    present = {dgc[c] for c in np.unique(dgcodes[cn == cn_cats.index(LINE)])}; f.close()
    split = partition_perts(present, test_names, val_names)
    train_ok = [p for p in rtm if p in tm and p in set(split["TRAIN"])]
    leak = set(train_ok) & (set(split["TEST"]) | set(split["VAL"]) | set(eval_perts))
    print(f"[firewall] {len(train_ok)} train perts feed the corrector | leak into eval/test/val = {len(leak)}", flush=True)
    assert not leak, f"LEAK: {sorted(leak)[:3]}"

    # ---- build train delta matrices: teacher delta uses plate10 ctrl; real uses own-plate ctrl ----
    rd_tr = np.array([rtm[p][0] - ctrl_by_plate[rtm[p][1]] for p in train_ok])
    td_tr = np.array([tm[p] - ctrl10 for p in train_ok])
    print(f"[data] train matrix {td_tr.shape} | eval perts scored {len(scored_ev)}", flush=True)

    ev_names = list(td_ev.keys())
    TD_EV = np.array([td_ev[p] for p in ev_names])

    def eval_corr(corrected_mat):
        d = {p: corrected_mat[i] for i, p in enumerate(ev_names)}
        return score(d, rd_ev)[0]

    print("\n" + "=" * 78)
    print("LEAK-FREE CORRECTORS (fit on TRAIN perts, scored on EVAL perts):")
    print("=" * 78)
    print(f"  C0 identity (= teacher)            eval pearson_delta = {base:.4f}")

    # C1 global scalar gain (correlation-invariant -> must equal C0; sanity)
    g = float((td_tr.ravel() @ rd_tr.ravel()) / (td_tr.ravel() @ td_tr.ravel()))
    print(f"  C1 global scalar gain g={g:.3f}      eval pearson_delta = {eval_corr(TD_EV * g):.4f}  (corr-invariant sanity)")

    # C2 per-gene gain-only
    c2 = fit_apply_pergene(td_tr, rd_tr, TD_EV, gain_only=True)
    print(f"  C2 per-gene GAIN (ridge={RIDGE})      eval pearson_delta = {eval_corr(c2):.4f}")

    # C3 per-gene affine (gain+intercept)
    c3 = fit_apply_pergene(td_tr, rd_tr, TD_EV, gain_only=False)
    print(f"  C3 per-gene AFFINE (ridge={RIDGE})    eval pearson_delta = {eval_corr(c3):.4f}")

    # C4 additive systematic-error correction: eval_pred = teacher_delta + mean_train(real-teacher)
    sys_err = (rd_tr - td_tr).mean(0)
    print(f"  C4 + mean train (real-teacher)      eval pearson_delta = {eval_corr(TD_EV + sys_err):.4f}  ||sys_err||={np.linalg.norm(sys_err):.3f}")

    # ---- NULL-REWARD control: scramble the train pairing, refit C3 ----
    perm = RNG.permutation(len(train_ok))
    c3n = fit_apply_pergene(td_tr, rd_tr[perm], TD_EV, gain_only=False)
    print(f"  NULL-reward (scrambled pairing) C3  eval pearson_delta = {eval_corr(c3n):.4f}  (must NOT beat C0)")

    # ---- in-domain upper bound: leave-one-out on TRAIN (how correctable IS the error, at all) ----
    loo = []
    for j in range(len(train_ok)):
        keep = [k for k in range(len(train_ok)) if k != j]
        cj = fit_apply_pergene(td_tr[keep], rd_tr[keep], td_tr[j:j+1], gain_only=False)
        loo.append(float(np.corrcoef(cj[0], rd_tr[j])[0, 1]))
    base_tr = np.mean([float(np.corrcoef(td_tr[j], rd_tr[j])[0, 1]) for j in range(len(train_ok))])
    print("\n[in-domain] TRAIN leave-one-out (upper bound on systematic correctability):")
    print(f"  teacher on train perts   pearson_delta = {base_tr:.4f}")
    print(f"  C3 LOO-corrected train   pearson_delta = {np.mean(loo):.4f}  (delta {np.mean(loo)-base_tr:+.4f})")

    # ---- decompose teacher eval error: systematic (train-predicted) vs idiosyncratic ----
    err_ev = np.array([rd_ev[p] - td_ev[p] for p in ev_names])
    proj = err_ev @ sys_err / (sys_err @ sys_err + 1e-12)      # each eval pert's error onto the train systematic dir
    frac_sys = float((np.linalg.norm(proj[:, None] * sys_err, axis=1) ** 2).sum() / (np.linalg.norm(err_ev, axis=1) ** 2).sum())
    print(f"\n[decomp] fraction of eval teacher-error energy along the TRAIN systematic direction = {frac_sys:.3%}")
    print(f"         (small => error is idiosyncratic per-pert => leak-free correction cannot help)")
    print(f"\n[done] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
