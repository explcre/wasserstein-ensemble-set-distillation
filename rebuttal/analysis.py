"""AAAI-27 rebuttal analyses on the re-emitted predictions (rebuttal/tasks.tsv). CPU only, no re-emission.

Every number here is computed from per-perturbation predicted MEANS, which is all pearson_delta reads (M1);
`check` first confirms that this reimplementation matches the released evaluator's per-perturbation output.

    python analysis.py check        # reimplementation vs cell-eval on the scored emissions
    python analysis.py factorial    # one model x B input blocks vs K models, matched predicted-cell count
    python analysis.py nsweep       # Proposition 3: deficit vs number of distinct emitted cells
    python analysis.py ambiguity    # pooled gain = member disagreement on the quotient; fit-free 26% + CIs
    python analysis.py discrim      # why the pool loses on l1/l2 discrimination (norm shrinkage, not spread)
    python analysis.py arms         # Table-2 arms: per-perturbation pairing + all 26 evaluator metrics
    python analysis.py distrib      # distribution-sensitive metrics for single / mixture / barycenter / arms
    python analysis.py systema      # pool / Eq.19 gains with the perturbed centroid as reference (Systema)
    python analysis.py all
Results go to $SCD_REB_RESULTS/<name>.json (shipped copies in rebuttal/results/) and are printed.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

# Paths come from config.env (documented in config.env.example); `set -a; . config.env; set +a` first.
#   SCD_REB_OUT      the emissions rebuttal/emit_one.sh writes, one <tag>/ each (members.npz, celleval/)
#   SCD_REB_RESULTS  where the JSON goes (the shipped copies are in rebuttal/results/, to diff against)
#   SCD_RUNS         the frozen-protocol run tree (secondary() reads its kcurve_unbiased/ K=1 points)
#   SCD_DRUG_META    Tahoe-100M drug metadata, for moa()
REPO = os.environ.get("SCD_REPO") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.environ.get("SCD_RUNS", "runs")
OUT = os.environ.get("SCD_REB_OUT") or os.path.join(RUNS, "rebuttal_out")
RES = os.environ.get("SCD_REB_RESULTS") or os.path.join(RUNS, "rebuttal_results")
os.makedirs(RES, exist_ok=True)
RNG = np.random.default_rng(20261026)


# ----------------------------------------------------------------------------------------------- primitives
def load(tag):
    """The members.npz of one emission."""
    return np.load(os.path.join(OUT, tag, "members.npz"), allow_pickle=True)


def member_means(z, block=0):
    """[S, P, G] predicted means, one row per emitted state, on one input block."""
    keys = sorted((k for k in z.files if k.startswith("mean_s") and k.endswith(f"_b{block}")),
                  key=lambda k: int(k.split("_")[1][1:]))
    return np.stack([z[k] for k in keys])


def pdelta(pred_means, real_means, ctrl_mean):
    """Per-perturbation pearson_delta, exactly as cell-eval: corr_g(mu_hat_p - mu_ctrl, mu_p - mu_ctrl)."""
    a = pred_means - ctrl_mean
    b = real_means - ctrl_mean
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))


def paired(x, y):
    """Paired difference x - y over perturbations: mean, se, t, df, 95% CI, #improved."""
    d = np.asarray(x) - np.asarray(y)
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    h = stats.t.ppf(0.975, n - 1) * se
    return {"diff": float(d.mean()), "se": float(se), "t": float(d.mean() / se) if se > 0 else float("inf"),
            "df": n - 1, "ci": [float(d.mean() - h), float(d.mean() + h)], "n_improved": int((d > 0).sum()),
            "n": n}


def proj_perp_sq(e, ref):
    """||P_perp e_c||^2 with P_perp the projector off span{1, ref_c}, row-wise ([..., G] arrays)."""
    e = e - e.mean(-1, keepdims=True)
    r = ref - ref.mean(-1, keepdims=True)
    coef = (e * r).sum(-1, keepdims=True) / (r * r).sum(-1, keepdims=True)
    return ((e - coef * r) ** 2).sum(-1)


def save(name, obj):
    with open(os.path.join(RES, f"{name}.json"), "w") as f:
        json.dump(obj, f, indent=1, default=float)
    print(json.dumps(obj, indent=1, default=float)[:6000])


# ----------------------------------------------------------------------------------------------- analyses
def check():
    """Max |reimplementation - cell-eval| per perturbation, on every scored emission."""
    rows = {}
    for d in sorted(glob.glob(f"{OUT}/*/celleval/results.csv")):
        tag = d.split("/")[-3]
        z = load(tag)
        ce = pd.read_csv(d, index_col=0)["pearson_delta"]
        pert = list(z["eval_perts"])
        # the emitted cloud is the union of every (state, block) the task emitted; its mean is the mean of means
        ms = np.stack([z[k] for k in z.files if k.startswith("mean_s")])
        mine = pd.Series(pdelta(ms.mean(0), z["real_means"], z["ctrl_mean"]), index=pert)
        rows[tag] = float((mine - ce.loc[mine.index]).abs().max())
    save("check", {"max_abs_diff_per_emission": rows, "worst": max(rows.values()) if rows else None})


def factorial():
    """2x2 at matched 1000 predicted cells (S=200 blocks): {1 model, 5 models} x {1 block, 5 blocks}."""
    z = load("mem14_S200_B5")
    R, C = z["real_means"], z["ctrl_mean"]
    M = np.stack([member_means(z, b) for b in range(5)], 1)          # [S, B, P, G]
    out = {}
    for pool in ([0, 1, 2, 3, 4], [5, 6, 7, 8, 9]):
        name = f"members_{pool[0]}-{pool[-1]}"
        single = np.mean([pdelta(M[k, 0], R, C) for k in pool], 0)               # mean member, 200 cells
        one_model_5blk = np.mean([pdelta(M[k].mean(0), R, C) for k in pool], 0)  # same model, 1000 distinct
        five_models_1blk = pdelta(M[pool, 0].mean(0), R, C)                    # pool, shared input block
        five_models_5blk = pdelta(np.mean([M[k, i] for i, k in enumerate(pool)], 0), R, C)
        out[name] = {
            "score": {"single_200": single.mean(), "one_model_1000_distinct": one_model_5blk.mean(),
                      "five_models_shared_block": five_models_1blk.mean(),
                      "five_models_own_blocks": five_models_5blk.mean()},
            "distinct_cells_vs_single": paired(one_model_5blk, single),
            "pool_vs_distinct_cells_control": paired(five_models_1blk, one_model_5blk),
            "pool_own_blocks_vs_distinct_cells_control": paired(five_models_5blk, one_model_5blk),
            "pool_shared_vs_single": paired(five_models_1blk, single)}
    save("factorial", out)


def nsweep(tag="mem14_S200_B5", S=200, B=5):
    """Proposition 3: one checkpoint, n = S..B*S distinct cells (disjoint input blocks); fit deficit = c + a/n. The
    cap needs E||z_c||^2 at block size S, estimated WITHOUT assuming independent cells: the unbiased variance of
    the block means across the B disjoint blocks. Perturbation-bootstrap CIs on the fitted gain and on the cap."""
    z = load(tag)
    R, C = z["real_means"], z["ctrl_mean"]
    M = np.stack([member_means(z, b) for b in range(B)], 1)                 # [S_members, B, P, G]
    ns = S * np.arange(1, B + 1)
    X = np.c_[np.ones(B), 1 / ns]
    dc = (R - C) - (R - C).mean(-1, keepdims=True)
    A = (dc * dc).sum(-1)
    per_def = np.stack([[1 - pdelta(M[k, :b].mean(0), R, C) for b in range(1, B + 1)]
                        for k in range(M.shape[0])])                         # [S_members, B, P]
    zfull = np.mean([((lambda e: e - e.mean(-1, keepdims=True))(M[k] - M[k].mean(0, keepdims=True)) ** 2
                      ).sum(-1).sum(0) / (B - 1) for k in range(M.shape[0])], 0)   # [P]
    zproj = np.mean([proj_perp_sq(M[k] - M[k].mean(0, keepdims=True), R - C).sum(0) / (B - 1)
                     for k in range(M.shape[0])], 0)

    def stat(idx):
        md = per_def[:, :, idx].mean((0, 2))
        c, a = np.linalg.lstsq(X, md, rcond=None)[0]
        return a / S, md[0] - md[-1], (zfull[idx] / (2 * A[idx])).mean(), (zproj[idx] / (2 * A[idx])).mean()
    pt = stat(np.arange(len(A)))
    bs = np.array([stat(RNG.integers(0, len(A), len(A))) for _ in range(1000)])
    ci = lambda j: np.percentile(bs[:, j], [2.5, 97.5]).tolist()           # noqa: E731
    save(f"nsweep_S{S}", {"n": ns.tolist(), "fit_gain_S_to_inf": pt[0], "fit_gain_ci": ci(0),
                          "observed_gain_S_to_max": pt[1], "observed_ci": ci(1),
                          "cap_at_S": pt[2], "cap_ci": ci(2), "cap_at_S_projected": pt[3],
                          "predicted_gain_S_to_max": pt[3] * (1 - 1 / B),
                          "gain_minus_cap_ci": np.percentile(bs[:, 0] - bs[:, 2], [2.5, 97.5]).tolist(),
                          "note": "Prop 3: fit_gain_S_to_inf <= cap_at_S. Removing z entirely ATTAINS the cap."})


def nsweep256():
    """The same test at the trained block size (S=256, B=3: 768 distinct cells)."""
    nsweep("mem14_S256_B3", 256, 3)


def ambiguity():
    """Exact-in-the-quadratic identity: mean member deficit - pool deficit = mean_k ||P_perp(mu_k - mu_bar)||^2
    / (2||Delta_c||^2). Gives (i) a fit-free per-perturbation prediction of the pooling gain, (ii) a direct
    estimate of v in (5) from member disagreement, with perturbation-bootstrap and member-jackknife CIs."""
    z = load("mem14_S256_B3")
    R, C = z["real_means"], z["ctrl_mean"]
    M = member_means(z, 0)                                            # [S, P, G], shared seed-0 block
    S, P, _ = M.shape
    A = (((R - C) - (R - C).mean(-1, keepdims=True)) ** 2).sum(-1)      # ||Delta_c||^2 per perturbation
    member_def = np.stack([1 - pdelta(M[k], R, C) for k in range(S)])  # exact, [S, P]
    # v_p: unbiased between-seed variance on the quotient, quadratic normalisation of (4)
    dis = proj_perp_sq(M - M.mean(0, keepdims=True), R - C).sum(0) / (S - 1)   # [P]
    v_p = dis / (2 * A)
    # pools of 5 (disjoint): observed exact gain vs the identity's prediction
    pools = [list(range(i, i + 5)) for i in range(0, S - 4, 5)]
    pg = []
    for pl in pools:
        obs = member_def[pl].mean(0) - (1 - pdelta(M[pl].mean(0), R, C))
        pred = proj_perp_sq(M[pl] - M[pl].mean(0, keepdims=True), R - C).mean(0) / (2 * A)
        pg.append({"members": pl, "observed_gain": obs.mean(), "predicted_gain": pred.mean(),
                   "ratio": obs.mean() / pred.mean(), "per_pert_corr": stats.pearsonr(obs, pred)[0]})
    # share: v / (c_inf + v), with c_inf + v = mean member deficit (K=1). Quadratic v scaled by the exact/quadratic
    # ratio measured on the pools (Prop 2 recovers ~0.94 of the exact deficit), reported both ways.
    k1 = member_def.mean()
    v = v_p.mean()
    scale = float(np.mean([g["ratio"] for g in pg]))

    def share(idx_p, idx_s):
        Ms = M[idx_s]
        d = proj_perp_sq(Ms - Ms.mean(0, keepdims=True), R - C)[:, idx_p].sum(0) / (len(idx_s) - 1)
        vv = (d / (2 * A[idx_p])).mean()
        return vv / member_def[np.ix_(idx_s, idx_p)].mean()
    boot = [share(RNG.integers(0, P, P), np.arange(S)) for _ in range(2000)]
    jack = np.array([share(np.arange(P), np.delete(np.arange(S), j)) for j in range(S)])
    jse = np.sqrt((S - 1) / S * ((jack - jack.mean()) ** 2).sum())
    # per-perturbation structure of the gain: what predicts which perturbations benefit
    single0 = member_def.mean(0)
    pool_all = 1 - pdelta(M.mean(0), R, C)
    g = single0 - pool_all
    corr = {name: stats.spearmanr(g, x)[0] for name, x in
            [("member_disagreement_v_p", v_p), ("effect_size_norm_Delta_c", np.sqrt(A)),
             ("mean_member_deficit", single0)]}
    save("ambiguity", {
        "S_members": S, "K1_mean_deficit": k1, "v_quadratic": v, "v_scaled_exact": v * scale,
        "exact_over_quadratic": scale,
        "share_quadratic": v / k1, "share_scaled": v * scale / k1,
        "share_ci_pert_bootstrap": np.percentile(boot, [2.5, 97.5]).tolist(),
        "share_member_jackknife_se": jse,
        "fitted_eq5": {"c_inf": 0.0926, "v": 0.0332, "share": 0.0332 / (0.0926 + 0.0332)},
        "pools_of_5": pg, "gain_spearman_with": corr})


def kcurve_partitions():
    """Eq. (5) refit over many random disjoint partitions of the 12 kcurve members (seeds 0-11), with a
    perturbation bootstrap inside each: the partition- and perturbation-level CI."""
    z = load("mem14_S256_B3")
    R, C = z["real_means"], z["ctrl_mean"]
    M = member_means(z, 0)[:12]
    P = M.shape[1]
    Ks = [1, 2, 3, 4, 6]
    shares, fits = [], []
    for it in range(400):
        perm = RNG.permutation(12)
        pidx = RNG.integers(0, P, P) if it else np.arange(P)
        dK = []
        for K in Ks:
            pools = [perm[i * K:(i + 1) * K] for i in range(12 // K)]
            dK.append(np.mean([1 - pdelta(M[pl].mean(0), R, C)[pidx].mean() for pl in pools]))
        c, v = np.linalg.lstsq(np.c_[np.ones(5), 1 / np.array(Ks)], np.array(dK), rcond=None)[0]
        shares.append(v / (c + v))
        fits.append((c, v))
    save("kcurve_partitions", {"share_point_identity_partition": shares[0],
                               "share_ci_2.5_97.5": np.percentile(shares, [2.5, 97.5]).tolist(),
                               "share_median": float(np.median(shares)), "n_resamples": len(shares)})


def secondary():
    """Table 1 against the MEAN member, not only seed 0 (the best of twelve), on the released evaluator's own
    per-perturbation output: K=5 pool (members 0-4, seed-0 block) vs each of the twelve K-curve singles scored on the
    same block. Per-perturbation paired CIs for every metric. Discrimination is a first-moment rank
    metric in cell-eval (bulk effects), so a loss there cannot be the mixture's spread."""
    kc = os.path.join(RUNS, "kcurve_unbiased")
    singles = [pd.read_csv(f"{kc}/K1_p{i}/celleval/results.csv", index_col=0) for i in range(12)]
    pool = pd.read_csv(f"{OUT}/fac_K5_S256_B1/celleval/results.csv", index_col=0)
    idx = pool.index
    out = {}
    for m in pool.columns:
        mm = np.mean([sg.loc[idx, m].values for sg in singles[:5]], 0)     # the pool's own five members
        m12 = np.mean([sg.loc[idx, m].values for sg in singles], 0)
        out[m] = {"pool": float(pool[m].mean()), "seed0": float(singles[0].loc[idx, m].mean()),
                  "mean_of_its_5_members": float(mm.mean()), "mean_of_12": float(m12.mean()),
                  "pool_minus_its_members": paired(pool[m].values, mm),
                  "pool_minus_seed0": paired(pool[m].values, singles[0].loc[idx, m].values)}
    save("secondary", out)


TABLE2 = {"Concordance g0.3": "ccc03", "MMD calibrated bw": "mmdbw3", "MMD default bw": "mmddef",
          "Leg-ratio rho=4": "ratio4", "Concordance Cb^0.5": "cccCb05", "Rao-Blackwell": "rb",
          "Offset calibration (fold only)": "calib", "Offset calibration (Eq.19 applied)": "calibEq19",
          "Entropic OT": "sinkhorn", "Entropic OT, blur 3": "ot3", "Entropic OT, blur 27": "ot27",
          "Sliced-W (centred), frozen protocol": "shapeC", "Shape residual (standardized), frozen protocol": "shapeS"}


def arms():
    """Every Table-2 arm against the baseline at the same seed and block: (a) seed-level paired t (Table 2's unit),
    (b) per-perturbation pairing of seed-averaged differences, (c) all evaluator metrics, seed-paired."""
    def res(tag):
        f = f"{OUT}/{tag}/celleval/results.csv"
        return pd.read_csv(f, index_col=0) if os.path.exists(f) else None
    base = {s: res(f"arm_base_s{s}") for s in range(5)}
    out = {"reproduction": {}}
    for s in range(5):
        if base[s] is not None:
            out["reproduction"][f"base_s{s}"] = float(base[s]["pearson_delta"].mean())
    metrics = [c for c in next(b for b in base.values() if b is not None).columns]
    for name, key in TABLE2.items():
        seeds = [s for s in range(5) if res(f"arm_{key}_s{s}") is not None and base[s] is not None]
        if not seeds:
            continue
        A = {s: res(f"arm_{key}_s{s}") for s in seeds}
        dseed = np.array([A[s]["pearson_delta"].mean() - base[s]["pearson_delta"].mean() for s in seeds])
        n = len(seeds)
        se = dseed.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
        h = stats.t.ppf(0.975, n - 1) * se if n > 1 else float("nan")
        dpert = np.mean([A[s]["pearson_delta"] - base[s].loc[A[s].index, "pearson_delta"] for s in seeds], 0)
        allm = {}
        for m in metrics:
            dm = np.array([A[s][m].mean() - base[s][m].mean() for s in seeds])
            allm[m] = {"diff": float(dm.mean()),
                       "t": float(dm.mean() / (dm.std(ddof=1) / np.sqrt(n))) if n > 1 and dm.std() > 0 else None}
        out[name] = {"seeds": seeds, "seed_level": {"diff": dseed.mean(), "se": se, "ci": [dseed.mean() - h,
                                                                                          dseed.mean() + h]},
                     "per_perturbation_seed_averaged": paired(dpert, np.zeros_like(dpert)),
                     "all_metrics_seed_paired": allm}
    save("arms", out)


def systema():
    """Systema-style reference (Vinas Torne et al. 2025): pearson_delta with the control replaced by the perturbed
    centroid, so variation shared by all perturbations no longer scores. 'common': both sides minus the real
    centroid of the 70 evaluation perturbations; 'own': each side minus its own centroid (a shift shared by all
    predicted perturbations then cancels exactly). Each emission's control-referenced score is first checked
    against its cell-eval results.csv, so the means used here are the ones that were scored."""
    def means(tag):
        z = load(tag)
        ms = np.stack([z[k] for k in z.files if k.startswith("mean_s")]).mean(0)
        R, C = z["real_means"], z["ctrl_mean"]
        ce = pd.read_csv(f"{OUT}/{tag}/celleval/results.csv", index_col=0)["pearson_delta"]
        err = np.abs(pdelta(ms, R, C) - ce.loc[list(z["eval_perts"])].values).max()
        assert err < 1e-5, (tag, err)
        return ms, R, err
    def scores(tag):
        ms, R, err = means(tag)
        cen = R.mean(0)
        return {"common": pdelta(ms, R, cen),
                "own": pdelta(ms - ms.mean(0) + cen, R, cen)}, err
    out, errs = {}, {}
    def compare(name, a_tags, b_tags):
        S = {}
        for side, tags in (("a", a_tags), ("b", b_tags)):
            got = [scores(t) for t in tags]
            errs.update({t: float(g[1]) for t, g in zip(tags, got)})
            S[side] = {ref: np.mean([g[0][ref] for g in got], 0) for ref in ("common", "own")}
        out[name] = {ref: paired(S["a"][ref], S["b"][ref]) | {"score_a": float(S["a"][ref].mean()),
                                                               "score_b": float(S["b"][ref].mean())}
                     for ref in ("common", "own")}
    compare("pool_K5_vs_single_s0", ["fac_K5_S256_B1"], ["arm_base_s0"])
    compare("eq19_vs_base_5seeds", [f"arm_calibEq19_s{s}" for s in range(5)], [f"arm_base_s{s}" for s in range(5)])
    compare("calibrated_pool_K5_vs_pool_K5", ["pool5_calib_Eq19"], ["fac_K5_S256_B1"])
    out["check_max_abs_vs_celleval"] = max(errs.values())
    save("systema", out)


def distrib():
    """Distribution-sensitive comparison on block-0 cells: per-gene std ratio (pred/real), corr of per-gene std,
    and unbiased energy distance to the real cloud, for single, K=5 mixture, barycenter, and each arm (seed 0)."""
    sys.path.insert(0, os.path.join(REPO, "experiments"))
    from metrics import energy_distance_unbiased as ed
    z = load("mem14_S256_B3")
    real = list(z["real_cells"])
    cells = {"single_s0": z["cells_s0_b0"].astype(np.float32),
             "mixture_K5": np.concatenate([z[f"cells_s{k}_b0"] for k in range(5)], 1).astype(np.float32)}
    for key in ("mmddef", "mmdbw3", "sinkhorn", "ccc03"):
        f = f"{OUT}/arm_{key}_s0/members.npz"
        if os.path.exists(f):
            cells[f"arm_{key}_s0"] = np.load(f, allow_pickle=True)["cells_s0_b0"].astype(np.float32)
    zb = f"{OUT}/fac_K5_S256_B1/members.npz"
    out = {}
    pidx = RNG.choice(len(real), 20, replace=False)          # energy distance is O(n^2): 20 perturbations
    for name, X in cells.items():
        sr, sc, e = [], [], []
        for p in range(len(real)):
            ps, rs = X[p].std(0), real[p].astype(np.float32).std(0)
            ok = rs > 1e-6
            sr.append(np.median(ps[ok] / rs[ok]))
            sc.append(stats.pearsonr(ps[ok], rs[ok])[0])
        for p in pidx:
            sub = X[p][RNG.choice(len(X[p]), min(len(X[p]), 512), replace=False)]
            e.append(ed(sub, real[p].astype(np.float32)))
        out[name] = {"median_std_ratio": float(np.mean(sr)), "std_corr": float(np.mean(sc)),
                     "energy_distance_20perts": float(np.mean(e))}
    save("distrib", out)


ARM_POOLS = {"Concordance g0.3": "ccc03", "MMD calibrated bw": "mmdbw3", "MMD default bw": "mmddef",
             "Leg-ratio rho=4": "ratio4", "Concordance Cb^0.5": "cccCb05", "Rao-Blackwell": "rb",
             "Entropic OT": "sinkhorn", "Sliced-W (centred)": "shapeC", "Shape residual (standardized)": "shapeS"}


def armpools():
    """Does pooling help every loss? Each arm's K=5 pool (its five seeds, seed-0 block) against the AVERAGE of its own
    five members on that same block, against its seed-0 member, and against the baseline's K=5 pool, paired over the
    70 perturbations by the released evaluator. Members are scored two ways that must agree: from the pool
    emission's stored per-member means (pdelta) and, where emitted alone on block 0 (one_<arm>_s<s>_b0, plus
    arm_<arm>_s0), by cell-eval itself; the latter also gives every member's energy-distance score. Regression
    gates: the OT pool and baseline seed 0, each emitted twice, must agree to 1e-6."""
    def res(tag):
        f = f"{OUT}/{tag}/celleval/results.csv"
        return pd.read_csv(f, index_col=0) if os.path.exists(f) else None
    reg = {"ot_pool": float((res("pool5_ot9_regress")["pearson_delta"] - res("pool5_ot9")["pearson_delta"]).abs().max())}
    if res("one_base_s0_b0_regress") is not None:
        reg["base_s0"] = float((res("one_base_s0_b0_regress")["pearson_delta"] - res("arm_base_s0")["pearson_delta"]).abs().max())
    assert max(reg.values()) < 1e-6, f"regression failed: {reg}"
    base_pool_tag = "fac_K5_S256_B1"
    pools = {"Baseline (WKD-F)": ("base", base_pool_tag)} | {n: (k, "pool5_ot9" if k == "sinkhorn" else f"pool5_{k}")
                                                          for n, k in ARM_POOLS.items()}
    base_pool = res(base_pool_tag)
    out = {"regression_max_abs_diff": reg}
    for name, (key, ptag) in pools.items():
        pool = res(ptag)
        z = load(ptag)
        perts = list(z["eval_perts"])
        M = member_means(z)                                         # [5, P, G] on block 0
        R, C = z["real_means"], z["ctrl_mean"]
        # The pool's score from its stored member means must be the score cell-eval gave the pool.
        err_pool = float(np.abs(pdelta(M.mean(0), R, C) - pool.loc[perts, "pearson_delta"].values).max())
        assert err_pool < 1e-5, (ptag, err_pool)
        per_member = np.stack([pdelta(m, R, C) for m in M])          # [5, P]
        singles = [res(f"arm_{key}_s0")] + [res(f"one_{key}_s{s}_b0") for s in range(1, 5)]
        err_members = None
        if all(s is not None for s in singles):
            # Each member scored alone by cell-eval must match its score from the pool's stored means.
            err_members = float(max(np.abs(per_member[i] - singles[i].loc[perts, "pearson_delta"].values).max()
                                    for i in range(5)))
            assert err_members < 1e-5, (key, err_members)
        pd_pool = pool.loc[perts, "pearson_delta"].values
        r = {"pool_K5": float(pd_pool.mean()), "member_mean": float(per_member.mean()),
             "members": [float(v) for v in per_member.mean(1)], "check_pool_vs_celleval": err_pool,
             "check_members_vs_celleval": err_members,
             "pool_vs_mean_member": paired(pd_pool, per_member.mean(0)),
             "pool_vs_seed0_member": paired(pd_pool, per_member[0]),
             "pool_vs_baseline_pool": paired(pd_pool, base_pool.loc[perts, "pearson_delta"].values)}
        if err_members is not None:
            ed = np.stack([s.loc[perts, "pearson_edistance"].values for s in singles])
            r |= {"edistance_pool_K5": float(pool.loc[perts, "pearson_edistance"].mean()),
                  "edistance_member_mean": float(ed.mean()), "edistance_members": [float(v) for v in ed.mean(1)]}
        out[name] = r
    save("arm_pools", out)


DRUG_META = os.environ.get("SCD_DRUG_META") or os.path.join(os.environ.get("SCD_DATA", "data"),
                                                            "tahoe100m_meta/drug_metadata.parquet")   # HF tahoebio/Tahoe-100M


def moa():
    """Which perturbations does pooling help, by biological category? Each of the 70
    evaluation perturbations is mapped to its drug's mechanism of action in Tahoe-100M's drug metadata; the per-
    perturbation pooling gain (K=5 pool vs the seed-0 member, the headline comparison, and vs the average of the
    pool's five members on the same block) is summarised within every class, with a Kruskal-Wallis test of whether
    the gain differs between classes."""
    import ast
    meta = pd.read_parquet(DRUG_META).set_index("drug")
    pool = pd.read_csv(f"{OUT}/fac_K5_S256_B1/celleval/results.csv", index_col=0)["pearson_delta"]
    one = pd.read_csv(f"{OUT}/arm_base_s0/celleval/results.csv", index_col=0)["pearson_delta"]
    z = load("fac_K5_S256_B1")
    perts = list(z["eval_perts"])
    mean_member = pd.Series(np.stack([pdelta(m, z["real_means"], z["ctrl_mean"]) for m in member_means(z)]).mean(0),
                            index=perts)
    drug = {p: ast.literal_eval(p)[0][0] for p in perts}
    missing = sorted({d for d in drug.values() if d not in meta.index})
    assert not missing, f"drugs without metadata: {missing}"
    df = pd.DataFrame({"drug": [drug[p] for p in perts],
                       "gain_vs_seed0": (pool.loc[perts] - one.loc[perts]).values,
                       "gain_vs_mean_member": (pool.loc[perts] - mean_member.loc[perts]).values}, index=perts)
    out = {"n_perturbations": len(df), "n_drugs": int(df["drug"].nunique())}
    for level in ("moa-broad", "moa-fine"):
        df[level] = df["drug"].map(meta[level]).fillna("unannotated")
        rows = {}
        for cls, g in df.groupby(level):
            rows[cls] = {"n": len(g), "n_drugs": int(g["drug"].nunique()),
                         "gain_vs_seed0_mean": float(g["gain_vs_seed0"].mean()),
                         "gain_vs_seed0_min": float(g["gain_vs_seed0"].min()),
                         "gain_vs_mean_member_mean": float(g["gain_vs_mean_member"].mean()),
                         "n_improved_vs_mean_member": int((g["gain_vs_mean_member"] > 0).sum())}
        groups = [g["gain_vs_mean_member"].values for _, g in df.groupby(level) if len(g) >= 2]
        kw = stats.kruskal(*groups) if len(groups) >= 2 else None
        out[level] = {"classes": rows, "n_classes": len(rows),
                      "classes_all_improved": int(sum(r["n_improved_vs_mean_member"] == r["n"] for r in rows.values())),
                      "kruskal_wallis_vs_mean_member": None if kw is None else
                      {"H": float(kw.statistic), "p": float(kw.pvalue), "n_groups": len(groups)}}
    save("moa", out)


def monolith():
    """Matched inference parameters, on this machine: the K=5 pool of state_xs students (5 x 3.21M = 16.06M) against
    one state_m student (15.86M) trained under the same frozen protocol at the two learning rates the hardened ladder
    converged at (statem1 = 1e-4, statem3 = 3e-4; three seeds each), all emitted on the seed-0 block and scored by the
    released evaluator. Also reports state_m against the average state_xs member on the same block."""
    def res(tag):
        return pd.read_csv(f"{OUT}/{tag}/celleval/results.csv", index_col=0)["pearson_delta"]
    pool = res("fac_K5_S256_B1")
    perts = list(pool.index)
    small = pd.concat([res("arm_base_s0")] + [res(f"one_base_s{s}_b0") for s in range(1, 5)], axis=1).loc[perts]
    out = {"pool_K5_state_xs": float(pool.mean()), "state_xs_member_mean": float(small.values.mean())}
    for lr, key in (("1e-4", "statem1"), ("3e-4", "statem3")):
        runs = pd.concat([res(f"one_{key}_s{s}_b0").rename(f"s{s}") for s in range(3)], axis=1).loc[perts]
        mean_run = runs.mean(1).values
        out[f"state_m_lr{lr}"] = {"per_seed": [float(v) for v in runs.mean(0)], "mean": float(mean_run.mean()),
                                  "pool_minus_state_m": paired(pool.values, mean_run),
                                  "pool_minus_best_state_m": paired(pool.values, runs[runs.mean(0).idxmax()].values),
                                  "state_m_minus_state_xs_member": paired(mean_run, small.mean(1).values)}
    save("monolith", out)


def convergence():
    """Best-validation and stop step of every run behind Table 2 (the paper's "median arm peaks at ..." sentence).
    The run directories are read from the arm_* lines of the task files; entropic OT counts at its Table-2 blur, and
    the collapsed run of the anti-collapse penalty (one seed) is included."""
    keys = {"base"} | {k for k in TABLE2.values() if k not in ("ot3", "ot27", "calibEq19")}   # Eq.19 reuses calib's runs
    runs = {}
    for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tasks*.tsv"))):
        for line in open(f):
            c = line.rstrip("\n").split("\t")
            arm, _, s = c[0].removeprefix("arm_").rpartition("_s")
            if c[0].startswith("arm_") and arm in keys and s in "01234":
                runs[f"{arm}_s{s}"] = os.path.expandvars(c[2])
    runs["anticollapse_s0"] = os.path.join(RUNS, "ccc_autobal", "ccc0.3_dn0.3_seed0")
    rows = {}
    for tag, d in runs.items():
        with open(os.path.join(d, "summary.json")) as f:
            c = next(iter(json.load(f)["convergence"].values()))
        rows[tag] = {"best_step": c["best_step"], "stop_step": c["stop_step"]}
    best = np.array([r["best_step"] for r in rows.values()]); stop = np.array([r["stop_step"] for r in rows.values()])
    per_arm = [np.median([r["best_step"] for t, r in rows.items() if t.rpartition("_s")[0] == a])
               for a in sorted({t.rpartition("_s")[0] for t in rows})]
    save("convergence", {"n_runs": len(rows), "median_best_step": np.median(best), "median_stop_step": np.median(stop),
                         "median_tail": np.median(stop - best), "median_of_per_arm_median_best": np.median(per_arm),
                         "runs": rows})


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    fns = {"check": check, "factorial": factorial, "nsweep": nsweep, "ambiguity": ambiguity,
           "partitions": kcurve_partitions, "nsweep256": nsweep256, "secondary": secondary, "arms": arms, "distrib": distrib, "systema": systema,
           "armpools": armpools, "moa": moa, "monolith": monolith, "convergence": convergence}
    for k, f in fns.items():
        if what in (k, "all"):
            try:
                print(f"===== {k}"); f()
            except Exception as ex:                      # one missing input must not hide the others
                print(f"[{k}] FAILED: {type(ex).__name__}: {ex}")
