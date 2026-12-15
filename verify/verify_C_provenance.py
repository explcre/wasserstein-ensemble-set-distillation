#!/usr/bin/env python
"""ROUND-C PROVENANCE VERIFIER for paper/main.tex.

Recomputes, from the artifacts on disk, EVERY number printed in the paper that can be
traced to a file, and prints MATCH / MISMATCH for each. Numbers that have no artifact are
listed separately as UNTRACEABLE.

    $SCD_PYTHON paper/verify/verify_C_provenance.py

Exit code
    0  every traceable number matched AND nothing is untraceable
    1  at least one MISMATCH or at least one UNTRACEABLE number

Data sources, and nothing else:
    CSV  $SCD_RUNS/<run>/celleval/**/agg_results.csv   row `mean`   (aggregate)
         $SCD_RUNS/<run>/celleval/**/results.csv                     (per perturbation)
         $SCD_RUNS/<run>/{ce}/...                                    (the §6n C1 re-scores)
    H5   $SCD_RUNS/<run>/adata/<arm>/adata_{pred,real}.h5ad
    JSON $SCD_RUNS/<run>/summary.json
    NPZ  $SCD_RUNS/<run>/provenance.npz

Pairing discipline (the §6n C1 defect this script re-checks):
  * the eval control block is built from `np.random.default_rng(args.seed + 20260713)`
    (m7_fewshot_distill.py:3571), so a run's `seed` FIXES its eval data.
  * every paired comparison below therefore asserts BOTH operands were produced at the
    same seed, and for the ensemble family additionally hashes the emitted control cells
    and asserts the hashes are equal.
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import os
import sys

import numpy as np
from scipy import stats

RUNS = os.environ.get("SCD_RUNS", "runs")
N_PERTS = 70

ROWS: list[tuple] = []      # (label, printed, recomputed, verdict, source)
UNTRACEABLE: list[tuple] = []
RETIRED_ROWS: list[tuple] = []

# ---- CAMERA-READY STATUS ------------------------------------------------------------------------------------------
# Written against main.tex as SUBMITTED (2026-08-01). Rows whose label starts with a key below certify a statement the
# camera-ready revision changed; they still run, but are reported as RETIRED with the reason, not as MATCH/MISMATCH,
# and do not count. The revised numbers are certified by verify_E_camera_ready.py from the rebuttal-phase artifacts.
_T2 = ("main Table 2 now reports this arm at n=5 (seeds 3-4 trained in revision, every seed re-emitted and re-scored); "
       "the run tree read here holds only the submitted n=3 seeds. Certified at n=5 by verify_E E-T2*/E-XT2*.")
_UPPER = ("computed over the submitted Table 2 (four arms at n=3). The camera-ready states, with every arm at n=5, "
          "'no change to the loss is consistent with an improvement larger than +0.010' and drops the Rao-Blackwell "
          "and standard-error sentences. Certified by verify_E E-T2u/E-T2b/E-T2q.")
RETIRED = {
    "gain vs the mean of its own five members": "now traceable: the supplement re-emits the five members on the shared "
        "block (Table S5, per-metric table); certified by verify_E E-S5[Baseline (WKD-F)] and E-PMd[pearson_delta].",
    "duplicated K=5 control = 0.8846824049949646": "the 16-digit value is no longer printed; the camera-ready says the "
        "duplicated control matches the single model exactly on all 70 perturbations, which the next row certifies.",
    "Tab. arms: Leg-ratio rho=4, ": _T2,
    "Tab. arms: Concordance C_b^0.5, ": _T2,
    "Tab. arms: Rao-Blackwell target, ": _T2,
    "Tab. arms: Offset calibration, ": "the submitted row (-0.0074, n=3) measured only the fold's cost; the camera-ready "
        "Table 2 splits it into 'Calibration fold only' (-0.0060, n=5) and 'Offset calibration, Eq. (19)' (+0.0145, "
        "n=5). Certified by verify_E E-T2*/E-XT2*.",
    "Sec. Protocol: paired se range": _UPPER,
    "Sec. 'How we report ties': no arm consistent with more than +0.018": _UPPER,
    "... excluding Rao-Blackwell": _UPPER,
    "... Rao-Blackwell interval half-width": _UPPER,
    "Prop. bary: 'the pooled and barycentric first moments agree to 0.000e+00'": "the camera-ready no longer claims "
        "exact agreement: the emission's non-negativity clamp shifts the barycenter's mean (method_specs: 6.27e-4), "
        "and the score moves by -3.2e-5 (t=-2.54), which verify_D D-N9i certifies.",
    "Prop. bary: 'they score IDENTICALLY": "replaced in the camera-ready by the measured -3.2e-5 (paired t=-2.54), "
        "'we report it rather than claim exact agreement'; certified by verify_D D-N9i.",
    "metric noise ceiling 0.9471": "the camera-ready prints 0.9451 (split-half on the arms' own block, Spearman-Brown) "
        "and 0.9469 (full plate), both derived in results/constants.json by derive_constants.py.",
    "Tab. budget: 42 / 26 / 21 / 9 / 3": "the error-budget decomposition is withdrawn in the camera-ready; the 26% is "
        "now measured without a fit (26.4%, [25.5,27.3]%), certified by verify_E E-P45*.",
    "Sec. baseline: 'rho=1 gives 72.73": "no longer printed; the supplement gives the mean leg's share instead.",
    "Prop. cap discussion: raising emitted cells 256 -> 1024": "replaced by the distinct-cell test (observed "
        "200->1000 gain 0.0057 against 0.0058 predicted), certified by verify_E E-P3*.",
    "Sec. Snapshots / Prediction-space: SWA measured only +0.009": "no longer in the main text.",
    "Sec. Protocol: 'four recorded cases": "the camera-ready says three.",
    "Sec. Cross-Domain: CIFAR-100 73.83": "the in-shim shape arms are no longer reported; the camera-ready reports "
        "WKD-F at 76.06 +- 0.15 (final epoch) against the published 76.77 +- 0.26.",
    "Sec. Protocol: entropic OT's blur was validation-calibrated": "the camera-ready no longer claims calibration: "
        "entropic OT is shown at the median-heuristic blur and the blur sweep (3/9/27) was trained in revision; "
        "certified by verify_E E-OTb*.",
    "Sec. Cross-Domain: the CIFAR numbers are best_acc": "the camera-ready reports final-epoch accuracy throughout.",
}


def _retired(label: str):
    return next((why for key, why in RETIRED.items() if label.startswith(key)), None)


# --------------------------------------------------------------------------------------
# loaders
# --------------------------------------------------------------------------------------
def _agg_path(run: str) -> str:
    g = sorted(glob.glob(f"{RUNS}/{run}/celleval/**/agg_results.csv", recursive=True))
    g += sorted(glob.glob(f"{RUNS}/{run}/ce/agg_results.csv"))
    if len(g) != 1:
        raise FileNotFoundError(f"{run}: expected exactly one agg_results.csv, found {g}")
    return g[0]


def _res_path(run: str) -> str:
    g = sorted(glob.glob(f"{RUNS}/{run}/celleval/**/results.csv", recursive=True))
    g += sorted(glob.glob(f"{RUNS}/{run}/ce/results.csv"))
    if len(g) != 1:
        raise FileNotFoundError(f"{run}: expected exactly one results.csv, found {g}")
    return g[0]


def agg(run: str, col: str = "pearson_delta") -> float:
    rows = list(csv.DictReader(open(_agg_path(run))))
    d = {r["statistic"]: r for r in rows}
    assert float(d["count"][col]) == N_PERTS, f"{run}:{col} not aggregated over {N_PERTS} perts"
    return float(d["mean"][col])


def agg_all(run: str) -> dict[str, float]:
    rows = list(csv.DictReader(open(_agg_path(run))))
    d = {r["statistic"]: r for r in rows}
    return {k: float(v) for k, v in d["mean"].items() if k != "statistic" and v not in ("", "None")}


def per_pert(run: str, col: str = "pearson_delta") -> dict[str, float]:
    rows = list(csv.DictReader(open(_res_path(run))))
    out = {r["perturbation"]: float(r[col]) for r in rows}
    assert len(out) == N_PERTS, f"{run}: {len(out)} perturbations, expected {N_PERTS}"
    return out


def seed_of(run: str) -> int:
    return int(json.load(open(f"{RUNS}/{run}/summary.json"))["seed"])


def ctrl_fingerprint(run: str, arm: str = "distilled_plus_wkdf") -> tuple[str, int]:
    """md5 of the emitted CONTROL cells + the per-perturbation predicted-cell count.

    The control block is both the model's prediction input and cell-eval's delta
    reference, so two runs are on the same eval realization iff this hash agrees.
    """
    import h5py
    p = f"{RUNS}/{run}/adata/{arm}/adata_pred.h5ad"
    with h5py.File(p, "r") as f:
        cats = [c.decode() if isinstance(c, bytes) else c
                for c in f["obs/drugname_drugconc/categories"][:]]
        codes = f["obs/drugname_drugconc/codes"][:]
        ci = next(i for i, c in enumerate(cats) if "DMSO" in c)
        idx = np.where(codes == ci)[0]
        blk = f["X"][idx.min():idx.max() + 1][codes[idx.min():idx.max() + 1] == ci]
        pi = next(i for i, c in enumerate(cats) if "DMSO" not in c)
        n_pred = int((codes == pi).sum())
    return hashlib.md5(np.ascontiguousarray(blk).tobytes()).hexdigest(), n_pred


# --------------------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------------------
def check(label: str, printed, recomputed, source: str, tol: float | None = None) -> bool:
    """Compare a printed value against a recomputation at the printed precision."""
    why = _retired(label)
    if why:
        RETIRED_ROWS.append((label, why))
        return True
    if isinstance(printed, str) or printed is None:
        ROWS.append((label, str(printed), f"{recomputed}", "INFO", source))
        return True
    if tol is None:                                   # infer from the printed precision
        s = f"{printed!r}"
        dec = len(s.split(".")[1]) if "." in s else 0
        tol = 0.5 * 10 ** (-dec) + 1e-12
    ok = abs(float(recomputed) - float(printed)) <= tol
    ROWS.append((label, f"{printed}", f"{recomputed:.10g}", "MATCH" if ok else "MISMATCH", source))
    return ok


def untraceable(label: str, printed, why: str) -> None:
    retired = _retired(label)
    if retired:
        RETIRED_ROWS.append((label, retired))
        return
    UNTRACEABLE.append((label, str(printed), why))


def paired_pert(run_a: str, run_b: str, label: str):
    """Per-perturbation paired t-test, with the same-eval-realization precondition ENFORCED."""
    sa, sb = seed_of(run_a), seed_of(run_b)
    assert sa == sb, f"{label}: seed mismatch {run_a}(seed {sa}) vs {run_b}(seed {sb}) -> INVALID PAIRING"
    ha, na = ctrl_fingerprint(run_a)
    hb, nb = ctrl_fingerprint(run_b)
    assert ha == hb, f"{label}: control-block hash mismatch -> INVALID PAIRING ({ha} vs {hb})"
    a, b = per_pert(run_a), per_pert(run_b)
    ks = sorted(set(a) & set(b))
    assert len(ks) == N_PERTS
    d = np.array([a[k] - b[k] for k in ks])
    n = len(d)
    m = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n))
    t = m / se
    df = n - 1
    tc = stats.t.ppf(0.975, df)
    return dict(d=m, se=se, t=t, df=df, lo=m - tc * se, hi=m + tc * se,
                p=float(2 * stats.t.sf(abs(t), df)), imp=int((d > 0).sum()), n=n,
                cells=(na, nb))


def paired_seed(arm_runs: list[str], base_runs: list[str], label: str):
    """Seed-paired t-test over aggregate scores, with seed identity ENFORCED per pair."""
    assert len(arm_runs) == len(base_runs)
    for ra, rb in zip(arm_runs, base_runs):
        sa, sb = seed_of(ra), seed_of(rb)
        assert sa == sb, f"{label}: {ra}(seed {sa}) paired with {rb}(seed {sb}) -> INVALID PAIRING"
    d = np.array([agg(ra) - agg(rb) for ra, rb in zip(arm_runs, base_runs)])
    n = len(d)
    m = float(d.mean())
    if n < 2:
        return dict(d=m, se=float("nan"), t=float("nan"), df=0, lo=float("nan"),
                    hi=float("nan"), p=float("nan"), n=n)
    se = float(d.std(ddof=1) / np.sqrt(n))
    t = m / se
    df = n - 1
    tc = stats.t.ppf(0.975, df)
    return dict(d=m, se=se, t=t, df=df, lo=m - tc * se, hi=m + tc * se,
                p=float(2 * stats.t.sf(abs(t), df)), n=n)


# ======================================================================================
BASE = [f"beyondw_full/distilled_plus_wkdf_seed{s}" for s in range(5)]
BASE59 = [f"_fix/dps_more_distilled_plus_wkdf_seed{s}" for s in range(5, 10)]

print("=" * 110)
print("ROUND C -- provenance verification of paper/main.tex against $SCD_RUNS")
print("=" * 110)

# --------------------------------------------------------------------------------------
# 0. eval-realization precondition for the whole ensemble family
# --------------------------------------------------------------------------------------
ENS = ["ens_s5", "ens_dupctl", "ens_s5snap", "ens_k10", "ens_s10snap", "ens_bary"]
fps = {r: ctrl_fingerprint(r) for r in ENS}
one = len({h for h, _ in fps.values()}) == 1
check("ensemble family scored on ONE shared control block (sec. Hygiene)",
      "one shared block", "one shared block" if one else "MULTIPLE BLOCKS",
      "adata_pred.h5ad control-cell md5 of " + ", ".join(ENS))
ROWS[-1] = (ROWS[-1][0], "one shared block",
            ("one shared block, md5 " + list(fps.values())[0][0][:12]) if one else "MULTIPLE BLOCKS",
            "MATCH" if one else "MISMATCH", ROWS[-1][4])
for r in ENS:
    assert seed_of(r) == 0, f"{r} not at seed 0"

# --------------------------------------------------------------------------------------
# 1. abstract + Sec. "Result": the headline
# --------------------------------------------------------------------------------------
H = paired_pert("ens_s5", "ens_dupctl", "headline K=5 vs matched-count control")
check("headline gain +0.0179 (abstract, Sec. Result, Tab. multi)", 0.0179, H["d"], "ens_s5 vs ens_dupctl results.csv")
check("headline paired se 0.0013", 0.0013, H["se"], "ens_s5 vs ens_dupctl results.csv")
check("headline t = 13.6", 13.6, H["t"], "ens_s5 vs ens_dupctl results.csv")
check("headline df = 69", 69, H["df"], "n-1, n=70 perturbations")
check("headline 70/70 perturbations improve", 70, H["imp"], "ens_s5 vs ens_dupctl results.csv")
check("headline CI width ~0.005 ('a paired interval of width 0.005')", 0.005, H["hi"] - H["lo"],
      "ens_s5 vs ens_dupctl results.csv", tol=0.0005)
check("K=5 and its control both emit 1280 cells/pert", 1280, H["cells"][0], "adata_pred.h5ad shapes")
check("matched control emits 1280 cells/pert", 1280, H["cells"][1], "adata_pred.h5ad shapes")

# +0.0243 against the mean of its own five members -- NOT reproducible: four of the five
# members have no per-perturbation results.csv, and the four that exist were scored on
# their OWN (seeds 1-4) control blocks, not block 0.
have_pp = [r for r in BASE if glob.glob(f"{RUNS}/{r}/celleval/**/results.csv", recursive=True)]
untraceable("gain vs the mean of its own five members +0.0243 (se 0.0012, t 19.8, 70/70)", "+0.0243",
            f"needs 5 members' per-perturbation scores on control block 0; only "
            f"{len(have_pp)}/5 members have any results.csv, and members at seeds 1-4 were "
            f"scored on their OWN seed-derived control blocks (INVALID PAIRING if used)")

# --------------------------------------------------------------------------------------
# 2. Sec. "The baseline" / Sec. Reproducibility
# --------------------------------------------------------------------------------------
b = np.array([agg(r) for r in BASE])
check("baseline 0.8882 over seeds 0-4", 0.8882, b.mean(), "mean of beyondw_full/distilled_plus_wkdf_seed{0..4}")
check("baseline +/- 0.0025 (se over seeds 0-4)", 0.0025, b.std(ddof=1) / np.sqrt(5),
      "se of beyondw_full/distilled_plus_wkdf_seed{0..4}")
b59 = np.array([agg(r) for r in BASE59])
check("baseline 0.8889 over seeds 5-9", 0.8889, b59.mean(), "mean of _fix/dps_more_..._seed{5..9} (sec.6n C1 re-score)")
for i, v in enumerate([0.8884, 0.8844, 0.8866, 0.8934, 0.8917]):
    check(f"Tab. perseed: baseline seed {5+i} = {v}", v, b59[i], f"_fix/dps_more_distilled_plus_wkdf_seed{5+i}")
check("duplicated K=5 control = 0.8846824049949646 (16 digits, Sec. 'The control that matters')",
      0.8846824049949646, agg("ens_dupctl"), "ens_dupctl agg_results.csv", tol=1e-15)
check("... bit-identical to the single model on every one of the 70 perturbations", 0.0,
      max(abs(per_pert("ens_dupctl")[k] - per_pert("kcurve/K1")[k]) for k in per_pert("ens_dupctl")),
      "ens_dupctl vs kcurve/K1 results.csv, max |diff|", tol=0.0)
check("K=5 ensemble at the same 1280 cells scores 0.9025", 0.9025, agg("ens_s5"), "ens_s5 agg_results.csv")

# --------------------------------------------------------------------------------------
# 3. Table 'ens' -- aggregation configurations
# --------------------------------------------------------------------------------------
for label, run, printed, members in [
    ("Tab. ens: single member (seed 0), 1 member", "kcurve/K1", 0.8847, 1),
    ("Tab. ens: duplicated control (5x cells), 1 member", "ens_dupctl", 0.8847, 1),
    ("Tab. ens: K=5 runs, 5 members", "ens_s5", 0.9025, 5),
    ("Tab. ens: K=5 runs + snapshots, 10 members", "ens_s5snap", 0.9054, 10),
    ("Tab. ens: K=10 runs, 10 members", "ens_k10", 0.9046, 10),
    ("Tab. ens: K=10 runs + snapshots, 20 members", "ens_s10snap", 0.9067, 20),
]:
    check(label, printed, agg(run), f"{run} agg_results.csv")
check("Tab. ens caption: rows 4 and 5 both emit 2560 cells/pert", 2560, ctrl_fingerprint("ens_s5snap")[1],
      "ens_s5snap adata_pred.h5ad")
check("Tab. ens caption: rows 4 and 5 both emit 2560 cells/pert (K=10)", 2560, ctrl_fingerprint("ens_k10")[1],
      "ens_k10 adata_pred.h5ad")

# --------------------------------------------------------------------------------------
# 4. Sec. Snapshots
# --------------------------------------------------------------------------------------
S = paired_pert("ens_s5snap", "ens_k10", "snapshot 10 vs independent 10")
check("snapshot vs independent 10 members: +0.0007", 0.0007, S["d"], "ens_s5snap vs ens_k10 results.csv")
check("snapshot vs independent: paired se 0.0006", 0.0006, S["se"], "ens_s5snap vs ens_k10 results.csv")
check("snapshot vs independent: t = 1.2", 1.2, S["t"], "ens_s5snap vs ens_k10 results.csv", tol=0.05)
check("snapshot vs independent: 34/70 perturbations", 34, S["imp"], "ens_s5snap vs ens_k10 results.csv")

# --------------------------------------------------------------------------------------
# 5. Table 'arms' + Table 'perseed'  (seed-paired, n=5 or n=3)
# --------------------------------------------------------------------------------------
ARMS = {
    "Concordance gamma=0.3": (
        ["ccc_calib/ccc0.3_dn0_seed0", "ccc_seeds/abs_ccc0.3_dn0_seed1", "ccc_seeds/abs_ccc0.3_dn0_seed2",
         "tie_escalation/ccc03_seed3", "tie_escalation/ccc03_seed4"],
        0.0015, (-0.0043, 0.0073), [0.8802, 0.8893, 0.8874, 0.8991, 0.8928]),
    "MMD, calibrated bw (3.0)": (
        ["beyondw_mmdbw/mmd_bw3.0_seed0", "beyondw_mmdbw/mmd_bw3.0_seed1", "beyondw_mmdbw/mmd_bw3.0_seed2",
         "tie_escalation/mmdbw3_seed3", "tie_escalation/mmdbw3_seed4"],
        -0.0005, (-0.0076, 0.0066), [0.8766, 0.8919, 0.8884, 0.8925, 0.8893]),
    "MMD, default bw (1.0)": (
        [f"beyondw_full/distilled_plus_wkdf_mmd_seed{s}" for s in range(5)],
        -0.0036, (-0.0168, 0.0097), [0.8635, 0.8867, 0.8871, 0.8948, 0.8913]),
    "Leg-ratio rho=4": (
        [f"wkdf_ratio/ratio4_seed{s}" for s in range(3)],
        -0.0035, (-0.0123, 0.0053), [0.8772, 0.8896, 0.8819]),
    "Concordance C_b^0.5": (
        [f"ccc_lambda/lam0.5_seed{s}" for s in range(3)],
        -0.0041, (-0.0087, 0.0006), [0.8784, 0.8872, 0.8813]),
    "Rao-Blackwell target": (
        [f"wkdf_rb/rb_seed{s}" for s in range(3)],
        -0.0052, (-0.0283, 0.0179), [0.8689, 0.8890, 0.8857]),
    "Offset calibration": (
        [f"_fix/calib_fold_calib10_seed{s}" for s in range(3)],
        -0.0074, (-0.0153, 0.0005), None),
    "Entropic OT": (
        [f"beyondw_full/distilled_plus_wkdf_sinkhorn_seed{s}" for s in range(5)],
        -0.0143, (-0.0218, -0.0069), None),
}
ses = []
for name, (runs, dprint, ci, per_seed) in ARMS.items():
    st = paired_seed(runs, BASE[:len(runs)], name)
    ses.append(st["se"])
    check(f"Tab. arms: {name}, Delta", dprint, st["d"], " + ".join(runs[:1]) + f" ... (n={st['n']}, seed-paired)")
    check(f"Tab. arms: {name}, 95% CI lower", ci[0], st["lo"], f"t interval on {st['df']} df")
    check(f"Tab. arms: {name}, 95% CI upper", ci[1], st["hi"], f"t interval on {st['df']} df")
    check(f"Tab. arms: {name}, n", len(runs), st["n"], "run count")
    if per_seed:
        for i, v in enumerate(per_seed):
            check(f"Tab. perseed: {name} s{i}", v, agg(runs[i]), runs[i])

anti = agg("ccc_autobal/ccc0.3_dn0.3_seed0") - agg(BASE[0])
check("Tab. arms: Anti-collapse, Delta", -0.2978, anti, "ccc_autobal/ccc0.3_dn0.3_seed0 - baseline seed 0")
check("Tab. perseed: Anti-collapse s0", 0.5869, agg("ccc_autobal/ccc0.3_dn0.3_seed0"),
      "ccc_autobal/ccc0.3_dn0.3_seed0")
sk = paired_seed(ARMS["Entropic OT"][0], BASE, "Entropic OT")
check("Tab. arms caption: only entropic OT survives Bonferroni, p = 0.006", 0.006, sk["p"],
      "seed-paired t-test, n=5")
check("Sec. Protocol: paired se range, minimum 0.0011", 0.0011, min(ses), "min over the 8 interval-carrying arms")
check("Sec. Protocol: paired se range, maximum 0.0054", 0.0054, max(ses), "max over the 8 interval-carrying arms")
uppers = {k: paired_seed(v[0], BASE[:len(v[0])], k)["hi"] for k, v in ARMS.items()}
check("Sec. 'How we report ties': no arm consistent with more than +0.018", 0.018, max(uppers.values()),
      "max upper confidence limit over the arms table", tol=0.0005)
rest = max(v for k, v in uppers.items() if "Rao" not in k)
check("... excluding Rao-Blackwell, none more than +0.010", 0.010, rest,
      "max upper limit excluding Rao-Blackwell", tol=0.0005)
rb = uppers["Rao-Blackwell target"]
rb_hw = (paired_seed(ARMS["Rao-Blackwell target"][0], BASE[:3], "rb")["hi"]
         - paired_seed(ARMS["Rao-Blackwell target"][0], BASE[:3], "rb")["lo"]) / 2
check("... Rao-Blackwell interval half-width +/-0.023", 0.023, rb_hw, "half CI width, n=3")

# --------------------------------------------------------------------------------------
# 6. Appendix Table 'multi'  -- single | matched control | ensemble delta
# --------------------------------------------------------------------------------------
single, dup, ens = agg_all("kcurve/K1"), agg_all("ens_dupctl"), agg_all("ens_s5")
MULTI = [
    ("pearson_delta", "pearson$\\Delta$", 0.8847, 0.8847, 0.0179),
    ("de_spearman_lfc_sig", "DE Spearman (LFC, sig.)", 0.7712, 0.7712, 0.0594),
    ("de_direction_match", "DE direction match", 0.9925, 0.9925, 0.0025),
    ("precision_at_100", "precision@100", 0.1446, 0.0456, 0.2224),
    ("overlap_at_100", "overlap@100", 0.1326, 0.0377, 0.2087),
    ("discrimination_score_cosine", "discrimination (cosine)", 0.9851, 0.9851, 0.0008),
    ("mae_delta", "MAE$\\Delta$", 0.0087, 0.0087, -0.0007),
    ("pr_auc", "PR-AUC", 0.2328, 0.3259, 0.0096),
    ("roc_auc", "ROC-AUC", 0.7436, 0.7916, 0.0014),
    ("clustering_agreement", "clustering agreement", 0.4206, 0.4206, 0.1075),
    ("de_sig_genes_recall", "DE gene recall", 0.3126, 0.6487, -0.0652),
    ("de_spearman_sig", "DE Spearman (sig.)", 0.0204, -0.1955, -0.1456),
    ("discrimination_score_l1", "discrimination (l1)", 0.9908, 0.9908, -0.0035),   # added in the camera-ready
    ("discrimination_score_l2", "discrimination (l2)", 0.9927, 0.9927, -0.0012),   # added in the camera-ready
]
for key, lab, s_, c_, e_ in MULTI:
    check(f"Tab. multi: {lab} / single", s_, single[key], "kcurve/K1 agg_results.csv")
    check(f"Tab. multi: {lab} / matched ctrl", c_, dup[key], "ens_dupctl agg_results.csv")
    check(f"Tab. multi: {lab} / ensemble delta", e_, ens[key] - dup[key], "ens_s5 - ens_dupctl")

# the caption's own bookkeeping
LOWER_IS_BETTER = {"mse", "mae", "mse_delta", "mae_delta"}
COUNTS = {"de_nsig_counts_real", "de_nsig_counts_pred"}
scored = [k for k in single if k not in COUNTS]
sign = {k: (dup[k] - ens[k]) if k in LOWER_IS_BETTER else (ens[k] - dup[k]) for k in scored}
n_improve = sum(1 for k in scored if sign[k] > 0)
n_degrade = sum(1 for k in scored if sign[k] < 0)
degraded = sorted((k for k in scored if sign[k] < 0), key=lambda k: sign[k])
check("Tab. multi caption: 26 scored metrics", 26, len(scored), "agg_results.csv columns minus the 2 count columns")
check("Tab. multi caption: 22 improve", 22, n_improve, "ens_s5 vs ens_dupctl, direction-aware")
check("Sec. Result: 'Four metrics degrade'", 4, n_degrade, "ens_s5 vs ens_dupctl, direction-aware")
listed = {"de_sig_genes_recall", "de_spearman_sig", "discrimination_score_l1", "discrimination_score_l2"}
missing = [k for k in degraded if k not in listed]
check("Tab. multi caption: 'the bottom block collects EVERY metric on which the ensemble loses'",
      0, len(missing), "degrading metrics absent from the table's bottom block: " + ", ".join(missing))
ROWS[-1] = (ROWS[-1][0], "every losing metric listed",
            f"{len(missing)} losing metric(s) NOT listed: " +
            ", ".join(f"{k} ({sign[k]:+.4f})" for k in missing),
            "MATCH" if not missing else "MISMATCH", ROWS[-1][4])

# --------------------------------------------------------------------------------------
# 7. Sec. Confound -- cell count moves DE metrics (matched control vs single)
# --------------------------------------------------------------------------------------
for key, lab, printed in [
    ("de_sig_genes_recall", "DE gene recall", 0.336),
    ("pr_auc", "PR-AUC", 0.093),
    ("roc_auc", "ROC-AUC", 0.048),
    ("precision_at_100", "precision@100", -0.099),
    ("overlap_at_100", "overlap@100", -0.095),
    ("de_spearman_sig", "DE Spearman", -0.216),
]:
    check(f"Sec. Confound: 5x cells moves {lab} by {printed:+}", printed, dup[key] - single[key],
          "ens_dupctl - kcurve/K1 agg_results.csv")
check("Sec. Confound: predicted significant genes 150.9 (single)", 150.9, single["de_nsig_counts_pred"],
      "kcurve/K1 agg_results.csv")
check("Sec. Confound: predicted significant genes 485.5 (5x cells)", 485.5, dup["de_nsig_counts_pred"],
      "ens_dupctl agg_results.csv")
check("Sec. Confound: real count 100.5", 100.5, single["de_nsig_counts_real"], "kcurve/K1 agg_results.csv")

# --------------------------------------------------------------------------------------
# 8. Propositions -- recomputed from the emitted clouds
# --------------------------------------------------------------------------------------
import h5py


def _clouds(run: str, arm: str = "distilled_plus_wkdf"):
    out = {}
    for which in ("pred", "real"):
        with h5py.File(f"{RUNS}/{run}/adata/{arm}/adata_{which}.h5ad", "r") as f:
            cats = [c.decode() if isinstance(c, bytes) else c
                    for c in f["obs/drugname_drugconc/categories"][:]]
            codes = f["obs/drugname_drugconc/codes"][:]
            d = {}
            for i, c in enumerate(cats):
                idx = np.where(codes == i)[0]
                d[c] = f["X"][idx.min():idx.max() + 1].astype(np.float64)
            out[which] = d
    return out["pred"], out["real"]


P, R = _clouds("_validate_regen")
ck = next(k for k in P if "DMSO" in k)
mu_c = P[ck].mean(0)
check("cell-eval's delta reference: prediction and real adata share ONE control block", 0.0,
      float(np.abs(mu_c - R[ck].mean(0)).max()), "_validate_regen adata_{pred,real}.h5ad", tol=0.0)
perts = [k for k in P if "DMSO" not in k]
exact, approx, dc2 = [], [], []
for p in perts:
    dh, dt = P[p].mean(0) - mu_c, R[p].mean(0) - mu_c
    exact.append(1 - np.corrcoef(dh, dt)[0, 1])
    a = dt - dt.mean()
    ec = (dh - dt) - (dh - dt).mean()
    ep = ec - (ec @ a) / (a @ a) * a                       # P_perp onto complement of Delta_c
    approx.append((ep @ ep) / (2 * (a @ a)))
    dc2.append(float(a @ a))
exact, approx = np.array(exact), np.array(approx)
check("in-process pearson_delta reproduces cell-eval's 0.8846824049949646", 0.8846824049949646,
      1 - exact.mean(), "_validate_regen adata, recomputed", tol=1e-9)
check("Prop. uniform (eq. H) recovers 0.938x the exact deficit", 0.938, approx.mean() / exact.mean(),
      "_validate_regen adata, second-order expansion vs 1 - corr")
check("Prop. cap: ||Delta_c||^2 = 3.7353 over the 70 evaluation perturbations (ReproducibilityChecklist)", 3.7353,
      float(np.mean(dc2)),
      "_validate_regen adata, mean_p ||Delta_p - mean(Delta_p)||^2")

# ||z_c||^2 = 0.0243: no artifact and no committed script defines it.  The obvious
# reproduction (the plug-in sampling variance of the predicted per-gene mean) disagrees
# by ~26x, so the derived cap cannot be checked.
zc2_plugin = float(np.mean([ (P[p].var(0, ddof=1) / P[p].shape[0]).sum() for p in perts ]))
untraceable("Prop. cap: ||z_c||^2 = 0.0243 (printed only in the ReproducibilityChecklist)", "0.0243",
            f"no script or artifact defines z_c; the plug-in sampling variance of the predicted "
            f"per-gene mean recomputes to {zc2_plugin:.4f}. The camera-ready main text and supplement no longer use "
            f"0.0243: Proposition 3's cap is measured from the variance of the emitted mean across disjoint input "
            f"blocks (0.0064 at 256-cell blocks, rebuttal/results/nsweep_S256.json; verify_E E-P3*)")

check("Prop. cap premise: duplicating a 256-cell block 5x changes the metric by 0.000e+00", 0.0,
      abs(agg("ens_dupctl") - agg("kcurve/K1")), "ens_dupctl vs kcurve/K1 agg_results.csv", tol=0.0)

# Prop. bary -- the pooled mixture's first moment vs the mean of the member means, and
# vs the ACTUAL emitted barycenter.
Pm, _ = _clouds("ens_s5")
Pb, _ = _clouds("ens_bary")
p0 = next(k for k in Pm if "DMSO" not in k)
K, n = 5, Pm[p0].shape[0] // 5
mom = np.mean([Pm[p0][k * n:(k + 1) * n].mean(0) for k in range(K)], axis=0)
check("Prop. bary: pooled mixture mean == mean of the 5 member means", 0.0,
      float(np.abs(Pm[p0].mean(0) - mom).max()), "ens_s5 adata_pred.h5ad, float64 recompute", tol=0.0)
bary_gap = max(float(np.abs(Pm[p].mean(0) - Pb[p].mean(0)).max()) for p in list(Pm)[:12] if "DMSO" not in p)
check("Prop. bary: 'the pooled and barycentric first moments agree to 0.000e+00'", 0.0, bary_gap,
      "ens_s5 vs ens_bary adata_pred.h5ad, max |per-gene mean difference|", tol=0.0)
B = paired_pert("ens_bary", "ens_s5", "barycenter vs mixture")
check("Prop. bary: 'they score IDENTICALLY -- exactly, not approximately' (score gap)", 0.0, B["d"],
      f"ens_bary - ens_s5 = {B['d']:+.2e}, paired t={B['t']:.2f}, p={B['p']:.4f} over 70 perturbations",
      tol=0.0)

# --------------------------------------------------------------------------------------
# 9. Sec. Setting / Reproducibility -- counts and parameters
# --------------------------------------------------------------------------------------
sj = json.load(open(f"{RUNS}/ens_s5/summary.json"))
pv = np.load(f"{RUNS}/ens_s5/provenance.npz", allow_pickle=True)
check("Sec. Setting: 348 training perturbations", 348, sj["n_split_train"],
      "ens_s5/summary.json n_split_train. NOT in conflict with the 347 below: n_split_train is the "
      "split size, n_real_train_perts (347) is how many of them have a usable real cloud on the "
      "plate. Both are on disk and the paper uses each correctly")
check("Sec. Setting: 56 validation perturbations", 56, len(pv["toml_val"]), "ens_s5/provenance.npz toml_val")
check("Sec. Setting: 735 test perturbations", 735, sj["n_split_test"], "ens_s5/summary.json n_split_test")
check("Sec. Setting: 70 scored on the evaluation plate", 70, sj["n_eval_perts"], "ens_s5/summary.json n_eval_perts")
check("Sec. Setting: G = 2000 genes", 2000, sj["dim"], "ens_s5/summary.json dim")
check("Sec. Setting: student 3.21M parameters", 3.21, sj["param_total_m"], "ens_s5/summary.json param_total_m")
check("Sec. Matched parameters: 5 copies total 16.06M", 16.06, 5 * sj["param_total_m"], "5 x param_total_m")
check("Sec. Matched parameters: state_m 15.86M", 15.86,
      json.load(open(f"{RUNS}/statem_baseline/state_m_seed0/summary.json"))["param_total_m"],
      "statem_baseline/state_m_seed0/summary.json param_total_m")
check("Sec. Two informative failures: the fold costs ~35 of 347 supervision signals", 347,
      sj["n_real_train_perts"], "ens_s5/summary.json n_real_train_perts (10% of 347 = 34.7)")
for k, v in [("val_frac", 0.15), ("bs", 256), ("wkdf_gamma", 1.0), ("wkdf_ratio", 2.0)]:
    check(f"Sec. Reproducibility: {k} = {v}", v, sj[k], "ens_s5/summary.json")
bsj = json.load(open(f"{RUNS}/{BASE[0]}/summary.json"))
for k, v in [("steps", 800000), ("eval_every", 1000), ("early_stop_patience", 200),
             ("early_stop_min_delta", 1e-4), ("early_stop_ema", 0.3), ("early_stop_min_steps", 120000),
             ("val_policy", "strict")]:
    check(f"Sec. Reproducibility: {k} = {v}", v if not isinstance(v, str) else None, bsj[k],
          f"{BASE[0]}/summary.json")
    if isinstance(v, str):
        ROWS[-1] = (ROWS[-1][0], v, str(bsj[k]), "MATCH" if bsj[k] == v else "MISMATCH", ROWS[-1][4])

# convergence (median best step 188k, 200k-step tail): recomputed from the 56 frozen-protocol runs of Table 2 by
# `rebuttal/analysis.py convergence` and checked in verify_E_camera_ready.py (E-CV0..E-CV3).

# --------------------------------------------------------------------------------------
# 10. Sec. Result -- fraction of the gap to the ceiling
# --------------------------------------------------------------------------------------
CEILING = 0.9451           # camera-ready: split-half on the arms' block, Spearman-Brown (results/constants.json)
check("Sec. Result: the K=5 ensemble closes 30% of the gap to the ceiling", 30,
      100 * (agg("ens_s5") - agg("kcurve/K1")) / (CEILING - agg("kcurve/K1")),
      "(0.9025 - 0.8847)/(0.9451 - 0.8847), with the ceiling taken as printed", tol=0.5)

# --------------------------------------------------------------------------------------
# 11. numbers with NO artifact on disk
# --------------------------------------------------------------------------------------
untraceable("metric noise ceiling 0.9471 (Sec. Result, Prop. cap discussion, Tab. budget)", "0.9471",
            "experiments/metric_ceiling_probe.py IS runnable here (all three inputs present) but it "
            "only print()s -- no --out, no json.dump -- so no saved output records the value. 0.9471 "
            "appears only as prose (B200_RUN_LOG.md:490) and as a hard-coded constant "
            "(paper/figures/make_figures.py:77). Its inputs, split-half 0.8174 and Spearman-Brown "
            "0.8976, appear on exactly one line in the whole repo. FIX: run the probe and commit "
            "its output -- this is the cheapest of the 20 to close")
untraceable("Tab. budget: 42 / 26 / 21 / 9 / 3 % error-budget shares (and the 26% in the "
            "abstract, introduction and conclusion)", "42/26/21/9/3",
            "no script and no artifact; prose only, B200_RUN_LOG.md sec.6d. The paper's own "
            "\\todo already withdraws the decomposition's calibration")
untraceable("Sec. baseline: 'rho=1 gives 72.73 and rho=2 gives 137.46 on one representative batch'",
            "72.73 / 137.46", "no committed script; prose only, B200_RUN_LOG.md sec.6n C6")
untraceable("Sec. baseline: the diagonal-Bures identity 'verified to 1.8e-15'", "1.8e-15",
            "no committed script; prose only, B200_RUN_LOG.md sec.6n C6 (the identity itself IS "
            "true -- this file reproduces it to 1.3e-18 in float64 -- but 1.8e-15 has no artifact)")
untraceable("Sec. Hygiene: re-scoring one checkpoint on a different block moves it by up to 0.0177",
            "0.0177", "no script and no artifact; prose only, B200_RUN_LOG.md sec.6n C1")
untraceable("Sec. Hygiene: resampling the control reference alone has sd 0.0052", "0.0052",
            "no script and no artifact; prose only")
untraceable("Prop. cap discussion: raising emitted cells 256 -> 1024 is worth +0.0026", "+0.0026",
            "no run with n_eval_cells=1024 exists under $SCD_RUNS; prose only, sec.6d")
untraceable("Sec. Snapshots / Prediction-space: SWA measured only +0.009", "+0.009",
            "no swa_frac>0 run under $SCD_RUNS. Source is EXPERIMENTS.md:16167, which "
            "EXPERIMENTS.md:16163/16172 labels an 80k ALLOW_SHORT SCREEN at n=3, NOT converged -- "
            "quoted in the paper alongside converged 800k on-box numbers without that caveat")
untraceable("Sec. Setting: the teacher's own 0.8472 on the same perturbations", "0.8472",
            "experiments/beyond_teacher_probe.py is runnable but prints only; the value is recorded "
            "as prose at design/beyond_teacher.md:59 and B200_RUN_LOG.md:490. No agg_results.csv")
untraceable("Sec. Matched parameters: capacity ladder 3.2M 0.886 / 5.2M 0.879 / 15.9M 0.884, "
            "and the derived +0.0185", "0.886 / 0.879 / 0.884",
            "the ladder itself is off-box (collaborating site), so its points have no artifact here. "
            "The camera-ready supplement adds the same-size comparison retrained on this machine under the "
            "frozen protocol (state_m 0.8689 / 0.8699, the K=5 pool +0.0337 / +0.0326; "
            "rebuttal/results/monolith.json, verify_E E-M*), superseding the earlier on-box attempt at "
            f"{np.mean([agg(f'statem_baseline/state_m_seed{s}') for s in range(3)]):.4f} (default LR 1e-3). "
            "NOTE 0.884 is the n=2 LR-1e-4 row; the n=3 LR-3e-4 row is 0.883")
untraceable("Sec. Protocol: 'four recorded cases of a short screen over-promising'", "four",
            "every primary record says THREE (EXPERIMENTS.md:16236, :16514, B200_RUN_LOG.md:66, :278, "
            "ONBOARDING.md:321); a fourth is identifiable (Huber) but is nowhere counted")
untraceable("Sec. Setting: baseline hierarchy -0.009 / 0.448 / 0.607 / 0.724 / 0.886",
            "-0.009 / 0.448 / 0.607 / 0.724 / 0.886",
            "off-box, EXPERIMENTS.md:15661-15674 (sec.corr-teacher-CONVERGED-2x2). No agg_results.csv "
            "on this box. The paper's '500k-step variant' caveat IS correct for THIS table "
            "(EXPERIMENTS.md:15662 says 500k backstop, patience 45) -- it is the capacity ladder that "
            "the same caveat mislabels")
untraceable("Sec. Setting: teacher 108.7M parameters", "108.7M", "no artifact on this box")
untraceable("Sec. Reading the table: Rao-Blackwell removes 49% of the mean leg's gradient noise",
            "49%", "prose only (m7_fewshot_distill.py:2060 comment); no artifact")
untraceable("Sec. Two informative failures: the shared offset is 36% of the student's systematic bias",
            "36%", "prose only, B200_RUN_LOG.md sec.6g; no artifact")
untraceable("Appendix: throughput 65 steps/s (baseline) and 30 steps/s (entropic OT), 9.8 GB/process",
            "65 / 30 / 9.8", "prose only, B200_RUN_LOG.md sec.1; no artifact")
untraceable("Appendix: the regenerate-then-score path reproduces a score to 3e-10", "3e-10",
            "prose only; _validate_regen reproduces seed 0 to 0.0e+00 in every printed digit, "
            "but no 3e-10 measurement is recorded")
untraceable("Sec. Cross-Domain: CIFAR-100 73.83 / 73.54 / 72.80, noise band ~0.5, anchor 76.37",
            "73.83 / 73.54 / 72.80 / 0.5 / 76.37",
            "EXPERIMENTS.md sec.6gz-combined-IMAGE prose only (SLURM jobs 257494/95/96, off-box). "
            "No log, csv or checkpoint on this disk; repos/WKD is absent so the 76.37 anchor is not "
            "re-derivable here. The fresh 6-seed run at $SCD_RUNS/imgkd is a wkdf-only "
            "ensemble replication that never trained a step (CIFAR data missing) -- it cannot produce "
            "73.54 or 72.80 even if completed")
_unscored_sk = [d for d in sorted(glob.glob(f"{RUNS}/beyondw_hpsweep/sinkhorn_g*"))
                if not glob.glob(f"{d}/celleval/**/agg_results.csv", recursive=True)]
_blur_dirs = [d for d in glob.glob(f"{RUNS}/*/*") if "blur" in os.path.basename(d)]
untraceable("Sec. Protocol: entropic OT's blur was validation-calibrated over {3,9,27} and its "
            "mixing weight over {0.1,0.3,1.0}", "{3,9,27} x {0.1,0.3,1.0}",
            f"blur: {len(_blur_dirs)} run directories at any blur other than the deployed 9 "
            f"(every launcher in b200/ hard-codes --sinkhorn_blur 9; blur 3/27 exist only as an "
            f"off-box n=1 60k-step screen, EXPERIMENTS.md:16505). "
            f"mixing weight: gamma=1.0 is scored (n=5), but all {len(_unscored_sk)} "
            f"sinkhorn_g0.1 / sinkhorn_g0.3 directories hold ONLY resume_*.pt -- no summary.json, "
            f"no celleval, NEVER SCORED. The tuning-parity argument is unsupported for the one arm "
            f"that loses decisively")
_ccc01 = [d for d in sorted(glob.glob(f"{RUNS}/edge_grid/ccc_g0.1_seed*"))
          if not glob.glob(f"{d}/celleval/**/agg_results.csv", recursive=True)]
_ccc003 = [d for d in sorted(glob.glob(f"{RUNS}/edge_grid/ccc_g0.03_seed*"))
           if not glob.glob(f"{d}/celleval/**/agg_results.csv", recursive=True)]
untraceable("Sec. Protocol: concordance swept over seven leg weights {0.03,...,30} and four "
            "accuracy exponents {0.25,0.5,0.75,1.0}", "7 x 4 grid",
            f"all seven leg weights and all four exponents have run directories, but "
            f"{len(_ccc01)}/3 gamma=0.1 runs and {len(_ccc003)}/3 gamma=0.03 runs were never "
            f"scored, and the 0.25 / 0.75 exponents are n=1 (seed 0 only). Only gamma=0.3 (n=5) "
            f"and exponent 0.5 (n=5 in the camera-ready) carry the advertised sample size")
untraceable("Sec. Cross-Domain: the CIFAR numbers are best_acc, which the repo pre-registers "
            "against", "73.83 / 73.54 / 72.80",
            "EXPERIMENTS.md:11721 pre-registers 'Report FINAL-EPOCH, never best_acc -- optimistic "
            "by ~+0.55 ... Using it would fabricate ~half a point per arm', and "
            "design/combined_wkdf_shape.md:349 pre-registers an INVALIDATION clause (the in-shim "
            "WKD-F arm must land within ~0.5 of 76.77) that the measured 73.83 misses by 2.94")

# --------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------
w = max(len(r[0]) for r in ROWS) + 2
print()
print(f"{'number as printed in main.tex':<{w}} {'printed':>22} {'recomputed':>26}  verdict")
print("-" * (w + 60))
for label, printed, got, verdict, _src in ROWS:
    print(f"{label:<{w}} {printed:>22} {got:>26}  {verdict}")

print()
print("-" * 110)
print("SOURCE FOR EVERY ROW ABOVE")
print("-" * 110)
for label, _p, _g, _v, src in ROWS:
    print(f"  {label}\n      <- {src}")

n_mis = sum(1 for r in ROWS if r[3] == "MISMATCH")
n_mat = sum(1 for r in ROWS if r[3] == "MATCH")
print()
print("=" * 110)
print(f"TRACEABLE: {n_mat} MATCH, {n_mis} MISMATCH, out of {len(ROWS)} checked")
if n_mis:
    print("\nMISMATCHES:")
    for label, printed, got, verdict, src in ROWS:
        if verdict == "MISMATCH":
            print(f"  * {label}\n      printed {printed}   recomputed {got}\n      <- {src}")
print()
print(f"UNTRACEABLE (no artifact on disk): {len(UNTRACEABLE)}")
for label, printed, why in UNTRACEABLE:
    print(f"  * {label} = {printed}\n      {why}")
print()
print(f"RETIRED AT CAMERA-READY (the statement was revised; not counted): {len(RETIRED_ROWS)}")
for label, why in RETIRED_ROWS:
    print(f"  * {label}\n      {why}")
print("=" * 110)

sys.exit(1 if (n_mis or UNTRACEABLE) else 0)
