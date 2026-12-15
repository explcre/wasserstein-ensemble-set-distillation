#!/usr/bin/env python
"""ROUND E -- the numbers the camera-ready revision added or changed, checked against the artifacts they come from.

Rounds A-D were written against the manuscript as submitted; the checks of theirs that the revision overtook are
retired there (each names its replacement here). This round reads the rebuttal-phase outputs that ship with the
release (`rebuttal/results/*.json`, `rebuttal/cifar_e12/*.json`) and compares every revised number in the main paper
and the supplement with its printed value, at the printed precision:

  Table 2 (all arms at n=5, Eq. (19), sliced W, shape residual)    Table S1 (per-seed values, consistency with Table 2)
  Table S2 and the per-arm per-perturbation intervals              the per-metric interval table
  Table S5 (pooling helps every loss)                              Proposition 3 measured (distinct cells)
  Propositions 4-5 measured (the 26.4% share and its intervals)    matched-count factorial control
  Eq. (19) on members and pools; Systema reference                 E15 matched-parameter monolith; E16 drug classes
  OT pools; image-bed pool distillation (E12/E14); measured cost

With $SCD_REB_OUT set to the emissions of rebuttal/run_tasks.sh, part 2 also recomputes Table S1 and Table 2 from the
evaluator's own per-run output, so the JSON is not taken on trust.

    $SCD_PYTHON verify/verify_E_camera_ready.py [-v]

Exit 0 iff every check that has its artifact PASSES. Nothing here writes to the repository.
"""
from __future__ import annotations

import json
import math
import os
import sys

REPO = os.environ.get("SCD_REPO") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(REPO, "rebuttal", "results")
E12 = os.path.join(REPO, "rebuttal", "cifar_e12")
REB_OUT = os.environ.get("SCD_REB_OUT") or os.path.join(os.environ.get("SCD_RUNS", "runs"), "rebuttal_out")
VERBOSE = "-v" in sys.argv

_PASS, _FAIL, _SKIP = [], [], []


def chk(cid, desc, ok, got=None, want=None):
    (_PASS if ok else _FAIL).append((cid, desc, got, want))
    if VERBOSE or not ok:
        print(f"  [{'PASS' if ok else 'FAIL'}] {cid}: {desc}" + (f"   got={got!r} want={want!r}" if got is not None else ""))


def skip(cid, desc, why):
    _SKIP.append((cid, desc, why))
    print(f"  [SKIP] {cid}: {desc} ({why})")


def fmt(x, dp):
    return f"{float(x):+.{dp}f}"


def num(cid, desc, value, printed, dp):
    """`value` rounds to the printed number at the printed number of decimals."""
    chk(cid, desc, fmt(value, dp) == fmt(printed, dp), round(float(value), dp + 3), printed)


def ci(cid, desc, pair, printed, dp=4):
    chk(cid, desc, all(fmt(a, dp) == fmt(b, dp) for a, b in zip(pair, printed)),
        [round(float(v), dp + 3) for v in pair], list(printed))


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def t_sf(t, df):
    from scipy import stats
    return float(stats.t.sf(abs(t), df))


# Table 2 / Table S2 rows: (key in arms.json, label, n, delta, CI, S2: t, improved, Bonferroni p, per-pert CI)
ARMS = [
    ("Concordance g0.3", "Concordance gamma=0.3", 5, +0.0015, (-0.0043, +0.0073), 2.5, 46, "0.123", (+0.0003, +0.0027)),
    ("MMD calibrated bw", "MMD, calibrated bw", 5, -0.0005, (-0.0076, +0.0066), -0.6, 28, "1.000", (-0.0022, +0.0012)),
    ("MMD default bw", "MMD, default bw", 5, -0.0036, (-0.0168, +0.0097), -3.7, 25, "0.004", (-0.0055, -0.0016)),
    ("Leg-ratio rho=4", "Leg-ratio rho=4", 5, -0.0008, (-0.0065, +0.0050), -0.9, 35, "1.000", (-0.0024, +0.0009)),
    ("Concordance Cb^0.5", "Concordance C_b^0.5", 5, -0.0037, (-0.0074, -0.0001), -2.8, 22, "0.051", (-0.0064, -0.0011)),
    ("Rao-Blackwell", "Rao-Blackwell target", 5, -0.0029, (-0.0123, +0.0065), -2.4, 29, "0.165", (-0.0053, -0.0005)),
    ("Offset calibration (fold only)", "Calibration fold only", 5, -0.0060, (-0.0102, -0.0017), -6.4, 9, "<0.001",
     (-0.0078, -0.0041)),
    ("Entropic OT", "Entropic OT", 5, -0.0143, (-0.0218, -0.0069), -13.6, 1, "<0.001", (-0.0165, -0.0122)),
    ("Sliced-W (centred), frozen protocol", "Sliced W (centred)", 5, -0.0317, (-0.0731, +0.0096), -20.3, 0, "<0.001",
     (-0.0349, -0.0286)),
    ("Shape residual (standardized), frozen protocol", "Shape residual", 5, -0.0194, (-0.0265, -0.0123), -17.8, 0,
     "<0.001", (-0.0216, -0.0172)),
    ("Offset calibration (Eq.19 applied)", "Offset calibration, Eq. (19)", 5, +0.0145, (+0.0102, +0.0188), 12.1, 67,
     None, (+0.0121, +0.0169)),
]
PRESPECIFIED = 8          # the first eight rows; the two shape arms were added in revision (m = 10 for them)

# Table S1, supplement: per-seed pearson_delta (seeds 0-4) and the arm tag the rebuttal re-emitted it under.
TABLE_S1 = {
    "base": [0.8847, 0.8902, 0.8843, 0.8974, 0.8847],
    "ccc03": [0.8802, 0.8893, 0.8874, 0.8991, 0.8928],
    "mmdbw3": [0.8766, 0.8919, 0.8884, 0.8925, 0.8893],
    "mmddef": [0.8635, 0.8867, 0.8871, 0.8948, 0.8913],
    "ratio4": [0.8772, 0.8896, 0.8819, 0.8991, 0.8896],
    "rb": [0.8689, 0.8890, 0.8857, 0.8952, 0.8881],
    "cccCb05": [0.8784, 0.8872, 0.8813, 0.8905, 0.8851],
    "calib": [0.8774, 0.8795, 0.8800, 0.8959, 0.8786],
    "sinkhorn": [0.8633, 0.8762, 0.8706, 0.8800, 0.8794],
    "shapeC": [0.8647, 0.8714, 0.8715, 0.8812, 0.7936],
    "shapeS": [0.8647, 0.8742, 0.8596, 0.8725, 0.8731],
    "calibEq19": [0.8977, 0.9018, 0.9005, 0.9092, 0.9044],
}
TAG2ARM = {"ccc03": "Concordance g0.3", "mmdbw3": "MMD calibrated bw", "mmddef": "MMD default bw",
           "ratio4": "Leg-ratio rho=4", "rb": "Rao-Blackwell", "cccCb05": "Concordance Cb^0.5",
           "calib": "Offset calibration (fold only)", "sinkhorn": "Entropic OT",
           "shapeC": "Sliced-W (centred), frozen protocol", "shapeS": "Shape residual (standardized), frozen protocol",
           "calibEq19": "Offset calibration (Eq.19 applied)"}


def part1_json():
    print("\n=== PART 1: camera-ready numbers vs the shipped rebuttal results ===")
    from scipy import stats
    conv, rep = load(os.path.join(RES, "convergence.json")), load(os.path.join(RES, "check.json"))
    if conv is None or rep is None:
        skip("E-CV*", "convergence and reimplementation checks", "convergence.json / check.json missing")
    else:
        chk("E-CV0", "supplement: the Table 2 convergence medians cover 56 runs", conv["n_runs"] == 56, conv["n_runs"], 56)
        num("E-CV1", "main/supplement: median best-validation step 188k", conv["median_best_step"] / 1000, 188, 0)
        num("E-CV2", "main: the same median taken per arm", conv["median_of_per_arm_median_best"] / 1000, 188, 0)
        num("E-CV3", "main/supplement: the median run stops 200k later", conv["median_tail"] / 1000, 200, 0)
        dev = {k: v for k, v in rep["max_abs_diff_per_emission"].items() if not k.startswith("bary_")}
        chk("E-CK", "supplement: pearson_delta reimplementation within 4e-7 on every emission but the barycenter's",
            max(dev.values()) < 4e-7, (len(dev), max(dev.values())), "< 4e-7")
    arms = load(os.path.join(RES, "arms.json"))
    if arms is None:
        skip("E-T2*", "Table 2 / S1 / S2", "rebuttal/results/arms.json missing")
    else:
        for i, (key, lab, n, d, c, t, imp, pbon, cpp) in enumerate(ARMS):
            a = arms[key]
            sl, pp = a["seed_level"], a["per_perturbation_seed_averaged"]
            chk(f"E-T2n[{lab}]", "main Table 2: n", len(a["seeds"]) == n, len(a["seeds"]), n)
            num(f"E-T2d[{lab}]", "main Table 2: Delta", sl["diff"], d, 4)
            ci(f"E-T2c[{lab}]", "main Table 2: 95% t interval on n-1 df", sl["ci"], c)
            num(f"E-S2t[{lab}]", "Table S2: per-perturbation t (69 df)", pp["t"], t, 1)
            chk(f"E-S2i[{lab}]", "Table S2: perturbations improved /70", (pp["n_improved"], pp["n"]) == (imp, 70),
                (pp["n_improved"], pp["n"]), (imp, 70))
            ci(f"E-S2c[{lab}]", "supplement per-arm table: per-perturbation 95% CI", pp["ci"], cpp)
            if pbon is not None:
                m = PRESPECIFIED if i < PRESPECIFIED else 10
                p = min(1.0, m * 2 * t_sf(pp["t"], pp["df"]))
                ok = p < 0.001 if pbon == "<0.001" else f"{p:.3f}" == pbon
                chk(f"E-S2p[{lab}]", f"Table S2: Bonferroni-adjusted two-sided p (m={m})", ok, round(p, 5), pbon)
        loss_side = [arms[k] for k, *_ in ARMS[:PRESPECIFIED]]
        num("E-T2u", "main: no loss change is consistent with more than +0.010 (largest upper limit, 8 arms)",
            max(a["seed_level"]["ci"][1] for a in loss_side), 0.010, 3)
        bs = max(a["seed_level"]["diff"] + stats.t.ppf(1 - 0.05 / (2 * PRESPECIFIED), len(a["seeds"]) - 1)
                 * a["seed_level"]["se"] for a in loss_side)
        num("E-T2b", "main: Bonferroni (m=8) upper limit on the seed-paired footing is +0.022", bs, 0.022, 3)
        bp = max(a["per_perturbation_seed_averaged"]["diff"] + stats.t.ppf(1 - 0.05 / (2 * PRESPECIFIED), 69)
                 * a["per_perturbation_seed_averaged"]["se"] for a in loss_side)
        num("E-T2q", "main/supplement: Bonferroni (m=8) upper limit paired over perturbations is +0.003", bp, 0.003, 3)
        ot = arms["Entropic OT"]["seed_level"]
        p_ot = 2 * t_sf(ot["diff"] / ot["se"], 4)
        num("E-T2p", "main Table 2 caption: entropic OT p = 0.0058", p_ot, 0.0058, 4)
        num("E-T2pa", "main Table 2 caption: adjusted over the eight pre-specified arms 0.047 (< 0.05)", 8 * p_ot, 0.047, 3)
        ses = [a["seed_level"]["se"] for a in loss_side]
        num("E-SE1", "checklist: smallest seed-paired se over the eight pre-specified arms 0.0013", min(ses), 0.0013, 4)
        num("E-SE2", "checklist: largest seed-paired se over the eight pre-specified arms 0.0048", max(ses), 0.0048, 4)
        chk("E-T2pb", "main Table 2 caption: only entropic OT remains significant after Bonferroni (m=8)",
            [k for k, *_ in ARMS[:PRESPECIFIED]
             if 8 * 2 * t_sf(arms[k]["seed_level"]["diff"] / arms[k]["seed_level"]["se"], 4) < 0.05] == ["Entropic OT"])
        for tag, row in TABLE_S1.items():
            if tag == "base":
                rep = arms["reproduction"]
                chk("E-S1[base]", "Table S1 baseline row = the re-emitted baseline, seeds 0-4",
                    all(fmt(rep[f"base_s{s}"], 4) == fmt(row[s], 4) for s in range(5)),
                    [round(rep[f"base_s{s}"], 4) for s in range(5)], row)
                continue
            d = sum(r - b for r, b in zip(row, TABLE_S1["base"])) / 5
            chk(f"E-S1[{tag}]", "Table S1 row minus baseline row averages to the Table 2 Delta (4-dp rounding)",
                abs(d - arms[TAG2ARM[tag]]["seed_level"]["diff"]) <= 1e-4, round(d, 5),
                round(arms[TAG2ARM[tag]]["seed_level"]["diff"], 5))
        for key, (d, c) in {"Entropic OT, blur 3": (-0.0362, None), "Entropic OT, blur 27": (-0.0030, (-0.0110, +0.0050))}.items():
            num(f"E-OTb[{key}]", "supplement/main: entropic-OT blur sweep, n=3", arms[key]["seed_level"]["diff"], d, 4)
            if c:
                ci(f"E-OTc[{key}]", "supplement: blur-27 interval", arms[key]["seed_level"]["ci"], c)
        for key, v in (("Sliced-W (centred), frozen protocol", 0.185), ("Shape residual (standardized), frozen protocol", 0.189),
                       ("Entropic OT", 0.180)):
            num(f"E-ED[{key}]", "supplement: seed-paired gain in the energy-distance correlation",
                arms[key]["all_metrics_seed_paired"]["pearson_edistance"]["diff"], v, 3)
        am = arms["Entropic OT"]["all_metrics_seed_paired"]
        num("E-OTde1", "supplement: entropic OT loses precision@100 by 0.156", am["precision_at_100"]["diff"], -0.156, 3)
        num("E-OTde2", "supplement: entropic OT loses ROC-AUC by 0.115", am["roc_auc"]["diff"], -0.115, 3)

    sec = load(os.path.join(RES, "secondary.json"))
    if sec is None:
        skip("E-PM*", "per-metric intervals", "secondary.json missing")
    else:
        pm = {"pearson_delta": (+0.0243, (+0.0218, +0.0267)), "mse": (-0.0001, (-0.0001, -0.0001)),
              "mae": (-0.0009, (-0.0010, -0.0009)), "mse_delta": (-0.0001, (-0.0001, -0.0001)),
              "mae_delta": (-0.0009, (-0.0010, -0.0009)), "discrimination_score_l1": (+0.0041, (+0.0021, +0.0061)),
              "discrimination_score_l2": (+0.0027, (+0.0012, +0.0042)),
              "discrimination_score_cosine": (+0.0048, (+0.0023, +0.0073)),
              "overlap_at_100": (+0.1071, (+0.0746, +0.1396)), "precision_at_100": (+0.1400, (+0.1087, +0.1713)),
              "de_direction_match": (+0.0054, (+0.0028, +0.0080)), "de_spearman_lfc_sig": (+0.0318, (+0.0252, +0.0384)),
              "de_sig_genes_recall": (+0.2734, (+0.2511, +0.2957)), "pr_auc": (+0.1122, (+0.1009, +0.1234)),
              "roc_auc": (+0.0377, (+0.0292, +0.0463))}
        for m, (d, c) in pm.items():
            r = sec[m]["pool_minus_its_members"]
            num(f"E-PMd[{m}]", "supplement per-metric table: K=5 pool minus its five members", r["diff"], d, 4)
            ci(f"E-PMc[{m}]", "supplement per-metric table: 95% CI over 70 perturbations", r["ci"], c)
        r = sec["pearson_delta"]["pool_minus_seed0"]
        num("E-PMp", "supplement per-arm table: prediction pool K=5 vs seed 0, +0.0179", r["diff"], 0.0179, 4)
        ci("E-PMpc", "supplement per-arm table: pool interval", r["ci"], (+0.0152, +0.0205))
        num("E-PMpt", "supplement per-arm table: pool t = 13.6", r["t"], 13.6, 1)
        r = sec["discrimination_score_l1"]["pool_minus_seed0"]
        num("E-SEC1", "supplement: discrimination l1 vs seed 0, -0.0035", r["diff"], -0.0035, 4)
        ci("E-SEC1c", "supplement: its interval [-0.011,+0.004]", r["ci"], (-0.011, +0.004), 3)
        num("E-SEC2", "supplement: energy distance, pool over its own members +0.002",
            sec["pearson_edistance"]["pool_minus_its_members"]["diff"], 0.002, 3)
        num("E-SEC3", "supplement: energy distance, pool over seed 0 +0.066",
            sec["pearson_edistance"]["pool_minus_seed0"]["diff"], 0.066, 3)
    dis = load(os.path.join(RES, "distrib.json"))
    if dis:
        num("E-SEC4", "supplement: unbiased energy distance, single member 1.75", dis["single_s0"]["energy_distance_20perts"], 1.75, 2)
        num("E-SEC5", "supplement: unbiased energy distance, entropic OT 0.02", dis["arm_sinkhorn_s0"]["energy_distance_20perts"], 0.02, 2)

    ap = load(os.path.join(RES, "arm_pools.json"))
    if ap is None:
        skip("E-S5*", "Table S5", "arm_pools.json missing")
    else:
        s5 = {"Baseline (WKD-F)": (0.8783, 0.9025, 0.0243, 19.8, 0.707, 0.709),
              "Concordance g0.3": (0.8756, 0.9011, 0.0255, 19.3, 0.693, 0.705),
              "MMD calibrated bw": (0.8782, 0.9042, 0.0260, 18.9, 0.691, 0.697),
              "MMD default bw": (0.8731, 0.9000, 0.0269, 18.1, 0.755, 0.767),
              "Leg-ratio rho=4": (0.8769, 0.9006, 0.0237, 20.1, 0.680, 0.689),
              "Concordance Cb^0.5": (0.8756, 0.9020, 0.0263, 19.1, 0.705, 0.715),
              "Rao-Blackwell": (0.8761, 0.8985, 0.0224, 19.2, 0.721, 0.738),
              "Entropic OT": (0.8612, 0.8950, 0.0338, 20.9, 0.902, 0.910),
              "Sliced-W (centred)": (0.8445, 0.8947, 0.0502, 22.4, 0.905, 0.912),
              "Shape residual (standardized)": (0.8551, 0.8934, 0.0383, 20.3, 0.911, 0.915)}
        for k, (mem, pool, g, t, e0, e1) in s5.items():
            r = ap[k]
            got = (fmt(r["member_mean"], 4), fmt(r["pool_K5"], 4), fmt(r["pool_vs_mean_member"]["diff"], 4),
                   fmt(r["pool_vs_mean_member"]["t"], 1), r["pool_vs_mean_member"]["n_improved"],
                   fmt(r["edistance_member_mean"], 3), fmt(r["edistance_pool_K5"], 3))
            want = (fmt(mem, 4), fmt(pool, 4), fmt(g, 4), fmt(t, 1), 70, fmt(e0, 3), fmt(e1, 3))
            chk(f"E-S5[{k}]", "Table S5 row: members, pool, gain, t, 70/70, energy distance member -> pool",
                got == want, got, want)
        worst = max(r["check_members_vs_celleval"] for k, r in ap.items() if k != "regression_max_abs_diff")
        chk("E-S5m", "Table S5 caption: each member alone matches its score inside the pool to 4e-7", worst < 4e-7,
            worst, "< 4e-7")
        chk("E-S5r", "Table S5 caption: the two re-emitted controls reproduce exactly",
            max(ap["regression_max_abs_diff"].values()) == 0.0, ap["regression_max_abs_diff"], 0.0)
        gains = [r["pool_vs_mean_member"] for k, r in ap.items() if k != "regression_max_abs_diff"]
        chk("E-S5g", "supplement: every arm's pool beats its members by +0.0224 to +0.0502, t >= 18.1",
            (fmt(min(g["diff"] for g in gains), 4), fmt(max(g["diff"] for g in gains), 4),
             fmt(min(g["t"] for g in gains), 1)) == ("+0.0224", "+0.0502", "+18.1"))
        b = ap["MMD calibrated bw"]["pool_vs_baseline_pool"]
        others = [r["pool_vs_baseline_pool"]["diff"] for k, r in ap.items()
                  if k not in ("regression_max_abs_diff", "Baseline (WKD-F)")]
        chk("E-S5b", "supplement: no arm's pool beats the baseline pool; closest calibrated MMD +0.0016 [-0.0002,+0.0035]",
            fmt(b["diff"], 4) == "+0.0016" and [fmt(x, 4) for x in b["ci"]] == ["-0.0002", "+0.0035"]
            and max(others) == b["diff"] and b["ci"][0] < 0, (b["diff"], b["ci"]), (0.0016, [-0.0002, 0.0035]))
        num("E-OTp1", "supplement: the OT pool's energy distance 0.910", ap["Entropic OT"]["edistance_pool_K5"], 0.910, 3)
        num("E-OTp2", "supplement: the baseline pool's 0.709", ap["Baseline (WKD-F)"]["edistance_pool_K5"], 0.709, 3)

    otp = load(os.path.join(RES, "ot_pools.json"))
    if otp:
        pp = otp["paired_pearson_delta"]["pool3_ot27-pool3_base"]
        num("E-OTq", "supplement: K=3 OT (blur 27) pool vs K=3 baseline pool +0.0008", pp["diff"], 0.0008, 4)
        ci("E-OTqc", "supplement: its interval", pp["ci"], (-0.0013, +0.0029))
        num("E-OTe1", "supplement: energy distance 0.852 (OT27 pool)", otp["OT27 pool K3"]["pearson_edistance"], 0.852, 3)
        num("E-OTe2", "supplement: against 0.694 (baseline K=3 pool)", otp["base pool K3"]["pearson_edistance"], 0.694, 3)
        num("E-OTe3", "supplement: precision@100 0.225 (OT27 pool)", otp["OT27 pool K3"]["precision_at_100"], 0.225, 3)
        num("E-OTe4", "supplement: against 0.269 (baseline K=3 pool)", otp["base pool K3"]["precision_at_100"], 0.269, 3)
        num("E-OTmix", "supplement: mixed pool of five baseline and five OT members 0.9034",
            otp["mixed pool K10"]["pearson_delta"], 0.9034, 4)

    ns256, ns200 = load(os.path.join(RES, "nsweep_S256.json")), load(os.path.join(RES, "nsweep_S200.json"))
    if ns256 and ns200:
        num("E-P3a", "Prop. 3 measured: cap E||z||^2/(2||Delta||^2) at 256-cell blocks 0.0064", ns256["cap_at_S"], 0.0064, 4)
        ci("E-P3b", "its perturbation-bootstrap interval", ns256["cap_ci"], (0.0058, 0.0071))
        num("E-P3c", "extrapolated n->inf gain 0.0068", ns256["fit_gain_S_to_inf"], 0.0068, 4)
        ci("E-P3d", "its interval", ns256["fit_gain_ci"], (0.0061, 0.0075))
        num("E-P3e", "at 200-cell blocks: extrapolated gain 0.0074", ns200["fit_gain_S_to_inf"], 0.0074, 4)
        num("E-P3f", "at 200-cell blocks: cap 0.0074", ns200["cap_at_S"], 0.0074, 4)
        num("E-P3g", "observed 200->1000 gain 0.0057", ns200["observed_gain_S_to_max"], 0.0057, 4)
        num("E-P3h", "predicted (projected term x (1-1/5)) 0.0058", ns200["predicted_gain_S_to_max"], 0.0058, 4)
        num("E-P3i", "projected term at 256-cell blocks 0.0063", ns256["cap_at_S_projected"], 0.0063, 4)
        num("E-P3j", "projected term at 200-cell blocks 0.0072", ns200["cap_at_S_projected"], 0.0072, 4)
        chk("E-P3k", "Proposition 3: the extrapolated gain does not exceed the cap beyond sampling error",
            ns256["gain_minus_cap_ci"][0] <= 0 and ns200["gain_minus_cap_ci"][0] <= 0,
            (ns256["gain_minus_cap_ci"], ns200["gain_minus_cap_ci"]), "lower limits <= 0")

    fac = load(os.path.join(RES, "factorial.json"))
    if fac:
        a, b = fac["members_0-4"], fac["members_5-9"]
        num("E-F1", "supplement: one checkpoint, 1000 distinct cells vs its 200: +0.0036", a["distinct_cells_vs_single"]["diff"], 0.0036, 4)
        num("E-F2", "... and +0.0074 (the other pool's members)", b["distinct_cells_vs_single"]["diff"], 0.0074, 4)
        num("E-F3", "five checkpoints beat the distinct-cell control by +0.0217", a["pool_vs_distinct_cells_control"]["diff"], 0.0217, 4)
        num("E-F4", "... and +0.0216", b["pool_vs_distinct_cells_control"]["diff"], 0.0216, 4)
        chk("E-F5", "t = 19.4 and 18.4, 70/70",
            (fmt(a["pool_vs_distinct_cells_control"]["t"], 1), fmt(b["pool_vs_distinct_cells_control"]["t"], 1),
             a["pool_vs_distinct_cells_control"]["n_improved"], b["pool_vs_distinct_cells_control"]["n_improved"])
            == ("+19.4", "+18.4", 70, 70))

    amb, part = load(os.path.join(RES, "ambiguity.json")), load(os.path.join(RES, "kcurve_partitions.json"))
    if amb and part:
        num("E-P45a", "Props 4-5 measured: fit-free averageable share 26.4%", 100 * amb["share_scaled"], 26.4, 1)
        num("E-P45b", "28.5% on the quadratic scale", 100 * amb["share_quadratic"], 28.5, 1)
        num("E-P45c", "measured second-order factor 0.93", amb["exact_over_quadratic"], 0.93, 2)
        ci("E-P45d", "quadratic-scale perturbation bootstrap [27.5,29.4]%", [100 * x for x in amb["share_ci_pert_bootstrap"]],
           (27.5, 29.4), 1)
        ci("E-P45e", "times the factor: [25.5,27.3]%", [100 * x * amb["exact_over_quadratic"] for x in amb["share_ci_pert_bootstrap"]],
           (25.5, 27.3), 1)
        num("E-P45f", "member-jackknife standard error 1.0 points", 100 * amb["share_member_jackknife_se"], 1.0, 1)
        ci("E-P45g", "(5) refitted over 400 random disjoint re-partitions: [25.1,28.3]%",
           [100 * x for x in part["share_ci_2.5_97.5"]], (25.1, 28.3), 1)
        chk("E-P45h", "400 re-partitions", part["n_resamples"] == 400, part["n_resamples"], 400)
        num("E-P45i", "against 26.4% from the fit of (5): c_inf 0.0926, v 0.0332", 100 * 0.0332 / (0.0926 + 0.0332), 26.4, 1)
        pg = amb["pools_of_5"]
        chk("E-P45j", "the identity predicts both disjoint K=5 pools' gains to within 7%",
            all(abs(1 - p["ratio"]) <= 0.075 for p in pg), [round(p["ratio"], 3) for p in pg], "within 7%")
        chk("E-P45k", "per-perturbation correlations 0.92 and 0.94",
            sorted(fmt(p["per_pert_corr"], 2) for p in pg) == ["+0.92", "+0.94"], [p["per_pert_corr"] for p in pg])
        sp = amb["gain_spearman_with"]
        chk("E-P45l", "gains rank with disagreement (0.91), member deficit (0.88), effect size (-0.85)",
            (fmt(sp["member_disagreement_v_p"], 2), fmt(sp["mean_member_deficit"], 2), fmt(sp["effect_size_norm_Delta_c"], 2))
            == ("+0.91", "+0.88", "-0.85"), sp)

    moa = load(os.path.join(RES, "moa.json"))
    if moa:
        chk("E-MoA1", "E16: the 70 evaluation perturbations are 70 drugs", (moa["n_perturbations"], moa["n_drugs"]) == (70, 70))
        for lvl, n_cls, p in (("moa-broad", 3, 0.45), ("moa-fine", 17, 0.97)):
            m = moa[lvl]
            chk(f"E-MoA[{lvl}]", f"E16: all {n_cls} classes improve on every perturbation", m["n_classes"] == n_cls
                and m["classes_all_improved"] == n_cls, (m["n_classes"], m["classes_all_improved"]), n_cls)
            num(f"E-MoAp[{lvl}]", "E16: Kruskal-Wallis p", m["kruskal_wallis_vs_mean_member"]["p"], p, 2)

    mono = load(os.path.join(RES, "monolith.json"))
    if mono:
        a, b = mono["state_m_lr1e-4"], mono["state_m_lr3e-4"]
        num("E-M1", "E15: state_m (lr 1e-4) scores 0.8689", a["mean"], 0.8689, 4)
        num("E-M2", "E15: state_m (lr 3e-4) scores 0.8699", b["mean"], 0.8699, 4)
        num("E-M3", "E15: the average state_xs member on that block 0.8783", mono["state_xs_member_mean"], 0.8783, 4)
        num("E-M4", "E15: K=5 pool beats state_m by +0.0337", a["pool_minus_state_m"]["diff"], 0.0337, 4)
        num("E-M5", "E15: ... and +0.0326", b["pool_minus_state_m"]["diff"], 0.0326, 4)
        chk("E-M6", "E15: t = 13.6 and 12.7, 70/70 each",
            (fmt(a["pool_minus_state_m"]["t"], 1), fmt(b["pool_minus_state_m"]["t"], 1), a["pool_minus_state_m"]["n_improved"],
             b["pool_minus_state_m"]["n_improved"]) == ("+13.6", "+12.7", 70, 70))
        best = max((a, b), key=lambda r: max(r["per_seed"]))
        num("E-M7", "E15: +0.0236 over the best of the six runs", best["pool_minus_best_state_m"]["diff"], 0.0236, 4)
        chk("E-M8", "E15: ... on 66/70", best["pool_minus_best_state_m"]["n_improved"] == 66,
            best["pool_minus_best_state_m"]["n_improved"], 66)

    pc, sy = load(os.path.join(RES, "pool_calib.json")), load(os.path.join(RES, "systema.json"))
    if pc:
        num("E-C1", "Eq. (19): calibrated K=3 pool scores 0.9087", pc["scores"]["pool3_calib_Eq19"], 0.9087, 4)
        num("E-C2", "... +0.0093 over a K=3 pool of baseline members", pc["pool3_calib_Eq19-pool3_base"]["diff"], 0.0093, 4)
        num("E-C3", "... t = 9.2", pc["pool3_calib_Eq19-pool3_base"]["t"], 9.2, 1)
        num("E-C4", "... +0.0139 over the same three members uncorrected", pc["pool3_calib_Eq19-pool3_calib_fold"]["diff"], 0.0139, 4)
        k5 = pc["K5"]["pool5_calib_Eq19-fac_K5_S256_B1"]
        num("E-C5", "calibrated K=5 pool +0.0094 over the uncalibrated pool", k5["diff"], 0.0094, 4)
        ci("E-C6", "... interval", k5["ci"], (0.0077, 0.0111))
        chk("E-C7", "... t = 11.0, 64/70", (fmt(k5["t"], 1), k5["n_improved"]) == ("+11.0", 64), (k5["t"], k5["n_improved"]))
        if mono:                                    # same 70 perturbations, so pool score + paired gain = its score
            num("E-C8", "the calibrated K=5 pool scores 0.9120", mono["pool_K5_state_xs"] + k5["diff"], 0.9120, 4)
            num("E-C9", "against 0.9025 uncalibrated", mono["pool_K5_state_xs"], 0.9025, 4)
    if sy:
        r = sy["pool_K5_vs_single_s0"]
        num("E-Y1", "Systema, common reference: pool vs seed 0 +0.045", r["common"]["diff"], 0.045, 3)
        ci("E-Y2", "... [+0.037,+0.054]", r["common"]["ci"], (0.037, 0.054), 3)
        num("E-Y3", "own reference +0.032", r["own"]["diff"], 0.032, 3)
        ci("E-Y4", "... [+0.025,+0.040]", r["own"]["ci"], (0.025, 0.040), 3)
        chk("E-Y5", "... t = 8.8, 64/70", (fmt(r["own"]["t"], 1), r["own"]["n_improved"]) == ("+8.8", 64))
        r = sy["eq19_vs_base_5seeds"]
        num("E-Y6", "Eq. (19), common reference +0.034", r["common"]["diff"], 0.034, 3)
        ci("E-Y7", "... [+0.027,+0.042]", r["common"]["ci"], (0.027, 0.042), 3)
        num("E-Y8", "Eq. (19), own reference ties +0.0027", r["own"]["diff"], 0.0027, 4)
        ci("E-Y9", "... [-0.0029,+0.0083]", r["own"]["ci"], (-0.0029, 0.0083))
        r = sy["calibrated_pool_K5_vs_pool_K5"]["own"]
        num("E-Y10", "calibrated pool over uncalibrated pool, own reference +0.0047", r["diff"], 0.0047, 4)
        ci("E-Y11", "... [-0.0007,+0.0100]", r["ci"], (-0.0007, 0.0100))
        chk("E-Y12", "every emission matched to its cell-eval score to <= 3e-7", sy["check_max_abs_vs_celleval"] <= 3e-7,
            sy["check_max_abs_vs_celleval"], "<= 3e-7")

    ce = load(os.path.join(RES, "cifar_e12.json"))
    if ce:
        mean = lambda v: sum(v) / len(v)                                  # noqa: E731
        num("E-I1", "pool distillation, image bed: WKD-F 76.10 (n=3)", mean(ce["A_wkdf"]), 76.10, 2)
        num("E-I2", "WKD-LF with the single teacher 76.63", mean(ce["B_wkdlf_single"]), 76.63, 2)
        num("E-I3", "WKD-LF with the pool's mean logits 76.70", mean(ce["C_wkdlf_pool"]), 76.70, 2)
        chk("E-I4", "the pool as a logit target ties the single teacher: +0.07 +- 0.20",
            (fmt(ce["C_minus_B"]["diff"], 2), f"{ce['C_minus_B']['se']:.2f}") == ("+0.07", "0.20"))
    k6 = load(os.path.join(E12, "pool_wkdlf_k6.json"))
    if k6:
        m = k6["members"]
        mu = sum(m) / len(m)
        sd = math.sqrt(sum((x - mu) ** 2 for x in m) / (len(m) - 1))
        chk("E-I5", "six WKD-LF students 76.48 +- 0.23, pool 78.84 (+2.36), best member 76.82; each re-scores to its log",
            (f"{mu:.2f}", f"{sd:.2f}", f"{k6['pool_softmax']:.2f}", f"{k6['pool_softmax'] - mu:.2f}", f"{max(m):.2f}",
             k6["verdict"]) == ("76.48", "0.23", "78.84", "2.36", "76.82", "POOL_EVAL_PASS"),
            (round(mu, 3), round(sd, 3), k6["pool_softmax"], max(m), k6["verdict"]))

    ci_, ct = load(os.path.join(RES, "cost_inference.json")), load(os.path.join(RES, "cost_training.json"))
    if ci_ and ct:
        chk("E-K1", "cost: 151 ms one student, 754 ms K=5 pool (5.0x), 76 / 458 ms RN8x4, 317 ms RN32x4, 2.1 h per member",
            (round(ci_["cell_emit_70perts_K1_ms"]), round(ci_["cell_emit_70perts_K5_ms"]),
             f"{ci_['cell_emit_70perts_K5_ms'] / ci_['cell_emit_70perts_K1_ms']:.1f}",
             round(ci_["resnet8x4_test10k_K1_ms"]), round(ci_["resnet8x4_test10k_K6_ms"]),
             round(ci_["resnet32x4_test10k_K1_ms"]), f"{ct['runtime_h_median']:.1f}")
            == (151, 754, "5.0", 76, 458, 317, "2.1"))


def part2_emissions():
    """Table S1 and Table 2 recomputed from the evaluator's per-run output of the re-emitted checkpoints."""
    print(f"\n=== PART 2: Table S1 / Table 2 from the scored emissions ({REB_OUT}) ===")
    import csv

    def score(tag):
        f = os.path.join(REB_OUT, tag, "celleval", "results.csv")
        if not os.path.exists(f):
            return None
        with open(f) as fh:
            v = [float(r["pearson_delta"]) for r in csv.DictReader(fh)]
        return sum(v) / len(v)
    base = [score(f"arm_base_s{s}") for s in range(5)]
    if any(b is None for b in base):
        skip("E-X*", "Table S1 / Table 2 from emissions", "set $SCD_REB_OUT to the rebuttal emissions")
        return
    from scipy import stats
    for tag, row in TABLE_S1.items():
        got = base if tag == "base" else [score(f"arm_{tag}_s{s}") for s in range(5)]
        if any(g is None for g in got):
            skip(f"E-XS1[{tag}]", "Table S1 row", "emission missing")
            continue
        chk(f"E-XS1[{tag}]", "Table S1 per-seed pearson_delta, re-emitted and scored by cell-eval",
            all(fmt(g, 4) == fmt(p, 4) for g, p in zip(got, row)), [round(g, 4) for g in got], row)
        if tag == "base":
            continue
        d = [g - b for g, b in zip(got, base)]
        mu = sum(d) / 5
        se = math.sqrt(sum((x - mu) ** 2 for x in d) / 4) / math.sqrt(5)
        h = stats.t.ppf(0.975, 4) * se
        key = TAG2ARM[tag]
        _, _, _, dd, cc, *_ = next(a for a in ARMS if a[0] == key)
        chk(f"E-XT2[{tag}]", "main Table 2 Delta and interval, recomputed from the emissions",
            fmt(mu, 4) == fmt(dd, 4) and fmt(mu - h, 4) == fmt(cc[0], 4) and fmt(mu + h, 4) == fmt(cc[1], 4),
            (round(mu, 5), round(mu - h, 5), round(mu + h, 5)), (dd, cc))


def main():
    print("ROUND E -- camera-ready numbers vs the artifacts that produce them")
    print(f"repo={REPO}  emissions={REB_OUT}")
    try:
        import scipy  # noqa: F401
    except ImportError:
        print("scipy is required"); return 2
    part1_json()
    part2_emissions()
    print("\n" + "=" * 96)
    for cid, desc, got, want in _FAIL:
        print(f"  [FAIL] {cid}: {desc}\n         got={got!r} want={want!r}")
    print(f"SUMMARY: {len(_PASS)} PASS, {len(_FAIL)} FAIL, {len(_SKIP)} SKIP")
    return 1 if _FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
