"""The two pool comparisons that have no analysis.py subcommand, recomputed from the scored emissions.

  pool_calib.json  Eq. (19) applied inside a pool: calibrated K=3 and K=5 pools against the uncalibrated pool of the
                   same members and against the fold-only pool (supplement, "Offset calibration, Eq. (19) implemented")
  ot_pools.json    pooling entropic-OT members, and the mixed pool of five baseline and five OT members (supplement,
                   "Pooling composes with the objective")

Same footing as analysis.py: per-perturbation pearson_delta from each emission's cell-eval results.csv, paired over
the 70 evaluation perturbations; whole-run metrics from its agg_results.csv. The campaign computed both inline; this
script reproduces those files (compare with rebuttal/results/).

    python rebuttal/pools.py      # writes $SCD_REB_RESULTS/{pool_calib,ot_pools}.json
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis import OUT, RES, paired   # noqa: E402

METRICS = ["pearson_delta", "pearson_edistance", "precision_at_100", "overlap_at_100", "pr_auc", "roc_auc",
           "clustering_agreement", "de_spearman_lfc_sig", "de_sig_genes_recall"]


def per_pert(tag):
    """Per-perturbation pearson_delta of one scored emission."""
    return pd.read_csv(f"{OUT}/{tag}/celleval/results.csv", index_col=0)["pearson_delta"]


def pair(a, b):
    """a - b paired over perturbations: the four fields the campaign recorded."""
    x = per_pert(a)
    r = paired(x.values, per_pert(b).loc[x.index].values)
    return {k: r[k] for k in ("diff", "ci", "t", "n_improved")}


def agg(tag):
    """The evaluator's whole-run means, rounded as the campaign recorded them."""
    a = pd.read_csv(f"{OUT}/{tag}/celleval/agg_results.csv", index_col=0)
    return {m: round(float(a.loc["mean", m]), 4) for m in METRICS}


def save(name, obj):
    with open(os.path.join(RES, f"{name}.json"), "w") as f:
        json.dump(obj, f, indent=1)
    print(json.dumps(obj, indent=1)[:3000])


if __name__ == "__main__":
    pc = {f"{a}-{b}": pair(a, b) for a, b in (("pool3_calib_Eq19", "pool3_base"), ("pool3_calib_Eq19", "pool3_calib_fold"),
                                             ("pool3_calib_fold", "pool3_base"))}
    pc["scores"] = {t: float(per_pert(t).mean()) for t in ("pool3_base", "pool3_calib_fold", "pool3_calib_Eq19")}
    pc["K5"] = {f"{a}-{b}": pair(a, b) for a, b in (("pool5_calib_Eq19", "fac_K5_S256_B1"),
                                                   ("pool5_calib_Eq19", "pool5_calib_fold"),
                                                   ("pool5_calib_fold", "fac_K5_S256_B1"))}
    save("pool_calib", pc)
    rows = {"base single s0": "arm_base_s0", "base pool K5": "fac_K5_S256_B1", "base pool K3": "pool3_base",
            "OT9 single s0": "arm_sinkhorn_s0", "OT9 pool K5": "pool5_ot9", "OT27 single s0": "arm_ot27_s0",
            "OT27 pool K3": "pool3_ot27", "mixed pool K10": "pool10_base5_ot5"}
    ot = {name: agg(tag) for name, tag in rows.items()}
    ot["paired_pearson_delta"] = {f"{a}-{b}": pair(a, b) for a, b in (
        ("pool5_ot9", "arm_sinkhorn_s0"), ("pool3_ot27", "arm_ot27_s0"), ("pool3_ot27", "pool3_base"),
        ("pool10_base5_ot5", "fac_K5_S256_B1"))}
    save("ot_pools", ot)
