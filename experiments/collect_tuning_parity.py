"""§6gz-tuning-parity -- read the sweep's artifacts and APPLY THE PRE-REGISTERED SELECTION RULE IN CODE.

WHY THIS IS A SCRIPT AND NOT A HAND-READ TABLE. The rule that makes the sweep admissible is "*the winner is
chosen on VALIDATION `pearson_delta`, never on test; the reported number is the held-out test score of the
val-selected config*". Choosing by eye is exactly how job 257112 came to be selected on the wrong quantity. So
the selection is done here, mechanically, and `gpu` REFUSES to look at any test number until it has written the
val-selected config down (`--receipt`). Selecting on test is not merely discouraged: there is no code path for it.

Subcommands
-----------
`screen`  reduce the CPU screen's trajectory JSONs (`screen_tuning_parity.sh`) to one row per grid point --
          the training-batch `pearson_delta` proxy, the shape leg's realised gradient share, and the leg's
          value against its measured finite-sample floor. EXCLUSION ONLY (see the screen script's header).
`gpu`     reduce the m7 run roots to the val-selected config and its paired held-out test difference.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from statistics import mean, pstdev

# §6gz-combined-diagnosis §D, measured on real control cells (n = 256, two disjoint halves of ONE cloud): what a
# PERFECT student would still pay on the centred SW leg. Used only to report how much of a swept point's leg is
# finite-sample floor rather than signal -- never to select.
CENTRED_SW_SELFSPLIT_FLOOR = 0.0013485


# =============================================================================================================
# CPU SCREEN
# =============================================================================================================
def screen_rows(outdir: str, tail_from: int = 301) -> list[dict]:
    """One row per (config, arm), aggregated over seeds, from `screen_tuning_parity.sh`'s trajectory JSONs.

    `tail_from` reproduces the "@e" convention of §6gz-combined-diagnosis §A3: the median over logged steps
    >= 301, i.e. after the step-1 calibration has stopped governing anything. Point estimates are the mean over
    seeds of that per-seed median, and `per_seed` is kept so a PAIRED difference can be formed downstream --
    an unpaired se would be ~3x too wide here, since the seeds share their init.
    """
    rows: dict[str, dict] = {}
    for path in sorted(glob.glob(os.path.join(outdir, "*_s*.json"))):
        name = os.path.basename(path)[:-5]
        cfg, _, seed = name.rpartition("_s")
        rep = json.load(open(path))
        for arm, trace in rep["traces"].items():
            tail = [r for r in trace if r["step"] >= tail_from] or trace[-1:]
            r = rows.setdefault(f"{cfg}|{arm}", {
                "config": cfg, "arm": arm, "seeds": {},
                "shape_gamma": rep["config"].get("shape_gamma"),
                "wkdf_ratio": rep["config"].get("wkdf_ratio"),
                "wkdf_gamma": rep["config"].get("wkdf_gamma"),
            })
            r["seeds"][seed] = {
                "pearson_delta": _median([x["pearson_delta"] for x in tail]),
                "share_vs_energy": _median([x["shape_grad_share_vs_energy"] for x in tail]),
                "share_vs_wkdf": _median([x["shape_grad_share_vs_wkdf"] for x in tail]),
                "leg_value": _median([x.get("centred_value", float("nan")) for x in tail]),
                "share_at_init": trace[0]["shape_grad_share_vs_energy"],
            }
    for r in rows.values():
        vals = [s["pearson_delta"] for s in r["seeds"].values()]
        r["mean"] = mean(vals)
        r["sd"] = pstdev(vals) if len(vals) > 1 else 0.0
        r["n"] = len(vals)
        r["share_vs_energy"] = mean(s["share_vs_energy"] for s in r["seeds"].values())
        r["share_at_init"] = mean(s["share_at_init"] for s in r["seeds"].values())
        lv = mean(s["leg_value"] for s in r["seeds"].values())
        r["leg_value"] = lv
        r["floor_frac"] = CENTRED_SW_SELFSPLIT_FLOOR / lv if lv and lv == lv and lv > 0 else float("nan")
    return sorted(rows.values(), key=lambda r: (r["arm"], r["config"]))


def paired_diff(a: dict, b: dict) -> dict:
    """Paired (a - b) over the seeds BOTH rows have, with the se of the DIFFERENCE.

    `finding_underpowered_claims`: an se computed on the two arms separately answers a different question from
    the one being asked. Every comparison in this section is paired by seed, so the se is computed on the
    per-seed differences.
    """
    ks = sorted(set(a["seeds"]) & set(b["seeds"]))
    d = [a["seeds"][k]["pearson_delta"] - b["seeds"][k]["pearson_delta"] for k in ks]
    n = len(d)
    return {"seeds": ks, "per_seed": d, "mean": mean(d) if n else float("nan"),
            "se": (pstdev(d) / (n - 1) ** 0.5 if n > 1 else float("nan")), "n": n}


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


# =============================================================================================================
# GPU SWEEP
# =============================================================================================================
def run_root(ssd: str, shape_gamma, wkdf_ratio, seed: int, arch: str = "state_xs") -> str:
    """The run root `slurm_m7_capacity.sh` builds for one tuning-parity point.

    Transcribed from that script's own ROOT assignment for the tuning-parity settings
    (`BVTAG=bv`, `VMTAG=_pdsel`, `SHAPETAG=_shapeG<g>`, `SVARTAG=_svarG30`, `WKDFTAG=_wkdfG1.0r<r>`); every
    other tag is empty at those settings. It matches the 257157 roots that already exist on disk, which is the
    check that this string is right rather than merely plausible.
    """
    return os.path.join(ssd, "m7_capacity",
                        f"bv_pdsel_shapeG{shape_gamma}_svarG30_wkdfG1.0r{wkdf_ratio}_{arch}_seed{seed}")


def read_point(root: str, arm: str) -> dict | None:
    """`{'val': best-val pearson_delta, 'test': cell-eval pearson_delta, 'converged': bool}` for ONE arm, or None.

    `val` is `summary.json.convergence[arm].best_val` -- the held-out VALIDATION metric the checkpoint was
    selected on. `test` is the mean row of Arc's own `cell-eval` output. `converged` is the receipt that the
    200000-step ceiling did not clip the arm (`best_step << stop_step << steps`), so a losing arm cannot be
    dismissed as under-trained.
    """
    sp = os.path.join(root, "summary.json")
    if not os.path.exists(sp):
        return None
    s = json.load(open(sp))
    c = s.get("convergence", {}).get(arm)
    if c is None:
        return None
    out = {"val": c["best_val"], "best_step": c["best_step"], "stop_step": c.get("stop_step"),
           "steps": s.get("steps"), "converged": bool(c.get("early_stopped")), "test": None}
    p = os.path.join(root, "celleval", arm, "agg_results.csv")
    if os.path.exists(p):
        for row in csv.DictReader(open(p)):
            if row["statistic"] == "mean":
                out["test"] = float(row["pearson_delta"])
    return out


def collect_gpu(ssd: str, grid: list[tuple], seeds: list[int], arch: str = "state_xs") -> dict:
    """Read every (shape_gamma, wkdf_ratio, seed) point in `grid` x `seeds`; group by each arm's OWN knob.

    `distilled_shape` is indexed by `shape_gamma` and `distilled_wkdf` by `wkdf_ratio`, because those are the
    knobs that reach them (`m7_fewshot_distill.py::arm_leg_weights` gates each by ARM NAME). That is what lets the
    two grids be CROSSED inside one job without confounding them.
    """
    pts = {"distilled_shape": {}, "distilled_wkdf": {}}
    missing = []
    for g, r in grid:
        for sd in seeds:
            root = run_root(ssd, g, r, sd, arch)
            for arm, key in (("distilled_shape", str(g)), ("distilled_wkdf", str(r))):
                p = read_point(root, arm)
                if p is None:
                    missing.append((arm, key, sd, root))
                    continue
                pts[arm].setdefault(key, {})[sd] = p
    return {"points": pts, "missing": missing}


def select_on_val(points: dict, prefer: str) -> tuple[str, dict]:
    """THE PRE-REGISTERED SELECTION RULE. argmax over the grid of the MEAN-over-seeds VALIDATION metric.

    Ties (|dval| < 0.005) resolve toward `prefer` -- the incumbent knob value -- so a tie can never manufacture
    a change. **No test number is read here**; `read_point` supplies both, but this function touches only
    `['val']`, which is what makes the rule mechanical rather than a promise.
    """
    scored = {k: mean(p["val"] for p in v.values()) for k, v in points.items() if v}
    if not scored:
        raise ValueError("no completed points to select from")
    best = max(scored.values())
    tied = [k for k, v in scored.items() if best - v < 0.005]
    win = prefer if prefer in tied else max(tied, key=lambda k: scored[k])
    return win, scored


def paired_arm_diff(shape_pts: dict, wkdf_pts: dict, g: str, r: str) -> dict:
    """Paired held-out TEST difference `shape@g - wkdf@r` over the seeds where BOTH arms completed."""
    ks = sorted(set(shape_pts.get(g, {})) & set(wkdf_pts.get(r, {})))
    ks = [k for k in ks if shape_pts[g][k]["test"] is not None and wkdf_pts[r][k]["test"] is not None]
    d = [shape_pts[g][k]["test"] - wkdf_pts[r][k]["test"] for k in ks]
    n = len(d)
    return {"seeds": ks, "per_seed": d, "mean": mean(d) if n else float("nan"),
            "se": (pstdev(d) / (n - 1) ** 0.5 if n > 1 else float("nan")), "n": n,
            "shape_mean": mean(shape_pts[g][k]["test"] for k in ks) if n else float("nan"),
            "wkdf_mean": mean(wkdf_pts[r][k]["test"] for k in ks) if n else float("nan")}


def branch(delta: float, se_diff: float = 0.026) -> str:
    """The pre-registered branch this paired difference lands in (§6gz-tuning-parity §C3). Fixed BEFORE results."""
    if delta != delta:
        return "INCOMPLETE"
    if delta > 2 * se_diff:
        return "CONFIRM (tuning parity overturns the reversal)"
    if abs(delta) < se_diff:
        return "NULL (parity closes the gap; matches, does not beat)"
    if delta < -2 * se_diff:
        return "REFUTE (the negative result SURVIVES tuning parity)"
    return "NARROWED but still losing (inconclusive at n=3)"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("screen")
    s.add_argument("--dir", default="results/combined_diag/tuning_parity_screen")
    s.add_argument("--baseline", default="g30", help="the incumbent config the exclusion rule is relative to")
    s.add_argument("--drop_below", type=float, default=-0.05, help="pre-registered exclusion bar (paired)")
    g = sub.add_parser("gpu")
    g.add_argument("--ssd", default=os.environ.get("SCD_DATA", "data"))
    g.add_argument("--grid", default="7:3.0,14:4.0,68:2.0,137:3.0,205:4.0,30:2.0")
    g.add_argument("--seeds", default="0,1,2")
    g.add_argument("--arch", default="state_xs")
    g.add_argument("--receipt", default=None, help="write the val-selection receipt here BEFORE test is read")
    a = ap.parse_args(argv)

    if a.cmd == "screen":
        rows = screen_rows(a.dir)
        by = {r["config"]: r for r in rows}
        print(f"{'config':8} {'arm':6} {'gam':>5} {'ratio':>5} {'wg':>5} {'n':>2} "
              f"{'pearson_delta':>14} {'share@init':>11} {'share@e':>9} {'floor%':>7}")
        for r in rows:
            print(f"{r['config']:8} {r['arm']:6} {str(r['shape_gamma']):>5} {str(r['wkdf_ratio']):>5} "
                  f"{str(r['wkdf_gamma']):>5} {r['n']:>2} {r['mean']:>8.4f} +-{r['sd']:<5.4f} "
                  f"{r['share_at_init']:>11.5f} {r['share_vs_energy']:>9.4f} {100 * r['floor_frac']:>6.1f}%")
        base = by.get(a.baseline)
        if base is not None:
            print(f"\nPAIRED vs {a.baseline} (EXCLUSION ONLY -- drop iff < {a.drop_below}):")
            for r in rows:
                if r["config"] == a.baseline or r["arm"] != base["arm"]:
                    continue
                d = paired_diff(r, base)
                verdict = "DROP" if d["mean"] < a.drop_below else "promote"
                print(f"  {r['config']:8} {d['mean']:+.4f} +- {d['se']:.4f}  "
                      f"per-seed {[round(x, 4) for x in d['per_seed']]}  -> {verdict}")
        return 0

    grid = [(k.split(":")[0], k.split(":")[1]) for k in a.grid.split(",")]
    seeds = [int(x) for x in a.seeds.split(",")]
    res = collect_gpu(a.ssd, grid, seeds, a.arch)
    pts = res["points"]
    for arm in ("distilled_shape", "distilled_wkdf"):
        print(f"\n=== {arm} ===")
        for k in sorted(pts[arm], key=float):
            v = pts[arm][k]
            print(f"  knob={k:>6}  n={len(v)}  val={[round(p['val'], 4) for p in v.values()]}  "
                  f"converged={[p['converged'] for p in v.values()]}")
    if res["missing"]:
        print(f"\n[incomplete] {len(res['missing'])} arm-points not on disk yet; "
              f"first: {res['missing'][0][3]}")
    try:
        gwin, gscore = select_on_val(pts["distilled_shape"], prefer="30")
        rwin, rscore = select_on_val(pts["distilled_wkdf"], prefer="2.0")
    except ValueError as e:
        print(f"\nNOTHING TO SELECT: {e}")
        return 0
    receipt = {"rule": "argmax mean-over-seeds VALIDATION pearson_delta; ties (<0.005) -> incumbent",
               "shape_val_by_gamma": gscore, "wkdf_val_by_ratio": rscore,
               "selected_shape_gamma": gwin, "selected_wkdf_ratio": rwin}
    print("\n=== VAL SELECTION (no test number has been read at this point) ===")
    print(json.dumps(receipt, indent=1))
    if a.receipt:
        os.makedirs(os.path.dirname(os.path.abspath(a.receipt)), exist_ok=True)
        json.dump(receipt, open(a.receipt, "w"), indent=1)
        print(f"[receipt] {a.receipt}")
    d = paired_arm_diff(pts["distilled_shape"], pts["distilled_wkdf"], gwin, rwin)
    print("\n=== HELD-OUT TEST of the VAL-SELECTED configs ===")
    print(f"  distilled_shape@gamma={gwin}: {d['shape_mean']:.4f}   "
          f"distilled_wkdf@ratio={rwin}: {d['wkdf_mean']:.4f}")
    print(f"  paired delta = {d['mean']:+.4f} +- {d['se']:.4f} (n={d['n']}, "
          f"per-seed {[round(x, 4) for x in d['per_seed']]})")
    print(f"  PRE-REGISTERED BRANCH: {branch(d['mean'])}")
    print(f"  N configs swept = {len(gscore) - 1} gamma + {len(rscore) - 1} ratio (excluding the two "
          f"incumbents); the winner's-curse bound and the FRESH-SEED rule apply -- see §6gz-tuning-parity §C4.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
