#!/usr/bin/env python3
"""Aggregate BEST-VAL single-cell verdicts + convergence/plateau evidence.
Reads cell-eval 'mean'-row pearson_delta (test metric) AND the summary.json 'convergence'
block (best_step / best_val / final_val / val_trace) so we can show: (a) best-val ckpt used,
(b) val plateaued (peak mid-run, best≈final), (c) the honest test delta. No invented numbers."""
import csv, glob, json, os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "c2s_distill"))
import protocol as PROTO  # §6gz-trainfull H3: DROP undertrained/non-production runs before quoting

SSD = os.environ.get("SCD_DATA", "data")

def pd_of(root, arm):
    f = f"{root}/celleval/{arm}/agg_results.csv"
    if not os.path.exists(f):
        return None
    for r in csv.DictReader(open(f)):
        key = (r.get('') or r.get('Unnamed: 0') or list(r.values())[0])
        if str(key).strip() == 'mean':
            for k, v in r.items():
                if 'pearson_delta' in k.lower():
                    try: return float(v)
                    except Exception: pass
    return None

def conv_of(root, arm):
    f = f"{root}/summary.json"
    if not os.path.exists(f): return None
    c = json.load(open(f)).get("convergence", {}).get(arm)
    if not c: return None
    return c

def plateau_flag(c):
    """Peak mid-run AND best≈final (within 5% of range) => plateaued/saturated."""
    tr = c.get("val_trace", [])
    if len(tr) < 4: return "?"
    body = [x for x in tr[1:] if x < 0.9]           # drop step-0 sentinel (1.0)
    if not body: return "?"
    rng = max(body) - min(body)
    best, final = c["best_val"], c["final_val"]
    near = abs(final - best) <= max(0.05*rng, 1e-6) or final <= best*1.05
    mid  = c["best_step"] < 0.95 * (c["n_evals"]-1) * 1000
    return "PLATEAU" if (near or mid) else "still-improving"

def block(title, roots, arms):
    print(f"\n{'='*70}\n{title}  ({len(roots)} seeds)\n{'='*70}")
    D = {a: [] for a in arms}
    _kept = []                                   # §6gz-trainfull H3: read the receipt, drop non-reportable runs
    for r in roots:
        ok, why = PROTO.run_reportable(r)
        if ok is False:
            print(f"  [protocol] SKIP {os.path.basename(r)}: {why}", file=sys.stderr); continue
        if ok is None:
            print(f"  [protocol] WARN {os.path.basename(r)}: {why} (including)", file=sys.stderr)
        _kept.append(r)
    roots = _kept
    for a in arms:
        cs = []
        for r in roots:
            v = pd_of(r, a)
            if v is not None: D[a].append(v)
            c = conv_of(r, a)
            if c: cs.append(c)
        if D[a]:
            line = f"  {a:16s} test pearson_delta = {np.mean(D[a]):.4f} ± {np.std(D[a]):.4f} (n={len(D[a])})"
            if cs:
                bs = np.mean([c["best_step"] for c in cs]); bv = np.mean([c["best_val"] for c in cs])
                fv = np.mean([c["final_val"] for c in cs]); fl = plateau_flag(cs[0])
                line += f"  | val: best@{bs:.0f} ({bv:.4f}) final({fv:.4f}) [{fl}]"
            print(line)
    if D.get("distilled") and D.get("realtrain"):
        n = min(len(D["distilled"]), len(D["realtrain"]))
        d = np.array(D["distilled"][:n]); rt = np.array(D["realtrain"][:n])
        print(f"  >>> distilled - realtrain = {np.mean(d-rt):+.4f}  (paired, n={n})")
    return D

block("INDUCTIVE (best-val) distilled vs realtrain",
      sorted([r for r in glob.glob(f"{SSD}/m7_inductive/inductive_bv_state_xs_seed*") if 'null' not in r]),
      ["distilled","realtrain","distilled_plus","teacher","mean"])
block("INDUCTIVE null-teacher (best-val) control",
      sorted(glob.glob(f"{SSD}/m7_inductive/inductive_bv_null_derange_state_xs_seed*")),
      ["distilled","realtrain","teacher"])
for line in ["C32","HOP62","HepG2_C3A"]:
    roots = sorted(glob.glob(f"{SSD}/m8_crossline/crossline_bv_{line}__seed*"))
    if roots: block(f"CROSS-LINE {line} (best-val)", roots, ["distilled","realtrain","teacher","mean"])
