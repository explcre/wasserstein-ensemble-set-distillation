#!/usr/bin/env python3
"""Seed-PAIRED distilled-vs-realtrain stats on the BEST-VAL inductive runs (and null control).
Pairs strictly by seed (a seed enters only if BOTH arms scored it). Reports mean diff, t, p."""
import csv, glob, os, re, numpy as np
from scipy import stats

SSD = os.environ.get("SCD_DATA", "data")

def pd_of(root, arm):
    f = f"{root}/celleval/{arm}/agg_results.csv"
    if not os.path.exists(f): return None
    for r in csv.DictReader(open(f)):
        key = (r.get('') or r.get('Unnamed: 0') or list(r.values())[0])
        if str(key).strip() == 'mean':
            for k, v in r.items():
                if 'pearson_delta' in k.lower():
                    try: return float(v)
                    except Exception: pass
    return None

def seed_of(path):
    m = re.search(r'seed(\d+)', path); return int(m.group(1)) if m else None

def paired(glob_pat, a="distilled", b="realtrain"):
    by_seed = {}
    for root in sorted(glob.glob(glob_pat)):
        s = seed_of(root)
        va, vb = pd_of(root, a), pd_of(root, b)
        if s is not None and va is not None and vb is not None:
            by_seed[s] = (va, vb)
    if not by_seed: return None
    seeds = sorted(by_seed)
    A = np.array([by_seed[s][0] for s in seeds]); B = np.array([by_seed[s][1] for s in seeds])
    d = A - B
    t, p = stats.ttest_rel(A, B) if len(d) > 1 else (float('nan'), float('nan'))
    return dict(seeds=seeds, n=len(d), a_mean=A.mean(), b_mean=B.mean(),
                diff=d.mean(), sd=d.std(ddof=1) if len(d) > 1 else float('nan'), t=t, p=p)

for name, pat in [("INDUCTIVE cross-drug (best-val)", f"{SSD}/m7_inductive/inductive_bv_state_xs_seed*"),
                  ("NULL-teacher control (best-val)", f"{SSD}/m7_inductive/inductive_bv_null_derange_state_xs_seed*")]:
    pat = pat if 'null' in pat else pat  # keep as-is
    r = paired(pat)
    # exclude null dirs from the main pattern
    if name.startswith("INDUCTIVE"):
        r = None
        by = {}
        for root in sorted(glob.glob(pat)):
            if 'null' in root: continue
            s = seed_of(root); va, vb = pd_of(root,'distilled'), pd_of(root,'realtrain')
            if s is not None and va is not None and vb is not None: by[s]=(va,vb)
        seeds=sorted(by); A=np.array([by[s][0] for s in seeds]); B=np.array([by[s][1] for s in seeds])
        if len(seeds)>1:
            t,p=stats.ttest_rel(A,B)
            r=dict(seeds=seeds,n=len(seeds),a_mean=A.mean(),b_mean=B.mean(),diff=(A-B).mean(),sd=(A-B).std(ddof=1),t=t,p=p)
    if r:
        print(f"\n{name}: n={r['n']} seeds={r['seeds']}")
        print(f"  distilled={r['a_mean']:.4f}  realtrain={r['b_mean']:.4f}  diff={r['diff']:+.4f}±{r['sd']:.4f}"
              f"  t={r['t']:.2f}  p={r['p']:.4f}  {'SIGNIFICANT' if r['p']<0.05 else 'N.S.'}")
    else:
        print(f"\n{name}: no paired data")
