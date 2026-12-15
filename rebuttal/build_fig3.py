"""Rebuild supplementary Figure 3 (the loss-axis forest plot) with the revised rows, from the re-emitted artifacts.

`paper/figures/make_figures.py` loads every figure's data at import time from the B200 run tree, part of which
(`ens_dupctl`, `_validate_regen`) was never mirrored. Figure 3 needs only the ensemble row: the seed-0 single model
against the K=5 pool on the shared seed-0 control block. Both were re-emitted and re-scored in the rebuttal
(`arm_base_s0`, `fac_K5_S256_B1`; they reproduce the originals to <=3e-7 per perturbation, rebuttal/results/check.json),
so this driver executes `figure3` alone, with those ensemble statistics computed from the re-emitted files.
"""
import ast
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

REPO = os.environ.get("SCD_REPO") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the release root
FIG = os.path.join(REPO, "figures")
OUT = os.environ.get("SCD_REB_OUT") or os.path.join(os.environ.get("SCD_RUNS", "runs"), "rebuttal_out")   # emit_one.sh
sys.path.insert(0, FIG)

src = open(f"{FIG}/make_figures.py").read()
tree = ast.parse(src)
keep = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
        or (isinstance(n, ast.FunctionDef) and n.name == "figure3")
        or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "HERE" for t in n.targets))]
ns = {"__file__": f"{FIG}/make_figures.py"}
exec(compile(ast.Module(body=keep, type_ignores=[]), "make_figures_figure3", "exec"), ns)

x1 = pd.read_csv(f"{OUT}/arm_base_s0/celleval/results.csv").set_index("perturbation").sort_index().pearson_delta
x5 = pd.read_csv(f"{OUT}/fac_K5_S256_B1/celleval/results.csv").set_index("perturbation").sort_index().pearson_delta
assert (x1.index == x5.index).all() and len(x1) == 70
tt = stats.ttest_rel(x5.values, x1.values)
d = x5.values - x1.values
ns.update(DELTA=d.mean(), DSE=d.std(ddof=1) / np.sqrt(len(d)), NPERT=len(d), CI=tt.confidence_interval())
print(f"ensemble row: {ns['DELTA']:+.4f} [{ns['CI'].low:+.4f}, {ns['CI'].high:+.4f}] n={ns['NPERT']}")
ns["figure3"]()
