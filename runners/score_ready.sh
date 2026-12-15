#!/bin/bash
# Score every FINISHED run with Arc's own cell-eval. Idempotent + re-runnable: skips arms already scored, so it
# can be called repeatedly as runs converge. Headline = the `mean` row, `pearson_delta` column of agg_results.csv.
# Recipe is experiments/slurm_m7_whiten.sh:94-101 verbatim (same control-pert and pert-col).
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else
CE="$SCD_ENVS/state_v0102/bin/python -m cell_eval"
for ROOT in "$@"; do
  [ -f "$ROOT/summary.json" ] || { echo "[skip] $(basename "$ROOT"): not finished"; continue; }
  for AD in "$ROOT"/adata/*/; do
    ARM=$(basename "$AD")
    case "$ARM" in teacher|mean|realtrain) continue;; esac      # baselines: score once, separately if wanted
    OUT="$ROOT/celleval/$ARM"
    [ -f "$OUT/agg_results.csv" ] && { echo "[skip] $(basename "$ROOT")/$ARM already scored"; continue; }
    [ -f "$AD/adata_pred.h5ad" ] && [ -f "$AD/adata_real.h5ad" ] || { echo "[warn] $(basename "$ROOT")/$ARM missing adata"; continue; }
    mkdir -p "$OUT"
    echo "[celleval] $(basename "$ROOT") / $ARM"
    $CE run -ap "$AD/adata_pred.h5ad" -ar "$AD/adata_real.h5ad" -o "$OUT" \
        --control-pert "[('DMSO_TF', 0.0, 'uM')]" --pert-col drugname_drugconc >/dev/null 2>&1 \
      && echo "   -> $($SCD_PYTHON -c "
import pandas as pd; print('pearson_delta =', round(pd.read_csv('$OUT/agg_results.csv',index_col=0).loc['mean','pearson_delta'],4))" 2>/dev/null)" \
      || echo "   FAILED"
  done
done
