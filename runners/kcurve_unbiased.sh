#!/bin/bash
# THE UNBIASED K-CURVE, measured rather than refitted.
#
# WHY THE OLD ONE IS BIASED. `runs/kcurve` is a NESTED PREFIX curve: K=1 is seed 0, K=2 is seeds {0,1}, K=3 is
# {0,1,2}, and so on. Seed 0 happens to be the BEST of the twelve members (0.8847 against a member mean of
# 0.8757), so the K=1 point sits too high, the curve looks flatter than it is, and the fitted averageable term
# `v` comes out too small -- 19.5% where the unbiased refit says 24.9%. That share is now the paper's central
# quantitative claim, so it deserves a directly measured curve, not a fit to a biased one.
#
# THE DESIGN: DISJOINT POOLS AT EVERY K. Take the twelve independently-seeded baseline runs and cut them into
# consecutive non-overlapping blocks:
#     K=1  -> 12 pools     K=2 -> 6      K=3 -> 4      K=4 -> 3      K=6 -> 2      K=12 -> 1
# Every pool at a given K is disjoint from every other, so (a) the mean over pools is an unbiased estimate of
# "the expected score of a random K-pool", with no member counted twice and no lucky member propagating up the
# curve, and (b) the SPREAD over pools at that K is a genuine replicate standard error rather than a
# re-description of one draw. Nested prefixes give you neither.
#
# 28 emissions total. All at seed 0, because the eval control block is seed-derived (m7:3564) and is BOTH the
# model input and cell-eval's delta reference -- points scored on different blocks are not on the same curve.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else
SSD=$SCD_DATA; REPO=$SCD_REPO; B=$SCD_RUNS
PY=$SCD_PYTHON
OUT=$B/kcurve_unbiased; mkdir -p "$OUT"
MAXPAR=${MAXPAR:-8}
GPUS=${GPUS:-"0 1 2 3"}
read -r -a GPUARR <<< "$GPUS"

MEM=()
for s in 0 1 2 3 4; do MEM+=("$B/beyondw_full/distilled_plus_wkdf_seed$s"); done
for s in 5 6 7 8 9; do MEM+=("$B/dps_more/distilled_plus_wkdf_seed$s"); done
for s in 10 11;      do MEM+=("$B/dps_more2/distilled_plus_wkdf_seed$s"); done
N=${#MEM[@]}

emit () {   # <tag> <comma-separated dirs> <gpu>
  local TAG=$1 DIRS=$2 GPU=$3; local R="$OUT/$1"
  [ -f "$R/celleval/agg_results.csv" ] && { echo "[skip] $TAG"; return 0; }
  rm -rf "$R"; mkdir -p "$R"
  CUDA_VISIBLE_DEVICES=$GPU WANDB_MODE=offline timeout 3000 $PY "$REPO/experiments/m7_fewshot_distill.py" \
      --truth $SSD/arc_data/tahoe_holdout_h5ad/c26.h5ad --plate_filter plate10 --train_plates all \
      --split_toml $SSD/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml \
      --teacher_sim $SSD/scdistill_fewshot/C32_simulated_fewshot.h5ad --fewshot_test_only \
      --line C32 --dim 2000 --student_arch state_xs --kd_space raw --smoke --steps 2 --val_frac 0.15 \
      --eval_every 1 --val_metric pearson_delta --wkdf_gamma 1.0 --wkdf_ratio 2.0 --bs 256 \
      --n_cells 300 --n_eval_cells 500 --seed 0 --arms distilled_plus_wkdf \
      --ensemble_from "$DIRS" --out "$R" --emit_adata "$R/adata" > "$R/emit.log" 2>&1
  local A="$R/adata/distilled_plus_wkdf"
  if [ -f "$A/adata_pred.h5ad" ]; then
    mkdir -p "$R/celleval"
    timeout 2400 $SCD_ENVS/state_v0102/bin/python -m cell_eval run \
        -ap "$A/adata_pred.h5ad" -ar "$A/adata_real.h5ad" -o "$R/celleval" \
        --control-pert "[('DMSO_TF', 0.0, 'uM')]" --pert-col drugname_drugconc >/dev/null 2>&1
  fi
  rm -rf "$R/adata"
  echo "[$TAG] $( [ -f $R/celleval/agg_results.csv ] && $PY -c "import pandas as pd;print(round(pd.read_csv('$R/celleval/agg_results.csv',index_col=0).loc['mean','pearson_delta'],4))" || echo FAILED)"
}

i=0
for K in 1 2 3 4 6 12; do
  P=$((N / K))                                    # number of DISJOINT pools of this size
  for ((p=0; p<P; p++)); do
    DIRS=""
    for ((j=0; j<K; j++)); do DIRS+="${MEM[$((p*K+j))]},"; done
    emit "K${K}_p${p}" "${DIRS%,}" "${GPUARR[$((i % ${#GPUARR[@]}))]}" &
    i=$((i+1))
    while [ "$(jobs -rp | wc -l)" -ge "$MAXPAR" ]; do sleep 5; done
  done
done
wait

$PY - <<'PYEOF'
import glob, os, re, numpy as np, pandas as pd
B="$SCD_RUNS/kcurve_unbiased"
pts={}
for f in sorted(glob.glob(f"{B}/K*_p*/celleval/agg_results.csv")):
    K=int(re.search(r"/K(\d+)_p", f).group(1))
    pts.setdefault(K, []).append(float(pd.read_csv(f, index_col=0).loc["mean","pearson_delta"]))
print("\n=== UNBIASED K-CURVE (disjoint pools, one shared seed-0 control block) ===")
print(f"{'K':>3} {'pools':>6} {'mean':>8} {'se':>8}   deficit")
Ks, ds = [], []
for K in sorted(pts):
    v=np.array(pts[K]); se=v.std(ddof=1)/np.sqrt(len(v)) if len(v)>1 else float('nan')
    print(f"{K:>3} {len(v):>6} {v.mean():>8.4f} {se:>8.4f}   {1-v.mean():.5f}")
    Ks.append(K); ds.append(1-v.mean())
Ks=np.array(Ks,float); ds=np.array(ds)
A=np.vstack([np.ones_like(Ks),1/Ks]).T
(c,v),*_=np.linalg.lstsq(A,ds,rcond=None)
r2=1-((ds-A@[c,v])**2).sum()/((ds-ds.mean())**2).sum()
print(f"\ndeficit(K) = {c:.5f} + {v:.5f}/K,  R^2 = {r2:.4f}")
print(f"averageable share v/(c+v) = {v/(c+v)*100:.1f}%   <- the number the paper should quote")
print("KCURVE_UNBIASED_DONE")
PYEOF
