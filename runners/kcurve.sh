#!/bin/bash
# THE K-CURVE, on-path. The audit withdrew the earlier curve (off-path, pooled control blocks, no artifact).
# This regenerates it through m7's OWN emit path at a FIXED control block (seed 0), scored by Arc's cell-eval,
# so every point is reproducible from committed checkpoints. K=1 must reproduce seed0's certified 0.8847 exactly.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else
SSD=$SCD_DATA; REPO=$SCD_REPO; B=$SCD_RUNS
PY=$SCD_PYTHON
MEM=(); for s in 0 1 2 3 4; do MEM+=("$B/beyondw_full/distilled_plus_wkdf_seed$s"); done
for s in 5 6 7 8 9; do MEM+=("$B/dps_more/distilled_plus_wkdf_seed$s"); done
for s in 10 11 12 13; do MEM+=("$B/dps_more2/distilled_plus_wkdf_seed$s"); done
i=0
for K in 1 2 3 5 8 10 14; do
  R=$B/kcurve/K$K; [ -f "$R/celleval/agg_results.csv" ] && { echo "[skip] K=$K"; continue; }
  rm -rf $R; mkdir -p $R
  D=$(IFS=,; echo "${MEM[*]:0:$K}")
  G=$((i % 8)); i=$((i+1))
  ( CUDA_VISIBLE_DEVICES=$G WANDB_MODE=offline timeout 3000 $PY "$REPO/experiments/m7_fewshot_distill.py" \
      --truth $SSD/arc_data/tahoe_holdout_h5ad/c26.h5ad --plate_filter plate10 --train_plates all \
      --split_toml $SSD/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml \
      --teacher_sim $SSD/scdistill_fewshot/C32_simulated_fewshot.h5ad --fewshot_test_only \
      --line C32 --dim 2000 --student_arch state_xs --kd_space raw --smoke --steps 2 --val_frac 0.15 \
      --eval_every 1 --val_metric pearson_delta --wkdf_gamma 1.0 --wkdf_ratio 2.0 --bs 256 \
      --n_cells 300 --n_eval_cells 500 --seed 0 --arms distilled_plus_wkdf \
      --ensemble_from "$D" --out $R --emit_adata $R/adata >/dev/null 2>&1
    A=$R/adata/distilled_plus_wkdf
    [ -f "$A/adata_pred.h5ad" ] && { mkdir -p $R/celleval; timeout 2400 $SCD_ENVS/state_v0102/bin/python -m cell_eval run \
       -ap $A/adata_pred.h5ad -ar $A/adata_real.h5ad -o $R/celleval \
       --control-pert "[('DMSO_TF', 0.0, 'uM')]" --pert-col drugname_drugconc >/dev/null 2>&1; }
    rm -rf $R/adata
    echo "[K=$K] $(  [ -f $R/celleval/agg_results.csv ] && $PY -c "import pandas as pd;print(round(pd.read_csv('$R/celleval/agg_results.csv',index_col=0).loc['mean','pearson_delta'],4))" || echo FAILED)" ) &
  while [ $(jobs -rp|wc -l) -ge 4 ]; do sleep 5; done
done
wait; echo KCURVE_DONE
