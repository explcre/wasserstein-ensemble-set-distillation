#!/bin/bash
# AAAI-27 rebuttal: emit ONE pool (any number of member run dirs) on the seed-<SEED> control block, optionally
# score it with the released evaluator, and keep the per-member means npz for offline analysis.
#
#   emit_one.sh <tag> <seed> <comma-separated member dirs> [score:0|1] [extra m7 flags...]
#
# Flags are kcurve_unbiased.sh's, verbatim, so a K=1 emission at seed 0 must reproduce that curve's K1 point
# (0.8846824...) -- the smoke test for this runner (rebuttal/smoke.sh).
set -uo pipefail
TAG=$1; SEED=$2; DIRS=$3; SCORE=${4:-1}; shift 4 || shift $#
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else
D=$SCD_DATA
REPO=$SCD_REPO
PY=$SCD_PYTHON
OUT=$SCD_REB_OUT/$TAG
[ -f "$OUT/DONE" ] && { echo "[skip] $TAG"; exit 0; }
rm -rf "$OUT"; mkdir -p "$OUT"
EMIT=(); [ "$SCORE" = 1 ] && EMIT=(--emit_adata "$OUT/adata")
CUDA_VISIBLE_DEVICES= WANDB_MODE=disabled timeout 5400 $PY "$REPO/experiments/m7_fewshot_distill.py" \
    --truth $D/arc_data/tahoe_holdout_h5ad/c26.h5ad --plate_filter plate10 --train_plates all \
    --split_toml $D/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml \
    --teacher_sim $D/scdistill_fewshot/C32_simulated_fewshot.h5ad --fewshot_test_only \
    --line C32 --dim 2000 --student_arch state_xs --kd_space raw --smoke --steps 2 --val_frac 0.15 \
    --eval_every 1 --val_metric pearson_delta --wkdf_gamma 1.0 --wkdf_ratio 2.0 --bs 256 \
    --n_cells 300 --n_eval_cells 500 --seed "$SEED" --arms distilled_plus_wkdf \
    --ensemble_from "$DIRS" --out "$OUT" --emit_members_npz "$OUT/members.npz" "${EMIT[@]}" "$@" \
    > "$OUT/emit.log" 2>&1
rc=$?
[ -f "$OUT/members.npz" ] || { echo "[$TAG] EMIT FAILED rc=$rc (see $OUT/emit.log)"; exit 1; }
if [ "$SCORE" = 1 ]; then
  A="$OUT/adata/distilled_plus_wkdf"
  timeout 3600 $SCD_ENVS/state_v0102/bin/python -m cell_eval run \
      -ap "$A/adata_pred.h5ad" -ar "$A/adata_real.h5ad" -o "$OUT/celleval" \
      --control-pert "[('DMSO_TF', 0.0, 'uM')]" --pert-col drugname_drugconc > "$OUT/celleval.log" 2>&1
  rm -rf "$OUT/adata"
  [ -f "$OUT/celleval/agg_results.csv" ] || { echo "[$TAG] SCORE FAILED"; exit 1; }
  echo "[$TAG] pearson_delta=$($PY -c "import pandas as pd;print(pd.read_csv('$OUT/celleval/agg_results.csv',index_col=0).loc['mean','pearson_delta'])")"
fi
touch "$OUT/DONE"
