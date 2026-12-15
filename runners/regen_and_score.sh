#!/bin/bash
# PREEMPTION RECOVERY step 2: regenerate predictions from restored checkpoints, then score with cell-eval.
#
# `hf_backup.py` mirrored checkpoints + summaries + scored results, but NOT the emitted adata (large, and
# regenerable). So a run that converged before the preemption but had not yet been scored needs its predictions
# rebuilt. The tool for that is the ensemble machinery itself: `--ensemble_from <one dir>` loads that dir's
# best-val state (`resume_<arm>.pt` -> best["state"]) and emits through m7's OWN eval/emit path. K=1 was verified
# to reproduce a certified score to -0.0000, so this is a faithful reconstruction, not an approximation.
#
# Arch and arm are read from each run's own summary.json -- state_m runs MUST be rebuilt with --student_arch
# state_m or load_state_dict would fail on shape mismatch.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else
SSD=$SCD_DATA
REPO=$SCD_REPO
RUNS=$SCD_RUNS
PY=$SCD_PYTHON
CE="$SCD_ENVS/state_v0102/bin/python -m cell_eval"
mkdir -p $SCD_WORK/logs/regen

i=0
for SJ in "$RUNS"/*/*/summary.json; do
  RUN=$(dirname "$SJ")
  ls "$RUN"/celleval/*/agg_results.csv >/dev/null 2>&1 && continue      # already scored
  CK=$(ls "$RUN"/resume_*.pt 2>/dev/null | head -1)
  [ -z "$CK" ] && { echo "[skip] $RUN has no ckpt"; continue; }
  ARM=$(basename "$CK" .pt); ARM=${ARM#resume_}
  # Note: THE EVAL CONTROL BLOCK IS SEED-DERIVED. m7:3564 builds ctrl_te from
  # `np.random.default_rng(args.seed + 20260713)`, and ctrl_te is BOTH the model's prediction input AND
  # cell-eval's delta reference. So --seed changes the EVAL DATA, not just the training run. Scoring a run at a
  # seed other than its own, then pairing it against a baseline scored at the baseline's seed, compares models on
  # DIFFERENT eval realizations -- worth up to -0.0177. Always re-score a checkpoint at ITS OWN seed.
  SEED=$(basename "$RUN" | sed -n 's/.*seed\([0-9][0-9]*\)$/\1/p'); SEED=${SEED:-0}
  ARCH=$($PY -c "import json;print(json.load(open('$SJ')).get('student_arch','state_xs'))" 2>/dev/null || echo state_xs)
  GPU=$((i % 8)); i=$((i+1))
  echo "[regen] gpu$GPU  $(basename $(dirname $RUN))/$(basename $RUN)  arm=$ARM arch=$ARCH"
  (
    CUDA_VISIBLE_DEVICES=$GPU WANDB_MODE=offline timeout 3600 $PY "$REPO/experiments/m7_fewshot_distill.py" \
      --truth "$SSD/arc_data/tahoe_holdout_h5ad/c26.h5ad" --plate_filter plate10 --train_plates all \
      --split_toml "$SSD/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml" \
      --teacher_sim "$SSD/scdistill_fewshot/C32_simulated_fewshot.h5ad" --fewshot_test_only \
      --line C32 --dim 2000 --student_arch "$ARCH" --kd_space raw --smoke --steps 2 \
      --val_frac 0.15 --eval_every 1 --val_metric pearson_delta \
      --wkdf_gamma 1.0 --wkdf_ratio 2.0 --bs 256 --n_cells 300 --n_eval_cells 500 --seed "$SEED" \
      --arms "$ARM" --ensemble_from "$RUN" \
      --out "$RUN/_regen" --emit_adata "$RUN/_regen/adata" \
      > "$SCD_WORK/logs/regen/$(basename $RUN).log" 2>&1
    A="$RUN/_regen/adata/$ARM"; O="$RUN/celleval/$ARM"
    if [ -f "$A/adata_pred.h5ad" ]; then
      mkdir -p "$O"
      $CE run -ap "$A/adata_pred.h5ad" -ar "$A/adata_real.h5ad" -o "$O" \
          --control-pert "[('DMSO_TF', 0.0, 'uM')]" --pert-col drugname_drugconc >/dev/null 2>&1
      if [ -f "$O/agg_results.csv" ]; then
        echo "[scored] $(basename $RUN) -> $($PY -c "
import pandas as pd;print(round(pd.read_csv('$O/agg_results.csv',index_col=0).loc['mean','pearson_delta'],4))")"
      else
        echo "[FAIL cell-eval] $(basename $RUN)"
      fi
    else
      echo "[FAIL regen] $(basename $RUN) -- see logs/regen/$(basename $RUN).log"
    fi
  ) &
  sleep 8
done
wait
echo "[regen] ALL DONE"
