#!/bin/bash
# EXP-10 -- the MATCHED-PARAMETER MONOLITH baseline the ensemble claim requires.
#
# The K=5 prediction ensemble is 5 x state_xs = 15.65M params and scores 0.9077 vs single state_xs 0.8882. For that
# to be a FAIR claim rather than "more parameters win", the comparator must be ONE model of the same size:
# state_m is 15.70M. The lab measured state_m = 0.884 (n=3) but at the v1 protocol (patience 45 / 500k ceiling);
# every B200 number here is v2 (patience 200 / 800k). Re-running state_m under OUR protocol removes that confound.
# If state_m still ties state_xs at v2, then "capacity saturation" is really a VARIANCE ceiling and the ensemble
# breaks it at equal parameter count -- which is the actual contribution.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else
SSD=$SCD_DATA; REPO=$SCD_REPO
RUNS=$SCD_RUNS/statem_lr3e4; PY=$SCD_PYTHON
mkdir -p "$RUNS/logs"
export WANDB_MODE=online WANDB_PROJECT=scdistill-cell WANDB_ENTITY=$WANDB_ENTITY
export WANDB_DIR=$SCD_WORK/wandb; mkdir -p "$WANDB_DIR"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HOME=$SCD_WORK/hf_cache
i=0
for SEED in 0 1 2; do
  ROOT="$RUNS/state_m_seed${SEED}"
  [ -d "$ROOT" ] && { echo "[skip] seed$SEED"; continue; }
  mkdir -p "$ROOT"
  GPU=$((i % 8)); i=$((i+1))
  echo "[launch $(date -u +%H:%M:%SZ)] gpu$GPU state_m seed$SEED -> $ROOT"
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY "$REPO/experiments/m7_fewshot_distill.py" \
      --truth "$SSD/arc_data/tahoe_holdout_h5ad/c26.h5ad" --plate_filter plate10 --train_plates all \
      --split_toml "$SSD/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml" \
      --teacher_sim "$SSD/scdistill_fewshot/C32_simulated_fewshot.h5ad" --fewshot_test_only \
      --line C32 --dim 2000 --student_arch state_m --kd_space raw \
      --steps 800000 --val_frac 0.15 --eval_every 1000 --val_policy strict --val_target own \
      --early_stop_patience 200 --early_stop_min_delta 1e-4 --early_stop_ema 0.3 \
      --early_stop_min_steps 120000 --resume_ckpt_every 20000 \
      --wkdf_gamma 1.0 --wkdf_ratio 2.0 --lr 3e-4 \
      --val_metric pearson_delta --wandb --bs 256 --n_cells 300 --n_eval_cells 500 \
      --seed "$SEED" --arms distilled_plus_wkdf \
      --out "$ROOT" --emit_adata "$ROOT/adata" > "$RUNS/logs/state_m_seed${SEED}.log" 2>&1 &
  echo "$!" > "$ROOT/pid"; sleep 20
done
echo "[statem] launched"
