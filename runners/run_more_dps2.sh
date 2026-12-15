#!/bin/bash
# EXP-15 -- MORE ENSEMBLE MEMBERS (dps seeds 10-13).
#
# WHY THIS AND NOT ANOTHER LOSS: prediction ensembling is the ONLY mechanism that has beaten WKD-F here
# (K=5 0.9025 / K=10 0.9046 vs single 0.8882), and its gain follows A(1-1/K), so every extra independently-seeded
# member both raises the pooled score and tightens the claim. Every loss-side arm has tied or lost:
# sinkhorn -0.0143, MMD -0.0005, CCC +0.0015, CCC-lambda -0.0041, wkdf_ratio4 -0.0035, Rao-Blackwell +0.0001.
#
# NOTE seeds 5-9 were individually WEAKER (mean 0.8714 vs 0.8882) yet still added +0.0021 to the pool -- the
# ensemble absorbs weak members, which is what a variance-reduction mechanism predicts. So a marginal member is
# still worth training even if its solo score is unremarkable.
#
# Identical config to seeds 0-9, new seeds only => byte-comparable members.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else
SSD=$SCD_DATA
REPO=$SCD_REPO
RUNS=$SCD_RUNS/dps_more2
PY=$SCD_PYTHON
mkdir -p "$RUNS/logs"
export WANDB_MODE=online WANDB_PROJECT=scdistill-cell WANDB_ENTITY=$WANDB_ENTITY
export WANDB_DIR=$SCD_WORK/wandb
mkdir -p "$WANDB_DIR"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HOME=$SCD_WORK/hf_cache

i=0
for SEED in 10 11 12 13; do
  ROOT="$RUNS/distilled_plus_wkdf_seed${SEED}"
  [ -d "$ROOT" ] && { echo "[skip] seed$SEED"; continue; }
  mkdir -p "$ROOT"
  # gpu6/gpu7 are the idle pair; alternate between them
  GPU=$((6 + (i % 2))); i=$((i+1))
  echo "[launch $(date -u +%H:%M:%SZ)] gpu$GPU dps seed$SEED"
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY "$REPO/experiments/m7_fewshot_distill.py" \
      --truth "$SSD/arc_data/tahoe_holdout_h5ad/c26.h5ad" --plate_filter plate10 --train_plates all \
      --split_toml "$SSD/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml" \
      --teacher_sim "$SSD/scdistill_fewshot/C32_simulated_fewshot.h5ad" --fewshot_test_only \
      --line C32 --dim 2000 --student_arch state_xs --kd_space raw \
      --steps 800000 --val_frac 0.15 --eval_every 1000 --val_policy strict --val_target own \
      --early_stop_patience 200 --early_stop_min_delta 1e-4 --early_stop_ema 0.3 \
      --early_stop_min_steps 120000 --resume_ckpt_every 20000 \
      --wkdf_gamma 1.0 --wkdf_ratio 2.0 \
      --val_metric pearson_delta --wandb --bs 256 --n_cells 300 --n_eval_cells 500 \
      --seed "$SEED" --arms distilled_plus_wkdf \
      --out "$ROOT" --emit_adata "$ROOT/adata" > "$RUNS/logs/seed${SEED}.log" 2>&1 &
  echo "$!" > "$ROOT/pid"
  sleep 15
done
echo "[dps_more2] launched"
