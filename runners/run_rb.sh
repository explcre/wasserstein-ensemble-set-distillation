#!/bin/bash
# EXP-12 -- RAO-BLACKWELLISED WKD-F target (--wkdf_exact_target), n=3 paired vs certified dps.
# Also a DENSITY TEST: placed as a 4th process on gpu0/1/2 (which already had 3) to measure whether the box's
# free GPU MEMORY (15 GB of 183 GB used) converts into throughput, or whether util (~89%) and single-thread
# dispatch are already the binding constraints. Aggregate steps/s before vs after answers that.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else
SSD=$SCD_DATA; REPO=$SCD_REPO
RUNS=$SCD_RUNS/wkdf_rb; PY=$SCD_PYTHON
mkdir -p "$RUNS/logs"
export WANDB_MODE=online WANDB_PROJECT=scdistill-cell WANDB_ENTITY=$WANDB_ENTITY
export WANDB_DIR=$SCD_WORK/wandb; mkdir -p "$WANDB_DIR"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HOME=$SCD_WORK/hf_cache
i=0
for SEED in 0 1 2; do
  ROOT="$RUNS/rb_seed${SEED}"; [ -d "$ROOT" ] && continue
  mkdir -p "$ROOT"; GPU=$i; i=$((i+1))
  echo "[launch $(date -u +%H:%M:%SZ)] gpu$GPU rao-blackwell seed$SEED"
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY "$REPO/experiments/m7_fewshot_distill.py" \
      --truth "$SSD/arc_data/tahoe_holdout_h5ad/c26.h5ad" --plate_filter plate10 --train_plates all \
      --split_toml "$SSD/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml" \
      --teacher_sim "$SSD/scdistill_fewshot/C32_simulated_fewshot.h5ad" --fewshot_test_only \
      --line C32 --dim 2000 --student_arch state_xs --kd_space raw \
      --steps 800000 --val_frac 0.15 --eval_every 1000 --val_policy strict --val_target own \
      --early_stop_patience 200 --early_stop_min_delta 1e-4 --early_stop_ema 0.3 \
      --early_stop_min_steps 120000 --resume_ckpt_every 20000 \
      --wkdf_gamma 1.0 --wkdf_ratio 2.0 --wkdf_exact_target \
      --val_metric pearson_delta --wandb --bs 256 --n_cells 300 --n_eval_cells 500 \
      --seed "$SEED" --arms distilled_plus_wkdf \
      --out "$ROOT" --emit_adata "$ROOT/adata" > "$RUNS/logs/rb_seed${SEED}.log" 2>&1 &
  echo "$!" > "$ROOT/pid"; sleep 20
done
echo "[rb] launched"
