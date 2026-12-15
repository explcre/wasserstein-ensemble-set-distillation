#!/bin/bash
# EXP-14 -- SHARED-OFFSET CALIBRATION with a leak-free TEACHER-ONLY fold.
# The shared-across-perts output offset b0 is 36% of the student's systematic bias and removing it scored +0.0191
# LOO -- but LOO within the eval pool is not a claim. --calib_frac 0.10 withholds 10% of TRAIN perts from the REAL
# clouds while keeping their TEACHER clouds, so their supervision matches the eval perts' and b0 estimated there
# is unbiased for the eval perts. Costs ~35 of 347 real train clouds, hence the paired control at the same frac.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else
SSD=$SCD_DATA; REPO=$SCD_REPO
RUNS=$SCD_RUNS/calib_fold; PY=$SCD_PYTHON
mkdir -p "$RUNS/logs"
export WANDB_MODE=online WANDB_PROJECT=scdistill-cell WANDB_ENTITY=$WANDB_ENTITY
export WANDB_DIR=$SCD_WORK/wandb; mkdir -p "$WANDB_DIR"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HOME=$SCD_WORK/hf_cache
i=3
for SEED in 0 1 2; do
  ROOT="$RUNS/calib10_seed${SEED}"; [ -d "$ROOT" ] && continue
  mkdir -p "$ROOT"; GPU=$((i % 8)); i=$((i+1))
  echo "[launch $(date -u +%H:%M:%SZ)] gpu$GPU calib_frac=0.10 seed$SEED"
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY "$REPO/experiments/m7_fewshot_distill.py" \
      --truth "$SSD/arc_data/tahoe_holdout_h5ad/c26.h5ad" --plate_filter plate10 --train_plates all \
      --split_toml "$SSD/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml" \
      --teacher_sim "$SSD/scdistill_fewshot/C32_simulated_fewshot.h5ad" --fewshot_test_only \
      --line C32 --dim 2000 --student_arch state_xs --kd_space raw \
      --steps 800000 --val_frac 0.15 --eval_every 1000 --val_policy strict --val_target own \
      --early_stop_patience 200 --early_stop_min_delta 1e-4 --early_stop_ema 0.3 \
      --early_stop_min_steps 120000 --resume_ckpt_every 20000 \
      --wkdf_gamma 1.0 --wkdf_ratio 2.0 --calib_frac 0.10 \
      --val_metric pearson_delta --wandb --bs 256 --n_cells 300 --n_eval_cells 500 \
      --seed "$SEED" --arms distilled_plus_wkdf \
      --out "$ROOT" --emit_adata "$ROOT/adata" > "$RUNS/logs/calib10_seed${SEED}.log" 2>&1 &
  echo "$!" > "$ROOT/pid"; sleep 15
done
echo "[calib] launched"
