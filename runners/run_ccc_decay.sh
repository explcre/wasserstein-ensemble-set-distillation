#!/bin/bash
# EXP-17 -- CCC with WKD'S OWN LEG SCHEDULE (--ccc_decay_frac). The one CCC variation nobody has tried.
#
# MECHANISM. Every CCC result we have is a small positive that never separates from zero (gamma=0.3: +0.0015 at
# 0.73se). That is the signature of a leg whose sign FLIPS during training: helpful EARLY, when the student's
# delta direction is still wrong and a correlation term supplies directional shaping; harmful LATE, when the
# direction is right and the leg fights the mean leg's precise fit. A constant weight averages those two regimes
# to ~zero -- which is exactly what we measure.
# THE FIX IS THE PARENT METHOD'S OWN: WKD-F's official CIFAR config decays its feature leg to zero over the last
# 37.5% of training (COSINE_DECAY_EPOCH 150 of EPOCHS 240), and §6gz-combined-diagnosis measured a leg's gradient
# share swinging 127x inside 1000 steps -- so a weight fixed at step 1 governs nothing later.
# decay_frac f => constant until f*steps, then cosine to zero. Sweep f in {0.3, 0.6} at the calibrated gamma=0.3.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else
SSD=$SCD_DATA; REPO=$SCD_REPO
RUNS=$SCD_RUNS/ccc_decay; PY=$SCD_PYTHON
mkdir -p "$RUNS/logs"
export WANDB_MODE=online WANDB_PROJECT=scdistill-cell WANDB_ENTITY=$WANDB_ENTITY
export WANDB_DIR=$SCD_WORK/wandb; mkdir -p "$WANDB_DIR"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HOME=$SCD_WORK/hf_cache
i=0
for F in 0.3 0.6; do for SEED in 0 1 2; do
  ROOT="$RUNS/decay${F}_seed${SEED}"; [ -d "$ROOT" ] && continue
  mkdir -p "$ROOT"; GPU=$((i % 8)); i=$((i+1))
  echo "[launch $(date -u +%H:%M:%SZ)] gpu$GPU ccc_decay_frac=$F seed$SEED"
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY "$REPO/experiments/m7_fewshot_distill.py" \
      --truth "$SSD/arc_data/tahoe_holdout_h5ad/c26.h5ad" --plate_filter plate10 --train_plates all \
      --split_toml "$SSD/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml" \
      --teacher_sim "$SSD/scdistill_fewshot/C32_simulated_fewshot.h5ad" --fewshot_test_only \
      --line C32 --dim 2000 --student_arch state_xs --kd_space raw \
      --steps 800000 --val_frac 0.15 --eval_every 1000 --val_policy strict --val_target own \
      --early_stop_patience 200 --early_stop_min_delta 1e-4 --early_stop_ema 0.3 \
      --early_stop_min_steps 120000 --resume_ckpt_every 20000 \
      --wkdf_gamma 1.0 --wkdf_ratio 2.0 --ccc_gamma 0.3 --dnorm_gamma 0 --ccc_decay_frac "$F" \
      --val_metric pearson_delta --wandb --bs 256 --n_cells 300 --n_eval_cells 500 \
      --seed "$SEED" --arms distilled_plus_wkdf_ccc \
      --out "$ROOT" --emit_adata "$ROOT/adata" > "$RUNS/logs/decay${F}_seed${SEED}.log" 2>&1 &
  echo "$!" > "$ROOT/pid"; sleep 12
done; done
echo "[ccc_decay] launched"
