#!/bin/bash
# EXP-11 -- WKD-F's OWN mis-specified hyperparameter: --wkdf_ratio, at convergence.
#
# WHY THIS IS THE BEST USE OF IDLE CAPACITY. Measured at convergence on the real artifacts, the two legs are
#     ratio * mean_leg = 1.220        std_leg = 5.344
# so the STD LEG CARRIES 81% OF THE LOSS VALUE. But the metric reads the student's cloud ONLY through its per-gene
# mean, and the cloud's higher moments enter only via that mean's sampling variance, measured at ||z_c||^2=0.0243
# => any second-moment-only change is capped at +-0.0036. So ratio=2 -- inherited VERBATIM from WKD's ImageNet
# yaml, an image-classification setting -- spends ~81% of the objective on a quantity this metric caps at 0.004.
# Adam is invariant to the overall loss scale but NOT to the ratio between legs, so this is a live, untuned knob
# on the PARENT METHOD's own hyperparameter, and it publishes either way.
#
# HONEST PRIOR. --wkdf_ratio 4 screened at +0.0237 (+1.75se) but at 1500 CPU steps only, and this project's
# screen->convergence record is 0 for 3 (fusion, Laplacian, Fisher-SAM). So this is a real shot, not a safe bet.
#
# Placed on the two UNDER-LOADED GPUs (gpu7 had 1 proc/32% util, gpu3 had 2/70%) rather than round-robin, because
# five independent launchers had left the box unbalanced at 3,3,3,2,2,2,2,1.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else
SSD=$SCD_DATA; REPO=$SCD_REPO
RUNS=$SCD_RUNS/wkdf_ratio; PY=$SCD_PYTHON
mkdir -p "$RUNS/logs"
export WANDB_MODE=online WANDB_PROJECT=scdistill-cell WANDB_ENTITY=$WANDB_ENTITY
export WANDB_DIR=$SCD_WORK/wandb; mkdir -p "$WANDB_DIR"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HOME=$SCD_WORK/hf_cache
launch () {  # <ratio> <seed> <gpu>
  local R=$1 SEED=$2 GPU=$3
  local ROOT="$RUNS/ratio${R}_seed${SEED}"
  [ -d "$ROOT" ] && { echo "[skip] ratio$R seed$SEED"; return 0; }
  mkdir -p "$ROOT"
  echo "[launch $(date -u +%H:%M:%SZ)] gpu$GPU wkdf_ratio=$R seed$SEED"
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY "$REPO/experiments/m7_fewshot_distill.py" \
      --truth "$SSD/arc_data/tahoe_holdout_h5ad/c26.h5ad" --plate_filter plate10 --train_plates all \
      --split_toml "$SSD/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml" \
      --teacher_sim "$SSD/scdistill_fewshot/C32_simulated_fewshot.h5ad" --fewshot_test_only \
      --line C32 --dim 2000 --student_arch state_xs --kd_space raw \
      --steps 800000 --val_frac 0.15 --eval_every 1000 --val_policy strict --val_target own \
      --early_stop_patience 200 --early_stop_min_delta 1e-4 --early_stop_ema 0.3 \
      --early_stop_min_steps 120000 --resume_ckpt_every 20000 \
      --wkdf_gamma 1.0 --wkdf_ratio "$R" \
      --val_metric pearson_delta --wandb --bs 256 --n_cells 300 --n_eval_cells 500 \
      --seed "$SEED" --arms distilled_plus_wkdf \
      --out "$ROOT" --emit_adata "$ROOT/adata" > "$RUNS/logs/ratio${R}_seed${SEED}.log" 2>&1 &
  echo "$!" > "$ROOT/pid"; sleep 20
}
launch 4 0 7
launch 4 1 7
launch 4 2 3
echo "[ratio] launched"
