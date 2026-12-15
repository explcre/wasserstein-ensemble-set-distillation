#!/bin/bash
# =============================================================================================================
# EXP-8 — escalate the two TIES to n=5, using GPUs that are otherwise idle while EXP-7's ~500 GB downloads.
#
# Both winners of their families currently sit at n=3 with mean delta -0.0007:
#   MMD  @ bw_scale 3.0, gamma 1.0   (EXP-3; calibrating the bandwidth was worth +0.0066)
#   CCC  @ ccc_gamma 0.3            (EXP-4/6; the X-Cell-motivated concordance arm)
# n=3 gives se ~0.002-0.004 here, which is enough to call a tie but NOT the n>=5 that ONBOARDING §6 requires for
# a headline. Adding seeds 3 and 4 makes each n=5 paired against EXP-1's CERTIFIED dps seeds 3/4 (0.8974/0.8847),
# so both become publication-grade rows in the refutation table rather than "ties at n=3".
#
# This cannot produce a positive result -- it hardens negatives. It is queued here only because the alternative
# is idle silicon: EXP-7 (cross-line OPD) is blocked on data transfer, not compute.
# =============================================================================================================
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else

SSD=$SCD_DATA
REPO=$SCD_REPO
RUNS=$SCD_RUNS/tie_escalation
PY=$SCD_PYTHON
LOGS=$RUNS/logs
mkdir -p "$LOGS"

TRUTH=$SSD/arc_data/tahoe_holdout_h5ad/c26.h5ad
TOML=$SSD/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml
SIM=$SSD/scdistill_fewshot/C32_simulated_fewshot.h5ad
for f in "$TRUTH" "$TOML" "$SIM"; do [ -f "$f" ] || { echo "FATAL: missing $f" >&2; exit 1; }; done

export WANDB_MODE=online WANDB_PROJECT=scdistill-cell WANDB_ENTITY=$WANDB_ENTITY
export WANDB_DIR=$SCD_WORK/wandb
mkdir -p "$WANDB_DIR"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_HOME=$SCD_WORK/hf_cache

# "<kind>:<seed>:<gpu>"   kind = mmdbw3 | ccc03
QUEUE=("mmdbw3:3:0" "mmdbw3:4:1" "ccc03:3:2" "ccc03:4:3")

for SPEC in "${QUEUE[@]}"; do
  KIND=$(echo "$SPEC" | cut -d: -f1)
  SEED=$(echo "$SPEC" | cut -d: -f2)
  GPU=$(echo "$SPEC" | cut -d: -f3)
  case "$KIND" in
    mmdbw3) ARM=distilled_plus_wkdf_mmd; EXTRA="--mmd_gamma 1.0 --mmd_bw_scale 3.0" ;;
    ccc03)  ARM=distilled_plus_wkdf_ccc; EXTRA="--ccc_gamma 0.3 --dnorm_gamma 0" ;;
    *) echo "unknown kind $KIND" >&2; continue ;;
  esac
  ROOT="$RUNS/${KIND}_seed${SEED}"
  if [ -d "$ROOT" ]; then echo "[skip] $KIND seed$SEED already launched/done"; continue; fi
  mkdir -p "$ROOT"
  echo "[launch $(date -u +%H:%M:%SZ)] gpu$GPU  $KIND seed$SEED -> $ROOT"
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY "$REPO/experiments/m7_fewshot_distill.py" \
      --truth "$TRUTH" --plate_filter plate10 --train_plates all \
      --split_toml "$TOML" --teacher_sim "$SIM" --fewshot_test_only \
      --line C32 --dim 2000 --student_arch state_xs --kd_space raw \
      --steps 800000 --val_frac 0.15 --eval_every 1000 --val_policy strict --val_target own \
      --early_stop_patience 200 --early_stop_min_delta 1e-4 --early_stop_ema 0.3 \
      --early_stop_min_steps 120000 --resume_ckpt_every 20000 \
      --wkdf_gamma 1.0 --wkdf_ratio 2.0 $EXTRA \
      --val_metric pearson_delta --wandb --bs 256 --n_cells 300 --n_eval_cells 500 \
      --seed "$SEED" --arms "$ARM" \
      --out "$ROOT" --emit_adata "$ROOT/adata" \
      > "$LOGS/${KIND}_seed${SEED}.log" 2>&1 &
  echo "$!" > "$ROOT/pid"
  sleep 20
done
echo "[tie-escalation] ALL ${#QUEUE[@]} RUNS LAUNCHED"
