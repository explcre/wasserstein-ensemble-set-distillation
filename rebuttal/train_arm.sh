#!/bin/bash
# Train ONE Table-2 arm at one seed under the frozen protocol (the release runners' flags, field for field),
# with the arm-defining flags taken from the W&B config diff of that arm's seed-0 run against the baseline:
#   ratio4  --wkdf_ratio 4.0                 (piuuxg8q)
#   rb      --wkdf_exact_target              (cijm2n0v)
#   cccCb05 --ccc_gamma 0.3 --ccc_cb_power 0.5, arm distilled_plus_wkdf_ccc   (fm2z1d3x)
#   calib   --calib_frac 0.10                (2hdbjnio)
#   base    (none)
#   ot3/ot27 entropic OT at blur 9/3 and 9*3 (the B200 arm used the median-heuristic blur 9; run_beyondw_full.sh)
#   shapeC/S dps + sliced-W (centred) / shape residual (standardized) at the PRE-REGISTERED gradient-parity weights
#            0.0219*||grad wkdf||/||grad SW|| = 1329 / 268 (re-measured 10-26, rebuttal/logs/parity_337032.log)
#   statem1/statem3  the baseline at the same-size monolith state_m (15.7M), lr 1e-4 / 3e-4: the LRs at which the
#            hardened ladder converged (0.884 / 0.883); the default 1e-3 diverges at this size (0.582)
# usage: train_arm.sh <arm> <seed>
set -uo pipefail
ARM=$1; SEED=$2; S=state_xs
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else
D=$SCD_DATA; REPO=$SCD_REPO; PY=$SCD_PYTHON
case $ARM in
  ratio4)  X=(--wkdf_ratio 4.0); A=distilled_plus_wkdf ;;
  rb)      X=(--wkdf_ratio 2.0 --wkdf_exact_target); A=distilled_plus_wkdf ;;
  cccCb05) X=(--wkdf_ratio 2.0 --ccc_gamma 0.3 --ccc_cb_power 0.5 --dnorm_gamma 0); A=distilled_plus_wkdf_ccc ;;
  calib)   X=(--wkdf_ratio 2.0 --calib_frac 0.10); A=distilled_plus_wkdf ;;
  base)    X=(--wkdf_ratio 2.0); A=distilled_plus_wkdf ;;
  statem1) X=(--wkdf_ratio 2.0 --lr 1e-4); A=distilled_plus_wkdf; S=state_m ;;
  statem3) X=(--wkdf_ratio 2.0 --lr 3e-4); A=distilled_plus_wkdf; S=state_m ;;
  ot3)     X=(--wkdf_ratio 2.0 --sinkhorn_gamma 1.0 --sinkhorn_blur 3); A=distilled_plus_wkdf_sinkhorn ;;
  ot27)    X=(--wkdf_ratio 2.0 --sinkhorn_gamma 1.0 --sinkhorn_blur 27); A=distilled_plus_wkdf_sinkhorn ;;
  shapeC)  X=(--wkdf_ratio 2.0 --wkdf_shape_gamma 1329 --wkdf_shape_mode centred); A=distilled_plus_wkdf_shape ;;
  shapeS)  X=(--wkdf_ratio 2.0 --wkdf_shape_gamma 268 --wkdf_shape_mode standardized); A=distilled_plus_wkdf_shape ;;
  *) echo "unknown arm $ARM"; exit 2 ;;
esac
ROOT=$SCD_REB_TRAIN/${ARM}_seed${SEED}
[ -f "$ROOT/summary.json" ] && { echo "[skip] $ROOT done"; exit 0; }
mkdir -p "$ROOT"
export WANDB_MODE=online WANDB_PROJECT=scdistill-cell WANDB_ENTITY=${WANDB_ENTITY:-} WANDB_DIR=$SCD_WORK/wandb
mkdir -p "$WANDB_DIR"
$PY "$REPO/experiments/m7_fewshot_distill.py" \
    --truth $D/arc_data/tahoe_holdout_h5ad/c26.h5ad --plate_filter plate10 --train_plates all \
    --split_toml $D/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml \
    --teacher_sim $D/scdistill_fewshot/C32_simulated_fewshot.h5ad --fewshot_test_only \
    --line C32 --dim 2000 --student_arch $S --kd_space raw \
    --steps ${STEPS:-800000} ${STEPS:+--allow-short} --val_frac 0.15 --eval_every 1000 --val_policy strict --val_target own \
    --early_stop_patience 200 --early_stop_min_delta 1e-4 --early_stop_ema 0.3 \
    --early_stop_min_steps 120000 --resume_ckpt_every 20000 \
    --wkdf_gamma 1.0 "${X[@]}" \
    --val_metric pearson_delta --wandb --bs 256 --n_cells 300 --n_eval_cells 500 \
    --seed "$SEED" --arms "$A" --out "$ROOT" > "$ROOT/train.log" 2>&1
echo "[$ARM s$SEED] rc=$? $(grep -E '\[conv\]' $ROOT/train.log | tail -1)"
