#!/bin/bash
# shapeC seed 4 hit the 800k ceiling still improving (best 783k, undertrained=True). Resume it from its own checkpoint
# (opt+step+RNG+best-val tracker restored) to a 2.4M backstop so it early-stops like the other nine runs. Flags are
# train_arm.sh's shapeC line verbatim; only --steps and --resume_from differ.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else
D=$SCD_DATA; REPO=$SCD_REPO; PY=$SCD_PYTHON
OLD=$SCD_REB_TRAIN/shapeC_seed4; ROOT=$SCD_REB_TRAIN/shapeC_seed4_r2400k; mkdir -p $ROOT
export WANDB_MODE=online WANDB_PROJECT=scdistill-cell WANDB_ENTITY=${WANDB_ENTITY:-} WANDB_DIR=$SCD_WORK/wandb OMP_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0
$PY $REPO/experiments/m7_fewshot_distill.py \
    --truth $D/arc_data/tahoe_holdout_h5ad/c26.h5ad --plate_filter plate10 --train_plates all \
    --split_toml $D/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml \
    --teacher_sim $D/scdistill_fewshot/C32_simulated_fewshot.h5ad --fewshot_test_only \
    --line C32 --dim 2000 --student_arch state_xs --kd_space raw \
    --steps 2400000 --val_frac 0.15 --eval_every 1000 --val_policy strict --val_target own \
    --early_stop_patience 200 --early_stop_min_delta 1e-4 --early_stop_ema 0.3 \
    --early_stop_min_steps 120000 --resume_ckpt_every 20000 \
    --wkdf_gamma 1.0 --wkdf_ratio 2.0 --wkdf_shape_gamma 1329 --wkdf_shape_mode centred \
    --val_metric pearson_delta --wandb --bs 256 --n_cells 300 --n_eval_cells 500 \
    --seed 4 --arms distilled_plus_wkdf_shape --resume_from $OLD --out $ROOT > $ROOT/train.log 2>&1
rc=$?; grep -E "\[resume\]|\[conv\]|Traceback" $ROOT/train.log | tail -4; exit $rc
