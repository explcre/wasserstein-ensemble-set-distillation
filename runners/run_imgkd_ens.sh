#!/bin/bash
# CROSS-DOMAIN REPLICATION: does prediction-space ensembling beat weight-space averaging on CIFAR-100 image KD?
#
# THE CLAIM UNDER TEST. On the cell side, every objective-side change tied or lost, and the only thing that moved
# the metric was pooling the PREDICTIONS of K independently-trained students (+0.0179 paired, t=13.6, 70/70),
# while averaging their WEIGHTS gave almost nothing (+0.009). Our explanation is that the useful diversity lives
# BETWEEN basins, so it survives output averaging and is destroyed by weight averaging.
#
# That explanation says nothing about single-cell biology. If it is right it must reproduce on a completely
# different task, metric and architecture. So: train K independent RN8x4 students from the SAME RN32x4 teacher
# under WKD-F's own published objective and hyper-parameters, then compare
#     (a) single student                    -- the K individual accuracies
#     (b) prediction-space pool             -- mean softmax over the K students
#     (c) weight-space soup                 -- one student whose weights are the mean of the K
# If (b) > (a) and (b) > (c), the mechanism is cross-domain, and the first objection to the cell-side result
# ("is this an artefact of pearson-delta?") is answered with a different metric entirely (top-1 accuracy).
#
# A soup across independently-initialised runs is EXPECTED to be near-chance -- that is the point: it is the
# clean negative control for "the diversity is between basins", exactly as `wortsman2022soups` requires a shared
# pre-trained initialisation for souping to work at all. We report it as such, not as a strawman.
#
# Everything below the seed is mdistiller's / WKD's own: their teacher checkpoint, their data pipeline, their
# 240-epoch schedule, and WKD-F's own WKDF_WEIGHT 0.08 / WKDF_RATIO 4.0 from their CIFAR-100 config.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else
REPO=$SCD_REPO
PY=$SCD_PYTHON
OUT=$SCD_RUNS/imgkd
CFG=$REPO/image_kd/configs/cifar100/visreg/res32x4_res8x4_wkdf.yaml
mkdir -p "$OUT/logs"

NSEED=${NSEED:-6}
GPUS=(4 5 6 7)

i=0
for S in $(seq 0 $((NSEED-1))); do
  GPU=${GPUS[$((i % ${#GPUS[@]}))]}; i=$((i+1))
  NAME="wkdf_seed$S"
  [ -f "$OUT/cifar100_imgkd/$NAME/student_best" ] && { echo "[skip] $NAME"; continue; }
  echo "[launch $(date -u +%H:%M:%SZ)] gpu$GPU  $NAME"
  CUDA_VISIBLE_DEVICES=$GPU IMGKD_SEED=$S nohup $PY $SCD_WORK/imgkd_seed.py \
      --cfg "$CFG" \
      EXPERIMENT.NAME "$NAME" \
      LOG.PREFIX "$OUT" \
      LOG.WANDB False \
      DATASET.NUM_WORKERS 4 \
      > "$OUT/logs/$NAME.log" 2>&1 &
  echo "$!" > "$OUT/logs/$NAME.pid"
  sleep 5
done
echo "[imgkd] launched $NSEED seeds on GPUs ${GPUS[*]}"
