#!/bin/bash
# THE ENSEMBLE, ON A PROPERLY-TUNED BASELINE: six seeds through the WKD AUTHORS' OWN TRAINER AND CONFIG.
#
# WHY THIS RUN EXISTS. Our first CIFAR pool used the in-shim WKD-F arm, whose students score 73.5 while WKD-F
# publishes 76.77. They are NOT undertrained -- every run completed all 240 epochs and all three LR decays -- but
# the shim deviates from the authors' config in exactly two documented ways, and together those are worth about
# three points:
#   * PROJECTOR: their config says "conv1x1", the shim says "none". At this pair the student and teacher last-stage
#     maps are both (256,8,8), so an adapter is not needed to align channels -- but a learned 1x1 conv still gives
#     the feature loss a degree of freedom it otherwise lacks.
#   * COSINE_DECAY_EPOCH 150: their `WKD.forward_train` cosine-decays the feature weight after epoch 150 (and calls
#     `student.eval()` for the teacher-matching pass). The shim does neither, so our CE never gets the late
#     free rein theirs does.
# Everything else already matched field for field: batch 64, 240 epochs, LR 0.05, decay [150,180,210] x0.1,
# wd 5e-4, momentum 0.9, WKD_FEAT_WEIGHT 0.08, MEAN_COV_RATIO 4.0, EPS 1e-5, HINT_LAYER -1, SPATIAL_GRID 1,
# CE_WEIGHT 1.0, WKD_LOGIT_WEIGHT 0.0.
#
# So this run changes nothing of ours: it uses `repos/WKD/tools/train.py` and
# `configs/cifar100/wkd_f/res32x4_res8x4.yaml` UNTOUCHED, overriding only EXPERIMENT.SEED (their trainer already
# seeds from it -- `set_seed(cfg.EXPERIMENT.SEED)` at train.py:92, plus a seeded DataLoader generator and
# worker_init_fn, so their runs are reproducible by construction and we simply vary the number).
#
# WHY IT MATTERS FOR THE CLAIM. "You ensembled students that were 3 points below the published baseline" is a fair
# objection, and the only clean answer is to ensemble students that ARE at the published baseline. If the pool
# still beats them, the result stands on a properly-tuned baseline. If the gain shrinks, that is worth knowing and
# reporting -- a well-tuned model may leave less seed variance on the table, which is itself a finding.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else
WKD=$SCD_REPO/repos/WKD
OUT=$SCD_RUNS/imgkd_official
PY=$SCD_PYTHON
mkdir -p "$OUT/logs"

# Their trainer resolves the teacher relative to its OWN repo root, and their data loader wants ./data.
ln -sfn $SCD_REPO/repos/mdistiller/download_ckpts "$WKD/download_ckpts"
mkdir -p "$WKD/data"
ln -sfn $SCD_DATA/cifar/cifar-100-python "$WKD/data/cifar-100-python"
ln -sfn $SCD_DATA/cifar/cifar-100-python.tar.gz "$WKD/data/cifar-100-python.tar.gz"

NSEED=${NSEED:-6}
GPUS=(4 5 6 7)
i=0
for S in $(seq 0 $((NSEED-1))); do
  GPU=${GPUS[$((i % ${#GPUS[@]}))]}; i=$((i+1))
  NAME="wkdf_official_seed$S"
  echo "[launch $(date -u +%H:%M:%SZ)] gpu$GPU  $NAME"
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY $SCD_WORK/wkd_official_entry.py \
      --cfg "$WKD/configs/cifar100/wkd_f/res32x4_res8x4.yaml" \
      EXPERIMENT.SEED $S \
      EXPERIMENT.NAME "$NAME" \
      LOG.PREFIX "$OUT" \
      LOG.WANDB False \
      DATASET.NUM_WORKERS 4 \
      > "$OUT/logs/$NAME.log" 2>&1 &
  sleep 5
done
echo "[wkd-official] launched $NSEED seeds on GPUs ${GPUS[*]}"
