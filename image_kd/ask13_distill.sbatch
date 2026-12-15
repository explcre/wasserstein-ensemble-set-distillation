#!/bin/bash
#SBATCH --partition=$SLURM_ACCOUNT.p
#SBATCH --gres=gpu:1
#SBATCH --nodelist=node-c
#SBATCH --cpus-per-task=6
#SBATCH --time=30-00:00:00
#SBATCH --output=$SCD_WORK/imgkd_nfs/ask13_runs/slurm-%x-%j.out
# ASK-13 distil-ensemble: one fresh RN8x4 vs a K-pooled WKD-F teacher.
# Args via env: K_SEEDS (space list), STUDENT_SEED, OUTDIR, EPOCHS(optional)
set -e
PY=$SCD_PYTHON
REPO=$SCD_REPO
EPOCHS=${EPOCHS:-240}
export WANDB_MODE=${WANDB_MODE:-online}
export PYTHONUNBUFFERED=1
mkdir -p "$OUTDIR"
echo "host=$(hostname) gpu=$CUDA_VISIBLE_DEVICES K_SEEDS=[$K_SEEDS] student_seed=$STUDENT_SEED out=$OUTDIR epochs=$EPOCHS"
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader || true
cd "$REPO"
$PY image_kd/distill_ensemble.py \
  --epochs "$EPOCHS" \
  --seed "$STUDENT_SEED" \
  --member-seeds $K_SEEDS \
  --out "$OUTDIR" \
  --wandb $EXTRA_ARGS
echo "=== JOB DONE $(date) ==="
