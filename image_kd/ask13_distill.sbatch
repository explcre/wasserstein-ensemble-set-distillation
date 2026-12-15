#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --time=30-00:00:00
#SBATCH --output=logs/ask13_%x_%j.log
# ASK-13 distil-ensemble: one fresh RN8x4 vs a K-pooled WKD-F teacher.
# Args via env: K_SEEDS (space list), STUDENT_SEED, OUTDIR, EPOCHS (optional), EXTRA_ARGS (optional, passed
# through to distill_ensemble.py). See ENVIRONMENT.md, "Per-job variables".
set -e
mkdir -p logs

# SUBMIT WITH:  bash runners/slurm_submit.sh image_kd/ask13_distill.sbatch
# Nothing cluster-specific is set in the #SBATCH lines above: Slurm does not expand shell variables there, so a
# `--partition` directive naming one is submitted as that literal text and is silently wrong rather than
# rejected. The queue, account and QoS come from config.env and reach sbatch through the input variables
# sbatch(1) documents -- SBATCH_PARTITION / SBATCH_ACCOUNT / SBATCH_QOS (README.md, "Running the SLURM
# scripts"). Plain `sbatch` works too if you export those yourself and `mkdir -p logs` first: Slurm opens
# the --output file before this script's first line runs.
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
