#!/bin/bash
#SBATCH --job-name=scd_imgkd-ensemble
#SBATCH --partition=$SLURM_ACCOUNT.p
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-01:00:00
#SBATCH --nodelist=node-a
#SBATCH --output=$SCD_REPO/logs/imgkd_%x_%j.log
set -euo pipefail
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
cd $SCD_REPO
$SCD_PYTHON image_kd/ensemble_analysis.py
echo "[done] $(date -Is)"
