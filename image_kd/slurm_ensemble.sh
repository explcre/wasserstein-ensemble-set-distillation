#!/bin/bash
#SBATCH --job-name=scd_imgkd-ensemble
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-01:00:00
#SBATCH --output=logs/imgkd_%x_%j.log
set -euo pipefail
mkdir -p logs

# SUBMIT WITH:  bash runners/slurm_submit.sh image_kd/slurm_ensemble.sh
# Nothing cluster-specific is set in the #SBATCH lines above: Slurm does not expand shell variables there, so a
# `--partition` directive naming one is submitted as that literal text and is silently wrong rather than
# rejected. The queue, account and QoS come from config.env and reach sbatch through the input variables
# sbatch(1) documents -- SBATCH_PARTITION / SBATCH_ACCOUNT / SBATCH_QOS (README.md, "Running the SLURM
# scripts"). Plain `sbatch` works too if you export those yourself and `mkdir -p logs` first: Slurm opens
# the --output file before this script's first line runs.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
cd $SCD_REPO
$SCD_PYTHON image_kd/ensemble_analysis.py
echo "[done] $(date -Is)"
