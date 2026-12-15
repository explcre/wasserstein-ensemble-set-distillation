#!/bin/bash
#SBATCH --job-name=scd_state-nullteacher
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/state_null_%A_%a.log
set -euo pipefail
mkdir -p logs

# SUBMIT WITH:  bash runners/slurm_submit.sh runners/lab_slurm/slurm_state_nullteacher.sh
# Nothing cluster-specific is set in the #SBATCH lines above: Slurm does not expand shell variables there, so a
# `--partition` directive naming one is submitted as that literal text and is silently wrong rather than
# rejected. The queue, account and QoS come from config.env and reach sbatch through the input variables
# sbatch(1) documents -- SBATCH_PARTITION / SBATCH_ACCOUNT / SBATCH_QOS (README.md, "Running the SLURM
# scripts"). Plain `sbatch` works too if you export those yourself and `mkdir -p logs` first: Slurm opens
# the --output file before this script's first line runs.
# RECORD, NOT AN ENTRY POINT: the body below sources runners/lab_slurm/preflight.sh, which sources
# c2s_distill/protocol.sh -- a file of the earlier campaign that is not part of this release -- so the job
# stops at that line. The flat runners in runners/ reproduce the same arms (README.md's claim table).

# =============================================================================================================
# THE CONTROL THAT DECIDES WHETHER §6cd IS A CLAIM OR A RETRACTION.
#
# §6cd measured: with a STATE-ARCHITECTURE student, adding the teacher lifts the DEG-weighted median R^2_w from
#   fromscratch_397 = 0.3244  (real labels only, teacher-free bar)
#   -> distilled_plus_397 = 0.6626 +- 0.021   (teacher + labels)     ... +0.338
# while with an MLP student the SAME teacher HURTS (-0.068). Architecture, not the teacher, decided it.
#
# But +0.34 is EXACTLY the shape of a gain our own null-teacher control has already demolished once (§6al: C2S,
# real 0.611 vs NULL 0.559, t=1.09 -- indistinguishable). So §6cd is NOT A CLAIM until a null teacher has been
# run through the IDENTICAL pipeline. This is that run.
#
# THE NULLS (audited, §6ce; they BRACKET the claim -- run both):
#   derange : each drug gets ANOTHER drug's STATE-predicted cells. The cells are still real STATE outputs, so the
#             shared global cell state -- which is 91.7% of the teacher's output BY NORM (raw per-drug means are
#             cosine 0.993 apart) -- is preserved BIT-FOR-BIT. Only the drug<->response mapping dies. Measured:
#             the teacher scores R^2_w +0.342 on its own drug and -0.098 on a wrong one.
#             => It supplies the manifold/regularisation prior IN FULL. If §6cd's gain is that prior, it SURVIVES.
#   pool    : cells sampled from all OTHER drugs pooled => delta ~ 0, i.e. direction REMOVED rather than replaced.
#             derange substitutes a wrong direction and so conflates "removing right signal" with "adding wrong
#             signal"; pool isolates the pure regularisation effect. Complementary, not weaker.
#
# PAIRING. Every setting below is IDENTICAL to the §6cd real run (arch=state_xs, steps=1500, Ns=397, dim=2000,
# max_drugs=30, the same C32_simulated.h5ad at ~300 cells/drug) -- ONLY --null_teacher moves. The null uses its
# own rng (seed+9973), so at a given seed it draws the SAME real-cell subsets and the SAME student init as the
# real run: the arms are paired drug-by-drug, which is what a paired t-test on per-drug scores needs.
# max_drugs is deliberately held at 30 to MATCH the bar -- raising it would break the pairing. A larger-drug run
# comes AFTER the control, not instead of it (§6cd-scale).
#
# READOUT (the pre-registered verdict, written down BEFORE the numbers land):
#   derange's distilled_plus_397 ~ 0.66  => the gain is a MANIFOLD PRIOR, not knowledge. §6cd RETRACTS, as §6al did.
#   derange's distilled_plus_397 ~ 0.32  => the gain IS drug-specific knowledge. §6cd STANDS.
#   (and STATE_zeroshot must print 0.3417 in EVERY arm -- it is the reference and MUST NOT move under the
#    ablation. If it moves, the run is corrupt: that was bug #1 in the §6ce audit.)
# =============================================================================================================

# Set the data and checkpoint roots in config.env (SCD_DATA, and SCD_DATA_ALT when the same root is mounted
# at a different absolute path on different nodes) -- this job is not pinned to any machine.
# Shared preflight: resolves $SSD/$PY for THIS node and gives need_file/no_clobber, which fail in
# SECONDS naming the offending path. See labkit.py / preflight.sh -- this bug class killed 5 jobs.
source "$SCD_REPO/runners/lab_slurm/preflight.sh"

REPO=$SCD_REPO
SIM=$SSD/scdistill_m1b/C32_simulated.h5ad
OUTROOT=$SSD/state_nullteacher          # deliberately NOT results_m5 / state_arch -- must not clobber §6cd

# A rule in a doc is not a guard in the code. Fail HERE, in seconds, not 40 minutes into training.
SIM=$(need_file "$SIM" "teacher sim h5ad")

case "${SLURM_ARRAY_TASK_ID}" in
  0) NULL=derange ;;
  1) NULL=pool ;;
  *) echo "FATAL: bad array id"; exit 1 ;;
esac
echo "########## NULL TEACHER = $NULL ##########"

cd $REPO/experiments
for SEED in 0 1 2; do
  OUT=$OUTROOT/${NULL}_state_xs_seed${SEED}
  [ -f "$OUT/summary.json" ] && { echo "[skip] $NULL seed=$SEED"; continue; }
  echo "########## null=$NULL arch=state_xs steps=1500 Ns=397 seed=$SEED ##########"
  $PY m5_fair_distillation.py \
      --line C32 --dim 2000 --Ns 397 --steps 1500 --max_drugs 30 \
      --student_arch state_xs --state_sim "$SIM" \
      --null_teacher "$NULL" --seed "$SEED" --out "$OUT"
done
echo "[state-nullteacher] $NULL DONE -> $OUTROOT"
