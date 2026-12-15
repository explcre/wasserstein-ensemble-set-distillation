#!/bin/bash
#SBATCH --job-name=scd_state-nsweep
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=72:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/state_nsweep_%A_%a.log
set -euo pipefail
mkdir -p logs

# SUBMIT WITH:  bash runners/slurm_submit.sh runners/lab_slurm/slurm_state_nsweep.sh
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
# THE PAPER'S CENTRAL QUANTITATIVE CLAIM -- and it can fail.
#
# 6cp measured, under the solid protocol, at N = 397 real cells per drug:
#     state_xs   teacher-free bar   0.4607     REAL teacher   0.4535    (gain -0.007  == NOTHING)
#                                              DERANGE null   0.2894    (real - derange: t = +3.92)
# i.e. the teacher's drug knowledge is REAL, CORRECT and RECEIVABLE (destroying it costs 0.171) -- and yet it
# BUYS NOTHING, because 397 real cells already say everything it says. That is the redundancy-with-labels
# mechanism (6bp), now with a positive control.
#
# THE PREDICTION THAT FOLLOWS, AND THE ONE THAT MATTERS:
#     "KD's value is a function of how much the labels ALREADY tell you -- it must matter most where supervision
#      is SCARCE."
# We have only ever measured at N = 397, which is precisely the regime where the theory says the teacher CANNOT
# pay. So sweep the label budget:
#
#     N in {8, 32, 128, 397}
#
#   PREDICTED: (distilled_plus_N - fromscratch_N) is LARGE and POSITIVE at small N and DECAYS to ~0 by N=397.
#   N* = the N at which real cells overtake the teacher = the DATA-EQUIVALENT VALUE OF THE FOUNDATION MODEL:
#        "this FM's pretraining is worth about N* real cells of the target cell line."
#   FALSIFIED IF: the gain is ~0 at EVERY N. Then the teacher is redundant even against 8 real cells, and the
#        FM's zero-shot prediction is worth less than a handful of measurements. That is a publishable negative,
#        and it must be reported as such -- this is pre-registered (6cp) and may not be reinterpreted afterwards.
#
# ARMS (array id):  0 = REAL teacher    1 = DERANGE null
# The null is carried at EVERY N because the gain must be shown to be KNOWLEDGE at the N where it appears --
# a gain at small N that a knowledge-free teacher reproduces is a manifold/regularisation prior, not the FM.
#
# ---------------------------------------------------------------------------------------------------------
# WHY --val_policy run_off, AND WHY THAT IS THE HONEST CHOICE.
# `fromscratch_8` CANNOT be validated -- you cannot hold out 16 cells of 8. The 6ci audit showed that a per-arm
# fallback would then give best-checkpoint protection to `distilled` (300 teacher cells) and DENY it to the
# small-N REAL-cell arms, letting exactly those arms overfit (the regime that took the MLP to R2_w = -20.03).
# Since N* = min{N : fromscratch_N >= distilled}, crushing the small-N real arms while protecting the teacher
# arm pushes **N* UP** -- i.e. it would bias the headline claim IN THE FOUNDATION MODEL'S OWN FAVOUR.
# `run_off` disables validation for the WHOLE run: a uniform fixed budget for every arm. Uniform is FAIR.
# The run is honestly a fixed-budget run, and summary.json records `val_policy` so it can never be mistaken for
# a converged one.
# ---------------------------------------------------------------------------------------------------------
# =============================================================================================================

source "$SCD_REPO/runners/lab_slurm/preflight.sh"

SIM=$(need_file "$SSD/scdistill_m1b/C32_simulated.h5ad" "teacher sim h5ad")
OUTROOT=$SSD/state_nsweep

case "${SLURM_ARRAY_TASK_ID}" in
  0) NULL=none ;;
  1) NULL=derange ;;
  *) echo "FATAL: bad array id"; exit 1 ;;
esac
echo "########## TEACHER = $NULL ##########"

# ---------------------------------------------------------------------------------------------------------
# BUDGET ROBUSTNESS -- because `run_off` makes --steps a confound, we must SHOW the conclusion does not depend
# on it rather than hope so.
#
# With validation off, every arm gets a FIXED budget and its FINAL checkpoint. That is fair (uniform), but it
# reintroduces exactly the confound the val-selection was built to kill: at too few steps the big-cloud arms
# (`distilled`, 300 teacher cells) are under-trained; at too many, the small-N real arms (`fromscratch_8`, 8
# cells) overfit. Either direction MOVES N*. So we do not pick one budget and hope -- we sweep it:
#
#   headline    : steps = 1500, seeds {0,1,2}       <- the number we report
#   robustness  : steps = 750 and 3000, seed 0      <- N* must be STABLE across a 4x budget range
#
# If N* moves materially across the budget sweep, then N* is an artefact of --steps and MAY NOT BE REPORTED as
# the data-equivalent value of the FM. That is a STOP condition, pre-registered here, not a knob to tune.
# ---------------------------------------------------------------------------------------------------------
cd $REPO/experiments
run_one() {   # run_one <steps> <seed>
  local STEPS=$1 SEED=$2
  local OUT=$OUTROOT/${NULL}_state_xs_s${STEPS}_seed${SEED}
  [ -f "$OUT/summary.json" ] && { echo "[skip] $NULL steps=$STEPS seed=$SEED"; return 0; }
  echo "########## teacher=$NULL arch=state_xs Ns=8,32,128,397 steps=$STEPS seed=$SEED (strict, fixed budget) ##########"
  $PY m5_fair_distillation.py \
      --line C32 --dim 2000 --Ns 8,32,128,397 --max_drugs 30 \
      --protocol strict --val_frac 0.15 --val_policy run_off --steps "$STEPS" \
      --student_arch state_xs --state_sim "$SIM" \
      --null_teacher "$NULL" --seed "$SEED" --out "$OUT"
}

for SEED in 0 1 2; do run_one 1500 "$SEED"; done      # headline (3 seeds)
for STEPS in 750 3000; do run_one "$STEPS" 0; done    # budget robustness (seed 0)
echo "[state-nsweep] teacher=$NULL DONE -> $OUTROOT"
