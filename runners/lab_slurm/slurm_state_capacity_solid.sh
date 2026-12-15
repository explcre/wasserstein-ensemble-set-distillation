#!/bin/bash
#SBATCH --job-name=scd_state-capacity
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --array=0-1%2
#SBATCH --output=logs/state_capacity_%A_%a.log
set -euo pipefail
mkdir -p logs

# SUBMIT WITH:  bash runners/slurm_submit.sh runners/lab_slurm/slurm_state_capacity_solid.sh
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
# THE CAPACITY / ARCHITECTURE SWEEP -- AND IT HAS NEVER BEEN RUN UNDER A TRUSTWORTHY PROTOCOL.
#
# WHAT WE HAVE:
#   * SOLID protocol (248009, strict + val-selected): ONLY `mlp` and `state_xs`.
#   * LEGACY (247759, cancelled): mlp / state_xs / state_s -- but under the alphabetically-first 30 drugs, a
#     gene-selection LEAK, a row-order cell split, and a FIXED step budget (6cg/6cf). Not quotable.
#
# THE LEGACY RESULT THAT NEEDS SETTLING: at 1500 steps, `state_s` (5.22M) scored BELOW `state_xs` (3.13M) --
# 0.6110 vs 0.6626 -- which LOOKS like "bigger is worse". It is almost certainly a BUDGET ARTEFACT: 1500 steps
# was tuned for the 2.34M MLP, so the larger model was simply never trained to convergence (6cf). And at 24000
# steps the MLP OVERFITS to R2_w = -20.03. **Both ends of that bracket are wrong, so neither answers the
# capacity question.**
#
# THIS JOB ANSWERS IT. `--val_frac 0.15` returns the BEST-VALIDATION checkpoint, so each architecture peaks at
# ITS OWN step count and the budget CEASES TO BE A CONFOUND rather than being swept. The `[convergence]` line
# reports where each arm actually peaked -- if a size still peaks AT the ceiling it is under-trained and NO
# capacity claim may be made for it (that is a STOP condition, not a result).
#
#   task 0 : state_s   (5.22M -- 1.7x state_xs)
#   task 1 : state_m   (15.70M -- 5.0x state_xs)
# (`mlp` 2.34M and `state_xs` 3.13M are already done under this exact protocol, so the ladder completes itself.)
#
# EACH SIZE CARRIES ITS OWN NULL-TEACHER ARM. The question is not merely "does a bigger student score higher" --
# it is **"does a bigger student RECEIVE MORE OF THE TEACHER'S KNOWLEDGE"**, and only the real-vs-null contrast
# can see that (6de: the raw gain is BLIND to the teacher's knowledge because that knowledge is redundant with
# the labels). Read the paired per-drug contrast (experiments/paired_null_test.py), not the raw score.
#
# PRE-REGISTERED:
#   real-vs-null contrast GROWS with capacity  => capacity buys RECEIVABILITY. The architecture story extends
#        from "attention vs no attention" (mlp t=+0.93 vs state_xs t=+3.94) to a capacity LADDER.
#   contrast FLAT beyond state_xs              => receivability is about the INDUCTIVE BIAS (cross-cell
#        attention), not the parameter count. 3.13M is already enough. Also a clean result.
#   contrast SHRINKS                           => bigger students overfit the teacher's noise. Report it.
# =============================================================================================================

source "$SCD_REPO/runners/lab_slurm/preflight.sh"

SIM=$(need_file "$SSD/scdistill_m1b/C32_simulated.h5ad" "teacher sim h5ad")

# =============================================================================================================
# ★★★★ 6dr — SCORING AGAINST **ARC'S OWN FILE**. THIS IS THE FIX THAT VOIDED THE ENTIRE STATE NEGATIVE.
#
# Every STATE number this project produced was scored against `arc_data/tahoe_data/holdout_plate10.h5`.
# **Arc's pipeline predicts from `arc_data/tahoe_holdout_h5ad/c26.h5ad`.** Two DIFFERENT files, two DIFFERENT
# normalisations of the same nominal "2000 HVGs":
#     c26.h5ad     max   5.54   p99.9  3.05    <- the space the teacher was trained in and predicts in
#     plate10.h5   max 156.67   p99.9  7.20    <- the space we scored it in  (cell-eval REJECTS this: >15)
# Their MEANS agree (0.084), which is why it hid for weeks. Their TAILS differ by 30x.
#
# MEASURED: the SAME teacher, the SAME predictions, only the ground-truth file changed:
#     scored vs plate10 : median R2_w = +0.3413   (BELOW the 0.4607 teacher-free bar -> "no headroom")
#     scored vs c26     : median R2_w = +0.7267   <- **RETRACTED by 6dt. TWO errors in this number.**
#
# ★★★★ 6dt -- THE CORRECTION TO 6dr. 6dr found a REAL bug but drew a WRONG conclusion from it, by repeating the
# EXACT error it was retracting: **comparing a number measured in one space to a bar measured in another.**
#   (a) R2_w is NOT invariant to log1p. c26 = log1p(s_i * plate10). Re-measured on the SAME physical cells:
#                                      plate10(linear)   c26(log)
#         teacher                          +0.2911        +0.5653     the transform moves the teacher UP...
#         oracle: mean of 400 real cells   +0.7888        +0.5242     ...and the LABEL ORACLE DOWN.
#       So the teacher-free bar in log space is ~0.52, NOT the 0.4607 measured on plate10. Carrying 0.4607
#       across the transform is not licensed.
#   (b) A BATCH SHORTCUT inflated it by ~+0.14. c26 holds C32 across ALL 14 PLATES, and **86% of C32 drugs live
#       on exactly ONE plate** -- so drug ~= plate. STATE conditions on real CONTROL cells from the matched
#       batch, so it can score the PLATE OFFSET instead of the DRUG EFFECT:
#         c26, plate-matched (plate10 only) : 0.5653 0.5817 0.6718   <- honest
#         c26, all 14 plates               : 0.8595 0.8029 0.7882   <- +0.14 of batch shortcut
#   => `--plate_filter plate10` recovers the IDENTICAL 150,646 cells, in the CORRECT (log) space, confound-free.
#   => HONEST STATUS: teacher 0.57-0.67 vs a 0.52 label-oracle bar. Plausibly above `fromscratch_397`, but
#      "enormous headroom" is UNSUPPORTED. Seed spread is +-0.06 -- quote >=3 seeds, never 4 decimals of one.
#
# And it handicapped the student ASYMMETRICALLY: `distilled` learns the TEACHER's scale (c26), `fromscratch`
# learns the REAL cells' scale (plate10), and BOTH were evaluated on plate10 -- so only the teacher-supervised
# arm paid a scale penalty it could not fix.
# =============================================================================================================
PLATE=$(need_file "$SSD/arc_data/tahoe_holdout_h5ad/c26.h5ad" "ARC's own C32 file (NOT plate10 -- see 6dr)")

OUTROOT=$SSD/state_solid_c26              # SAME root as 248009 -- the ladder must be directly comparable

case "${SLURM_ARRAY_TASK_ID}" in
  0) ARCH=state_s ;;
  1) ARCH=state_m ;;
  *) echo "FATAL: bad array id"; exit 1 ;;
esac
echo "########## CAPACITY: $ARCH ##########"

cd $REPO/experiments
# EVERY setting is identical to 248009 -- only --student_arch moves. That is what makes the ladder a ladder.
for NULL in none derange pool; do
  for SEED in 0 1 2; do
    OUT=$OUTROOT/${NULL}_${ARCH}_seed${SEED}
    # RESUME-SKIP GUARD (6dw) -- see slurm_state_solid.sh. This sweep SHARES $OUTROOT with it by design, so a
    # single un-filtered summary.json left in that root would be inherited by BOTH ladders without a word.
    if [ -f "$OUT/summary.json" ]; then
      grep -q '"plate_filter": "plate10"' "$OUT/summary.json" \
        || { echo "FATAL: $OUT/summary.json exists but was NOT produced with --plate_filter plate10 (confounded"\
                  " or pre-6dw result). Move it aside; refusing to skip and report a number we did not measure." >&2
             exit 1; }
      echo "[skip] $NULL/$ARCH/s$SEED (verified plate10)"; continue
    fi
    echo "########## arch=$ARCH teacher=$NULL seed=$SEED (strict, val-selected, ceiling 3000) ##########"
    $PY m5_fair_distillation.py \
        --plate "$PLATE" --plate_filter plate10 \
        --line C32 --dim 2000 --Ns 397 --max_drugs 30 \
        --protocol strict --val_frac 0.15 --eval_every 150 --steps 3000 \
        --student_arch "$ARCH" --state_sim "$SIM" \
        --null_teacher "$NULL" --seed "$SEED" --out "$OUT"
  done
done
echo "[state-capacity] $ARCH DONE -> $OUTROOT"
