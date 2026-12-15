#!/bin/bash
#SBATCH --job-name=scd_state-solid
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=72:00:00
#SBATCH --array=0-2%2
#SBATCH --output=logs/state_solid_%A_%a.log
set -euo pipefail
mkdir -p logs

# SUBMIT WITH:  bash runners/slurm_submit.sh runners/lab_slurm/slurm_state_solid.sh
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
# THE PAPER-GRADE STATE RUN. Everything under the SOLID protocol, in ONE self-consistent sweep.
#
# WHY THIS SUPERSEDES 247956/247957 (which were cancelled). Those ran the null-teacher control under the LEGACY
# protocol, to pair with §6cd's legacy bar (0.6626). That contrast would have been VALID -- the protocol defects
# hit the real and null arms identically and largely cancel in the difference -- but it was a DETOUR: it answers
# a question about numbers we will never publish, and we would still have had to re-run everything under
# `strict` afterwards. Going straight to strict costs 3 jobs instead of 5 and answers BOTH the mechanism question
# and the paper's numbers at once.
#
# WHAT "SOLID" MEANS HERE (every one of these was a real defect, found by reading our own data path):
#   --protocol strict   (§6cg)  (a) drugs are a SEEDED RANDOM sample, not the alphabetically-first 30 -- so a
#                                   different --seed REDRAWS the drugs and drug-choice finally enters the error
#                                   bars (under `legacy` the drug set was FIXED, contributing ZERO variance, so
#                                   every +- we ever quoted UNDERSTATED the uncertainty);
#                               (b) HVGs are selected from TRAIN + control cells ONLY -- `legacy` picked the
#                                   top-2000 genes using the TEST half too (a transductive leak);
#                               (c) the cell split is a seeded RANDOM permutation -- `legacy` split by FILE ROW
#                                   ORDER, which tracks well/barcode layout, silently confounding the split with
#                                   batch (and a plate-only baseline already scores ~70% of STATE's headline).
#   --val_frac 0.15     (§6cf)  best-VALIDATION checkpoint, not the final model. `legacy` ran a FIXED step count
#                               with no validation and no selection, which is why 1500 steps UNDER-trains the big
#                               archs while 24000 lets the MLP overfit to R2_w = -20.03. Each arch now peaks at
#                               ITS OWN step count, so the budget stops being a confound.
#                               (§6ci) the run-level val gate REFUSES a config where some arms can be validated
#                               and others cannot -- that asymmetry protected the TEACHER arm and left the
#                               REAL-cell arms free to overfit, biasing N* UPWARD, i.e. in the FM's own favour.
#                               --Ns 397 -> 59 val cells -> every arm validatable. The gate will confirm this.
#
# THE ARMS (array id):  0 = REAL teacher   1 = NULL/derange   2 = NULL/pool
#   derange: every drug gets ANOTHER drug's STATE-predicted cells. Same manifold, same batch structure, same
#            counts -- 91.7% of the teacher's output BY NORM is a shared global cell state (raw per-drug means
#            are cosine 0.993 apart) and derange preserves it BIT-FOR-BIT. Only the drug<->response mapping dies.
#   pool   : cells from the OTHER drugs pooled => the null teacher has NO direction at all. derange SUBSTITUTES a
#            wrong direction; pool REMOVES direction without adding one. They bracket the claim -- run both.
#
# PAIRING. real/derange/pool at the same --seed see the SAME drugs, the SAME split and the SAME student init
# (the null uses its own rng, seed+9973, so it never perturbs the main stream). So the arms are paired
# drug-by-drug and a paired t-test on per-drug scores is legitimate.
#
# PRE-REGISTERED VERDICT (§6ch -- written BEFORE these numbers exist; may not be revised afterwards):
#   derange's distilled_plus_397 ~= real's  => the teacher's gain is a MANIFOLD / REGULARISATION PRIOR, not drug
#                                              knowledge. §6cd RETRACTS, exactly as §6al did.
#   derange's distilled_plus_397 ~= fromscratch's => the gain IS drug-specific knowledge. §6cd STANDS.
#   in between                            => report the decomposition (real - derange)/(real - fromscratch);
#                                              claim neither extreme.
# VALIDITY GATE: `STATE_zeroshot` must be IDENTICAL across all three arms. It is a reference and MUST NOT move
# when the STUDENT's supervision is ablated. If it moves, the run is corrupt (that was bug #1 of the §6ce audit)
# and NO verdict may be read from it.
# =============================================================================================================

# Set the data and checkpoint roots in config.env (SCD_DATA, and SCD_DATA_ALT when the same root is mounted
# at a different absolute path on different nodes) -- this job is not pinned to any machine.
# Shared preflight: resolves $SSD/$PY for THIS node and gives need_file/no_clobber, which fail in
# SECONDS naming the offending path. See labkit.py / preflight.sh -- this bug class killed 5 jobs.
source "$SCD_REPO/runners/lab_slurm/preflight.sh"

REPO=$SCD_REPO
SIM=$SSD/scdistill_m1b/C32_simulated.h5ad
OUTROOT=$SSD/state_solid_c26
SIM=$(need_file "$SIM" "teacher sim h5ad")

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


case "${SLURM_ARRAY_TASK_ID}" in
  0) NULL=none ;;
  1) NULL=derange ;;
  2) NULL=pool ;;
  *) echo "FATAL: bad array id"; exit 1 ;;
esac
echo "########## TEACHER = $NULL ##########"

cd $REPO/experiments
# BOTH arches: the architecture claim (teacher HURTS the mlp, HELPS the state arch) is our most robust result and
# must be re-measured under `strict` before it can be quoted (H2 of the pre-registration).
for ARCH in mlp state_xs; do
  for SEED in 0 1 2; do
    OUT=$OUTROOT/${NULL}_${ARCH}_seed${SEED}
    # RESUME-SKIP GUARD (6dw). The skip keys on null/arch/seed -- NOT on the plate -- and this root is shared
    # with the capacity sweep. A summary.json written WITHOUT --plate_filter (the pooled, batch-confounded
    # protocol: teacher +0.87 vs +0.57) would be silently adopted as the paper's number. Verify, don't assume.
    if [ -f "$OUT/summary.json" ]; then
      grep -q '"plate_filter": "plate10"' "$OUT/summary.json" \
        || { echo "FATAL: $OUT/summary.json exists but was NOT produced with --plate_filter plate10 (confounded"\
                  " or pre-6dw result). Move it aside; refusing to skip and report a number we did not measure." >&2
             exit 1; }
      echo "[skip] $NULL/$ARCH/s$SEED (verified plate10)"; continue
    fi
    echo "########## teacher=$NULL arch=$ARCH seed=$SEED (strict, val-selected) ##########"
    $PY m5_fair_distillation.py \
        --plate "$PLATE" --plate_filter plate10 \
        --line C32 --dim 2000 --Ns 397 --max_drugs 30 \
        --protocol strict --val_frac 0.15 --eval_every 150 --steps 3000 \
        --student_arch "$ARCH" --state_sim "$SIM" \
        --null_teacher "$NULL" --seed "$SEED" --out "$OUT"
  done
done
echo "[state-solid] teacher=$NULL DONE -> $OUTROOT"
