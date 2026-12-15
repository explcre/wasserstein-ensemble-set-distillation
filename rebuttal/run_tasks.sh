#!/bin/bash
# The rebuttal emission campaign: one line of a rebuttal/tasks*.tsv per task (tag, seed, member dirs, score,
# extra trainer flags), each handed to emit_one.sh. Refuses to run unless smoke.sh reproduced the K-curve's K1
# point exactly. The campaign ran these as one cluster array job per tasks file; any scheduler works:
#
#   run_tasks.sh <tasks.tsv> <line>      e.g. an array job with <line> = $SLURM_ARRAY_TASK_ID
#   run_tasks.sh <tasks.tsv> all         every line, one after the other
#
# Paths in the TSVs are written against $SCD_RUNS (the frozen-protocol run tree the release runners write),
# $SCD_REB_TRAIN (train_arm.sh) and $SCD_REPO, and are expanded here; nothing else in a line is touched.
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$R/_env.sh"   # paths + identity come from config.env, nowhere else
TSV=$1; WHICH=${2:?usage: run_tasks.sh <tasks.tsv> <line|all>}
[ -f "$SCD_REB_OUT/SMOKE_OK" ] || { echo "smoke did not pass; refusing (run rebuttal/smoke.sh first)"; exit 1; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0
expand () { local s=$1
  s=${s//'$SCD_REB_TRAIN'/"$SCD_REB_TRAIN"}; s=${s//'$SCD_RUNS'/"$SCD_RUNS"}; s=${s//'$SCD_REPO'/"$SCD_REPO"}
  printf '%s' "$s"; }
one () {
  local LINE TAG SEED DIRS SCORE EXTRA
  LINE=$(sed -n "${1}p" "$TSV")
  [ -n "$LINE" ] || { echo "[task $1] no such line in $TSV"; return 1; }
  IFS=$'\t' read -r TAG SEED DIRS SCORE EXTRA <<< "$LINE"
  DIRS=$(expand "$DIRS"); EXTRA=$(expand "${EXTRA:-}")
  echo "[task $1] $TAG seed=$SEED score=$SCORE extra=$EXTRA $(date -u +%FT%TZ)"
  # shellcheck disable=SC2086
  bash "$R/emit_one.sh" "$TAG" "$SEED" "$DIRS" "$SCORE" $EXTRA
  local rc=$?
  echo "[task $1] end rc=$rc $(date -u +%FT%TZ)"
  return $rc
}
if [ "$WHICH" = all ]; then
  st=0; for i in $(seq 1 "$(wc -l < "$TSV")"); do one "$i" || st=1; done; exit $st
fi
one "$WHICH"
