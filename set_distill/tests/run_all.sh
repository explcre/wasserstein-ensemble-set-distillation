#!/usr/bin/env bash
# Run the CPU correctness tests. CPU is fine; the training environment (torch 2.7, ENVIRONMENT.md) is the
# reference, but the synthetic tests also pass on an older torch.
#
#   $SCD_PYTHON is used if set (config.env), else python3.
#
# Tests 1-4 ship and are self-contained -- synthetic tensors, no dataset, no GPU -- and are the gates on the
# released code. Test 5's file (`test_separation_gate.py`) belongs to the earlier set_distill feasibility study
# and is not part of this release, so it reports as SKIP. Tests 6-8 are that study's learnability and held-out
# gates (set_distill/README.md). Their trainer `set_distill/train.py` ships, but they read the study's dataset,
# which does not (docs/DATA.md says how to obtain it), so they SKIP -- with the reason printed -- when it is
# absent. The dataset counts as present when the PCA-50 cache is already built under $SCD_DATA, or when
# `anndata` and the released teacher eval are both there so `set_distill/data.py` can build the cache.
# A skip is not a pass: it says the gate was not exercised.
# Each test file also prints a "TEST n" line of its own: that n is the campaign's number for the test, not
# its position in the list below, so the two do not always agree.
# Exit status is the number of tests that ran and failed, so it is usable in CI.
set -uo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
PY=${SCD_PYTHON:-python3}
command -v "$PY" >/dev/null 2>&1 || PY=python3
export SCD_REPO=${SCD_REPO:-$(cd "$D/../.." && pwd)}

# The study's dataset: either the built PCA-50 cache, or the released teacher eval plus the readers data.py
# needs to build it from. Anything less and tests 6-8 would fail on a missing file rather than report a gate
# that was never exercised.
have_data=0
if [ -n "${SCD_DATA:-}" ] && [ -f "$SCD_DATA/set_distill_cache/rpe1_pca50.npz" ]; then
  have_data=1
elif [ -n "${SCD_DATA:-}" ] \
     && [ -d "$SCD_DATA/scdistill_ckpts/ST-HVG-Replogle-rpe1/fewshot/rpe1/eval_best.ckpt" ] \
     && "$PY" -c "import anndata, sklearn" >/dev/null 2>&1; then
  have_data=1
fi

fail=0; skip=0; pass=0
run() {  # run <n> <label> <file> [reason-if-unavailable]
  local n=$1 label=$2 file=$3 why=${4:-}
  if [ ! -f "$D/$file" ]; then why="$file is not part of this release"; fi
  if [ -n "$why" ]; then
    echo "=== TEST $n: $label === SKIP -- $why"; skip=$((skip+1)); return
  fi
  echo "=== TEST $n: $label ==="
  if "$PY" "$D/$file"; then pass=$((pass+1)); else echo "  ^ TEST $n FAILED"; fail=$((fail+1)); fi
}

need_data=""
[ $have_data -eq 1 ] || need_data="needs the feasibility study's dataset (docs/DATA.md; set \$SCD_DATA)"

run 1 "differentiable energy distance"                                test_energy.py
run 2 "shape estimators (loss primitives)"                            test_shape_estimators.py
run 3 "WKD-F port fidelity (NeurIPS'24 baseline)"                     test_wkd_baseline.py
run 4 "COMBINED WKD-F + shape objective (decomposition + reductions)" test_combined_wkdf_shape.py
run 5 "separation gate -- dimension-blindness bug pinned"             test_separation_gate.py
run 6 "sanity gap"                                                    test_sanity.py   "$need_data"
run 7 "overfit / learnability"                                        test_overfit.py  "$need_data"
run 8 "held-out perturbations"                                        test_holdout.py  "$need_data"

echo
echo "ALL TESTS DONE: $pass passed, $fail failed, $skip skipped"
exit $fail
