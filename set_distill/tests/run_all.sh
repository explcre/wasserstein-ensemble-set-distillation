#!/usr/bin/env bash
# Run the CPU correctness tests. CPU is fine; the training environment (torch 2.7, ENVIRONMENT.md) is the
# reference, but the synthetic tests also pass on an older torch.
#
#   $SCD_PYTHON is used if set (config.env), else python3.
#
# Tests 1-5 are self-contained: synthetic tensors, no dataset, no GPU. Tests 6-8 are the learnability and
# generalisation gates of the earlier set_distill campaign (set_distill/README.md); they are SKIPPED here,
# with the reason printed, when their inputs are absent:
#   * the dataset ($SCD_DATA, docs/DATA.md) and `anndata` -- test_sanity, test_holdout;
#   * `set_distill/train.py`, that campaign's trainer, which this release does not ship -- test_overfit,
#     test_holdout. A skip is not a pass: it says the gate was not exercised.
# Exit status is the number of tests that ran and failed, so it is usable in CI.
set -uo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
PY=${SCD_PYTHON:-python3}
command -v "$PY" >/dev/null 2>&1 || PY=python3
export SCD_REPO=${SCD_REPO:-$(cd "$D/../.." && pwd)}

have_train=0; [ -f "$D/../train.py" ] && have_train=1
have_anndata=0; "$PY" -c "import anndata" >/dev/null 2>&1 && have_anndata=1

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

need_train=""; [ $have_train -eq 1 ] || need_train="set_distill/train.py is not part of this release"
need_data=""; [ $have_anndata -eq 1 ] || need_data="needs the dataset and anndata (docs/DATA.md)"

run 1 "differentiable energy distance"                                test_energy.py
run 2 "shape estimators (loss primitives)"                            test_shape_estimators.py
run 3 "WKD-F port fidelity (NeurIPS'24 baseline)"                     test_wkd_baseline.py
run 4 "COMBINED WKD-F + shape objective (decomposition + reductions)" test_combined_wkdf_shape.py
run 5 "separation gate -- dimension-blindness bug pinned"             test_separation_gate.py
run 6 "sanity gap"                                                    test_sanity.py   "$need_data"
run 7 "overfit / learnability"                                        test_overfit.py  "$need_train"
run 8 "held-out generalization"                                       test_holdout.py  "${need_train:-$need_data}"

echo
echo "ALL TESTS DONE: $pass passed, $fail failed, $skip skipped"
exit $fail
