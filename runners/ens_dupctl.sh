#!/bin/bash
# THE MATCHED-OUTPUT-SIZE CONTROL (`ens_dupctl`), the arm Table 1's middle column is.
#
# THE OBJECTION IT ANSWERS. A K=5 pool emits five times as many predicted cells as one model, so the first
# reading of its gain is "more samples, tighter estimate" rather than "better model". The exact control is to
# hold the MODEL fixed and multiply the CELLS: pass ONE run directory five times to `--ensemble_from`, which
# does not deduplicate its member list (m7:4782), so the emission is one checkpoint's predicted cells
# duplicated to the K=5 count -- identical model, identical predicted mean, 5x the cells.
#
# The prediction, stated before the run: the evaluator reduces each cloud to a per-gene bulk mean before
# correlating, so duplication is a NO-OP and this arm must score bit-identically to K=1 on every first-moment
# metric. It does: 0.8846824049949646 against K=1's 0.8846824049949646, max per-perturbation |diff| = 0.0
# across all 70. The objection is therefore refuted exactly rather than statistically. On the metrics that are
# NOT first-moment -- DE gene recall, PR-AUC, ROC-AUC, precision@100 -- this same arm moves by up to 0.34,
# which is the cell-count confound of the Benchmark Hygiene section, measured with the model held fixed.
#
# The K=5 pool this is compared against is `runs/kcurve/K5`, emitted by kcurve.sh at the SAME seed and
# therefore on the same seed-derived control block. Do not compare across blocks: that is worth 0.0177.
#
# (Recorded here as a script because the arm was originally produced by an ad-hoc invocation. These are the
# flags that produced it, and they are kcurve.sh's flags with the member list changed.)
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else
SSD=$SCD_DATA; REPO=$SCD_REPO; B=$SCD_RUNS
PY=$SCD_PYTHON
MEMBER=${1:-$B/beyondw_full/distilled_plus_wkdf_seed0}   # the single checkpoint to duplicate
K=${2:-5}

[ -d "$MEMBER" ] || { echo "FATAL: no such run directory: $MEMBER" >&2; exit 1; }
R=$B/ens_dupctl
[ -f "$R/celleval/agg_results.csv" ] && { echo "[skip] $R already scored"; exit 0; }
rm -rf "$R"; mkdir -p "$R"

D=$MEMBER; for _ in $(seq 2 "$K"); do D="$D,$MEMBER"; done

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} WANDB_MODE=offline timeout 3000 $PY \
    "$REPO/experiments/m7_fewshot_distill.py" \
    --truth $SSD/arc_data/tahoe_holdout_h5ad/c26.h5ad --plate_filter plate10 --train_plates all \
    --split_toml $SSD/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml \
    --teacher_sim $SSD/scdistill_fewshot/C32_simulated_fewshot.h5ad --fewshot_test_only \
    --line C32 --dim 2000 --student_arch state_xs --kd_space raw --smoke --steps 2 --val_frac 0.15 \
    --eval_every 1 --val_metric pearson_delta --wkdf_gamma 1.0 --wkdf_ratio 2.0 --bs 256 \
    --n_cells 300 --n_eval_cells 500 --seed 0 --arms distilled_plus_wkdf \
    --ensemble_from "$D" --out "$R" --emit_adata "$R/adata"

A=$R/adata/distilled_plus_wkdf
[ -f "$A/adata_pred.h5ad" ] || { echo "FATAL: no emission at $A" >&2; exit 1; }
mkdir -p "$R/celleval"
timeout 2400 $SCD_ENVS/state_v0102/bin/python -m cell_eval run \
   -ap "$A/adata_pred.h5ad" -ar "$A/adata_real.h5ad" -o "$R/celleval" \
   --control-pert "[('DMSO_TF', 0.0, 'uM')]" --pert-col drugname_drugconc
rm -rf "$R/adata"

$PY -c "import pandas as pd; print('dupctl pearson_delta =', pd.read_csv('$R/celleval/agg_results.csv', index_col=0).loc['mean','pearson_delta'])"
echo DUPCTL_DONE
