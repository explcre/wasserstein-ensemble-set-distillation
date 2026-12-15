#!/bin/bash
# Score every converged run in one or more groups: emit through m7's own path from the run's best-val checkpoint,
# then cell-eval. Written as a replacement for driving `fast_read.sh` with an argument -- that path silently
# scored nothing (its outer loop expanded to a literal that matched no directory, so it printed "done" having
# done nothing), and a scorer that reports success while scoring zero runs is worse than one that fails.
# This one COUNTS what it found and refuses to claim success on an empty set.
#
# Note: THE EVAL CONTROL BLOCK IS SEED-DERIVED. m7:3564 builds ctrl_te from `default_rng(args.seed + 20260713)`, and
# ctrl_te is BOTH the model's prediction input AND cell-eval's delta reference. So a run must be re-scored at ITS
# OWN seed, or it is compared against a different eval realization -- worth up to 0.0177, the size of the whole
# effect. The seed is read back out of the run directory name.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else
SSD=$SCD_DATA
REPO=$SCD_REPO
RUNS=$SCD_RUNS
PY=$SCD_PYTHON
CE="$SCD_ENVS/state_v0102/bin/python -m cell_eval"
MAXPAR=${MAXPAR:-3}
GPUS=${GPUS:-"4 5 6 7"}
read -r -a GPUARR <<< "$GPUS"

TARGETS=()
for G in "$@"; do
  while IFS= read -r d; do [ -n "$d" ] && TARGETS+=("$d"); done < <(find "$RUNS/$G" -maxdepth 1 -mindepth 1 -type d -name "*seed*" | sort)
done
echo "[score] ${#TARGETS[@]} run(s) found in: $*"
[ "${#TARGETS[@]}" -eq 0 ] && { echo "[score] NOTHING TO DO -- check the group names"; exit 1; }

i=0
for RUN in "${TARGETS[@]}"; do
  NAME=$(basename "$RUN")
  [ -f "$RUN/celleval/agg_results.csv" ] && { echo "[skip] $NAME (already scored)"; continue; }
  CK=$(ls "$RUN"/resume_*.pt 2>/dev/null | head -1)
  [ -z "$CK" ] && { echo "[skip] $NAME (no checkpoint)"; continue; }
  ARM=$(basename "$CK" .pt); ARM=${ARM#resume_}
  SEED=$(echo "$NAME" | sed -n 's/.*seed\([0-9][0-9]*\)$/\1/p'); SEED=${SEED:-0}
  # An arm is only REGISTERED when its knob is non-default -- `--arms distilled_plus_wkdf_ccc` alone fails with
  # "not among this run's trainable arms". So the knob has to be reconstructed here, and the only place it
  # survives is the directory NAME: `summary.json` does not record ccc_gamma / mmd_bw_scale / ccc_decay_frac
  # (the provenance gap the audit flagged). That is fragile by construction; it is recorded rather than hidden,
  # and the script REFUSES a name it cannot parse instead of silently scoring the wrong configuration.
  KNOBS=""
  case "$NAME" in
    ccc_g*)   KNOBS="--ccc_gamma ${NAME#ccc_g}";      KNOBS="${KNOBS%_seed*} --dnorm_gamma 0" ;;
    mmd_bw*)  KNOBS="--mmd_gamma 1.0 --mmd_bw_scale ${NAME#mmd_bw}"; KNOBS="${KNOBS%_seed*}" ;;
    decay*)   KNOBS="--ccc_gamma 0.3 --dnorm_gamma 0 --ccc_decay_frac ${NAME#decay}"; KNOBS="${KNOBS%_seed*}" ;;
    *)        echo "[SKIP] $NAME -- cannot reconstruct its knobs from the name; refusing to guess"; continue ;;
  esac
  GPU=${GPUARR[$((i % ${#GPUARR[@]}))]}; i=$((i+1))
  (
    O="$RUN/_score"; rm -rf "$O"; mkdir -p "$O"
    cp "$CK" "$O/"                                        # snapshot: never read a file a trainer may still write
    CUDA_VISIBLE_DEVICES=$GPU WANDB_MODE=offline timeout 3000 $PY "$REPO/experiments/m7_fewshot_distill.py" \
      --truth "$SSD/arc_data/tahoe_holdout_h5ad/c26.h5ad" --plate_filter plate10 --train_plates all \
      --split_toml "$SSD/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml" \
      --teacher_sim "$SSD/scdistill_fewshot/C32_simulated_fewshot.h5ad" --fewshot_test_only \
      --line C32 --dim 2000 --student_arch state_xs --kd_space raw --smoke --steps 2 --val_frac 0.15 \
      --eval_every 1 --val_metric pearson_delta --wkdf_gamma 1.0 --wkdf_ratio 2.0 --bs 256 \
      --n_cells 300 --n_eval_cells 500 --seed "$SEED" --arms "$ARM" $KNOBS \
      --ensemble_from "$O" --out "$O" --emit_adata "$O/adata" > "$O/emit.log" 2>&1
    A="$O/adata/$ARM"
    if [ -f "$A/adata_pred.h5ad" ]; then
      mkdir -p "$RUN/celleval"
      timeout 2400 $CE run -ap "$A/adata_pred.h5ad" -ar "$A/adata_real.h5ad" -o "$RUN/celleval" \
          --control-pert "[('DMSO_TF', 0.0, 'uM')]" --pert-col drugname_drugconc >/dev/null 2>&1
    fi
    rm -rf "$O/adata" "$O"/resume_*.pt
    if [ -f "$RUN/celleval/agg_results.csv" ]; then
      echo "[scored] $NAME (seed $SEED) $($PY -c "import pandas as pd;print(round(pd.read_csv('$RUN/celleval/agg_results.csv',index_col=0).loc['mean','pearson_delta'],4))")"
    else
      echo "[FAILED] $NAME -- see $O/emit.log"
    fi
  ) &
  while [ "$(jobs -rp | wc -l)" -ge "$MAXPAR" ]; do sleep 5; done
done
wait
echo "SCORE_GROUP_DONE"
