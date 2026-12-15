#!/bin/bash
# THE MISSING n. §6n C2 left one open item on the headline result: the +0.0179 is paired over the 70 PERTURBATIONS
# of a SINGLE pooling configuration. So the interval it carries answers "is this pool better than this single
# model, on these perturbations" -- it does not answer "does pooling reliably beat its members", because there is
# only one pool. The second question is the one the paper's claim actually rests on, so it has to be answered.
#
# THE DESIGN. 14 baseline `distilled_plus_wkdf` runs exist at the standard protocol (seeds 0-13, across
# beyondw_full / dps_more / dps_more2). Cut them into THREE DISJOINT POOLS OF FOUR:
#     pool A = seeds 0,1,2,3      pool B = seeds 4,5,6,7      pool C = seeds 8,9,10,11
# No member appears in two pools, so the three pool-vs-members contrasts are independent draws and their spread
# is an honest replicate standard error. Seeds 12,13 are held out unused rather than padded into a ragged fourth
# pool.
#
# EVERY EMISSION AT seed 0. The eval control block is seed-derived (m7:3564,
# `default_rng(args.seed + 20260713)`) and it is BOTH the model input AND cell-eval's delta reference, so two
# emissions at different seeds are scored on different eval data -- worth up to 0.0177, i.e. the whole effect.
# Fixing the block at seed 0 for all 15 emissions is what makes pool and members comparable. Note this means the
# per-member numbers here are NOT each run's certified score (that was measured at its own seed); they are that
# checkpoint re-scored on the common block, which is the only quantity a pooled comparison may use.
#
# WHAT IT REPORTS. For each pool: the pool's score, the mean of its 4 members' scores on the same block, and
# their difference. Then n=3 statistics OVER POOLS. That is the number the paper should headline.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else
SSD=$SCD_DATA; REPO=$SCD_REPO; B=$SCD_RUNS
PY=$SCD_PYTHON
OUT=$B/ens_reps; mkdir -p "$OUT"

MEM=(); for s in 0 1 2 3 4; do MEM+=("$B/beyondw_full/distilled_plus_wkdf_seed$s"); done
for s in 5 6 7 8 9; do MEM+=("$B/dps_more/distilled_plus_wkdf_seed$s"); done
for s in 10 11 12 13; do MEM+=("$B/dps_more2/distilled_plus_wkdf_seed$s"); done

emit () {   # <tag> <comma-separated member dirs> <gpu>
  local TAG=$1 DIRS=$2 GPU=$3 R="$OUT/$1"
  [ -f "$R/celleval/agg_results.csv" ] && { echo "[skip] $TAG"; return 0; }
  rm -rf "$R"; mkdir -p "$R"
  CUDA_VISIBLE_DEVICES=$GPU WANDB_MODE=offline timeout 3000 $PY "$REPO/experiments/m7_fewshot_distill.py" \
      --truth $SSD/arc_data/tahoe_holdout_h5ad/c26.h5ad --plate_filter plate10 --train_plates all \
      --split_toml $SSD/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml \
      --teacher_sim $SSD/scdistill_fewshot/C32_simulated_fewshot.h5ad --fewshot_test_only \
      --line C32 --dim 2000 --student_arch state_xs --kd_space raw --smoke --steps 2 --val_frac 0.15 \
      --eval_every 1 --val_metric pearson_delta --wkdf_gamma 1.0 --wkdf_ratio 2.0 --bs 256 \
      --n_cells 300 --n_eval_cells 500 --seed 0 --arms distilled_plus_wkdf \
      --ensemble_from "$DIRS" --out "$R" --emit_adata "$R/adata" >/dev/null 2>&1
  local A="$R/adata/distilled_plus_wkdf"
  if [ -f "$A/adata_pred.h5ad" ]; then
    mkdir -p "$R/celleval"
    timeout 2400 $SCD_ENVS/state_v0102/bin/python -m cell_eval run \
        -ap "$A/adata_pred.h5ad" -ar "$A/adata_real.h5ad" -o "$R/celleval" \
        --control-pert "[('DMSO_TF', 0.0, 'uM')]" --pert-col drugname_drugconc >/dev/null 2>&1
  fi
  rm -rf "$R/adata"
  echo "[$TAG] $( [ -f $R/celleval/agg_results.csv ] && $PY -c "import pandas as pd;print(round(pd.read_csv('$R/celleval/agg_results.csv',index_col=0).loc['mean','pearson_delta'],4))" || echo FAILED)"
}

# GPUs 0-3 carry the live training jobs at ~20-30% util and these emissions are short and dispatch-bound; 4-7 are
# reserved for the CIFAR-100 cross-domain runs, so this stays off them entirely.
i=0
JOBS=()
for P in A:0,1,2,3 B:4,5,6,7 C:8,9,10,11; do
  NAME=${P%%:*}; IDX=${P##*:}
  DIRS=""; for k in ${IDX//,/ }; do DIRS+="${MEM[$k]},"; done; DIRS=${DIRS%,}
  JOBS+=("pool$NAME|$DIRS")
  for k in ${IDX//,/ }; do JOBS+=("m$k|${MEM[$k]}"); done
done

for J in "${JOBS[@]}"; do
  TAG=${J%%|*}; DIRS=${J##*|}
  emit "$TAG" "$DIRS" $((i % 4)) &
  i=$((i+1))
  while [ "$(jobs -rp | wc -l)" -ge 4 ]; do sleep 5; done
done
wait

$PY - <<'PYEOF'
import pandas as pd, numpy as np, os
B = "$SCD_RUNS/ens_reps"
def score(tag):
    p = f"{B}/{tag}/celleval/agg_results.csv"
    return float(pd.read_csv(p, index_col=0).loc["mean", "pearson_delta"]) if os.path.exists(p) else np.nan
pools = {"A": [0,1,2,3], "B": [4,5,6,7], "C": [8,9,10,11]}
rows, deltas = [], []
for name, idx in pools.items():
    pool = score(f"pool{name}")
    mem  = [score(f"m{k}") for k in idx]
    mbar = float(np.nanmean(mem))
    rows.append((name, pool, mbar, max(mem), pool - mbar, pool - max(mem)))
    deltas.append(pool - mbar)
print("\n=== ENSEMBLE REPLICATES: 3 disjoint pools of K=4, all on the seed-0 control block ===")
print(f"{'pool':>5} {'K=4 pool':>10} {'mean member':>12} {'best member':>12} {'d vs mean':>10} {'d vs best':>10}")
for r in rows:
    print(f"{r[0]:>5} {r[1]:>10.4f} {r[2]:>12.4f} {r[3]:>12.4f} {r[4]:>+10.4f} {r[5]:>+10.4f}")
d = np.array([x for x in deltas if np.isfinite(x)])
if len(d) >= 2:
    se = d.std(ddof=1) / np.sqrt(len(d))
    print(f"\nOVER POOLS (n={len(d)}): mean d = {d.mean():+.4f}, se = {se:.4f}, t = {d.mean()/se:.2f}")
    print("This se is over INDEPENDENT POOLS, not over perturbations -- it is the replicate error the audit asked for.")
print("ENS_REPS_DONE")
PYEOF
