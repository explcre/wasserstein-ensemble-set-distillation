#!/bin/bash
# §cell-ensdistill  ENSEMBLE DISTILLATION ON THE CELL SIDE -- the primary domain.
#
# THE CLAIM UNDER TEST. Pooling K students' predictions beats their mean by +0.0246 (n=3 disjoint pools of K=4,
# `ens_replicates.sh`). That is an INFERENCE-TIME win costing K forward passes. On CIFAR-100 we showed the gain
# partly COMPRESSES BACK INTO A SINGLE STUDENT by distilling from the pool (+1.20 +/- 0.08, n=6). The cell-side
# version -- the domain this paper is actually about -- has never been run. This is it.
#
# THE DESIGN. Train a fresh `distilled_plus_wkdf` student whose distillation TARGET is the pooled prediction of
# K=5 existing members instead of the STATE teacher's simulated clouds. m7 reads its target from ONE file
# (`--teacher_sim`), so this needs NO change to the training loop: `build_pool_target.py` writes the pool in
# exactly that file's format and the ordinary arm distils from it. Same arm, same protocol, same seeds, same
# code path; ONLY the target file differs.
#
# THREE ARMS, n=5 seeds each, all at the run_edge.sh protocol verbatim:
#   teacher    -- C32_simulated_fewshot.h5ad          THE MATCHED CONTROL (the STATE teacher, 300 cells/pert)
#   pool_full  -- C32_pool_k5_full.h5ad               K=5 MIXTURE, 5 x 300 = 1500 cells/pert (the operator
#                                                     `--ensemble_from` validated: vstack the members' cells)
#   pool_n300  -- C32_pool_k5_n300.h5ad               THE SAME POOL, member-stratified down to 300 cells/pert
#
# WHY THE THIRD ARM IS NOT OPTIONAL. `--val_frac 0.15` carves the validation set out of the TARGET CLOUD ITSELF
# (m7:1655), so `pool_full`'s 5x bigger cloud also hands it a 5x bigger val set and hence a less noisy early-stop
# criterion. Without `pool_n300` any gain has a second, boring explanation -- "better model selection", not
# "better target". pool_n300 is cell-count-matched to the teacher, so `pool_n300 vs teacher` is the clean
# contrast and `pool_full vs pool_n300` prices the cloud size. Either outcome is interpretable.
#
# SEEDS ARE LOAD-BEARING, NOT COSMETIC. The evaluation control block is seed-derived (m7:3564,
# `default_rng(seed + 20260713)`) and is BOTH the model's input at emission AND cell-eval's delta reference. So
# every run is scored at ITS OWN seed and arms are paired ONLY at equal seeds. Never compare across seeds.
#
# LEAKAGE, STATED. The members were trained on these same TRAIN perturbations, so the pool's prediction there is
# an IN-SAMPLE fit -- which is exactly what Hinton-style ensemble distillation does, and is not a defect, but it
# must be said. What would be a defect is a member having seen an EVALUATION perturbation's REAL cells; none did.
# Every member ran with `--fewshot_test_only` and passed `assert_no_test_leak`, and `build_pool_target.py`
# re-runs that same guard on the reconstructed split before it emits. See paper/audit/cell_ensdistill.md.
#
# PACKING. 15 runs on 8 B200s, ~2/GPU. EXP-1 measured exactly this 15-way packing at ~65 steps/s for `dps` and
# ~13% util per process -- these students are dispatch-bound, not GPU-bound, and separate processes have their
# own CUDA context and own seeded init/batch order, so packing is a free wall-clock win that changes no number.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else
SSD=$SCD_DATA
REPO=$SCD_REPO
RUNS=$SCD_RUNS/cell_ensdistill
PY=$SCD_PYTHON
mkdir -p "$RUNS/logs"
export WANDB_MODE=online WANDB_PROJECT=scdistill-cell WANDB_ENTITY=$WANDB_ENTITY
export WANDB_DIR=$SCD_WORK/wandb; mkdir -p "$WANDB_DIR"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HOME=$SCD_WORK/hf_cache

NGPU=8
SEEDS="0 1 2 3 4"

sim_for () {
  case "$1" in
    teacher)   echo "$SSD/scdistill_fewshot/C32_simulated_fewshot.h5ad";;
    pool_full) echo "$SSD/scdistill_ensdistill/C32_pool_k5_full.h5ad";;
    pool_n300) echo "$SSD/scdistill_ensdistill/C32_pool_k5_n300.h5ad";;
    *) echo "FATAL unknown arm $1" >&2; exit 1;;
  esac
}

launch () {   # <tag> <seed> <gpu>
  local TAG=$1 SEED=$2 GPU=$3 SIM ROOT
  SIM=$(sim_for "$TAG"); ROOT="$RUNS/${TAG}_seed${SEED}"
  [ -f "$SIM" ] || { echo "FATAL: missing teacher_sim $SIM" >&2; exit 1; }
  [ -d "$ROOT" ] && { echo "[skip] $TAG seed$SEED (exists)"; return 0; }
  mkdir -p "$ROOT"
  echo "[launch $(date -u +%H:%M:%SZ)] gpu$GPU  $TAG seed$SEED  <- $(basename "$SIM")"
  # PROTOCOL: copied verbatim from b200/run_edge.sh. Nothing here is tuned for this experiment; the ONLY thing
  # that varies across arms is --teacher_sim.
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY "$REPO/experiments/m7_fewshot_distill.py" \
      --truth "$SSD/arc_data/tahoe_holdout_h5ad/c26.h5ad" --plate_filter plate10 --train_plates all \
      --split_toml "$SSD/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml" \
      --teacher_sim "$SIM" --fewshot_test_only \
      --line C32 --dim 2000 --student_arch state_xs --kd_space raw \
      --steps 800000 --val_frac 0.15 --eval_every 1000 --val_policy strict --val_target own \
      --early_stop_patience 200 --early_stop_min_delta 1e-4 --early_stop_ema 0.3 \
      --early_stop_min_steps 120000 --resume_ckpt_every 20000 \
      --wkdf_gamma 1.0 --wkdf_ratio 2.0 \
      --val_metric pearson_delta --wandb --bs 256 --n_cells 300 --n_eval_cells 500 \
      --seed "$SEED" --arms distilled_plus_wkdf \
      --out "$ROOT" --emit_adata "$ROOT/adata" > "$RUNS/logs/${TAG}_seed${SEED}.log" 2>&1 &
  echo "$!" > "$ROOT/pid"
  sleep 10
}

# ARM-MINOR / SEED-MAJOR so the three arms of a given seed land on DIFFERENT GPUs: an arm can never be
# systematically advantaged or disadvantaged by which GPU it shared.
i=0
for SEED in $SEEDS; do
  for TAG in teacher pool_full pool_n300; do
    launch "$TAG" "$SEED" $((i % NGPU)); i=$((i+1))
  done
done
echo "[ensdistill] ALL $i LAUNCHED at $(date -u +%FT%TZ)"

# ---- score as they finish (idempotent; score_ready.sh skips anything already scored) --------------------
nohup bash -c '
  RUNS=$SCD_RUNS/cell_ensdistill
  for _ in $(seq 1 240); do
    sleep 300
    bash $SCD_WORK/score_ready.sh "$RUNS"/*_seed* 2>&1 | grep -v "^\[skip\]"
    n=$(ls -d "$RUNS"/*_seed*/summary.json 2>/dev/null | wc -l)
    [ "$n" -ge 15 ] && { echo "[ensdistill] all 15 finished; final scoring pass"; \
                         bash $SCD_WORK/score_ready.sh "$RUNS"/*_seed*; break; }
  done
  echo "ENSDISTILL_SCORING_DONE"
' > $SCD_RUNS/cell_ensdistill/logs/score_loop.log 2>&1 &
echo "[ensdistill] scoring loop started (pid $!)"
