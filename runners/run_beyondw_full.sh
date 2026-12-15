#!/bin/bash
# =============================================================================================================
# EXP-1 — §beyondw-FULL "Beyond-Wasserstein", trained-to-most, PAIRED, on 8x B200.
#
# QUESTION: can an entropic-OT (Sinkhorn) or characteristic-kernel MMD leg on the ACTUAL clouds beat WKD-F's
# diagonal-Gaussian truncation? WKD-F (`distilled_plus_wkdf`, "dps") is the unbeaten SOTA arm at ~0.886.
#
# WHAT RUNS: 3 arms x 5 seeds = 15 runs, ONE ARM PER PROCESS (= ARM_CONCURRENCY=1, the byte-identical
#   reference path). Seeds 0-4 rather than the doc's 0-2: EXPERIMENTS.md §beyondw-FULL is n=3 and ONBOARDING
#   §5.5(C) queues an "n=5 escalation" as a separate future run, but ONBOARDING §6 requires n>=5 for a
#   headline, and this box has the GPUs to do it in one pass. n=5 subsumes the escalation.
#
# PAIRING VALIDITY (EXPERIMENTS.md §beyondw-FULL): train_multidrug_matched seeds torch+numpy at entry and the
#   Sinkhorn/MMD legs draw NO extra torch RNG, so dps(seed s) and method(seed s) share init + batch sequence
#   => same-seed Delta is a valid PAIRED comparison. Hence one process per (arm, seed), never packed.
#
# PROTOCOL is the RESOLVED FULL COMMAND receipt from EXPERIMENTS.md §beyondw-FULL, verbatim, incl. the
#   trained-to-full guard values (steps 800000 ceiling / patience 200 / min_steps 120000) and --bs 256, which
#   must NOT change or the comparison against the published baseline breaks fairness.
# =============================================================================================================
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else

SSD=$SCD_DATA                 # data + models ONLY
REPO=$SCD_REPO
RUNS=$SCD_RUNS/beyondw_full   # outputs live OUTSIDE the data root
PY=$SCD_PYTHON
LOGS=$RUNS/logs
mkdir -p "$LOGS"

TRUTH=$SSD/arc_data/tahoe_holdout_h5ad/c26.h5ad
TOML=$SSD/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml
SIM=$SSD/scdistill_fewshot/C32_simulated_fewshot.h5ad
for f in "$TRUTH" "$TOML" "$SIM"; do [ -f "$f" ] || { echo "FATAL: missing $f" >&2; exit 1; }; done

SEEDS="0 1 2 3 4"
NGPU=8
# W&B offline: this box has no verified wandb auth, and an auth stall must never wedge 15 runs. The val curve
# is written to disk regardless (summary.json + monitor_health.py reads from disk); sync later if wanted.
export WANDB_MODE=offline WANDB_DIR=$SCD_WORK/wandb
mkdir -p "$WANDB_DIR"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8   # 15 procs x 224 cores: stop BLAS oversubscription thrash
export HF_HOME=$SCD_WORK/hf_cache

launch () {  # launch <arm> <seed> <gpu> <extra flags...>
  local ARM=$1 SEED=$2 GPU=$3; shift 3
  local ROOT=$RUNS/${ARM}_seed${SEED}
  if [ -f "$ROOT/summary.json" ]; then echo "[skip] $ARM seed $SEED already complete"; return; fi
  mkdir -p "$ROOT"
  echo "[launch] gpu$GPU  $ARM  seed$SEED  -> $ROOT"
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY "$REPO/experiments/m7_fewshot_distill.py" \
      --truth "$TRUTH" --plate_filter plate10 --train_plates all \
      --split_toml "$TOML" --teacher_sim "$SIM" --fewshot_test_only \
      --line C32 --dim 2000 --student_arch state_xs --kd_space raw \
      --steps 800000 --val_frac 0.15 --eval_every 1000 --val_policy strict --val_target own \
      --early_stop_patience 200 --early_stop_min_delta 1e-4 --early_stop_ema 0.3 \
      --early_stop_min_steps 120000 --resume_ckpt_every 20000 \
      --wkdf_gamma 1.0 --wkdf_ratio 2.0 "$@" \
      --val_metric pearson_delta --wandb --bs 256 --n_cells 300 --n_eval_cells 500 \
      --seed "$SEED" --arms "$ARM" \
      --out "$ROOT" --emit_adata "$ROOT/adata" \
      > "$LOGS/${ARM}_seed${SEED}.log" 2>&1 &
  echo "$!" > "$ROOT/pid"
}

i=0
for SEED in $SEEDS; do
  # seed-major / arm-minor so consecutive indices land on DIFFERENT GPUs => no GPU hosts two Sinkhorn runs
  launch distilled_plus_wkdf          "$SEED" $((i % NGPU)); i=$((i+1))
  launch distilled_plus_wkdf_sinkhorn "$SEED" $((i % NGPU)) --sinkhorn_gamma 1.0 --sinkhorn_blur 9; i=$((i+1))
  launch distilled_plus_wkdf_mmd      "$SEED" $((i % NGPU)) --mmd_gamma 1.0 --mmd_bw_scale 1.0; i=$((i+1))
done

sleep 5
echo
echo "=== launched $(ls -d $RUNS/*_seed*/ 2>/dev/null | wc -l) run dirs; live python procs: $(pgrep -fc m7_fewshot_distill) ==="
echo "logs: $LOGS"
