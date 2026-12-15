#!/bin/bash
# =============================================================================================================
# EXP-4 — CCC gamma CALIBRATION (§xcell-ccc). MANDATORY before any verdict run, per the audit's finding 5.
#
# WHY. WKD-F's legs are gene SUMS over G=2000 while the CCC and norm-ratio legs are bounded in [0,2], AND the
# base loss falls ~2 orders of magnitude from init to convergence. So NO fixed gamma holds a constant leg share:
# measured parity gamma is O(10^3) at init but O(1-10) near convergence. Copying gamma=1.0 from the beyondw
# launchers would make the leg contribute ~0.05% of the gradient and guarantee a null result.
#
# METHOD. Sweep gamma over ~2 decades at n=1 and read the VAL argmax -- leak-free selection, and the identical
# method the lab used to pick sinkhorn blur=9 from {3,9,27} (launch_beyondw.sh PHASE=calib). Then escalate the
# winner to n=5 paired against EXP-1's certified dps seeds. Grid entries are "<ccc_gamma>:<dnorm_gamma>" so
# X-Cell's anti-collapse leg is calibrated in the same pass.
#
# FULL protocol (no --allow_short) deliberately: the leg-share drift means a short screen would calibrate gamma
# at the WRONG base magnitude. Costs more, but it is the only calibration that transfers to the verdict run.
#
# Staggered into spare capacity so EXP-2 / EXP-3 keep priority.
# =============================================================================================================
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else

SSD=$SCD_DATA
REPO=$SCD_REPO
RUNS=$SCD_RUNS/ccc_lambda
PY=$SCD_PYTHON
LOGS=$RUNS/logs
mkdir -p "$LOGS"

TRUTH=$SSD/arc_data/tahoe_holdout_h5ad/c26.h5ad
TOML=$SSD/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml
SIM=$SSD/scdistill_fewshot/C32_simulated_fewshot.h5ad
for f in "$TRUTH" "$TOML" "$SIM"; do [ -f "$f" ] || { echo "FATAL: missing $f" >&2; exit 1; }; done

NGPU=8
MAX_PER_GPU=3
export WANDB_MODE=online WANDB_PROJECT=scdistill-cell WANDB_ENTITY=$WANDB_ENTITY
export WANDB_DIR=$SCD_WORK/wandb
mkdir -p "$WANDB_DIR"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_HOME=$SCD_WORK/hf_cache

# "<ccc_gamma>:<dnorm_gamma>" -- 5 points spanning ~2 decades, plus one with the anti-collapse leg on
# "<cb_power lambda>:<seed>" at the calibrated gamma=0.3. lambda=1 IS Lin CCC (already measured -0.0007);
# lambda=0 IS plain Pearson. The three bracketing points show a NON-MONOTONIC axis, so probe the interior.
QUEUE=("0.5:0" "0.5:1" "0.5:2" "0.25:0" "0.75:0")

gpu_load () {
  local tmp tmp2
  tmp=$(mktemp); tmp2=$(mktemp)
  for g in $(seq 0 $((NGPU-1))); do echo "$g 0"; done > "$tmp"
  for p in $(pgrep -f "m7_fewshot_distill.py" 2>/dev/null); do
    local g
    g=$(tr '\0' '\n' < /proc/"$p"/environ 2>/dev/null | grep '^CUDA_VISIBLE_DEVICES=' | cut -d= -f2)
    if [ -n "$g" ]; then
      awk -v G="$g" '{ if ($1==G) $2=$2+1; print }' "$tmp" > "$tmp2" && mv "$tmp2" "$tmp"
    fi
  done
  sort -k2,2n -k1,1n "$tmp"
  rm -f "$tmp" "$tmp2"
}

launch () {  # launch <spec> <gpu>
  local SPEC=$1 GPU=$2
  local CG DG ROOT
  CG="${SPEC%%:*}"; DG="${SPEC##*:}"
  ROOT="$RUNS/ccc${CG}_dn${DG}_seed${SEED}"
  if [ -d "$ROOT" ]; then echo "[skip] ccc$CG dn$DG already launched/done"; return 0; fi
  mkdir -p "$ROOT"
  echo "[launch $(date -u +%H:%M:%SZ)] gpu$GPU  ccc_gamma=$CG dnorm_gamma=$DG seed$SEED -> $ROOT"
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY "$REPO/experiments/m7_fewshot_distill.py" \
      --truth "$TRUTH" --plate_filter plate10 --train_plates all \
      --split_toml "$TOML" --teacher_sim "$SIM" --fewshot_test_only \
      --line C32 --dim 2000 --student_arch state_xs --kd_space raw \
      --steps 800000 --val_frac 0.15 --eval_every 1000 --val_policy strict --val_target own \
      --early_stop_patience 200 --early_stop_min_delta 1e-4 --early_stop_ema 0.3 \
      --early_stop_min_steps 120000 --resume_ckpt_every 20000 \
      --wkdf_gamma 1.0 --wkdf_ratio 2.0 --ccc_gamma "$CG" --dnorm_gamma "$DG" \
      --val_metric pearson_delta --wandb --bs 256 --n_cells 300 --n_eval_cells 500 \
      --seed "${G##*:}" --arms distilled_plus_wkdf_ccc \
      --out "$ROOT" --emit_adata "$ROOT/adata" \
      > "$LOGS/ccc${CG}_dn${DG}_seed${SEED}.log" 2>&1 &
  echo "$!" > "$ROOT/pid"
  sleep 20
}

echo "[ccc-lambda] queue: ${#QUEUE[@]} configs; staggering into spare capacity (<=$MAX_PER_GPU/GPU)"
i=0
while [ "$i" -lt "${#QUEUE[@]}" ]; do
  placed=0
  while read -r g n; do
    if [ "$i" -ge "${#QUEUE[@]}" ]; then break; fi
    if [ "$n" -lt "$MAX_PER_GPU" ]; then
      launch "${QUEUE[$i]}" "$g" && i=$((i+1)) && placed=1
    fi
  done < <(gpu_load)
  if [ "$i" -lt "${#QUEUE[@]}" ] && [ "$placed" = "0" ]; then
    echo "[ccc-calib $(date -u +%H:%M:%SZ)] no spare capacity; $((${#QUEUE[@]}-i)) queued"
    sleep 180
  fi
done
echo "[ccc-lambda] ALL ${#QUEUE[@]} CONFIGS LAUNCHED"
