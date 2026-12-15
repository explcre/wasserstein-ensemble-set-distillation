#!/bin/bash
# =============================================================================================================
# EXP-2 — §beyondw-HPSWEEP: give beyond-Wasserstein its BEST HP SHOT before the paper says "WKD-F unbeaten".
#
# WHY (lab's 4a74640): the §beyondw-FULL runs were trained-to-full but gamma -- the WEIGHT of the Sinkhorn/MMD
# term over the WKD-F base -- was FIXED at 1.0 and never swept. gamma=1.0 may simply be too aggressive (the OT
# term swamps the aligned WKD-F legs -> -0.013). Small gamma (0.1-0.3) is the regime where a marginal beat could
# live, and it is bounded-safe: gamma->0 reduces to WKD-F exactly = a tie floor.
#
# GRID (lab's plan, n=3, trained-to-full, paired vs dps):
#   sinkhorn  gamma in {0.1, 0.3} at blur 9      (gamma=1.0/blur9 already LOSES -0.013)
#   mmd       gamma in {0.1, 0.3} at bw 1.0      (gamma=1.0 already LOSES -0.009)
# => 4 configs x seeds {0,1,2} = 12 runs.
#
# PAIRED BASELINE: reuse EXP-1's dps seeds 0-2 in $SCD_RUNS/beyondw_full. dps does not read
# sinkhorn_gamma/mmd_gamma at all, so those runs are the correct same-seed baseline -- no new baseline runs.
#
# epsilon-SCALING STAYS AT energy.py's DEFAULT 0.9. It is 3.01x slower than geomloss's 0.5 (measured; 3.3e-4
# relative gradient change) but keeping it means GAMMA IS THE ONLY VARIABLE that changed vs the gamma=1.0
# numbers from EXP-1 and the cluster's n=2-3. Comparability beats wall-clock here. Do not "optimise" this
# without re-calibrating blur and stamping the receipt.
#
# STAGGERED: EXP-1's authoritative n=5 keeps priority. This scheduler only ever launches into spare capacity
# (<=MAX_PER_GPU m7 processes per GPU, emptiest GPU first) and ramps as EXP-1's runs early-stop.
# =============================================================================================================
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else

SSD=$SCD_DATA
REPO=$SCD_REPO
RUNS=$SCD_RUNS/beyondw_mmdbw
PY=$SCD_PYTHON
LOGS=$RUNS/logs
mkdir -p "$LOGS"

TRUTH=$SSD/arc_data/tahoe_holdout_h5ad/c26.h5ad
TOML=$SSD/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml
SIM=$SSD/scdistill_fewshot/C32_simulated_fewshot.h5ad
for f in "$TRUTH" "$TOML" "$SIM"; do [ -f "$f" ] || { echo "FATAL: missing $f" >&2; exit 1; }; done

NGPU=8
MAX_PER_GPU=3
# W&B ONLINE this time (auth confirmed on this box as px6). The trainer defaults to offline and honours these.
export WANDB_MODE=online WANDB_PROJECT=scdistill-cell WANDB_ENTITY=$WANDB_ENTITY
export WANDB_DIR=$SCD_WORK/wandb; mkdir -p "$WANDB_DIR"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_HOME=$SCD_WORK/hf_cache

# ---- build the queue: "arm|gamma|seed" -----------------------------------------------------------------
QUEUE=()
# EXP-3 -- MMD KERNEL-BANDWIDTH CALIBRATION, the knob MMD never got.
# The lab calibrated sinkhorn's `blur` on val over {3,9,27} and picked 9 ~= the feat_gain'd-cloud median RBF-sigma
# (~8.85). MMD's bandwidth has ALWAYS been --mmd_bw_scale 1.0 ("the textbook default" = pure median heuristic),
# i.e. MMD is pinned at the analogue of blur=9 and the {3,27} equivalents were never tried. So the arm that TIES
# dps (-0.0036, 0.74se at n=5) has had the WEAKER hyperparameter shot of the two. Mirror sinkhorn's grid in
# RELATIVE terms: bw_scale in {0.33, 3.0} ~ {blur 3, blur 27}. gamma is HELD AT 1.0 so bandwidth is the ONLY
# variable vs the established gamma=1.0 MMD tie; paired against EXP-1's dps seeds 0-2.
for BW in 0.33 3.0; do for S in 0 1 2; do QUEUE+=("distilled_plus_wkdf_mmd|$BW|$S"); done; done

gpu_load () {  # echoes "<gpu> <count>" per GPU, emptiest first, counting only m7 processes
  for g in $(seq 0 $((NGPU-1))); do echo "$g 0"; done > /tmp/_gl.$$
  for p in $(pgrep -f "m7_fewshot_distill.py" 2>/dev/null); do
    g=$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep '^CUDA_VISIBLE_DEVICES=' | cut -d= -f2)
    [ -n "$g" ] && awk -v G="$g" '{ if ($1==G) $2=$2+1; print }' /tmp/_gl.$$ > /tmp/_gl2.$$ && mv /tmp/_gl2.$$ /tmp/_gl.$$
  done
  sort -k2,2n -k1,1n /tmp/_gl.$$; rm -f /tmp/_gl.$$
}

launch () {  # launch <arm> <gamma> <seed> <gpu>
  local ARM=$1 G=$2 S=$3 GPU=$4
  local TAG=$(echo "$ARM" | sed 's/distilled_plus_wkdf_//')
  local ROOT=$RUNS/${TAG}_bw${G}_seed${S}
  [ -d "$ROOT" ] && { echo "[skip] $TAG bw$G seed$S already launched/done"; return 0; }
  mkdir -p "$ROOT"
  local EXTRA
  if [ "$ARM" = "distilled_plus_wkdf_sinkhorn" ]; then EXTRA="--sinkhorn_gamma $G --sinkhorn_blur 9"
  else EXTRA="--mmd_gamma 1.0 --mmd_bw_scale $G"; fi
  echo "[launch $(date -u +%H:%M:%SZ)] gpu$GPU  $TAG  bw_scale=$G gamma=1.0 seed$S -> $ROOT"
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY "$REPO/experiments/m7_fewshot_distill.py" \
      --truth "$TRUTH" --plate_filter plate10 --train_plates all \
      --split_toml "$TOML" --teacher_sim "$SIM" --fewshot_test_only \
      --line C32 --dim 2000 --student_arch state_xs --kd_space raw \
      --steps 800000 --val_frac 0.15 --eval_every 1000 --val_policy strict --val_target own \
      --early_stop_patience 200 --early_stop_min_delta 1e-4 --early_stop_ema 0.3 \
      --early_stop_min_steps 120000 --resume_ckpt_every 20000 \
      --wkdf_gamma 1.0 --wkdf_ratio 2.0 $EXTRA \
      --val_metric pearson_delta --wandb --bs 256 --n_cells 300 --n_eval_cells 500 \
      --seed "$S" --arms "$ARM" \
      --out "$ROOT" --emit_adata "$ROOT/adata" \
      > "$LOGS/${TAG}_bw${G}_seed${S}.log" 2>&1 &
  echo "$!" > "$ROOT/pid"
  sleep 20   # let it claim its memory before the next placement decision
}

echo "[hpsweep] queue: ${#QUEUE[@]} runs; staggering into spare capacity (<=$MAX_PER_GPU per GPU)"
i=0
while [ "$i" -lt "${#QUEUE[@]}" ]; do
  placed=0
  while read -r g n; do
    [ "$i" -ge "${#QUEUE[@]}" ] && break
    if [ "$n" -lt "$MAX_PER_GPU" ]; then
      IFS='|' read -r ARM G S <<< "${QUEUE[$i]}"
      launch "$ARM" "$G" "$S" "$g" && i=$((i+1)) && placed=1
    fi
  done < <(gpu_load)
  if [ "$i" -lt "${#QUEUE[@]}" ] && [ "$placed" = "0" ]; then
    echo "[hpsweep $(date -u +%H:%M:%SZ)] no spare capacity ($(pgrep -fc m7_fewshot_distill.py) m7 procs); $((${#QUEUE[@]}-i)) queued, waiting"
    sleep 180
  fi
done
echo "[hpsweep] ALL ${#QUEUE[@]} RUNS LAUNCHED"
