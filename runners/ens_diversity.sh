#!/bin/bash
# WHERE DOES THE USEFUL DIVERSITY COME FROM? An ablation over the SOURCE of member disagreement, at matched K=4
# and on the one shared seed-0 control block.
#
# THE QUESTION. The paper's mechanism is "between-basin diversity survives prediction pooling". If that is the
# whole story, then HOW the members were made to differ should matter -- and the ensembling literature says it
# should matter a lot. `lakshminarayanan2017` gets its diversity from random init (different basins);
# `huang2017snapshot` gets it from cyclic LR snapshots of ONE trajectory (same basin, cheaper); `izmailov2018swa`
# and `wortsman2022soups` average WEIGHTS and therefore need members to share a basin. Nobody in that literature
# varies the OBJECTIVE, because in classification everyone optimises cross-entropy. We can, because §6h left us a
# rack of arms that tie on the metric while optimising visibly different losses (CCC, MMD, Rao-Blackwellised
# WKD-F, ratio-4 WKD-F). Arms that TIE individually but DISAGREE per-perturbation are exactly the ingredients an
# ensemble wants.
#
# FOUR POOLS, all K=4, all emitted at seed 0:
#   seed      -- four WKD-F runs differing only in seed          (the paper's headline recipe; deep-ensemble-like)
#   objective -- WKD-F + CCC + MMD + Rao-Blackwell, one seed each (diversity from the LOSS, not the init)
#   mixed     -- two WKD-F seeds + CCC + MMD                      (does adding objective diversity to seed
#                                                                  diversity buy anything beyond either alone?)
#   ratio     -- WKD-F at ratio 2 and ratio 4, two seeds each     (the weakest perturbation: same loss family)
#
# THE PREDICTION, stated before the run. If diversity is fungible -- only its MAGNITUDE matters -- all four land
# within noise and the honest conclusion is "seeds are enough, and seeds are the cheapest source". If instead
# `objective` wins, we have a second, orthogonal lever and a genuinely new recommendation. If `ratio` is clearly
# worst, that confirms the mechanism is about disagreement rather than about the number of members. `ratio` is
# the internal negative control.
#
# COST. Zero training: every member is an existing certified checkpoint. This is emission + cell-eval only.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else
SSD=$SCD_DATA; REPO=$SCD_REPO; B=$SCD_RUNS
PY=$SCD_PYTHON
OUT=$B/ens_div; mkdir -p "$OUT"

# Resolve one run dir per (group, arm, seed); skip a pool if any member is missing rather than silently
# substituting -- a pool of 3 is not comparable to a pool of 4.
pick () { ls -d "$1" 2>/dev/null | head -1; }
W0=$(pick "$B/beyondw_full/distilled_plus_wkdf_seed0")
W1=$(pick "$B/beyondw_full/distilled_plus_wkdf_seed1")
W2=$(pick "$B/beyondw_full/distilled_plus_wkdf_seed2")
W3=$(pick "$B/beyondw_full/distilled_plus_wkdf_seed3")
# CCC: the certified best setting is gamma=0.3 with the dnorm leg off (§6k); `abs_ccc0.3_dn0_*` is that arm.
# MMD: the calibrated bandwidth is 3.0 (EXP-3), i.e. `mmd_bw3.0_*` -- bw 0.33 is the arm that lost, and using it
# here would stack a known-bad member into the pool and confound "objective diversity" with "one weak member".
CCC=$(pick "$B/ccc_seeds/abs_ccc0.3_dn0_seed0"); [ -z "$CCC" ] && CCC=$(pick "$B/ccc_seeds/abs_ccc0.3_dn0_seed1")
MMD=$(pick "$B/beyondw_mmdbw/mmd_bw3.0_seed0")
RB=$(pick  "$B/wkdf_rb/rb_seed0")
R4a=$(pick "$B/wkdf_ratio/ratio4_seed0"); R4b=$(pick "$B/wkdf_ratio/ratio4_seed1")

emit () {   # <tag> <comma-separated member dirs> <gpu>
  local TAG=$1 DIRS=$2 GPU=$3 R="$OUT/$1"
  [ -f "$R/celleval/agg_results.csv" ] && { echo "[skip] $TAG"; return 0; }
  case "$DIRS" in *,,*|,*|*,) echo "[SKIP $TAG] a member dir did not resolve: $DIRS"; return 0;; esac
  rm -rf "$R"; mkdir -p "$R"
  CUDA_VISIBLE_DEVICES=$GPU WANDB_MODE=offline timeout 3000 $PY "$REPO/experiments/m7_fewshot_distill.py" \
      --truth $SSD/arc_data/tahoe_holdout_h5ad/c26.h5ad --plate_filter plate10 --train_plates all \
      --split_toml $SSD/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml \
      --teacher_sim $SSD/scdistill_fewshot/C32_simulated_fewshot.h5ad --fewshot_test_only \
      --line C32 --dim 2000 --student_arch state_xs --kd_space raw --smoke --steps 2 --val_frac 0.15 \
      --eval_every 1 --val_metric pearson_delta --wkdf_gamma 1.0 --wkdf_ratio 2.0 --bs 256 \
      --n_cells 300 --n_eval_cells 500 --seed 0 --arms distilled_plus_wkdf \
      --ensemble_from "$DIRS" --out "$R" --emit_adata "$R/adata" > "$R/emit.log" 2>&1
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

echo "[div] members: W0..W3, CCC=$CCC MMD=$MMD RB=$RB R4=$R4a,$R4b"
i=0
for J in "seed|$W0,$W1,$W2,$W3" "objective|$W0,$CCC,$MMD,$RB" "mixed|$W0,$W1,$CCC,$MMD" "ratio|$W0,$W1,$R4a,$R4b"; do
  emit "${J%%|*}" "${J##*|}" $((i % 4)) &
  i=$((i+1))
  while [ "$(jobs -rp | wc -l)" -ge 4 ]; do sleep 5; done
done
wait
echo "ENS_DIV_DONE"
