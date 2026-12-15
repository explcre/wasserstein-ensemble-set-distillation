#!/bin/bash
# Regenerate C32_simulated_fewshot.h5ad = the STATE teacher's PREDICTED cells (the distillation target).
#
# Port of experiments/slurm_fewshot_teacher_infer.sh to this box (no SLURM, no node-a sshfs => preflight.sh
# cannot be sourced; its $SSD probe hardcodes the two cluster mount roots). Everything load-bearing is kept:
#   * the FEWSHOT checkpoint (349 C32 perts in training, 735 held out; Arc cell-eval pearson_delta 0.9195).
#     Not a leak because --fewshot_test_only scores only the 735 test perts, read from Arc's own TOML.
#   * --all-perts is LOAD-BEARING: without it the input is 100% control cells, so the sim would contain ZERO
#     perturbed cells and every distilled arm would silently train on nothing.
#   * --seed 42, and the log1p space checks on BOTH input and output (§6dx: the teacher must be conditioned in
#     the space it was trained in; Arc's CLI clips output to [0,14] so a max check alone cannot catch the bug).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else

SSD=$SCD_DATA
REPO=$SCD_REPO
PY=$SCD_PYTHON
STATE=$SCD_STATE_CLI   # NOT the bare console script (host-specific shebang)

RUN=$SSD/arc_state_se/st_hvg_tahoe/fewshot/state_generalization_X_hvg
CKPT=$RUN/checkpoints/best.ckpt
TOML=$SSD/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml
CTRL=$SSD/scdistill_m1b_v2/C32_ctrl.h5ad
OUT=$SSD/scdistill_fewshot/C32_simulated_fewshot.h5ad
SPLIT=$SCD_RUNS/teacher_split      # kept OUT of the data root

for f in "$CKPT" "$TOML" "$CTRL"; do
  [ -f "$f" ] || { echo "FATAL: missing $f" >&2; exit 1; }
done
[ -e "$OUT" ] && { echo "FATAL: $OUT exists (no-clobber)" >&2; exit 1; }

echo "########## INPUT space check (the load-bearing one, §6dx) ##########"
$PY - "$CTRL" <<'SPACE_EOF'
import sys, h5py, numpy as np
f = h5py.File(sys.argv[1], "r"); X = f["obsm/X_hvg"]
A = np.asarray(X[: min(20000, X.shape[0])], dtype=np.float32)
mx = float(A.max())
print(f"[space] teacher INPUT controls: shape={X.shape} max={mx:.2f} p99.9={np.percentile(A,99.9):.3f}")
print("[space] ARC's ground truth (c26) is max=4.81 p99.9=3.07 ; the OLD corrupt input was max=58.88 (LINEAR)")
if mx > 15.0: raise SystemExit(f"FATAL (6dx): controls are NOT log1p (max={mx:.2f} > 15.0).")
if mx > 8.0:  raise SystemExit(f"FATAL (6dx): control max={mx:.2f} far above Arc's 4.81.")
print("[space] OK -- the teacher is conditioned in the space it was trained in.")
SPACE_EOF

echo "########## FEWSHOT teacher: predicting EVERY pert for C32 from log1p plate10 controls (Arc's CLI) ##########"
time $STATE tx infer \
    --checkpoint "$CKPT" \
    --model-dir "$RUN" \
    --adata "$CTRL" \
    --embed-key X_hvg \
    --pert-col drugname_drugconc \
    --control-pert "[('DMSO_TF', 0.0, 'uM')]" \
    --all-perts \
    --output "$OUT" \
    --seed 42

[ -f "$OUT" ] || { echo "FATAL: no output written" >&2; exit 1; }

echo "########## OUTPUT space check ##########"
$PY - "$OUT" <<'EOF'
import sys, h5py, numpy as np
f = h5py.File(sys.argv[1], "r")
X = f["obsm/X_hvg"] if "obsm" in f and "X_hvg" in f["obsm"] else f["X"]
A = np.asarray(X[: min(50000, X.shape[0])], dtype=np.float32)
mx, p999, mean = float(A.max()), float(np.percentile(A, 99.9)), float(A.mean())
print(f"[space] fewshot sim: shape={X.shape} max={mx:.2f} p99.9={p999:.3f} mean={mean:.4f}")
print("[space] ARC's truth: max=4.81 p99.9=3.07  |  OLD CORRUPT sim: max=14.00 p99.9=4.55")
if mx > 15.0: raise SystemExit(f"FATAL: sim is NOT log1p (max={mx:.2f}).")
if mx > 8.0:  print(f"[WARN] max={mx:.2f} >> Arc's 4.81 -- Arc's CLI clips at 14.0, so 14.00 means CLIPPED.")
if p999 > 4.55: print(f"[WARN] p99.9={p999:.2f} >= the CORRUPT sim's 4.55 -- tail looks inflated, as in 6dx.")
else: print("[space] OK -- the teacher predicts in the space Arc's ground truth lives in.")
EOF

echo "########## record ARC'S SPLIT next to the sim; FAILS if --all-perts missed the held-out perts ##########"
mkdir -p "$SPLIT"
$PY "$REPO/experiments/m7_fewshot_distill.py" --dump_split --fewshot_test_only \
    --split_toml "$TOML" --teacher_sim "$OUT" --line C32 --out "$SPLIT"

echo "[fewshot-infer] DONE -> $OUT"
echo "TEACHER_SIM_DONE"
