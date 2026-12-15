#!/bin/bash
#SBATCH --job-name=scd_imgkd
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/imgkd_%x_%j.log
set -euo pipefail
mkdir -p logs

# =============================================================================================================
# CIFAR-100 knowledge-distillation bed for VISReg -- ONE arm per job.
#
#   ARM=kd bash runners/slurm_submit.sh image_kd/slurm_imgkd_cifar100.sh \
#            --job-name=scd_imgkd-res56res20-kd
#   ARM=visreg_shape (also: visreg_shapevar | visreg_full | visreg_energy | fitnet | rkd | nst | wkdf), same
#            command with that arm's job name;
#   the four visreg_* arms as one throttled array: add --array=0-3%1 and drop ARM.
#   ARM reaches the job because sbatch exports the submitting environment by default (--export=ALL).
#
# BLOCKING ORDER (project hard rule -- reproduce THEIR number with THEIR code before trusting ours):
#   ARM=kd is the PROTOCOL VALIDATION. It runs mdistiller's OWN tools/train.py on a config whose every
#   protocol field is copied from their configs, and must land at the published 70.66 +- ~0.3 top-1 for
#   ResNet56->ResNet20 (DKD CVPR'22 Table 1, average of 5 trials). Nothing downstream is interpretable until
#   it does. The visreg_* arms are prepared but must not be READ before that.
#
# DATA LOCALITY. LOG.PREFIX and the CIFAR-100 / teacher-checkpoint symlinks under
# repos/mdistiller/{data,download_ckpts} all resolve under $SCD_DATA, so point SCD_DATA (and, if your data root
# is mounted at different absolute paths on different nodes, SCD_DATA_ALT) at a fast local filesystem in
# config.env rather than pinning the job to one machine: the campaign's own runs carried a `--nodelist` pin here
# for exactly that reason, and it is gone because it means nothing on anyone else's cluster. A network mount
# will work but is a poor place to stream training data from. CIFAR-100 is 170 MB and is read fully into RAM by
# torchvision, so one read at startup is the whole data cost.
#
# SUBMIT WITH:  bash runners/slurm_submit.sh image_kd/slurm_imgkd_cifar100.sh --job-name=scd_imgkd-res56res20-kd
# Nothing cluster-specific is set in the #SBATCH lines above: Slurm does not expand shell variables there, so a
# `--partition` directive naming one is submitted as that literal text and is silently wrong rather than
# rejected. The queue, account and QoS come from config.env and reach sbatch through the input variables
# sbatch(1) documents -- SBATCH_PARTITION / SBATCH_ACCOUNT / SBATCH_QOS (README.md, "Running the SLURM
# scripts"). Plain `sbatch` works too if you export those yourself and `mkdir -p logs` first: Slurm opens
# the --output file before this script's first line runs.
# RECORD, NOT AN ENTRY POINT: the body below sources runners/lab_slurm/preflight.sh, which sources
# c2s_distill/protocol.sh -- a file of the earlier campaign that is not part of this release -- so the job
# stops at that line. The flat runners in runners/ reproduce the same arms (README.md's claim table).
# =============================================================================================================
source "$SCD_REPO/runners/lab_slurm/preflight.sh"
cd "$REPO"

# One arm per job. As an ARRAY (the decomposition), the task id selects the arm from DECOMP_ARMS; submit with
# `--array=0-3%1` so at most one runs at a time (the campaign throttled itself to stay inside a shared GPU
# fair-share cap; set `%N` to whatever your own allocation allows).
DECOMP_ARMS=(visreg_shape visreg_shapevar visreg_full visreg_energy)
if [ -z "${ARM:-}" ] && [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  ARM="${DECOMP_ARMS[$SLURM_ARRAY_TASK_ID]}"
fi
ARM="${ARM:-kd}"
use_env tx1 torch torchvision yacs tensorboardX wandb   # wandb: the per-epoch curve (§6gz-wandb-default)

# mdistiller targets torch 1.9; their `load_checkpoint` calls torch.load() without `weights_only`, which
# torch>=2.6 defaults to True and then refuses their teacher checkpoints (numpy scalars in the pickle:
# "Unsupported global: numpy.core.multiarray.scalar"). This env var restores the 1.9 behaviour WITHOUT editing
# their file -- the checkpoints are the ones megvii-research published, verified by size and by the run itself.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

MD="$REPO/repos/mdistiller"
need_dir "$MD" "official mdistiller checkout"
need_file "$MD/data/cifar-100-python/train" "CIFAR-100 train batch (torchvision layout)"
need_file "$MD/data/cifar-100-python/test" "CIFAR-100 test batch"
need_file "$MD/download_ckpts/cifar_teachers/resnet56_vanilla/ckpt_epoch_240.pth" "resnet56 teacher ckpt"
IMGKD_OUT=$(need_dir "$SCD_DATA/imgkd/output" "LOG.PREFIX output root")

# ---- W&B -- DEFAULT ON, ONLINE when reachable (§6gz-wandb-default) --------------------------------------
# The probe + offline fallback + project name have ONE implementation, in c2s_distill/protocol.sh (sourced by
# preflight.sh). This bed logs through mdistiller's / WKD's OWN code: with `LOG.WANDB: True` (set in the arm
# YAMLs, and in protocol.WANDB_PROJECTS["image"] == their `EXPERIMENT.PROJECT`) their trainer records
# `test_acc` (top-1), `test_acc_top5`, `train_acc`, `train_loss`, `current lr` EVERY EPOCH and keeps a running
# `summary["best_acc"]` -- exactly the per-epoch validation curve this bed needs, from the authors' own code.
#
# WHY THE SWITCH IS IN THE YAML AND NOT ON THE COMMAND LINE: mdistiller's `main()` APPENDS every trailing
# `KEY VALUE` opt to `experiment_name`, which is the OUTPUT DIRECTORY -- so `... LOG.WANDB True` would silently
# relocate every checkpoint and break the resume of a running array. `WANDB=0 sbatch ...` still opts out: it
# exports `WANDB_MODE=disabled`, which makes their `wandb.init` a total no-op instead (no run, no files).
wandb_setup image
export WANDB_DIR="$IMGKD_OUT"
# The `wkdf` arm runs the AUTHORS' repo on the AUTHORS' config, which we cannot edit, so its switch HAS to be a
# command-line opt -- it always was (`LOG.WANDB False`), so its experiment_name already carries the opt and this
# only changes False -> True inside a name that already existed in that form. Ours are set in the YAMLs above.
WKD_WANDB=$([ "$WANDB" = "1" ] && echo True || echo False)

# ---- CPU preflight: the distiller's own tests + a 1-batch full-pipeline dry run of EVERY arm, every time,
# ---- before the GPU is touched (feedback_preflight_before_gpu / feedback_dry_run_one_sample) -------------
echo "[preflight] VISReg distiller tests (CPU)"
PYTHONPATH= "$PY" -m image_kd.tests.test_visreg_distiller
PYTHONPATH= "$PY" -m image_kd.tests.test_combined_wkdf_shape   # §6gz-combined reductions + provenance
echo "[preflight] 1-batch dry run of every arm on the REAL data + REAL teacher (CPU)"
PYTHONPATH= "$PY" -m image_kd.dry_run

# mdistiller is imported IN PLACE (repos/ is a read-only upstream clone; we never run their `setup.py develop`,
# which would write into the checkout), so their tools/train.py needs the package root on PYTHONPATH.
case "$ARM" in
  # ---- BASELINES: their code, their configs. Never our shim. --------------------------------------------
  kd)      CMD=(env "PYTHONPATH=$MD" "$PY" "$MD/tools/train.py"
                --cfg "$REPO/image_kd/configs/cifar100/kd/res56_res20.yaml") ;;
  fitnet|rkd|nst)
           CMD=(env "PYTHONPATH=$MD" "$PY" "$MD/tools/train.py"
                --cfg "$REPO/image_kd/configs/cifar100/baselines/${ARM}_res56_res20.yaml") ;;
  # WKD-F (NeurIPS'24) -- THEIR repo, THEIR tools/train.py, THEIR config, untouched. Their CIFAR wkd_f configs
  # exist only for RN32x4->RN8x4 and WRN40-2->SNV1, so this arm runs the pair where their 76.77+-0.26 is
  # published; re-tuning their weight onto RN56->RN20 would be OUR tuning of THEIR method, not a baseline.
  # Their train.py puts its own repo on sys.path and seeds itself (EXPERIMENT.SEED 10 in that config).
  wkdf)    WKDR="$REPO/repos/WKD"
           need_file "$WKDR/configs/cifar100/wkd_f/res32x4_res8x4.yaml" "official WKD-F CIFAR config"
           CMD=("$PY" "$WKDR/tools/train.py"
                --cfg "$WKDR/configs/cifar100/wkd_f/res32x4_res8x4.yaml" LOG.WANDB "$WKD_WANDB") ;;
  # ---- §6gz-combined: the COMBINED objective and its two parents, at RN32x4->RN8x4 (where WKD-F publishes).
  # `comb_wkdf` / `comb_shape` / `comb_wkdfshape` all run through OUR shim on the SAME base (CE only, no KL) and
  # differ from each other in EXACTLY one leg weight, so combined-vs-both-parents is decided without a
  # cross-codebase step. The EXTERNAL anchor stays `ARM=wkdf` above -- THEIR repo, THEIR config, 76.77+-0.26.
  comb_*)  CFG_FILE="$REPO/image_kd/configs/cifar100/visreg/res32x4_res8x4_${ARM#comb_}.yaml"
           need_file "$CFG_FILE" "combined-arm config (design/combined_wkdf_shape.md)"
           CMD=(env PYTHONPATH= "$PY" -m image_kd.train --cfg "$CFG_FILE") ;;
  # ---- OURS: the decomposition, through the shim that only registers the distiller ----------------------
  visreg_*)
           CFG_FILE="$REPO/image_kd/configs/cifar100/visreg/res56_res20_${ARM#visreg_}.yaml"
           need_file "$CFG_FILE" "VISReg arm config"
           CMD=(env PYTHONPATH= "$PY" -m image_kd.train --cfg "$CFG_FILE") ;;
  *)       echo "FATAL: unknown ARM='$ARM'" >&2; exit 1 ;;
esac

# §6gz-imgkd-seeds MULTI-SEED. The image arms were n=1 inside a ~0.5 top-1 noise band (§6gz-imgkd), so no image
# comparison could resolve anything. mdistiller/WKD's train.py takes trailing `KEY VALUE` opts, and it APPENDS
# every trailing opt to `experiment_name` -- which IS the output directory -- so passing EXPERIMENT.SEED both
# seeds the run AND gives each seed its own output dir (no clobber, no manual tagging). DEFAULT-INERT: with SEED
# unset the emitted command line is byte-identical to before, so the already-completed n=1 runs stay reproducible.
SEED=${SEED:-}
if [ -n "$SEED" ]; then
  CMD+=(EXPERIMENT.SEED "$SEED")
  echo "[seed] EXPERIMENT.SEED=$SEED (output dir carries the seed; unset SEED reproduces the original n=1 runs)"
fi

echo "[run] arm=$ARM  cmd: ${CMD[*]}"
"${CMD[@]}"
echo "[done] arm=$ARM  $(date -Is)"
