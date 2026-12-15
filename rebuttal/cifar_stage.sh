#!/bin/bash
# E12 staging: copy the exact inputs of the Table-4 WKD-F runs into $SCD_CIFAR_E12, write their sha256 manifest from
# the SOURCE side, and verify the copies against it (cifar_e12.sh re-verifies before every run). The campaign pushed
# the same files to a GPU node's local disk; the manifest and its check are what made that safe, and are kept.
#
# Inputs: the CIFAR-100 python archive ($SCD_DATA/cifar/cifar-100-python, as runners/run_wkd_official.sh), the
# RN32x4 teacher (repos/mdistiller/download_ckpts), the six WKD-F students of runners/run_wkd_official.sh
# (seeds 0-5, `student_latest`), and the pinned WKD checkout (setup_third_party.sh).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else
L=${SCD_CIFAR_E12:?set SCD_CIFAR_E12 in config.env}
DATA=$SCD_DATA/cifar/cifar-100-python
CK=$SCD_REPO/repos/mdistiller/download_ckpts/cifar_teachers/resnet32x4_vanilla
M=${CIFAR_MEMBERS_ROOT:-$SCD_RUNS/imgkd_official}
WKD=$SCD_REPO/repos/WKD
mkdir -p "$L/data" "$L/download_ckpts/cifar_teachers" "$L/members" "$L/repos"
MAN=$L/manifest.sha256.src; : > "$MAN"
( cd "$(dirname "$DATA")" && sha256sum cifar-100-python/{train,test,meta} ) | sed 's#  #  data/#' >> "$MAN"
( cd "$(dirname "$CK")" && sha256sum resnet32x4_vanilla/ckpt_epoch_240.pth ) | sed 's#  #  download_ckpts/cifar_teachers/#' >> "$MAN"
for s in 0 1 2 3 4 5; do
  mapfile -t hit < <(find "$M" -path "*wkdf_official_seed${s}*" -name student_latest)
  [ ${#hit[@]} = 1 ] || { echo "expected one student_latest for WKD-F seed $s under $M, found ${#hit[@]}"; exit 1; }
  mkdir -p "$L/members/seed$s"; command cp -f "${hit[0]}" "$L/members/seed$s/student_latest"
  echo "$(sha256sum "${hit[0]}" | cut -d' ' -f1)  members/seed$s/student_latest" >> "$MAN"
done
( cd "$WKD" && sha256sum mdistiller/distillers/WKD.py tools/train.py configs/cifar100/wkd_f/res32x4_res8x4.yaml \
    configs/cifar100/wkd_lf/res32x4_res8x4.yaml wkd_cost_matrix/cifar100/resnet32x4/linear_cka.pth ) \
    | sed 's#  #  repos/WKD/#' >> "$MAN"
command cp -rf "$DATA" "$L/data/"
command cp -rf "$CK" "$L/download_ckpts/cifar_teachers/"
rsync -a --delete --exclude data --exclude download_ckpts --exclude output --exclude wandb --exclude __pycache__ \
    "$WKD/" "$L/repos/WKD/"
mv -f "$MAN" "$L/manifest.sha256"
( cd "$L" && sha256sum -c manifest.sha256 ) && echo STAGE_VERIFIED
