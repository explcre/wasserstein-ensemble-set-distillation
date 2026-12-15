#!/bin/bash
# Several arm-seed runs packed on one GPU, each its own process and CUDA context (as on the B200). The campaign
# packed four per 24 GB GPU (two for state_m). Refuses to run unless smoke.sh passed.
#   train_pack.sh "ratio4:3 rb:3 cccCb05:3 calib:3"
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$R/_env.sh"   # paths + identity come from config.env, nowhere else
[ -f "$SCD_REB_OUT/SMOKE_OK" ] || { echo "smoke did not pass; refusing (run rebuttal/smoke.sh first)"; exit 1; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
for spec in $1; do bash "$R/train_arm.sh" "${spec%%:*}" "${spec##*:}" & sleep 20; done
wait; echo PACK_DONE
