#!/bin/bash
# Sourced by every runner in rebuttal/. Loads config.env through runners/_env.sh (same rules: already-exported
# variables win, missing roots fail loudly), then gives the rebuttal-phase roots their defaults under $SCD_RUNS
# when config.env leaves them empty.
#
#     source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/runners/_env.sh" || { return 1 2>/dev/null || exit 1; }
: "${SCD_REB_TRAIN:=$SCD_RUNS/rebuttal_train}"       # train_arm.sh: one <arm>_seed<s>/ per run
: "${SCD_REB_OUT:=$SCD_RUNS/rebuttal_out}"           # emit_one.sh: one <tag>/ per emission (members.npz, celleval/)
: "${SCD_REB_RESULTS:=$SCD_RUNS/rebuttal_results}"   # analysis.py: <name>.json
export SCD_REB_TRAIN SCD_REB_OUT SCD_REB_RESULTS
mkdir -p "$SCD_REB_OUT"
