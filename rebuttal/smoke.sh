#!/bin/bash
# Smoke for the emission runner: one member, seed-0 block, scored. It must reproduce runners/kcurve_unbiased.sh's
# K1_p0 point on all 70 perturbations; only then is SMOKE_OK written, which run_tasks.sh and train_pack.sh
# require. The tolerance is 1e-6: re-emitting on other hardware than the K-curve's moves float32 scores by ~3e-7
# (the campaign's CPU re-emission of a B200 run: 2.98e-7, accepted at 1e-6); on the same hardware it is bitwise.
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$R/_env.sh"   # paths + identity come from config.env, nowhere else
B=$SCD_RUNS
rm -f "$SCD_REB_OUT/SMOKE_OK"
SECONDS=0
bash "$R/emit_one.sh" smoke_s0 0 "$B/beyondw_full/distilled_plus_wkdf_seed0" 1
echo "elapsed ${SECONDS}s"
A="$SCD_REB_OUT/smoke_s0" K="$B/kcurve_unbiased/K1_p0" $SCD_PYTHON - <<'PYEOF'
import os, pandas as pd, numpy as np
a = pd.read_csv(os.environ["A"] + "/celleval/results.csv", index_col=0)
b = pd.read_csv(os.environ["K"] + "/celleval/results.csv", index_col=0)
d = (a["pearson_delta"] - b.loc[a.index, "pearson_delta"]).abs().max()
print("max |per-pert diff| vs kcurve K1_p0:", d, " mean", a["pearson_delta"].mean(), b["pearson_delta"].mean())
ok = len(a) == 70 and d < 1e-6
print("SMOKE_PASS" if ok else "SMOKE_FAIL")
z = np.load(os.environ["A"] + "/members.npz", allow_pickle=True); print(sorted(z.files))
raise SystemExit(0 if ok else 1)
PYEOF
rc=$?
[ $rc = 0 ] && touch "$SCD_REB_OUT/SMOKE_OK"
exit $rc
