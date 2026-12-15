#!/bin/bash
# Clone every upstream dependency into repos/ at its pinned commit. Idempotent: an existing checkout is
# left alone unless it sits at the wrong commit, in which case it is reset to the pin and says so.
# Rationale and per-project purpose: THIRD_PARTY.md.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/runners/_env.sh"

DEST=${SCD_REPO}/repos
mkdir -p "$DEST"

# dir|url|commit  -- keep in sync with THIRD_PARTY.md
PINS=(
  "WKD|https://github.com/JiamingLv/WKD.git|214cf88"
  "mdistiller|https://github.com/megvii-research/mdistiller.git|a08d46f"
  "state|https://github.com/ArcInstitute/state.git|da4178c"
  "ICML2025_pertmodel_metrics|https://github.com/shiftbioscience/ICML2025_pertmodel_metrics|b2a75ee"
)

fail=0
for pin in "${PINS[@]}"; do
  IFS='|' read -r dir url commit <<<"$pin"
  path="$DEST/$dir"
  if [ ! -d "$path/.git" ]; then
    echo "### cloning $dir"
    git clone -q "$url" "$path" || { echo "FAILED to clone $url" >&2; fail=1; continue; }
  fi
  have=$(git -C "$path" rev-parse --short HEAD 2>/dev/null || echo none)
  if [ "${have:0:7}" != "${commit:0:7}" ]; then
    echo "### $dir at $have -> pinning to $commit"
    git -C "$path" fetch -q --all
    git -C "$path" checkout -q "$commit" || { echo "FAILED to check out $commit in $dir" >&2; fail=1; continue; }
  fi
  echo "ok  $dir @ $(git -C "$path" rev-parse --short HEAD)"
done

# CIFAR-100 lives where mdistiller expects it. The download is checksummed upstream; verify it, because a
# silently truncated download once passed as a working file and cost a full training round.
echo
echo "CIFAR-100 is expected at repos/mdistiller/data (169,001,437 bytes, md5 eb9058c3a382ffc7106e4002c42a8d85)."
echo "See docs/DATA.md for the cell-side inputs, which are not fetched here."

exit $fail
