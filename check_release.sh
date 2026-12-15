#!/bin/bash
# Gate for the release tree. Run before packaging, and after any edit.
#
#   1 ANONYMITY   no user, host, account, institution, tracking entity or personal absolute path
#                 (`.git` is excluded: zlib-compressed objects produce false positives on any regex)
#   2 PATHS       no machine-specific absolute path outside config.env
#   3 SYNTAX      every Python file byte-compiles
#   4 IMPORTS     the CPU-importable modules import (needs the training environment; skipped otherwise)
#
# Exit status is the number of failed gates, so it is usable in CI.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
fail=0

# Patterns are written split (a[b]c) so this script does not itself trip the grep that reads it.
IDENT='pengchx[3]|explcr[e]|ai-uiu[c]|\buiu[c]\b|\buc[i]\b|zhangla[b]|\bgalax[y]\b|laniake[a]|voyage[r]'
# This release is public and named, so its OWN canonical addresses are not leaks. They are stripped
# from a candidate line before it is judged; the account name on its own is still a failure.
SELF='https://github\.com/explcr[e]/wasserstein-ensemble-set-distillation|https://explcr[e]\.github\.io/wasserstein-ensemble-set-distillation'
PATHS='/home/[a-z]|/mnt/ss[d]|/srv/dis[k]|/tmp/galaxy_|/lv_scratc[h]'

echo "== 1. anonymity =="
raw=$(grep -rniE "$IDENT" . --exclude=check_release.sh --exclude-dir=repos --exclude-dir=__pycache__ --exclude-dir=.git 2>/dev/null)
if hits=$(printf '%s\n' "$raw" | sed -E "s#${SELF}##g" | grep -iE "$IDENT"); then
  echo "FAIL: identifying strings present"; echo "$hits" | head -20; fail=$((fail+1))
else
  echo "ok"
fi

echo "== 2. absolute paths =="
if hits=$(grep -rnE "$PATHS" . --exclude=check_release.sh --exclude=config.env --exclude-dir=repos --exclude-dir=__pycache__ --exclude-dir=.git 2>/dev/null); then
  echo "FAIL: machine-specific paths outside config.env"; echo "$hits" | head -20; fail=$((fail+1))
else
  echo "ok"
fi

echo "== 3. python syntax =="
PY=${SCD_PYTHON:-python3}
command -v "$PY" >/dev/null 2>&1 || PY=python3
if "$PY" -m compileall -q . >/dev/null 2>&1; then echo "ok"; else
  echo "FAIL: byte-compile"; "$PY" -m compileall -q . 2>&1 | head -20; fail=$((fail+1)); fi
find . -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null

echo "== 4. imports (CPU) =="
if "$PY" -c "import torch" >/dev/null 2>&1; then
  SCD_REPO=${SCD_REPO:-$PWD} "$PY" - <<'EOF'
import os, sys
sys.path[:0] = [os.environ["SCD_REPO"], os.path.join(os.environ["SCD_REPO"], "set_distill")]
bad = []
for m in ("energy", "wkd_baseline", "earlystop", "labkit"):
    try:
        __import__(m)
    except Exception as e:
        bad.append(f"{m}: {type(e).__name__}: {e}")
print("FAIL: " + "; ".join(bad) if bad else "ok")
sys.exit(1 if bad else 0)
EOF
  [ $? -eq 0 ] || fail=$((fail+1))
else
  echo "skip (torch not importable; run inside the training environment)"
fi

echo
[ $fail -eq 0 ] && echo "RELEASE OK" || echo "RELEASE NOT CLEAN: $fail gate(s) failed"
exit $fail
