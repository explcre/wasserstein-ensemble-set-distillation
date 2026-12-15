#!/bin/bash
# =============================================================================================================
# preflight.sh -- SOURCE THIS AT THE TOP OF EVERY SLURM SCRIPT.
#
#   source $SCD_REPO/runners/lab_slurm/preflight.sh
#   need_file "$SIM" "teacher sim"
#
# It exists because the same failures kept recurring across 44 independent SLURM scripts that shared NOTHING:
#
#   * PATH TRANSLATION (5 jobs died on this). The data root was native on one node and network-mounted at a
#     DIFFERENT absolute path on the others ($SCD_DATA vs the entries of $SCD_DATA_ALT). A path baked for one
#     node is WRONG on the others and fails at first read -- 40 minutes in, after the GPU is already burnt.
#   * NO PREFLIGHT. Jobs discovered a missing file, a wrong env, or an unwritable output only after allocation.
#   * GPU MISCOUNTING. `squeue | wc -l` counts JOBS, not GPUs; one job held 4. We over-committed a node while
#     believing we were under the cap.
#
# This sets $SSD and $PY for the node it actually lands on, and gives you `need_file` / `need_dir`, which FAIL IN
# SECONDS naming the offending path.
# =============================================================================================================
set -euo pipefail

# ---- the SSD, wherever it is on this node --------------------------------------------------------------
# OVERRIDE (a single machine, e.g. one with local NVMe): export SSD_BASE=<your data root> and it is used
# verbatim, skipping the probe. This is the single knob that made all 44 of the campaign's slurm_*.sh usable off
# its original cluster (they all source this file). Otherwise the probe walks $SCD_DATA and then each colon-
# separated entry of $SCD_DATA_ALT (config.env), which is where a data root that is mounted at a different
# absolute path on different nodes is declared.
SSD=""
_alts="${SCD_DATA_ALT:-}"; _alts="${_alts//:/ }"
if [ -n "${SSD_BASE:-}" ]; then
  SSD="$SSD_BASE"
  [ -d "$SSD" ] || { echo "FATAL[preflight]: SSD_BASE='$SSD' is not a directory." >&2; exit 1; }
else
  for _cand in $SCD_DATA $_alts; do
    [ -d "$_cand/envs/tx1/bin" ] || [ -d "$_cand/arc_data" ] && { SSD="$_cand"; break; }
  done
  if [ -z "$SSD" ]; then
    echo "FATAL[preflight]: the data root is not reachable from $(hostname -s)." >&2
    echo "   tried $SCD_DATA${_alts:+ and $_alts}" >&2
    echo "   set SCD_DATA (and SCD_DATA_ALT) in config.env, or export SSD_BASE=<your data root> to override." >&2
    exit 1
  fi
fi
export SSD
export REPO=$SCD_REPO

# ---- resolve an env's python: PREFER $HOME/envs (NFS, reliable on all nodes) over the SSD sshfs mount ----
# The SSD mount chokes on the many-small-.so reads of a heavy env from node-b/node-c (§6fi). Envs belong in
# HOME per the SSD announcement. Usage: `$(env_py trl_gkd)` -> a python path that exists + reads reliably here.
env_py() {   # env_py <env-name>  -> echoes the preferred python path for this node
  local name="$1"
  if [ -x "$HOME/envs/$name/bin/python" ]; then echo "$HOME/envs/$name/bin/python"
  else echo "$SSD/envs/$name/bin/python"; fi
}
export PY="$(env_py tx1)"   # default interpreter, HOME-preferred (§6fi)

# ---- translate an SSD path to THIS node's mount root ---------------------------------------------------
ssd_path() {   # ssd_path <abs-path>  -> echoes a path that exists on this node (or the input, unchanged)
  local p="$1"
  [ -e "$p" ] && { echo "$p"; return; }
  for _src in $SCD_DATA $_alts; do
    case "$p" in
      "$_src"*) local tail="${p#$_src}"
                for _dst in $SCD_DATA $_alts; do
                  [ -e "$_dst$tail" ] && { echo "$_dst$tail"; return; }
                done ;;
    esac
  done
  echo "$p"
}

# ---- hard preconditions: fail in SECONDS, naming the file ----------------------------------------------
need_file() {  # need_file <path> [description]
  local p; p="$(ssd_path "$1")"
  [ -f "$p" ] || { echo "FATAL[preflight]: ${2:-file} not readable from $(hostname -s): $1" >&2; exit 1; }
  echo "$p"
}
need_dir() {
  local p; p="$(ssd_path "$1")"
  [ -d "$p" ] || { echo "FATAL[preflight]: ${2:-dir} not readable from $(hostname -s): $1" >&2; exit 1; }
  echo "$p"
}

# ---- refuse to silently overwrite a finished result -----------------------------------------------------
no_clobber() { # no_clobber <out_DIR> [marker]   -- DIRECTORY ONLY. For a file output use no_clobber_file.
  # 248919: I passed a FILE path here. `mkdir -p` then created `C32_simulated.h5ad` AS A DIRECTORY, and Arc's CLI
  # died with `IsADirectoryError` 55s in. The guard meant to protect the output DESTROYED it. Refuse the misuse.
  case "$1" in
    *.h5ad|*.h5|*.json|*.csv|*.ckpt|*.pt|*.npy|*.txt|*.log)
      echo "FATAL[preflight]: no_clobber takes a DIRECTORY, but got a file path: '$1'" >&2
      echo "                  mkdir -p would create it AS A DIRECTORY (this cost job 248919). Use no_clobber_file." >&2
      exit 1 ;;
  esac
  local marker="${2:-summary.json}"
  [ -f "$1/$marker" ] && { echo "FATAL[preflight]: $1/$marker exists -- refusing to overwrite a finished result." >&2; exit 1; }
  mkdir -p "$1"
}

no_clobber_file() { # no_clobber_file <out_FILE>  -- refuse to overwrite a finished artifact; make its PARENT dir.
  [ -e "$1" ] && [ ! -d "$1" ] && { echo "FATAL[preflight]: $1 exists -- refusing to overwrite a finished artifact." >&2; exit 1; }
  [ -d "$1" ] && { echo "FATAL[preflight]: $1 exists as a DIRECTORY (the 248919 bug). Remove it." >&2; exit 1; }
  mkdir -p "$(dirname "$1")"
}

# ---- pick a DIFFERENT env, and PROVE it has what the job needs ------------------------------------------
# A new bug class, caught the hard way: job 248074 died in 20s with `ModuleNotFoundError: No module named 'trl'`
# because preflight's default $PY is the `tx1` env, which has no TRL -- the GKD jobs need the dedicated
# `trl_gkd` env. Right paths, WRONG INTERPRETER. So an env switch must PROVE the module imports, not just that
# the binary exists: `use_env trl_gkd trl` fails in SECONDS naming the missing module, instead of 20s into a
# GPU allocation (or, worse, 40 minutes in when a lazy import finally fires).
use_env() {   # use_env <env-name> [module-that-must-import ...]
  local name="$1"; shift
  # PREFER a HOME copy of the env (NFS, reliable on all nodes) over the SSD sshfs mount, which chokes on the
  # many-small-.so reads of a heavy env from node-b/node-c (§6fi; the SSD announcement says envs belong in
  # HOME, not on the mount). Falls back to the SSD env if no home copy exists.
  local p="$HOME/envs/$name/bin/python"
  [ -x "$p" ] || p="$SSD/envs/$name/bin/python"
  [ -x "$p" ] || { echo "FATAL[preflight]: env '$name' not found in \$HOME/envs or $SSD/envs" >&2; exit 1; }
  for m in "$@"; do
    "$p" -c "import $m" 2>/dev/null || {
      echo "FATAL[preflight]: env '$name' cannot import '$m' -- wrong interpreter for this job." >&2
      exit 1; }
  done
  export PY="$p"
  echo "[preflight] env=$name  py=$PY  verified: ${*:-<no modules checked>}"
}

[ -x "$PY" ] || { echo "FATAL[preflight]: python not executable: $PY" >&2; exit 1; }

# ---- the PROTOCOL helpers, available to every wrapper that sources preflight ----------------------------
# protocol.sh defines `load_protocol <task>` (train-to-full/best-val knobs, §6gz-protocol-enforced) and
# `wandb_setup <family>` / `wandb_off <reason>` (§6gz-wandb-default). Sourcing it HERE means a wrapper cannot
# be missing them, and there is nowhere for a second copy of either helper to grow. Defines functions only.
# shellcheck source=c2s_distill/protocol.sh
source "$REPO/c2s_distill/protocol.sh"

echo "[preflight] node=$(hostname -s)  ssd=$SSD  py=$PY  job=${SLURM_JOB_ID:-none}  task=${SLURM_ARRAY_TASK_ID:-none}"
echo "[preflight] gpus visible: ${CUDA_VISIBLE_DEVICES:-unset}"

# =============================================================================================================
# ssd_bin <env> <console-script> -- run an installed console-script WITHOUT trusting its shebang.
#
# WHY. pip bakes an ABSOLUTE interpreter path into every console-script at install time:
#     $ head -1 .../envs/state_v0102/bin/state
#     #!$SCD_DATA/envs/state_v0102/bin/python
# That path exists only on the node the env was installed from -- every other node mounts the same root at one
# of the $SCD_DATA_ALT paths. So the binary dies with the useless
#     "cannot execute: required file not found"   (exit 127, in ONE second)
# ...which reads like a missing file, not a missing INTERPRETER. Job 248915 died exactly this way.
#
# This is the SSD path-translation bug (already fixed for our own paths via resolve_ssd/need_file) reappearing
# inside third-party binaries, where resolve_ssd cannot reach. Calling the interpreter EXPLICITLY bypasses the
# shebang entirely and works on every node.
#
# Usage:  $(ssd_bin state_v0102 state) tx infer ...     -> "<py> <script>" ; the shebang is never consulted.
# =============================================================================================================
ssd_bin() {
  local env="$1" script="$2"
  local py="$SSD/envs/$env/bin/python"
  local sc="$SSD/envs/$env/bin/$script"
  [ -x "$py" ] || { echo "FATAL: interpreter not found: $py" >&2; exit 1; }
  [ -f "$sc" ] || { echo "FATAL: console-script not found: $sc" >&2; exit 1; }
  echo "$py $sc"
}

# retry_sshfs <cmd...> -- run a command, retrying up to 6x on the intermittent sshfs env-read PermissionError
# (reading .so files over the sshfs mount fails ~randomly on the fast nodes; §6eq). Import failures are fast
# (~10s), so retrying is cheap and usually succeeds within a few tries.
retry_sshfs() {
  local n=0 max=${RETRY_SSHFS_MAX:-20}   # each successful read page-caches that file, so a long import chain
  until "$@"; do                          # converges within more tries than 6 during a bad sshfs window (§6eq)
    n=$((n+1))
    [ $n -ge $max ] && { echo "retry_sshfs: FAILED after $max attempts: $*" >&2; return 1; }
    echo "retry_sshfs: attempt $n failed (likely sshfs env-read); retrying in 8s..." >&2
    sleep 8
  done
}

# warm_hf_model <model_id...> -- FUNDAMENTAL fix for the recurring "couldn't connect to huggingface.co / not in
# cached files" OSError that hits offline jobs when the sshfs HF cache mount is COLD (§6gz-onpolicy-ckpt fail 254538;
# §bashrc-hf-trap; §6eq). Root cause: HF from_pretrained reads a snapshot file, the cold-mount read intermittently
# fails, HF misreports it as "uncached" and tries to download, HF_HUB_OFFLINE blocks it -> confusing OSError. This
# (a) retries an offline AutoConfig load (the exact failing op) so the mount page-caches before the real load, (b)
# warms the tensor/tokenizer files, and (c) FAILS LOUDLY with the true cause if a model is genuinely absent. Call it
# in every slurm AFTER exporting HF_HOME/HF_HUB_OFFLINE and selecting the env, BEFORE the python training call.
warm_hf_model() {
  local cache="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}" m dir
  for m in "$@"; do
    [ -n "$m" ] || continue
    dir="$cache/models--${m//\//--}"
    [ -d "$dir" ] || { echo "[preflight] warm_hf_model FATAL: '$m' is NOT in the HF cache ($dir missing). Offline load WILL fail -- stage the model into $cache first (this is the real cause, not a network error)." >&2; return 1; }
    retry_sshfs env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY" -c "from transformers import AutoConfig; AutoConfig.from_pretrained('$m')" 2>/dev/null \
      || { echo "[preflight] warm_hf_model FATAL: '$m' present but not offline-loadable after retries (corrupt/partial snapshot?)." >&2; return 1; }
    find "$dir/snapshots" -maxdepth 2 -type f \( -name '*.safetensors' -o -name '*.bin' -o -name 'tokenizer*.json' -o -name '*.model' \) 2>/dev/null \
      | while read -r f; do retry_sshfs head -c 1048576 "$f" >/dev/null 2>&1 || true; done
    echo "[preflight] warm_hf_model: '$m' warmed + offline-verified"
  done
}
