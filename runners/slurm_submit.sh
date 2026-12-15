#!/bin/bash
# =============================================================================================================
# slurm_submit.sh -- submit one of this release's SLURM scripts on YOUR cluster.
#
#     bash runners/slurm_submit.sh <script> [extra sbatch options ...]
#     bash runners/slurm_submit.sh image_kd/slurm_imgkd_cifar100.sh --job-name=scd_imgkd-res56res20-kd
#
# WHY IT EXISTS. Slurm does not expand shell variables in `#SBATCH` lines -- a directive like
# a `#SBATCH --partition` directive that names a shell variable is submitted as that literal text, and the job
# is rejected or queued somewhere unintended with no warning. So no `#SBATCH` line in this release names a
# queue, an account or a node. The cluster-specific settings live in config.env and are handed to sbatch here through its documented
# INPUT ENVIRONMENT VARIABLES (sbatch(1), Slurm 22.05.3):
#
#     config.env              exported as          sbatch option it is the same as
#     SCD_SLURM_PARTITION  -> SBATCH_PARTITION     -p, --partition
#     SCD_SLURM_ACCOUNT    -> SBATCH_ACCOUNT       -A, --account
#     SCD_SLURM_QOS        -> SBATCH_QOS           --qos
#     SCD_SLURM_CONSTRAINT -> SBATCH_CONSTRAINT    -C, --constraint
#     SCD_SLURM_RESERVATION-> SBATCH_RESERVATION   --reservation
#
# An empty config.env entry is left unset, so your cluster's own default applies; an SBATCH_* variable you have
# already exported is not overwritten. Per sbatch(1), "Environment variables will override any options set in a
# batch script, and command line options will override any environment variables" -- so options you pass after
# the script name win over both this file and the script's own directives.
#
# It also creates ./logs. The scripts write `--output=logs/<name>_%A_%a.log`, relative to the submit directory;
# Slurm opens that file when the job starts, BEFORE the first line of the script body runs, and does not create
# missing directories, so the directory has to exist at submit time -- a `mkdir -p logs` inside the script is a
# fallback for later submissions, not a substitute for this.
#
# Resource directives (--gres, --mem, --cpus-per-task, --time, --array) are left in the scripts: they describe
# what the job needs, not where it ran. Override any of them on the command line.
# =============================================================================================================
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + cluster settings come from config.env, nowhere else

[ $# -ge 1 ] || { echo "usage: bash runners/slurm_submit.sh <script> [sbatch options ...]" >&2; exit 2; }
script="$1"; shift
[ -f "$script" ] || { echo "FATAL[slurm_submit]: no such script: $script" >&2; exit 1; }
script="$(cd "$(dirname "$script")" && pwd)/$(basename "$script")"

command -v sbatch >/dev/null 2>&1 || {
  echo "FATAL[slurm_submit]: sbatch is not on \$PATH -- this is a SLURM submitter." >&2; exit 1; }

for _opt in PARTITION ACCOUNT QOS CONSTRAINT RESERVATION; do
  _src="SCD_SLURM_$_opt"
  _dst="SBATCH_$_opt"
  if [ -z "${!_dst:-}" ] && [ -n "${!_src:-}" ]; then
    export "$_dst=${!_src}"
    echo "[slurm_submit] $_dst=${!_src}"
  fi
done
unset _opt _src _dst

cd "$SCD_REPO"
mkdir -p logs
echo "[slurm_submit] sbatch ${*:+$* }$script   (submit dir: $PWD)"
exec sbatch "$@" "$script"
