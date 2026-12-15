#!/bin/bash
# Sourced by every runner.  Loads `config.env`, exports it, and fails LOUDLY at second zero rather than
# forty minutes into a run -- which is the failure mode this file exists to prevent (an unset $SCD_DATA
# expands to the empty string, so `$SCD_DATA/arc_data/...` silently becomes an absolute path at /).
#
#     source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"
#
# Already-exported variables win, so a single run can be redirected without editing config.env:
#     SCD_RUNS=/tmp/scratch bash runners/kcurve.sh

_env_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_env_root="$(dirname "$_env_here")"
_env_file="${SCD_CONFIG:-$_env_root/config.env}"

if [ ! -f "$_env_file" ]; then
  echo "FATAL[_env]: $_env_file not found. Copy config.env.example to config.env and edit it." >&2
  return 1 2>/dev/null || exit 1
fi

# `set -a` exports everything the file defines; pre-set variables are restored afterwards so an explicit
# override on the command line is not clobbered by the file.
_env_preset="$(export -p | grep -E '^declare -x (SCD_|WANDB_)' || true)"
set -a
# shellcheck disable=SC1090
. "$_env_file"
set +a
eval "$_env_preset"

: "${SCD_REPO:=$_env_root}"
export SCD_REPO
: "${SCD_PYTHON:=python3}"
export SCD_PYTHON

for _v in SCD_DATA SCD_RUNS SCD_WORK; do
  if [ -z "${!_v:-}" ]; then
    echo "FATAL[_env]: $_v is empty in $_env_file." >&2
    return 1 2>/dev/null || exit 1
  fi
done
if [ ! -d "$SCD_DATA" ]; then
  echo "FATAL[_env]: SCD_DATA=$SCD_DATA does not exist (see docs/DATA.md)." >&2
  return 1 2>/dev/null || exit 1
fi
mkdir -p "$SCD_RUNS" "$SCD_WORK"
unset _env_here _env_root _env_file _env_preset _v
