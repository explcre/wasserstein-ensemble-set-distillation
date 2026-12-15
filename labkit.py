"""labkit -- ONE place for the things this project has repeatedly got wrong.

Every function here exists because a specific bug shipped, wasted GPU-days, or (worse) produced a NUMBER THAT
WAS WRONG BUT PLAUSIBLE and got written into the record. Each is paired with a test in
`experiments/tests/test_repo_hygiene.py` that FAILS if the bug class returns. That is the point: a rule in a
docstring is not a guard; a guard that cannot fail is not a guard; and a bug class that is not tested WILL come
back. It has, five times, for paths alone.

CONTENTS
  paths    resolve_ssd / require / resolve_config  -- the SSD is mounted at a DIFFERENT absolute path on every
           node. Five separate jobs have died 40 minutes in on this. Resolve at startup; die in seconds.
  guards   assert_changed / no_clobber             -- an ablation that silently no-ops still prints a verdict;
           a sweep that reuses an --out silently OVERWRITES the headline it is meant to be compared against.
  stats    effect_se / fmt_effect                  -- an effect without an error bar is not a result. We once
           reported "beta is 5.5x larger than lambda" when BOTH were inside the noise.
  slurm    gpu_counts                              -- count GPUs via `gres:gpu:N`, never `wc -l` on squeue rows.
           One job held 4 GPUs and we reported the node as "3".
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess

import numpy as np

# =================================================================================================
# PATHS.  The data root is a fast local disk that, on a multi-node cluster, is mounted at a DIFFERENT
# absolute path on every node (native on the node that owns it, sshfs elsewhere). ANY absolute data
# path baked into a module constant, a JSON config or a default argument is therefore WRONG on some
# node -- and it fails at first read, deep into the run, not at submit time.
#
# INSTANCES THIS HAS ALREADY COST US: the drug-ablation config; the temperature sweep's h5ad; the temperature
# sweep's JSON config; m5's PLATE_DIR module constant; slurm_state_solid's plate. Each was patched at the call
# site, so the next caller hit it again. THIS is the fix: resolve every path at startup, from one place.
#
# CONFIGURATION (see config.env.example): $SCD_DATA is the data root. $SCD_DATA_ALT is an optional
# colon-separated list of alternative mount points for the SAME data, for the multi-node case; on a
# single machine it is empty and the list below has one entry.
# =================================================================================================
SSD_ROOTS = tuple(
    r for r in (os.environ.get("SCD_DATA", "data"),
                *(x for x in os.environ.get("SCD_DATA_ALT", "").split(":") if x)) if r
)


def ssd_root() -> str:
    """The data mount root that actually exists on THIS node. Raises if none does."""
    for r in SSD_ROOTS:
        if os.path.isdir(r):
            return r
    raise SystemExit(f"FATAL: data root not reachable from {os.uname().nodename}; tried {SSD_ROOTS}")


def resolve_ssd(path):
    """Rewrite an SSD path for whichever mount root exists on this node.

    Returns `path` unchanged if it already resolves, or if it is not an SSD path at all. Non-str input (None,
    numbers) passes through untouched so this is safe to map over a whole config.
    """
    if not isinstance(path, str) or not path or os.path.exists(path):
        return path
    for src in SSD_ROOTS:
        if path.startswith(src):
            tail = path[len(src):]
            for dst in SSD_ROOTS:
                if os.path.exists(dst + tail):
                    return dst + tail
    return path


def require(path: str, what: str = "file") -> str:
    """Resolve `path` for this node and DIE LOUDLY if it is still unreadable.

    Fail in SECONDS with the offending filename, not 40 minutes into training with a bare FileNotFoundError.
    """
    p = resolve_ssd(path)
    if not os.path.exists(p):
        raise SystemExit(
            f"FATAL: {what} not readable from {os.uname().nodename}: {path!r}\n"
            f"       tried SSD roots {SSD_ROOTS}. This is the path-translation bug (labkit.resolve_ssd)."
        )
    return p


def resolve_config(cfg):
    """Recursively rewrite every SSD path inside a loaded config (dict/list/str) for this node.

    JSON configs carry their own node-a-absolute paths (`h5ad_path`, `cache_dir`, `teacher_name_or_path`,
    `save_dir`). Auto-detecting the SSD root for the *script* is not enough -- that gap killed job 247810.
    """
    if isinstance(cfg, dict):
        return {k: resolve_config(v) for k, v in cfg.items()}
    if isinstance(cfg, list):
        return [resolve_config(v) for v in cfg]
    return resolve_ssd(cfg)


# =================================================================================================
# GUARDS.  A guard that cannot fail is not a guard.
# =================================================================================================
def assert_changed(before, after, what: str, sample_key=None) -> None:
    """Prove an ablation ACTUALLY LANDED, at the level of the DATA, and raise if it did not.

    WHY THIS IS NOT AN `assert`. Twice this project wrote an ablation that was a silent NO-OP and then printed a
    confident verdict from it (editing an OUTPUT artefact instead of the input; deranging a map the model never
    read). Once, the "proof" that the ablation landed was a TAUTOLOGY -- it re-tested the very predicate the
    permutation had been selected by, so it could never fire. And `python -O` deletes `assert` outright.

    So: compare the actual bytes, and `raise`.
    """
    b, a = before, after
    if isinstance(b, dict) and isinstance(a, dict):
        if set(b) != set(a):
            return                                    # keys changed -> it certainly landed
        same = [k for k in b if _digest(b[k]) == _digest(a[k])]
        if len(same) == len(b):
            raise RuntimeError(
                f"ABLATION IS A NO-OP: {what} -- all {len(b)} entries are byte-identical before and after. "
                f"Any verdict read from this run would be fabricated."
            )
        return
    if _digest(b) == _digest(a):
        raise RuntimeError(f"ABLATION IS A NO-OP: {what} -- input is byte-identical after the ablation.")


def _digest(x) -> str:
    if isinstance(x, np.ndarray):
        return hashlib.md5(np.ascontiguousarray(x)).hexdigest()
    try:
        return hashlib.md5(np.ascontiguousarray(np.asarray(x))).hexdigest()
    except Exception:
        return hashlib.md5(repr(x).encode()).hexdigest()


def no_clobber(out_dir: str, marker: str = "summary.json", force: bool = False) -> str:
    """Refuse to overwrite an existing result unless explicitly forced.

    A null-teacher sweep once built its `--out` from (arch, steps, seed) ONLY -- omitting the ablation -- so it
    would have silently OVERWRITTEN the very headline artefacts it was the control for. Silent data loss is
    worse than a crash.
    """
    p = os.path.join(out_dir, marker)
    if os.path.exists(p) and not force:
        raise SystemExit(
            f"FATAL: {p} already exists. Refusing to overwrite a completed result.\n"
            f"       Point --out somewhere else, or pass force=True if you really mean to replace it."
        )
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


# =================================================================================================
# STATS.  An effect without an error bar is not a result.
# =================================================================================================
def effect_se(*arms) -> float:
    """SE of a +-1/2-weighted contrast over `arms` (each a 1-D array of per-seed scores). NaN if unestimable.

    We once reported "beta's main effect is 5.5x larger than lambda's" -- with no error bars. With them, lambda
    was t=0.66 (inside the noise) and beta t=2.02 (barely resolved), and the ratio was 3.1x, not 5.5x.
    """
    ses = []
    for a in arms:
        a = np.asarray(a, dtype=float)
        if a.size < 2:
            return float("nan")
        ses.append(a.std(ddof=1) / np.sqrt(a.size))
    return 0.5 * float(np.sqrt(sum(s ** 2 for s in ses)))


def fmt_effect(effect: float, se: float) -> str:
    """Render an effect with its SE, t, and an HONEST verdict. Never print an effect without this."""
    if not np.isfinite(se) or se <= 0:
        return f"{effect:+.4f} (SE unestimable -- NOT a result)"
    t = effect / se
    v = "RESOLVED" if abs(t) >= 2 else ("inside the noise" if abs(t) < 1 else "MARGINAL, not resolved")
    return f"{effect:+.4f} +-{se:.4f}  t={t:+.2f}  <- {v}"


# =================================================================================================
# SLURM.  Count GPUs, not squeue rows.
# =================================================================================================
def gpu_counts(user: str = "$USER") -> dict:
    """{node: n_gpus} for this user's RUNNING jobs, summing `gres:gpu:N`.

    `squeue | wc -l` counts JOBS. One `tcod` job held **4 GPUs**, so a node I reported as "3 of 5" was really
    "6 of 5" -- already over the cap, and the jobs I queued there were unschedulable.
    """
    try:
        out = subprocess.run(
            ["bash", "-lc", f"module load slurm 2>/dev/null; squeue -u {user} -t RUNNING -h -o '%b %N'"],
            capture_output=True, text=True, timeout=60).stdout
    except Exception:
        return {}
    n: dict = {}
    for line in out.strip().splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        gres, node = parts[0], parts[-1]
        g = 1
        bits = gres.split(":")
        if bits and bits[-1].isdigit():
            g = int(bits[-1])
        n[node] = n.get(node, 0) + g
    return n


def load_config(path: str) -> dict:
    """Load a JSON config and resolve every SSD path inside it for this node."""
    return resolve_config(json.load(open(require(path, "config"))))


def assert_teacher_is_fit(ckpt_path: str, metrics_csv: str, val_col: str = "val_loss"):
    """A teacher must be FIT, not merely PRESENT. Returns a dict describing how it was selected.

    Note: THIS FUNCTION REPLACES A WRONG ONE. My first version compared `best.ckpt`'s `global_step` against the
    configured `max_steps` and REFUSED anything below 90%. That is **wrong**, and it would have rejected a
    correctly early-stopped model: `global_step` in a best-val checkpoint records **where the best validation
    occurred**, NOT where training stopped. Our ST-HVG teacher reads global_step=12,000 against max_steps=200,000
    -- which looks like "6% trained" and is not. Training actually ran to **155,999** steps; val_loss bottomed at
    step ~8,000 (0.1685) and then rose MONOTONICALLY to 0.67. The checkpoint is right; the model simply OVERFITS.

    So the real questions are not "did it run long enough" but:
      (a) did training actually PROGRESS PAST the selected step (i.e. was the minimum real, not a truncation)?
      (b) is the val curve RISING after the minimum (overfitting -> more compute will NOT help; the lever is data
          or regularisation), or still FALLING at the end (genuinely truncated -> more compute WILL help)?
    Answering (b) is what tells you whether "train the teacher longer" is even a valid fix.
    """
    import csv as _csv
    import torch
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    best_step = int(ck.get("global_step", -1))

    rows = []
    with open(metrics_csv) as fh:
        for r in _csv.DictReader(fh):
            v = r.get(val_col, "")
            if v not in ("", None):
                try:
                    rows.append((int(float(r["step"])), float(v)))
                except (TypeError, ValueError):
                    continue
    if not rows:
        raise SystemExit(f"FATAL: no {val_col!r} rows in {metrics_csv!r} -- cannot certify the teacher is fit.")
    rows.sort()
    last_step = rows[-1][0]
    vmin_step, vmin = min(rows, key=lambda t: t[1])
    tail = [v for st, v in rows if st > vmin_step]
    overfits = bool(tail) and (sum(tail[-3:]) / len(tail[-3:])) > 1.2 * vmin

    if last_step <= best_step:
        raise SystemExit(
            f"FATAL: TRUNCATED teacher {ckpt_path!r}: training stopped at step {last_step:,}, which is the best "
            f"step ({best_step:,}). The minimum may be an artefact of the job dying. Train longer."
        )
    return {
        "best_step": best_step, "last_step": last_step, "val_min": vmin, "val_min_step": vmin_step,
        "val_last": rows[-1][1], "overfits": overfits,
        "verdict": ("OVERFITS after the minimum -> MORE COMPUTE WILL NOT HELP; the lever is data/regularisation"
                    if overfits else "still improving at the end -> more compute may help"),
    }


CELLEVAL_MAX = 15.0     # cell-eval REFUSES a file with any value >= this ("Invalid scale ... exceeds log1p threshold")


def clip_to_celleval_range(X, what: str, lo: float = 0.0, hi: float = CELLEVAL_MAX - 1e-3):
    """Clip predicted expression into the range cell-eval accepts, and SAY how much was clipped.

    WHY. cell-eval hard-rejects any file containing a value >= 15.0 (it reads that as raw counts mixed with
    log1p). Our student overshot on **3 values out of 25,996,000 (0.000012%)** -- and cell-eval refused the entire
    run for those three numbers. Clipping is therefore cosmetic HERE, but it must never be silent: if a future
    student overshoots on 5% of its values, that is a BROKEN STUDENT and clipping would hide it behind a
    plausible-looking score.

    So this always prints the clipped fraction, and it must be applied IDENTICALLY to every arm -- clipping one
    arm and not another would be a confound, not a fix.
    """
    import numpy as _np
    X = _np.asarray(X, dtype=_np.float32)
    n_hi = int((X > hi).sum()); n_lo = int((X < lo).sum())
    tot = X.size
    if n_hi or n_lo:
        frac = 100.0 * (n_hi + n_lo) / max(tot, 1)
        print(f"[clip] {what}: {n_hi + n_lo:,} of {tot:,} values ({frac:.6f}%) outside [{lo}, {hi}] -> clipped "
              f"(max was {float(X.max()):.2f}). cell-eval rejects any value >= {CELLEVAL_MAX}.", flush=True)
        if frac > 1.0:
            raise SystemExit(
                f"FATAL: {what} has {frac:.2f}% of values out of the valid expression range. That is not a tail, "
                f"it is a BROKEN STUDENT. Clipping would hide it behind a plausible score. Refusing."
            )
    return _np.clip(X, lo, hi)
