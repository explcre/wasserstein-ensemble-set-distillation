#!/usr/bin/env python3
"""AUTO-RECORDER daemon: score newly-converged runs and publish a results table to the repo.

DESIGN RULE (the same one the DSV-RL project's progress_logger uses): this daemon writes to exactly ONE
AUTO-ONLY file -- `B200_RESULTS_AUTO.md` -- and never touches `B200_RUN_LOG.md` (hand-maintained) or any
lab-owned file. So it can never conflict with a human or lab edit, and a merge is always trivial.

Each pass:
  1. find every run directory with `summary.json` (= trained-to-full and converged),
  2. score any whose `celleval/<arm>/agg_results.csv` is missing, with Arc's own cell-eval,
  3. recompute the paired table (Δ vs the CERTIFIED dps seeds from EXP-1) for every experiment,
  4. rewrite B200_RESULTS_AUTO.md, and commit + push ONLY that file -- and only if its content changed,
     so quiet passes produce no commits.

Paired-Δ rule: a config's Δ for seed s is `arm(s) − dps(s)` using EXP-1's certified dps for the SAME seed. A
seed enters a config's mean only if both sides exist, which is what makes the comparison paired rather than a
difference of arm means (this project's seed σ is larger than every effect being measured).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

REPO = os.environ.get("SCD_REPO", ".")
RUNS = os.environ.get("SCD_RUNS", "runs")
OUT_MD = os.path.join(REPO, "B200_RESULTS_AUTO.md")
CE = [os.environ.get("SCD_ENVS", "envs") + "/state_v0102/bin/python", "-m", "cell_eval"]
INTERVAL = int(os.environ.get("AUTO_RECORD_INTERVAL", "900"))   # seconds

# experiment dir -> (label, how to name a config from the run dir)
EXPERIMENTS = [
    ("beyondw_full",    "EXP-1  beyond-Wasserstein n=5 (certified)"),
    ("beyondw_hpsweep", "EXP-2  gamma sweep (sinkhorn tail stopped 12:37Z -- traded for CCC seeds)"),
    ("beyondw_mmdbw",   "EXP-3  MMD kernel-bandwidth calibration"),
    ("ccc_calib",       "EXP-4  CCC absolute-gamma calibration (n=1 unless escalated)"),
    ("ccc_autobal",     "EXP-5  CCC self-normalising leg balance (n=1 unless escalated)"),
    ("ccc_seeds",       "EXP-6  CCC seed escalation (pairs with EXP-4/5 seed 0)"),
]


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def arm_of(run_dir: str) -> str | None:
    """The arm a run trained, read from its own emitted adata dirs (never guessed from the name)."""
    ad = os.path.join(run_dir, "adata")
    if not os.path.isdir(ad):
        return None
    cands = [d for d in os.listdir(ad)
             if d.startswith("distilled") and os.path.isdir(os.path.join(ad, d))]
    return sorted(cands)[0] if cands else None


def score(run_dir: str, arm: str) -> float | None:
    """cell-eval a converged run if not already scored; return the headline pearson_delta."""
    out = os.path.join(run_dir, "celleval", arm)
    agg = os.path.join(out, "agg_results.csv")
    if not os.path.exists(agg):
        ap = os.path.join(run_dir, "adata", arm, "adata_pred.h5ad")
        ar = os.path.join(run_dir, "adata", arm, "adata_real.h5ad")
        if not (os.path.exists(ap) and os.path.exists(ar)):
            return None
        os.makedirs(out, exist_ok=True)
        r = sh(CE + ["run", "-ap", ap, "-ar", ar, "-o", out,
                     "--control-pert", "[('DMSO_TF', 0.0, 'uM')]", "--pert-col", "drugname_drugconc"])
        if not os.path.exists(agg):
            print(f"[auto] cell-eval FAILED for {run_dir}/{arm}: {r.stderr[-300:]}", flush=True)
            return None
    try:
        return float(pd.read_csv(agg, index_col=0).loc["mean", "pearson_delta"])
    except Exception:
        return None


def seed_of(name: str) -> int | None:
    if "seed" not in name:
        return None
    try:
        return int(name.rsplit("seed", 1)[1])
    except ValueError:
        return None


def config_of(name: str) -> str:
    """Config label = the run name with its trailing seed stripped."""
    return name.rsplit("_seed", 1)[0] if "_seed" in name else name


def collect():
    """{exp: {config: {seed: value}}} over CONVERGED runs only, scoring as needed."""
    data: dict[str, dict[str, dict[int, float]]] = {}
    for exp, _label in EXPERIMENTS:
        root = os.path.join(RUNS, exp)
        if not os.path.isdir(root):
            continue
        for name in sorted(os.listdir(root)):
            run = os.path.join(root, name)
            if not os.path.isdir(run) or not os.path.exists(os.path.join(run, "summary.json")):
                continue                                   # not converged -> never reported
            arm = arm_of(run)
            s = seed_of(name)
            if arm is None or s is None:
                continue
            v = score(run, arm)
            if v is None:
                continue
            data.setdefault(exp, {}).setdefault(config_of(name), {})[s] = v
    return data


def render(data) -> str:
    dps = data.get("beyondw_full", {}).get("distilled_plus_wkdf", {})
    L = ["# B200_RESULTS_AUTO.md — auto-recorded results (do not hand-edit)", "",
         "Written by `b200/auto_record.py`, a daemon on the 8xB200 box. **This file is AUTO-ONLY**: the daemon",
         "touches nothing else, so it cannot conflict with hand edits to [B200_RUN_LOG.md](B200_RUN_LOG.md) or",
         "with the lab's branch. Narrative, mechanism and verdicts live in B200_RUN_LOG.md; this is the raw table.",
         "", f"Refreshed every {INTERVAL//60} min. Only **converged** runs (those with `summary.json`) appear —",
         "a run still training is absent rather than shown provisionally.", ""]
    if dps:
        L += ["## Paired baseline — EXP-1 certified `distilled_plus_wkdf` (dps)", "",
              "| seed | " + " | ".join(str(s) for s in sorted(dps)) + " |",
              "|---" * (len(dps) + 1) + "|",
              "| cell-eval `pearson_delta` | " + " | ".join(f"{dps[s]:.4f}" for s in sorted(dps)) + " |",
              "", f"mean **{np.mean(list(dps.values())):.4f}**  (n={len(dps)})", ""]
    L += ["All Δ below are **paired**: `arm(seed) − dps(seed)`, same seed both sides.", ""]
    for exp, label in EXPERIMENTS:
        if exp not in data:
            continue
        L += [f"## {label}", "",
              "| config | n | per-seed `pearson_delta` | mean Δ vs dps | se | \\|Δ\\|/se | read |",
              "|---|---|---|---|---|---|---|"]
        for cfg in sorted(data[exp]):
            byseed = data[exp][cfg]
            vals = " ".join(f"s{s}={byseed[s]:.4f}" for s in sorted(byseed))
            d = np.array([byseed[s] - dps[s] for s in sorted(byseed) if s in dps])
            if len(d) == 0:
                L.append(f"| `{cfg}` | {len(byseed)} | {vals} | — | — | — | no paired dps seed |")
                continue
            if len(d) == 1:
                L.append(f"| `{cfg}` | 1 | {vals} | {d.mean():+.4f} | — | — | n=1, not separable from seed noise |")
                continue
            if exp == "beyondw_full" and cfg == "distilled_plus_wkdf":
                # The paired BASELINE itself: comparing it to itself is identically 0 and se is 0, which would
                # render as a spurious "WIN". Label it for what it is instead.
                L.append(f"| `{cfg}` | {len(byseed)} | {vals} | — | — | — | **the paired baseline** |")
                continue
            se = d.std(ddof=1) / np.sqrt(len(d))
            t = abs(d.mean()) / se if se > 0 else float("nan")
            read = "tie" if t <= 2 else ("LOSS" if d.mean() < 0 else "**WIN**")
            L.append(f"| `{cfg}` | {len(d)} | {vals} | {d.mean():+.4f} | {se:.4f} | {t:.2f} | {read} |")
        L.append("")
    L += ["---", "",
          "**Reading rule.** A win needs **>0.05** (EXPERIMENTS.md §15185: se_diff ~0.026 at n=5), so a positive",
          "mean Δ inside ~2se is a TIE, not a beat. `n=1` rows are diagnostics only — dps alone spans 0.6699–0.6881",
          "in best-val across seeds, wider than most effects here.", ""]
    return "\n".join(L)


def publish(md: str) -> bool:
    if os.path.exists(OUT_MD) and open(OUT_MD).read() == md:
        return False                                        # nothing changed -> no commit
    open(OUT_MD, "w").write(md)
    sh(["git", "add", "B200_RESULTS_AUTO.md"], cwd=REPO)     # ONLY this file, ever
    st = sh(["git", "diff", "--cached", "--name-only"], cwd=REPO).stdout.split()
    if st != ["B200_RESULTS_AUTO.md"]:
        print(f"[auto] refusing to commit: staged set is {st}", flush=True)
        sh(["git", "reset"], cwd=REPO)
        return False
    sh(["git", "commit", "-q", "-m",
        "[auto] B200 results table refresh (auto_record.py; AUTO-ONLY file)"], cwd=REPO)
    sh(["git", "pull", "-q", "--rebase", "origin", "b200-agent"], cwd=REPO)
    p = sh(["git", "push", "-q", "origin", "b200-agent"], cwd=REPO)
    print(f"[auto] published{' (push failed: ' + p.stderr[-200:] + ')' if p.returncode else ''}", flush=True)
    return True


def main():
    once = "--once" in sys.argv
    while True:
        try:
            data = collect()
            n = sum(len(v) for e in data.values() for v in e.values())
            changed = publish(render(data))
            print(f"[auto] {time.strftime('%H:%M:%SZ', time.gmtime())} "
                  f"{n} converged run(s) scored; {'PUBLISHED' if changed else 'no change'}", flush=True)
        except Exception as e:                               # a daemon must never die on one bad pass
            print(f"[auto] pass failed: {type(e).__name__}: {e}", flush=True)
        if once:
            return
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
