#!/usr/bin/env python
"""THE CONTROL THAT SEPARATES THE TWO WEIGHT-AVERAGING CLAIMS: within-run SWA vs across-run soup.

WHY THIS IS THE MISSING ARM. We report that averaging the WEIGHTS of six independently-initialised CIFAR
students gives 1.05 top-1 -- chance. Read carelessly that says "weight averaging does not work", which is false
and which `izmailov2018swa` and `wortsman2022soups` would rightly object to: souping REQUIRES members to share a
basin, and independently-initialised runs do not. The honest claim is narrower and more useful:

    weight averaging is bounded by the basin its members share; prediction pooling is not.

That claim needs BOTH halves measured on the same bed. So this evaluates, from the same six runs and with no
extra training:
  (a) each single student                                   -- the reference
  (b) WITHIN-RUN SWA: average the weights of {epoch_100, epoch_200, final} of ONE run, per run
  (c) ACROSS-RUN soup: average the final weights of all six runs                (already measured: 1.05)
  (d) prediction pool over the six                                             (already measured: 78.48)
If (b) is a working model and (c) is at chance, the basin explanation is demonstrated rather than asserted, and
it also explains why the LM side of this project sees a working soup -- LM students share a pretrained
initialisation and never leave the basin.

The three within-run points are the checkpoints mdistiller/WKD already writes at SAVE_CHECKPOINT_FREQ, so this
costs six forward passes over the test set and nothing else. It is not textbook SWA (no cyclic LR, no BN
re-estimation) and the docstring says so; it is the cheapest faithful test of the basin hypothesis on artifacts
that already exist.
"""
from __future__ import annotations

import glob
import itertools
import json
import os
import re
import sys

import numpy as np
import torch

REPO = os.environ.get("SCD_REPO", ".")
sys.path.insert(0, os.path.join(REPO, "repos", "mdistiller"))
_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{**k, "weights_only": False})

from mdistiller.dataset import get_dataset          # noqa: E402
from mdistiller.engine.cfg import CFG as cfg        # noqa: E402
from mdistiller.models import cifar_model_dict      # noqa: E402

ROOT = os.environ.get("IMGKD_ROOT", os.environ.get("SCD_RUNS", "runs") + "/imgkd_official")
RUNS = sorted({os.path.dirname(p) for p in glob.glob(f"{ROOT}/**/student_latest", recursive=True)})
assert RUNS, f"no runs under {ROOT}"

cfg.DATASET.TYPE = "cifar100"; cfg.DATASET.NUM_WORKERS = 4; cfg.SOLVER.BATCH_SIZE = 256
_, val_loader, _, _ = get_dataset(cfg)
dev = "cuda"


def _sd(path):
    st = torch.load(path, map_location="cpu")
    st = st["model"] if "model" in st else st
    return {k.replace("module.", "").replace("student.", ""): v for k, v in st.items()}


def _acc(state):
    net = cifar_model_dict["resnet8x4"][0](num_classes=100).to(dev).eval()
    net.load_state_dict(state)
    n = c = 0
    with torch.no_grad():
        for x, y, *_ in val_loader:
            c += (net(x.to(dev))[0].argmax(1).cpu() == y).sum().item(); n += len(y)
    return 100.0 * c / n


def _mean_states(states):
    # Only float tensors are averaged. Integer buffers (BN's num_batches_tracked) are taken from the first
    # member: averaging them is meaningless and torch refuses to write a float into a long tensor.
    out = {}
    for k in states[0]:
        v = states[0][k]
        out[k] = torch.stack([s[k].float() for s in states]).mean(0).to(v.dtype) if v.is_floating_point() else v
    return out


rows = []
finals = []
for r in RUNS:
    seed = (re.search(r"seed(\d+)", r) or re.search(r"()", r)).group(1)
    pts = [p for p in (f"{r}/student_100", f"{r}/student_200", f"{r}/student_latest") if os.path.exists(p)]
    states = [_sd(p) for p in pts]
    finals.append(states[-1])
    a_single = _acc(states[-1])
    a_swa = _acc(_mean_states(states)) if len(states) > 1 else float("nan")
    rows.append({"seed": seed, "single": a_single, "within_run_swa": a_swa, "n_ckpt": len(states)})
    print(f"  seed {seed}: single {a_single:.2f} | within-run SWA over {len(states)} ckpts {a_swa:.2f}")

soup = _acc(_mean_states(finals))
s = np.array([r["single"] for r in rows]); w = np.array([r["within_run_swa"] for r in rows])
print(f"\n  single              {s.mean():.2f} +- {s.std(ddof=1):.2f}  (n={len(s)})")
print(f"  within-run SWA      {w.mean():.2f} +- {w.std(ddof=1):.2f}   ({w.mean()-s.mean():+.2f} vs single)")
print(f"  across-run soup     {soup:.2f}   (chance = 1.00)")
# Written where verify_D_supplement.py reads it: $SCD_PAPER if set, else the release root.
out = f"{os.environ.get('SCD_PAPER') or REPO}/figures/data/imgkd_swa.json"
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump({"root": ROOT, "checkpoint": "final epoch; SWA over student_100/200/latest",
           "per_run": rows, "across_run_soup": soup}, open(out, "w"), indent=2)
print("wrote", out)
print("IMGKD_SWA_DONE")
