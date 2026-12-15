#!/usr/bin/env python
"""The CIFAR-100 pool-size curve, over EVERY subset of the six students.

WHY THIS EXISTS. The cell side has an on-path K-curve that saturates at K~8 (B200_RUN_LOG.md §6p). A curve of the
same shape on a task that shares nothing with it -- different data, architecture, metric and loss -- is a much
harder thing to explain away as a metric artefact than two isolated point comparisons are. This computes it.

WHY IT IS ALMOST FREE. The expensive object is each student's softmax over the 10k test images, and there are only
six of them. Compute those ONCE, then every pool of size K is a mean over a subset of six cached (10000, 100)
arrays. That makes it cheap enough to average over ALL C(6,K) subsets rather than sampling a few, so each point
carries the full spread over compositions instead of one arbitrary draw -- at K=3 that is 20 distinct pools.

WHAT IT DOES NOT DO. It does not retrain anything, and it does not touch the weight-space soup (that arm is in
`paper/figures/eval_imgkd_ensemble.py`). Checkpoints are the FINAL epoch, never `student_best`: this harness
evaluates on the CIFAR-100 test set, so best-epoch selection would be selection on the test set.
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
sys.path.insert(0, REPO)

_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{**k, "weights_only": False})   # torch 2.6 flipped the default

from mdistiller.dataset import get_dataset          # noqa: E402
from mdistiller.engine.cfg import CFG as cfg        # noqa: E402
from mdistiller.models import cifar_model_dict      # noqa: E402

CKPTS = sorted(glob.glob(os.environ.get("IMGKD_GLOB",os.environ.get("SCD_RUNS", "runs") + "/imgkd/**/student_latest"), recursive=True))
assert CKPTS, "no student_latest checkpoints found"

cfg.DATASET.TYPE = "cifar100"
cfg.DATASET.NUM_WORKERS = 4
cfg.SOLVER.BATCH_SIZE = 256
_, val_loader, _, _ = get_dataset(cfg)   # (train_loader, val_loader, num_data, num_classes)

dev = "cuda"
probs, labels, singles = [], None, []
for cp in CKPTS:
    seed = (re.search(r"seed(\d+)", cp) or re.search(r"()", cp)).group(1)
    net = cifar_model_dict[os.environ.get("IMGKD_ARCH","resnet8x4")][0](num_classes=100).to(dev).eval()
    st = torch.load(cp, map_location="cpu")["model"]
    net.load_state_dict({k.replace("module.", "").replace("student.", ""): v for k, v in st.items()})
    P, Y = [], []
    with torch.no_grad():
        for x, y, *_ in val_loader:
            P.append(torch.softmax(net(x.to(dev))[0], dim=1).cpu().numpy())
            Y.append(y.numpy())
    P = np.concatenate(P); Y = np.concatenate(Y)
    labels = Y if labels is None else labels
    probs.append(P)
    acc = 100.0 * (P.argmax(1) == Y).mean()
    singles.append(acc)
    print(f"  seed {seed}: top-1 {acc:.2f}")

N = len(probs)
rows = []
for K in range(1, N + 1):
    accs = [100.0 * (np.mean([probs[i] for i in S], axis=0).argmax(1) == labels).mean()
            for S in itertools.combinations(range(N), K)]
    rows.append({"K": K, "n_pools": len(accs), "mean": float(np.mean(accs)),
                 "sd": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
                 "min": float(np.min(accs)), "max": float(np.max(accs))})
    print(f"K={K:2d}  pools={len(accs):3d}  top-1 {np.mean(accs):6.2f} "
          f"(sd {rows[-1]['sd']:.2f}, range {np.min(accs):.2f}-{np.max(accs):.2f})")

# Written where verify_D_supplement.py reads it: $SCD_PAPER if set, else the release root.
out = (os.environ.get("SCD_PAPER") or REPO) + "/figures/data/imgkd_kcurve.json"
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump({"checkpoint": "student_latest (final epoch)", "singles": singles, "curve": rows}, open(out, "w"), indent=2)
print("wrote", out)
print("IMGKD_KCURVE_DONE")
