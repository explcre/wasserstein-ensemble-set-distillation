#!/usr/bin/env python
"""Calibration of the pool, the members and the soup -- the axis the ensembling literature reports and we did not.

WHY. `lakshminarayanan2017` introduced deep ensembles as a CALIBRATION and uncertainty method first and an
accuracy method second, and every paper in that line reports NLL and ECE alongside accuracy. An ensembling paper
that omits them is reporting selectively -- especially since averaging
probabilities is expected to improve calibration for reasons independent of accuracy. Cheap here: the per-model
softmax over the 10k test images is the only expensive object and there are six of them.

Reports, for each of {each member, the K-pool, the across-run soup}: top-1, NLL, Brier, and ECE with 15 equal-
width confidence bins (the convention in that literature). ECE is estimator-dependent, so the bin count is stated
rather than left implicit.
"""
import glob, json, os, re, sys
import numpy as np, torch
REPO = os.environ.get("SCD_REPO", "."); sys.path.insert(0, f"{REPO}/repos/mdistiller")
_l = torch.load; torch.load = lambda *a, **k: _l(*a, **{**k, "weights_only": False})
from mdistiller.dataset import get_dataset
from mdistiller.engine.cfg import CFG as cfg
from mdistiller.models import cifar_model_dict
cfg.DATASET.TYPE = "cifar100"; cfg.DATASET.NUM_WORKERS = 4; cfg.SOLVER.BATCH_SIZE = 256
_, val, _, _ = get_dataset(cfg); dev = "cuda"
ROOT = os.environ.get("IMGKD_ROOT", os.environ.get("SCD_RUNS", "runs") + "/imgkd_official")

def sd(p):
    s = torch.load(p, map_location="cpu"); s = s.get("model", s)
    return {k.replace("module.", "").replace("student.", ""): v for k, v in s.items()}

def probs_of(state):
    net = cifar_model_dict[os.environ.get("IMGKD_ARCH","resnet8x4")][0](num_classes=100).to(dev).eval(); net.load_state_dict(state)
    P, Y = [], []
    with torch.no_grad():
        for x, y, *_ in val:
            P.append(torch.softmax(net(x.to(dev))[0], 1).cpu().numpy()); Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(Y)

def metrics(P, Y, bins=15):
    p_true = P[np.arange(len(Y)), Y]
    conf, pred = P.max(1), P.argmax(1)
    correct = (pred == Y).astype(float)
    ece = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum(): ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    oh = np.zeros_like(P); oh[np.arange(len(Y)), Y] = 1.0
    return dict(top1=100*correct.mean(), nll=float(-np.log(np.clip(p_true,1e-12,1)).mean()),
                brier=float(((P-oh)**2).sum(1).mean()), ece=float(ece))

def mean_states(ss):
    o = {}
    for k in ss[0]:
        v = ss[0][k]
        o[k] = torch.stack([s[k].float() for s in ss]).mean(0).to(v.dtype) if v.is_floating_point() else v
    return o

runs = sorted({os.path.dirname(p) for p in glob.glob(f"{ROOT}/**/student_latest", recursive=True)})
states = [sd(f"{r}/student_latest") for r in runs]
Ps, Y = [], None
for st in states:
    P, Y = probs_of(st); Ps.append(P)
rows = {}
sing = [metrics(P, Y) for P in Ps]
rows["single (mean over members)"] = {k: float(np.mean([s[k] for s in sing])) for k in sing[0]}
rows["single (sd over members)"]   = {k: float(np.std([s[k] for s in sing], ddof=1)) for k in sing[0]}
rows[f"prediction pool K={len(Ps)}"] = metrics(np.mean(Ps, 0), Y)
rows["across-run weight soup"]      = metrics(*probs_of(mean_states(states)))
print(f"{'arm':<28}{'top-1':>8}{'NLL':>8}{'Brier':>8}{'ECE':>8}")
for k, v in rows.items():
    print(f"{k:<28}{v['top1']:>8.2f}{v['nll']:>8.4f}{v['brier']:>8.4f}{v['ece']:>8.4f}")
# Written where verify_D_supplement.py reads it: $SCD_PAPER if set, else the release root.
out = f"{os.environ.get('SCD_PAPER') or REPO}/figures/data/imgkd_calibration.json"
json.dump({"root": ROOT, "ece_bins": 15, "rows": rows}, open(out, "w"), indent=2)
print("wrote", out); print("IMGKD_CALIB_DONE")
