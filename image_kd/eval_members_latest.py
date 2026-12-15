"""ASK-13 reference (a): single-member CIFAR-100 test top-1 on student_latest (final-epoch).

Evals each WKD-F member's student_latest checkpoint (NOT student_best; ASK-6a) and reports
per-seed top-1 + mean/std, plus the K=5/11/15 prediction-ensemble (pool) top-1 on latest.
These are the honest references the distilled-single retention is measured against.
"""
import os, sys, json
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets

WKD = os.environ.get("SCD_REPO", ".") + "/repos/WKD"
sys.path.insert(0, WKD)
from mdistiller.models import cifar_model_dict
from mdistiller.dataset.cifar100 import get_cifar100_test_transform

DATA_ROOT = os.path.join(WKD, "data")
CKPT_ROOT = os.environ.get("SCD_REPO", ".") + "/cifar100_baselines"
DIR_TMPL = "wkd_f,res32x4,res8x4LOG.WANDB:True,EXPERIMENT.SEED:{s}"
SEEDS = list(range(15))
device = "cuda" if torch.cuda.is_available() else "cpu"


def build():
    return cifar_model_dict["resnet8x4"][0](num_classes=100)


def load_latest(seed):
    p = os.path.join(CKPT_ROOT, DIR_TMPL.format(s=seed), "student_latest")
    return torch.load(p, map_location="cpu", weights_only=False)["model"]


def test_loader():
    ts = datasets.CIFAR100(root=DATA_ROOT, train=False, download=False,
                           transform=get_cifar100_test_transform())
    return torch.utils.data.DataLoader(ts, batch_size=250, shuffle=False, num_workers=2)


@torch.no_grad()
def member_softmax(seed, loader, tgt_holder):
    m = build(); m.load_state_dict(load_latest(seed)); m.eval().to(device)
    probs, tgts = [], []
    for img, t in loader:
        out = m(img.float().to(device))
        logits = out[0] if isinstance(out, (tuple, list)) else out
        probs.append(F.softmax(logits.float(), 1).cpu()); tgts.append(t)
    P = torch.cat(probs); T = torch.cat(tgts)
    if tgt_holder[0] is None:
        tgt_holder[0] = T
    return P


def top1(P, T):
    return (P.argmax(1) == T).float().mean().item() * 100.0


def main():
    loader = test_loader()
    tgt = [None]
    per_seed_prob, single_acc = {}, {}
    for s in SEEDS:
        P = member_softmax(s, loader, tgt)
        per_seed_prob[s] = P
        single_acc[s] = top1(P, tgt[0])
        print(f"seed {s:2d} latest top-1 = {single_acc[s]:.3f}")
    T = tgt[0]
    vals = np.array([single_acc[s] for s in SEEDS])
    out = {"per_seed_latest_top1": single_acc,
           "member_mean_latest_top1": float(vals.mean()),
           "member_std_latest_top1": float(vals.std(ddof=1))}
    print(f"\nmember mean latest top-1 = {vals.mean():.3f} +/- {vals.std(ddof=1):.3f} (n={len(SEEDS)})")
    for K in (5, 11, 15):
        pool = torch.stack([per_seed_prob[s] for s in SEEDS[:K]]).mean(0)
        acc = top1(pool, T)
        mmean = float(np.array([single_acc[s] for s in SEEDS[:K]]).mean())
        out[f"pool_latest_top1_K{K}"] = acc
        out[f"member_mean_latest_top1_K{K}"] = mmean
        print(f"K={K:2d}: pool(pred-ens) latest top-1 = {acc:.3f} | member-mean = {mmean:.3f} | pool gain = {acc-mmean:+.3f}")
    dst = os.environ.get("SCD_WORK", "work") + "/imgkd_nfs/ask13_runs/reference_latest.json"
    with open(dst, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
