#!/usr/bin/env python
"""Cross-domain control: single student vs prediction-space pool vs weight soup.

    $SCD_PYTHON eval_imgkd_ensemble.py
    $SCD_PYTHON eval_imgkd_ensemble.py --allow-partial

Loads every `student_best` checkpoint written by the CIFAR-100 WKD-F runs
(RN32x4 -> RN8x4, `b200/run_imgkd_ens.sh`), evaluates three arms on the
CIFAR-100 test set, and writes `data/imgkd_ensemble.csv`, which
`make_fig_crossdomain.py` turns into the figure.

  (a) single student      -- each of the K students on its own
  (b) prediction pool     -- the mean SOFTMAX of the K students
  (c) weight soup         -- one student whose weights are the elementwise mean
                             of the K state_dicts

The claim under test is the cell-side mechanism: the diversity that pays lives
BETWEEN basins, so it survives averaging in prediction space and is destroyed
by averaging in weight space.  A soup over independently *initialised* runs is
expected to be near chance -- that is the point of the control, and
`wortsman2022soups` requires a shared pre-trained initialisation for souping to
work at all.  It is reported as a negative control, not as a strawman.

Notes on the plumbing, all verified against the repo:
  * mdistiller is not pip-installed; `repos/mdistiller` goes on sys.path.
  * `student_best` is `{"model": <student state_dict>}` with PLAIN keys (it is
    saved from `self.distiller.module.student.state_dict()`), so no prefix
    stripping is needed -- but we strip `module.`/`student.` defensively.
  * `resnet8x4(num_classes=100)` -- the factory defaults to 10 classes.
  * `ResNet.forward` returns `(logits, feats)`, so logits are `model(x)[0]`.
  * torch 2.7 defaults `weights_only=True`; we pass it explicitly.
  * The launcher appends the CLI overrides to the run directory name, so the
    output dirs are mangled.  We GLOB for `student_best` rather than
    hard-coding, and read the seed out of the path.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("SCD_REPO", ".")
MDIST = os.path.join(REPO, "repos", "mdistiller")
RUNS_GLOB = os.environ.get("SCD_RUNS", "runs") + "/imgkd/**/student_best"
TEACHER_CKPT = os.path.join(
    MDIST, "download_ckpts/cifar_teachers/resnet32x4_vanilla/ckpt_epoch_240.pth")
N_EXPECTED = 6
EPOCHS_EXPECTED = 240

for _p in (MDIST, REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def find_students(pattern=RUNS_GLOB):
    """(seed, checkpoint_path, epochs_done) for every student_best on disk."""
    out = []
    for ck in sorted(glob.glob(pattern, recursive=True)):
        m = re.search(r"wkdf_seed(\d+)", ck)
        seed = int(m.group(1)) if m else -1
        wl = os.path.join(os.path.dirname(ck), "worklog.txt")
        ep = -1
        if os.path.exists(wl):
            eps = re.findall(r"^epoch:\s*(\d+)", open(wl).read(), re.M)
            if eps:
                ep = int(eps[-1])
        out.append((seed, ck, ep))
    out.sort(key=lambda t: t[0])
    return out


def load_sd(path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    sd = obj["model"] if isinstance(obj, dict) and "model" in obj else obj
    clean = {}
    for k, v in sd.items():
        for pre in ("module.", "student."):
            if k.startswith(pre):
                k = k[len(pre):]
        clean[k] = v
    return clean


def build(arch, sd=None):
    from mdistiller.models import cifar_model_dict
    net = cifar_model_dict[arch][0](num_classes=100)
    if sd is not None:
        missing, unexpected = net.load_state_dict(sd, strict=True), None
    return net


def test_loader(bs=256, workers=4):
    from torchvision import datasets, transforms
    from torch.utils.data import DataLoader
    from mdistiller.dataset.cifar100 import get_data_folder, get_cifar100_test_transform
    ds = datasets.CIFAR100(root=get_data_folder(), download=False, train=False,
                           transform=get_cifar100_test_transform())
    return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers,
                      pin_memory=True)


@torch.no_grad()
def probs_and_targets(net, loader, device):
    """Softmax probabilities over the whole test set, plus the labels."""
    net = net.to(device).eval()
    P, Y = [], []
    for x, y in loader:
        logits = net(x.to(device, non_blocking=True))
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        P.append(F.softmax(logits.float(), dim=1).cpu())
        Y.append(y)
    net.cpu()
    return torch.cat(P), torch.cat(Y)


def topk(P, Y, ks=(1, 5)):
    order = P.argsort(dim=1, descending=True)
    hit = order.eq(Y.view(-1, 1))
    return [100.0 * hit[:, :k].any(dim=1).float().mean().item() for k in ks]


def soup(sds):
    """Elementwise mean of K state_dicts.  Integer buffers cannot be averaged
    meaningfully, so `num_batches_tracked` is carried over from the first."""
    out = {}
    for k in sds[0]:
        v0 = sds[0][k]
        if not torch.is_floating_point(v0):
            out[k] = v0.clone()
        else:
            out[k] = torch.stack([sd[k].float() for sd in sds]).mean(0).to(v0.dtype)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default=RUNS_GLOB)
    ap.add_argument("--out", default=os.path.join(HERE, "data", "imgkd_ensemble.csv"))
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--allow-partial", action="store_true",
                    help="score whatever is on disk even if the runs are still "
                         "training; the CSV records the epoch each checkpoint "
                         "came from, and the figure refuses to plot partials.")
    ap.add_argument("--no-teacher", action="store_true")
    args = ap.parse_args()

    found = find_students(args.glob)
    if not found:
        raise SystemExit(f"no student_best under {args.glob} -- runs not finished")
    done = [f for f in found if f[2] >= EPOCHS_EXPECTED - 1]
    print(f"found {len(found)} checkpoints; {len(done)} at epoch "
          f">= {EPOCHS_EXPECTED - 1}")
    for seed, ck, ep in found:
        print(f"  seed {seed}  epoch {ep:>4}  {ck}")
    complete = len(found) >= N_EXPECTED and len(done) == len(found)
    if not complete and not args.allow_partial:
        raise SystemExit(
            f"runs incomplete ({len(done)}/{len(found)} at epoch "
            f"{EPOCHS_EXPECTED}, {N_EXPECTED} expected). Re-run when they "
            f"finish, or pass --allow-partial for a dry run.")

    dev = torch.device(args.device)
    loader = test_loader(args.batch_size)

    rows = []
    Ps, sds = [], []
    for seed, ck, ep in found:
        sd = load_sd(ck)
        P, Y = probs_and_targets(build("resnet8x4", sd), loader, dev)
        t1, t5 = topk(P, Y)
        print(f"  single seed {seed} (epoch {ep}):  top1 {t1:.2f}  top5 {t5:.2f}")
        rows.append(dict(arm="single", k=1, seed=seed, epoch=ep, n_models=1,
                         top1=t1, top5=t5, checkpoint=ck))
        Ps.append(P)
        sds.append(sd)

    K = len(Ps)
    Ppool = torch.stack(Ps).mean(0)
    t1, t5 = topk(Ppool, Y)
    print(f"  prediction pool  K={K}:  top1 {t1:.2f}  top5 {t5:.2f}")
    rows.append(dict(arm="prediction_pool", k=K, seed=-1, epoch=-1, n_models=K,
                     top1=t1, top5=t5, checkpoint="mean softmax"))

    Psoup, _ = probs_and_targets(build("resnet8x4", soup(sds)), loader, dev)
    t1, t5 = topk(Psoup, Y)
    print(f"  weight soup      K={K}:  top1 {t1:.2f}  top5 {t5:.2f}")
    rows.append(dict(arm="weight_soup", k=K, seed=-1, epoch=-1, n_models=K,
                     top1=t1, top5=t5, checkpoint="mean of state_dicts"))

    if not args.no_teacher and os.path.exists(TEACHER_CKPT):
        tsd = load_sd(TEACHER_CKPT)
        Pt, _ = probs_and_targets(build("resnet32x4", tsd), loader, dev)
        t1, t5 = topk(Pt, Y)
        print(f"  teacher RN32x4:  top1 {t1:.2f}  top5 {t5:.2f}")
        rows.append(dict(arm="teacher", k=0, seed=-1, epoch=-1, n_models=1,
                         top1=t1, top5=t5, checkpoint=TEACHER_CKPT))

    import pandas as pd
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df = pd.DataFrame(rows)
    df["complete"] = bool(complete)
    df["n_test"] = len(Y)
    df.to_csv(args.out, index=False)
    print(f"wrote {args.out}  ({len(df)} rows, complete={complete})")

    sg = df[df.arm == "single"].top1
    print(f"\n  single      {sg.mean():.2f} +- {sg.std(ddof=1):.2f}  (n={len(sg)})")
    print(f"  pred pool   {float(df[df.arm == 'prediction_pool'].top1.iloc[0]):.2f}")
    print(f"  weight soup {float(df[df.arm == 'weight_soup'].top1.iloc[0]):.2f}")


if __name__ == "__main__":
    main()
