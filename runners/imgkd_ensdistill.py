#!/usr/bin/env python
"""DISTIL THE ENSEMBLE BACK INTO ONE STUDENT -- the experiment that answers "your method costs Kx inference".

WHY THIS IS THE CLOSING EXPERIMENT. Prediction pooling gains +2.42 top-1 on CIFAR-100 and +0.0246 pearson_delta
on cells, but it costs K forward passes at inference. The standard reply in this literature is Hinton's own
"distilling an ensemble": train a fresh single student whose teacher is the POOLED prediction of the K members
and see how much of the gain survives. All three outcomes are worth publishing:
  * most of it survives  -> the paper has a deployable method, not only an analysis;
  * part survives        -> we can quantify how much of the seed-variance channel compresses into one function;
  * none survives        -> a sharp statement in its own right -- the gain lives in the MIXTURE, and the 26%
                            channel is not compressible into a single function.

HOW, WITHOUT REWRITING ANYONE'S TRAINER. mdistiller's `tools/train.py::main` builds the teacher, then hands it to
`distiller_dict[cfg.DISTILLER.TYPE]`. We wrap that constructor so the teacher it receives is an `_EnsembleTeacher`
over the six trained students instead of the single RN32x4. Everything else -- their KD loss, schedule,
augmentation, optimiser, logging -- is untouched, and because the ensemble runs on the SAME augmented batch as
the student there is no precomputed-logit staleness.

The ensemble teacher returns the mean of the members' LOGITS. Averaging logits rather than probabilities is the
right choice when the consumer is a KL on temperature-softened outputs: KD's target is softmax(z/T), and the
member whose predictions we are trying to reproduce at inference is the probability average, so we expose both
via --pool-space {logit,prob} and record which was used. (prob-space converts back with log() so the KD loss
still sees something it can soften.)

Baselines this must be read against, all already measured on this bed at final-epoch checkpoints:
    single student 76.06 +- 0.15   |   prediction pool K=6 78.48   |   teacher RN32x4 79.42
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import os
import sys

import torch
import torch.nn as nn

# WHICH CHECKOUT. Default to `repos/mdistiller`, whose KD is the VANILLA Hinton loss. The WKD checkout ships a
# modified KD that reaches into `teacher.fc.weight` for a normalised-classifier term -- meaningful for a single
# network, undefined for an ensemble, and it fails loudly rather than silently, which is how this was caught.
MD_ROOT = os.environ.get("MD_ROOT", os.environ.get("SCD_REPO", ".") + "/repos/mdistiller")
sys.path.insert(0, MD_ROOT)
os.chdir(MD_ROOT)
_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{**k, "weights_only": False})

spec = importlib.util.spec_from_file_location("md_tools_train", os.path.join(MD_ROOT, "tools", "train.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

from mdistiller.distillers import distiller_dict          # noqa: E402
from mdistiller.engine.cfg import CFG as cfg              # noqa: E402
from mdistiller.models import cifar_model_dict            # noqa: E402

MEMBERS = os.environ.get("ENS_GLOB", os.environ.get("SCD_RUNS", "runs") + "/imgkd_official/**/student_latest")
POOL_SPACE = os.environ.get("ENS_POOL_SPACE", "logit")
# ENS_DISABLE=1 runs the IDENTICAL code path against the ORIGINAL single teacher. That is the control this
# comparison needs: same trainer, same KD implementation, same schedule, same seeding, and the ONLY difference
# is which teacher supplied the targets. Running the control through a different checkout's KD -- the WKD one,
# which adds a normalised-classifier term -- would have made the two arms incomparable.
DISABLE = os.environ.get("ENS_DISABLE", "0") == "1"

# mdistiller's cfg has no EXPERIMENT.SEED (only the WKD checkout added one) and its trainer never seeds, so the
# seed is applied here, before main() constructs anything.
import random
SEED = int(os.environ.get("IMGKD_SEED", "0"))
random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
try:
    import numpy as _np; _np.random.seed(SEED)
except Exception:
    pass


class _EnsembleTeacher(nn.Module):
    """The K trained students, frozen, exposed with the teacher interface their trainer expects."""

    def __init__(self, paths, arch="resnet8x4", n_cls=100):
        super().__init__()
        nets = []
        for p in paths:
            net = cifar_model_dict[arch][0](num_classes=n_cls)
            st = torch.load(p, map_location="cpu")
            st = st["model"] if "model" in st else st
            net.load_state_dict({k.replace("module.", "").replace("student.", ""): v for k, v in st.items()})
            for q in net.parameters():
                q.requires_grad_(False)
            nets.append(net.eval())
        self.nets = nn.ModuleList(nets)
        print(f"[ens-teacher] {len(nets)} members, pooling in {POOL_SPACE} space", flush=True)

    def train(self, mode=True):          # stay in eval: frozen BN statistics, no dropout
        return super().train(False)

    def forward(self, x):
        with torch.no_grad():
            outs = [n(x)[0] for n in self.nets]
            if POOL_SPACE == "prob":
                p = torch.stack([o.softmax(1) for o in outs]).mean(0)
                z = p.clamp_min(1e-12).log()
            else:
                z = torch.stack(outs).mean(0)
        return z, None

    def get_learnable_parameters(self):
        return []

    def get_extra_parameters(self):
        return 0


def _wrap(cls):
    """Return `cls`, but constructed against the ensemble teacher instead of the one main() loaded."""
    paths = sorted(glob.glob(MEMBERS, recursive=True))
    assert paths, f"no members matched {MEMBERS}"

    class _Wrapped(cls):
        def __init__(self, student, teacher, cfg_):
            super().__init__(student, _EnsembleTeacher(paths).to(next(student.parameters()).device), cfg_)

    _Wrapped.__name__ = cls.__name__ + "_EnsTeacher"
    return _Wrapped


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", type=str, default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("opts", default=None, nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cfg.merge_from_file(args.cfg)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    if DISABLE:
        print('[ens-teacher] DISABLED -- control arm: original single teacher', flush=True)
    else:
        distiller_dict[cfg.DISTILLER.TYPE] = _wrap(distiller_dict[cfg.DISTILLER.TYPE])
    mod.main(cfg, args.resume, args.opts)
