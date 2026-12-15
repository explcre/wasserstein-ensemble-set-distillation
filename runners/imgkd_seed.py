#!/usr/bin/env python
"""Seeded entry point for the CIFAR-100 image-KD runs.

WHY THIS FILE EXISTS. `repos/mdistiller/tools/train.py` never calls `torch.manual_seed`, so every run draws its
initialisation and its data order from process entropy. That is fine for a single number, but our cross-domain
claim is specifically about a POOL of independently-trained students -- and a pool has to be reproducible, or the
K-curve cannot be re-run. Seeding here (before `main()` builds the model) makes each member a named, repeatable
draw while leaving mdistiller's own trainer, schedule, dataset and logging completely untouched.

`cudnn.benchmark = True` is left as they set it, so kernel selection is still nondeterministic -- runs are
reproducible up to cuDNN autotuning, not bit-exact. That is the honest level of control and it does not matter
here: we WANT between-run diversity, we just want to be able to regenerate the same set of runs.

Usage:  IMGKD_SEED=0 python imgkd_seed.py --cfg <cfg.yaml> [KEY VALUE ...]
"""
from __future__ import annotations

import os
import random
import sys

import numpy as np
import torch

# TORCH 2.6 FLIPPED `torch.load(weights_only=)` FROM False TO True, and mdistiller's
# `engine/utils.py::load_checkpoint` calls `torch.load(f, map_location="cpu")` with no override -- so their own
# teacher checkpoints (released in 2021, pickling a numpy scalar for `best_acc`) no longer load at all under our
# torch 2.7. Allowlisting the numpy globals was tried first and is NOT sufficient here; the archive carries more
# non-tensor objects than an allowlist can cover cleanly.
#
# So we restore the pre-2.6 default, in OUR shim only, and never in their repo. The trust question this guard
# exists to ask is answered: the file is `cifar_teachers.tar` from megvii-research/mdistiller's own GitHub
# release, fetched over HTTPS, and it is the same artifact every published mdistiller/WKD number is produced
# from. Scope is deliberately the whole process rather than one call site, because their loader is reached from
# several places (teacher init and `--resume`).
_torch_load = torch.load


def _torch_load_trusted(*a, **kw):
    kw.setdefault("weights_only", False)
    return _torch_load(*a, **kw)


torch.load = _torch_load_trusted

SEED = int(os.environ.get("IMGKD_SEED", "0"))
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

sys.path.insert(0, os.environ.get("SCD_REPO", "."))

from image_kd.train import main  # noqa: E402  (must follow the sys.path insert)

if __name__ == "__main__":
    main()
