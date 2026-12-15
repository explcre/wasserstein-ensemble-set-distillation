#!/usr/bin/env python
"""Run `repos/WKD/tools/train.py::main` UNTOUCHED, with the one environment fix torch 2.7 requires.

The point of this file is that it contains no training logic at all. `repos/WKD` is the authors' NeurIPS'24
checkout and their trainer, their config, their schedule, their seeding and their teacher checkpoint are what
produce the numbers -- so it is loaded from their file and called. The only thing added is the `torch.load`
default that torch 2.6 flipped, which otherwise makes their 2021-era teacher checkpoint unloadable.

`repos/WKD` ships its own `mdistiller` package with the SAME top-level name as `repos/mdistiller`, so this
deliberately puts the WKD checkout FIRST on `sys.path` and imports nothing from the other one. Running this and
`imgkd_seed.py` in the same process would shadow one with the other; they are separate processes by design.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys

import torch

WKD_ROOT = os.environ.get("SCD_REPO", ".") + "/repos/WKD"
sys.path.insert(0, WKD_ROOT)
os.chdir(WKD_ROOT)                      # their teacher path and ./data are resolved relative to the repo root

_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{**k, "weights_only": False})   # see imgkd_seed.py for the provenance

spec = importlib.util.spec_from_file_location("wkd_tools_train", os.path.join(WKD_ROOT, "tools", "train.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

from mdistiller.engine.cfg import CFG as cfg   # noqa: E402  -- resolves to the WKD checkout's own cfg

ap = argparse.ArgumentParser()
ap.add_argument("--cfg", type=str, default="")
ap.add_argument("--resume", action="store_true")
ap.add_argument("opts", default=None, nargs=argparse.REMAINDER)
args = ap.parse_args()
cfg.merge_from_file(args.cfg)
cfg.merge_from_list(args.opts)
cfg.freeze()
mod.main(cfg, args.resume, args.opts)
