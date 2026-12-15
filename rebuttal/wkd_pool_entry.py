"""WKD-LF with the LOGIT target supplied by a frozen prediction pool, everything else the authors' (rebuttal E12).

Arms of the image-bed pool-distillation test, all through `repos/WKD/tools/train.py::main`:
  A  WKD-F  (configs/cifar100/wkd_f/res32x4_res8x4.yaml)   -- release/runners/wkd_official_entry.py, untouched
  B  WKD-LF (configs/cifar100/wkd_lf/res32x4_res8x4.yaml)  -- same entry, untouched
  C  WKD-LF, logit target = mean member logits of the K-member WKD-F pool -- THIS file
C differs from B in one tensor: the `logits_teacher` that WKD's own `forward_train` hands to its logit loss. The
teacher's FEATURES (the WKD-F leg), the CKA cost matrix, the loss weights, schedule, seeding and data path are
the authors', because the RN32x4 teacher is kept and only wrapped. Pooling in logit space matches Table 4's
"KD from the pool" row (`release/runners/imgkd_ensdistill.py`, POOL_SPACE=logit).

This file is `release/runners/wkd_official_entry.py` plus that wrapper; it must run from a WKD checkout root.
Env: WKDPOOL_GLOB (member `student_latest` files), SCD_REPO-free -- WKD_ROOT is taken from WKD_ROOT.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.util
import os
import sys

import torch
from torch import nn

WKD_ROOT = os.environ["WKD_ROOT"]
sys.path.insert(0, WKD_ROOT)
os.chdir(WKD_ROOT)

_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{**k, "weights_only": False})   # as wkd_official_entry.py

spec = importlib.util.spec_from_file_location("wkd_tools_train", os.path.join(WKD_ROOT, "tools", "train.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

from mdistiller.engine.cfg import CFG as cfg            # noqa: E402  -- the WKD checkout's own
from mdistiller.models import cifar_model_dict          # noqa: E402
from mdistiller.distillers import distiller_dict        # noqa: E402

MEMBERS = sorted(glob.glob(os.environ["WKDPOOL_GLOB"], recursive=True))


def load_member(path, arch="resnet8x4", n_cls=100):
    """One frozen pool member: a WKD-trained student checkpoint, loaded STRICTLY into the student architecture."""
    net = cifar_model_dict[arch][0](num_classes=n_cls)
    st = torch.load(path, map_location="cpu")
    st = st["model"] if "model" in st else st
    net.load_state_dict({k.replace("module.", "").replace("student.", ""): v for k, v in st.items()}, strict=True)
    for q in net.parameters():
        q.requires_grad_(False)
    return net.eval()


class PoolLogitTeacher(nn.Module):
    """The RN32x4 teacher's features with the pool's mean logits: `forward` keeps the teacher interface WKD uses."""

    def __init__(self, teacher, members):
        super().__init__()
        self.teacher = teacher
        self.members = nn.ModuleList(members)

    def train(self, mode=True):          # frozen: BN statistics of every network stay at their trained values
        return super().train(False)

    def forward(self, x):
        logits_t, feats_t = self.teacher(x)
        with torch.no_grad():
            z = torch.stack([m(x)[0] for m in self.members]).mean(0)
        return z.to(logits_t.dtype), feats_t


BaseWKD = distiller_dict["WKD"]


class PoolWKD(BaseWKD):
    """WKD with its teacher wrapped; every line of the authors' loss and schedule is inherited unchanged."""

    def __init__(self, student, teacher, cfg_):
        assert MEMBERS, f"no members match {os.environ['WKDPOOL_GLOB']}"
        for p in MEMBERS:
            print(f"[pool] member {p} sha256={hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]}", flush=True)
        # Building the members draws from the global torch RNG (their kaiming init, overwritten by the checkpoint);
        # forking it keeps every later draw -- the projector's init, get_feat_shapes' probe -- identical to arm B's.
        with torch.random.fork_rng(devices=[]):
            members = [load_member(p) for p in MEMBERS]
        super().__init__(student, PoolLogitTeacher(teacher, members), cfg_)
        print(f"[pool] {len(MEMBERS)} members; logit target = mean member logits; features = RN32x4", flush=True)


distiller_dict["WKD"] = PoolWKD          # train.py looks the class up in this same dict object

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", type=str, default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("opts", default=None, nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cfg.merge_from_file(args.cfg)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    mod.main(cfg, args.resume, args.opts)
