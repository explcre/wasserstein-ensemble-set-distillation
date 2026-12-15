"""Entry point: register VISReg, then hand over to mdistiller's OWN `tools/train.py::main`.

    cd $SCD_REPO
    python -m image_kd.train --cfg image_kd/configs/cifar100/visreg/res56_res20_shape.yaml [KEY VALUE ...]

This is a shim, not a trainer. The argument parsing below is copied from `repos/mdistiller/tools/train.py`'s
`__main__` block (6 lines, not importable because that block only runs under `__main__`); the training loop,
dataset, optimiser, schedule, evaluation and logging are all executed by THEIR `main()`, loaded from THEIR
file. The only thing this adds is `register_visreg()` before the config is merged, so that
`DISTILLER.TYPE: "VISREG"` and the `VISREG:` config block resolve.

Baselines are NOT run through this shim -- KD / FitNet / RKD / NST / CRD / ReviewKD / DKD are run with
`repos/mdistiller/tools/train.py` directly, and WKD-F with `JiamingLv/WKD`'s own `tools/train.py`, each on its
own official config. See `image_kd/slurm_imgkd_cifar100.sh`.
"""
from __future__ import annotations

import argparse
import importlib.util

from ._paths import MDISTILLER_ROOT, ensure_paths
from .visreg_distiller import register_visreg


def _load_official_train_module():
    """Import `repos/mdistiller/tools/train.py` as a module so we can call its `main()` unchanged."""
    path = MDISTILLER_ROOT / "tools" / "train.py"
    spec = importlib.util.spec_from_file_location("mdistiller_tools_train", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    """Parse mdistiller's CLI (`--cfg`, `--resume`, trailing KEY VALUE opts) and run their trainer."""
    ensure_paths()
    register_visreg()
    official = _load_official_train_module()
    from mdistiller.engine.cfg import CFG as cfg

    parser = argparse.ArgumentParser("training for knowledge distillation (VISReg shim over mdistiller).")
    parser.add_argument("--cfg", type=str, default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cfg.merge_from_file(args.cfg)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    official.main(cfg, args.resume, args.opts)


if __name__ == "__main__":
    main()
