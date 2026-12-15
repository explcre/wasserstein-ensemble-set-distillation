"""VISReg on the STANDARD image knowledge-distillation bed (CIFAR-100 / mdistiller).

Nothing in this package re-implements a trainer, a data pipeline, a metric or a baseline: those all come
from Megvii's official `repos/mdistiller` (the DKD CVPR'22 / DOT ICCV'23 codebase, which is itself built on
CRD's RepDistiller) and, for WKD-F, from `JiamingLv/WKD` (NeurIPS'24). This package contributes exactly two
things: (1) `visreg_distiller.VISReg`, a `mdistiller.distillers._base.Distiller` subclass, and (2) yaml
configs in mdistiller's own convention. See `design/image_kd_benchmark.md`.
"""
