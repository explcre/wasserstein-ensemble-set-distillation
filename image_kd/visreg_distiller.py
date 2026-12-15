"""VISReg-inspired decoupled-shape KD as an mdistiller `Distiller` -- feature CLOUDS on CIFAR-100 / ImageNet.

NAMING / ATTRIBUTION (repo commit 6669aed). **VISReg is an EXTERNAL paper** (arXiv 2606.02572, Wu /
Balestriero / Levine 2026, a VICReg descendant): it decouples scale from distributional shape for
REPRESENTATION LEARNING and does no distillation. Ours is the port of that decoupling into KNOWLEDGE
DISTILLATION -- an energy/variance leg for scale and a centred sliced-Wasserstein leg for pure shape,
teacher->student. The class is named `VISReg` only to match this repo's existing `--visreg` arm shorthand;
never use that name outside the codebase without citing 2606.02572 as the source of the idea.

WHY THIS FILE EXISTS (design/image_kd_benchmark.md). VISReg is a FEATURE-CLOUD distillation method, and the
field's established bed for feature KD is CIFAR-100 + ImageNet under the CRD/RepDistiller protocol, which is
what mdistiller (DKD, CVPR'22) implements and what DKD / CRD / ReviewKD / RKD / FitNets / WKD (NeurIPS'24) all
report on. The cell task and the NLP task cannot arbitrate our shape leg against those competitors; this bed
can, and it has published anchor numbers.

WHAT IS OURS AND WHAT IS THEIRS. Everything outside this file is theirs: the trainer, the CIFAR-100 pipeline
and augmentation, the SGD/step schedule, the top-1 metric, the teacher checkpoints, and every baseline
(KD/FitNet/RKD/NST/CRD/ReviewKD/DKD from `repos/mdistiller`, WKD-F from `JiamingLv/WKD`). Ours is this loss
and the yaml configs next to it. The three legs are imported VERBATIM from `set_distill/energy.py` -- the same
functions the cell arms train against, not a re-derivation:

    energy_distance_torch(A, B)      the ENERGY leg   -- energy distance = MMD with the -||.|| kernel (all moments)
    sliced_wasserstein_sq(A, B)      the SHAPE  leg   -- applied to CENTRED clouds => pure shape, scale removed
    variance_match_sq(A, B)          the VAR    leg   -- per-channel std match; this leg IS WKD-F's covariance leg
                                                        (`design/wkdf_baseline_notes.md` proves the equality)

THE HYPOTHESIS THIS FILE EXISTS TO TEST. On the cell task, full VISReg (energy+SW+var) scored 0.654+-0.100
`pearson_delta`, BELOW shape-only (0.723+-0.005) and below the linear baseline (0.684). Since the var leg is
exactly WKD-F's sigma leg, the reading is that the MOMENT legs are not where our signal is, and the real
contribution is the CENTRED sliced-Wasserstein shape term held SEPARATELY from scale. Each leg therefore has
its own independently switchable weight so the decomposition -- shape-only / shape+var / full / energy-only --
runs as four configs of one distiller on one bed.

------------------------------------------------------------------------------------------------------------
THE CLOUD MAPPING (the one modelling decision, stated explicitly because it is not forced).

mdistiller hands us features as `(N, C, H, W)`. A "cloud" needs an exchangeable sample set and a space for the
samples to live in. We take, for EACH image n independently,

    cloud_n = { f[n, :, h, w] : h in [H], w in [W] }   subset of R^C ,   i.e. (H*W) points in channel space,

the H*W SPATIAL POSITIONS as exchangeable samples in CHANNEL space. This mirrors WKD-F's `grid == 1` branch
exactly: their `wkd_feature_loss` computes `f.mean(dim=(-1,-2))` and `f.var(dim=(-1,-2))`, i.e. it fits a
DIAGONAL GAUSSIAN to precisely this cloud (their statistic is per `(n, c)`, so the set being summarised is the
spatial positions and the coordinates are the channels). Our legs replace their diagonal-Gaussian summary with
(a) the full MMD, (b) the full 1-D marginal shape along random directions, keeping (c) their variance summary
as one switchable leg. The discrepancy is computed per image and AVERAGED over the batch -- WKD calls this
"instance-wise" matching, and their ablation (Table 3b of arXiv 2412.08139) reports instance-wise WKD-F at
72.50 vs the cross-instance OT methods WCoRD 71.49 and EMD+IPOT 70.46 on ImageNet, so per-image is both the
faithful mirror and the empirically better scope.

`CLOUD_SCOPE = "batch"` is offered as the documented alternative (pool all N*H*W positions into ONE cloud, the
"cross-instance" scope): it is ~N times cheaper and is what a naive port would do, and their ablation says it
should be WORSE. It is not the default and no headline number uses it.

The hint layer is `-1` (the last stage's feature map, before global pooling) -- WKD-F's own choice
(`HINT_LAYER: -1` in their configs; their Table 3c prefers Conv_5x over Conv_4x, 72.50 vs 71.52). On CIFAR
that is 8x8 = 64 positions in R^C with C = 64 (resnet56->resnet20), 256 (resnet32x4->resnet8x4), 128
(WRN-40-2->WRN-16-2) or 512 (VGG13->VGG8).

CHANNEL ALIGNMENT. For every standard homogeneous pair the student and teacher last-stage channel counts are
EQUAL, so no projector is needed and `PROJECTOR: "none"` (the default) compares the two clouds directly in the
same R^C. For heterogeneous pairs, or by choice, `PROJECTOR: "conv1x1"` reuses mdistiller's own `ConvReg`
(1x1 conv + BN + ReLU) -- the same adapter FitNet and WKD-F use; it is built only when at least one cloud leg
is on, so the `gamma = 0` collapse below stays exact.

------------------------------------------------------------------------------------------------------------
THE BASE LOSS AND THE `gamma = 0` COLLAPSE. The total objective is

    L = CE_WEIGHT * CE(z_s, y) + KD_WEIGHT * KL_tau(z_s || z_t) + gamma_shape * SW + gamma_energy * E
        + gamma_var * V + gamma_wkdf * (RATIO * mean_loss + cov_loss)

with `kd_loss` imported verbatim from `mdistiller.distillers.KD`, the WKD-F legs computed by the OFFICIAL
`wkd_feature_loss` lifted from `repos/WKD` (§6gz-combined; see `load_official_wkd_feature_loss`), and the
default weights equal to mdistiller's KD config (CE 0.1, KD 0.9, tau 4). So with all four gammas at 0 this
distiller is BYTE-IDENTICAL to their
`KD` -- the same ops in the same order on the same tensors, no projector, no extra parameters
(`tests/test_visreg_distiller.py::test_gamma_zero_is_byte_identical_to_kd`). That gives the arms a shared,
published floor (KD = 70.66 on ResNet56->ResNet20) and makes "did the cloud legs do anything?" a
one-parameter question rather than a cross-codebase comparison.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ._paths import REPO_ROOT, ensure_paths

ensure_paths()

from mdistiller.distillers._base import Distiller          # noqa: E402  (official, in-tree)
from mdistiller.distillers._common import ConvReg, get_feat_shapes  # noqa: E402
from mdistiller.distillers.KD import kd_loss               # noqa: E402  (the official KL term, verbatim)

from set_distill.energy import (                           # noqa: E402  (ours, reused VERBATIM)
    energy_distance_torch,
    sliced_wasserstein_sq,
    variance_match_sq,
)


WKD_ROOT = REPO_ROOT / "repos" / "WKD"           # the OFFICIAL NeurIPS'24 WKD checkout (git-ignored, in-tree)


def load_official_wkd_feature_loss():
    """Return `wkd_feature_loss` LIFTED VERBATIM from the official WKD checkout's own source file.

    WHY NOT AN IMPORT, AND WHY NOT A COPY (§6gz-combined). `repos/WKD` ships its own `mdistiller` package with
    the SAME top-level name as `repos/mdistiller`, which this bed already has on `sys.path`; importing
    `mdistiller.distillers.WKD` from the WKD clone would shadow the mdistiller every other arm and every baseline
    is built from. And re-typing their formula would make this a re-derivation instead of a port -- the exact
    thing `design/wkdf_baseline_notes.md` refuses to do. So this reads THEIR file, extracts the SOURCE SEGMENT of
    `wkd_feature_loss` (and the `adaptive_avg_std_pool2d` helper its `grid > 1` branch calls) with `ast`, and
    execs those bytes in a namespace holding only `torch`/`nn`/`F`/`np`. The function that comes back is
    character-for-character theirs, it tracks the checkout if it ever changes, and nothing is shadowed.

    Raises FileNotFoundError if the WKD checkout is missing, and only ever when a WKD-F leg is actually enabled.
    """
    import ast
    import numpy as np
    import torch.nn as nn

    src_path = WKD_ROOT / "mdistiller" / "distillers" / "WKD.py"
    if not src_path.is_file():
        raise FileNotFoundError(
            f"official WKD source not found at {src_path}; clone github.com/JiamingLv/WKD into repos/WKD "
            "(the WKD-F moment legs are taken from THEIR code, never transcribed)")
    src = src_path.read_text()
    tree = ast.parse(src)
    wanted = {"adaptive_avg_std_pool2d", "wkd_feature_loss"}
    segs = [ast.get_source_segment(src, n) for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name in wanted]
    if len(segs) != len(wanted):
        raise RuntimeError(f"expected {sorted(wanted)} in {src_path}; found {len(segs)} of them")
    ns: dict = {"torch": torch, "nn": nn, "F": F, "np": np, "math": __import__("math")}
    exec("\n\n".join(segs), ns)                                       # noqa: S102 -- THEIR source, by design
    fn = ns["wkd_feature_loss"]
    # `inspect.getsource` cannot recover exec'd code, so carry the exact bytes that were executed. The test
    # asserts this string is a substring of their file -- the provenance receipt, checkable at any time.
    fn.official_segments = segs                                       # each is a verbatim slice of THEIR file
    fn.official_path = str(src_path)
    return fn


def feature_map_to_clouds(f: torch.Tensor) -> torch.Tensor:
    """Map an mdistiller feature map `(N, C, H, W)` to per-image point clouds `(N, H*W, C)`.

    Each image contributes one cloud whose SAMPLES are the H*W spatial positions and whose COORDINATES are the
    C channels -- the same set WKD-F's `grid == 1` branch fits its diagonal Gaussian to. No copy of the data
    semantics is made beyond a reshape + transpose, so this is differentiable and cheap.
    """
    if f.dim() != 4:
        raise ValueError(f"feature_map_to_clouds expects (N,C,H,W); got {tuple(f.shape)}")
    n, c, h, w = f.shape
    return f.reshape(n, c, h * w).transpose(1, 2).contiguous()


def visreg_cloud_loss(f_s: torch.Tensor, f_t: torch.Tensor, shape_weight: float = 0.0,
                      energy_weight: float = 0.0, var_weight: float = 0.0, n_proj: int = 50,
                      center_shape: bool = True, eps: float = 1e-8,
                      scope: str = "image") -> dict[str, torch.Tensor]:
    """The three VISReg legs between a student and a teacher feature map. Returns the UNWEIGHTED leg values.

    `f_s`, `f_t` : `(N, C, H, W)` with matching C (align with a projector first if they differ).
    `scope`      : "image" (default; one cloud per image, discrepancy averaged over the batch -- WKD-F's
                   instance-wise matching) or "batch" (all N*H*W positions pooled into a single cloud -- the
                   cross-instance scope, documented alternative, not the default).
    `center_shape`: subtract each cloud's own mean before the sliced-Wasserstein term, which is what makes it a
                   PURE SHAPE term decoupled from scale/location (the leg the energy and variance legs do not
                   own). Set False only for the ablation "does centring matter?".

    A leg whose weight is 0 is NOT computed (no wasted work, and no RNG is consumed by the shape leg), which is
    what makes each leg independently switchable and the all-zero case byte-identical to plain KD. The returned
    dict has one entry per ENABLED leg, each a scalar tensor carrying gradient into `f_s`.
    """
    if f_s.shape[1] != f_t.shape[1]:
        raise ValueError(f"channel mismatch: student C={f_s.shape[1]} vs teacher C={f_t.shape[1]}; use a projector")
    if scope not in ("image", "batch"):
        raise ValueError(f"scope must be 'image' or 'batch'; got {scope!r}")

    cs, ct = feature_map_to_clouds(f_s), feature_map_to_clouds(f_t)
    if scope == "batch":
        cs = cs.reshape(1, -1, cs.shape[-1])
        ct = ct.reshape(1, -1, ct.shape[-1])

    n = cs.shape[0]
    out: dict[str, torch.Tensor] = {}
    if shape_weight > 0:
        out["shape"] = f_s.new_zeros(())
    if energy_weight > 0:
        out["energy"] = f_s.new_zeros(())
    if var_weight > 0:
        out["var"] = f_s.new_zeros(())
    if not out:
        return out

    for i in range(n):
        a, b = cs[i], ct[i]
        if energy_weight > 0:
            out["energy"] = out["energy"] + energy_distance_torch(a, b)
        if var_weight > 0:
            out["var"] = out["var"] + variance_match_sq(a, b, eps=eps)
        if shape_weight > 0:
            if center_shape:
                a_s = a - a.mean(dim=0, keepdim=True)
                b_s = b - b.mean(dim=0, keepdim=True)
            else:
                a_s, b_s = a, b
            out["shape"] = out["shape"] + sliced_wasserstein_sq(a_s, b_s, n_proj=n_proj)
    return {k: v / n for k, v in out.items()}


class VISReg(Distiller):
    """KD + independently switchable feature-CLOUD legs (centred sliced-Wasserstein / energy / variance).

    Registered as `DISTILLER.TYPE: "VISREG"`; see `register_visreg()` and the configs in
    `image_kd/configs/cifar100/visreg/`. With `SHAPE_WEIGHT = ENERGY_WEIGHT = VAR_WEIGHT = 0` it reduces
    byte-identically to mdistiller's `KD`.
    """

    def __init__(self, student, teacher, cfg):
        super(VISReg, self).__init__(student, teacher)
        self.temperature = cfg.VISREG.TEMPERATURE
        self.ce_loss_weight = cfg.VISREG.LOSS.CE_WEIGHT
        self.kd_loss_weight = cfg.VISREG.LOSS.KD_WEIGHT
        self.shape_weight = cfg.VISREG.SHAPE_WEIGHT
        self.energy_weight = cfg.VISREG.ENERGY_WEIGHT
        self.var_weight = cfg.VISREG.VAR_WEIGHT
        self.hint_layer = cfg.VISREG.HINT_LAYER
        self.n_proj = cfg.VISREG.N_PROJ
        self.center_shape = cfg.VISREG.CENTER_SHAPE
        self.eps = cfg.VISREG.EPS
        self.scope = cfg.VISREG.CLOUD_SCOPE
        self.enable_cloud = max(self.shape_weight, self.energy_weight, self.var_weight) > 0
        # §6gz-combined THE COMBINED OBJECTIVE. `WKDF_WEIGHT > 0` adds the OFFICIAL WKD-F feature legs
        # (`WKDF_RATIO * mean_loss + cov_loss`, their `WKD.forward_train` under `enable_wkdf`) on the SAME hint
        # layer, computed by THEIR OWN function (`load_official_wkd_feature_loss`). Pairing it with
        # `SHAPE_WEIGHT > 0` gives the combined arm: WKD-F's diagonal-Gaussian moment legs PLUS the sliced-
        # Wasserstein shape residual its Gaussian truncation discards (design/combined_wkdf_shape.md). Default 0
        # => the function is never even loaded and every existing arm/config is byte-identical.
        self.wkdf_weight = cfg.VISREG.WKDF_WEIGHT
        self.wkdf_ratio = cfg.VISREG.WKDF_RATIO
        self.wkdf_eps = cfg.VISREG.WKDF_EPS
        self.enable_wkdf = self.wkdf_weight > 0
        self._wkd_feature_loss = load_official_wkd_feature_loss() if self.enable_wkdf else None
        # The hint feature map is needed by EITHER family of legs, and so is the channel-aligning projector.
        self.enable_feat = self.enable_cloud or self.enable_wkdf

        self.conv_reg = None
        if self.enable_feat and cfg.VISREG.PROJECTOR != "none":
            feat_s_shapes, feat_t_shapes = get_feat_shapes(self.student, self.teacher, cfg.VISREG.INPUT_SIZE)
            if cfg.VISREG.PROJECTOR != "conv1x1":
                raise NotImplementedError(f"unknown projector {cfg.VISREG.PROJECTOR!r} (use 'none' or 'conv1x1')")
            self.conv_reg = ConvReg(feat_s_shapes[self.hint_layer], feat_t_shapes[self.hint_layer])

    def get_learnable_parameters(self):
        params = super().get_learnable_parameters()
        if self.conv_reg is not None:
            params = params + list(self.conv_reg.parameters())
        return params

    def get_extra_parameters(self):
        return 0 if self.conv_reg is None else sum(p.numel() for p in self.conv_reg.parameters())

    def forward_train(self, image, target, **kwargs):
        logits_student, feature_student = self.student(image)
        with torch.no_grad():
            logits_teacher, feature_teacher = self.teacher(image)

        loss_ce = self.ce_loss_weight * F.cross_entropy(logits_student, target)
        loss_kd = self.kd_loss_weight * kd_loss(logits_student, logits_teacher, self.temperature)
        losses_dict = {"loss_ce": loss_ce, "loss_kd": loss_kd}

        if self.enable_feat:
            f_s = feature_student["feats"][self.hint_layer]
            f_t = feature_teacher["feats"][self.hint_layer]
            if self.conv_reg is not None:
                f_s = self.conv_reg(f_s)
            if self.enable_cloud:
                legs = visreg_cloud_loss(
                    f_s, f_t, shape_weight=self.shape_weight, energy_weight=self.energy_weight,
                    var_weight=self.var_weight, n_proj=self.n_proj, center_shape=self.center_shape,
                    eps=self.eps, scope=self.scope,
                )
                for name, weight in (("shape", self.shape_weight), ("energy", self.energy_weight),
                                     ("var", self.var_weight)):
                    if name in legs:
                        losses_dict[f"loss_{name}"] = weight * legs[name]
            # §6gz-combined: the OFFICIAL WKD-F moment legs, on the same aligned hint map. Their `grid == 1`
            # branch summarises exactly the per-image spatial cloud our legs sketch, so the two families are
            # computed over the SAME set -- the combination is a completion of one model of that cloud, not two
            # unrelated losses on two different objects.
            if self.enable_wkdf:
                mean_loss, cov_loss = self._wkd_feature_loss(f_s, f_t, eps=self.wkdf_eps, grid=1)
                losses_dict["loss_wkdf"] = self.wkdf_weight * (self.wkdf_ratio * mean_loss + cov_loss)
        return logits_student, losses_dict


def register_visreg() -> None:
    """Add `VISREG` to mdistiller's `distiller_dict` and its hyper-parameters to `CFG` -- WITHOUT editing them.

    mdistiller's documented extension recipe (README "Custom Distillation Method") is to append to
    `mdistiller/distillers/__init__.py::distiller_dict` and `mdistiller/engine/cfg.py::CFG`. `repos/` is a
    read-only upstream clone here, so we do exactly those two mutations at import time instead; the upstream
    files stay byte-identical to the official release. Idempotent.

    Defaults mirror mdistiller's `KD` (CE 0.1 / KD 0.9 / tau 4) so that all-zero leg weights reproduce KD, and
    WKD-F's feature-side choices (`HINT_LAYER = -1`, instance-wise scope).
    """
    ensure_paths()
    from yacs.config import CfgNode as CN
    from mdistiller.distillers import distiller_dict
    from mdistiller.engine.cfg import CFG

    distiller_dict["VISREG"] = VISReg
    if "VISREG" in CFG:
        return
    CFG.VISREG = CN()
    CFG.VISREG.TEMPERATURE = 4                 # mdistiller KD default
    CFG.VISREG.LOSS = CN()
    CFG.VISREG.LOSS.CE_WEIGHT = 0.1            # mdistiller KD default
    CFG.VISREG.LOSS.KD_WEIGHT = 0.9            # mdistiller KD default
    CFG.VISREG.SHAPE_WEIGHT = 0.0              # centred sliced-Wasserstein leg  (the hypothesised contribution)
    CFG.VISREG.ENERGY_WEIGHT = 0.0             # energy distance leg             (MMD, all moments)
    CFG.VISREG.VAR_WEIGHT = 0.0                # per-channel std leg             (== WKD-F's covariance leg)
    CFG.VISREG.WKDF_WEIGHT = 0.0               # OFFICIAL WKD-F feature legs (ratio*mean + cov) -- §6gz-combined
    CFG.VISREG.WKDF_RATIO = 4.0                # their cfg.WKD.MEAN_COV_RATIO; 4.0 = their CIFAR-100 wkd_f yaml
    CFG.VISREG.WKDF_EPS = 1e-5                 # their cfg.WKD.EPS
    CFG.VISREG.HINT_LAYER = -1                 # WKD-F's own choice: last stage feature map
    CFG.VISREG.N_PROJ = 50                     # sliced-Wasserstein Monte-Carlo directions
    CFG.VISREG.CENTER_SHAPE = True             # centre each cloud => the SW leg is pure shape
    CFG.VISREG.EPS = 1e-8                      # set_distill.energy.variance_match_sq default
    CFG.VISREG.PROJECTOR = "none"              # "none" | "conv1x1" (mdistiller ConvReg)
    CFG.VISREG.CLOUD_SCOPE = "image"           # "image" (WKD-F instance-wise) | "batch" (cross-instance)
    CFG.VISREG.INPUT_SIZE = (32, 32)           # only used to shape-infer the projector
