"""CPU dry run for the CIFAR-100 VISReg arms: ONE real batch, every arm, no NaN -- plus leg calibration.

Two modes, both CPU-only and both using mdistiller's OWN data pipeline (`get_dataset`), OWN teacher checkpoint
and OWN models, so the numbers are the ones the GPU job will see on its first step:

    python -m image_kd.dry_run --calibrate
        Prints the UNWEIGHTED magnitude of every leg (shape / energy / var) and of the KD base terms
        (CE + KL) on one real training batch, with the real trained teacher and a freshly initialised
        student. Used ONCE to choose the leg weights written into the arm configs: none of the published
        weights transfer (WKD-F's 0.08, FitNet's 100, NST's 50 were grid-searched for their own losses), and
        we cannot afford a 240-epoch grid search, so each weight is set so that the leg contributes about the
        same as the KD term at initialisation. That is a stated calibration, not a sweep -- see
        design/image_kd_benchmark.md.

    python -m image_kd.dry_run
        Full-pipeline dry run: build every arm config's distiller, run one real batch through
        `forward_train`, assert every loss term is finite, and backward. This is the preflight the SLURM
        script runs before any GPU is allocated (feedback_dry_run_one_sample / feedback_preflight_before_gpu).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ._paths import MDISTILLER_ROOT, ensure_paths
from .visreg_distiller import VISReg, register_visreg

ensure_paths()

from mdistiller.dataset import get_dataset  # noqa: E402
from mdistiller.distillers import distiller_dict  # noqa: E402
from mdistiller.engine.cfg import CFG  # noqa: E402
from mdistiller.engine.utils import load_checkpoint  # noqa: E402
from mdistiller.models import cifar_model_dict  # noqa: E402

CONFIG_DIR = Path(__file__).resolve().parent / "configs" / "cifar100"


def _build(cfg):
    """Instantiate (teacher, student) from a merged cfg exactly as mdistiller's tools/train.py does."""
    net_t, ckpt = cifar_model_dict[cfg.DISTILLER.TEACHER]
    teacher = net_t(num_classes=100)
    teacher.load_state_dict(load_checkpoint(ckpt)["model"])
    student = cifar_model_dict[cfg.DISTILLER.STUDENT][0](num_classes=100)
    return teacher.eval(), student


def _one_batch(cfg):
    """One real CIFAR-100 training batch through mdistiller's own loader + augmentation."""
    train_loader, _, _, _ = get_dataset(cfg)
    image, target, _ = next(iter(train_loader))
    return image, target


def calibrate(cfg_path: str | None = None) -> None:
    """Report unweighted leg magnitudes vs the KD base on one real batch, and the weights that equalise them.

    `cfg_path` selects the teacher/student PAIR the calibration is measured on (default: the KD config for
    ResNet56->ResNet20). §6gz-combined needs it because the WKD-F head-to-head has to run at RN32x4->RN8x4 --
    the only CIFAR-100 pair where WKD-F publishes -- and leg magnitudes depend on the pair (256 channels there
    vs 64 here), so a weight calibrated on RN56->RN20 would be the wrong number for the combined arm.
    """
    from .visreg_distiller import load_official_wkd_feature_loss, visreg_cloud_loss

    register_visreg()
    cfg = CFG.clone()
    cfg.merge_from_file(cfg_path or str(CONFIG_DIR / "kd" / "res56_res20.yaml"))
    teacher, student = _build(cfg)
    image, target = _one_batch(cfg)

    kd = distiller_dict["KD"](student, teacher, cfg)
    with torch.no_grad():
        _, kd_losses = kd.forward_train(image=image, target=target, epoch=1)
        _, feat_s = student(image)
        _, feat_t = teacher(image)
        f_s, f_t = feat_s["feats"][-1], feat_t["feats"][-1]
        legs = visreg_cloud_loss(f_s, f_t, shape_weight=1.0, energy_weight=1.0, var_weight=1.0, n_proj=50)
        # §6gz-combined: the OFFICIAL WKD-F feature legs on the SAME map, so the combined arm's two families are
        # calibrated against each other (and against the KD base) from one measurement, not guessed. `ratio` is
        # their CIFAR-100 wkd_f value 4.0; the reported leg is their whole feature objective.
        _wkdf_mean, _wkdf_cov = load_official_wkd_feature_loss()(f_s, f_t, eps=1e-5, grid=1)
        legs["wkdf(ratio4)"] = 4.0 * _wkdf_mean + _wkdf_cov

    base = float(sum(v for v in kd_losses.values()))
    print(f"feature map (hint -1): student {tuple(f_s.shape)}  teacher {tuple(f_t.shape)}")
    print(f"  -> per-image cloud: {f_s.shape[-1] * f_s.shape[-2]} spatial positions in R^{f_s.shape[1]}")
    for k, v in kd_losses.items():
        print(f"KD base   {k:12s} = {float(v):.6f}")
    print(f"KD base   {'TOTAL':12s} = {base:.6f}   <- the scale each leg is calibrated against")
    for name, v in legs.items():
        w = base / float(v)
        print(f"leg       {name:12s} = {float(v):.6f}   weight for parity = {w:.4g}")


def dry_run() -> bool:
    """Build every arm config, run one real batch forward+backward on CPU, assert all loss terms are finite."""
    register_visreg()
    arms = sorted((CONFIG_DIR / "visreg").glob("*.yaml")) + [CONFIG_DIR / "kd" / "res56_res20.yaml"]
    image = target = None
    ok = True
    for path in arms:
        cfg = CFG.clone()
        cfg.merge_from_file(str(path))
        teacher, student = _build(cfg)
        if image is None:
            image, target = _one_batch(cfg)          # same batch for every arm
        distiller = distiller_dict[cfg.DISTILLER.TYPE](student, teacher, cfg)
        _, losses = distiller.forward_train(image=image, target=target, epoch=1)
        total = sum(losses.values())
        total.backward()
        grad = student.conv1.weight.grad
        finite = all(torch.isfinite(v).all() for v in losses.values()) and torch.isfinite(grad).all()
        ok &= bool(finite) and float(grad.abs().sum()) > 0
        terms = "  ".join(f"{k}={float(v):.4f}" for k, v in losses.items())
        print(f"[{path.stem:28s}] {cfg.DISTILLER.TYPE:7s} total={float(total):.4f}  {terms}  "
              f"|grad|={float(grad.abs().sum()):.3e}  {'OK' if finite else 'NaN/Inf!'}")
    print("dry run:", "PASS" if ok else "FAIL", f"({len(arms)} arms, one shared real batch)")
    return ok


if __name__ == "__main__":
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibrate", action="store_true", help="report leg magnitudes instead of dry-running")
    parser.add_argument("--cfg", default=None,
                        help="config whose TEACHER/STUDENT pair the calibration is measured on (default: the "
                             "RN56->RN20 KD config). §6gz-combined calibrates at RN32x4->RN8x4, where WKD-F publishes.")
    args = parser.parse_args()
    if args.calibrate:
        calibrate(args.cfg)
        sys.exit(0)
    sys.exit(0 if dry_run() else 1)
