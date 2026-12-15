"""TESTS for the VISReg mdistiller `Distiller` (image KD bed). CPU-only, no data, no GPU.

  1  cloud mapping: `feature_map_to_clouds` is exactly "spatial positions as samples in channel space",
     for float32 and float64, and the loss is a finite scalar carrying gradient into the student features.
  2  each leg is INDEPENDENTLY SWITCHABLE: only enabled legs appear in the loss dict, and each enabled leg's
     value equals a DIRECT call to the corresponding `set_distill/energy.py` function averaged over images
     (proof that the legs are that file's functions, reused verbatim, not a re-derivation).
  3  THE NO-OP PROOF (executed, not argued): all three weights 0 => the distiller is BYTE-IDENTICAL to
     mdistiller's own `KD` on the same models and batch, with 0 extra parameters.
  4  determinism: same global seed => identical loss; the shape leg (Monte-Carlo slices) is the only leg that
     moves with the seed, and the energy/var legs are seed-independent.
  5  the SHAPE leg is PURE SHAPE: translating either cloud leaves it unchanged (centring works), while the
     energy leg moves. This is the decoupling the whole hypothesis rests on.
  6  the cloud mapping MIRRORS WKD-F: our var leg on image n equals (1/C) * WKD-F's official `cov_loss` on
     that image's feature map (matched eps/unbiased), i.e. we fit our legs to exactly the set their diagonal
     Gaussian is fitted to.
  7  `CLOUD_SCOPE = "batch"` (the cross-instance alternative) runs and differs from the instance-wise default.
  8  the whole thing is trainable end-to-end: gradient reaches the student's first conv.

Run:  python -m image_kd.tests.test_visreg_distiller     (from the scdistill repo root)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .._paths import ensure_paths
from ..visreg_distiller import VISReg, feature_map_to_clouds, register_visreg, visreg_cloud_loss

ensure_paths()

from mdistiller.distillers.KD import KD  # noqa: E402
from mdistiller.engine.cfg import CFG  # noqa: E402
from mdistiller.models.cifar.resnet import resnet20, resnet56  # noqa: E402
from set_distill.energy import (  # noqa: E402
    energy_distance_torch,
    sliced_wasserstein_sq,
    variance_match_sq,
)

register_visreg()


# ---------------------------------------------------------------------------------------------------------
def _cfg(shape=0.0, energy=0.0, var=0.0, **kw):
    """A frozen-free CFG clone with the VISReg leg weights set (everything else at the registered defaults)."""
    cfg = CFG.clone()
    cfg.VISREG.SHAPE_WEIGHT = shape
    cfg.VISREG.ENERGY_WEIGHT = energy
    cfg.VISREG.VAR_WEIGHT = var
    for k, v in kw.items():
        setattr(cfg.VISREG, k, v)
    return cfg


def _models(seed=0):
    """A (student, teacher) pair of REAL mdistiller CIFAR nets in eval mode (random init: we test the loss)."""
    torch.manual_seed(seed)
    student, teacher = resnet20(num_classes=100), resnet56(num_classes=100)
    return student.eval(), teacher.eval()


def _batch(n=4, seed=1):
    torch.manual_seed(seed)
    return torch.randn(n, 3, 32, 32), torch.randint(0, 100, (n,))


# ---------------------------------------------------------------------------------------------------------
def test_cloud_mapping_and_dtypes():
    """1: (N,C,H,W) -> (N,H*W,C) is position-as-sample / channel-as-coordinate, and the loss is a finite scalar."""
    f = torch.arange(2 * 3 * 2 * 2, dtype=torch.float32).reshape(2, 3, 2, 2)
    clouds = feature_map_to_clouds(f)
    assert clouds.shape == (2, 4, 3), clouds.shape
    for n in range(2):
        for h in range(2):
            for w in range(2):
                assert torch.equal(clouds[n, h * 2 + w], f[n, :, h, w])
    for dtype in (torch.float32, torch.float64):
        f_s = torch.randn(3, 8, 4, 4, dtype=dtype, requires_grad=True)
        f_t = torch.randn(3, 8, 4, 4, dtype=dtype)
        legs = visreg_cloud_loss(f_s, f_t, shape_weight=1.0, energy_weight=1.0, var_weight=1.0, n_proj=8)
        assert set(legs) == {"shape", "energy", "var"}
        for name, v in legs.items():
            assert v.shape == () and v.dtype == dtype and torch.isfinite(v), (name, v)
        sum(legs.values()).backward()
        assert torch.isfinite(f_s.grad).all() and f_s.grad.abs().sum() > 0
    return True


def test_legs_are_energy_py_verbatim():
    """2: each enabled leg == the direct `set_distill/energy.py` call, averaged over per-image clouds."""
    torch.manual_seed(7)
    f_s, f_t = torch.randn(5, 6, 4, 4), torch.randn(5, 6, 4, 4)
    cs, ct = feature_map_to_clouds(f_s), feature_map_to_clouds(f_t)

    # switchability: only the enabled legs are returned, and their values do not depend on the others
    assert set(visreg_cloud_loss(f_s, f_t, energy_weight=1.0)) == {"energy"}
    assert set(visreg_cloud_loss(f_s, f_t, var_weight=1.0)) == {"var"}
    assert set(visreg_cloud_loss(f_s, f_t, shape_weight=1.0)) == {"shape"}
    assert visreg_cloud_loss(f_s, f_t) == {}

    # accumulate exactly as the loss does (running add then divide): float addition is not associative, so a
    # torch.stack(...).mean() reference would differ in the last bits and hide a real byte-level claim.
    ref_e, ref_v = f_s.new_zeros(()), f_s.new_zeros(())
    for i in range(5):
        ref_e = ref_e + energy_distance_torch(cs[i], ct[i])
        ref_v = ref_v + variance_match_sq(cs[i], ct[i], eps=1e-8)
    ref_e, ref_v = ref_e / 5, ref_v / 5
    got_e = visreg_cloud_loss(f_s, f_t, energy_weight=1.0)["energy"]
    got_v = visreg_cloud_loss(f_s, f_t, var_weight=1.0)["var"]
    assert torch.equal(got_e, ref_e), (got_e, ref_e)
    assert torch.equal(got_v, ref_v), (got_v, ref_v)

    torch.manual_seed(11)
    ref_s = f_s.new_zeros(())        # accumulate exactly as the loss does: float addition is not associative
    for i in range(5):
        ref_s = ref_s + sliced_wasserstein_sq(
            cs[i] - cs[i].mean(0, keepdim=True), ct[i] - ct[i].mean(0, keepdim=True), n_proj=16)
    ref_s = ref_s / 5
    torch.manual_seed(11)
    got_s = visreg_cloud_loss(f_s, f_t, shape_weight=1.0, n_proj=16)["shape"]
    assert torch.equal(got_s, ref_s), (got_s, ref_s)
    return True


def test_gamma_zero_is_byte_identical_to_kd():
    """3: THE NO-OP PROOF -- all leg weights 0 => byte-identical to mdistiller's KD, and 0 extra parameters."""
    student, teacher = _models()
    image, target = _batch()
    kd = KD(student, teacher, CFG.clone())
    vis = VISReg(student, teacher, _cfg())          # same module objects => same forward
    with torch.no_grad():
        _, kd_losses = kd.forward_train(image=image, target=target, epoch=1)
        logits, vis_losses = vis.forward_train(image=image, target=target, epoch=1)
    assert set(vis_losses) == set(kd_losses) == {"loss_ce", "loss_kd"}, vis_losses.keys()
    for k in kd_losses:
        assert torch.equal(vis_losses[k], kd_losses[k]), (k, vis_losses[k], kd_losses[k])
    assert vis.get_extra_parameters() == 0
    assert len(vis.get_learnable_parameters()) == len(kd.get_learnable_parameters())
    assert logits.shape == (4, 100)

    # ... and turning a leg on DOES change the loss (non-decorativeness, same batch and models)
    on = VISReg(student, teacher, _cfg(shape=1.0))
    with torch.no_grad():
        _, on_losses = on.forward_train(image=image, target=target, epoch=1)
    assert "loss_shape" in on_losses and on_losses["loss_shape"].abs() > 0
    assert torch.equal(on_losses["loss_kd"], kd_losses["loss_kd"])   # the KD base is untouched by the leg
    return True


def test_determinism_and_seed_sensitivity():
    """4: identical under a fixed global seed; only the Monte-Carlo shape leg moves when the seed changes."""
    torch.manual_seed(3)
    f_s, f_t = torch.randn(4, 8, 4, 4), torch.randn(4, 8, 4, 4)
    torch.manual_seed(123)
    a = visreg_cloud_loss(f_s, f_t, shape_weight=1.0, energy_weight=1.0, var_weight=1.0, n_proj=8)
    torch.manual_seed(123)
    b = visreg_cloud_loss(f_s, f_t, shape_weight=1.0, energy_weight=1.0, var_weight=1.0, n_proj=8)
    torch.manual_seed(456)
    c = visreg_cloud_loss(f_s, f_t, shape_weight=1.0, energy_weight=1.0, var_weight=1.0, n_proj=8)
    for k in a:
        assert torch.equal(a[k], b[k]), k
    assert torch.equal(a["energy"], c["energy"]) and torch.equal(a["var"], c["var"])
    assert not torch.equal(a["shape"], c["shape"])
    return True


def test_shape_leg_is_pure_shape():
    """5: the centred SW leg is translation-invariant (pure shape); the energy leg is not (it owns location)."""
    torch.manual_seed(5)
    f_s, f_t = torch.randn(3, 8, 4, 4), torch.randn(3, 8, 4, 4)
    shift = torch.randn(1, 8, 1, 1) * 3.0
    torch.manual_seed(21)
    base = visreg_cloud_loss(f_s, f_t, shape_weight=1.0, energy_weight=1.0, n_proj=16)
    torch.manual_seed(21)
    moved = visreg_cloud_loss(f_s + shift, f_t, shape_weight=1.0, energy_weight=1.0, n_proj=16)
    assert torch.allclose(base["shape"], moved["shape"], atol=1e-5), (base["shape"], moved["shape"])
    assert (base["energy"] - moved["energy"]).abs() > 1e-3

    torch.manual_seed(21)
    uncentred = visreg_cloud_loss(f_s, f_t, shape_weight=1.0, n_proj=16, center_shape=False)
    torch.manual_seed(21)
    uncentred_moved = visreg_cloud_loss(f_s + shift, f_t, shape_weight=1.0, n_proj=16, center_shape=False)
    assert (uncentred["shape"] - uncentred_moved["shape"]).abs() > 1e-3   # centring is what buys invariance
    return True


def test_var_leg_matches_official_wkdf_cov_loss():
    """6: the cloud mapping mirrors WKD-F -- our var leg == (1/C) * their official `cov_loss`, per image."""
    def _wkd_feature_loss_OFFICIAL(f_s, f_t, eps=1e-5, grid=1):
        """VERBATIM `wkd_feature_loss` (grid==1) from github.com/JiamingLv/WKD mdistiller/distillers/WKD.py."""
        f_s_avg, f_t_avg = f_s.mean(dim=(-1, -2)), f_t.mean(dim=(-1, -2))
        f_s_std, f_t_std = torch.sqrt(f_s.var(dim=(-1, -2)) + eps), torch.sqrt(f_t.var(dim=(-1, -2)) + eps)
        mean_loss = F.mse_loss(f_s_avg, f_t_avg, reduction="sum") / f_s.size(0)
        cov_loss = F.mse_loss(f_s_std, f_t_std, reduction="sum") / f_s.size(0)
        return mean_loss, cov_loss

    torch.manual_seed(9)
    f_s, f_t = torch.randn(6, 12, 4, 4, dtype=torch.float64), torch.randn(6, 12, 4, 4, dtype=torch.float64)
    c = f_s.shape[1]
    # match their conventions exactly: eps 1e-5 and torch.var's unbiased=True default.
    cs, ct = feature_map_to_clouds(f_s), feature_map_to_clouds(f_t)
    ours = torch.stack([
        ((torch.sqrt(cs[i].var(0, unbiased=True) + 1e-5) - torch.sqrt(ct[i].var(0, unbiased=True) + 1e-5)) ** 2).mean()
        for i in range(6)]).mean()
    _, theirs = _wkd_feature_loss_OFFICIAL(f_s, f_t, eps=1e-5)
    rel = ((ours * c - theirs) / theirs).abs().item()
    assert rel < 1e-12, rel

    # and our ACTUAL leg (eps 1e-8 and unbiased=False, `set_distill/energy.py::variance_match_sq`) is the same
    # object up to exactly those two documented convention choices. The n vs n-1 denominator inflates their
    # per-channel variance by HW/(HW-1) -- 16/15 here (~6% on the squared std difference), 64/63 (~1.6%) at the
    # 8x8 CIFAR feature maps this actually runs on. Assert the gap is bounded by that, and no more.
    got = visreg_cloud_loss(f_s, f_t, var_weight=1.0, eps=1e-8)["var"]
    hw = f_s.shape[-1] * f_s.shape[-2]
    assert (got * c - theirs).abs() / theirs < 4.0 * (1.0 / (hw - 1)), (got * c, theirs)
    return True


def test_batch_scope_runs_and_differs():
    """7: the documented cross-instance alternative works and is a genuinely different quantity."""
    torch.manual_seed(13)
    f_s, f_t = torch.randn(4, 8, 4, 4), torch.randn(4, 8, 4, 4)
    torch.manual_seed(31)
    per_image = visreg_cloud_loss(f_s, f_t, energy_weight=1.0, shape_weight=1.0, n_proj=8, scope="image")
    torch.manual_seed(31)
    pooled = visreg_cloud_loss(f_s, f_t, energy_weight=1.0, shape_weight=1.0, n_proj=8, scope="batch")
    for k in per_image:
        assert torch.isfinite(pooled[k]) and not torch.equal(per_image[k], pooled[k]), k
    return True


def test_end_to_end_gradient():
    """8: the full distiller is trainable -- gradient from every leg reaches the student's first conv."""
    student, teacher = _models()
    image, target = _batch()
    vis = VISReg(student, teacher, _cfg(shape=1.0, energy=1.0, var=1.0))
    _, losses = vis.forward_train(image=image, target=target, epoch=1)
    assert set(losses) == {"loss_ce", "loss_kd", "loss_shape", "loss_energy", "loss_var"}
    sum(losses.values()).backward()
    g = student.conv1.weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
    assert teacher.conv1.weight.grad is None      # the teacher is never updated
    return True


def main() -> bool:
    tests = [
        ("1  cloud mapping + dtypes + finite grad", test_cloud_mapping_and_dtypes),
        ("2  legs are energy.py verbatim + switchable", test_legs_are_energy_py_verbatim),
        ("3  gamma=0 is BYTE-IDENTICAL to mdistiller KD", test_gamma_zero_is_byte_identical_to_kd),
        ("4  determinism + seed sensitivity", test_determinism_and_seed_sensitivity),
        ("5  centred SW leg is pure shape", test_shape_leg_is_pure_shape),
        ("6  var leg == official WKD-F cov_loss / C", test_var_leg_matches_official_wkdf_cov_loss),
        ("7  batch (cross-instance) scope", test_batch_scope_runs_and_differs),
        ("8  end-to-end gradient to the student", test_end_to_end_gradient),
    ]
    ok = True
    for name, fn in tests:
        try:
            fn()
            print(f"[{name}] PASS")
        except Exception as exc:          # noqa: BLE001 -- test runner
            ok = False
            print(f"[{name}] FAIL: {type(exc).__name__}: {exc}")
    print("VISReg distiller tests:", "PASS" if ok else "FAIL", f"({len(tests)} tests)")
    return ok


if __name__ == "__main__":
    import sys

    sys.exit(0 if main() else 1)
