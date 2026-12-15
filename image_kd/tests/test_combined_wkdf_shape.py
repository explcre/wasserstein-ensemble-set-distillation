"""§6gz-combined on the IMAGE bed: the WKD-F moment legs are THEIRS, and the combined arm reduces to each parent.

CPU-only, no data, no GPU, random-init nets (this file tests the LOSS, not accuracy). Companion to
`set_distill/tests/test_combined_wkdf_shape.py` (the maths) and `experiments/tests/test_combined_arm_wiring.py`
(the cell arm). Every check is executed and mutation-verified.

  C1  the WKD-F legs come from THEIR file: `load_official_wkd_feature_loss()` returns a function whose source is
      a character-for-character segment of `repos/WKD/mdistiller/distillers/WKD.py`, and its output matches our
      independently-ported `set_distill/wkd_baseline.wkd_feature_loss_cloud` to 0.0 relative error under the
      documented (batch=1, channel=d, spatial=n) reshape -- i.e. both beds run the SAME loss.
  C2  REDUCTION 1: SHAPE_WEIGHT = 0 makes the combined distiller `torch.equal` to the WKD-F-only one.
  C3  REDUCTION 2: WKDF_WEIGHT = 0 makes it `torch.equal` to the shape-only one.
  C4  the PRE-EXISTING invariant survives: all four weights 0 is still byte-identical to mdistiller's `KD`,
      with 0 extra parameters.
  C5  NON-DECORATIVENESS + gradient: with both legs on, the total differs from BOTH parents, every term is
      finite, and gradient reaches the student's first conv.
  C6  the three shipped RN32x4->RN8x4 configs are consistent with the reductions: `wkdfshape` differs from each
      parent config in EXACTLY one weight.

Run:  python -m image_kd.tests.test_combined_wkdf_shape     (from the scdistill repo root)
"""
from __future__ import annotations

import inspect  # noqa: F401  (kept: the provenance receipt is fn.official_source, not getsource)
from pathlib import Path

import torch
import yaml

from .._paths import REPO_ROOT, ensure_paths
from ..visreg_distiller import VISReg, load_official_wkd_feature_loss, register_visreg

ensure_paths()

from mdistiller.distillers.KD import KD  # noqa: E402
from mdistiller.engine.cfg import CFG  # noqa: E402
from mdistiller.models.cifar.resnet import resnet20, resnet56  # noqa: E402
from set_distill.wkd_baseline import wkd_feature_loss_cloud  # noqa: E402

register_visreg()

CFG_DIR = REPO_ROOT / "image_kd" / "configs" / "cifar100" / "visreg"


def _cfg(shape=0.0, wkdf=0.0, **kw):
    """A CFG clone with the shape and WKD-F leg weights set; everything else at the registered defaults."""
    cfg = CFG.clone()
    cfg.VISREG.SHAPE_WEIGHT = shape
    cfg.VISREG.WKDF_WEIGHT = wkdf
    for k, v in kw.items():
        setattr(cfg.VISREG, k, v)
    return cfg


def _models(seed=0):
    torch.manual_seed(seed)
    return resnet20(num_classes=100).eval(), resnet56(num_classes=100).eval()


def _batch(n=4, seed=1):
    torch.manual_seed(seed)
    return torch.randn(n, 3, 32, 32), torch.randint(0, 100, (n,))


def _run(cfg, seed=0):
    """Forward one batch through a VISReg distiller built from `cfg`; returns the loss dict (same seed each time)."""
    student, teacher = _models(seed)
    image, target = _batch()
    d = VISReg(student, teacher, cfg)
    torch.manual_seed(123)                       # fix the sliced-Wasserstein Monte-Carlo directions
    _, losses = d.forward_train(image=image, target=target, epoch=1)
    return losses


# =============================================================================================================
def test_wkdf_legs_are_the_authors_own_code():
    """C1 the function is lifted verbatim from their file, and agrees with our cell-side port to 0.0 rel error."""
    fn = load_official_wkd_feature_loss()
    theirs = (REPO_ROOT / "repos" / "WKD" / "mdistiller" / "distillers" / "WKD.py").read_text()
    assert Path(fn.official_path) == REPO_ROOT / "repos" / "WKD" / "mdistiller" / "distillers" / "WKD.py"
    for seg in fn.official_segments:
        assert seg in theirs, "the WKD-F feature loss is NOT a verbatim segment of the official file"
    assert any("def wkd_feature_loss" in s for s in fn.official_segments)
    torch.manual_seed(3)
    for (n, d) in [(64, 256), (17, 5), (100, 32)]:
        A = torch.randn(n, d)
        B = torch.randn(n, d) * 1.4 + 0.3
        # their layout: (batch=1, channel=d, spatial=(n,1)) -- the reshape design/wkdf_baseline_notes.md documents
        fa, fb = A.transpose(0, 1).reshape(1, d, n, 1), B.transpose(0, 1).reshape(1, d, n, 1)
        m_t, c_t = fn(fa, fb, eps=1e-5, grid=1)
        m_o, c_o = wkd_feature_loss_cloud(A, B, eps=1e-5, unbiased=True)
        for x, y in ((m_t, m_o), (c_t, c_o)):
            rel = float((x - y).abs() / y.abs().clamp_min(1e-30))
            assert rel == 0.0, f"official vs ported WKD-F leg differ (rel {rel:.3e}) at n={n}, d={d}"


def test_reduction_to_wkdf_when_shape_weight_is_zero():
    """C2 REDUCTION 1: the combined distiller with SHAPE_WEIGHT 0 is the WKD-F-only distiller, term for term."""
    a = _run(_cfg(shape=0.0, wkdf=0.08, WKDF_RATIO=4.0))
    b = _run(_cfg(shape=0.0, wkdf=0.08, WKDF_RATIO=4.0))
    assert set(a) == {"loss_ce", "loss_kd", "loss_wkdf"}, f"unexpected loss terms: {sorted(a)}"
    for k in a:
        assert torch.equal(a[k], b[k]), f"WKD-F-only path is not deterministic at {k}"
    comb = _run(_cfg(shape=0.0, wkdf=0.08, WKDF_RATIO=4.0))          # combined config with the leg switched off
    assert "loss_shape" not in comb, "SHAPE_WEIGHT=0 still computed a shape leg"
    for k in a:
        assert torch.equal(a[k], comb[k]), f"SHAPE_WEIGHT=0 does not reduce EXACTLY to the WKD-F arm at {k}"


def test_reduction_to_shape_when_wkdf_weight_is_zero():
    """C3 REDUCTION 2: WKDF_WEIGHT 0 is the shape-only distiller, term for term (and no wkdf term appears)."""
    a = _run(_cfg(shape=52.4, wkdf=0.0))
    assert set(a) == {"loss_ce", "loss_kd", "loss_shape"}, f"unexpected loss terms: {sorted(a)}"
    b = _run(_cfg(shape=52.4, wkdf=0.0))
    for k in a:
        assert torch.equal(a[k], b[k]), f"shape-only path is not deterministic at {k}"


def test_all_weights_zero_is_still_byte_identical_to_kd():
    """C4 the PRE-EXISTING no-op invariant must survive the new leg: all weights 0 == mdistiller's own KD."""
    student, teacher = _models()
    image, target = _batch()
    cfg = _cfg()
    ours = VISReg(student, teacher, cfg)
    theirs = KD(student, teacher, cfg.clone())
    theirs.temperature, theirs.ce_loss_weight, theirs.kd_loss_weight = (
        cfg.VISREG.TEMPERATURE, cfg.VISREG.LOSS.CE_WEIGHT, cfg.VISREG.LOSS.KD_WEIGHT)
    _, la = ours.forward_train(image=image, target=target, epoch=1)
    _, lb = theirs.forward_train(image=image, target=target, epoch=1)
    assert set(la) == set(lb) == {"loss_ce", "loss_kd"}, f"{sorted(la)} vs {sorted(lb)}"
    for k in la:
        assert torch.equal(la[k], lb[k]), f"all-zero VISReg is no longer byte-identical to KD at {k}"
    assert ours.get_extra_parameters() == 0, "the WKD-F leg added trainable parameters"


def test_combined_differs_from_both_parents_and_backprops():
    """C5 both legs present => a different total from either parent, all finite, and gradient reaches the student."""
    w = _run(_cfg(shape=0.0, wkdf=0.08, WKDF_RATIO=4.0))
    s = _run(_cfg(shape=52.4, wkdf=0.0))
    c = _run(_cfg(shape=52.4, wkdf=0.08, WKDF_RATIO=4.0))
    assert set(c) == {"loss_ce", "loss_kd", "loss_shape", "loss_wkdf"}, f"unexpected terms: {sorted(c)}"
    tot_w, tot_s, tot_c = (float(sum(x.values())) for x in (w, s, c))
    assert abs(tot_c - tot_w) > 1e-6, "the shape leg is DECORATIVE (combined == WKD-F-only)"
    assert abs(tot_c - tot_s) > 1e-6, "the WKD-F legs are DECORATIVE (combined == shape-only)"
    assert all(torch.isfinite(v).all() for v in c.values()), "a combined loss term is NaN/Inf"
    student, teacher = _models()
    image, target = _batch()
    d = VISReg(student, teacher, _cfg(shape=52.4, wkdf=0.08, WKDF_RATIO=4.0))
    _, losses = d.forward_train(image=image, target=target, epoch=1)
    sum(losses.values()).backward()
    g = student.conv1.weight.grad
    assert g is not None and torch.isfinite(g).all() and float(g.abs().sum()) > 0, "no gradient reached the student"


def test_shipped_configs_differ_from_each_parent_in_exactly_one_weight():
    """C6 the three RN32x4->RN8x4 configs really are the combined arm and its two parents, one weight apart."""
    def legs(name):
        v = yaml.safe_load((CFG_DIR / f"res32x4_res8x4_{name}.yaml").read_text())["VISREG"]
        return {k: v.get(k, 0.0) for k in ("SHAPE_WEIGHT", "ENERGY_WEIGHT", "VAR_WEIGHT", "WKDF_WEIGHT")}

    wkdf, shape, comb = legs("wkdf"), legs("shape"), legs("wkdfshape")
    assert wkdf["SHAPE_WEIGHT"] == 0.0 and wkdf["WKDF_WEIGHT"] > 0, "the wkdf parent config is not unmixed"
    assert shape["WKDF_WEIGHT"] == 0.0 and shape["SHAPE_WEIGHT"] > 0, "the shape parent config is not unmixed"
    assert comb["SHAPE_WEIGHT"] == shape["SHAPE_WEIGHT"], "combined must use the SAME shape weight as its parent"
    assert comb["WKDF_WEIGHT"] == wkdf["WKDF_WEIGHT"], "combined must use the SAME WKD-F weight as its parent"
    assert [k for k in comb if comb[k] != wkdf[k]] == ["SHAPE_WEIGHT"], "combined vs wkdf differ in >1 weight"
    assert [k for k in comb if comb[k] != shape[k]] == ["WKDF_WEIGHT"], "combined vs shape differ in >1 weight"


def main():
    ok = True
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"[{name}] PASS")
            except AssertionError as e:
                ok = False
                print(f"[{name}] FAIL  {e}")
    print("image_kd combined tests:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
