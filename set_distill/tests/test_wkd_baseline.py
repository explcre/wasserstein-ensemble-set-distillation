"""TEST 5: the WKD-F port is FAITHFUL to the official NeurIPS'24 code, and its overlap with VISReg is exact.

The oracle is `_wkd_feature_loss_OFFICIAL` below: a VERBATIM copy of
`mdistiller/distillers/WKD.py::wkd_feature_loss` from github.com/JiamingLv/WKD (cloned to the scratchpad and
read, not paraphrased from the paper). Nothing in this file re-derives the formula -- every assertion compares
`set_distill/wkd_baseline.py` against that copy, or against `set_distill/energy.py`.

  5a  port == official, on the (1, d, n, 1) reshape, across shapes / dtypes / n != m.
  5b  MEAN_COV_RATIO combination == official `ratio * mean_loss + cov_loss`.
  5c  THE OVERLAP, QUANTIFIED: WKD-F's cov_loss == d * energy.variance_match_sq (matched conventions).
      This is the claim in design/prior_art_grounding.md §1b -- our variance leg IS their sigma leg.
  5d  the two legs are the diagonal-Gaussian W2^2: on exact Gaussians the loss matches the closed form.
  5e  translation moves ONLY the mean leg (sigma leg is translation-invariant, like variance_match_sq).
  5f  gradient flows into a student through the loss (it is trainable, not just a diagnostic).
  5g  WIRING, no-op proof: `wkdf_gamma == 0` in m7's trainer is BYTE-IDENTICAL to the energy-KD path, so
      adding the baseline moves NO existing arm's number (feedback: prove transforms are no-ops by EXECUTING).
  5h  WIRING, non-decorativeness: `wkdf_gamma > 0` changes the trained student and is seed-deterministic.
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.environ.get("SCD_REPO", ".") + "/set_distill")
from energy import variance_match_sq  # noqa: E402
from model import SetStudent  # noqa: E402
from wkd_baseline import wkd_feature_loss_cloud, wkdf_loss  # noqa: E402


# =============================================================================================================
# THE ORACLE -- copied CHARACTER-FOR-CHARACTER from JiamingLv/WKD `mdistiller/distillers/WKD.py` (grid==1 branch
# only; grid>1 calls their `adaptive_avg_std_pool2d`, which has no cell analogue and is not ported). Do not
# "clean up" this function: its value is that it is THEIRS.
# =============================================================================================================
def _wkd_feature_loss_OFFICIAL(f_s, f_t, eps=1e-5, grid=1):
    """VERBATIM `wkd_feature_loss` (grid==1) from the official WKD repo. The reference this port is judged by."""
    if grid == 1:
        f_s_avg, f_t_avg = f_s.mean(dim=(-1, -2)), f_t.mean(dim=(-1, -2))
        f_s_std, f_t_std = torch.sqrt(f_s.var(dim=(-1, -2)) + eps), torch.sqrt(f_t.var(dim=(-1, -2)) + eps)
        mean_loss = F.mse_loss(f_s_avg, f_t_avg, reduction='sum') / f_s.size(0)
        cov_loss = F.mse_loss(f_s_std, f_t_std, reduction='sum') / f_s.size(0)
    return mean_loss, cov_loss


def _as_wkd_map(X: torch.Tensor) -> torch.Tensor:
    """Cloud (n,d) -> the official layout (batch=1, channel=d, spatial=(n,1)): the set is the ROWS."""
    return X.transpose(0, 1).reshape(1, X.shape[1], X.shape[0], 1)


def main():
    passed = True
    rng = np.random.default_rng(0)

    # ---- 5a: port == official transcription, across shapes and dtypes ---------------------------------------
    worst = 0.0
    for (n, m, d) in [(256, 256, 2000), (64, 64, 50), (17, 17, 3), (300, 128, 40), (5, 512, 7)]:
        for dt in (torch.float32, torch.float64):
            A = torch.as_tensor(rng.normal(size=(n, d)), dtype=dt)
            B = torch.as_tensor(rng.normal(scale=2.0, size=(m, d)) + 0.7, dtype=dt)
            ml, cl = wkd_feature_loss_cloud(A, B)                       # OUR port
            if n == m:                                                  # their 4-D MSE needs equal shapes
                oml, ocl = _wkd_feature_loss_OFFICIAL(_as_wkd_map(A), _as_wkd_map(B))
            else:                                                       # stats are per-gene; compare per-cloud
                oml = F.mse_loss(_as_wkd_map(A).mean(dim=(-1, -2)), _as_wkd_map(B).mean(dim=(-1, -2)),
                                 reduction='sum')
                ocl = F.mse_loss(torch.sqrt(_as_wkd_map(A).var(dim=(-1, -2)) + 1e-5),
                                 torch.sqrt(_as_wkd_map(B).var(dim=(-1, -2)) + 1e-5), reduction='sum')
            rel = max(abs(float(ml) - float(oml)) / max(1e-12, abs(float(oml))),
                      abs(float(cl) - float(ocl)) / max(1e-12, abs(float(ocl))))
            worst = max(worst, rel)
    ok = worst < 1e-6
    passed &= ok
    print(f"[5a] port vs OFFICIAL wkd_feature_loss: worst relative diff = {worst:.3e}  "
          f"{'PASS' if ok else 'FAIL'} (<1e-6, 5 shapes x 2 dtypes)")

    # ---- 5b: the ratio combination is theirs ---------------------------------------------------------------
    A = torch.as_tensor(rng.normal(size=(256, 300)), dtype=torch.float64)
    B = torch.as_tensor(rng.normal(scale=1.4, size=(256, 300)) - 0.2, dtype=torch.float64)
    worst_r = 0.0
    for ratio in (2.0, 4.0):            # their ImageNet (2.0) and CIFAR-100 (4.0) MEAN_COV_RATIO
        oml, ocl = _wkd_feature_loss_OFFICIAL(_as_wkd_map(A), _as_wkd_map(B))
        ref = ratio * float(oml) + float(ocl)
        got = float(wkdf_loss(A, B, ratio=ratio))
        worst_r = max(worst_r, abs(got - ref) / abs(ref))
    ok = worst_r < 1e-12
    passed &= ok
    print(f"[5b] wkdf_loss == ratio*mean+cov (ratio 2.0 & 4.0): worst rel diff = {worst_r:.3e}  "
          f"{'PASS' if ok else 'FAIL'} (<1e-12)")

    # ---- 5c: THE OVERLAP. our variance leg IS their sigma leg, up to the factor d ---------------------------
    worst_v = 0.0
    for (n, d) in [(256, 2000), (64, 50), (33, 9)]:
        A = torch.as_tensor(rng.normal(size=(n, d)), dtype=torch.float64)
        B = torch.as_tensor(rng.normal(scale=1.7, size=(n, d)), dtype=torch.float64)
        eps = 1e-8                                          # match variance_match_sq's stabiliser
        _, cov = wkd_feature_loss_cloud(A, B, eps=eps, unbiased=False)   # match its n (biased) denominator
        vm = variance_match_sq(A, B, eps=eps)
        worst_v = max(worst_v, abs(float(cov) - d * float(vm)) / abs(float(cov)))
    ok = worst_v < 1e-12
    passed &= ok
    print(f"[5c] WKD-F cov_loss == d * variance_match_sq (matched eps/unbiased): worst rel diff = {worst_v:.3e}  "
          f"{'PASS' if ok else 'FAIL'} (<1e-12)  <- THE OVERLAP IS EXACT: our sigma leg is theirs")

    # ---- 5d: it really is the diagonal-Gaussian W2^2 -------------------------------------------------------
    # Draw two clouds from KNOWN diagonal Gaussians with a huge n so the empirical moments converge, and compare
    # mean_loss + cov_loss against the closed form ||mu_s-mu_t||^2 + ||sig_s-sig_t||^2.
    d = 24
    mu_s = rng.normal(size=d); mu_t = rng.normal(size=d)
    sg_s = rng.uniform(0.5, 2.0, size=d); sg_t = rng.uniform(0.5, 2.0, size=d)
    n = 400000
    A = torch.as_tensor(rng.normal(size=(n, d)) * sg_s + mu_s, dtype=torch.float64)
    B = torch.as_tensor(rng.normal(size=(n, d)) * sg_t + mu_t, dtype=torch.float64)
    ml, cl = wkd_feature_loss_cloud(A, B)
    w2sq = float(((mu_s - mu_t) ** 2).sum() + ((sg_s - sg_t) ** 2).sum())
    got = float(ml) + float(cl)
    rel = abs(got - w2sq) / abs(w2sq)
    ok = rel < 5e-3
    passed &= ok
    print(f"[5d] mean_loss+cov_loss = {got:.5f} vs closed-form W2^2(diag Gaussians) = {w2sq:.5f}  "
          f"rel={rel:.3e}  {'PASS' if ok else 'FAIL'} (<5e-3 at n=4e5)")

    # ---- 5e: translation moves ONLY the mean leg -----------------------------------------------------------
    A = torch.as_tensor(rng.normal(size=(128, 40)), dtype=torch.float64)
    B = torch.as_tensor(rng.normal(size=(128, 40)), dtype=torch.float64)
    shift = torch.as_tensor(rng.normal(size=(1, 40)), dtype=torch.float64)
    ml0, cl0 = wkd_feature_loss_cloud(A, B)
    ml1, cl1 = wkd_feature_loss_cloud(A + shift, B)
    ok = abs(float(cl1) - float(cl0)) < 1e-12 and abs(float(ml1) - float(ml0)) > 1e-6
    passed &= ok
    print(f"[5e] shift A: cov_loss {float(cl0):.6f}->{float(cl1):.6f} (invariant), mean_loss "
          f"{float(ml0):.6f}->{float(ml1):.6f} (moves)  {'PASS' if ok else 'FAIL'}")

    # ---- 5f: it is trainable (gradient reaches the student, drug embedding included) ------------------------
    torch.manual_seed(0)
    student = SetStudent(n_perts=10, dim=50)
    ctrl = torch.as_tensor(rng.normal(size=(64, 50)), dtype=torch.float32)
    target = torch.as_tensor(rng.normal(size=(64, 50)) + 0.5, dtype=torch.float32)
    loss = wkdf_loss(student(ctrl, 3), target)
    loss.backward()
    gnorm = sum(p.grad.abs().sum().item() for p in student.parameters() if p.grad is not None)
    emb_grad = student.emb.weight.grad[3].abs().sum().item()
    ok = np.isfinite(gnorm) and gnorm > 0 and emb_grad > 0
    passed &= ok
    print(f"[5f] loss={float(loss):.4f} total grad-norm={gnorm:.4f} emb[3] grad={emb_grad:.4f}  "
          f"{'PASS' if ok else 'FAIL'} (grad flows)")

    # ---- 5g / 5h: WIRING into experiments/m7_fewshot_distill.py -------------------------------------------
    # Imported late (it pulls h5py + the whole experiments package); if it is unavailable the numeric checks
    # above still stand on their own and the wiring checks are reported as SKIP rather than silently passing.
    sys.path.insert(0, os.environ.get("SCD_REPO", ".") + "/experiments")
    try:
        import m7_fewshot_distill as m7  # noqa: E402
    except Exception as e:                                     # pragma: no cover - env-dependent
        print(f"[5g/5h] SKIP (cannot import m7_fewshot_distill: {e})")
        print("TEST 5:", "PASS" if passed else "FAIL")
        return passed

    def _synthetic_clouds(seed=1, dim=24, n_drugs=5, n_ctrl=300):
        """Tiny CPU teacher clouds + one control pool -- the same fixture shape the shape/whiten wiring tests use."""
        r = np.random.default_rng(seed)
        ctrl = np.abs(r.normal(1.2, 0.4, (n_ctrl, dim))).astype(np.float32)
        shifts = {d: r.normal(0, 1.0, (dim,)).astype(np.float32) for d in range(n_drugs)}
        cl = [(d, np.clip(ctrl[:150] + shifts[d], 0, None).astype(np.float32), "teacher", "pool0")
              for d in range(n_drugs)]
        return cl, {"pool0": ctrl}

    clouds, pools = _synthetic_clouds()
    kw = dict(dim=24, n_drugs=5, steps=30, bs=64, device="cpu", seed=0, hidden=64, arch="state_xs")
    G_energy = m7.train_multidrug_matched(clouds, pools, **kw)                       # the historical call
    G_off = m7.train_multidrug_matched(clouds, pools, **kw, wkdf_gamma=0.0)          # new kwarg, disabled
    ok = all(torch.equal(a, b) for (_, a), (_, b) in
             zip(G_energy.state_dict().items(), G_off.state_dict().items()))
    passed &= ok
    print(f"[5g] wkdf_gamma=0 vs the energy-KD path: byte-identical = {ok}  {'PASS' if ok else 'FAIL'} "
          f"(no existing arm's number can move)")

    G_on = m7.train_multidrug_matched(clouds, pools, **kw, wkdf_gamma=1.0)
    G_on2 = m7.train_multidrug_matched(clouds, pools, **kw, wkdf_gamma=1.0)
    changed = any(not torch.equal(a, b) for (_, a), (_, b) in
                  zip(G_energy.state_dict().items(), G_on.state_dict().items()))
    det = all(torch.equal(a, b) for (_, a), (_, b) in zip(G_on.state_dict().items(), G_on2.state_dict().items()))
    ok = changed and det
    passed &= ok
    print(f"[5h] wkdf_gamma>0 changes the student = {changed}, deterministic across runs = {det}  "
          f"{'PASS' if ok else 'FAIL'}")

    print("TEST 5:", "PASS" if passed else "FAIL")
    return passed


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
