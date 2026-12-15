"""Test 1: the differentiable torch energy distance is correct.

  1a. matches the numpy eval-side metrics.energy_distance to <1e-4 on the same inputs,
  1b. is (numerically) 0 for two identical sets,
  1c. gradient flows to student parameters through the loss.
"""
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.environ.get("SCD_REPO", ".") + "/set_distill")
sys.path.insert(0, os.environ.get("SCD_REPO", ".") + "/experiments")
from energy import energy_distance_torch  # noqa: E402
import metrics  # noqa: E402
from model import SetStudent  # noqa: E402


def main():
    rng = np.random.default_rng(0)
    passed = True

    # 1a: numpy vs torch agreement
    A = rng.normal(size=(140, 50)).astype(np.float32)
    B = (rng.normal(size=(110, 50)) + 0.3).astype(np.float32)
    e_np = metrics.energy_distance(A, B)
    e_t = float(energy_distance_torch(torch.from_numpy(A).double(),
                                      torch.from_numpy(B).double()))
    diff = abs(e_np - e_t)
    ok = diff < 1e-4
    passed &= ok
    print(f"[1a] numpy={e_np:.6f} torch={e_t:.6f} |diff|={diff:.2e}  "
          f"{'PASS' if ok else 'FAIL'} (<1e-4)")

    # 1b: identical sets -> ~0
    e_id = float(energy_distance_torch(torch.from_numpy(A).double(),
                                       torch.from_numpy(A).double()))
    ok = abs(e_id) < 1e-6
    passed &= ok
    print(f"[1b] energy(A,A)={e_id:.2e}  {'PASS' if ok else 'FAIL'} (~0)")

    # 1c: gradient flows to student params
    torch.manual_seed(0)
    student = SetStudent(n_perts=10, dim=50)
    ctrl = torch.from_numpy(rng.normal(size=(64, 50)).astype(np.float32))
    target = torch.from_numpy(rng.normal(size=(64, 50)).astype(np.float32))
    loss = energy_distance_torch(student(ctrl, 3), target)
    loss.backward()
    gnorm = sum(p.grad.abs().sum().item() for p in student.parameters()
                if p.grad is not None)
    emb_grad = student.emb.weight.grad[3].abs().sum().item()
    ok = gnorm > 0 and emb_grad > 0
    passed &= ok
    print(f"[1c] total grad-norm={gnorm:.4f} emb[3] grad={emb_grad:.4f}  "
          f"{'PASS' if ok else 'FAIL'} (grad flows)")

    print("TEST 1:", "PASS" if passed else "FAIL")
    return passed


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
