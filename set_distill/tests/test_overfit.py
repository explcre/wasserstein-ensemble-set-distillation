"""Test 3: overfit / learnability.

Train the student on just 1-2 perturbations and confirm the energy-to-teacher on those SAME
perturbations is driven DOWN toward the teacher-split floor. This isolates optimization
(can energy distillation learn at all?) from generalization (test 4).
"""
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.environ.get("SCD_REPO", ".") + "/set_distill")
sys.path.insert(0, os.environ.get("SCD_REPO", ".") + "/experiments")
from data import SetData  # noqa: E402
from train import make_student, train  # noqa: E402
import metrics  # noqa: E402


def energy_to_teacher(data, student, name, k=256, seed=0):
    rng = np.random.default_rng(seed)
    ctrl = torch.from_numpy(data.sample_controls(min(k, len(data.teacher(name))), rng))
    with torch.no_grad():
        pred = student(ctrl, data.name2idx[name]).numpy()
    return metrics.energy_distance(pred, data.teacher(name))


def main():
    data = SetData()
    perts = data.train[:2]
    student = make_student(data, seed=0)

    before = {p: energy_to_teacher(data, student, p) for p in perts}
    floor = {p: metrics.energy_floor(data.teacher(p)) for p in perts}
    print("[3] overfitting perturbations:", perts)
    log = train(data, student, steps=3000, k=128, lr=2e-3, perts=perts,
                log_every=500, verbose=True)
    after = {p: energy_to_teacher(data, student, p) for p in perts}

    ok = True
    for p in perts:
        drop = (before[p] - after[p]) / max(before[p], 1e-9)
        near = after[p] < 3.0 * floor[p]
        ok &= (after[p] < before[p]) and near
        print(f"    {p:10s} before={before[p]:.4f} after={after[p]:.4f} "
              f"floor={floor[p]:.4f}  drop={drop*100:.0f}%  within3xfloor={near}")
    print("[3] loss curve:", [f"{s}:{m:.4f}" for s, m in log["curve"]])
    print("TEST 3:", "PASS" if ok else "FAIL", "(energy driven toward floor)")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
