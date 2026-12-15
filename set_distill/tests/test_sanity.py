"""Test 2: sanity gap.

A BAD predictor's energy-to-teacher must be >> energy_floor (teacher-vs-teacher-split), i.e.
sit far above the irreducible floor -- otherwise the metric could not tell a good student from
a bad one. We check two natural bad predictors:
  * untrained student   (small-init residual -> ~predict-control),
  * scrambled teacher   (a DIFFERENT perturbation's teacher cloud -- clearly wrong law),
  * pure-random Gaussian cloud at the latent scale (grossly wrong).
"""
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.environ.get("SCD_REPO", ".") + "/set_distill")
sys.path.insert(0, os.environ.get("SCD_REPO", ".") + "/experiments")
from data import SetData  # noqa: E402
from model import SetStudent  # noqa: E402
import metrics  # noqa: E402


def main():
    data = SetData()
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    student = SetStudent(n_perts=len(data.names), dim=data.dim)
    scale = data.ctrl_lat.std(0, keepdims=True)  # per-dim latent scale

    floors, unt, scr, rnd = [], [], [], []
    hold = data.holdout[:15]
    for i, name in enumerate(hold):
        teach = data.teacher(name)
        floors.append(metrics.energy_floor(teach))
        k = min(256, len(teach))
        ctrl = torch.from_numpy(data.sample_controls(k, rng))
        with torch.no_grad():
            pred = student(ctrl, data.name2idx[name]).numpy()
        unt.append(metrics.energy_distance(pred, teach))
        other = data.teacher(hold[(i + 7) % len(hold)])  # a different pert's cloud
        scr.append(metrics.energy_distance(other[:k], teach))
        rnd.append(metrics.energy_distance(
            rng.normal(size=(k, data.dim)).astype(np.float32) * scale, teach))
    floor = float(np.mean(floors))
    print(f"[2] mean energy_floor         = {floor:.5f}")
    ok = True
    for label, arr in [("untrained student", unt), ("scrambled teacher", scr),
                       ("random gaussian  ", rnd)]:
        m = float(np.mean(arr)); r = m / max(floor, 1e-9)
        ok &= m > 3.0 * floor
        print(f"[2] energy({label},tch) = {m:.5f}  ({r:.1f}x floor)")
    print("TEST 2:", "PASS" if ok else "FAIL", "(bad predictors >> floor, >3x)")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
