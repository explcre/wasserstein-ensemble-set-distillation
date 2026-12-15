"""Evaluation: energy-to-teacher and distance-to-real on held-out perturbations.

For a set of perturbations, compares three predictors against BOTH the STATE teacher's
predicted cloud and the ground-truth real cloud, using the eval-side (numpy) metrics:

  * student        : distilled conditional set model
  * predict-control: identity -- output the control latents unchanged
  * untrained      : a fresh (unoptimized) student

Each number is the mean over perturbations; energy_floor is the irreducible true-vs-true
(teacher-split) energy at this sample size -- the best any predictor can reach.
"""
from __future__ import annotations
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.environ.get("SCD_REPO", ".") + "/experiments")
import metrics  # noqa: E402


def _student_set(student, data, name, k, rng):
    """Sample the student's predicted set for a perturbation (k control cells)."""
    ctrl = torch.from_numpy(data.sample_controls(k, rng))
    student.eval()
    with torch.no_grad():
        return student(ctrl, data.name2idx[name]).cpu().numpy()


def evaluate(data, student, perts, k: int = 256, seed: int = 0) -> dict:
    """Return per-predictor mean energy-to-teacher, energy-to-real, mean_l2-to-real, C2ST.

    Also reports the mean teacher-split energy floor across the perturbations.
    """
    rng = np.random.default_rng(seed)
    rows = {p: {} for p in ["student", "predict_control", "untrained"]}
    from model import SetStudent
    torch.manual_seed(12345)
    untrained = SetStudent(n_perts=len(data.names), dim=data.dim)

    floors, agg = [], {p: {"e_teacher": [], "e_real": [], "l2_real": [],
                           "c2st_teacher": []} for p in rows}
    for name in perts:
        teach = data.teacher(name)
        real = data.real(name)
        ksz = min(k, len(teach))
        floors.append(metrics.energy_floor(teach))
        preds = {
            "student": _student_set(student, data, name, ksz, rng),
            "predict_control": data.sample_controls(ksz, rng),
            "untrained": _student_set(untrained, data, name, ksz, rng),
        }
        for p, X in preds.items():
            agg[p]["e_teacher"].append(metrics.energy_distance(X, teach))
            agg[p]["e_real"].append(metrics.energy_distance(X, real))
            agg[p]["l2_real"].append(metrics.mean_l2(X, real))
            agg[p]["c2st_teacher"].append(metrics.c2st_auc(X, teach, seed=seed))
    out = {"energy_floor": float(np.nanmean(floors))}
    for p in agg:
        out[p] = {m: float(np.nanmean(v)) for m, v in agg[p].items()}
    return out
