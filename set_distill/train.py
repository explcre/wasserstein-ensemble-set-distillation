"""Distillation training: match the STATE teacher's predicted sets via energy distance.

Each step: sample a train perturbation, sample K control latents, push them through the
student to get a predicted SET, and minimize energy_distance(student_set, teacher_set) where
teacher_set is a K-subsample of STATE's predicted cloud for that perturbation. Perturbation
embeddings are shared, so training on the train split learns a pert->shift map that must
GENERALIZE to held-out perturbations at eval time.
"""
from __future__ import annotations
import numpy as np
import torch

from data import SetData
from model import SetStudent
from energy import energy_distance_torch


def make_student(data: SetData, seed: int = 0, **kw) -> SetStudent:
    """Construct a student sized to the dataset's perturbation vocabulary."""
    torch.manual_seed(seed)
    return SetStudent(n_perts=len(data.names), dim=data.dim, **kw)


def train(data: SetData, student: SetStudent, steps: int = 4000, k: int = 128,
          lr: float = 2e-3, seed: int = 0, perts: list[str] | None = None,
          log_every: int = 500, verbose: bool = True):
    """Distil the student against the teacher's predicted sets on `perts` (default: train split).

    Returns a log dict with the loss curve (mean energy over a sliding window).
    """
    perts = perts if perts is not None else data.train
    idxs = [data.name2idx[p] for p in perts]
    opt = torch.optim.Adam(student.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    student.train()
    curve, window = [], []
    for step in range(steps):
        j = rng.integers(0, len(perts))
        name, pidx = perts[j], idxs[j]
        tset = data.teacher(name)
        tsub = tset[rng.integers(0, len(tset), size=min(k, len(tset)))]
        ksz = tsub.shape[0]
        ctrl = torch.from_numpy(data.sample_controls(ksz, rng))
        target = torch.from_numpy(tsub)
        pred = student(ctrl, pidx)
        loss = energy_distance_torch(pred, target)
        opt.zero_grad(); loss.backward(); opt.step()
        window.append(float(loss))
        if (step + 1) % log_every == 0 or step == 0:
            m = float(np.mean(window[-log_every:]))
            curve.append((step + 1, m))
            if verbose:
                print(f"  step {step+1:5d}  energy(train) = {m:.5f}")
    return {"curve": curve}
