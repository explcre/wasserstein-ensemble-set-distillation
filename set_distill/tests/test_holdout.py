"""Test 4: the held-out-perturbation battery of the set_distill feasibility study.

HOW TO READ IT. The student conditions on a free `nn.Embedding` row per perturbation, so a
perturbation absent from training keeps its random row: a margin here is the mean shift shared
across the training perturbations, not generalization to an unseen perturbation's identity. See
"Scope and limitations" in set_distill/README.md before quoting any number this prints.

Train on the train split of perturbations, then on HELD-OUT perturbations compare the
distilled student to predict-control and untrained baselines on:
  * energy-to-teacher (distillation target),
  * energy-to-real  and mean_l2-to-real (does matching the teacher also track truth?).

PASS is exactly that criterion -- the student beats BOTH baselines on held-out
energy-to-teacher -- and nothing more. The real-space comparison is reported honestly whether
or not it also wins.
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.environ.get("SCD_REPO", ".") + "/set_distill")
sys.path.insert(0, os.environ.get("SCD_REPO", ".") + "/experiments")
from data import SetData  # noqa: E402
from train import make_student, train  # noqa: E402
from eval import evaluate  # noqa: E402


def main():
    data = SetData()
    student = make_student(data, seed=0)
    print(f"[4] student params: {student.n_params():,}")
    print(f"[4] train perts: {len(data.train)}  held-out: {len(data.holdout)}")
    train(data, student, steps=6000, k=128, lr=2e-3, log_every=1000, verbose=True)

    res = evaluate(data, student, data.holdout, k=256, seed=0)
    print("\n[4] HELD-OUT results (mean over %d perts):" % len(data.holdout))
    print("    energy_floor (teacher split) = %.5f" % res["energy_floor"])
    hdr = f"    {'predictor':16s} {'E->teacher':>11s} {'E->real':>10s} {'l2->real':>9s} {'C2ST->tch':>10s}"
    print(hdr)
    for p in ["student", "predict_control", "untrained"]:
        r = res[p]
        print(f"    {p:16s} {r['e_teacher']:11.5f} {r['e_real']:10.5f} "
              f"{r['l2_real']:9.4f} {r['c2st_teacher']:10.3f}")

    s, c, u = res["student"], res["predict_control"], res["untrained"]
    beats_teacher = s["e_teacher"] < c["e_teacher"] and s["e_teacher"] < u["e_teacher"]
    beats_real = s["e_real"] < c["e_real"] and s["e_real"] < u["e_real"]
    print("\n[4] student beats both baselines on E->teacher:", beats_teacher)
    print("[4] student beats both baselines on E->real   :", beats_real)
    with open(os.environ.get("SCD_DATA", "data") + "/set_distill_cache/holdout_result.json", "w") as f:
        json.dump(res, f, indent=2)
    print("TEST 4:", "PASS" if beats_teacher else "FAIL",
      "(beats both baselines on held-out energy-to-teacher; see README.md, Scope and limitations)")
    return beats_teacher


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
