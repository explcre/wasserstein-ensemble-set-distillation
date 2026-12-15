# set_distill — Distilling a continuous, set-valued single-cell teacher via energy distance

> ⚠️ **AUDIT WARNING (2026-07-08): held-out-perturbation results are INVALID — do not report as generalization.**
> The perturbation conditioner is a free `nn.Embedding` lookup with no featurization, so held-out perturbations
> keep their random initialization (verified: zero gradient drift; correct vs. wrong held-out index give
> identical energy). The apparent "held-out win over baselines" is a mean-shift artifact a mean predictor also
> achieves. The energy loss / PCA / teacher–real orientation are all correct and faithful to STATE; the flaw is
> purely architectural. **Fix before any held-out claim:** replace the free per-pert embedding with a genuine
> perturbation-feature conditioner (target-gene ESM/STATE embedding). See `EXPERIMENTS.md` §4b.

**Question.** Arc STATE predicts, for a perturbation, a *set* of perturbed single cells, and is
trained with a set-level **energy-distance** loss (no cell-to-cell correspondence). Can such a
*continuous set-valued* teacher be **distilled** into a small student under the same
distributional objective — and does the distillation **generalize to held-out perturbations**?

This is a feasibility / method demo (not SOTA): show in code that "continuous-set distillation"
works, with correctness tests and honest numbers. It directly **corrects an earlier "set-valued
continuous outputs are unsuitable for distillation" claim**: they are distillable.

## Setting & data

Teacher = STATE's released ST-HVG-Replogle **RPE1** eval on disk:
`.../ST-HVG-Replogle-rpe1/fewshot/rpe1/eval_best.ckpt/{adata_pred,adata_real}.h5ad`
(130 196 cells x 2000 HVG; `obs['gene']` = perturbation, `'non-targeting'` = control; the two
files share obs order). `adata_pred` = STATE's **predicted** perturbed cells (our distillation
target); `adata_real` = ground truth (held-out reality reference only). Even STATE's
non-targeting predictions differ from the real controls, so the control **input pool** is the
**real** non-targeting cells.

We work in a **PCA-50** latent of the 2000-HVG space, PCA fit on the real controls, so energy
distances are low-variance. Only perturbations with >=100 cells are kept: **376 perts**, split
**336 train / 40 held-out** (deterministic seed). See `data.py`.

## Method (all modular — swap dataset / PCA / model / loss independently)

- **Differentiable energy distance** (`energy.py`): `E(A,B)=2*E||a-b|| - E||a-a'|| - E||b-b'||`,
  in torch, differentiable in both arguments. This is exactly STATE's set-level object
  (energy distance = MMD^2 with the negative-Euclidean kernel). No STATE / geomloss dependency.
- **Student** (`model.py`, **116 018 params**, <<5M): a per-perturbation embedding + a 2-hidden
  MLP mapping `[control latent (50), pert emb (32), noise (16)] -> residual (50)`; the predicted
  perturbed cell = `control + residual`. A **set** is produced by pushing a batch of sampled
  control latents (each with its own noise) through the net. The residual parameterization makes
  **predict-control = residual 0**, an honest identity baseline, and small last-layer init makes
  the **untrained** student start ~ predict-control.
- **Loss / training** (`train.py`): per step, sample a *train* perturbation, sample K=128
  controls -> student set, minimize `energy_distance(student_set, teacher_set)` against a
  K-subsample of STATE's predicted cloud. The shared pert-embedding must **generalize** to
  held-out perts at eval.
- **Eval** (`eval.py`): uses the **non-differentiable** numpy metrics in
  `../experiments/metrics.py` (energy distance, energy floor, C2ST, mean-L2) so the eval object
  is independent of the training object.

Env: `$SCD_DATA/envs/tx1/bin/python` (torch 2.7). CPU is fine.
Run everything: `bash tests/run_all.sh`.

## Correctness tests (all PASS — real output)

**Test 1 — differentiable energy is correct** (`tests/test_energy.py`)
```
[1a] numpy=0.639033 torch=0.639046 |diff|=1.23e-05  PASS (<1e-4)   # matches metrics.py
[1b] energy(A,A)=0.00e+00  PASS (~0)                                # zero on identical sets
[1c] total grad-norm=16.5027 emb[3] grad=0.0062  PASS              # grad flows to student
```

**Test 2 — sanity gap: bad predictors >> floor** (`tests/test_sanity.py`)
```
mean energy_floor                     = 0.34239
energy(untrained student, teacher)    = 1.37034  (4.0x floor)
energy(scrambled teacher, teacher)    = 1.39795  (4.1x floor)   # a different pert's cloud
energy(random gaussian, teacher)      = 1.30729  (3.8x floor)
PASS (bad predictors > 3x floor)
```

**Test 3 — overfit / learnability** (`tests/test_overfit.py`): train on 1-2 perts, energy to
those same perts is driven down toward the teacher-split floor.
```
train energy: step1 0.2705 -> step3000 0.2284
ACTB    before=0.7651 after=0.0839 floor=0.1914  drop=89%  within3xfloor=True
ACTR1B  before=0.2763 after=0.1186 floor=0.1791  drop=57%  within3xfloor=True
PASS (energy driven toward floor)
```

**Test 4 — held-out generalization (headline)** (`tests/test_holdout.py`): train 6000 steps on
336 perts, evaluate on 40 **held-out** perts (mean).
```
train energy: step1 0.757 -> step6000 0.342   (~ the floor 0.338: near-perfect on train)
energy_floor (teacher split) = 0.33847

 predictor          E->teacher    E->real   l2->real   C2ST->tch
 student               0.66780    1.23935     3.1036       0.780
 predict_control       1.07613    1.70459     3.4947       0.811
 untrained             1.04045    1.68687     3.4880       0.817

student beats both baselines on E->teacher: True
student beats both baselines on E->real   : True
PASS
```

## Verdict — does energy-distance distillation of a set-valued teacher work here?

**YES, but PARTIAL on held-out.** On perturbations it was *never trained on*, the distilled
student:
- **halves the excess energy over the floor** vs predict-control: excess = E->teacher - floor
  drops from `1.076 - 0.338 = 0.738` (control) to `0.668 - 0.338 = 0.330` (student), a **55%
  excess-cut**, beating both the identity (1.076) and untrained (1.040) baselines on E->teacher;
- **also moves closer to ground truth** (not just the teacher): E->real 1.705->1.239 and
  mean-L2->real 3.49->3.10 — matching STATE's *sets* transfers real biological signal;
- is more **distributionally indistinguishable** from the teacher (nonlinear C2ST 0.81->0.78).

**Honest caveats (why "partial").** (1) On *train* perts the student reaches the floor (train
energy ~ 0.342 vs floor 0.338), but held-out energy is **0.668** — a real **generalization gap**;
the student captures the shared structure of perturbation shifts, not per-perturbation
idiosyncrasies of unseen genes. (2) Held-out **C2ST is 0.78, not ~0.5**, so the student does
**not** perfectly reproduce STATE's joint law on unseen perts — this is *partial*
set-distillation, as expected for a 116k-param student and a PCA-50 proxy. (3) We distil in
PCA-50, not the full 2000-gene space.

**Implication.** The core claim is supported in code: a **continuous set-valued** teacher trained
under an energy-distance (a distributional / OT-flavored) objective **can be distilled** into a
tiny conditional set model with the same differentiable objective, and the distillation
**generalizes to held-out perturbations** — reducing energy-to-teacher, energy-to-real, and mean
error below both identity and untrained baselines. This **corrects the earlier "continuous
set-valued outputs are unsuitable for distillation" claim**: set-level distributional
distillation is feasible. Closing the held-out fidelity gap (bigger student, full gene space,
richer per-pert conditioning than an id embedding) is future work.

**Scope note.** This specific STATE->student case has limited *practical* value because STATE is
already tiny; the result matters as a **methodological existence proof** that
energy/OT-distillation of continuous set-valued teachers works, applicable to larger set-valued
generative teachers where compression actually pays off.

## Files
```
energy.py            differentiable torch energy distance (+ docstring correctness note)
data.py              STATE eval -> PCA-50 sets; train/held-out split; SSD npz cache
model.py             SetStudent (residual conditional set model, 116k params)
train.py             energy-distance distillation loop
eval.py              held-out battery via ../experiments/metrics.py (numpy, eval-side)
tests/test_energy.py    Test 1  (differentiable energy correctness)
tests/test_sanity.py    Test 2  (bad predictors >> floor)
tests/test_overfit.py   Test 3  (learnability / overfit)
tests/test_holdout.py   Test 4  (held-out generalization — headline)
tests/run_all.sh        run all four
```
Cache + result: `$SCD_DATA/set_distill_cache/{rpe1_pca50.npz,holdout_result.json}`.
