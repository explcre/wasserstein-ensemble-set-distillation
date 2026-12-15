# set_distill — energy-distance distillation of a set-valued teacher (feasibility study)

This file documents the **feasibility study the library in this directory grew out of**: a
self-contained earlier experiment on a different teacher, cell line and latent space from the
paper's. It is retained as a record of where the code came from, and because that study's data path
(`data.py`), trainer (`train.py`), evaluation battery (`eval.py`) and gates
(`tests/test_sanity.py`, `tests/test_overfit.py`, `tests/test_holdout.py`) still ship with it.

**It is not the source of any number in the paper.** Every reported result comes from the cell bed
(`experiments/m7_fewshot_distill.py`) or the image bed (`image_kd/`), scored by the released
evaluator; the objectives, student, early stopper and WKD-F baseline that those beds import from this
directory are described in `CODEMAP.md` and the top-level `README.md`, not here. No claim in the paper
rests on a held-out-perturbation result of this study — see *Scope and limitations* below, which
states what this study's held-out numbers can and cannot support.

**Question.** Arc STATE predicts, for a perturbation, a *set* of perturbed single cells, and is
trained with a set-level **energy-distance** loss (no cell-to-cell correspondence). Can such a
*continuous set-valued* teacher be **distilled** into a small student under the same
distributional objective?

This is a feasibility / method demo (not SOTA): show in code that "continuous-set distillation"
works, with correctness tests and honest numbers. It directly **corrects an earlier "set-valued
continuous outputs are unsuitable for distillation" claim**: they are distillable.

## Setting & data

Teacher = STATE's released ST-HVG-Replogle **RPE1** eval on disk:
`$SCD_DATA/scdistill_ckpts/ST-HVG-Replogle-rpe1/fewshot/rpe1/eval_best.ckpt/{adata_pred,adata_real}.h5ad`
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
  the **untrained** student start ~ predict-control. The perturbation conditioner is a free
  `nn.Embedding` lookup indexed by perturbation id; *Scope and limitations* says what follows from
  that.
- **Loss / training** (`train.py`): per step, sample a *train* perturbation, sample K=128
  controls -> student set, minimize `energy_distance(student_set, teacher_set)` against a
  K-subsample of STATE's predicted cloud.
- **Eval** (`eval.py`): uses the **non-differentiable** numpy metrics in
  `../experiments/metrics.py` (energy distance, energy floor, C2ST, mean-L2) so the eval object
  is independent of the training object.

Env: `$SCD_PYTHON`, the training environment of `ENVIRONMENT.md` (torch 2.7). CPU is fine.
Run everything: `bash tests/run_all.sh`, which reports a test whose inputs are absent as SKIP with the
reason rather than as a pass.

## Correctness tests (real output)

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

**Test 4 — held-out perturbations** (`tests/test_holdout.py`): train 6000 steps on 336 perts,
evaluate on 40 perturbations held out of training (mean). Read this table with *Scope and
limitations* in hand: with the conditioner used here it measures a shared mean shift, not
generalization to the identity of an unseen perturbation.
```
train energy: step1 0.757 -> step6000 0.342   (~ the floor 0.338: near-perfect on train)
energy_floor (teacher split) = 0.33847

 predictor          E->teacher    E->real   l2->real   C2ST->tch
 student               0.66780    1.23935     3.1036       0.780
 predict_control       1.07613    1.70459     3.4947       0.811
 untrained             1.04045    1.68687     3.4880       0.817
```

## What the measurements support

**Set-level distillation itself works.** The differentiable energy distance is the teacher's own
set-level object (Test 1), it separates good from bad predictors by a wide margin (Test 2), and it is
optimizable: on perturbations the student is trained on, energy-to-teacher falls to the
teacher-split floor (Test 3, and the train curve of Test 4 reaching 0.342 against a floor of 0.338).
That is the claim this study was built to settle, and it is supported: a **continuous set-valued**
teacher trained under a distributional (energy / OT-flavored) objective **can be distilled** into a
tiny conditional set model under the same differentiable objective, which **corrects the earlier
"continuous set-valued outputs are unsuitable for distillation" claim**.

**Transfer to unseen perturbations is not settled by this code.** The Test 4 table is a real
measurement, but the next section explains why it is not evidence of generalization, and the study
was not taken further.

**Scope note.** This specific STATE->student case has limited *practical* value because STATE is
already tiny; the result matters as a **methodological existence proof** that energy/OT-distillation
of continuous set-valued teachers is feasible, applicable to larger set-valued generative teachers
where compression actually pays off.

## Scope and limitations

**The perturbation conditioner in this directory carries no perturbation features.** `model.py`'s
`SetStudent` conditions on a free `nn.Embedding` row indexed by perturbation id, initialized at random
and learned only from the perturbations it is trained on. Nothing maps a perturbation's identity
(target gene, pathway, any descriptor) onto that row, so a perturbation absent from training keeps its
random initialization. This follows from the module: an `nn.Embedding` row is updated only for indices
that appear in a forward pass, and a held-out perturbation's index never does. The audit that found it
also measured it, on the trained student of Test 4: zero drift on the held-out rows, and substituting
one held-out index for another left the measured energy unchanged.

**Consequence for the Test 4 table.** Numbers this code produces on held-out perturbations are
therefore *not* evidence of generalization to unseen perturbations. What the student has learned that
transfers is the mean perturbation shift shared across the training set — a quantity a predictor that
simply outputs that mean shift also achieves — so the margin over the identity and untrained baselines
is a mean-shift effect and should not be reported, cited or extended as a generalization result. The
honest reading of Test 4 is: the student fits its training perturbations to the floor, and on unseen
ones it reproduces only what is common to all of them.

**What a generalization claim would require.** A genuine perturbation-feature conditioner in place of
the identity lookup — for example a target-gene embedding from a protein-sequence or expression model,
so that an unseen perturbation arrives with a feature vector rather than an untrained row — together
with a re-run of Test 4 under it. That is not implemented here, and no result in this release or in the
paper depends on it.

**What is unaffected.** The limitation is architectural and confined to the conditioner. The
differentiable energy distance, the PCA-50 latent, the teacher/real orientation of the data path and
the train-side results above are correct and faithful to the teacher; Tests 1-3 exercise them and do
not depend on the conditioner generalizing. Two further limits of the study as a whole: distillation
happens in PCA-50 rather than the full 2000-gene space, and held-out C2ST is 0.78 rather than ~0.5,
so even on the training distribution the student does not reproduce the teacher's joint law exactly —
expected for a 116k-parameter student.

## Files
```
energy.py            differentiable torch energy distance (+ docstring correctness note)
data.py              STATE eval -> PCA-50 sets; train/held-out split; npz cache under $SCD_DATA
model.py             SetStudent (residual conditional set model, 116k params)
train.py             energy-distance distillation loop
eval.py              held-out battery via ../experiments/metrics.py (numpy, eval-side)
tests/test_energy.py    Test 1  (differentiable energy correctness)
tests/test_sanity.py    Test 2  (bad predictors >> floor)
tests/test_overfit.py   Test 3  (learnability / overfit)
tests/test_holdout.py   Test 4  (held-out perturbations; read with "Scope and limitations")
tests/run_all.sh        runs these together with the loss-primitive tests of the released library
```
Cache + result: `$SCD_DATA/set_distill_cache/{rpe1_pca50.npz,holdout_result.json}`.
