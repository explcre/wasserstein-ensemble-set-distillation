# From Wasserstein Distances to Wasserstein Barycenters: Prediction-Space Ensembling in Set-Valued Knowledge Distillation

[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-164B75)](#citation)
[![License MIT](https://img.shields.io/badge/License-MIT-237A57)](LICENSE)
[![Python 3.10 for training and 3.11 for scoring](https://img.shields.io/badge/Python-3.10%20train%20%7C%203.11%20score-3776AB)](ENVIRONMENT.md)
[![Paper + appendix on arXiv](https://img.shields.io/badge/Paper%20%2B%20appendix-arXiv%3A2612.24351-B31B1B)](https://arxiv.org/pdf/2612.24351)
[![Interactive explainer](https://img.shields.io/badge/Interactive-explainer-006E66)](https://explcre.github.io/wasserstein-ensemble-set-distillation/)

## In one minute

How will cells respond to a drug? Given the drug's name and a sample of untreated cells, a large model
called the **teacher** predicts a whole **cloud of treated cells**. Each dot describes one cell's gene
activity. Training a smaller model, the **student**, to imitate the teacher is called **distillation**.

The score checks the **average change** in each gene's activity. Even a cloud squeezed into a single
dot could score perfectly if that dot were in the right place. Yet students trained the same way
disagree about where the center belongs.

**Distill, Then Average** combines several small students' clouds. Averaging their centers lets errors
in different directions cancel. In the cell experiment, this beat making one student bigger. We also
use measurements set aside during training to correct shared errors before pooling.

## The method

![A teacher supplies target cells. Independently trained students predict clouds that are pooled and scored against measured changes.](docs/img/fig1_method.png)

*Follow the blue path. The diamond marks the pooled center, the star marks the measured center, and the ring shows how far individual student centers lie from the star on average.*

1. **Learn from populations.** Keep the STATE teacher fixed. For each drug, train a student to match
   each gene's average activity and spread across cells. This training rule, called WKD-F, uses teacher
   predictions and, where available, measurements from the training set.
2. **Vary the randomness.** Repeat training with the same data, model design and rule. Change the random
   seed, which controls the starting weights and order of training examples. Keep the version of each
   student that scores best on validation data.
3. **Predict under the same conditions.** Give every student the same drug and the same sample of
   untreated cells, called controls. With optional **calibration**, use withheld training measurements
   to estimate how much each student consistently overpredicts or underpredicts each gene. Correct that
   bias before pooling.
4. **Pool the cells.** Take equally many predicted cells from each student and stack the lists. There
   is no need to pair cells across clouds. Each gene's new mean is the average of the students' means.
5. **Score the change.** Subtract the control mean from both the predicted and measured means for
   each gene. For each drug, compute the Pearson correlation, which measures how closely the two
   patterns of changes track each other across genes. Average those correlations across drugs to
   get the primary score, `pearson_delta`.

**Why the title?** A Wasserstein distance measures how much work it takes to move one cloud onto another.
A Wasserstein barycenter is a cloud that minimizes the sum of squared distances to the students' clouds.
The paper proves that it has the same center as the simple pool with the same weights. The two clouds
can have different spreads, but this score gives them the same result.

## Results

### Does pooling help for each drug?

The cell experiment uses the C32 cell line from Tahoe-100M. Of 735 test perturbations (drug exposures),
70 had enough measured cells on the same experimental plate. The students saw **teacher predictions for
those drugs** during training. Only training drugs supplied measured targets for fitting, model selection
and calibration. The authors also used measurements from evaluation drugs to set the scale of the
transport loss, a training rule based on the cost of moving one cloud onto another.
This experiment does not establish generalization to unseen drugs.

![Paired scores on the same controls, with a bar for each drug's gain in correlation](docs/img/fig2_ensemble_paired.png)

*All 70 blue points lie above the diagonal for the five-student pool, while repeating one member's predictions leaves the orange circles on the line. At 1280 cells per drug on each side, the mean gain over that member was **+0.0179** (95% interval across drugs, **[+0.0152, +0.0205]**).*

Calibration raised the pool's score from **0.9025 to 0.9120**. When the researchers instead measured
each drug's response relative to the average response across drugs, pooling still helped and calibration
had no statistically significant effect.

### How many students help?

![Mean correlation as students join the pool and the corresponding gain for each drug](docs/img/fig7_kcurve.png)

*The biggest jump comes when the second student joins, and the average eventually levels off. Each thin line on the right follows a single drug as the same pool grows.*

The paper estimates that differences between training runs account for about **26%** of the gap to
perfect correlation. Adding students reduces this part of the error, while errors common to the runs remain.

### Does averaging work for images?

The CIFAR-100 image experiment tests averaging. Here each student assigns a probability to each possible
label, so the pool simply averages those probabilities.

![Image classification accuracy for individual students, averaged probabilities and averaged model weights](docs/img/fig9_crossdomain.png)

*Averaging six students' probabilities (blue) improves accuracy by **2.42 percentage points** over the average student. The orange bar below the axis break shows that averaging the same students' internal weights gives near-chance accuracy.*

### Would a bigger student do as well?

![Correlation against parameter count for individual cell models and the pool](docs/img/fig5_param_frontier.png)

*The blue diamond for five small students sits **0.0185** above the wider student at a similar total number of learned weights. The size comparison used a separate learning-rate search and different seeds from the pool.*

Pooling costs more training and requires a prediction from each member. The size comparison depends on
the architecture. On images, a deeper student beat the pool in a separate comparison.

### Can extra copies fool the evaluator?

![Scores for one student's cells, repeated copies of those cells and cells from different students](docs/img/fig6_cellcount_confound.png)

*On the left, repeating identical predictions raises gene recall (the fraction of significantly changed genes recovered) even more than pooling does. On the right, the gray and orange bars for mean change correlation stay level.*

This is why the comparisons use the same control cells and match the number of predictions. Even when
a single student received more distinct control cells to reach the same count, pooling still helped.

### Would changing the training rule help?

![Validation scores over training, with selected checkpoints and stopping times](docs/img/fig8_training_curves.png)

*Stars mark the best validation scores, and the shaded regions show training that continued past those peaks. In the middle panel the orange transport curve levels off below the other training rules.*

Across ten changes to the training rule, none reliably improved the main score on this cell line.
That finding is limited to one teacher, one student family and a score based on means. On a score
sensitive to cloud shape, students trained with the transport loss **did** outperform the baseline pool.

### What do the cell and image results have in common?

![Rescaled gaps to perfect scores plotted against the reciprocal of pool size for cells and images](docs/img/fig_collapse.png)

*After rescaling each experiment separately, the points cluster near the diagonal. Adding a second student yields about half the total gain seen when expanding the pool from one student to six.*

## Quickstart

### Check a checkout on CPU

Run from the repository root. These checks need no GPU, datasets, upstream checkouts or `config.env`.
Install NumPy, SciPy and SymPy for the verification scripts. The unit tests also use PyTorch,
scikit-learn and pytest.

```bash
bash check_release.sh
python3 verify/verify_A_symbolic.py
python3 verify/verify_B_adversarial.py
python3 verify/verify_E_camera_ready.py
bash set_distill/tests/run_all.sh
```

`check_release.sh` checks for identifying strings and local paths, compiles Python files and tests imports.
It prints `RELEASE OK` when no gate fails and exits with the number of failed gates. It skips imports if
PyTorch is unavailable. The test runner also reports missing inputs as `SKIP`. A skip leaves that check
unverified. Some data checks require the run directories under `$SCD_RUNS`, including the full
[provenance check](verify/verify_C_provenance.py).

### Set up training and scoring

With Python 3.10 and `$EDITOR` available, copy the [configuration template](config.env.example)
and replace its example paths. Keep `config.env` local.

```bash
cp config.env.example config.env && $EDITOR config.env
```

Set `SCD_REPO` to the checkout, `SCD_DATA` to an existing data directory, and `SCD_RUNS` and
`SCD_WORK` to output and scratch directories. [The environment loader](runners/_env.sh) stops if the
file or required paths are missing. Exported values take precedence. Use `SCD_CONFIG` for a file elsewhere.

Set `SCD_ENVS` to the environment root, `SCD_PYTHON` to its `tx1/bin/python` and `SCD_STATE_CLI` to
its `state_v0102/bin/state`. The builders recreate those environments, so use dedicated directories.
The scoring builder needs a helper environment with pip under `$SCD_WORK/dl-venv`.

```bash
source runners/_env.sh
bash setup_third_party.sh
bash runners/build_tx1.sh
python3.10 -m venv "$SCD_WORK/dl-venv"
bash runners/build_state_v0102.sh
bash check_release.sh
```

`setup_third_party.sh` checks out the [pinned upstream projects](THIRD_PARTY.md) in `repos/`.
[ENVIRONMENT.md](ENVIRONMENT.md) separates training from scoring. Check that scoring uses
`cell-eval` **v0.6.8** in double precision. The builder installs the package without a version constraint.

Follow [the data guide](docs/DATA.md) for the public inputs. After downloading the cell data and
teacher checkpoint, build the control sample **before** regenerating the teacher predictions on a GPU.

```bash
"$SCD_PYTHON" experiments/m1b_build_input.py \
  --plate "$SCD_DATA/arc_data/tahoe_holdout_h5ad/c26.h5ad" \
  --out "$SCD_DATA/scdistill_m1b_v2/C32_ctrl.h5ad"
bash runners/regen_teacher_sim.sh
```

## What is in this repository

| Where to start | What it contains |
| --- | --- |
| [Cell models](set_distill/) and [cell experiments](experiments/) | Student, training rules, [training and pooling](experiments/m7_fewshot_distill.py), paired comparisons and tests |
| [Image experiments](image_kd/) | Training configurations, image evaluation and teaching a new student from a pool |
| [Launchers](runners/) | [Baseline training](runners/run_beyondw_full.sh), [pool sizes](runners/kcurve.sh), [repeated cells](runners/ens_dupctl.sh), [independent pools](runners/ens_replicates.sh) and [image training](runners/run_wkd_official.sh) |
| [Results](results/), [figure data](figures/data/) and [plotting scripts](figures/) | Aggregated outputs and the code that draws the figures |
| [Verification](verify/) and [code map](CODEMAP.md) | Checks against saved results and a file-by-file guide to the experiments |

Read [the extended version: the main text followed by the appendix, with all proofs and the full experimental detail](https://arxiv.org/pdf/2612.24351) on arXiv (arXiv:2612.24351). The same extended version is bundled here as [docs/paper_with_appendix.pdf](docs/paper_with_appendix.pdf), and the appendix alone as [docs/appendix.pdf](docs/appendix.pdf).

## Interactive explainer

**[Open the interactive explainer](https://explcre.github.io/wasserstein-ensemble-set-distillation/)** — a step-by-step walkthrough of the paper, from the biological setting to the propositions and every
experiment, with animated figures you can replay and controls you can move. It assumes no background.
The page is a single file, [docs/index.html](docs/index.html); it needs no network and no build step, so you can also download it and open it locally.
The 中文 button in the header switches the whole page to Chinese and back (点击页面右上角的「中文」按钮可切换中文版本)。 Numbers, author names, dataset and metric names are left as they are, and switching back restores the English text exactly; [docs/check_i18n.py](docs/check_i18n.py) is the check that proves it.

Two figures spell out what a point in those scatter plots is: *A prediction is a matrix* shows the cell-by-gene table a student emits and the single mean row the score reads, and *Two axes out of 2,000* traces one cell from its row of 2,000 numbers to a point, then draws the same 140 cells along genes 1 and 2 and along genes 7 and 12. Every scatter axis on the page is labelled with the gene it stands for. [docs/check_viz.py](docs/check_viz.py) compares an edited copy of the page against the published one: no element id or number may disappear, an existing translation may change only when it is named on the command line, and both language versions must render without a console error.

Three further figures answer *what does 2,000 dimensions look like* and *why do the proofs work*. **Two axes out of 2,000** turns one cell's row of numbers into a point; **three genes at once** then draws the same cells as a rotating 3D cloud whose shadow on the gene 1 / gene 2 floor is the flat scatter you see elsewhere — the shadow of the cloud's mean is the mean of the shadow, which is why a score that reads only the mean does not depend on which pair of axes is drawn. In the theory section, **slide the whole curve** plots the cost identity of Proposition 3 as a parabola whose minimum sits exactly where the candidate's mean meets the students' average mean, and **one right angle, three proofs** draws the ambiguity identity `(1/K) Σ ‖u_k‖² = ‖ū‖² + (1/K) Σ ‖u_k − ū‖²` as a right triangle whose second leg shrinks with the pool size, the same decomposition Propositions 2 and 5 use.


## Camera-ready additions

- **Offset calibration** is off by default. During training, `--calib_frac 0.10` reserves measurements
  for 35 training perturbations while keeping their teacher predictions. When pooling with `--ensemble_from`,
  add `--offset_calib` to use each member's recorded split from `summary.json` or `--calib_folds_json`.
  The trainer rejects missing splits and overlap with evaluation drugs. It rescales each gene to its
  corrected, nonnegative mean and leaves genes with effectively zero means at zero.
- **Proof checks** include numerical tests in `proof_checks.py` and formal proofs in Lean with Mathlib.
  The [code map](CODEMAP.md) locates both, the build instructions and the experiment task lists.
- **Reproduction** starts with [the camera-ready verifier](verify/verify_E_camera_ready.py). It checks
  shipped results and can recompute loss comparisons from scored predictions under `$SCD_REB_OUT`.
  The training times in `cost_training.json` and the separate replication in `cifar_site.json` are
  recorded values. This release includes no scripts to regenerate those files.

## Reading the comments

Tags beginning with `§` refer to an internal experiment log. Job numbers identify scheduler runs.
Machine labels and the `paper/` prefix describe the original layout. Use [CODEMAP.md](CODEMAP.md)
to match experiment names to the paper and `config.env` to set paths.

The [library's feasibility study](set_distill/README.md#scope-and-limitations) used a different teacher,
cell line and representation. Its model looks up a learned vector by perturbation ID. An ID absent from
training keeps a random vector. Its held-out results reflect a shared mean shift and provide no evidence
of generalization to unseen perturbations.

## Running the SLURM scripts

The launchers directly under [runners/](runners/) need no scheduler. For batch jobs, the wrapper creates
`logs/` before submission and maps the optional `SCD_SLURM_*` settings in `config.env` to `SBATCH_*`.
It preserves exported settings. Options after the script name take precedence. This example requires
the image data and trained checkpoints expected by [the ensemble analysis](image_kd/ensemble_analysis.py).

```bash
bash runners/slurm_submit.sh image_kd/slurm_ensemble.sh
```

**Some batch jobs can be submitted but cannot finish as shipped.** The jobs in `runners/lab_slurm/` and
`image_kd/slurm_imgkd_cifar100.sh` stop when `preflight.sh` tries to load the absent `c2s_distill/protocol.sh`.
Use the direct launchers for those experiments. The example above and `image_kd/ask13_distill.sbatch`
avoid that dependency. The latter requires `K_SEEDS`, `STUDENT_SEED` and `OUTDIR`.

## Third-party credits and license

The authors' code is available under the [MIT License](LICENSE). The release uses STATE for the cell
models, `cell-eval` for scoring, WKD for the feature loss and `mdistiller` for image experiments.
The [image training code](image_kd/visreg_distiller.py) extracts the official WKD-F loss at runtime.
Upstream code stays under its own licenses and is fetched separately. See [third-party credits and
pinned commits](THIRD_PARTY.md) for details.

## Citation

```bibtex
@inproceedings{xu2027wasserstein,
  title = {From Wasserstein Distances to Wasserstein Barycenters: Prediction-Space Ensembling in Set-Valued Knowledge Distillation},
  author = {Xu, Pengcheng and Zhang, Wenbo and Zhang, Jing},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027},
  eprint = {2612.24351},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```
