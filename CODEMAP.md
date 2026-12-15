# Code map

Every file, what it does, and which part of the paper it serves. The naming is the campaign's, not the
manuscript's — the code predates the write-up and was left as it ran (see "What this code is" in `README.md`),
so this table is the translation. Where a module exists only because something else imports a component from
it, that is said plainly.

## The library — `set_distill/`

| file | what |
|---|---|
| `energy.py` | Every objective on the axis of Table 2, each carrying its source formula and citation: entropic OT (Sinkhorn divergence), RBF-MMD with median and multiscale bandwidths, sliced Wasserstein, whitened/Mahalanobis energy distance, Lin's concordance and the anti-collapse norm-ratio penalty, per-gene gain estimators. Nothing here is on by default; the baseline is `wkd_baseline.py`. |
| `wkd_baseline.py` | WKD-F, the paper's baseline objective (Eq. 4): the diagonal-Gaussian reduction of $W_2^2$ to per-gene mean and standard-deviation matching, plus the robust-Huber mean leg and the upstream cosine leg schedule. Faithfulness to the official checkout is tested, not asserted (`tests/test_wkd_baseline.py`). |
| `model.py` | The 3.21 M-parameter set-to-set student. Builds a small `StateTransitionPerturbationModel` from the pinned upstream checkout, so the student is the teacher's family rather than a generic MLP. |
| `earlystop.py` | The patience early-stopper the frozen protocol uses (patience 200 evaluations, min-delta 1e-4, EMA 0.3, min 120k steps). |
| `state_teacher.py` | Loads the released teacher and extracts its hidden feature, for the feature-alignment arm. |
| `data.py`, `train.py`, `eval.py`, `flow.py` | The earlier set-distillation feasibility study (`set_distill/README.md`): PCA-latent data path, its energy-distance training loop, energy-to-teacher evaluation, and velocity-field distillation. Not on the paper's path; `flow` is retained because the trainer imports it for `--distill_mode velocity`, and the other three because the study's gates in `tests/` run on them. |
| `tests/` | CPU unit tests. `test_wkd_baseline.py` checks the baseline against the official implementation; `test_energy.py`, `test_shape_estimators.py`, `test_combined_wkdf_shape.py` check the loss primitives. Those four are self-contained (synthetic tensors, no dataset, no GPU) and are the ones that gate the released code. `test_sanity.py`, `test_overfit.py`, `test_holdout.py` are the learnability and held-out gates of the earlier feasibility study, kept as a record of it; they run on that study's dataset, which this release does not ship (`docs/DATA.md`), so `run_all.sh` reports them as SKIP with that reason — a skip is not a pass. `test_separation_gate.py` is listed by `run_all.sh` as test 5 and belongs to the same study; neither it nor the module it exercises is part of this release, so it skips too. The mutation scripts that deliberately break the code to confirm the tests can fail — a test that cannot fail is not a test — are part of the campaign, not of this release. |

## The cell bed — `experiments/`

| file | what |
|---|---|
| `m7_fewshot_distill.py` | **The trainer.** One entry point for every cell-side arm: data path, the teacher's own split, the arms (`distilled`, `realtrain`, `distilled_plus`, `teacher`, `mean`), the loss legs, the frozen protocol, emission, and prediction-space pooling (`--ensemble_from`, `--ensemble_barycenter`, `--ensemble_snapshots`). The long header records why each earlier design could not answer the question — the plate/split collision in particular is worth reading before quoting any $n$. **Camera-ready version.** It adds, all off by default (and then producing bitwise the same cells as the submitted trainer): Eq. (19) offset calibration (`--offset_calib`, reading the recorded fold from `summary.json` or `--calib_folds_json`; lines 4884-4940; the fold itself is drawn at 3830-3839 and now recorded as `calib_perts`); the emission controls of the rebuttal analyses (`--emit_block_size`, `--emit_n_blocks`, `--emit_block_assign` for disjoint control-input blocks, `--emit_members_npz` / `--emit_members_cells` for per-member means and cells); and the `distilled_plus_wkdf_shape` arm (sliced-W / shape-residual leg on the baseline's clouds). |
| `m7_paired_stat.py` | The paired significance tests reported in Tables 1–2: within-seed for the objective axis, within-perturbation for the ensemble. |
| `m1b_build_input.py` | Builds the control block from the public plate (300 DMSO controls at a fixed seed). |
| `_agg_verdicts.py` | Reads the evaluator's aggregate output and each run's `summary.json`, and produces the per-arm table with its convergence evidence. The source of Table 2's point estimates. |
| `_paired_bestval.py`, `_agg_ladder.py`, `collect_tuning_parity.py` | Seed-paired statistics on best-validation runs; the capacity-ladder reporter; and the script that applies the pre-registered configuration-selection rule in code rather than by hand. |
| `metric_ceiling_probe.py` | The measured noise ceiling of the primary metric (0.9471), by split-half over control replicates. Training-free, CPU. |
| `posthoc_variance_probe.py` | The post-hoc variance and shrinkage probes, run on emitted predictions, so they cost no GPU. |
| `pertnorm_probe.py`, `doseparallel_probe.py` | The two candidate mechanisms **refuted before they cost GPU time** — per-perturbation reweighting, and the dose axis as a prior. Both are training-free and leak-free. |
| `beyond_teacher_probe.py`, `teacher_dispersion_probe.py` | Feasibility probes: is the teacher's own error correctable from train perturbations alone, and does correcting its under-dispersion raise the distillation ceiling. |
| `metrics.py` | The numpy distributional metric suite (energy distance, C2ST, marginal $W_1$) used by the probes — the evaluation-side twin of the training losses. Not the reported metric, which is always the released evaluator's. |
| `m1_drug_blindness.py` | An earlier kill-test (is a fixed-kernel loss blind to broken joint structure). **Imported by the trainer** for its control-block and row-reading helpers; that is why it is here. |
| `m5_fair_distillation.py`, `m6_state_protocol.py` | Earlier protocol modules. **Imported by the trainer** for the audited best-validation components and for `make_student` / `cloud_weights`. |
| `m2b_residual_generator.py`, `m2d_paper_metrics.py`, `state_arch_student.py` | Earlier arms, on the import path of the probes. Not on the paper's path. |
| `_fusion.py`, `_laplacian.py`, `_shrinkage_gate.py` | Shared math for the fusion, gene-graph and SVD-shrinkage legs, kept separate so the pre-GPU gates and the trainer run the *same* code rather than two copies of it. |

## The image bed — `image_kd/`

`train.py` registers the distiller and hands over to the upstream trainer's own `main`, so the CIFAR-100
protocol is the published one. `visreg_distiller.py` is the loss shim; `configs/` holds the arm configurations;
`distill_ensemble.py` distils the pool back into one student; `eval_members_latest.py` and
`ensemble_analysis.py` evaluate members and pools; `dry_run.py` is a one-batch CPU gate over every arm;
`tests/` are CPU-only. `_paths.py` locates the upstream checkout — nothing here is pip-installed.

## Launchers — `runners/`

One per experiment, all sourcing `_env.sh` so no path is baked in. `README.md`'s claim table says which runner
produces which number. `slurm_submit.sh` submits one of the batch scripts, turning the cluster entries of
`config.env` into the `SBATCH_*` input variables `sbatch(1)` documents and creating `logs/` first. Beyond those: `regen_teacher_sim.sh` and `regen_and_score.sh` regenerate and certify the
teacher's target; `score_group.sh` / `score_ready.sh` emit and score converged runs (and refuse to report
success on an empty set, which an earlier scorer did); `auto_record.py` is the daemon that scored runs as they
converged; `dl_*.py` fetch the public inputs; `build_*.sh` build the two environments.

`lab_slurm/` holds the original cluster launchers and their `preflight.sh`. They are superseded by the flat
runners and are kept as a record of the earlier campaign, including the capacity-ladder runs that Figure 5's
`state_s` point comes from. Their `#SBATCH` directives are submittable — no queue, account or node is baked in;
`slurm_submit.sh` supplies those from `config.env` (`README.md`, *Running the SLURM scripts*) — but the bodies
are still a record rather than an entry point: `preflight.sh` sources `c2s_distill/protocol.sh`, which is not
part of this release, so they stop there. Use the flat runners.

## Camera-ready additions — `rebuttal/`

Everything the revision added: the code behind each new result, its outputs, and the proofs' checks. Paths come
from `config.env` through `rebuttal/_env.sh`; `README.md` maps every new number to the command that reproduces it.

| file | what |
|---|---|
| `analysis.py` | All rebuttal analyses, CPU only, from the per-member means each emission stores: `check` (reimplementation of $\text{pearson}\Delta$ vs the evaluator), `factorial` (matched-count control with distinct cells), `nsweep` / `nsweep256` (Proposition 3 measured), `ambiguity` / `partitions` (Propositions 4-5; the 26.4% share and its intervals), `secondary`, `arms` (Tables 2, S1, S2), `distrib`, `systema` (perturbed-centroid reference), `armpools` (Table S5), `moa` (drug classes), `monolith` (matched parameters). |
| `pools.py` | The two pool comparisons with no `analysis.py` subcommand: Eq. (19) inside a pool, and pools of entropic-OT members. |
| `emit_one.sh` | Emits one pool (any member list, any control block, any trainer flags) through the trainer's `--ensemble_from` path, scores it with the released evaluator, and keeps the per-member means. |
| `run_tasks.sh`, `tasks*.tsv` | The emission campaign: one task per line (tag, seed, member directories, score, flags); `run_tasks.sh` expands the paths and calls `emit_one.sh`. |
| `smoke.sh` | Gate for both: a K=1 emission must reproduce the K-curve's K1 point. |
| `train_arm.sh`, `train_pack.sh`, `resume_shapeC4.sh` | The arms trained in revision under the frozen protocol: seeds 3-4 of the former $n{=}3$ arms, sliced W and shape residual at the pre-registered gradient-parity weights, the same-size monolith (`statem1`, `statem3`), and the resume of the one shape run that hit the step ceiling. |
| `build_fig3.py` | Rebuilds Fig. S2 (the loss-axis forest) with the revised rows from the re-emitted ensemble row. |
| `cifar_stage.sh`, `cifar_e12.sh`, `wkd_pool_entry.py`, `cifar_pool_eval.py` | The image-bed pool-distillation test: WKD-LF with the pool's mean logits as its logit target (one tensor differs from WKD-LF), and the re-scoring of a student pool, where every member must reproduce its own training log. |
| `cost_timing.py`, `param_count.py` | Measured inference cost; parameter count of a checkpoint by module. |
| `proof_checks.py` | Numerical checks of every identity and inequality in the proofs of Propositions 1-4. |
| `lean/project/` | Lean 4 + Mathlib formalization of the six headline results (`README.md` there is the reader's guide). |
| `results/`, `cifar_e12/` | The campaign's own outputs, to compare a re-run against; `cifar_e12/*/worklog.txt` are the image-bed students' training logs. |

## Verification — `verify/`

| file | what |
|---|---|
| `verify_A_symbolic.py` | Checks of the three propositions, symbolic where the claim is symbolic and against raw evaluator output where it is numerical. Every check names the sentence, equation or table entry it certifies. |
| `verify_B_adversarial.py` | The same claims re-attacked at their degenerate limits — the pass that found the third qualification on Proposition 3 (the emission clamp), which is now stated in the paper. |
| `verify_C_provenance.py` | Traces every number in the manuscript back to the artifact it came from. |
| `verify_D_supplement.py` | The same for the supplement, including the known defects it records rather than hides. |
| `verify_E_camera_ready.py` | Every number the revision added or changed (Tables 2, S1, S2, S5, the interval tables, Propositions 3-5 measured, Eq. (19), E15, E16, Systema, OT pools, CIFAR, cost) against `rebuttal/results/`; with `$SCD_REB_OUT` set it also re-derives Tables S1 and 2 from the evaluator's per-run output. |

Rounds A-D certify the manuscript as submitted. A check the revision overtook is kept but reported as RETIRED (round
B: RESOLVED where the revision adopted the finding), with the reason and the round-E check that replaces it;
`derive_constants.py` marks the same entries in `results/constants.json`.
| `derive_constants.py` | The single producer of every load-bearing constant. A re-run writes `verify/constants.json` (its `--out` default, gitignored); the campaign's own copy ships as `results/constants.json`, so the two can be diffed. Constants in the paper are read from there, not typed. |

## Data and results

`figures/` builds every figure (Figure 1 and the Fig. S2 forest rows as in the camera-ready), with guards that fail the build rather than draw a stale or unmeasured number
(a fitted curve on a nested-prefix sequence, a withdrawn share, a partial CIFAR run). `figures/data/` and
`results/` hold the aggregated artifacts those builds and the statistics read, so the tables can be re-derived
without retraining.

## Naming conventions you will meet in the comments

* `§`-prefixed tags (`§6n`, `§beyondw`, `§ens`) are sections of the campaign's internal run log, cited where a
  decision was made. They are not paper sections. `README.md`, *Reading the comments*, covers these and the two
  other conventions a reader meets in the comments: scheduler job ids, and the campaign's machine and directory
  names.
* `dps` / `distilled_plus_wkdf` is the baseline arm: the student trained under WKD-F against the teacher's
  predicted cells.
* `state_xs` / `state_s` / `state_m` are the student capacity ladder (3.21 M / 5.22 M / 15.86 M parameters).
* "the lab" and "this box" distinguish the earlier cluster campaign from the final 8×B200 runs; every number in
  the paper is from the latter unless the claim table says otherwise.
