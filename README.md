# Prediction-Space Ensembling in Set-Valued Knowledge Distillation — code release

**`wasserstein-ensemble-set-distillation`** — the standalone, self-contained code release for the AAAI-2027 paper
*From Wasserstein Distances to Wasserstein Barycenters: Prediction-Space Ensembling in Set-Valued Knowledge
Distillation*. Everything the paper's results depend on is in this repository; nothing outside it is read except
the inputs named in `docs/DATA.md` and the upstream checkouts `setup_third_party.sh` fetches. All paths are
relative to the repository root, so it can be cloned anywhere. This is the camera-ready release: it adds to the submitted code
the leak-free offset calibration of Eq. (19), the numerical and Lean checks of the proofs, and the code and outputs
behind every result added after submission (`rebuttal/`; section *Camera-ready additions* below).

Two experimental beds, one library:

* **cell** — single-cell perturbation prediction. A released set-valued teacher is distilled into a 3.21 M
  set-transformer student; `K` independently seeded students are pooled in prediction space. This bed carries
  both the method claim and the objective-axis test.
* **image** — CIFAR-100 (ResNet32×4 → ResNet8×4) through the official `mdistiller` trainer. This bed carries the
  method claim only, as a cross-domain control, plus the ensemble-distillation and weight-space arms.

The paper's appendix, with the proofs and the full experimental detail, is included as `docs/appendix.pdf`.

Nothing here re-implements a metric. Every score is produced by the teacher authors' released evaluator
(`cell-eval` v0.6.8) or, on the image bed, by the upstream trainer's own evaluation loop.

---

## Quickstart

### 1. No GPU, no dataset, no configuration

Everything below runs on a bare checkout: no `config.env`, no `repos/`, no data. Every number these check is
read from the artifacts shipped in `results/`, `figures/data/` and `rebuttal/results/`. Run them first —
together they are the fastest way to confirm the checkout is intact.

```bash
bash check_release.sh                      # the release's own gate: identity, paths, byte-compile, imports
python3 verify/verify_A_symbolic.py        # symbolic/numeric checks of the three propositions
python3 verify/verify_B_adversarial.py     # the same claims re-attacked at their degenerate limits
python3 verify/verify_E_camera_ready.py    # every number added or changed in revision, against rebuttal/results
python3 rebuttal/proof_checks.py           # every identity and inequality used in the proofs, numerically
bash set_distill/tests/run_all.sh          # the self-contained CPU unit tests (loss primitives, WKD-F port)
```

The four `verify`/`proof_checks` scripts need only `numpy`, `scipy` and `sympy`. The unit tests need `torch`
(CPU is enough), as does gate 4 of `check_release.sh`, which reports `skip` rather than failing when `torch` is
absent. Each script exits 0 when it is satisfied and prints its own summary line; `check_release.sh` exits with
the number of failed gates, and `run_all.sh` with the number of tests that ran and failed — a test whose inputs
this release does not ship is reported as SKIP, with the reason, and a skip is not a pass.

Three checks want the run tree and say so instead of pretending: the `[DATA]` block of `verify_A_symbolic.py`
and the run-tree block of `verify_D_supplement.py` skip without `$SCD_RUNS`, and `verify_C_provenance.py` needs
it throughout (it reads the emitted `.h5ad` files), so that one is not runnable from the shipped artifacts
alone.

### 2. With a GPU and the data

```bash
cp config.env.example config.env && $EDITOR config.env   # the only file that knows about your machine
bash setup_third_party.sh                                # clone the pinned upstream checkouts into repos/
bash runners/build_tx1.sh                                # training environment
bash runners/build_state_v0102.sh                        # scoring environment (cell-eval + the teacher CLI)
bash check_release.sh                                    # re-run the gate, now with gate 4 live
```

`runners/_env.sh` refuses to proceed if `config.env` is missing or if `SCD_DATA`, `SCD_RUNS` or `SCD_WORK` is
empty, so a misconfigured run fails at second zero rather than forty minutes in. Every runner in the claim table
below, and everything under `rebuttal/` except `proof_checks.py`, needs both a GPU and the data.

Rounds A-D were written against the submitted manuscript. Checks that the revision overtook are not deleted: they
are reported as RETIRED (or, in round B, RESOLVED where the revision adopted the finding) with the reason, and the
revised numbers are certified by round E. `verify_D_supplement.py` exits 1 only on known
defects it lists as XFAIL, each with the measured value.

`docs/DATA.md` says how to obtain each input; `ENVIRONMENT.md` pins the two environments and lists every
variable anything here reads; `THIRD_PARTY.md` pins every upstream checkout to a commit.

### 3. Running the SLURM scripts

The flat runners in `runners/` launch processes directly and need no scheduler. The batch scripts
(`runners/lab_slurm/*.sh`, `image_kd/slurm_*.sh`, `image_kd/ask13_distill.sbatch`) are submitted with:

```bash
bash runners/slurm_submit.sh image_kd/slurm_imgkd_cifar100.sh --job-name=scd_imgkd-res56res20-kd
```

No `#SBATCH` line in this release names a queue, an account or a node. Slurm does not expand shell variables in
those lines, so a directive that mentions one is submitted as literal text and is silently wrong rather than
rejected — the campaign's own scripts carried exactly that defect, together with a `--nodelist` pin to one of its
machines, and both are gone. What is left in the directives is what the job needs (`--gres`, `--mem`,
`--cpus-per-task`, `--time`, `--array`) and an `--output` path relative to the submit directory.

`slurm_submit.sh` supplies the rest from `config.env`, through the input environment variables `sbatch(1)`
documents: `SCD_SLURM_PARTITION` → `SBATCH_PARTITION` (`-p`), `SCD_SLURM_ACCOUNT` → `SBATCH_ACCOUNT` (`-A`),
`SCD_SLURM_QOS` → `SBATCH_QOS`, `SCD_SLURM_CONSTRAINT` → `SBATCH_CONSTRAINT` (`-C`), `SCD_SLURM_RESERVATION` →
`SBATCH_RESERVATION`. An empty entry is left unset, so your cluster's default applies, and an `SBATCH_*` you
export yourself is kept. Per `sbatch(1)` an environment variable overrides a script directive and a command-line
option overrides the environment, so anything after the script name wins over both. Plain `sbatch` works just as
well if you export those variables and `mkdir -p logs` yourself: Slurm opens the `--output` file before the
script's first line runs and will not create the directory, which is the other thing the wrapper does.

Two of them submit but do not run to completion, and are a record rather than an entry point: every script
under `lab_slurm/`, and `image_kd/slurm_imgkd_cifar100.sh`, sources `runners/lab_slurm/preflight.sh`, which in
turn sources `c2s_distill/protocol.sh` — a file of the earlier campaign that is not part of this release — so
the body stops at that line. The flat runners reproduce the same arms, and the claim table below names the one
for each number. `image_kd/slurm_ensemble.sh` and `image_kd/ask13_distill.sbatch` do not source it and run as
shipped.

---

## Where each claim in the paper comes from

| Paper | Claim | Run this |
|---|---|---|
| Table 1, Fig. 2 | $K{=}5$ pool $+0.0179$ over an **exactly output-size-matched** control | `runners/kcurve.sh` (emits K=1…14 on one shared control block; K=1 and K=5 are two of its points) and `runners/ens_dupctl.sh` (the same checkpoint's cells duplicated to the K=5 count) |
| Sec. Result | three **disjoint** pools of $K{=}4$, each beating its own members and its own best member | `runners/ens_replicates.sh` |
| Eq. (5), Table 3 | the pool-size law $c_\infty + v/K$ and the $26\%$ averageable share | `runners/kcurve_unbiased.sh`, fitted in `verify/derive_constants.py` (`kcurve_unbiased_fit`) |
| Sec. Snapshots | five runs × two snapshots ≈ ten runs, at half the training | `experiments/m7_fewshot_distill.py --ensemble_from … --ensemble_snapshots` |
| Prop. 1 | pooling and the $W_2$ barycenter score identically to $3.2{\times}10^{-5}$ | `experiments/m7_fewshot_distill.py --ensemble_from … --ensemble_barycenter`; driver `runners/bary_target.py` |
| Table 2 | the objective axis, each arm trained to convergence, paired by seed | seeds 0-2 (0-4 for five arms): `runners/run_beyondw_full.sh` (WKD-F baseline + entropic OT), `run_mmd_bw.sh`, `run_ccc_lambda.sh`, `run_ccc_decay.sh`, `run_rb.sh`, `run_calib.sh`, `run_ratio.sh`, `run_tie_escalation.sh`. The camera-ready rows (every arm at $n{=}5$, Eq. (19), sliced W, shape residual) are re-emitted and re-scored by `rebuttal/` -- see *Camera-ready additions* |
| Props. 2–3 | the uniform-weighting expansion and the first-moment cap | `verify/verify_A_symbolic.py`; the two inputs $\lVert z_c\rVert^2$, $\lVert\Delta_c\rVert^2$ are measured by `verify/derive_constants.py` |
| Sec. Snapshots | matched-parameter monolith (`state_m`) vs five copies of the student | `runners/run_statem_baseline.sh`, `runners/run_statem_lr3e4.sh` |
| Table 4 | CIFAR-100 pool / SWA / soup / KD-from-the-pool | `runners/run_imgkd_ens.sh`, `runners/imgkd_seed.py`, `runners/imgkd_swa.py`, `runners/imgkd_ensdistill.py`, `runners/imgkd_calibration.py`; evaluated by `figures/eval_imgkd_ensemble.py` |
| Table 3 rows 2–4 | the same $c_\infty + v/K$ fit on three CIFAR-100 beds | `runners/imgkd_kcurve.py` |
| Sec. Hygiene | the seed-derived evaluation control block (worth up to $0.0177$) | `runners/score_group.sh` re-scores a fixed checkpoint at a different block; the block is built at `experiments/m7_fewshot_distill.py` from `default_rng(seed + 20260713)` |
| Sec. Hygiene | predicted-cell count moves DE metrics by up to $0.34$ | the non-first-moment metrics of `runners/ens_dupctl.sh`, where the model is held fixed and only the cell count changes |
| — | where the useful member diversity comes from (seed vs objective) | `runners/ens_diversity.sh` |
| Sec. Setting | the teacher's simulated target, regenerable from public inputs | `runners/regen_teacher_sim.sh` (≈1 min of GPU), verified by `runners/regen_and_score.sh` |
| — | the two mechanisms refuted before they cost GPU time | `experiments/pertnorm_probe.py`, `experiments/doseparallel_probe.py` |
| — | the metric's measured noise ceiling $0.9471$ | `experiments/metric_ceiling_probe.py` |
| Figures | every figure in the paper and supplement | `figures/make_fig1_method.py`, `figures/make_figures.py`, `figures/make_fig_crossdomain.py` |

Numbers in `results/` are the aggregated per-seed and per-perturbation outputs behind those tables, so the
statistics can be re-derived without retraining.

---

## Camera-ready additions

### Offset calibration, Eq. (19)

The submitted code drew the calibration fold but never estimated or subtracted the offset $b_0$; the trainer now
implements it. Two flags, used at two different times:

* **Training: `--calib_frac 0.10`** draws the fold $F$ of Eq. (18), 35 of the 347 training perturbations, from a
  dedicated stream `default_rng(seed + 90210)` (`experiments/m7_fewshot_distill.py:3830-3839`). Their real clouds
  are withheld and their teacher clouds kept, so they are supervised exactly as the evaluation perturbations are.
  The fold is recorded in the run's `summary.json` (`calib_perts`) and W&B config.
* **Emission: `--offset_calib`**, on the `--ensemble_from` path (`m7_fewshot_distill.py:4884-4940`). For each
  member it reads the member's *recorded* fold (its `summary.json`, else `--calib_folds_json` keyed by the
  training seed, for runs whose summary predates the record), refuses a missing fold or one that overlaps the
  evaluation perturbations, estimates $b_0=\mathrm{mean}_{p\in F}(\hat\mu_p-\mu^{\mathrm{real}}_p)$ from that
  member's own predictions on block 0, and removes it from every emitted cloud's per-gene mean by the non-negative
  rescale $x\mapsto x\,(m-b_0)/m$ (target clipped at 0; a gene whose mean is 0 stays 0). The log line
  `[offset_calib]` reports $|F|$, $\lVert b_0\rVert^2$ and the number of clipped gene-perturbation means. Off by default; the
  campaign checked that with every new flag off the emitted cells are bitwise identical to the submitted trainer's.

```bash
bash rebuttal/train_arm.sh calib 3                     # a calibration-fold run (seeds 0-2: runners/run_calib.sh)
bash rebuttal/emit_one.sh arm_calibEq19_s3 3 "$SCD_REB_TRAIN/calib_seed3" 1 \
     --offset_calib --calib_frac 0.10 --calib_folds_json "$SCD_REPO/rebuttal/results/calib_folds_wandb.json"
```

`rebuttal/results/calib_folds_wandb.json` is the folds of the five calibration runs as their W&B configs recorded
them (the three original runs' `summary.json` predates the `calib_perts` record). Every row of Table 2 that involves
Eq. (19) is a line of `rebuttal/tasks*.tsv` (`grep calib rebuttal/tasks*.tsv`).

### The proofs

```bash
$SCD_PYTHON rebuttal/proof_checks.py     # numpy + scipy, CPU, a few seconds
```

prints the largest violation of every identity and inequality used in the proofs of Propositions 1-4 over many
random instances (float precision, or sampling error for the Monte-Carlo statements). It guards the algebra; it does
not replace the proofs.

`rebuttal/lean/project` formalizes the six headline results in Lean 4 with Mathlib, with no `sorry` and only
Lean's standard axioms. `README.md` there maps each result to its theorem names. Toolchain:
`leanprover/lean4:v4.36.0-rc2` (`lean-toolchain`); Mathlib at tag `v4.36.0-rc2`, pinned with every transitive
dependency in `lake-manifest.json`. With [elan](https://github.com/leanprover/elan) installed (it reads
`lean-toolchain` and fetches that exact compiler):

```bash
cd rebuttal/lean/project
lake exe cache get        # prebuilt Mathlib .olean files (otherwise lake builds Mathlib from source: hours)
lake build                # builds the Scdistill library; any unproved step is a build error
lake env lean Scdistill/Axioms.lean   # prints the axioms of each of the 13 public theorems:
                                      # [propext, Classical.choice, Quot.sound]
```

Build products (`.lake/`) are not shipped.

### The rebuttal-phase pipeline

All runners source `rebuttal/_env.sh`, which loads `config.env` and defaults the new roots
(`SCD_REB_TRAIN`, `SCD_REB_OUT`, `SCD_REB_RESULTS`, `SCD_DRUG_META`, `SCD_CIFAR_E12`; documented in
`config.env.example`). The checkpoints they re-emit are the frozen-protocol runs under `$SCD_RUNS`.

```bash
bash rebuttal/smoke.sh                              # a K=1 emission must reproduce the K-curve's K1 point (1e-6)
bash rebuttal/train_pack.sh "ratio4:3 rb:3 cccCb05:3 calib:3"   # arms trained in revision (rebuttal/train_arm.sh)
bash rebuttal/run_tasks.sh rebuttal/tasks.tsv 1     # one emission per line: tag, seed, members, score, flags
bash rebuttal/run_tasks.sh rebuttal/tasks.tsv all   #   ... or every line of a task list
$SCD_PYTHON rebuttal/analysis.py armpools           # then the analyses, CPU only
$SCD_PYTHON verify/verify_E_camera_ready.py         # with SCD_REB_OUT set it also re-derives Tables S1 and 2
```

`analysis.py` and `pools.py` write to `$SCD_REB_RESULTS`; the campaign's own outputs ship in `rebuttal/results/`
for comparison. Re-run from this release on the campaign's emissions, thirteen of the fourteen `analysis.py`
outputs are byte-identical to the shipped files (`check` covers every emission present, so it grows as emissions
are added), and `pools.py` reproduces its two to 1e-12. The task lists name members as `$SCD_RUNS/<group>/...` and
`$SCD_REB_TRAIN/<arm>_seed<s>`; one line differs from the campaign's beyond path handling: the K=3 calibrated pool
(`tasks2.tsv`) read its folds from copies of the members' summaries with the W&B fold inserted, and now reads the
same folds, in the same order, through `--calib_folds_json`.

| Paper (camera-ready) | Result | Produce | Analyse | Output (`rebuttal/results/`) |
|---|---|---|---|---|
| Table 2, Table S1, Fig. S2 | every arm at $n{=}5$; Eq. (19) $+0.0145$; sliced W, shape residual | `train_arm.sh {ratio4,rb,cccCb05,calib} {3,4}`, `{shapeC,shapeS} {0..4}`, `resume_shapeC4.sh`; `run_tasks.sh` on `tasks.tsv`, `tasks3.tsv`, `tasks7.tsv`, `tasks8.tsv` | `analysis.py arms`; `build_fig3.py` (Fig. S2) | `arms.json` (`seed_level`) |
| Table S2; supplement per-arm interval table | each arm paired over the 70 perturbations; Bonferroni $p=\min(1,\,m\cdot2P(T_{69}>\lvert t\rvert))$, $m=8$ ($10$ for the two arms added in revision) | as above | `analysis.py arms` | `arms.json` (`per_perturbation_seed_averaged`) |
| supplement per-metric interval table | pool minus its five members, every evaluator metric | `tasks.tsv` (`fac_K5_S256_B1`) and the K-curve | `analysis.py secondary` | `secondary.json` (`pool_minus_its_members`) |
| Table S5 | pooling helps every loss ($+0.0224$ to $+0.0502$, $70/70$ each) | `tasks10.tsv`, `tasks11.tsv` | `analysis.py armpools` | `arm_pools.json`, `arm_pools_rows.tex` |
| Proposition 3, measured | distinct-cell test: cap $0.0064$ $[0.0058,0.0071]$, extrapolated gain $0.0068$, $200\to1000$ gain $0.0057$ vs $0.0058$ | `tasks.tsv` (`mem14_S256_B3`, `mem14_S200_B5`) | `analysis.py nsweep256`, `nsweep` | `nsweep_S256.json`, `nsweep_S200.json` |
| matched-count control with distinct cells | $+0.0217$ / $+0.0216$ over 1000 distinct cells of one checkpoint | `tasks.tsv` (`mem14_S200_B5`) | `analysis.py factorial` | `factorial.json` |
| Propositions 4-5, measured; the 26% share | fit-free $26.4\%$ $[25.5,27.3]\%$, jackknife se $1.0$, $[25.1,28.3]\%$ over 400 re-partitions | `tasks.tsv` (`mem14_S256_B3`) | `analysis.py ambiguity`, `partitions` | `ambiguity.json`, `kcurve_partitions.json` |
| E15, matched parameters on this machine | `state_m` $0.8689$ / $0.8699$; pool $+0.0337$ / $+0.0326$ | `train_arm.sh {statem1,statem3} {0,1,2}`; `tasks12.tsv` | `analysis.py monolith` | `monolith.json` |
| E16, drug classes | all 3 broad and 17 fine classes gain on every perturbation; Kruskal-Wallis $p=0.45$ / $0.97$ | (the K=5 pool of `tasks.tsv`) | `analysis.py moa` (needs `$SCD_DRUG_META`) | `moa.json` |
| Eq. (19) in pools | calibrated $K{=}3$ pool $0.9087$; $K{=}5$ pool $0.9120$, $+0.0094$ | `tasks2.tsv`, `tasks9.tsv` | `pools.py` | `pool_calib.json` |
| perturbed-centroid reference | pooling $+0.045$ / $+0.032$; Eq. (19) $+0.034$ / $+0.0027$ | (the emissions above) | `analysis.py systema` | `systema.json` |
| OT pools, mixed pool | OT27 $K{=}3$ pool ties ($+0.0008$); mixed pool $0.9034$ | `tasks6.tsv` | `pools.py` | `ot_pools.json` |
| secondary and distribution-sensitive metrics | discrimination, energy distance $1.75\to0.02$ | (the emissions above) | `analysis.py secondary`, `distrib` | `secondary.json`, `distrib.json` |
| main "Protocol"; supplement compute paragraph | the median Table 2 run peaks at $188$k steps and stops $200$k later (56 runs) | (the `arm_*` runs) | `analysis.py convergence` | `convergence.json` |
| reimplementation check | `pearson_delta` from stored means = the evaluator's, per perturbation | (every scored emission) | `analysis.py check` | `check.json` |
| pool distillation under WKD-LF; WKD-LF pool (E12/E14) | $76.70$ vs $76.63$; six WKD-LF students pool to $78.84$ | `cifar_stage.sh`; `cifar_e12.sh smoke`, `train`, `pack`, `pooleval` | `cifar_pool_eval.py` | `cifar_e12/pool_*.json`; `cifar_e12.json` (from the students' worklogs, shipped in `cifar_e12/*/worklog.txt`) |
| measured cost | $151$ / $754$ ms per emission; $76$ / $458$ / $317$ ms on CIFAR | -- | `cost_timing.py` (one GPU) | `cost_inference.json` |
| student size | $3.21$M trainable, frozen $6.14$M token table | a trained checkpoint | `param_count.py <ckpt>` | -- |

`cost_training.json` (median $2.1$ h per member) and `cifar_site.json` (the second replication's distilled
students, Table S4) are recorded values (W&B run times; the second site's logs) with no producer in this release.

---

## Layout

```
config.env.example    the only machine-specific file; everything else reads it (see runners/_env.sh)
setup_third_party.sh  clones every upstream dependency at its pinned commit into repos/
check_release.sh      anonymity + byte-compile + import gates
.gitignore            bytecode, config.env, repos/, logs/, and the outputs the scripts generate

set_distill/          the library: loss legs, the student, early stopping, the WKD-F baseline
  energy.py             every objective on the axis of Table 2, each with its source formula and citation
  wkd_baseline.py       WKD-F, the baseline objective of Eq. (4)
  model.py  data.py  train.py  earlystop.py  flow.py  state_teacher.py  eval.py
  tests/                CPU unit tests, including the mutation scripts that check the tests can fail

experiments/          the cell bed
  m7_fewshot_distill.py   the trainer, emission and pooling path — the single entry point for every cell arm
  m7_paired_stat.py       the within-seed / within-perturbation paired tests reported in Tables 1-2
  m1b_build_input.py      builds the control block from the public plate
  *_probe.py              training-free CPU probes (ceiling, post-hoc variance, the two refuted mechanisms)
  _agg_*.py               table aggregation from run artifacts

image_kd/             the CIFAR-100 bed: the shim over the official mdistiller trainer, and its configs
runners/              one launcher per experiment; all paths come from config.env via _env.sh
  slurm_submit.sh       submits a batch script with the cluster settings from config.env (see above)
  lab_slurm/            the original cluster launchers, superseded by the flat runners above — kept as record
verify/               the verification harnesses (A-D: submission; E: camera-ready); every check names what it certifies
rebuttal/             camera-ready additions: analyses, re-emission and training runners, task lists, results,
                      the proof checks and the Lean project (section "Camera-ready additions")
figures/              figure scripts, with build guards that fail rather than draw a stale number
results/              the CSV/JSON artifacts the tables and figures are computed from
c2s_distill/          two shared helpers the trainer imports (the train-to-full protocol guard, W&B logging)
labkit.py             path resolution, effect-size formatting, and the guards that make a silent no-op fail
```

`CODEMAP.md` names every file and the section it serves, including the modules that exist only because the
trainer imports a component from an earlier campaign.

---

## Reading the comments

The comments are the campaign's own, kept as they ran. Three conventions in them will look opaque from outside,
and none is a pointer you can follow:

* **`§`-prefixed tags** (`§6cg`, `§beyondw`, `§ens`) are sections of the authors' internal experiment log, cited
  at the point where a decision was made. That log is not part of this release and the tags are not paper
  sections. Read them as "this was decided, and recorded, elsewhere", and take the surrounding sentence as the
  whole of the argument — the comments are written so that it is.
* **Bare six-digit numbers introduced as a job** (`this cost job 248919`, `supersedes 247956/247957`) are job ids
  from the scheduler the earlier cluster campaign ran on. They identify a run in that log and nothing here.
* **`node-a` / `node-b` / `node-c`** stand for the three machines of that cluster, and a **`paper/`** prefix on a
  path for the campaign's own layout, in which this release's top-level directories sat one level down.
  `paper/main.tex` is the manuscript the verification harnesses were written against. Where such a name appeared
  in a path the code actually reads or writes, it is gone: paths resolve from `config.env` or from the shipped
  location.

Not one of the three is rewritten in bulk, and the ones in the released code are left exactly as the runs saw
them: a mass edit of 700-odd comments would put the code they document at risk for a cosmetic gain, and the tags
are honest provenance — they record that a choice was made deliberately and when. `CODEMAP.md` translates the
campaign's names for the arms, students and beds into the paper's.

## What this code is, and what it is not

**It is the code that ran.** Apart from the path and identity externalisation described below, the executed
files are unmodified, including comments that argue with earlier versions of the campaign and reference
internal section numbers. That is deliberate: rewriting them for presentation would break the correspondence
between the released code and the numbers in the paper. `CODEMAP.md` supplies the translation. One consequence
to know before reading: `set_distill/README.md` documents the earlier feasibility study the library grew out of
— a different teacher, cell line and latent space — and is kept as a record of where the code came from. Its
*Scope and limitations* section states that study's one architectural limit: its perturbation conditioner is a
free embedding lookup carrying no perturbation features, so the held-out-perturbation numbers it reports are not
evidence of generalization. No result in this paper rests on such a claim; `CODEMAP.md` and this file describe
what the released code actually does.

**Paths and identity are externalised, not deleted.** Every absolute path became a `$SCD_*` variable read from
`config.env`; every user, host, account and tracking-entity name is gone. `check_release.sh` fails if one
returns. No result depends on any of it.

**Third-party code is not redistributed.** `setup_third_party.sh` fetches each upstream project at the pinned
commit in `THIRD_PARTY.md` and uses it unmodified; they remain under their own licenses. In particular the
WKD-F feature loss is `ast`-extracted from the official checkout at run time and executed as those exact bytes
rather than transcribed (`runners/wkd_official_entry.py`).

**Scope.** One teacher, one student family, one cell line and one metric family, with cross-domain evidence for
the method half only. The paper states the three limits; the code does not paper over them — the arms that lost
are here with the arms that won.

## License

Code that is ours is released under the MIT License (`LICENSE`). Upstream checkouts fetched by
`setup_third_party.sh` carry their own licenses and are not redistributed here.
