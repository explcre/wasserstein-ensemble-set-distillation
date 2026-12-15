# Inputs

Every input is public. Two are downloaded, one is derived by a script here from the first two, and one is a
standard image dataset. Nothing is redistributed with this release.

Everything below lands under `$SCD_DATA` (see `config.env.example`).

## 1. The ground-truth plate

```bash
$SCD_PYTHON runners/dl_c26.py     # -> $SCD_DATA/arc_data/tahoe_holdout_h5ad/c26.h5ad
```

The held-out cell line C32 of the public Tahoe-100M release (`arcinstitute/State-Tahoe-Filtered`), 2,098,357
cells × 2000 highly variable genes. Verify on download: the cell line, the drug–dose set, the plate column and
a log1p signature (max ≈ 4.81, p99.9 ≈ 3.07). A file whose max is ≈ 58 is in linear counts, not log1p, and
every downstream number computed from it is wrong — this failure happened once and is now checked at three
points in the pipeline.

**The plate filter is load-bearing.** C32 spans 14 plates and each drug sits on exactly one of them, so drug is
confounded with plate and scoring across plates buys a spurious +0.14. All scoring is on one plate
(`--plate_filter plate10`), which is why the evaluation set is *70 of the 735 held-out perturbations*, not 735.
Say "70 of the 735".

## 2. The teacher

```bash
$SCD_PYTHON runners/dl_teacher.py   # -> $SCD_DATA/arc_state_se/st_hvg_tahoe/...
```

The released STATE few-shot checkpoint (`arcinstitute/ST-HVG-Tahoe`), 108.7 M parameters, together with the
authors' own split file `fewshot/generalization.toml`. The split is read from that file and never guessed:
348 training, 56 validation and 735 test perturbations for line C32. A perturbation appearing in both the test
and validation lists is treated as **test**, which is the conservative direction. `--fewshot_test_only` enforces
that no arm sees a test or validation perturbation's real cells, on the actual perturbation sets and with a
`raise` rather than an `assert` (`python -O` deletes assertions).

## 3. The teacher's predicted cells (derived; ≈1 minute of GPU)

```bash
bash runners/regen_teacher_sim.sh   # -> $SCD_DATA/scdistill_fewshot/C32_simulated_fewshot.h5ad
```

The distillation target: the teacher's own CLI run over the control block. Deterministic given 1 and 2, so it
is regenerated rather than shipped. The receipt it must reproduce: 1138 perturbations × 300 cells = 341,400
cells, control-input signature max 4.82, distributional check p99.9 = 3.593, and full coverage of the held-out
test and validation perturbations. Pushing a certified checkpoint through the regenerate-then-score path
reproduces its score to 3×10⁻¹⁰ (`runners/regen_and_score.sh`).

`--all-perts` is load-bearing: without it the input is entirely control cells, the simulated file contains no
perturbed cells at all, and every distilled arm silently trains on nothing.

## 4. The control block (derived)

```bash
$SCD_PYTHON experiments/m1b_build_input.py   # -> $SCD_DATA/scdistill_m1b_v2/C32_ctrl.h5ad
```

300 DMSO control cells at a fixed seed, drawn from the public plate.

**Read this before comparing any two runs.** The *evaluation* control block is derived from the run seed, and
it is both the model's prediction input and the evaluator's difference reference. Re-scoring one fixed
checkpoint against a different block moves its score by up to 0.0177 — comparable to the entire effect this
paper reports. Every objective-axis number is therefore a within-seed difference, and every ensemble comparison
is emitted at seed 0 so all arms share one block. A comparison across blocks is partly measuring the block.

## 5. CIFAR-100

Fetched by the upstream trainer into `repos/mdistiller/data`. Verify it: 169,001,437 bytes, md5
`eb9058c3a382ffc7106e4002c42a8d85`. A first download here was silently truncated and only the checksum caught
it.

## 6. Drug annotations (only for the drug-class analysis)

`analysis.py moa` (rebuttal/) maps each evaluation perturbation to its drug's mechanism of action using the
drug metadata of the public Tahoe-100M dataset on Hugging Face (`tahoebio/Tahoe-100M`, file
`metadata/drug_metadata.parquet`; 379 drugs, columns `drug`, `moa-broad`, `moa-fine`). Put it at
`$SCD_DRUG_META` (default `$SCD_DATA/tahoe100m_meta/drug_metadata.parquet`). All 70 evaluation drugs must be
present; the analysis refuses to run otherwise.

## Disk

Roughly 40 GB for the inputs above, plus about 2 GB per converged cell-side run under `$SCD_RUNS`. The
rebuttal-phase re-emissions (`rebuttal/run_tasks.sh` over every `tasks*.tsv`) add about 93 GB under
`$SCD_REB_OUT`, most of it predicted cells kept for the distribution-sensitive metrics.
