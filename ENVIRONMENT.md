# Environments

Two, deliberately separate, because they pin incompatible Python versions and because the thing that produces
a number must not be the thing that scores it.

| | built by | Python | what runs in it |
|---|---|---|---|
| **train** (`$SCD_ENVS/tx1`) | `runners/build_tx1.sh` | 3.10 | `experiments/m7_fewshot_distill.py` and every cell-side arm; the image bed; all probes, statistics, figures and verification harnesses |
| **score** (`$SCD_ENVS/state_v0102`) | `runners/build_state_v0102.sh` | 3.11 | `cell-eval` (every reported cell-side score) and the teacher CLI used to regenerate the teacher's target |

Both build scripts end in a verification block that imports everything and prints the versions, so a broken
rebuild fails at build time rather than forty minutes into a run. That block exists because a rebuild after an
infrastructure loss once produced an environment missing two dependencies that had originally been installed
by hand.

## Pins that matter

* **`torch==2.7.0`.** The build installs the `cu128` wheel rather than `cu126`: the runs are on Blackwell
  (sm_100) hardware, for which the `cu126` wheels ship no kernels. Same torch version, different CUDA build.
  On earlier hardware, `cu126` at the same torch version is the equivalent choice.
* **`cell-eval` 0.6.8, run in float64.** See the version-sensitivity note in `THIRD_PARTY.md`: at float32 the
  Mann–Whitney U accumulator overflows at this sample size and every differential-expression metric inflates.
  This is the single largest reproduction hazard in the pipeline.
* **`arc-state` is not inference-only.** The *student* imports it: `set_distill/model.py` builds a small
  `StateTransitionPerturbationModel`, so the training environment needs it too.
* **`geomloss`** is required for the entropic-OT arm of Table 2, and **`pot`** for the residual-generator probe.

## Hardware, and what it does and does not change

All runs are on one 8×B200 node, two to three training processes per GPU at about 9.8 GB each. Packing does
not affect numerics: each process has its own CUDA context, seeded initialisation and batch sequence.
Throughput at that packing is roughly 65 steps/s for the baseline and 30 steps/s for the entropic-OT arm, the
latter dispatch-bound rather than FLOP-bound at ≈300-cell clouds. A converged cell-side run reaches its best
validation score near 192k steps and stops near 392k, so budget accordingly on slower hardware; nothing in the
protocol depends on the specific GPU.

The image bed is the upstream CIFAR-100 recipe at its published cost: six seeds × 240 epochs.

## Running without a GPU

`verify/verify_A_symbolic.py` and `verify/verify_B_adversarial.py`, the CPU probes in `experiments/*_probe.py`,
the paired statistics in `experiments/m7_paired_stat.py`, and the `set_distill/tests` unit tests all run on CPU.
The verification harnesses that read run artifacts (`verify_C_provenance.py`, `verify_D_supplement.py`) need
`$SCD_RUNS` populated; the two above do not.

## Every variable this release reads

`config.env` (copied from `config.env.example`, which documents each entry) is the only place a path belongs.
`runners/_env.sh` loads it, refuses to proceed if `SCD_DATA`, `SCD_RUNS` or `SCD_WORK` is empty, and lets an
already-exported variable win, so one run can be redirected without editing the file. `$SCD_CONFIG` points
`_env.sh` at a `config.env` kept somewhere else.

| set in `config.env` | required | read by |
|---|---|---|
| `SCD_REPO` | defaults to the checkout | everything (module and artifact lookup) |
| `SCD_DATA`, `SCD_RUNS`, `SCD_WORK` | yes | everything |
| `SCD_PYTHON`, `SCD_ENVS` | for anything that trains or scores | the runners, `check_release.sh`, `set_distill/tests/run_all.sh` |
| `SCD_DATA_ALT` | only for a data root mounted at different absolute paths on different nodes | `experiments/m5_fair_distillation.py`, `runners/lab_slurm/preflight.sh` |
| `SCD_STATE_CLI` | only to regenerate the teacher's target | `runners/regen_teacher_sim.sh` |
| `SCD_PAPER` | no (defaults to `$SCD_REPO`, where `figures/data/` ships) | `verify/verify_D_supplement.py`, `runners/imgkd_{calibration,swa,kcurve}.py` |
| `SCD_REB_TRAIN`, `SCD_REB_OUT`, `SCD_REB_RESULTS`, `SCD_DRUG_META`, `SCD_CIFAR_E12` | only for `rebuttal/` | `rebuttal/_env.sh`, `analysis.py`, `cifar_*.sh` |
| `SCD_SLURM_PARTITION`, `SCD_SLURM_ACCOUNT`, `SCD_SLURM_QOS`, `SCD_SLURM_CONSTRAINT`, `SCD_SLURM_RESERVATION` | only to submit the batch scripts | `runners/slurm_submit.sh`, which exports them as `SBATCH_*` (README.md, *Running the SLURM scripts*) |
| `WANDB_MODE`, `WANDB_ENTITY`, `WANDB_PROJECT` | no | `c2s_distill/protocol.py`, `wandb_logk.py` |

Per-invocation knobs are read straight from the environment and are **not** in `config.env`, because they
select what a single job does rather than where things live. Each has the default shown, except where a
value is required:

| variable | default | read by |
|---|---|---|
| `ARM` | `kd` (or the array task id's entry) | `image_kd/slurm_imgkd_cifar100.sh` — which arm the job trains |
| `SEED` | upstream's | `image_kd/slurm_imgkd_cifar100.sh` (`EXPERIMENT.SEED`), `experiments/_shrinkage_gate.py` (`0`) |
| `K_SEEDS`, `STUDENT_SEED`, `OUTDIR` | required | `image_kd/ask13_distill.sbatch` — pool members, student seed, output root |
| `EPOCHS`, `EXTRA_ARGS` | `240`, empty | `image_kd/ask13_distill.sbatch` |
| `IMGKD_ROOT`, `IMGKD_GLOB`, `IMGKD_ARCH`, `IMGKD_SEED` | `$SCD_RUNS/imgkd_official`, `$SCD_RUNS/imgkd/**/student_latest`, `resnet8x4`, `0` | `runners/imgkd_{seed,swa,kcurve,calibration,ensdistill}.py` |
| `ENS_GLOB`, `ENS_POOL_SPACE`, `ENS_DISABLE`, `MD_ROOT` | `$SCD_RUNS/imgkd_official/**/student_latest`, `logit`, `0`, `$SCD_REPO/repos/mdistiller` | `runners/imgkd_ensdistill.py` |
| `WKD_ROOT`, `WKDPOOL_GLOB` | required | `rebuttal/wkd_pool_entry.py`, `rebuttal/cifar_pool_eval.py` |
| `EXPECT_MEMBERS` | the task list's count | `rebuttal/cifar_pool_eval.py` |
| `CIFAR_MEMBERS_ROOT` | `$SCD_RUNS/imgkd_official` | `rebuttal/cifar_stage.sh` |
| `STEPS` | `800000` | `rebuttal/train_arm.sh` |
| `SIM`, `TOML`, `LINE` | paths under `$SCD_DATA`; `C32` | `experiments/_shrinkage_gate.py` |
| `AUTO_RECORD_INTERVAL` | `900` (seconds) | `runners/auto_record.py` |
| `WANDB_DIR`, `WANDB_INIT_TIMEOUT_S` | resolved from the run's save_dir; `90` | `c2s_distill/wandb_logk.py` |
| `SSD_BASE`, `RETRY_SSHFS_MAX`, `HF_HOME` / `HF_HUB_CACHE` | unset; `20`; the HF defaults | `runners/lab_slurm/preflight.sh` only |

`SLURM_JOB_ID`, `SLURM_ARRAY_JOB_ID` and `SLURM_ARRAY_TASK_ID` are read where a job records its own id or
selects its arm; Slurm sets them. `CUDA_VISIBLE_DEVICES` and `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` are used with
their standard meanings (the latter so the upstream trainer's `torch.load` accepts the published checkpoints
under torch >= 2.6, without editing the upstream file).
