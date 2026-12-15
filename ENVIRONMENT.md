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
