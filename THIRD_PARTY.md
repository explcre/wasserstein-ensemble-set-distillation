# Third-party code

None of it is redistributed here. `setup_third_party.sh` clones each project into `repos/` at the commit
pinned below and uses it **unmodified**; each remains under its own license. `repos/` is not part of this
release and should not be committed.

| dir | project | pinned commit | what this release uses it for |
|---|---|---|---|
| `repos/WKD` | `JiamingLv/WKD` | `214cf88` | the WKD-F feature loss of Eq. (4), the paper's baseline objective. `runners/wkd_official_entry.py` `ast`-extracts it from this checkout at run time and executes those exact bytes, so the baseline is the published one rather than a transcription. |
| `repos/mdistiller` | `megvii-research/mdistiller` | `a08d46f` | the CIFAR-100 bed: trainer, ResNet32×4 / ResNet8×4 pair, and the published configuration, used untouched except for the seed. |
| `repos/state` | `ArcInstitute/state` | `da4178c` | the student architecture. `set_distill/model.py` builds a small `StateTransitionPerturbationModel`, so the student is the same family as the teacher rather than a generic MLP. |
| `repos/ICML2025_pertmodel_metrics` | `shiftbioscience/ICML2025_pertmodel_metrics` | `b2a75ee` | the authors' own `wmse` / `r2_score_on_deltas`, imported verbatim by `eval_wellcalibrated.py`. Optional: only the secondary well-calibrated-metric analyses need it, and the module degrades loudly rather than silently if it is absent. |

Installed as packages rather than cloned, by `runners/build_state_v0102.sh` (see `ENVIRONMENT.md`):

| package | version | used for |
|---|---|---|
| `cell-eval` | 0.6.8 | **every reported cell-side score.** The primary metric `pearson_delta` is read from this evaluator's own aggregate output; no metric is re-derived here. |
| `arc-state` | release-era pin | the teacher CLI (`state tx infer`), used only by `runners/regen_teacher_sim.sh` to regenerate the teacher's predicted cells from the public checkpoint. |
| `geomloss` | latest at build | the entropic-OT / Sinkhorn-divergence arm of Table 2. |
| `pot` | latest at build | optimal-transport utilities used by the residual-generator probe. |

**Version sensitivity, stated because it changed a result.** The cell-side evaluator must be run at the
release-era stack (`cell-eval` 0.6.8) and in float64. A float32 accumulator in the Mann–Whitney U statistic
overflows at this sample size ($n_1n_2 \approx 9.2\times10^7 > 2^{24}$), which sends tied genes to $p = 0$ and
inflates every differential-expression metric. `ENVIRONMENT.md` records the pin; a later evaluator build gives
different DE numbers for this reason and not because the models changed.
