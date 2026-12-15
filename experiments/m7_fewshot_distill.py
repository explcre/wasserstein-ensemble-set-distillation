"""M7 -- THE STATE PAPER'S OWN FEW-SHOT TAHOE PROTOCOL. Does a STRONG teacher, distilled into a small
DRUG-CONDITIONED student, beat a from-scratch student on the PERTURBATION task, under ARC'S metrics? (6ea)

===============================================================================================================
WHY THIS EXPERIMENT EXISTS, AND WHY EVERY EARLIER ONE COULD NOT ANSWER THE QUESTION
===============================================================================================================
Three defects, each fixed only recently, made every previous single-cell number unable to answer "is a teacher
worth distilling?":

  1. THE TEACHER WAS WEAK (6ea). We distilled from the ZERO-SHOT ST-HVG checkpoint (Arc's own cell-eval:
     pearson_delta 0.6437). Arc also ship the FEW-SHOT checkpoint -- **the STATE paper's actual Tahoe protocol**
     (Methods 4.2.1: train on ~30% of the held-out line's perturbations, test on the rest) -- which scores
     **pearson_delta 0.9195**. That is the teacher a distillation paper should be asking about.
  2. THE STUDENT WAS NOT A PERTURBATION MODEL (6ea). `m5` fits a SEPARATE student per drug with `n_perts=1` and
     `pert_idx` always 0 -- the drug conditioning is INERT. It answers a data-efficiency question, not the
     perturbation-prediction question. This script uses ONE student conditioned on a REAL drug one-hot
     (`m6.make_student`, `n_perts = n_drugs`), as STATE is.
  3. THE TEACHER WAS FED CELLS FROM THE WRONG SPACE (6dx). Its conditioning controls were LINEAR counts; STATE
     predicts in log1p. Both the control cells and the teacher's predicted cells are asserted log1p here.

===============================================================================================================
THE SPLIT IS ARC'S, READ FROM ARC'S FILE -- NEVER GUESSED
===============================================================================================================
`generalization.toml` (shipped with the fewshot release) lists, for `[fewshot."tahoe_holdout.C32"]`, a `test`
list and a `val` list. Everything else the teacher SAW IN TRAINING. Measured against Arc's own c26.h5ad:

    TOML test list        777 perts, of which  735 actually exist in C32   <- 6ea's 735. The HELD-OUT set.
    TOML val list          56 perts (2 of which also appear in `test`)     <- teacher's model selection
    TRAIN (the remainder) 348 perts                                        <- the teacher's C32 training perts

**A pert that appears in BOTH lists is treated as TEST** (never train): the conservative direction.

`--fewshot_test_only` (REQUIRED for a fewshot teacher) means exactly: **score only perts in the TOML `test`
list, and let no arm see the REAL cells of a `test` or `val` pert.** Both are enforced on the actual pert sets
with `raise` (not `assert` -- `python -O` deletes those), not in a comment.

===============================================================================================================
THE PLATE COLLISION -- READ THIS BEFORE QUOTING ANY N (6dt vs 6ea)
===============================================================================================================
c26.h5ad holds C32 across 14 plates and **each drug sits on exactly one plate**, so drug ~= plate and scoring
across plates buys a **+0.14 batch shortcut**. The project's rule (and the `test_scoring_on_c26_REQUIRES_a_
plate_filter` guard) is therefore: OUR arms are scored on ONE plate. But plate10 carries only **95 of C32's
1,138 perts** -- 70 of the 735 test perts and 21 of the 348 train perts.

So the two constraints collide, and the collision is REAL, not cosmetic:

  * EVALUATION is on the test perts that live on the eval plate (**70 of the 735**). Confound-free, but a
    smaller sample than 735. Say "70 of the 735 held-out perts", never "the 735".
  * TRAINING (`--train_plates`):
      `all`  (DEFAULT)  the REAL cells of ALL 348 train perts, wherever they live, each cloud paired with
                        CONTROL CELLS FROM ITS OWN PLATE (so the student learns a drug delta, not a plate
                        offset). This is the only setting in which `realtrain` gets the SAME real-data budget
                        as the teacher (6ea's fairness condition: both arms get the 349 training perts).
      `eval`            real cells from the eval plate only -- strictly plate-matched, but **21 train perts vs
                        the teacher's 348**. That is a 16x data handicap for the TEACHER-FREE BAR, i.e. it is
                        biased IN THE TEACHER'S FAVOUR. The script prints this in caps. Sensitivity arm only.

===============================================================================================================
THE ARMS (identical student, identical gradient budget, identical control pool; ONLY the supervision moves)
===============================================================================================================
  distilled       supervised ONLY by the TEACHER's predicted cells. ZERO real perturbed cells, so no label of a
                  test pert is ever used.
                    * TRANSDUCTIVE (default): the teacher labels every pert, INCLUDING the 735 held-out ones.
                      This is legitimate KD -- the teacher can label any perturbation cheaply and no real label
                      is consumed -- and it is the entire distillation value proposition. It measures "can our
                      KD move the teacher's knowledge into a small model at all".
                    * INDUCTIVE (`--inductive`): the teacher labels ONLY the 348 TRAIN perts; the student must
                      GENERALISE to the held-out ones. Same cloud count as `realtrain`, so it is the cleanest
                      head-to-head: same perts, same budget, only the LABELS differ (predicted vs real).
  realtrain       THE TEACHER-FREE BAR. The same student on the REAL cells of the same TRAIN perts.
  distilled_plus  both.
  teacher         the CEILING: the teacher's own predicted cells for the eval perts.
  mean            the FLOOR: predict zero delta (the control cells themselves).

PRE-REGISTERED (6ea):
  distilled > realtrain  => the FM's cross-cell-line pretraining transfers through KD. The arm LIVES.
  distilled ~ realtrain  => the teacher's knowledge is real (0.92) but our KD cannot move it -- a sharp OPD
                           problem, and exactly the gap a better OPD method must close.
  realtrain >= teacher   => the FM adds nothing over the real data. Report it; the arm is dead.

Everything is scored by **`cell-eval run` (Arc's own MetricsEvaluator)** on the emitted adatas -- their metrics
are primary, ours are an addition (6dn). `--emit_adata` writes one adata_pred/adata_real pair PER ARM, from ONE
run, so every arm is scored on the identical cells, drugs and controls.

Usage (see experiments/slurm_m7_fewshot.sh):
  m7_fewshot_distill.py --truth <c26.h5ad> --plate_filter plate10 --split_toml <generalization.toml>
                        --teacher_sim <C32_simulated_fewshot.h5ad> --fewshot_test_only
                        --emit_adata <dir> --out <dir>
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import math
import sys
from collections import Counter

import h5py
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "set_distill"))
sys.path.insert(0, os.path.join(HERE, "..", "c2s_distill"))   # for wandb_logk (the shared W&B helper)

import labkit  # noqa: E402
import wandb_logk as _wb  # noqa: E402  (crash-proof W&B helper; no-op if wandb unusable)
import protocol as PROTO  # noqa: E402  (§6gz-trainfull: the SHARED c2s_distill train-to-full guard + receipt; cell twin of the NLP protocol)
import metrics as MET  # noqa: E402  (the numpy energy distance -- the eval-side twin of the training loss)
from m1_drug_blindness import _cat_codes, _read_rows, CONTROL  # noqa: E402
from m5_fair_distillation import (  # noqa: E402  -- the AUDITED best-val components, reused verbatim
    apply_null_teacher,
    can_validate,
    kd_loss,
    val_feasibility,
)
from m6_state_protocol import cloud_weights, make_student  # noqa: E402
import flow  # noqa: E402  (§6gj velocity-field distillation; only used when --distill_mode velocity)
from energy import sliced_wasserstein_sq, variance_match_sq  # noqa: E402  (§6gt VISReg centered-shape + variance KD terms)
from energy import sliced_wasserstein_sq_standardized  # noqa: E402  (§6gz-combined the EXACT W2^2 shape RESIDUAL)
from energy import fit_whitener, whitened_energy_distance  # noqa: E402  (§6gw Mahalanobis/whitened KD ground metric)
from energy import fit_gene_gain, sliced_shape_distance  # noqa: E402  (§6gz-combined-fixes F1 per-gene gain + F3 estimator)
from energy import delta_corr_loss  # noqa: E402
from energy import delta_ccc_loss, delta_norm_ratio_loss  # noqa: E402  (§xcell-ccc Lin CCC + anti-collapse norm ratio)  (§6gz-branchA real-cell REWARD: 1 - corr_genes(student delta, real-train delta))
from energy import sinkhorn_divergence, mmd_rbf_sq, median_bandwidth, multiscale_bandwidths  # noqa: E402  (§beyondw entropic-OT via OFFICIAL geomloss + characteristic-kernel MMD, Gretton JMLR'12)
from state_teacher import teacher_features, TEACHER_HIDDEN  # noqa: E402  (§6gz-featalign FitNets teacher hidden feature; loader is imported lazily in main() to keep the state package off the CPU-test import path)
from wkd_baseline import wkdf_loss, wkdf_huber_loss, cosine_decay_weight  # noqa: E402  (§wkdf WKD-F, NeurIPS'24 -- the published moment-matching KD baseline; F2 = ITS OWN cosine leg schedule; wkdf_huber_loss = §6gz-wkdf-battery robust-Huber mean leg)
from _shrinkage_gate import _truncate as _svd_truncate, _gavish_donoho as _svd_gavish_donoho  # noqa: E402  (§corr-teacher REUSE the audited pre-GPU-gate SVD shrinkers VERBATIM -- do not reinvent)
import _fusion as _FU  # noqa: E402  (§fusion the SHARED bias-aware fusion math -- the SAME code the pre-GPU gate scored)
import _laplacian as _LAP  # noqa: E402  (§laplacian the SHARED gene-graph math -- the SAME code the pre-GPU gate validated)
from earlystop import _EarlyStopper  # noqa: E402  (shared patience early-stopper; also used by c2s_distill/gkd_trl.py)

LOG1P_MAX = 15.0          # cell-eval's OWN bound: above this it refuses the data as "not log1p" (6dx)


# =============================================================================================================
# THE SPLIT.  Arc's file, parsed. Never guessed, never hardcoded.
# =============================================================================================================
def load_fewshot_split(toml_path: str, line: str, dataset: str = "tahoe_holdout"):
    """(test, val) pert-name sets for one cell line, read from Arc's `generalization.toml`.

    The fewshot checkpoint TRAINED on every C32 pert that is in NEITHER list. Scoring it on those is the leak
    the `--fewshot_test_only` flag exists to prevent, so this parser is the single source of truth for which
    perts an arm may be scored on, and it reads ARC'S OWN FILE.
    """
    try:
        import tomllib as _toml                                    # py3.11+
        blob = open(labkit.require(toml_path, "Arc's generalization.toml"), "rb").read()
        cfg = _toml.loads(blob.decode())
    except ModuleNotFoundError:
        import tomli as _toml                                      # py3.10 (the tx1 env)
        cfg = _toml.load(open(labkit.require(toml_path, "Arc's generalization.toml"), "rb"))
    key = f"{dataset}.{line}"
    fs = cfg.get("fewshot", {})
    if key not in fs:
        raise SystemExit(f"FATAL: {toml_path!r} has no [fewshot.\"{key}\"] block (has: {sorted(fs)}). "
                         f"Without Arc's split we cannot know which perts the teacher trained on.")
    test = set(fs[key].get("test", []))
    val = set(fs[key].get("val", []))
    if not test:
        raise SystemExit(f"FATAL: [fewshot.\"{key}\"] has an EMPTY test list -- refusing to invent a split.")
    return test, val


def partition_perts(present, test, val, control=CONTROL):
    """Split the perts PRESENT in the data into TEST / VAL / TRAIN, and PROVE the partition is a partition.

    * TEST  = present & the TOML test list. These are the held-out perts. NO arm may see their real cells.
    * VAL   = present & the TOML val list, minus TEST (a pert in BOTH lists is treated as TEST -- the
              conservative direction: it is never trainable). Arc used these for model selection, so they are
              not clean held-out perts either, and no arm trains on them.
    * TRAIN = everything else (minus the control). These are the perts the teacher SAW, and they are exactly
              the real-cell budget the TEACHER-FREE BAR is entitled to (6ea's fairness condition).

    `raise`, not `assert`: `python -O` deletes asserts, and this is the guard that keeps a test pert out of a
    training set.
    """
    present = set(present) - {control}
    TEST = present & set(test)
    VAL = (present & set(val)) - TEST
    TRAIN = present - TEST - VAL
    if TRAIN & (TEST | VAL):
        raise RuntimeError("SPLIT IS NOT A PARTITION: a train pert is also in test/val.")
    if not TEST:
        raise SystemExit("FATAL: no TOML test pert is present in the data -- nothing to score.")
    return {"TEST": TEST, "VAL": VAL, "TRAIN": TRAIN}


def filter_arms(arms: dict, arms_csv):
    """§6gz-arm-concurrency DEFAULT-INERT trainable-arm filter (the primitive the concurrent-GPU wrapper fans on).

    `arms_csv is None` (the default) => return `arms` UNCHANGED (the SAME object) so the run is byte-identical to
    now. Otherwise restrict to the named CSV subset, PRESERVING `arms`' original insertion order (deterministic
    loop order, independent of the order names are listed on the command line). An unknown name is a HARD error
    that lists the valid arms -- teacher/mean are always-emitted pseudo-arms, never trainable, so they are not
    valid names here. This runs AFTER the arms dict / leg-weights / whiteners / gains / val-feasibility gate are
    all built over the FULL set, so a kept arm's training call is byte-identical whether it runs alone or in the
    full sequential loop (test_arm_concurrency.py proves it end-to-end; mutate_arm_concurrency.py guards it).
    """
    if arms_csv is None:
        return arms
    want = [a.strip() for a in arms_csv.split(",") if a.strip()]
    unknown = [a for a in want if a not in arms]
    if unknown:
        raise SystemExit(
            f"--arms names {unknown} not among this run's trainable arms {sorted(arms)}. "
            f"(teacher/mean are always-emitted pseudo-arms, not valid --arms names.)")
    kept = {a: arms[a] for a in arms if a in want}     # ORIGINAL dict order, NOT the CLI order
    print(f"[arms] --arms filter active: training {list(kept)} "
          f"(of the full built set {list(arms)}; teacher/mean pseudo-arms still emitted).", flush=True)
    return kept


def assert_no_test_leak(real_train_perts, split, what: str):
    """The ONE invariant this experiment stands on: NO arm trains on the REAL cells of a held-out pert.

    Checked on the actual pert SETS, and raised (not asserted). A `distilled` arm may still be supervised by
    the TEACHER'S PREDICTIONS for a test pert -- that consumes no label and is the transductive-KD setting --
    but a single REAL test cell in any training set would make every number here worthless.
    """
    bad = set(real_train_perts) & (set(split["TEST"]) | set(split["VAL"]))
    if bad:
        raise RuntimeError(
            f"TEST LEAK in {what}: {len(bad)} held-out pert(s) reached a REAL-cell training set "
            f"(e.g. {sorted(bad)[:2]}). Refusing to report a number from a leaked run.")


def assert_reward_targets_train_only(reward_perts, split, what: str):
    """§6gz-branchA THE MAKE-OR-BREAK FIREWALL. The real-cell REWARD leg's targets (`Δ_realtrain`) MUST come from
    TRAIN perts ONLY -- provably DISJOINT from the 70 held-out TEST perts and Arc's VAL perts. A single eval-pert
    real delta in the reward would hand the student the very mean-delta the transductive eval withholds and
    fabricate the entire result (`design/beyond_teacher.md` §1b). Checked on the actual pert set, and RAISED
    (`python -O` deletes asserts, and this is the leak guard the whole Branch-A number stands on)."""
    bad = set(reward_perts) & (set(split["TEST"]) | set(split["VAL"]))
    if bad:
        raise RuntimeError(
            f"REWARD LEAK in {what}: {len(bad)} held-out pert(s) reached the REAL-cell reward target "
            f"(e.g. {sorted(bad)[:2]}). The Branch-A reward may use TRAIN perts only. Refusing to run.")


def assert_reward_delta_disjoint_eval(reward_delta_idx, eval_pert_idx, what: str):
    """§6gz-branchA re-prove the firewall on the ACTUAL dict handed to the trainer: no EVAL-pert drug index may be a
    key of the reward-target dict, so the reward can never be applied on (or read the real cells of) a scored pert.
    `reward_delta_idx` = the drug indices keyed in `reward_delta`; `eval_pert_idx` = the 70 held-out eval drug
    indices. RAISED, not asserted. This is the in-arm assertion the brief requires (`the reward never touches an
    eval-pert's cells`), checked at the point the dict is built rather than trusted."""
    bad = sorted(set(reward_delta_idx) & set(eval_pert_idx))
    if bad:
        raise RuntimeError(
            f"REWARD-DELTA LEAK in {what}: {len(bad)} eval drug index(es) (e.g. {bad[:2]}) are keys of the "
            f"real-cell reward target. The reward dict must contain TRAIN drug indices only. Refusing to run.")


def assert_featalign_targets_train_only(feat_perts, split, what: str):
    """§6gz-featalign THE MAKE-OR-BREAK FIREWALL (FitNets twin of assert_reward_targets_train_only). The FitNets
    feature leg reads the TEACHER's `_token_features` conditioned on these perts; they MUST be TRAIN perts ONLY --
    provably DISJOINT from the 70 held-out TEST perts and Arc's VAL perts. Reading a held-out pert's teacher
    feature (an injective-linear image of the held-out mean-delta) would hand the student the very signal the
    transductive eval withholds. Checked on the actual pert set, and RAISED (`python -O` deletes asserts, and this
    is the leak guard the whole feature-align number stands on)."""
    bad = set(feat_perts) & (set(split["TEST"]) | set(split["VAL"]))
    if bad:
        raise RuntimeError(
            f"FEATALIGN LEAK in {what}: {len(bad)} held-out pert(s) reached the teacher-FEATURE target "
            f"(e.g. {sorted(bad)[:2]}). The feature-align leg may use TRAIN perts only. Refusing to run.")


def assert_featalign_index_disjoint_eval(feat_index_idx, eval_pert_idx, what: str):
    """§6gz-featalign re-prove the firewall on the ACTUAL {student_drug_idx: teacher one-hot idx} map handed to the
    trainer: no EVAL-pert drug index may be a key, so the feature leg can never fire on (or read the teacher
    feature of) a scored pert. `feat_index_idx` = the drug indices keyed in the teacher-pert-index; `eval_pert_idx`
    = the 70 held-out eval drug indices. RAISED, not asserted -- the in-arm assertion the brief requires (`the
    teacher features come from train perts only`), checked at the point the map is built rather than trusted."""
    bad = sorted(set(feat_index_idx) & set(eval_pert_idx))
    if bad:
        raise RuntimeError(
            f"FEATALIGN-INDEX LEAK in {what}: {len(bad)} eval drug index(es) (e.g. {bad[:2]}) are keys of the "
            f"teacher-pert-index. The feature-align map must contain TRAIN drug indices only. Refusing to run.")


def assert_denoise_targets_train_only(denoise_perts, split, what: str):
    """§corr-teacher THE MAKE-OR-BREAK FIREWALL (twin of assert_reward/featalign_targets_train_only). The optimal
    low-rank shrinkage fits its SVD basis on the P x G teacher-delta matrix of THESE perts; they MUST be TRAIN
    perts ONLY -- provably DISJOINT from the 70 held-out TEST perts and Arc's VAL perts. A single eval-pert delta
    row in the SVD would let a held-out pert's mean-delta shape the low-rank basis the denoised TRAIN targets are
    reconstructed in, leaking held-out structure into the supervision. Checked on the actual pert set, and RAISED
    (`python -O` deletes asserts, and this is the leak guard the whole corr-teacher number stands on)."""
    bad = set(denoise_perts) & (set(split["TEST"]) | set(split["VAL"]))
    if bad:
        raise RuntimeError(
            f"DENOISE LEAK in {what}: {len(bad)} held-out pert(s) reached the teacher-delta SVD input "
            f"(e.g. {sorted(bad)[:2]}). The denoiser may be fit on TRAIN perts only. Refusing to run.")


def assert_denoise_index_disjoint_eval(denoise_index_idx, eval_pert_idx, what: str):
    """§corr-teacher re-prove the firewall on the ACTUAL {drug_idx: (G,) mean-shift} map handed to the trainer:
    no EVAL-pert drug index may be a key, so the denoise shift can never fire on (or be built from) a scored
    pert's teacher target. `denoise_index_idx` = the drug indices keyed in the shift map; `eval_pert_idx` = the
    70 held-out eval drug indices. RAISED, not asserted -- the in-arm assertion checked at the point the map is
    built rather than trusted (the trainer's per-cloud `d in shift` guard is the second line of the same defence)."""
    bad = sorted(set(denoise_index_idx) & set(eval_pert_idx))
    if bad:
        raise RuntimeError(
            f"DENOISE-INDEX LEAK in {what}: {len(bad)} eval drug index(es) (e.g. {bad[:2]}) are keys of the "
            f"teacher-denoise shift map. The shift map must contain TRAIN drug indices only. Refusing to run.")


def assert_fusion_targets_train_only(fus_perts, split, what: str):
    """§fusion THE MAKE-OR-BREAK FIREWALL (twin of assert_denoise_targets_train_only). The bias-aware fusion reads
    the REAL cells of THESE perts to build the fused mean target mu_hat; they MUST be TRAIN perts ONLY -- provably
    DISJOINT from the 70 held-out TEST perts and Arc's VAL perts. A single eval-pert real-cell mean in the fusion
    would fold a held-out pert's mean-delta into the supervision the transductive eval withholds and fabricate the
    result. Checked on the actual pert set, and RAISED (`python -O` deletes asserts, and this is the leak guard the
    whole fusion number stands on)."""
    bad = set(fus_perts) & (set(split["TEST"]) | set(split["VAL"]))
    if bad:
        raise RuntimeError(
            f"FUSION LEAK in {what}: {len(bad)} held-out pert(s) reached the teacher+real fusion input "
            f"(e.g. {sorted(bad)[:2]}). The fusion may read TRAIN perts only. Refusing to run.")


def assert_fusion_index_disjoint_eval(fusion_index_keys, eval_pert_idx, what: str):
    """§fusion re-prove the firewall on the ACTUAL {(drug_idx, source): (G,) shift} map handed to the trainer: no
    EVAL-pert drug index may be a key, so the fusion shift can never fire on (or be built from) a scored pert.
    `fusion_index_keys` = the (drug_idx, source) keys of the shift map; `eval_pert_idx` = the 70 held-out eval drug
    indices. RAISED, not asserted -- the in-arm assertion checked at the point the map is built (the trainer's
    per-cloud `(d, src) in fusion_shift` guard is the second line of the same defence)."""
    bad = sorted({int(d) for (d, _s) in fusion_index_keys} & set(eval_pert_idx))
    if bad:
        raise RuntimeError(
            f"FUSION-INDEX LEAK in {what}: {len(bad)} eval drug index(es) (e.g. {bad[:2]}) are keys of the "
            f"teacher+real fusion shift map. The shift map must contain TRAIN drug indices only. Refusing to run.")


def assert_laplacian_graph_train_only(graph_perts, split, what: str):
    """§laplacian THE MAKE-OR-BREAK FIREWALL (twin of assert_fusion_targets_train_only). The gene co-expression
    Laplacian L is built from the CELLS of THESE perts (+ their own-plate control); they MUST be TRAIN perts ONLY --
    provably DISJOINT from the 70 held-out TEST perts and Arc's VAL perts. A single eval-pert's cells in the
    gene-gene correlation would let a held-out perturbation's co-expression structure shape the smoothness prior the
    student is regularized toward, leaking held-out structure into the objective. Checked on the actual pert set,
    and RAISED (`python -O` deletes asserts, and this is the leak guard the whole Laplacian number stands on)."""
    bad = set(graph_perts) & (set(split["TEST"]) | set(split["VAL"]))
    if bad:
        raise RuntimeError(
            f"LAPLACIAN LEAK in {what}: {len(bad)} held-out pert(s) reached the gene-graph cell source "
            f"(e.g. {sorted(bad)[:2]}). The Laplacian may be built from TRAIN perts + control only. Refusing to run.")


def assert_laplacian_index_disjoint_eval(lap_index_idx, eval_pert_idx, what: str):
    """§laplacian re-prove the firewall on the ACTUAL set of drug indices the regularizer FIRES on: no EVAL-pert
    drug index may be a member, so the Dirichlet-energy penalty can never be applied on a scored pert (an eval-pert
    transductive teacher cloud finds `d not in lap_train_idx` and receives no penalty). `lap_index_idx` = the drug
    indices the penalty is gated on; `eval_pert_idx` = the 70 held-out eval drug indices. RAISED, not asserted --
    the in-arm assertion checked at the point the set is built (the trainer's per-cloud `d in lap_train_set` guard is
    the second line of the same defence). NB: L reads NO label -- the penalty scores only the student's OWN output
    against a train/ctrl-built graph -- but the gating is proven train-only anyway, matching every other aux leg."""
    bad = sorted(set(lap_index_idx) & set(eval_pert_idx))
    if bad:
        raise RuntimeError(
            f"LAPLACIAN-INDEX LEAK in {what}: {len(bad)} eval drug index(es) (e.g. {bad[:2]}) are in the "
            f"Laplacian-penalty train-pert set. It must contain TRAIN drug indices only. Refusing to run.")


def assert_mixup_targets_train_only(mix_perts, split, what: str):
    """§mixup THE MAKE-OR-BREAK FIREWALL (twin of assert_laplacian_graph_train_only / assert_reward_targets_train_
    only). Perturbation-mixup samples pairs (p,q) from THESE perts and interpolates their TEACHER means as the
    vicinal target; they MUST be TRAIN perts ONLY. Mixing in -- or interpolating toward -- a held-out TEST/VAL
    pert would let its identity/response shape the training signal, i.e. exactly the leak `assert_no_test_leak`
    forbids for the training set, on the mixup axis. Checked on the actual pert set, and RAISED (`python -O`
    deletes asserts, and this is the leak guard the whole mixup number stands on)."""
    bad = set(mix_perts) & (set(split["TEST"]) | set(split["VAL"]))
    if bad:
        raise RuntimeError(
            f"MIXUP-TARGET LEAK in {what}: {len(bad)} held-out pert(s) would be mixed into training "
            f"(e.g. {sorted(bad)[:2]}). Mixup pairs must be drawn from TRAIN perts only. Refusing to run.")


def assert_mixup_index_disjoint_eval(mix_index_keys, eval_pert_idx, what: str):
    """§mixup SECOND FIREWALL LINE (twin of assert_laplacian_index_disjoint_eval): re-prove on the ACTUAL drug-index
    keys of the mixup target dict handed to the trainer -- the ONLY perts a vicinal step can ever sample p,q (and the
    scramble null's r) from -- that NO eval-pert drug index is a member, so a mixup step can never touch a held-out
    pert. `mix_index_keys` = the mixup target dict's keys; `eval_pert_idx` = the 70 held-out eval drug indices.
    RAISED, not asserted (the trainer's `mixup_pool = keys of mixup_mu_t` sampling is the second line of the same
    defence)."""
    bad = sorted(set(int(k) for k in mix_index_keys) & set(int(e) for e in eval_pert_idx))
    if bad:
        raise RuntimeError(
            f"MIXUP-INDEX LEAK in {what}: {len(bad)} eval drug index(es) (e.g. {bad[:2]}) are in the mixup "
            f"target dict -- a vicinal step could sample a held-out pert. It must hold TRAIN drug indices only. "
            f"Refusing to run.")


def fusion_active(args) -> bool:
    """§fusion is the bias-aware teacher+real fusion ON? True iff --fusion_mode is one of iv/ba/ba_dn. DEFAULT
    (`off`) => False => the fused arm never appears and every other arm is byte-identical."""
    return getattr(args, "fusion_mode", "off") != "off"


def build_fusion_shift(SIM, REAL_TRAIN, ctrl_by_pert, fus_perts, didx, mode, real_for_target=None):
    """§fusion build the {(train_drug_idx, source): (G,) mean-leg shift = mu_hat - mu_source} map for the fused arm.

    mu_hat = mu_teacher + w*(mu_real - mu_teacher) is the bias-variance-aware FUSION of the teacher's and real cells'
    per-gene means (design/bias_aware_fusion.md; `_fusion.fusion_weight` builds the per-gene weight w for the mode:
    iv = inverse-variance, ba = James-Stein bias-aware, ba_dn = ba with mu_real LOW-RANK DENOISED first). For
    'ba_dn' the P x G REAL delta matrix (mu_real - own-plate control) is optimally denoised (Gavish-Donoho, the
    audited _shrinkage_gate shrinker) BEFORE fusing, so the few-cell real leg is cleaned first (the §fusion-GATE's
    only passing mode). Variances are per-gene expression variances (shift-invariant, so control-free).

    The shift is ADDED to a cloud's per-gene MEAN target: a TEACHER cloud gets (mu_hat - mu_teacher), a REAL cloud
    gets (mu_hat - mu_real) -- so BOTH TRAIN-pert clouds' mean legs are redirected to the SHARED fused mu_hat, while
    their per-gene STD legs are EXACTLY unchanged (adding a constant per-gene vector to every cell is std-invariant).
    Redirecting BOTH is what makes the student's mean target EQUAL mu_hat and makes the arm reduce to dps EXACTLY
    when w == the cell-count weight n_r/(n_t+n_r) (the audit sanity: fuse_mean(...,count_pool_weight) == mu_pool).

    Returns (shift_map, receipt). Keyed by (drug_idx, "teacher"/"real"). `fus_perts` MUST already be TRAIN-only and
    present in BOTH SIM and REAL_TRAIN (the caller firewall-asserts this); `ctrl_by_pert` = {pert: (G,) own-plate
    control mean} (only used by ba_dn). REUSES the audited _svd_gavish_donoho VERBATIM.

    `real_for_target` (DEFAULT None => REAL_TRAIN, i.e. NO-OP) is the real-cell dict used to BUILD mu_hat (the
    fusion weight + denoise); the real-cloud shift always targets the ACTUAL real cloud mean `mu_r` (from
    REAL_TRAIN). The two coincide by default, so the map is byte-identical when it is not passed. The NULL control
    (--fusion_scramble) passes a PERMUTED real dict here: mu_hat for pert p is then built from a WRONG pert's real
    cells (teacher stays with p), so a gain that survives it is generic, not per-pert real knowledge (the gate's null)."""
    _rt = real_for_target if real_for_target is not None else REAL_TRAIN               # real used to BUILD mu_hat
    mu_t = {p: SIM[p].mean(0).astype(np.float64) for p in fus_perts}
    var_t = {p: SIM[p].var(0).astype(np.float64) for p in fus_perts}
    n_t = {p: int(len(SIM[p])) for p in fus_perts}
    mu_r = {p: REAL_TRAIN[p].mean(0).astype(np.float64) for p in fus_perts}          # raw real cloud mean (the STD leg)
    mu_r_tgt = {p: _rt[p].mean(0).astype(np.float64) for p in fus_perts}             # real used to build mu_hat
    var_r = {p: _rt[p].var(0).astype(np.float64) for p in fus_perts}
    n_r = {p: int(len(_rt[p])) for p in fus_perts}
    mu_r_used, receipt = dict(mu_r_tgt), f"fusion mode={mode}"                        # iv/ba fuse the RAW target real
    if mode == "ba_dn":
        Dr = np.stack([mu_r_tgt[p] - np.asarray(ctrl_by_pert[p], np.float64) for p in fus_perts])   # (P,G) real delta
        Drhat, autorank = _svd_gavish_donoho(Dr)
        mu_r_used = {p: Drhat[i] + np.asarray(ctrl_by_pert[p], np.float64) for i, p in enumerate(fus_perts)}
        receipt = f"fusion mode=ba_dn (real delta Gavish-Donoho denoised, auto-rank {autorank})"
    shift = {}
    for p in fus_perts:
        w = _FU.fusion_weight(mode, mu_t[p], mu_r_used[p], var_t[p], n_t[p], var_r[p], n_r[p])   # per-gene weight
        mu_hat = _FU.fuse_mean(mu_t[p], mu_r_used[p], w)                              # the shared fused mean target
        shift[(didx[p], "teacher")] = (mu_hat - mu_t[p]).astype(np.float32)          # teacher cloud -> mu_hat
        shift[(didx[p], "real")] = (mu_hat - mu_r[p]).astype(np.float32)             # real cloud -> mu_hat (raw mu_r)
    return shift, receipt


def laplacian_active(args) -> bool:
    """§laplacian is the gene-manifold graph-Laplacian regularizer ON? True iff --laplacian_gamma > 0. DEFAULT
    (0.0) => the `distilled_plus_wkdf_lap` arm never appears, L is never built, and every other arm is byte-identical."""
    return getattr(args, "laplacian_gamma", 0.0) > 0.0


def build_gene_laplacian(real_train, ctrl_pools, graph_perts, k, normalized, scramble_seed=None):
    """§laplacian build the (G, G) gene co-expression graph Laplacian L from CONTROL+TRAIN cells ONLY (the firewall).

    Pools the real cells of `graph_perts` (TRAIN perts) with the control-cell pools `ctrl_pools` (their own plates)
    -- the SAME CONTROL+TRAIN cell set the §laplacian-GATE validated -- and calls `_laplacian.gene_graph_laplacian`
    (the IDENTICAL shared code), so the graph the student is regularized on IS the graph the gate cleared. L is the
    normalized L_sym (or combinatorial) of a symmetric k-NN gene-gene correlation graph. Reads NO eval/held-out cell.

    `scramble_seed` (DEFAULT None => NO-OP) is the gene-permuted-GRAPH NULL (--laplacian_scramble): relabel L's nodes
    by a fixed random gene permutation, keeping the graph STRUCTURE but MIS-ALIGNING it to the genes. A gain that
    survives it is generic low-pass smoothing, NOT the co-expression structure (the gate's decisive Test-2 control).

    Returns (L (G, G) float32, receipt). `graph_perts` MUST already be TRAIN-only (the caller firewall-asserts)."""
    cells = np.concatenate([np.asarray(real_train[p], dtype=np.float32) for p in graph_perts]
                           + [np.asarray(c, dtype=np.float32) for c in ctrl_pools.values()], axis=0)
    L = _LAP.gene_graph_laplacian(cells, k=int(k), normalized=bool(normalized)).astype(np.float32)
    receipt = f"L_{'sym' if normalized else 'comb'} k={k} from {cells.shape[0]} CONTROL+TRAIN cells"
    if scramble_seed is not None:
        perm = np.random.default_rng(int(scramble_seed)).permutation(L.shape[0])
        L = np.ascontiguousarray(L[np.ix_(perm, perm)])                              # relabel nodes (structure kept)
        receipt += " [GENE-PERMUTED-GRAPH NULL]"
    return L, receipt


def denoise_active(args) -> bool:
    """§corr-teacher is the correlation-consistent-teacher denoiser ON? True iff mode=gd (parameter-free, needs no
    rank) OR a positive truncation rank was given. DEFAULT (rank 0, mode truncate) => False => the denoise arms
    never appear and every other arm is byte-identical."""
    return getattr(args, "teacher_denoise_mode", "truncate") == "gd" or getattr(args, "teacher_denoise_rank", 0) > 0


def build_denoise_shift(SIM, ctrl_cells, dn_perts, didx, mode, rank):
    """§corr-teacher build the {train_drug_idx: (G,) mean-leg shift} map = (mu_hat - mu) for each TRAIN pert, where
    mu is the teacher's per-pert mean and mu_hat is its OPTIMALLY DENOISED value from low-rank shrinkage of the
    P x G teacher-DELTA matrix D (delta = per-pert teacher mean - control mean, the pearson_delta geometry).

    The shift is added to the teacher cloud's per-gene MEAN target in the WKD-F loss: since adding a constant
    per-gene vector to every cell leaves the per-gene STD exactly unchanged, this moves ONLY the mean leg to the
    denoised target mu_hat = mu + (D_hat - D), and the std leg is untouched (design/correlation_consistent_teacher.md).

    Returns (shift_map, receipt_str). shift_map is EMPTY (=> byte-identical dead trainer branch) when a truncation
    rank >= min(P,G) is requested (full-rank truncation is the identity -> no denoising). REUSES the audited
    _shrinkage_gate._truncate / _gavish_donoho VERBATIM. `dn_perts` MUST already be the TRAIN-only, SIM-present
    perts (the caller firewall-asserts this)."""
    M = np.stack([SIM[p].mean(0) for p in dn_perts]).astype(np.float64)      # (P, G) teacher per-pert mean
    ctrl_mean = np.asarray(ctrl_cells, dtype=np.float64).mean(0)             # (G,) teacher control mean
    D = M - ctrl_mean                                                        # (P, G) teacher delta matrix
    if mode == "gd":
        Dhat, autorank = _svd_gavish_donoho(D)
        receipt = f"Gavish-Donoho parameter-free shrink (auto-rank {autorank})"
    else:
        r = int(rank)
        if r >= min(D.shape):
            return {}, f"truncate r={r} >= min(P,G)={min(D.shape)} => IDENTITY (denoise inert, byte-identical)"
        Dhat = _svd_truncate(D, r)
        receipt = f"truncate rank r={r}"
    shift = (Dhat - D).astype(np.float32)                                    # (P, G) = mu_hat - mu, per TRAIN pert
    return {didx[p]: shift[i] for i, p in enumerate(dn_perts)}, receipt


def apply_denoise_shift(target, shift):
    """Move a teacher cloud's per-gene MEAN to the denoised target by ADDING the shrinkage correction
    (mu_hat - mu). Adding a constant per-gene vector to every cell shifts the per-gene MEAN by exactly `shift`
    and leaves the per-gene STD unchanged (std is shift-invariant), so only the WKD-F mean leg is redirected to
    mu_hat (§corr-teacher). THE SIGN IS LOAD-BEARING: `+` moves toward the denoised (lower-noise) delta; `-`
    would move toward a NOISIER target and invert the whole method -- this seam exists so a test can pin the sign."""
    return target + shift


def laplacian_penalty(pred, ctrl, L):
    """§laplacian the graph DIRICHLET ENERGY delta^T L delta of the student's per-batch MEAN-DELTA
    delta = mean(pred) - mean(ctrl), in the RAW gene space L was built in. It is >= 0 (L is PSD) and it is ADDED to
    the loss (a smoothness PENALTY that pushes the student toward manifold-smooth deltas). THE SIGN IS LOAD-BEARING:
    negating it would REWARD rough (high-frequency) deltas and invert the whole method. A pure function so a test can
    pin the formula/space/sign against the numpy oracle `_laplacian.dirichlet_energy`. `pred` (b,G) is the student's
    predicted cells and `ctrl` (b,G) the control batch (the SAME raw clouds the reward leg uses -- NOT the feat_gain'd
    pn/tn, since L lives in raw gene space and the quadratic form is not scale-invariant); grad flows via pred.mean(0)."""
    delta = pred.mean(0) - ctrl.mean(0)
    return delta @ (L @ delta)


# =============================================================================================================
# §mixup PERTURBATION-MIXUP VICINAL DISTILLATION (design/pert_mixup_wkdf.md). A default-inert WKD-F training
# augmentation on the PROVEN frontier (generalization to held-out perturbations, §beat-wkdf-DECISIVE): for a
# fraction of steps, feed the student a MIXED drug-conditioning d_mix = lam*e_p + (1-lam)*e_q of two TRAIN perts
# and match its mixed-condition mean to the INTERPOLATED teacher target lam*mu_p + (1-lam)*mu_q under the SAME
# WKD-F mean leg (std leg unchanged). Vicinal-risk minimization (mixup, Zhang ICLR'18; manifold-mixup, Verma
# ICML'19) constrains the drug->delta map toward perturbation-SMOOTH solutions -- the one thing that plausibly
# transfers to unseen perts. The pure math lives here so a test/mutant can pin the interpolation + the mean leg.
# =============================================================================================================
def mixup_active(args) -> bool:
    """§mixup is perturbation-mixup vicinal distillation ON? True iff --mixup_frac > 0. DEFAULT (0.0) => the
    `distilled_plus_wkdf_mixup` arm never appears, NO mixup step ever fires, and every other arm is byte-identical."""
    return getattr(args, "mixup_frac", 0.0) > 0.0


def build_mixup_targets(SIM, mix_perts, didx):
    """§mixup build the {train_drug_idx: (G,) teacher per-pert MEAN} the interpolated vicinal target is formed from.
    mu_p = mean over the teacher's predicted cells SIM[p] for TRAIN pert p -- the SAME teacher cloud the dps arm
    already distills, so there is NO new teacher forward (the design's reuse). The mixup step matches the student's
    mixed-condition mean to `mixup_interpolate(mu_p, mu_q, lam)`. `mix_perts` MUST be TRAIN-only + SIM-present (the
    caller firewall-asserts via assert_mixup_targets_train_only). Returns {drug_idx: (G,) float32}."""
    return {didx[p]: SIM[p].mean(axis=0).astype(np.float32) for p in mix_perts}


def build_mixup_pert_vec(pert_dim, p, q, lam, device=None, dtype=None):
    """§mixup the MIXED drug-conditioning one-hot  d_mix = lam*e_p + (1-lam)*e_q  (perturbation-mixup, Zhang
    ICLR'18; manifold-mixup, Verma ICML'19): a (pert_dim,) CONVEX combination of two drug one-hots, fed to the
    student as a SOFT `pert_emb` (StateSetStudent.forward(pert_vec=...)) so the conditioning is probed BETWEEN the
    two training perts. EXACTLY TWO nonzeros (lam at p, 1-lam at q) summing to 1 for p != q; p == q collapses to a
    plain one-hot of weight 1. THE CONVEXITY IS LOAD-BEARING: the SAME lam must weight p here AND in
    mixup_interpolate's target, or the smoothness constraint pairs a conditioning with the wrong target."""
    v = torch.zeros(int(pert_dim), device=device, dtype=dtype)
    v[int(p)] = v[int(p)] + float(lam)
    v[int(q)] = v[int(q)] + (1.0 - float(lam))
    return v


def mixup_interpolate(mu_p, mu_q, lam):
    """§mixup the INTERPOLATED teacher target  lam*mu_p + (1-lam)*mu_q  (the SAME lam that built d_mix). Pure so a
    test pins it against an independent oracle; the convex weighting MUST match build_mixup_pert_vec's (lam on p)."""
    return float(lam) * mu_p + (1.0 - float(lam)) * mu_q


def mixup_mean_leg(pred_mix, target_mean, ratio):
    """§mixup the WKD-F MEAN leg (std leg unchanged) between the student's mixed-condition cloud `pred_mix` (b,G)
    and the interpolated teacher mean `target_mean` (G,):  ratio * sum_g (mean_g[pred_mix] - target_mean_g)^2.
    BIT-FOR-BIT the mean term of set_distill/wkd_baseline.wkdf_loss (ratio * ((A.mean(0)-B.mean(0))**2).sum()) with
    the interpolated vector standing in for a teacher cloud's mean -- so the vicinal leg is the SAME discrepancy
    dps's mean leg uses, at the SAME `ratio`, adding NO new hyperparameter. The std leg is deliberately ABSENT: a
    per-gene std does not interpolate linearly, and the design constrains only the (linear) mean map's smoothness.
    Matching absolute means EQUALS matching mean-DELTAS here (the shared control mean cancels since the convex
    weights sum to 1). grad flows via pred_mix.mean(0); `target_mean` is a detached teacher target."""
    return float(ratio) * ((pred_mix.mean(dim=0) - target_mean) ** 2).sum()


# =============================================================================================================
# §genfrontier THE GENERALIZATION-FRONTIER FAMILY (design/generalization_frontier.md). Four default-inert arms
# that keep the STATE teacher, the state_xs student, the WKD-F loss (distilled_plus_wkdf base), the split and the
# pearson_delta eval ALL IDENTICAL to dps, and change ONLY the OPTIMIZATION GEOMETRY so the student lands in
# flatter, more transferable minima. SWA/EMA are POST-HOC weight-averaging + val-selection (they do NOT touch the
# opt trajectory, so their trained trajectory is byte-identical to dps and the arm is NEVER worse than dps on the
# val criterion by construction). SAM/Fisher-SAM change the UPDATE (an ascent step of radius rho, then the
# gradient there). The pure math lives in these helpers so a test/mutant can pin the norm/constraint/sign.
# =============================================================================================================
def sam_epsilon(grads, rho, fisher=False, asam=False, params=None, eps=1e-12):
    """§genfrontier the sharpness-aware ASCENT perturbation eps for a flat gradient list (each a param's .grad,
    or None), given radius `rho`. It moves the weights to the worst-case point of the rho-ball where SAM takes
    its gradient.

      * Euclidean SAM (Foret et al., ICLR'21):  eps = rho * g / ||g||_2      (steepest ascent, ||eps|| = rho).
      * Fisher-SAM / natural-gradient (Kim et al. 2022, the Riemannian one):  eps = rho * F^{-1}g / sqrt(g^T
        F^{-1} g), preconditioned by the DIAGONAL empirical Fisher F_i = 1 + g_i^2/mean(g^2) -- a SCALE-FREE,
        matrix-inverse-free estimate (the mean-normalisation makes it independent of the gradient scale, so it
        cannot silently collapse to Euclidean SAM the way a fixed 1+eta*g^2 would on a converged net). It is
        steepest ascent in the INFORMATION geometry of the parameters: sharp (large-|g|, high-curvature)
        directions get a SMALLER perturbation and flat ones a SAM-like one, and it satisfies eps^T F eps = rho^2.
      * §genfamily ASAM / ADAPTIVE SAM (Kwon et al., ICML'21):  eps = rho * T_w^2 g / ||T_w g||_2 with the
        element-wise normalisation operator T_w = diag(|w|) (so eps_i = rho * w_i^2 g_i / sqrt(sum_j w_j^2 g_j^2)).
        This rescales the perturbation by each WEIGHT'S magnitude, making the sharpness measure SCALE-INVARIANT to
        the per-parameter/per-layer re-parametrisations Euclidean SAM is sensitive to -- often a stronger flat-minima
        signal than vanilla SAM. It satisfies ||T_w^{-1} eps|| = rho (the adaptive-ball radius). Needs the WEIGHTS
        `params` (aligned to `grads`); a param with `p.grad is None` maps to None.

    PURE (no param mutation) so a test pins the norm/constraint and the Fisher/ASAM reweighting against a hand
    oracle. `rho <= 0` (or an all-None/all-zero gradient) returns all-None -- a no-op, so the caller's off-path is
    byte-identical. The tiny `eps` floors the normaliser (a converged, near-zero gradient) so it never divides by 0.
    Returns a list aligned to `grads` (None where the grad is None). `asam` and `fisher` are mutually exclusive."""
    valid = [g for g in grads if g is not None]
    if rho <= 0.0 or not valid or sum(float((g * g).sum()) for g in valid) <= 0.0:
        return [None for _ in grads]
    if asam:
        # ASAM (Kwon ICML'21): rescale by T_w=diag(|w|). eps_i = rho * w_i^2 g_i / sqrt(sum_j w_j^2 g_j^2). The
        # w_i^2 factor (= T_w^2) makes the ascent scale-invariant to per-weight re-parametrisation, and dividing by
        # ||T_w g|| keeps it on the adaptive rho-ball (||T_w^{-1} eps|| = rho). Needs the weights aligned to grads.
        if params is None:
            raise ValueError("sam_epsilon(asam=True) needs the weights `params` (aligned to grads) for T_w=diag(|w|)")
        tg2 = 0.0
        for p, g in zip(params, grads):
            if g is not None:
                tg2 += float(((p * p) * (g * g)).sum())          # sum_j w_j^2 g_j^2 = ||T_w g||^2
        scale = rho / (math.sqrt(tg2) + eps)
        return [None if g is None else (scale * (p * p) * g) for p, g in zip(params, grads)]
    if fisher:
        cnt = sum(g.numel() for g in valid)
        mean_g2 = sum(float((g * g).sum()) for g in valid) / max(1, cnt)      # scale of the diagonal Fisher
        precond, quad = [], 0.0
        for g in grads:
            if g is None:
                precond.append(None)
                continue
            F = 1.0 + (g * g) / (mean_g2 + eps)                               # diagonal Fisher F_i (scale-free)
            d = g / F                                                         # F^{-1} g
            quad += float((g * d).sum())                                      # g^T F^{-1} g
            precond.append(d)
        scale = rho / (math.sqrt(quad) + eps)
        return [None if d is None else (scale * d) for d in precond]
    norm = math.sqrt(sum(float((g * g).sum()) for g in valid)) + eps
    return [None if g is None else (rho * g / norm) for g in grads]


def swa_average_states(states, ref):
    """§genfrontier the Stochastic Weight Averaging (Izmailov et al. 2018) mean of a list of state_dicts `states`
    (the tail of the training trajectory), returning ONE averaged state_dict. FLOATING-point tensors (the weights,
    plus any constant float buffers such as llama's rotary inv_freq -- which average to themselves) are averaged;
    NON-float tensors (int/bool buffers) cannot be meaningfully averaged and are copied from `ref` (the best-val
    single-point state), which is also the fallback when `states` is empty. Flat-minima proxy: the centre of the
    converged tail generalises better than any single iterate. Returned on the SAME devices as `ref`."""
    if not states:
        return {k: v.clone() for k, v in ref.items()}
    out = {}
    n = len(states)
    for k, rv in ref.items():
        if torch.is_floating_point(rv):
            acc = states[0][k].to(rv.device, torch.float32).clone()
            for s in states[1:]:
                acc += s[k].to(rv.device, torch.float32)
            out[k] = (acc / n).to(rv.dtype)
        else:
            out[k] = rv.clone()                                              # int/bool buffer: not averageable
    return out


# =============================================================================================================
# §genfamily THE BOLDER GENERALIZATION-METHOD FAMILY v2 (design/generalization_family_v2.md). FIVE MORE
# default-inert arms on the SAME WKD-F base (distilled_plus_wkdf) -- SAME teacher/student/loss/split/metric,
# only an added optimizer/regularizer -- spanning generalization MECHANISMS the campaign has not yet tried:
# ADAPTIVE/GAP sharpness (ASAM, GSAM), STOCHASTIC-CONSISTENCY (R-Drop), FEATURE DECORRELATION (VICReg), and a
# STACK (Fisher-SAM + SWA). ASAM reuses sam_epsilon (asam=True); the STACK reuses the SAM + SWA seams whole.
# The pure math for GSAM/R-Drop/VICReg lives in these helpers so a test/mutant can pin it against a hand oracle.
# =============================================================================================================
def gsam_gradients(clean, perturbed, alpha, eps=1e-12):
    """§genfamily GSAM surrogate-gap update gradient (Zhuang et al., ICLR'22). Given the CLEAN gradient g = grad
    at w and the PERTURBED gradient g_s = grad at the SAM ascent point w+eps (both flat lists, aligned, None-safe),
    return the descent gradient  g_s - alpha * g_perp,  where g_perp is the component of the CLEAN gradient
    ORTHOGONAL to g_s (g_perp = g - <g,g_s>/||g_s||^2 * g_s, the projection removed GLOBALLY across all params).
    Descending this DESCENDS the perturbed (sharpness-aware) loss while ASCENDING the surrogate gap along the
    orthogonal direction -- i.e. it also shrinks the sharpness gap (perturbed - clean), GSAM's whole point.
    `alpha == 0` returns g_s unchanged (the plain-SAM limit), so a test can pin non-decorativeness. The projection
    is global (one scalar over all params) exactly as SAM's norm is global. PURE (no param mutation)."""
    dot = 0.0
    norm2 = 0.0
    for c, p in zip(clean, perturbed):
        if p is None:
            continue
        norm2 += float((p * p).sum())
        if c is not None:
            dot += float((c * p).sum())
    coef = dot / (norm2 + eps)                                    # <g, g_s> / ||g_s||^2 (global projection)
    out = []
    for c, p in zip(clean, perturbed):
        if p is None:
            out.append(None)
            continue
        g_par = coef * p                                          # component of clean g PARALLEL to g_s
        g_perp = (c - g_par) if c is not None else (-g_par)       # ... and the ORTHOGONAL remainder
        out.append(p - alpha * g_perp)                            # descend g_s, ascend the gap along g_perp
    return out


def rdrop_consistency(pred_a, pred_b):
    """§genfamily R-Drop stochastic-consistency penalty (Liang et al., NeurIPS'21). The student's forward is
    STOCHASTIC (STATE injects blur noise per call), so two forward passes on the SAME control batch give two
    independent VIEWS pred_a, pred_b (each (b,G)); return the MSE between their per-gene MEAN-DELTAS. Because both
    views share the SAME control cells, the control mean cancels in the difference, so the mean-delta MSE EQUALS
    `mean_g (mean_b[pred_a] - mean_b[pred_b])^2` -- the consistency term that pulls the two stochastic views
    together (dropout's role here is played by STATE's per-call noise, the model has no dropout layers). PURE."""
    return ((pred_a.mean(dim=0) - pred_b.mean(dim=0)) ** 2).mean()


def vicreg_penalty(Z, std_coeff=25.0, cov_coeff=1.0, gamma_target=1.0, eps=1e-4):
    """§genfamily VICReg variance+covariance regularizer on a student HIDDEN representation `Z` ((b, H) batch of
    per-cell backbone features), Bardes et al. ICLR'22 (invariance term dropped -- single view here, no augmented
    pair). Keeps the features non-collapsed and decorrelated so they transfer better to unseen perturbations:

      * VARIANCE (hinge-anti-collapse):  v = mean_j max(0, gamma_target - sqrt(Var(Z_j) + eps))   over the H dims,
        pushing every feature dimension's per-batch std ABOVE gamma_target (=1) so no dimension collapses to a
        constant.
      * COVARIANCE (decorrelation):      c = (1/H) * sum_{i != j} Cov(Z)_{i,j}^2,  driving the OFF-diagonal of the
        feature covariance to zero so the H dimensions carry non-redundant information.

    Returns `std_coeff * v + cov_coeff * c` at VICReg's published coefficient ratio (25:1); the trainer multiplies
    the whole thing by the single calibrated knob `vicreg_gamma`. Var uses the batch (unbiased) variance; a batch
    of 1 cell cannot estimate covariance, so H<2 or b<2 returns 0 (a no-op). PURE (reads only the student rep)."""
    b, H = Z.shape[0], Z.shape[1]
    if b < 2 or H < 1:
        return Z.sum() * 0.0                                      # keep it a graph-connected zero (b<2: no variance)
    std = torch.sqrt(Z.var(dim=0, unbiased=True) + eps)           # (H,) per-dim std over the batch
    v = torch.clamp(gamma_target - std, min=0.0).mean()           # hinge: push every dim's std >= gamma_target
    Zc = Z - Z.mean(dim=0, keepdim=True)
    cov = (Zc.t() @ Zc) / (b - 1)                                 # (H,H) feature covariance
    off = cov - torch.diag(torch.diag(cov))                       # off-diagonal only (decorrelation target)
    c = (off ** 2).sum() / H
    return std_coeff * v + cov_coeff * c


def rkd_relation_loss(pred, tgt, ctrl, gene_idx):
    """§genfamily RELATIONAL-KD distance leg (Park et al. CVPR'19 "RKD"; Xu et al. 2025 LDRLD). WKD-F matches the
    per-gene MARGINALS (mean, std) of the delta; RKD instead matches the pairwise RELATION STRUCTURE among genes
    of the mean-delta -- a higher-order property the diagonal-Gaussian loss cannot see. On a sampled set of genes
    `gene_idx` (S of them): take the student and teacher MEAN-DELTAS  sd = mean(pred)-mean(ctrl), td =
    mean(tgt)-mean(ctrl)  (the control cancels in every pairwise difference below, but is kept for clarity),
    restrict to the S genes, form the S x S pairwise-DISTANCE matrices D_s[i,j]=|sd_i-sd_j|, D_t likewise,
    NORMALISE each by its own mean (RKD's scale-free distance-wise potential), and return the MSE between them.
    Matching normalised gene-gene distances rewards the DE-relational structure the DE-family metrics score.
    PURE so a test pins it against a hand oracle."""
    sd = (pred.mean(dim=0) - ctrl.mean(dim=0))[gene_idx]          # (S,) student mean-delta on the sampled genes
    td = (tgt.mean(dim=0) - ctrl.mean(dim=0))[gene_idx]           # (S,) teacher mean-delta on the sampled genes
    Ds = (sd.unsqueeze(0) - sd.unsqueeze(1)).abs()               # (S,S) student pairwise gene distances
    Dt = (td.unsqueeze(0) - td.unsqueeze(1)).abs()               # (S,S) teacher pairwise gene distances
    Ds = Ds / (Ds.mean() + 1e-12)                                # RKD scale-free normalisation (by mean distance)
    Dt = Dt / (Dt.mean() + 1e-12)
    return ((Ds - Dt) ** 2).mean()


def crd_infonce(s, t_bank, pos_idx, tau):
    """§genfamily CONTRASTIVE-KD InfoNCE leg (Tian et al. ICLR'20 "CRD"; BicKD 2026). Pull the student's per-pert
    representation `s` ((G,) mean-delta of the CURRENT train pert) toward its OWN teacher representation and PUSH
    it away from OTHER TRAIN perts' teacher representations `t_bank` ((P, G) teacher mean-deltas; row `pos_idx` is
    the positive == this pert's teacher). COSINE similarity / temperature `tau` as the InfoNCE logits; the loss is
    the cross-entropy that the positive row is the match. This makes the student's per-pert delta DISCRIMINATIVE
    across perts (a generalization-promoting structure WKD-F's per-pert moment matching does not impose). THE
    FIREWALL: `t_bank`/`pos_idx` are built from TRAIN perts ONLY (caller-asserted), and the caller fires this leg
    ONLY when the sampled drug is a TRAIN pert -- so no held-out pert's representation ever enters the contrast.
    PURE so a test pins the InfoNCE against a hand oracle."""
    s_hat = s / (s.norm() + 1e-12)
    t_hat = t_bank / (t_bank.norm(dim=1, keepdim=True) + 1e-12)   # (P,G) row-normalised teacher reps
    logits = (t_hat @ s_hat) / tau                               # (P,) cosine sims / temperature
    return torch.nn.functional.cross_entropy(logits.unsqueeze(0), torch.tensor([int(pos_idx)], device=s.device))


def wkdf_std_loss(A, B, cmean, ratio=2.0, tau=1.0, eps=1e-5, unbiased=True):
    """§genfamily LOGIT-STANDARDIZATION mean leg (Sun et al. CVPR'24), keeping WKD-F's std leg. WKD-F's MEAN leg
    matches ABSOLUTE per-gene means; this replaces it by a Z-SCORED mean-DELTA match: standardize each cloud's
    mean-delta ACROSS GENES before the MSE, so the leg rewards the METRIC-SHAPED (correlation) structure the raw
    MSE does not. With  delta = mean_cells(cloud) - cmean  (cmean the shared per-gene control mean in the SAME
    bed), z(v) = (v - mean_g v) / (tau * std_g(v) + eps):

        mean_leg = sum_g (z(delta_A) - z(delta_B))^2   (= 2G(1 - Pearson_genes) at tau=1 with population std,
                                                         so this IS the metric/correlation loss, now full-trainable)
        std_leg  = sum_g (sqrt(Var_g[A]+eps) - sqrt(Var_g[B]+eps))^2   (UNCHANGED from wkdf_loss)

    Returns `ratio * mean_leg + std_leg`. `tau` (STD_TAU) is the CVPR'24 temperature scaling the per-pert std
    (tau=1 = the plain per-pert z-score). Differentiable in A; B/cmean are no-grad targets. PURE."""
    def _z(v):
        return (v - v.mean()) / (tau * v.std(unbiased=False) + eps)
    delta_a = A.mean(dim=0) - cmean
    delta_b = B.mean(dim=0) - cmean
    mean_leg = ((_z(delta_a) - _z(delta_b)) ** 2).sum()
    a_std = torch.sqrt(A.var(dim=0, unbiased=unbiased) + eps)
    b_std = torch.sqrt(B.var(dim=0, unbiased=unbiased) + eps)
    std_leg = ((a_std - b_std) ** 2).sum()
    return ratio * mean_leg + std_leg


# =============================================================================================================
# §crossfield-dg THE DOMAIN-GENERALIZATION / INVARIANCE FAMILY (design/crossfield_dg_flow.md). ONE default-inert
# arm on the dps WKD-F base that targets the PROVEN frontier (generalization to held-out PERTS) directly, by
# treating each TRAIN pert as a DOMAIN and adding an inter-pert INVARIANCE penalty. We pick IRMv1 (Arjovsky et al.
# 2019) over Fish/gradient-matching (Shi ICLR'22): Fish needs a meta inner-loop (per-domain SGD then a Reptile-
# style outer step) that does NOT fit this single-optimizer, one-cloud-per-step trainer without restructuring it,
# whereas IRMv1's dummy-scale gradient penalty drops in as a pure ADDED LOSS LEG in the exact "add a term to the
# loss" pattern the genfamily legs already use (default-inert, testable, firewall-gated). The pure math lives here.
# =============================================================================================================
def irm_penalty(risks, scale):
    """§crossfield-dg IRMv1 invariance penalty (Arjovsky et al. 2019, "Invariant Risk Minimization").

    Given a list of per-ENVIRONMENT scalar RISK tensors `risks` -- each a differentiable function of a SHARED
    dummy-scale `classifier' `scale` (a leaf tensor holding 1.0 with requires_grad=True) -- return the mean over
    environments of the SQUARED gradient of the risk w.r.t. `scale`:  mean_e (dR_e/dscale |_{scale=1})^2. This is
    the IRMv1 surrogate for `the optimal classifier is the SAME across environments': a predictor for which a
    per-environment rescale cannot lower any environment's risk has a zero penalty, so minimising it pushes the
    student toward structure that is INVARIANT across the training perturbations (and therefore transfers to
    held-out ones). The gradient is taken with create_graph=True so the penalty is itself differentiable w.r.t.
    the student parameters that produced the risks (that is what makes it a trainable regulariser, not a metric).

    An environment whose risk does not depend on `scale` contributes 0 (allow_unused, treated as a zero grad) --
    it is never silently dropped. PURE (no parameter mutation); a test pins it against an analytic quadratic-risk
    oracle whose dR/dscale is known in closed form."""
    sq = []
    for r in risks:
        g, = torch.autograd.grad(r, scale, create_graph=True, allow_unused=True)
        if g is None:
            g = torch.zeros((), device=scale.device, dtype=scale.dtype)
        sq.append(g ** 2)
    return torch.stack(sq).mean()


def dg_active(args) -> bool:
    """§crossfield-dg is the domain-generalization / IRM-invariance arm ON? True iff --dg_lambda > 0. DEFAULT
    (0.0) => the `distilled_plus_wkdf_dg` arm never appears, NO invariance penalty ever fires, and every other
    arm is byte-identical."""
    return getattr(args, "dg_lambda", 0.0) > 0.0


def genfamily_active(args) -> bool:
    """§genfamily is ANY of the eight bolder-family arms ON? True iff an ASAM radius, a GSAM alpha, an R-Drop
    lambda, a VICReg gamma, the Fisher-SAM+SWA stack, an RKD gamma, a CRD gamma, or logit-standardization is
    requested. DEFAULT (all off) => none of the eight arms appears and every other arm is byte-identical."""
    return (getattr(args, "asam_rho", 0.0) > 0.0
            or getattr(args, "gsam_alpha", 0.0) > 0.0
            or getattr(args, "rdrop_lambda", 0.0) > 0.0
            or getattr(args, "vicreg_gamma", 0.0) > 0.0
            or getattr(args, "rkd_gamma", 0.0) > 0.0
            or getattr(args, "crd_gamma", 0.0) > 0.0
            or bool(getattr(args, "logit_std", False))
            or getattr(args, "sinkhorn_gamma", 0.0) > 0.0     # §beyondw entropic-OT (geomloss) leg
            or getattr(args, "mmd_gamma", 0.0) > 0.0          # §beyondw characteristic-kernel MMD leg
            or getattr(args, "metric_align_gamma", 0.0) > 0.0  # §6gz-metalign cross-gene delta-correlation leg
            or getattr(args, "ccc_gamma", 0.0) > 0.0           # §xcell-ccc Lin concordance leg
            or getattr(args, "dnorm_gamma", 0.0) > 0.0         # §xcell-ccc anti-collapse delta-norm-ratio leg
            or genfamily_stack_active(args))


def genfamily_stack_active(args) -> bool:
    """§genfamily is the Fisher-SAM + SWA STACK arm ON? Requires the explicit --fishersam_swa flag AND all three
    reused ingredients present: a SAM radius, the Fisher preconditioning, and an SWA fraction. DEFAULT off."""
    return (bool(getattr(args, "fishersam_swa", False))
            and getattr(args, "sam_rho", 0.0) > 0.0
            and bool(getattr(args, "sam_fisher", False))
            and getattr(args, "swa_frac", 0.0) > 0.0)


def genfrontier_active(args) -> bool:
    """§genfrontier is ANY generalization-frontier arm ON? True iff a SWA fraction, an EMA-selection, or a SAM
    radius is requested. DEFAULT (all off) => none of the four arms appears and every other arm is byte-identical."""
    return (getattr(args, "swa_frac", 0.0) > 0.0
            or (getattr(args, "ema_select", False) and getattr(args, "ema_decay", 0.0) > 0.0)
            or getattr(args, "sam_rho", 0.0) > 0.0)


def arm_genfrontier_dispatch(arm: str, args) -> dict:
    """§genfrontier the OPTIMIZER kwargs the main() ARM LOOP forwards to `train_multidrug_matched`, per arm, as a
    pure testable function (twin of arm_fusion_dispatch/arm_laplacian_dispatch). The genfrontier knobs are wired
    ONLY into their own arm; EVERY other arm -- above all the RAW `distilled_plus_wkdf` sibling the paired +delta
    is measured against -- gets the INERT defaults, so its trainer call is byte-identical and its optimiser is the
    plain Adam trajectory. `ema_decay` is passed through UNCHANGED for every arm (its observed-only diagnostic is
    preserved); only `ema_select` flips the EMA shadow from observed-only to a val-selected candidate, and only
    for the ema arm.

      distilled_plus_wkdf_swa        -> swa_frac       (average the last swa_frac of the trajectory; val-select)
      distilled_plus_wkdf_ema        -> ema_select     (val-select the EMA shadow at its own --ema_decay)
      distilled_plus_wkdf_sam        -> sam_rho                          (Euclidean SAM)
      distilled_plus_wkdf_fishersam  -> sam_rho + sam_fisher             (Fisher / natural-gradient SAM)
      any (with --sam_random)        -> sam_random on the ACTIVE sam arm (the random-direction NULL control)
    """
    d = {"swa_frac": 0.0, "ema_select": False, "sam_rho": 0.0, "sam_fisher": False, "sam_random": False}
    if arm == "distilled_plus_wkdf_swa":
        d["swa_frac"] = float(getattr(args, "swa_frac", 0.0))
    elif arm == "distilled_plus_wkdf_ema":
        d["ema_select"] = True
    elif arm in ("distilled_plus_wkdf_sam", "distilled_plus_wkdf_fishersam"):
        d["sam_rho"] = float(getattr(args, "sam_rho", 0.0))
        d["sam_fisher"] = (arm == "distilled_plus_wkdf_fishersam")
        d["sam_random"] = bool(getattr(args, "sam_random", False))
    return d


def arm_genfamily_dispatch(arm: str, args) -> dict:
    """§genfamily the OPTIMIZER + LOSS-LEG kwargs the main() ARM LOOP forwards to `train_multidrug_matched` for the
    SEVEN bolder-family arms, per arm, as a pure testable function (twin of arm_genfrontier_dispatch). Every knob
    is wired ONLY into its own arm; EVERY other arm -- above all the RAW `distilled_plus_wkdf` sibling the paired
    +delta is measured against -- gets the INERT defaults, so its trainer call is byte-identical. The three
    SHARPNESS arms populate the SAME sam_rho/sam_fisher/swa_frac/sam_random the SAM seam reads (main() OR-merges
    them with arm_genfrontier_dispatch's, which is inert for these disjoint names); the four LOSS arms populate
    their own leg knob and NOTHING else.

      distilled_plus_wkdf_asam          -> sam_rho=asam_rho, sam_asam=True     (ASAM, adaptive scale-invariant SAM)
      distilled_plus_wkdf_gsam          -> sam_rho, gsam_alpha                 (GSAM, surrogate-gap; Euclidean ascent)
      distilled_plus_wkdf_fishersam_swa -> sam_rho, sam_fisher, swa_frac       (STACK: Fisher-SAM ascent + SWA tail)
      distilled_plus_wkdf_rdrop         -> rdrop_lambda                        (R-Drop stochastic consistency)
      distilled_plus_wkdf_vicreg        -> vicreg_gamma                        (VICReg variance+covariance decorrel.)
      distilled_plus_wkdf_rkd           -> rkd_gamma                           (Relational-KD gene-distance structure)
      distilled_plus_wkdf_crd           -> crd_gamma, crd_tau                  (Contrastive-KD InfoNCE over train perts)
      distilled_plus_wkdf_std           -> logit_std=True, std_tau             (logit standardization, metric-shaped mean leg)
      distilled_plus_wkdf_sinkhorn      -> sinkhorn_gamma, sinkhorn_blur       (§beyondw entropic-OT via OFFICIAL geomloss)
      distilled_plus_wkdf_mmd           -> mmd_gamma, mmd_bw_scale             (§beyondw characteristic-kernel MMD, Gretton'12)
      distilled_plus_wkdf_metalign      -> metric_align_gamma                  (§6gz-metalign cross-gene delta-corr; DIST-style)
      distilled_plus_wkdf_ccc           -> ccc_gamma, dnorm_gamma              (§xcell-ccc Lin CCC + anti-collapse norm ratio)
      any (with --sam_random)           -> sam_random on the ACTIVE sharpness arm (the random-direction NULL control)
    """
    d = {"sam_rho": 0.0, "sam_fisher": False, "sam_random": False, "swa_frac": 0.0, "sam_asam": False,
         "gsam_alpha": 0.0, "rdrop_lambda": 0.0, "rdrop_dropout": float(getattr(args, "rdrop_dropout", 0.1)),
         "vicreg_gamma": 0.0, "rkd_gamma": 0.0,
         "crd_gamma": 0.0, "crd_tau": float(getattr(args, "crd_tau", 0.1)),
         "logit_std": False, "std_tau": float(getattr(args, "std_tau", 1.0)),
         # §beyondw INERT defaults: both legs off => a byte-identical trainer call for every non-beyondw arm.
         "sinkhorn_gamma": 0.0, "sinkhorn_blur": float(getattr(args, "sinkhorn_blur", 0.05)),
         "mmd_gamma": 0.0, "mmd_bw_scale": float(getattr(args, "mmd_bw_scale", 1.0)),
         # §6gz-metalign INERT default: off => a byte-identical trainer call for every non-metalign arm.
         "metric_align_gamma": 0.0,
         # §xcell-ccc INERT defaults: both off => a byte-identical trainer call for every non-ccc arm.
         "ccc_gamma": 0.0, "dnorm_gamma": 0.0, "leg_autobalance": False,
         "ccc_cb_power": float(getattr(args, "ccc_cb_power", 1.0)),
         "ccc_decay_frac": float(getattr(args, "ccc_decay_frac", 0.0)),
         "wkdf_exact_target": bool(getattr(args, "wkdf_exact_target", False))}
    _random = bool(getattr(args, "sam_random", False))
    if arm == "distilled_plus_wkdf_asam":
        d["sam_rho"] = float(getattr(args, "asam_rho", 0.0))
        d["sam_asam"] = True
        d["sam_random"] = _random
    elif arm == "distilled_plus_wkdf_gsam":
        d["sam_rho"] = float(getattr(args, "sam_rho", 0.0))          # Euclidean ascent radius (shared SAM knob)
        d["gsam_alpha"] = float(getattr(args, "gsam_alpha", 0.0))
        d["sam_random"] = _random
    elif arm == "distilled_plus_wkdf_fishersam_swa":
        d["sam_rho"] = float(getattr(args, "sam_rho", 0.0))
        d["sam_fisher"] = True
        d["swa_frac"] = float(getattr(args, "swa_frac", 0.0))
        d["sam_random"] = _random
    elif arm == "distilled_plus_wkdf_rdrop":
        d["rdrop_lambda"] = float(getattr(args, "rdrop_lambda", 0.0))
        d["rdrop_dropout"] = float(getattr(args, "rdrop_dropout", 0.1))
    elif arm == "distilled_plus_wkdf_vicreg":
        d["vicreg_gamma"] = float(getattr(args, "vicreg_gamma", 0.0))
    elif arm == "distilled_plus_wkdf_rkd":
        d["rkd_gamma"] = float(getattr(args, "rkd_gamma", 0.0))
    elif arm == "distilled_plus_wkdf_crd":
        d["crd_gamma"] = float(getattr(args, "crd_gamma", 0.0))
    elif arm == "distilled_plus_wkdf_std":
        d["logit_std"] = True
        d["std_tau"] = float(getattr(args, "std_tau", 1.0))
    elif arm == "distilled_plus_wkdf_sinkhorn":
        d["sinkhorn_gamma"] = float(getattr(args, "sinkhorn_gamma", 0.0))
        d["sinkhorn_blur"] = float(getattr(args, "sinkhorn_blur", 0.05))
    elif arm == "distilled_plus_wkdf_mmd":
        d["mmd_gamma"] = float(getattr(args, "mmd_gamma", 0.0))
        d["mmd_bw_scale"] = float(getattr(args, "mmd_bw_scale", 1.0))
    elif arm == "distilled_plus_wkdf_metalign":
        d["metric_align_gamma"] = float(getattr(args, "metric_align_gamma", 0.0))
    elif arm == "distilled_plus_wkdf_ccc":
        d["ccc_gamma"] = float(getattr(args, "ccc_gamma", 0.0))
        d["dnorm_gamma"] = float(getattr(args, "dnorm_gamma", 0.0))
        d["leg_autobalance"] = bool(getattr(args, "leg_autobalance", False))
        d["ccc_cb_power"] = float(getattr(args, "ccc_cb_power", 1.0))
        d["ccc_decay_frac"] = float(getattr(args, "ccc_decay_frac", 0.0))
    return d


GENFAMILY_ARMS = ("distilled_plus_wkdf_asam", "distilled_plus_wkdf_gsam", "distilled_plus_wkdf_fishersam_swa",
                  "distilled_plus_wkdf_rdrop", "distilled_plus_wkdf_vicreg", "distilled_plus_wkdf_rkd",
                  "distilled_plus_wkdf_crd", "distilled_plus_wkdf_std",
                  "distilled_plus_wkdf_sinkhorn", "distilled_plus_wkdf_mmd",    # §beyondw entropic-OT + kernel-MMD
                  "distilled_plus_wkdf_metalign",                             # §6gz-metalign cross-gene delta-corr
                  "distilled_plus_wkdf_ccc")                                   # §xcell-ccc Lin CCC + norm ratio


def arm_dg_dispatch(arm: str, args) -> dict:
    """§crossfield-dg the DOMAIN-GENERALIZATION kwargs the main() ARM LOOP forwards to `train_multidrug_matched`,
    per arm, as a pure testable function (twin of arm_genfamily_dispatch). The IRM knobs are wired ONLY into
    `distilled_plus_wkdf_dg`; EVERY other arm -- above all the RAW `distilled_plus_wkdf` sibling the paired +delta
    is measured against -- gets the INERT defaults (dg_lambda=0.0), so its trainer call is byte-identical.

      distilled_plus_wkdf_dg  -> dg_lambda, dg_group, dg_scramble  (IRMv1 inter-pert invariance penalty)
      any (with --dg_scramble) -> dg_scramble on the ACTIVE dg arm (the scrambled-pert-grouping NULL control)
    """
    d = {"dg_lambda": 0.0, "dg_group": int(getattr(args, "dg_group", 4)),
         "dg_scramble": False}
    if arm == "distilled_plus_wkdf_dg":
        d["dg_lambda"] = float(getattr(args, "dg_lambda", 0.0))
        d["dg_scramble"] = bool(getattr(args, "dg_scramble", False))
    return d


CROSSFIELD_ARMS = ("distilled_plus_wkdf_dg",)


def assert_val_slice_train_only(val_perts, split, what: str):
    """The best-val selector (train_multidrug_matched, val_frac>0) holds out CELLS from these perts to CHOOSE a
    checkpoint. They MUST be TRAIN perts only: validating on a held-out TEST/VAL pert -- even on the TEACHER'S
    PREDICTION of one, which the transductive `distilled` arm legitimately trains on -- is test-set model
    selection, i.e. exactly the leak `assert_no_test_leak` forbids for the training set, moved into the
    selection criterion. `raise`, not `assert` (`python -O` deletes asserts, and this is a leak guard)."""
    bad = set(val_perts) & (set(split["TEST"]) | set(split["VAL"]))
    if bad:
        raise RuntimeError(
            f"VAL-SLICE LEAK in {what}: {len(bad)} held-out pert(s) would drive checkpoint selection "
            f"(e.g. {sorted(bad)[:2]}). Best-val must select on TRAIN perts only. Refusing to run.")


def assert_val_real_clouds_train_only(val_real_clouds, val_pert_idx, what: str):
    """OPTION B (`--val_target real`, §6gd): the SHARED real val clouds handed to the trainer must be TRAIN-pert
    clouds only. Every cloud's drug index must be in `val_pert_idx` (the train-pert set); a test/val pert's REAL
    cells here would drive checkpoint selection on a held-out pert -- the SAME test-set model selection
    `assert_val_slice_train_only` forbids, reasserted on the actual cloud list the trainer receives. `raise`, not
    `assert` (`python -O` deletes asserts, and this is a leak guard). When `val_pert_idx is None` there is no
    train/test pert distinction to enforce on this axis (the cross-line run, where `assert_no_crossline_leak`
    guards the clouds by their source line instead), so this is a no-op."""
    if val_pert_idx is None:
        return
    bad = sorted({int(d) for d, _, _, _ in val_real_clouds if int(d) not in val_pert_idx})
    if bad:
        raise RuntimeError(
            f"VAL-REAL LEAK in {what}: {len(bad)} non-train drug index(es) (e.g. {bad[:2]}) in the SHARED REAL "
            f"val set. Option B must select on TRAIN perts only. Refusing to run.")


def assert_state_val_selection(sval_perts, train_perts, eval_perts, split, what: str):
    """(--val_on_state_val) STATE'S OWN model-selection protocol: the selection drugs MUST be EXACTLY Arc's VAL
    list (split["VAL"], the 56 held-out DRUGS Arc selects the teacher on) and MUST NOT be trained on by ANY arm.
    Proves three things on the ACTUAL pert sets: (1) every selection drug is in split["VAL"] (no train/test pert
    smuggled in); (2) disjoint from the FULL TRAIN drugs (no arm trains on a selection drug's real cells -- VAL is
    already excluded from TRAIN by partition_perts, this re-proves it); (3) disjoint from the held-out TEST/735
    eval perts (the deliverable test set NEVER drives selection). This is INDUCTIVE (held-out drugs, matching the
    held-out-drug TEST distribution) at ZERO training-data cost, and needs no further justification because it is
    Arc's own selection set. `raise`, not `assert` (`python -O` deletes asserts, and this is a leak guard)."""
    sv = set(sval_perts)
    not_val = sv - set(split["VAL"])
    bad_train = sv & set(train_perts)
    bad_test = sv & (set(eval_perts) | set(split["TEST"]))
    if not_val or bad_train or bad_test:
        raise RuntimeError(
            f"STATE-VAL LEAK in {what}: {len(not_val)} selection drug(s) not in Arc's VAL list "
            f"(e.g. {sorted(not_val)[:2]}); {len(bad_train)} also in the TRAIN set "
            f"(e.g. {sorted(bad_train)[:2]}); {len(bad_test)} also in TEST/eval "
            f"(e.g. {sorted(bad_test)[:2]}). STATE-val must select on Arc's 56 VAL drugs ONLY, disjoint from "
            f"BOTH TRAIN and TEST. Refusing to run.")


def assert_state_val_clouds_untrained(val_clouds, train_clouds_by_arm, what: str):
    """(--val_on_state_val) Re-prove on the ACTUAL cloud lists the trainer receives that no VAL-drug real cell can
    reach ANY arm's training set and no arm is selected on a drug it trained on: the STATE-val selection clouds'
    drug indices must be DISJOINT from the union of EVERY arm's TRAINING-cloud drug indices. `raise`, not `assert`
    (`python -O` deletes asserts, and this is a leak guard)."""
    val_idx = {int(d) for d, _, _, _ in val_clouds}
    train_idx = {int(d) for arm_clouds in train_clouds_by_arm for d, _, _, _ in arm_clouds}
    bad = sorted(val_idx & train_idx)
    if bad:
        raise RuntimeError(
            f"STATE-VAL CLOUD LEAK in {what}: {len(bad)} selection drug index(es) (e.g. {bad[:2]}) also appear in "
            f"a TRAINING cloud -- an arm would train on, or be selected on, a VAL drug it saw. Refusing to run.")


def assert_inductive_val_disjoint(ival_perts, train_perts, eval_perts, split, what: str):
    """(--val_inductive_frac>0) The INDUCTIVE-VAL drugs must be disjoint from BOTH the (reduced) TRAINING drugs
    AND every held-out TEST/VAL pert, so that (a) no arm is selected on a drug it trained on and (b) the val set
    is a legitimate held-out, real-cell, inductive proxy for the test protocol. The inductive-val drugs are
    carved out of split["TRAIN"], so TEST/VAL disjointness is already guaranteed by `partition_perts`; this
    re-proves it on the ACTUAL sets handed downstream. `raise`, not `assert` (`python -O` deletes asserts, and
    this is a leak guard)."""
    iv = set(ival_perts)
    bad_train = iv & set(train_perts)
    bad_test = iv & (set(eval_perts) | set(split["TEST"]) | set(split["VAL"]))
    if bad_train or bad_test:
        raise RuntimeError(
            f"INDUCTIVE-VAL LEAK in {what}: {len(bad_train)} inductive-val drug(s) also in the TRAIN set "
            f"(e.g. {sorted(bad_train)[:2]}) and/or {len(bad_test)} also in TEST/VAL "
            f"(e.g. {sorted(bad_test)[:2]}). Inductive-val must be disjoint from BOTH. Refusing to run.")


# The W&B series name for each selection criterion (§6gz-wandb-default). THE KEY MUST NAME THE METRIC ACTUALLY
# BEING PLOTTED: this file used to log the val curve as `val/energy_norm` even when `--val_metric pearson_delta`
# was selecting the checkpoint, so a dashboard silently mislabelled a Pearson curve as an energy curve -- and
# `val/energy_norm` LOOKS like it should go DOWN while pearson goes UP, which inverts how the plot reads.
VAL_WANDB_KEY = {"energy": "energy_norm", "pearson_delta": "pearson_delta"}


# =============================================================================================================
# IN-PROCESS pearson_delta (the TEST metric), computed WITHOUT the cell-eval binary (§val_metric / §log_test_
# trace). The SHARED building block for (a) --val_metric pearson_delta checkpoint selection and (b) the
# --log_test_trace diagnostic. Matches Arc's MetricsEvaluator delta definition EXACTLY: per pert, the Pearson
# correlation ACROSS GENES between the predicted mean-delta and the real mean-delta; then MEAN over perts.
# =============================================================================================================
def pearson_delta_1(pred_cells, real_cells, ctrl_cells) -> float:
    """cell-eval's `pearson_delta` for ONE perturbation, in-process: Pearson corr ACROSS GENES between
    (mean predicted cells - mean control) and (mean real cells - mean control).

    This is bit-for-bit Arc's delta definition -- `metrics.de_metrics` and `linear_vs_state._pearson_rows`
    (validated against Arc's OFFICIAL cell-eval numbers) use the identical corrcoef-of-deltas, with the SAME
    control-mean reference cell-eval uses (the CONTROL pert cells that go into both adatas in
    `write_celleval_adatas`). Returns 0.0 when either delta is ~constant, matching `de_metrics` (a dead/flat
    student cannot score a spurious correlation). float64 accumulation so the mean matches numpy's."""
    dp = np.asarray(pred_cells, dtype=np.float64).mean(0) - np.asarray(ctrl_cells, dtype=np.float64).mean(0)
    dt = np.asarray(real_cells, dtype=np.float64).mean(0) - np.asarray(ctrl_cells, dtype=np.float64).mean(0)
    if dp.std() < 1e-9 or dt.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(dp, dt)[0, 1])


def pearson_delta_over_perts(pred_by_pert: dict, real_by_pert: dict, ctrl_cells) -> float:
    """MEAN over perts of `pearson_delta_1` -- the in-process twin of cell-eval's RUN-LEVEL pearson_delta (which
    reduces per-pert then means, confirmed in `metrics.de_metrics`/`_pearson_rows`). Only perts with BOTH
    predicted and real cells count; returns nan if none, so an empty set can never masquerade as a score. A
    single SHARED `ctrl_cells` block is the delta reference for every pert, exactly as the control pert is in the
    emitted adatas."""
    ps = [pearson_delta_1(pred_by_pert[p], real_by_pert[p], ctrl_cells)
          for p in sorted(pred_by_pert)
          if p in real_by_pert and len(pred_by_pert[p]) and len(real_by_pert[p])]
    return float(np.mean(ps)) if ps else float("nan")


# =============================================================================================================
# PATIENCE-BASED EARLY STOPPING (§6gc point 5): a generous --steps CEILING, but STOP once the val metric has
# genuinely PLATEAUED, so every arch trains "to the full" (its own convergence) without wasting the ceiling. The
# best-val checkpoint (tracked separately, on the RAW val score) still keeps the peak -- early stop only decides
# WHEN to quit, never WHICH iterate is returned. The decision object now lives in the shared, dependency-free
# module `set_distill/earlystop.py` (imported as `_EarlyStopper` above) so the C2S GKD loop reuses the SAME
# audited implementation; the behaviour here is unchanged (same class, same logic).
# =============================================================================================================


def arm_leg_weights(arm: str, args) -> dict:
    """Which loss legs an ARM receives -- the whole per-arm wiring, as one testable pure function.

    Every arm trains on the same clouds with the same student init, sampler, control pools and best-val
    criterion; what makes an arm an arm is WHICH legs its loss carries. That decision used to be six inline
    ternaries inside `main()`'s training loop, where it could not be tested without a full run; it lives here so
    `experiments/tests/test_combined_arm_wiring.py` can assert it directly (mutation-verified). The mapping:

      distilled / realtrain / distilled_plus / distilled_residual  -> nothing (plain energy KD)
      distilled_shape / distilled_plus_shape                       -> shape_gamma
      distilled_shapevar                                           -> shape_gamma + var_gamma  (FULL VISReg)
      distilled_shapewhiten                                        -> shape_gamma, sketch in whitened coords
      distilled_whitened                                           -> whitened ENERGY ground metric
      distilled_wkdf                                               -> wkdf_gamma ONLY  (WKD-F REPLACES the energy
                                                                      KD; the published baseline stays UNMIXED)
      distilled_wkdf_shape  (§6gz-combined)                        -> wkdf_gamma AND wkdf_shape_gamma, i.e. the
                                                                      COMBINED objective, with its OWN shape
                                                                      weight and its own `wkdf_shape_mode`

    Returns a dict with `shape_gamma`, `var_gamma`, `wkdf_gamma`, `shape_mode` (floats/str passed straight to
    `train_multidrug_matched`) and `use_shape_whiten` / `use_whiten` (bools -- the whiteners are fitted objects,
    so `main()` still selects them, but WHICH ARM gets one is decided here).
    """
    shape_gamma = args.shape_gamma if arm in ("distilled_shape", "distilled_shapevar",
                                              "distilled_shapewhiten", "distilled_plus_shape") else 0.0
    var_gamma = args.shape_var_gamma if arm == "distilled_shapevar" else 0.0
    # §6gz-papertable distilled_plus_wkdf = the SUPERVISION-MATCHED counterpart of distilled_plus_shape (dps): the
    # distilled_plus cloud set (teacher + real) trained with the WKD-F feature loss instead of the SW shape leg. It
    # fills the top-right cell of the fair 2x2 {teacher-only, teacher+real} x {WKD-F, our-shape}, so dps can be
    # compared to WKD-F at a MATCHED supervision level. The WKD-F loss is applied to it EXACTLY as distilled_wkdf
    # applies it to tea_clouds; only its cloud set differs (adds real_clouds, TRAIN perts only, same guard as
    # distilled_plus). wkdf_gamma is 0.0 for every other arm, so this arm is inert unless wkdf_gamma>0.
    # §corr-teacher the two DENOISE arms share distilled_wkdf/distilled_plus_wkdf's WKD-F base EXACTLY (same
    # wkdf_gamma, same std leg); the ONLY difference is the mean-leg TARGET (raw vs low-rank-denoised), injected
    # by the per-cloud shift map the trainer receives -- so they carry the WKD-F base weight here.
    # §fusion `distilled_plus_wkdf_fused` ALSO shares the distilled_plus_wkdf WKD-F base EXACTLY (same clouds =
    # teacher+real, same wkdf_gamma, same std leg); the ONLY difference is the mean-leg TARGET -- both the teacher
    # and the real TRAIN-pert clouds are redirected to the SHARED bias-aware fused mu_hat by the per-(drug,source)
    # shift the trainer receives (design/bias_aware_fusion.md) -- so it carries the WKD-F base weight here too.
    # §laplacian `distilled_plus_wkdf_lap` ALSO shares the distilled_plus_wkdf WKD-F base EXACTLY (same clouds =
    # teacher+real, same wkdf_gamma, same std leg, same raw count-pool MEAN target -- NO target change); the ONLY
    # difference is an ADDED Dirichlet-energy regularizer `lap_gamma * delta^T L delta` on the student's TRAIN-pert
    # mean-delta (a function-space smoothness prior), so it carries the WKD-F base weight here too.
    # §genfrontier the FOUR generalization-frontier arms (swa/ema/sam/fishersam) ALSO share the distilled_plus_wkdf
    # WKD-F base EXACTLY (same clouds = teacher+real, same wkdf_gamma, same std leg, same raw count-pool MEAN target
    # -- NO loss/target change at all); the ONLY difference is the OPTIMIZATION GEOMETRY, injected by the optimizer
    # kwargs arm_genfrontier_dispatch forwards -- so they carry the WKD-F base weight here and NOTHING else.
    # §mixup `distilled_plus_wkdf_mixup` ALSO shares the distilled_plus_wkdf WKD-F base EXACTLY (same clouds =
    # teacher+real, same wkdf_gamma, same std leg, same raw count-pool MEAN target on its NORMAL steps -- NO
    # per-pert target change); the ONLY difference is that a FRACTION of steps are vicinal (perturbation-mixup):
    # a mixed drug-conditioning matched to the interpolated teacher mean under the SAME WKD-F mean leg. It carries
    # the WKD-F base weight here and NOTHING else; the mixup knobs+target reach it via arm_mixup_dispatch.
    # §genfamily the SEVEN bolder-family arms (asam/gsam/fishersam_swa/rdrop/vicreg/rkd/crd) ALSO share the
    # distilled_plus_wkdf WKD-F base EXACTLY (same clouds = teacher+real, same wkdf_gamma, same std leg, same raw
    # count-pool MEAN target); the ONLY difference is an added optimizer (asam/gsam/stack) or an added loss
    # regularizer (rdrop/vicreg/rkd/crd), injected by arm_genfamily_dispatch -- so they carry the WKD-F base
    # weight here and NOTHING else (the SAM-family arms are the PURE WKD-F base the SAM recompute requires; the
    # loss-family arms ADD their leg to the SAME base loss).
    wkdf_gamma = args.wkdf_gamma if arm in (("distilled_wkdf", "distilled_plus_wkdf",
                                            "distilled_wkdf_denoise", "distilled_plus_wkdf_denoise",
                                            "distilled_plus_wkdf_fused", "distilled_plus_wkdf_lap",
                                            "distilled_plus_wkdf_mixup",
                                            "distilled_plus_wkdf_swa", "distilled_plus_wkdf_ema",
                                            "distilled_plus_wkdf_sam", "distilled_plus_wkdf_fishersam")
                                            + GENFAMILY_ARMS + CROSSFIELD_ARMS) else 0.0
    # §6gz-verifiable-reward THE VERIFIABLE-REWARD ARM. `distilled_reward` = the distilled_plus_wkdf base (WKD-F loss
    # on teacher+REAL train clouds, the 0.879 SOTA arm; main() sets its clouds = tea_clouds + real_clouds) PLUS a
    # verifiable-reward leg `reward_gamma * (1 - pearson_delta(student mean-delta, REAL-TRAIN mean-delta))`, applied
    # ONLY on the TRAIN perts (the reward_delta dict main() builds carries train drug indices only). Default-inert:
    # reward_gamma is 0.0 for every other arm, and the trainer skips the reward branch entirely when it is 0.0.
    reward_gamma = getattr(args, "reward_gamma", 0.0) if arm == "distilled_reward" else 0.0
    if arm == "distilled_reward":
        wkdf_gamma = args.wkdf_gamma                 # the WKD-F base leg (same discrepancy as distilled_plus_wkdf)
    # §6gz-featalign THE FEATURE-LAYER-ALIGNMENT (FitNets) ARM. `distilled_featalign` = the WKD-F-to-teacher base
    # (the strong anchor, identical to distilled_wkdf) PLUS a FitNets hint `feat_gamma * MSE(project(student
    # backbone feature), teacher backbone feature)`, applied ONLY on the TRAIN perts (the teacher_pert_index map
    # main() builds carries train drug indices only -- the leak firewall). Default-inert: feat_gamma is 0.0 for
    # every other arm, and the trainer skips the feature branch (and never loads the teacher) when it is 0.0, so
    # no existing arm is touched. See design/feature_align_and_ensemble.md §AXIS-1.
    feat_gamma = getattr(args, "feat_gamma", 0.0) if arm == "distilled_featalign" else 0.0
    if arm == "distilled_featalign":
        wkdf_gamma = args.wkdf_gamma                 # the WKD-F base -- byte-identical to distilled_wkdf's base
    # §laplacian THE GENE-MANIFOLD GRAPH-LAPLACIAN ARM. `distilled_plus_wkdf_lap` = the distilled_plus_wkdf base
    # (teacher+REAL train clouds, the dps SOTA arm) PLUS a Dirichlet-energy regularizer `lap_gamma * delta^T L delta`
    # on the student's per-pert mean-delta, applied ONLY on the TRAIN perts (the lap_train_idx set main() builds
    # carries train drug indices only -- the leak firewall). Default-inert: lap_gamma is 0.0 for every other arm, and
    # the trainer skips the Laplacian branch (and never builds L) when it is 0.0. See design/gene_manifold_laplacian.md.
    lap_gamma = getattr(args, "laplacian_gamma", 0.0) if arm == "distilled_plus_wkdf_lap" else 0.0
    # §6gz-wkdf-battery THE ROBUST-HUBER WKD-F ARM. `distilled_huberwkdf` (teacher-only clouds, bar =
    # distilled_wkdf 0.802) and `distilled_plus_huberwkdf` (teacher+REAL train clouds, THE headline bar =
    # distilled_plus_wkdf 0.884) get the WKD-F base structure (wkdf_gamma = args.wkdf_gamma, byte-identical base
    # to distilled_wkdf/plus) PLUS `huber_gamma`, which -- when >0 -- switches THAT arm's mean leg from MSE to the
    # robust Huber (`set_distill/wkd_baseline.wkdf_huber_loss`; delta calibrated per batch at the huber_delta
    # quantile of |mu_s-mu_t|). Default-inert: huber_gamma is 0.0 for every other arm AND when args.huber_gamma==0,
    # so the trainer never calls the huber loss and the arm is byte-identical to distilled_wkdf/plus. See
    # design/huber_wkdf.md.
    huber_gamma = (getattr(args, "huber_gamma", 0.0)
                   if arm in ("distilled_huberwkdf", "distilled_plus_huberwkdf") else 0.0)
    huber_delta = getattr(args, "huber_delta", 0.90)
    if arm in ("distilled_huberwkdf", "distilled_plus_huberwkdf"):
        wkdf_gamma = args.wkdf_gamma                 # the WKD-F base -- byte-identical to distilled_wkdf's base
    shape_mode = "centred"
    # §6gz-COMBINED: the ONE arm that receives BOTH gammas. The trainer already ADDS the shape term to whatever
    # base discrepancy the wkdf ternary selected, so handing this arm wkdf_gamma>0 AND shape_gamma>0 IS the
    # combined objective -- no loss-construction change was needed. Its shape weight is `--wkdf_shape_gamma`
    # (SEPARATE from --shape_gamma: the base is WKD-F, a SUM over 2000 genes, so the calibrated weight is a
    # different number), and its shape leg may be the scale-free RESIDUAL (`--wkdf_shape_mode standardized`).
    shape_estimator, shape_decay_frac = "w2", 0.0
    # §rebut-shape `distilled_plus_wkdf_shape` is the SAME combined objective on the distilled_plus_wkdf cloud set
    # (teacher + real), i.e. the frozen-protocol baseline dps plus the shape leg, so it pairs with Table 2's
    # baseline instead of the teacher-only distilled_wkdf. Its legs are exactly distilled_wkdf_shape's.
    if arm in ("distilled_wkdf_shape", "distilled_plus_wkdf_shape"):
        wkdf_gamma = args.wkdf_gamma
        shape_gamma = args.wkdf_shape_gamma
        shape_mode = args.wkdf_shape_mode
        # §6gz-combined-fixes F2/F3 (EXPLORATORY rescue attempts on a REFUTED objective). Both knobs are read
        # ONLY here, so `distilled_shape`'s published leg (`--shape_gamma`, plain W2, no schedule) cannot move
        # no matter what the run is given; and both default to the historical behaviour.
        shape_estimator = getattr(args, "wkdf_shape_estimator", "w2")
        shape_decay_frac = getattr(args, "wkdf_shape_decay_frac", 0.0)
    return {"shape_gamma": shape_gamma, "var_gamma": var_gamma, "wkdf_gamma": wkdf_gamma,
            "reward_gamma": reward_gamma,           # §6gz-branchA real-cell reward weight (0.0 for every non-reward arm)
            "feat_gamma": feat_gamma,               # §6gz-featalign FitNets hint weight (0.0 for every non-featalign arm)
            "lap_gamma": lap_gamma,                 # §laplacian Dirichlet-energy weight (0.0 for every non-laplacian arm)
            "huber_gamma": huber_gamma,             # §6gz-wkdf-battery robust-Huber switch (0.0 for every non-huber arm)
            "huber_delta": huber_delta,             # §6gz-wkdf-battery the |residual|-quantile that calibrates delta_h
            "shape_mode": shape_mode, "shape_estimator": shape_estimator, "shape_decay_frac": shape_decay_frac,
            "use_shape_whiten": arm == "distilled_shapewhiten", "use_whiten": arm == "distilled_whitened",
            # §6gz-combined-fixes F1: the per-gene gain is a FEATURE-SPACE change of the WKD-F bed, so it is
            # given to the WKD-F parent AND the combined arm (they must be compared in ONE coordinate system);
            # every energy-KD arm keeps its published raw coordinates and is byte-identical. §6gz-featalign uses
            # the SAME WKD-F bed as distilled_wkdf so its base loss is byte-identical (the feature leg is added on).
            # §genfrontier the four optimization-geometry arms share the distilled_plus_wkdf WKD-F bed EXACTLY
            # (same feat_gain), so their base loss is byte-identical to dps -- only the optimizer differs.
            # §mixup the mixup arm shares dps's feat_gain'd WKD-F bed EXACTLY (its normal steps ARE dps), so its
            # base loss is byte-identical to dps -- only a fraction of steps add the vicinal mean leg.
            # §genfamily the seven bolder-family arms share dps's feat_gain'd WKD-F bed EXACTLY (base loss
            # byte-identical to dps) -- only the added optimizer/regularizer differs.
            "use_feat_gain": arm in (("distilled_wkdf", "distilled_plus_wkdf", "distilled_wkdf_shape",
                                     "distilled_plus_wkdf_shape",
                                     "distilled_reward", "distilled_featalign", "distilled_plus_wkdf_lap",
                                     "distilled_plus_wkdf_mixup",
                                     "distilled_huberwkdf", "distilled_plus_huberwkdf",
                                     "distilled_plus_wkdf_swa", "distilled_plus_wkdf_ema",
                                     "distilled_plus_wkdf_sam", "distilled_plus_wkdf_fishersam")
                                     + GENFAMILY_ARMS + CROSSFIELD_ARMS)}
    # §crossfield-dg `distilled_plus_wkdf_dg` shares dps's feat_gain'd WKD-F bed EXACTLY (base loss byte-identical
    # to dps) -- the ONLY difference is an ADDED IRMv1 inter-pert invariance penalty (arm_dg_dispatch injects its
    # knobs; the base wkdf_gamma + feat_gain are carried by the two tuples above).


def arm_huber_dispatch(legw: dict) -> dict:
    """The huber (gamma, delta) kwargs the main() ARM LOOP forwards to `train_multidrug_matched`, as a pure,
    testable dict. Extracted (§6gz-wkdf-battery) so the DISPATCH -- that the calibrated `huber_delta` reaches the
    trainer, not a hardcoded constant -- is unit-testable, not only the two units it connects (arm_leg_weights
    and the trainer). A mutation-test gap showed the inline `huber_delta=legw["huber_delta"]` dispatch line was
    otherwise untested, so a bug there (e.g. delta pinned to 1.0 = the MSE limit) would silently null the arm."""
    return {"huber_gamma": legw["huber_gamma"], "huber_delta": legw["huber_delta"]}


def arm_denoise_dispatch(arm: str, denoise_shift):
    """§corr-teacher the denoised mean-leg SHIFT MAP the main() ARM LOOP forwards to `train_multidrug_matched`, as a
    pure, testable function. The denoised target is wired ONLY into the two denoise arms; EVERY other arm -- above
    all the RAW distilled_wkdf/distilled_plus_wkdf siblings the +delta is measured against -- gets None, so its mean
    target stays raw and its trainer call is byte-identical. Extracted (like arm_huber_dispatch) so a WIRING bug --
    handing the shift to the raw sibling (the raw-vs-denoised swap), or dropping it from a denoise arm -- is
    unit-testable, not only the two units it connects."""
    return denoise_shift if arm in ("distilled_wkdf_denoise", "distilled_plus_wkdf_denoise") else None


def arm_fusion_dispatch(arm: str, fusion_shift):
    """§fusion the bias-aware fused mean-leg SHIFT MAP the main() ARM LOOP forwards to `train_multidrug_matched`, as
    a pure, testable function (twin of arm_denoise_dispatch). The fused target is wired ONLY into
    `distilled_plus_wkdf_fused`; EVERY other arm -- above all the RAW `distilled_plus_wkdf` sibling the +delta is
    measured against -- gets None, so its mean target stays the raw count-pool and its trainer call is
    byte-identical. Extracted so a WIRING bug (handing the shift to the raw sibling = the fused-vs-raw swap, or
    dropping it from the fused arm) is unit-testable, not only the two units it connects."""
    return fusion_shift if arm == "distilled_plus_wkdf_fused" else None


def arm_laplacian_dispatch(arm: str, laplacian_L):
    """§laplacian the gene-graph Laplacian L the main() ARM LOOP forwards to `train_multidrug_matched`, as a pure,
    testable function (twin of arm_fusion_dispatch). L is wired ONLY into `distilled_plus_wkdf_lap`; EVERY other arm
    -- above all the RAW `distilled_plus_wkdf` sibling the +delta is measured against -- gets None, so it receives NO
    Dirichlet-energy leg and its trainer call is byte-identical. Extracted so a WIRING bug (handing L to the raw
    sibling = the lap-vs-raw swap, or dropping it from the lap arm) is unit-testable, not only the units it connects."""
    return laplacian_L if arm == "distilled_plus_wkdf_lap" else None


def arm_mixup_dispatch(arm: str, args, mixup_target) -> dict:
    """§mixup the vicinal-distillation kwargs (frac / Beta(a) / scramble-null / target) the main() ARM LOOP forwards
    to `train_multidrug_matched`, per arm, as a pure testable function (twin of arm_genfrontier_dispatch). The mixup
    knobs AND the target are wired ONLY into `distilled_plus_wkdf_mixup`; EVERY other arm -- above all the RAW
    `distilled_plus_wkdf` sibling the paired +delta is measured against -- gets mixup_frac=0.0 and mixup_target=None,
    so NO mixup step ever fires and its trainer call is byte-identical. `mixup_scramble` is the SHUFFLED-TARGET NULL
    (mix the conditioning but pair with a RANDOM other train pert's mean); a gain that survives it is generic
    noise-injection, not smoothness. Returns {mixup_frac, mixup_beta, mixup_scramble, mixup_target}."""
    if arm == "distilled_plus_wkdf_mixup":
        return {"mixup_frac": float(getattr(args, "mixup_frac", 0.0)),
                "mixup_beta": float(getattr(args, "mixup_beta", 1.0)),
                "mixup_scramble": bool(getattr(args, "mixup_scramble", False)),
                "mixup_target": mixup_target}
    return {"mixup_frac": 0.0, "mixup_beta": 1.0, "mixup_scramble": False, "mixup_target": None}


# =============================================================================================================
# TRAINING.  m6's sampler, generalised to PLATE-MATCHED control pools.
# =============================================================================================================
def train_multidrug_matched(clouds, ctrl_pools, dim, n_drugs, steps, bs, device, seed, hidden, arch,
                            kd_space="raw", val_frac=0.0, eval_every=1000, val_pert_idx=None, wb=None,
                            val_target="own", val_real_clouds=None, shape_gamma=0.0, shape_n_proj=50,
                            whiten=None, var_gamma=0.0, shape_whiten=None,
                            wkdf_gamma=0.0, wkdf_ratio=2.0, wkdf_eps=1e-5, shape_mode="centred",
                            huber_gamma=0.0, huber_delta=0.90,
                            shape_estimator="w2", shape_decay_frac=0.0, feat_gain=None,
                            reward_gamma=0.0, reward_delta=None, denoise_shift=None, fusion_shift=None,
                            lap_gamma=0.0, laplacian_L=None, lap_train_idx=None,
                            feat_gamma=0.0, teacher_model=None, teacher_pert_index=None,
                            early_stop_patience=0, early_stop_min_delta=1e-4, early_stop_ema=0.3,
                            early_stop_min_steps=0,
                            ckpt_dir=None, ckpt_every=0, resume_from=None, arm_name=None,
                            val_metric="energy", val_inductive_clouds=None, test_trace_fn=None,
                            log_dual_val=False, lr=1e-3, ema_decay=0.0,
                            weight_decay=0.0, max_grad_norm=0.0, warmup_steps=0,
                            swa_frac=0.0, ema_select=False, sam_rho=0.0, sam_fisher=False, sam_random=False,
                            sam_asam=False, gsam_alpha=0.0, rdrop_lambda=0.0, rdrop_dropout=0.1, vicreg_gamma=0.0,
                            rkd_gamma=0.0, rkd_n_genes=64, crd_gamma=0.0, crd_tau=0.1, crd_bank=None,
                            logit_std=False, std_tau=1.0,
                            sinkhorn_gamma=0.0, sinkhorn_blur=0.05, mmd_gamma=0.0, mmd_bw_scale=1.0,
                            metric_align_gamma=0.0, ccc_gamma=0.0, dnorm_gamma=0.0, leg_autobalance=False,
                            ccc_cb_power=1.0, ccc_decay_frac=0.0, wkdf_exact_target=False,
                            mixup_frac=0.0, mixup_beta=1.0, mixup_scramble=False, mixup_target=None,
                            mixup_ctrl_key=None,
                            dg_lambda=0.0, dg_group=4, dg_scramble=False, dg_train_idx=None, dg_ctrl_key=None):
    """ONE drug-conditioned student over many (drug, supervision-source) clouds, each with ITS OWN control pool.

    THE ONE THING THIS ADDS TO `m6.train_multidrug`: a cloud carries a `ctrl_key`, and its batch of control
    cells is drawn from `ctrl_pools[ctrl_key]`. WHY IT IS NECESSARY: with `--train_plates all` the REAL cells of
    a train pert come from that pert's OWN plate, while the teacher's cells were generated by conditioning on
    the EVAL plate's controls. Pairing a plate-3 target cloud with plate-10 controls would teach the student the
    plate OFFSET as if it were the drug effect -- the 6dt batch shortcut, reintroduced inside the training loop.

    With a single control pool and balanced clouds this is BIT-FOR-BIT `m6.train_multidrug` (same RNG stream,
    same uniform fast-path); `test_m7_fewshot.py::test_matched_trainer_reproduces_m6_bit_for_bit` proves it, and
    would fail if this generalisation ever silently changed the sampler.

    `clouds`: [(drug_idx:int, cells:(n,dim), source:str, ctrl_key:hashable)].
    `kd_space`: **raw**. `delta` is a proven no-op and `zscore` is actively harmful (6dz) -- both exist only as
    documented failures and neither may be used for a reported number.

    BEST-VALIDATION CHECKPOINT SELECTION (`val_frac > 0`; §6fw issue 4 / §6gc). Opt-in, and `val_frac == 0` is
    BYTE-IDENTICAL to the fixed-budget code above (same RNG stream, same sampler, same final model) so every
    result produced before this knob existed is unaffected. Ported verbatim from the AUDITED selector in
    `m5_fair_distillation.train_student` (pinned by `tests/test_convergence.py`); `tests/test_m7_convergence.py`
    proves the two selectors agree. WHY IT EXISTS: `--steps` is a FIXED budget, and a budget tuned for the
    smallest student either UNDER-trains a larger one (confounding the capacity ladder -- "does the gap shrink
    with size, or is the big student just under-trained?") or lets it OVERFIT past its peak. The fix is to hold
    out a validation slice, evaluate the SAME energy loss on it every `eval_every` steps, and RETURN THE BEST
    iterate -- so `--steps` becomes a harmless ceiling and every arch is read at ITS OWN optimum.

    NO TEST/VAL LEAK (the invariant this stands on). The split is a within-cloud CELL holdout, and it is taken
    ONLY from clouds whose drug is in `val_pert_idx` (the TRAIN perts). A held-out (test/val) pert's cells --
    even the TEACHER'S PREDICTION of one, which the transductive `distilled` arm trains on in full -- are NEVER
    held out for selection, because selecting a checkpoint on a held-out pert is test-set model selection. When
    `val_pert_idx is None` every cloud is eligible (correct for the INDUCTIVE and CROSS-LINE runs, where every
    training cloud is already a train-pert / train-line cloud, guaranteed by `assert_no_test_leak` /
    `assert_no_crossline_leak`). The caller asserts eligibility is train-only via `assert_val_slice_train_only`.

    GRACEFUL FALLBACK. A cloud below `2*MIN_VAL` cannot be split; if ANY eligible cloud is too small the whole
    call falls back to the fixed budget (m5's rule: never mix protected and unprotected clouds inside one arm).
    The caller decides run-level feasibility across ALL arms first (`val_feasibility`), so this per-call fallback
    is a backstop, not the primary gate.

    OPTION B (`val_target="real"`, §6gd).  `val_target="own"` (DEFAULT) is the behaviour documented above and is
    BYTE-IDENTICAL to the pre-option-B code -- ALL new logic is gated behind `val_target=="real"`, so the RNG
    stream, the sampler and the returned model are unchanged for every existing run. With `val_target="real"` the
    caller passes `val_real_clouds`: the REAL cells of the train perts/lines, same (drug,cells,source,key) shape
    as a training cloud but ALWAYS real regardless of arm. The SAME held-out-slice energy is then computed against
    THOSE real cells for EVERY arm, so the distilled arm -- which still trains on its FULL teacher clouds -- is
    selected on REAL-cell fidelity (aligned with the real-cell test metric) instead of on teacher-cloud fidelity,
    which is fair across arms. WHY IT MATTERS (§6gd): training distilled longer lowers its real-cell test pearson
    while its teacher-cell val-energy keeps improving, so own-target best-val fails to early-stop it and picks a
    worse checkpoint -- systematically disadvantaging the distilled arm. LEAK-FREENESS is preserved by the same
    rule: the val cells are real, so a TEACHER training cloud never contains them and is trained in full, while a
    REAL training cloud (realtrain, and distilled_plus's real half) drops its val slice so no arm is ever selected
    on a cell it trained on. The caller asserts the val clouds are TRAIN-pert/line only.
    """
    if val_target not in ("own", "real"):
        raise ValueError(f"val_target must be 'own' or 'real', got {val_target!r}")
    # §6gz-combined: WHICH sliced-Wasserstein shape leg the shape term uses. "centred" (DEFAULT) is the historical
    # §6gt leg -- `sliced_wasserstein_sq` on the mean-subtracted clouds -- so every existing shape arm is unchanged.
    # "standardized" is the EXACT residual of the 1-D W2^2 decomposition (centred AND unit-scaled per projection,
    # `energy.sliced_wasserstein_sq_standardized`), i.e. the part a diagonal Gaussian -- WKD-F -- structurally
    # cannot express. See design/combined_wkdf_shape.md.
    if shape_mode not in ("centred", "standardized"):
        raise ValueError(f"shape_mode must be 'centred' or 'standardized', got {shape_mode!r}")
    if val_metric not in ("energy", "pearson_delta"):
        raise ValueError(f"val_metric must be 'energy' or 'pearson_delta', got {val_metric!r}")
    # §6gz-combined-fixes: same rule for the two new leg knobs -- a typo must FAIL, never silently train the
    # published objective under a fix's name (which would report a rescue attempt that never ran).
    if shape_estimator not in ("w2", "cramer", "debiased"):
        raise ValueError(f"shape_estimator must be 'w2', 'cramer' or 'debiased', got {shape_estimator!r}")
    if not (0.0 <= shape_decay_frac < 1.0):
        raise ValueError(f"shape_decay_frac must be in [0,1) (0 = off), got {shape_decay_frac!r}")
    # §genfrontier FIVE ALL-DEFAULT-INERT OPTIMIZATION-GEOMETRY knobs (design/generalization_frontier.md). With
    # swa_frac==0, ema_select==False and sam_rho==0 (ALL DEFAULTS) every added branch below is dead and this trainer
    # is BYTE-IDENTICAL to before (same RNG stream, sampler, opt trajectory, returned best-val model):
    #   * swa_frac>0 (distilled_plus_wkdf_swa): SWA -- snapshot the weights at each eval, then at the END average
    #     the last swa_frac of them and RETURN that iff it beats the best-val single point on the SAME val criterion.
    #   * ema_select (distilled_plus_wkdf_ema): the EMA shadow (already maintained when ema_decay>0) becomes a
    #     val-SELECTED candidate -- return the best-val EMA iterate iff it beats the best-val single point.
    #   * sam_rho>0 (distilled_plus_wkdf_sam / _fishersam): SAM -- perturb the weights to the rho-ball ascent point
    #     and take the gradient THERE (sam_fisher => the diagonal-Fisher/natural-gradient perturbation, the
    #     Riemannian one; sam_random => the random-direction NULL control). This CHANGES the opt trajectory.
    # SWA/EMA are POST-HOC (observed-only during training), so their trajectory is byte-identical to dps and the
    # arm is NEVER worse than dps on val by construction. SAM requires the PURE WKD-F base (the dps arm): the
    # ascent's first backward is the inline `loss` and the second forward recomputes THAT SAME loss at w+eps, so a
    # mismatched extra leg would make the two inconsistent. Guarded here (fail loud, never silently wrong).
    if sam_rho > 0.0:
        _extra = {"shape_gamma": shape_gamma, "var_gamma": var_gamma, "reward_gamma": reward_gamma,
                  "lap_gamma": lap_gamma, "feat_gamma": feat_gamma, "huber_gamma": huber_gamma,
                  "mixup_frac": mixup_frac,   # §mixup SAM's recompute is the pure WKD-F base; a mixup step is not
                  # §genfamily SAM's second forward recomputes the PURE WKD-F base, so an added loss leg (R-Drop /
                  # VICReg / RKD / CRD) would make the two inconsistent -- the sharpness arms (asam/gsam/stack) carry
                  # NO loss leg. gsam_alpha is a GRADIENT modifier (not a loss leg), so it is allowed with sam_rho.
                  "rdrop_lambda": rdrop_lambda, "vicreg_gamma": vicreg_gamma,
                  "rkd_gamma": rkd_gamma, "crd_gamma": crd_gamma,
                  "dg_lambda": dg_lambda,   # §crossfield-dg the IRM invariance penalty is an added loss leg too
                  "logit_std": (1.0 if logit_std else 0.0)}   # §genfamily std arm REPLACES the mean leg; SAM's
        _on = [k for k, v in _extra.items() if v > 0.0]       # recompute uses the plain WKD-F base, so guard it out too
        if wkdf_gamma <= 0.0 or _on or denoise_shift or fusion_shift:
            raise ValueError(f"sam_rho>0 (SAM/Fisher-SAM/ASAM/GSAM/stack) is defined ONLY for the pure WKD-F base "
                             f"(the dps arm): needs wkdf_gamma>0 and no other loss leg, got wkdf_gamma={wkdf_gamma}, "
                             f"extra legs on={_on}, denoise={bool(denoise_shift)}, fusion={bool(fusion_shift)}.")
    # §genfamily GSAM requires a SAM ascent (a positive radius): the surrogate-gap decomposition needs the
    # perturbed gradient g_s, which only exists when the ascent step is taken.
    if gsam_alpha > 0.0 and sam_rho <= 0.0:
        raise ValueError(f"gsam_alpha>0 (GSAM surrogate-gap) requires sam_rho>0 (the SAM ascent), got sam_rho={sam_rho}")
    # §genfamily logit-standardization REPLACES the WKD-F mean leg, so it IS the WKD-F base (needs wkdf_gamma>0).
    if logit_std and wkdf_gamma <= 0.0:
        raise ValueError(f"logit_std (metric-shaped mean leg) requires wkdf_gamma>0 (the WKD-F base), got {wkdf_gamma}")
    # §crossfield-dg the IRMv1 invariance penalty is computed from the per-pert WKD-F risk, so it IS the WKD-F
    # base (needs wkdf_gamma>0); and it needs >=2 environments (train perts) to be an inter-pert invariance.
    if dg_lambda > 0.0:
        if wkdf_gamma <= 0.0:
            raise ValueError(f"dg_lambda>0 (IRM inter-pert invariance) requires wkdf_gamma>0 (the WKD-F base), "
                             f"got {wkdf_gamma}")
        if int(dg_group) < 2:
            raise ValueError(f"dg_group must be >=2 (an inter-pert invariance needs >=2 environments), got {dg_group}")
    if swa_frac and not (0.0 < swa_frac <= 1.0):
        raise ValueError(f"swa_frac must be in (0,1] (0 = off), got {swa_frac!r}")
    # THREE NEW, ALL-DEFAULT-INERT knobs (§val_metric / §val_inductive / §log_test_trace). With val_metric=="energy"
    # (DEFAULT), val_inductive_clouds is None (DEFAULT) and test_trace_fn is None (DEFAULT), every added branch is
    # dead and this trainer is BYTE-IDENTICAL to before (same RNG stream, sampler, val criterion, returned model):
    #   * val_metric="pearson_delta" selects the checkpoint by MAX in-process val-pearson_delta (the TEST metric,
    #     pearson_delta_1) instead of MIN normalised val-energy, and the early stopper runs mode="max".
    #   * val_inductive_clouds (a list of (drug_idx, real_cells, source, ctrl_key)) is an INDUCTIVE val set: the
    #     REAL cells of DRUGS held out ENTIRELY from training (no arm trains on them). Used WHOLE (no within-cloud
    #     slice; T is untouched) -- so it takes precedence over the val_frac within-cloud holdout and needs no
    #     val_frac. The caller guarantees these drugs are disjoint from train AND test (assert_inductive_val_disjoint).
    #   * test_trace_fn(G)->float is an OBSERVED-ONLY diagnostic evaluated on the ACTUAL held-out EVAL perts at
    #     every eval step and appended to `test_trace`; it NEVER enters `improved`/the stopper (see the loop).
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    # §genfamily R-Drop needs a per-forward stochasticity source (STATE's default forward is deterministic), so the
    # rdrop arm ONLY builds the student with attention dropout > 0; every other arm passes 0.0 (byte-identical: no
    # modules, no param change, deterministic forward). Dropout fires at TRAIN time; val runs under G.eval() (off).
    _attn_dropout = rdrop_dropout if rdrop_lambda > 0.0 else 0.0
    G = make_student(arch, n_drugs, dim, hidden, attn_dropout=_attn_dropout).to(device)
    # §6gz-featalign FitNets PROJECTOR (design/feature_align_and_ensemble.md §AXIS-1). Built ONLY when feat_gamma>0
    # (the distilled_featalign arm); `feat_proj is None` otherwise, so the optimizer, RNG stream and returned model
    # are BYTE-IDENTICAL for every other arm/run. It maps the student's backbone hidden feature (student hidden_dim,
    # 192 for state_xs) to the teacher's (768 = TEACHER_HIDDEN), so `MSE(feat_proj(h_student), h_teacher)` matches
    # the SAME representation (the transformer backbone `last_hidden_state`/`_token_features`, BEFORE the linear
    # decoder) at the corresponding layer -- not a mismatched pairing. It is trained JOINTLY with the student. The
    # init is drawn under a FORKED CPU RNG (a dedicated seed) so it does NOT perturb the training sampler, which
    # draws from the CUDA/numpy streams -- hence the featalign data stream is identical to distilled_wkdf's and
    # `feat_gamma->0` is the byte-identical distilled_wkdf limit (mutation-tested).
    feat_proj, feat_core = None, None
    if feat_gamma > 0.0:
        if teacher_model is None or teacher_pert_index is None:
            raise ValueError("feat_gamma>0 requires teacher_model and teacher_pert_index (the FitNets targets)")
        feat_core = getattr(G, "core", None) or getattr(getattr(G, "backbone", None), "core", None)
        if feat_core is None or not hasattr(feat_core, "hidden_dim"):
            raise ValueError(f"distilled_featalign needs a StateSetStudent-like student with .core.hidden_dim "
                             f"(got {type(G).__name__}); feature-align is defined only for the STATE student.")
        student_hidden = int(feat_core.hidden_dim)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 987_654)        # dedicated projector-init stream (isolated from the sampler)
            feat_proj = torch.nn.Linear(student_hidden, TEACHER_HIDDEN)
        feat_proj = feat_proj.to(device)
    # §6gk STATE-RECIPE OPTIMIZER. STATE trains its transition model with a REGULARIZED recipe (max_lr 1e-5 +
    # weight_decay 0.01 + max_grad_norm 0.8 + warmup), NOT our crude Adam(1e-3, no-reg) -- which overfits a BIGGER
    # student far more than a small one ("bigger is worse", §6gj/6gk). These knobs adopt STATE's recipe. ALL DEFAULT
    # to the crude path so it stays BYTE-IDENTICAL: weight_decay==0 => plain Adam (not AdamW); max_grad_norm==0 =>
    # no clip; warmup_steps==0 => constant lr (no scheduler). Only a >0 value changes anything.
    # §6gz-featalign: the projector's params join the SAME optimizer (jointly trained). `feat_proj is None`
    # (every other arm) leaves the param list EXACTLY `list(G.parameters())` => byte-identical optimizer state.
    _opt_params = list(G.parameters()) + (list(feat_proj.parameters()) if feat_proj is not None else [])
    if weight_decay > 0:
        opt = torch.optim.AdamW(_opt_params, lr=lr, weight_decay=weight_decay)
    else:
        opt = torch.optim.Adam(_opt_params, lr=lr)   # byte-identical default path (--lr; smaller for big students)
    sched = None
    if warmup_steps > 0:
        import math as _math
        def _warmup_cosine(s):
            """Linear warmup over warmup_steps, then cosine decay to 0 over the remaining budget (STATE-style)."""
            if s < warmup_steps:
                return (s + 1) / max(1, warmup_steps)
            prog = (s - warmup_steps) / max(1, steps - warmup_steps)
            return 0.5 * (1.0 + _math.cos(_math.pi * min(1.0, prog)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, _warmup_cosine)
    # §ema OPTIONAL WEIGHT-EMA robust-selection (OBSERVED-ONLY, off by default). `ema_decay == 0.0` (DEFAULT) =>
    # ema_state is None and EVERY EMA branch below is dead, so this trainer is BYTE-IDENTICAL to before (same RNG
    # stream, sampler, val criterion, RETURNED best-val model). When ema_decay > 0 we keep a CPU float32 shadow of
    # the student's params+buffers, updated once per optimizer step, evaluated at each eval step in a scratch
    # copy, and recorded as diagnostics -- it NEVER changes which model is returned (still best-val). Motivation:
    # single-best-val off the tiny val is noisy; an EMA over the converged region is a standard variance-killer.
    # §genfrontier `ema_select` (the distilled_plus_wkdf_ema arm) PROMOTES this observed-only shadow to a
    # val-SELECTED candidate (see the end of the loop); it does NOT change the shadow's maintenance, so with
    # ema_select=False (every other arm) the EMA path is byte-identical.
    ema_state = {k: v.detach().float().cpu().clone() for k, v in G.state_dict().items()} if ema_decay > 0 else None
    # §genfrontier SWA snapshot buffer (distilled_plus_wkdf_swa) + SAM random-null generator. `swa_frac==0` =>
    # swa_snaps stays empty (no snapshot taken) and `sam_random`/`sam_rho==0` => sam_rng is None, so BOTH are dead
    # and byte-identical when off. swa_snaps holds a CPU state_dict clone at each eval step; the tail (last swa_frac
    # fraction) is averaged at the END. sam_rng is a DEDICATED generator (isolated from the training sampler stream)
    # so the random-direction null's noise never perturbs the data order -- only the perturbation DIRECTION differs.
    swa_snaps = [] if swa_frac > 0.0 else None
    sam_rng = (torch.Generator(device=device).manual_seed(seed + 707_070)
               if (sam_rho > 0.0 and sam_random) else None)
    ema_sel_best = None                         # §genfrontier best-val EMA candidate (state+val); built iff ema_select
    # §6gw WHITENED KD: when `whiten` (a d x d operator) is given, the KD discrepancy is the energy distance in
    # the Mahalanobis ground metric M = W^T W (down-weight the shared/loud gene directions, up-weight the
    # drug-specific ones). `whiten is None` (DEFAULT, every non-whitened arm) uses the audited raw kd_loss path
    # BYTE-FOR-BYTE, so no existing arm's number moves. The SAME metric is used for training AND best-val
    # selection, so the two are consistent. Applied to BOTH clouds identically (translation of the ground metric).
    Wt = torch.as_tensor(whiten, dtype=torch.float32, device=device) if whiten is not None else None
    _kd = (lambda pred, tgt, ctrl: whitened_energy_distance(pred, tgt, Wt)) if Wt is not None \
        else (lambda pred, tgt, ctrl: kd_loss(pred, tgt, ctrl, space=kd_space))
    # §6gt-w the SHAPE term's whitener (distinct from the base-KD `whiten` above): a fixed (d,d) operator applied to
    # the CENTERED clouds INSIDE the SW sketch only. None (DEFAULT) => raw-gene-space SW (byte-identical shape path).
    SWt = torch.as_tensor(shape_whiten, dtype=torch.float32, device=device) if shape_whiten is not None else None
    C = {k: torch.tensor(v, device=device) for k, v in ctrl_pools.items()}
    T_all = [(int(d), torch.tensor(x, device=device), s, k) for d, x, s, k in clouds if len(x) > 0]
    if not T_all:
        return G
    missing = {k for _, _, _, k in T_all} - set(C)
    if missing:
        raise RuntimeError(f"cloud(s) reference control pools that do not exist: {sorted(missing)}")

    # ---- validation split: a within-cloud CELL holdout of TRAIN-pert clouds ONLY (§6gc) ------------------
    on_cuda = str(device).startswith("cuda")
    eligible = (lambda d: (val_pert_idx is None or d in val_pert_idx))
    T, V = [], []                                   # T: [(d, cells, source, key)]; V: [(d, valcells, key)]
    if val_inductive_clouds is not None:
        # ===== INDUCTIVE VAL (§val_inductive): validate on DRUGS HELD OUT ENTIRELY from training ==============
        # The val clouds are the REAL cells of drugs NO arm trained on (carved out of the TRAIN perts by the
        # caller). They are used WHOLE -- there is nothing to slice out of T, because these drugs are absent from
        # every training cloud (leak-free by construction: assert_inductive_val_disjoint). This mirrors the TEST
        # protocol (inductive, real cells) far more closely than the transductive within-cloud val does. Takes
        # precedence over the val_frac holdout and is independent of it.
        T = T_all
        vi = [(int(d), torch.tensor(x, device=device) if not torch.is_tensor(x) else x.to(device), s, k)
              for d, x, s, k in val_inductive_clouds if len(x) > 0]
        vmiss = {k for _, _, _, k in vi} - set(C)
        if vmiss:
            raise RuntimeError(f"val_inductive_clouds reference control pools that do not exist: {sorted(vmiss)}")
        V = [(d, x, k) for d, x, s, k in vi]
    elif val_frac > 0 and val_target == "real":
        # ===== OPTION B (§6gd): validate EVERY arm on a held-out slice of the SHARED REAL train cells ==========
        # `val_real_clouds` carries the REAL cells of the train perts/lines (same (d,cells,source,key) shape as a
        # training cloud, but ALWAYS real). Hold out a val_frac slice of THOSE real cells and score the SAME energy
        # against it, so distilled -- still trained on its FULL teacher clouds -- is selected on REAL-cell fidelity.
        # LEAK-FREE: the val cells are real, so a TEACHER cloud never contains them (trained in full); a REAL cloud
        # (realtrain, and distilled_plus's real half) is matched by (drug,key) and REPLACED by its train-side keep
        # slice, so no arm is selected on a cell it trained on. Same private-generator split (no global-RNG touch).
        vr = [(int(d), torch.tensor(x, device=device), s, k)
              for d, x, s, k in (val_real_clouds or []) if len(x) > 0]
        vmiss = {k for _, _, _, k in vr} - set(C)
        if vmiss:
            raise RuntimeError(f"val_real_clouds reference control pools that do not exist: {sorted(vmiss)}")
        elig_sizes = [len(x) for d, x, _, _ in vr if eligible(d)]
        if elig_sizes and all(can_validate(n, val_frac) for n in elig_sizes):
            keep = {}                               # (drug,key) -> train-side keep slice of a REAL cloud
            for d, x, s, k in vr:
                if eligible(d):
                    n_val = int(round(len(x) * val_frac))
                    perm = torch.randperm(len(x),
                                          generator=torch.Generator(device="cpu").manual_seed(seed)).to(x.device)
                    V.append((d, x[perm[:n_val]], k))
                    keep[(d, k)] = x[perm[n_val:]]
            for d, x, s, k in T_all:                # teacher clouds full; a REAL cloud drops its val slice
                T.append((d, keep[(d, k)], s, k) if (s == "real" and (d, k) in keep) else (d, x, s, k))
        else:
            T = T_all                               # graceful fallback -> fixed budget, no early stopping
    elif val_frac > 0:
        elig_sizes = [len(x) for d, x, _, _ in T_all if eligible(d)]
        # Reuse m5's `can_validate`: if any eligible cloud is too small, fall back for the WHOLE call.
        if elig_sizes and all(can_validate(n, val_frac) for n in elig_sizes):
            for d, x, s, k in T_all:
                if eligible(d):
                    n_val = int(round(len(x) * val_frac))
                    perm = torch.randperm(len(x),
                                          generator=torch.Generator(device="cpu").manual_seed(seed)).to(x.device)
                    V.append((d, x[perm[:n_val]], k))
                    T.append((d, x[perm[n_val:]], s, k))
                else:
                    T.append((d, x, s, k))          # non-eligible (transductive test-pert teacher): full, unvalidated
        else:
            T = T_all                               # graceful fallback -> fixed budget, no early stopping
    else:
        T = T_all
    use_val = bool(V)

    # ---- validation machinery (ported verbatim from m5.train_student; nothing here runs unless use_val) ---
    if use_val:
        # A FIXED control batch PER control pool: the val loss must move because the MODEL moved, not because we
        # redrew the controls. Drawn on a private Generator so it never perturbs the global training RNG stream.
        vgen = torch.Generator(device="cpu").manual_seed(seed + 4242)
        vctrl = {}
        for k in sorted({kk for _, _, kk in V}, key=repr):
            pool = C[k]
            vctrl[k] = pool[torch.randint(0, len(pool), (min(bs, len(pool)),), generator=vgen).to(pool.device)]

        higher_better = (val_metric == "pearson_delta")   # energy: lower better; pearson_delta: higher better

        def _rng_neutral(fn):
            """Run `fn()` with a FIXED noise draw and NO side effect on the training RNG stream, returning its
            value. SetStudent.forward draws fresh N(0,I) noise every call and `.eval()` does not disable it (it is
            a generative input); left alone that (a) re-noises the val criterion so argmin/argmax returns the
            luckiest noise vector, and (b) consumes global RNG so `eval_every` silently changes the trained model.
            Save/reseed/restore kills both. StateSetStudent has no noise, so for it this is a no-op -- but the
            code must be correct for the MLP arm too (the published student, the one that overfit to -20.03). This
            SAME wrapper protects the val criterion AND the OBSERVED-ONLY test_trace diagnostic, so neither can
            perturb training."""
            cpu_state = torch.get_rng_state()
            cuda_state = torch.cuda.get_rng_state(device) if on_cuda else None
            torch.manual_seed(seed + 4242)
            G.eval()
            with torch.no_grad():
                out = fn()
            G.train()
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state(cuda_state, device)
            return out

        def _val_raw_for(metric):
            """Per-cloud RAW val metric for `metric` ('energy' or 'pearson_delta'). RNG-neutral (same wrapper)."""
            if metric == "energy":
                return _rng_neutral(lambda: [float(_kd(G(vctrl[k], d), v[:min(len(v), bs)], vctrl[k]))
                                             for d, v, k in V])
            return _rng_neutral(lambda: [
                pearson_delta_1(G(vctrl[k], d).cpu().numpy(), v[:min(len(v), bs)].cpu().numpy(),
                                vctrl[k].cpu().numpy()) for d, v, k in V])

        def val_raw():
            """Per-cloud RAW val metric for the PRIMARY val_metric (drives selection). See _val_raw_for."""
            return _val_raw_for(val_metric)

        snap = lambda: {kk: vv.detach().clone() for kk, vv in G.state_dict().items()}   # a real deep copy
        raw0 = val_raw()
        if not all(np.isfinite(s) for s in raw0):
            raise RuntimeError(f"validation {val_metric} is not finite at step 0 ({raw0}) -- refusing to select a "
                               f"checkpoint on a broken criterion")
        if val_metric == "energy":
            # ENERGY (BYTE-IDENTICAL to the pre-change path): per-cloud step-0 normaliser, then mean of l/s.
            scale0 = [s if abs(s) > 1e-8 else 1.0 for s in raw0]
            val0 = float(np.mean([l / s for l, s in zip(raw0, scale0)]))      # == 1.0, exactly as before
        else:
            # PEARSON_DELTA: already a bounded, gene-scale-free correlation -- MEAN over clouds, NO normalisation.
            scale0 = None
            val0 = float(np.mean(raw0))
        # Step 0 is a CANDIDATE, not just a reference: an arm never ends WORSE than its untrained init (matters for
        # a NULL teacher, whose student must not be FORCED to move). For energy `_best_val`==1.0 => "never helped".
        trace = [val0]
        best = {"loss": val0, "step": 0, "state": snap()}

        def val_score():
            raw = val_raw()
            if val_metric == "energy":
                return float(np.mean([l / s for l, s in zip(raw, scale0)]))
            return float(np.mean(raw))

        # ---- OBSERVED-ONLY test-trace diagnostic (§log_test_trace). Evaluated on the ACTUAL held-out EVAL perts
        # (real truth) every eval step and recorded, so a re-run shows directly whether val tracks test and whether
        # the selected checkpoint is test-near-optimal. It is RNG-neutral (same wrapper) and its value is NEVER
        # read by `improved`/the stopper -- it only ever gets appended to `test_trace`. None (default) => not built.
        test_trace = [float(_rng_neutral(lambda: test_trace_fn(G)))] if test_trace_fn is not None else None

        # §ema OBSERVED-ONLY weight-EMA evaluation. `_eval_ema()` scores the EMA shadow on the SAME val criterion
        # (and, if present, the OBSERVED-ONLY test_trace_fn) WITHOUT disturbing the live training weights: it saves
        # an exact deep copy of the live state_dict, loads the CPU EMA weights into G, scores RNG-neutrally, then
        # RESTORES the live weights. Because val_score() and test_trace_fn are already wrapped by _rng_neutral, the
        # training RNG stream is untouched; the manual state save/restore keeps the live model bit-for-bit. Built
        # ONLY when ema_state is not None (ema_decay > 0); otherwise ema_val_trace/ema_test_trace stay None (no extra
        # compute, byte-identical). Step 0 is a candidate: the EMA equals the init here, matching trace[0]/test_trace[0].
        def _eval_ema():
            """Evaluate the EMA shadow (val + optional test) without perturbing the live weights or the RNG. Returns
            (ema_val, ema_test); ema_test is None when no test_trace_fn. Requires ema_state is not None."""
            live = {kk: vv.detach().clone() for kk, vv in G.state_dict().items()}   # exact live-weight snapshot
            G.load_state_dict({kk: vv.to(device) for kk, vv in ema_state.items()}, strict=False)
            ev = val_score()
            et = float(_rng_neutral(lambda: test_trace_fn(G))) if test_trace_fn is not None else None
            G.load_state_dict(live)                                                  # restore exact live weights
            return ev, et
        if ema_state is not None:
            _ev0, _et0 = _eval_ema()
            ema_val_trace = [_ev0]
            ema_test_trace = ([_et0] if test_trace_fn is not None else None)
            ema_steps = [0]                         # training step for each ema_val_trace entry (index -> step)
            if ema_select:                          # §genfrontier step-0 EMA (== init) is a candidate too
                ema_sel_best = {"val": _ev0, "state": {k: v.clone() for k, v in ema_state.items()}}
        else:
            ema_val_trace = None
            ema_test_trace = None
            ema_steps = None

        # §dualval OBSERVED-ONLY secondary val trace: logs what the OTHER selection metric (energy<->pearson_delta)
        # would see each eval, so a post-hoc analysis can compare energy-selection vs pearson-selection against the
        # oracle test_trace. It NEVER drives selection or early-stop. log_dual_val=False (DEFAULT) => None, no extra
        # compute, byte-identical to today.
        alt_metric = "pearson_delta" if val_metric == "energy" else "energy"
        alt_trace = None
        val_score_alt = None
        if log_dual_val:
            raw0_alt = _val_raw_for(alt_metric)
            if alt_metric == "energy":
                scale0_alt = [s if abs(s) > 1e-8 else 1.0 for s in raw0_alt]
                def val_score_alt():
                    """OBSERVED-ONLY scalar for the ALT energy metric (step-0-normalised mean of l/s)."""
                    raw = _val_raw_for(alt_metric)
                    return float(np.mean([l / s for l, s in zip(raw, scale0_alt)]))
            else:
                def val_score_alt():
                    """OBSERVED-ONLY scalar for the ALT pearson_delta metric (unnormalised mean over clouds)."""
                    return float(np.mean(_val_raw_for(alt_metric)))
            alt_trace = [val_score_alt()]

    # ---- patience-based EARLY STOPPING (§6gc point 5). DISABLED by default (patience==0): the stopper is not
    # constructed and no break can fire, so the loop is byte-identical to the fixed-ceiling code. When enabled it
    # only decides WHEN to quit; the best-val checkpoint above still selects the returned iterate on the RAW score.
    stopper = _EarlyStopper(early_stop_patience, early_stop_min_delta, early_stop_ema,
                            mode=("max" if val_metric == "pearson_delta" else "min")) \
        if (use_val and early_stop_patience > 0) else None
    early_stopped = False
    # §6gz-combined ONE-SHOT LEG-CALIBRATION RECEIPT: True only for a COMBINED arm (WKD-F base AND shape leg both
    # on), so every existing arm skips the `float(loss.detach())` sync and prints nothing (byte-identical path).
    _calib_pending = bool(wkdf_gamma > 0.0 and shape_gamma > 0.0)
    # §6gz-branchA REAL-CELL REWARD target prep. `reward_gamma == 0.0` (DEFAULT) leaves `reward_delta_t` empty and
    # the reward branch in the loop dead, so the trainer is BYTE-IDENTICAL to before (no extra tensor, no extra RNG
    # draw, no arithmetic change) -- proven by the golden-fingerprint no-op tests. When >0, `reward_delta` is a dict
    # {train_drug_idx: (dim,) real mean-delta}; it is converted ONCE to detached device tensors here. The caller
    # (main) has already firewall-asserted its keys are TRAIN drug indices ONLY (assert_reward_targets_train_only +
    # assert_reward_delta_disjoint_eval), so a reward step can never touch a held-out pert's information.
    reward_delta_t = {}
    if reward_gamma > 0.0:
        if not reward_delta:
            raise ValueError("reward_gamma > 0 requires a non-empty reward_delta {train_drug_idx: (dim,) delta}")
        reward_delta_t = {int(d): torch.as_tensor(v, dtype=torch.float32, device=device).detach()
                          for d, v in reward_delta.items()}
    # §6gz-featalign FitNets target prep. `feat_gamma == 0.0` (DEFAULT) leaves `feat_idx` empty and the feature
    # branch in the loop dead, so the trainer is BYTE-IDENTICAL to before (no teacher forward, no projector, no
    # extra tensor). When >0, `feat_idx` is {student_drug_idx: teacher one-hot idx} for TRAIN perts ONLY (the
    # caller firewall-asserted its keys are disjoint from the eval perts), so a feature step can never read a
    # held-out pert's information -- and a step on a transductive EVAL-pert teacher cloud finds `d not in feat_idx`
    # and receives no feature loss.
    feat_idx = {int(d): int(t) for d, t in teacher_pert_index.items()} if feat_gamma > 0.0 else {}
    # §corr-teacher DENOISE-SHIFT target prep. `denoise_shift` empty/None (DEFAULT, every non-denoise arm) leaves
    # `denoise_shift_t` empty and the shift branch in the loop DEAD, so the trainer is BYTE-IDENTICAL to before
    # (no extra tensor, no arithmetic change). When given, it is {train_drug_idx: (dim,) mean-leg shift = mu_hat-mu}
    # for TRAIN perts ONLY (the caller firewall-asserted its keys are disjoint from the eval perts), converted ONCE
    # to detached device tensors. THE FIREWALL'S SECOND LINE lives in the loop: the shift fires only on a TEACHER
    # cloud whose drug idx is a key, so an eval-pert (transductive) teacher cloud and every REAL cloud are untouched.
    denoise_shift_t = ({int(d): torch.as_tensor(v, dtype=torch.float32, device=device).detach()
                        for d, v in denoise_shift.items()} if denoise_shift else {})
    # §fusion BIAS-AWARE TEACHER+REAL FUSION-SHIFT target prep. `fusion_shift` empty/None (DEFAULT, every non-fused
    # arm) leaves `fusion_shift_t` empty and the fusion branch in the loop DEAD, so the trainer is BYTE-IDENTICAL to
    # before (no extra tensor, no arithmetic change). When given, it is {(train_drug_idx, source): (G,) mean-leg
    # shift = mu_hat - mu_source} for TRAIN perts ONLY (the caller firewall-asserted its drug keys are disjoint from
    # the eval perts), converted ONCE to detached device tensors. THE FIREWALL'S SECOND LINE lives in the loop: the
    # shift fires only on a cloud whose (drug idx, source) is a key, so an eval-pert (transductive) teacher cloud
    # finds no key and is untouched -- the fusion redirects TRAIN-pert teacher AND real cloud mean targets only.
    fusion_shift_t = ({(int(d), s): torch.as_tensor(v, dtype=torch.float32, device=device).detach()
                       for (d, s), v in fusion_shift.items()} if fusion_shift else {})
    # §laplacian GENE-MANIFOLD DIRICHLET-ENERGY leg target prep. `lap_gamma == 0.0` (DEFAULT, every non-laplacian
    # arm) leaves `lap_L_t` None and `lap_train_set` empty and the Laplacian branch in the loop DEAD, so the trainer
    # is BYTE-IDENTICAL to before (no extra tensor, no arithmetic change). When active, `laplacian_L` is the (G, G)
    # gene co-expression Laplacian (built from CONTROL+TRAIN cells ONLY, the firewall), converted ONCE to a detached
    # device tensor, and `lap_train_idx` is the set of TRAIN drug indices the penalty fires on (caller firewall-
    # asserted disjoint from the eval perts). THE FIREWALL'S SECOND LINE lives in the loop: the penalty fires only on
    # a cloud whose drug idx is in `lap_train_set`, so an eval-pert (transductive) teacher cloud finds no key.
    lap_L_t = (torch.as_tensor(laplacian_L, dtype=torch.float32, device=device).detach()
               if (lap_gamma > 0.0 and laplacian_L is not None) else None)
    lap_train_set = {int(d) for d in lap_train_idx} if lap_train_idx else set()
    # §mixup PERTURBATION-MIXUP VICINAL DISTILLATION prep (design/pert_mixup_wkdf.md). `mixup_frac == 0.0` (DEFAULT,
    # every non-mixup arm) => `mixup_on` is False, `mix_rng` is None, NO coin-flip draw ever happens in the loop, and
    # this trainer is BYTE-IDENTICAL to before (same RNG stream, sampler, opt trajectory, returned model). When >0,
    # `mixup_target` is {train_drug_idx: (G,) teacher mean} for TRAIN perts ONLY (the caller firewall-asserted its
    # keys are disjoint from the eval perts via assert_mixup_index_disjoint_eval), converted ONCE to detached device
    # tensors; `mix_rng` is a DEDICATED numpy Generator (isolated from the training sampler `rng`) so the vicinal
    # draws never perturb the normal steps' cloud order. THE FIREWALL'S SECOND LINE is `mixup_pool` = the TRAIN drug
    # indices of `mixup_mu_t` -- the ONLY perts a vicinal step samples p,q (and the scramble null's r) from.
    mixup_on = mixup_frac > 0.0
    mixup_mu_t, mixup_pool, mix_rng, _pert_dim = {}, [], None, 0
    if mixup_on:
        if not (0.0 < mixup_frac <= 1.0):
            raise ValueError(f"mixup_frac must be in (0,1] (0 = off), got {mixup_frac!r}")
        if mixup_beta <= 0.0:
            raise ValueError(f"mixup_beta (the Beta(a,a) concentration) must be > 0, got {mixup_beta!r}")
        if not mixup_target:
            raise ValueError("mixup_frac>0 requires a non-empty mixup_target {train_drug_idx: (G,) teacher mean}")
        if mixup_ctrl_key is None or mixup_ctrl_key not in C:
            raise ValueError(f"mixup_frac>0 requires mixup_ctrl_key present in the control pools; got {mixup_ctrl_key!r}")
        _pd = getattr(G, "pert_dim", None)          # mixup feeds a SOFT pert_emb: needs StateSetStudent.pert_dim
        if _pd is None:
            raise ValueError(f"mixup is defined only for a StateSetStudent-like student with .pert_dim (soft "
                             f"pert_emb conditioning); got {type(G).__name__}")
        _pert_dim = int(_pd)
        mixup_mu_t = {int(d): torch.as_tensor(v, dtype=torch.float32, device=device).detach()
                      for d, v in mixup_target.items()}
        mixup_pool = sorted(mixup_mu_t)             # THE vicinal-sample pool: TRAIN drug indices ONLY (the firewall)
        if len(mixup_pool) < 2:
            raise ValueError(f"mixup needs >= 2 TRAIN perts to interpolate between, got {len(mixup_pool)}")
        mix_rng = np.random.default_rng(seed + 90909)   # dedicated vicinal-draw stream (isolated from the sampler)
    # §genfamily FOUR ALL-DEFAULT-INERT loss/rep regularizers (design/generalization_family_v2.md). Each is dead
    # unless its own knob is > 0, so with rdrop_lambda==vicreg_gamma==rkd_gamma==crd_gamma==0 (ALL DEFAULTS) this
    # trainer is BYTE-IDENTICAL to before (same RNG stream, sampler, opt trajectory, returned model):
    #   * rdrop_lambda>0 (distilled_plus_wkdf_rdrop): a SECOND stochastic forward per step + lambda*mean-delta MSE.
    #   * vicreg_gamma>0 (distilled_plus_wkdf_vicreg): variance+covariance decorrelation on the student HIDDEN rep
    #     (the backbone `core._token_features` cached by the base forward -- NO extra forward).
    #   * rkd_gamma>0 (distilled_plus_wkdf_rkd): relational-KD gene-distance-structure MSE on a sampled gene subset.
    #   * crd_gamma>0 (distilled_plus_wkdf_crd): contrastive-KD InfoNCE of the student per-pert delta vs a TRAIN-pert
    #     teacher-delta BANK (fires ONLY on a TRAIN-pert step -- the firewall).
    _vic_core = None
    if vicreg_gamma > 0.0:
        _vic_core = getattr(G, "core", None) or getattr(getattr(G, "backbone", None), "core", None)
        if _vic_core is None or not hasattr(_vic_core, "hidden_dim"):
            raise ValueError(f"vicreg_gamma>0 needs a StateSetStudent-like student with .core.hidden_dim (the "
                             f"backbone hidden rep); got {type(G).__name__}.")
    rkd_rng = np.random.default_rng(seed + 313131) if rkd_gamma > 0.0 else None   # dedicated gene-subsample stream
    crd_bank_t, crd_row = None, {}
    if crd_gamma > 0.0:
        if not crd_bank:
            raise ValueError("crd_gamma>0 requires a non-empty crd_bank {train_drug_idx: (G,) teacher mean-delta}")
        _crd_keys = sorted(int(k) for k in crd_bank)             # THE contrast set: TRAIN drug indices ONLY (firewall)
        crd_row = {d_: i for i, d_ in enumerate(_crd_keys)}
        crd_bank_t = torch.stack([torch.as_tensor(crd_bank[d_], dtype=torch.float32, device=device).detach()
                                  for d_ in _crd_keys])          # (P, G) detached teacher-delta bank
    # §crossfield-dg IRMv1 INTER-PERT INVARIANCE prep (design/crossfield_dg_flow.md). `dg_lambda == 0.0` (DEFAULT,
    # every non-dg arm) => `dg_on` is False, no dg_rng, no group is sampled, NO extra forward ever happens, and this
    # trainer is BYTE-IDENTICAL to before (same RNG stream, sampler, opt trajectory, returned model). When >0, the
    # ENVIRONMENTS are the TEACHER training clouds whose drug index is in `dg_train_idx` (TRAIN drug indices ONLY --
    # the caller firewall-asserted them disjoint from the eval perts). THE FIREWALL'S SECOND LINE lives HERE: `dg_pool`
    # is built by intersecting the teacher clouds already in T with `dg_train_idx`, so an eval-pert (transductive)
    # teacher cloud -- present in T because the distilled arm trains on it -- is EXCLUDED, and a real cloud is excluded
    # too (src != "teacher"). `dg_rng` is a DEDICATED numpy Generator (isolated from the sampler `rng`) so the group
    # draws never perturb the normal steps' cloud order. When the intersection is empty/<2 (e.g. a firewall test that
    # hands train indices absent from the clouds) the per-step gate below simply never fires => byte-identical.
    dg_on = dg_lambda > 0.0
    dg_pool, dg_keys, dg_rng = {}, [], None
    if dg_on:
        if not dg_train_idx:
            raise ValueError("dg_lambda>0 requires dg_train_idx (the TRAIN drug indices = the invariance environments)")
        if dg_ctrl_key is None or dg_ctrl_key not in C:
            raise ValueError(f"dg_lambda>0 requires dg_ctrl_key present in the control pools; got {dg_ctrl_key!r}")
        dg_set = {int(d) for d in dg_train_idx}
        dg_pool = {int(d): t for d, t, s, k in T if s == "teacher" and int(d) in dg_set}
        dg_keys = sorted(dg_pool)                   # THE environment set: TRAIN-pert teacher clouds ONLY (the firewall)
        dg_rng = np.random.default_rng(seed + 51515)   # dedicated group-draw stream (isolated from the sampler)
    stop_step = steps                               # where training ACTUALLY ended (== ceiling unless we break)
    # ---- §trainfull RESUMABLE CHECKPOINTING (design: extend an UNDERTRAINED run instead of re-running it) ------
    # DEFAULT-INERT: ckpt_dir=None (tests, and any caller that does not pass it) => no save; resume_from=None =>
    # start at step 1, byte-identical to before. When enabled, a resume checkpoint captures EVERYTHING needed to
    # continue this arm bit-exactly: the model + optimizer + LR scheduler state, the step counter, the best-val
    # tracker, the early-stopper's plateau counters, the convergence receipt (early_stopped/stop_step), the val
    # curves, and the RNG (torch cpu+cuda + the numpy SAMPLER stream `rng`). Because a HIGHER ceiling with the same
    # best-val selection returns the SAME or a LATER peak, resuming can only EXTEND training past where the prior
    # run stopped -- it can never truncate or worsen a converged result.
    # LIMITATION (documented, not hidden): the dedicated AUXILIARY numpy streams used only by specific arms --
    # mixup (mix_rng), the random-SAM null (sam_rng), rkd (rkd_rng), dg (dg_rng) -- are re-seeded from `seed` at
    # setup and are NOT snapshotted, so an arm that uses one of those legs resumes APPROXIMATELY (its vicinal/null
    # draw order restarts). The train-to-full VALIDATION arms (distilled_plus_wkdf = pure WKD-F base;
    # distilled_plus_wkdf_fishersam = WKD-F base + deterministic Fisher-SAM) use NONE of those streams, so for them
    # resume is bit-exact. ema_state/swa_snaps ARE snapshotted (restored when present).
    _arm_key = str(arm_name or "arm")
    _ckpt_path = os.path.join(ckpt_dir, f"resume_{_arm_key}.pt") if ckpt_dir else None

    def _save_resume(cur_step):
        """Atomically write this arm's resume checkpoint (no-op unless ckpt_dir set and ckpt_every>0)."""
        if not _ckpt_path or ckpt_every <= 0:
            return
        blob = {"step": int(cur_step), "arm": _arm_key, "steps": int(steps),
                "model": G.state_dict(), "opt": opt.state_dict(),
                "sched": (sched.state_dict() if sched is not None else None),
                "best": ({"loss": best["loss"], "step": best["step"], "state": best["state"]} if use_val else None),
                "stopper": ({"smoothed": stopper.smoothed, "best_smoothed": stopper.best_smoothed,
                             "since_improve": stopper.since_improve} if stopper is not None else None),
                "early_stopped": bool(early_stopped), "stop_step": int(stop_step),
                "trace": (list(trace) if use_val else None),
                "test_trace": (list(test_trace) if (use_val and test_trace is not None) else None),
                "alt_trace": (list(alt_trace) if (use_val and alt_trace is not None) else None),
                "ema_state": ema_state, "swa_snaps": swa_snaps,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": (torch.cuda.get_rng_state(device) if on_cuda else None),
                "numpy_rng": rng.bit_generator.state}
        tmp = _ckpt_path + ".tmp"
        torch.save(blob, tmp)
        os.replace(tmp, _ckpt_path)                 # atomic: a reader never sees a half-written checkpoint

    _resume_step = 0
    if resume_from:
        _rp = os.path.join(resume_from, f"resume_{_arm_key}.pt")
        if os.path.exists(_rp):
            _ck = torch.load(_rp, map_location="cpu")   # NFS: load on CPU then move (reference_ckpt_load_nfs)
            G.load_state_dict({k: v.to(device) for k, v in _ck["model"].items()})
            opt.load_state_dict(_ck["opt"])
            for _st in opt.state.values():              # move Adam moments to the param device (load lands on CPU)
                for _k, _v in _st.items():
                    if torch.is_tensor(_v):
                        _st[_k] = _v.to(device)
            if sched is not None and _ck.get("sched") is not None:
                sched.load_state_dict(_ck["sched"])
            if use_val and _ck.get("best") is not None:
                best = {"loss": _ck["best"]["loss"], "step": _ck["best"]["step"], "state": _ck["best"]["state"]}
                trace = list(_ck["trace"]) if _ck.get("trace") is not None else trace
                if test_trace is not None and _ck.get("test_trace") is not None:
                    test_trace = list(_ck["test_trace"])
                if alt_trace is not None and _ck.get("alt_trace") is not None:
                    alt_trace = list(_ck["alt_trace"])
            if stopper is not None and _ck.get("stopper") is not None:
                stopper.smoothed = _ck["stopper"]["smoothed"]
                stopper.best_smoothed = _ck["stopper"]["best_smoothed"]
                stopper.since_improve = _ck["stopper"]["since_improve"]
            if ema_state is not None and _ck.get("ema_state") is not None:
                ema_state = _ck["ema_state"]
            if swa_snaps is not None and _ck.get("swa_snaps") is not None:
                swa_snaps = _ck["swa_snaps"]
            early_stopped = bool(_ck.get("early_stopped", False))
            stop_step = int(_ck.get("stop_step", steps))
            # RESTORE THE RNG LAST -- after all setup RNG-consuming ops (make_student, val evals) have run, so the
            # continued loop draws EXACTLY the mid-training stream the prior run would have. get_rng_state() is a
            # CPU uint8 ByteTensor that torch.save/load round-trips as-is.
            torch.set_rng_state(_ck["torch_rng"])
            if on_cuda and _ck.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(_ck["cuda_rng"], device)
            rng.bit_generator.state = _ck["numpy_rng"]
            _resume_step = int(_ck["step"])
            print(f"  [resume] {_arm_key}: continuing from step {_resume_step}/{steps} "
                  f"(best-val step {best['step'] if use_val else '?'}, "
                  f"early_stopped={early_stopped}) loaded from {_rp}", flush=True)
            if early_stopped:
                print(f"  [resume] {_arm_key}: prior run had ALREADY early-stopped at {stop_step}; the extended "
                      f"ceiling {steps} lets it keep training past that plateau.", flush=True)
                early_stopped, stop_step = False, steps   # re-open training; a new plateau must re-form under patience
        else:
            print(f"  [resume] WARNING: --resume_from set but {_rp} not found (arm predates resumable "
                  f"checkpointing?) -- starting {_arm_key} FRESH from step 1.", flush=True)
    w = cloud_weights([(d, None, s) for d, _, s, _ in T])
    uniform = bool(np.allclose(w, w[0]))            # balanced weights ARE uniform => keep m6's exact RNG path
    for step in range(_resume_step + 1, steps + 1):
        # §mixup decide if THIS step is a VICINAL (mixup) step. Gated behind `mixup_on` (mixup_frac>0), so
        # with mixup OFF no draw is taken and the loop is BYTE-IDENTICAL to before (the else-branch always runs).
        do_mixup = mixup_on and float(mix_rng.random()) < mixup_frac
        if do_mixup:
            # §mixup VICINAL STEP (design/pert_mixup_wkdf.md): sample two TRAIN perts p,q and lam~Beta(a,a), feed
            # the student the MIXED conditioning d_mix = lam*e_p+(1-lam)*e_q, and match its mixed-condition mean
            # to the interpolated teacher target lam*mu_p+(1-lam)*mu_q under the WKD-F MEAN leg (std leg unchanged).
            # THE FIREWALL LIVES HERE (second line): p,q (and the scramble null's r) are drawn from `mixup_pool` =
            # the TRAIN drug indices of `mixup_mu_t` ONLY (caller-asserted disjoint from eval), so a vicinal step
            # can NEVER touch a held-out pert; and mixup is NOT applied at inference (a hard one-hot is).
            _p, _q = (int(x) for x in mix_rng.choice(mixup_pool, size=2, replace=False))
            _lam = float(mix_rng.beta(mixup_beta, mixup_beta))
            _tq = _q
            if mixup_scramble:                      # SHUFFLED-TARGET NULL: pair the SAME conditioning (p,q) with a
                _tq = int(mix_rng.choice([x for x in mixup_pool if x != _q]))   # RANDOM other train pert r != q
            _dmix = build_mixup_pert_vec(_pert_dim, _p, _q, _lam, device=device, dtype=torch.float32)
            _mpool = C[mixup_ctrl_key]              # teacher clouds' shared control pool (mu_p,mu_q are its deltas)
            _mb = min(bs, len(_mpool))
            _mctrl = _mpool[torch.randint(0, len(_mpool), (_mb,), device=device)]
            _pred_mix = G(_mctrl, _p, pert_vec=_dmix)                          # student under MIXED conditioning
            _interp = mixup_interpolate(mixup_mu_t[_p], mixup_mu_t[_tq], _lam)  # interpolated teacher mean target
            _pn_mix = _pred_mix if feat_gain is None else _pred_mix * feat_gain   # feat_gain'd bed (dps parity)
            _tn_mix = _interp if feat_gain is None else _interp * feat_gain
            loss = wkdf_gamma * mixup_mean_leg(_pn_mix, _tn_mix, wkdf_ratio)   # WKD-F mean leg only, SAME ratio
        else:
            i = int(rng.integers(0, len(T))) if uniform else int(rng.choice(len(T), p=w))
            d, t, src, k = T[i]
            b = min(bs, len(t))
            tgt = t[torch.randint(0, len(t), (b,), device=device)]
            pool = C[k]
            ctrl = pool[torch.randint(0, len(pool), (b,), device=device)]
            pred = G(ctrl, d)
            # §6gz-combined-fixes F1 -- PER-GENE FEATURE NORMALISATION of the WKD-F bed (`set_distill/energy.
            # fit_gene_gain`). `feat_gain is None` (DEFAULT) rebinds the SAME tensor objects, so every existing arm's
            # graph, RNG stream and numbers are byte-identical. When given, the FROZEN diagonal gain is applied to
            # BOTH clouds -- an invertible change of coordinates, the cell analogue of the BatchNorm that WKD-F's
            # mandatory `ConvReg(use_bn=True)` puts in front of `wkd_feature_loss` (see `fit_gene_gain`'s docstring
            # for why it is frozen and two-sided rather than a trainable student-only projector). The energy-KD path
            # below is deliberately left on the RAW clouds: F1 is a hypothesis about the WKD-F bed, and `main()`
            # hands `feat_gain` only to the arms that carry a WKD-F base.
            pn, tn = (pred, tgt) if feat_gain is None else (pred * feat_gain, tgt * feat_gain)
            # §rb RAO-BLACKWELLISED TARGET. `tgt` above is a WITH-REPLACEMENT resample of ~256 cells from a ~300
            # cell cloud, and WKD-F immediately reduces it to per-gene mean and std -- so the resample injects
            # pure estimator noise into the target statistics. Measured at convergence:
            #   E||mu_hat_t - mu_t||^2 = sum_g v_t/256 = 0.5917  vs a systematic mean leg of 0.6100
            # i.e. ~49% of the mean leg's value is resampling noise. It is student-INDEPENDENT so it biases no
            # gradient, but it roughly DOUBLES the mean-leg gradient variance (SNR ~ 1.0 in squared norm). The
            # minimal sufficient statistic for both legs is the FULL cloud's mean and std, so the resample is a
            # strict waste -- this is a Rao-Blackwellisation (Blackwell 1947) of the loss's own estimator of its
            # target, not a change of objective: the POPULATION objective is identical, only its variance falls.
            # Distinct from the refuted "target denoising" work (build_denoise_shift / low-rank shrinkage /
            # fusion), which attacked the CLOUD's estimate of the POPULATION; this attacks the LOSS's estimate of
            # the CLOUD. Off (DEFAULT) => byte-identical. Only the WKD-F legs use it: the sinkhorn/MMD legs need
            # equal-size clouds, so they keep `tn`.
            tn_wkdf = tn if not wkdf_exact_target else (t if feat_gain is None else t * feat_gain)
            # §corr-teacher CORRELATION-CONSISTENT TEACHER (optimal low-rank denoising of the mean leg). `denoise_shift_t`
            # empty (DEFAULT) => this branch is DEAD and `tn` is untouched (byte-identical). When active, a TEACHER-source
            # cloud of a TRAIN pert has its teacher target SHIFTED by (mu_hat - mu) -- the shrinkage correction of that
            # pert's teacher delta row. Adding a CONSTANT per-gene vector to every cell moves the per-gene MEAN by exactly
            # the shift and leaves the per-gene STD EXACTLY unchanged (std is shift-invariant), so ONLY the WKD-F mean leg
            # is distilled to the denoised target mu_hat; the std leg is identical to distilled_(plus_)wkdf's. THE FIREWALL
            # LIVES HERE (second line): the shift fires ONLY when `src == "teacher"` and `d` is a key of denoise_shift_t
            # (TRAIN drug indices only, caller-asserted), so an eval-pert (transductive) teacher cloud finds no key and a
            # REAL cloud (src != "teacher") is never shifted -- the denoiser touches TRAIN-pert teacher targets only.
            if denoise_shift_t and src == "teacher":
                _dsh = denoise_shift_t.get(d)
                if _dsh is not None:
                    tn = apply_denoise_shift(tn, _dsh)
            # §fusion BIAS-AWARE TEACHER+REAL FUSION (design/bias_aware_fusion.md). `fusion_shift_t` empty (DEFAULT) =>
            # this branch is DEAD and `tn` untouched (byte-identical). When active, a TRAIN-pert cloud -- TEACHER OR
            # REAL -- has its per-gene MEAN target moved to the SHARED fused mu_hat by ADDING the precomputed
            # per-(drug,source) shift (mu_hat - mu_source): teacher clouds by (mu_hat - mu_teacher), real clouds by
            # (mu_hat - mu_real). Adding a CONSTANT per-gene vector to every cell moves the per-gene MEAN by exactly the
            # shift and leaves the per-gene STD EXACTLY unchanged, so ONLY the WKD-F mean leg is redirected (to mu_hat)
            # and the std leg is identical to distilled_plus_wkdf's. Redirecting BOTH sources is what makes the student's
            # mean target EQUAL mu_hat (not a re-pool of it) and makes the arm reduce to dps when w == the count weight.
            # THE FIREWALL LIVES HERE (second line): the shift fires ONLY when `(d, src)` is a key of fusion_shift_t
            # (TRAIN drug indices only, caller-asserted), so an eval-pert (transductive) teacher cloud finds no key and
            # is untouched -- the fusion touches TRAIN-pert clouds only, and it is NOT applied at inference. Reuses the
            # audited apply_denoise_shift seam (target + shift) whose sign/std-invariance a test already pins.
            if fusion_shift_t:
                _fsh = fusion_shift_t.get((d, src))
                if _fsh is not None:
                    tn = apply_denoise_shift(tn, _fsh)
            # §wkdf WKD-F BASELINE (NeurIPS'24, `set_distill/wkd_baseline.py`). `wkdf_gamma == 0` (DEFAULT) leaves the
            # expression EXACTLY `_kd(pred, tgt, ctrl)` -- byte-identical to every existing arm (no extra RNG draw, no
            # extra tensor op). When >0 the WKD-F objective `ratio*MSE(mean) + MSE(std)` REPLACES the energy KD, because
            # that is what WKD-F IS: the closed-form W2^2 between two diagonal Gaussians, used as the whole feature-KD
            # discrepancy (their CE term has no analogue here -- the teacher-only arms consume no real labels). It is
            # therefore the strongest published SINGLE-TEACHER distributional-KD baseline, run on the same clouds, the
            # same student init, the same sampler and the same best-val criterion as the VISReg arms.
            # §6gz-COMBINED (design/combined_wkdf_shape.md): the ternary chooses the BASE discrepancy ONLY, and the
            # §6gt shape term below is ADDED to whatever it returns. So `wkdf_gamma > 0` AND `shape_gamma > 0`
            # together already compute the combined objective `gamma_w * WKD-F + gamma_s * SW(shape)` with NO
            # trainer surgery -- the only thing that had to change is the per-arm wiring in main(), which previously
            # never handed both gammas to the same arm. `distilled_wkdf` still receives shape_gamma == 0, so the
            # published baseline stays unmixed and faithful; the combination lives in its own arm.
            # §6gz-wkdf-battery ROBUST-HUBER MEAN LEG. `huber_gamma <= 0` (DEFAULT) leaves the WKD-F base EXACTLY as
            # `wkdf_loss` -- byte-identical, the huber path is never entered (no quantile op, no extra tensor). When
            # >0 (only the distilled_huberwkdf/distilled_plus_huberwkdf arms, via arm_leg_weights) the mean leg is the
            # robust Huber `wkdf_huber_loss` (delta_h calibrated per batch at the huber_delta quantile of |mu_s-mu_t|);
            # the std leg is unchanged. Same wkdf_gamma weight as distilled_wkdf, so the ONLY difference from the WKD-F
            # baseline is MSE(mean) -> Huber(mean). Requires wkdf_gamma>0 (the WKD-F base); guarded in main().
            if wkdf_gamma <= 0.0:
                loss = _kd(pred, tgt, ctrl)
            elif huber_gamma > 0.0:
                loss = wkdf_gamma * wkdf_huber_loss(pn, tn, huber_delta=huber_delta, ratio=wkdf_ratio, eps=wkdf_eps)
            elif logit_std:
                # §genfamily LOGIT-STANDARDIZATION (Sun CVPR'24): the WKD-F MEAN leg becomes the Z-SCORED mean-delta
                # match (metric-shaped/correlation loss), std leg UNCHANGED. `_cmean` is the shared per-gene control
                # mean in the SAME (feat_gain'd) bed as pn/tn, so the delta pn.mean(0)-_cmean is consistent.
                _cmean = ctrl.mean(dim=0) if feat_gain is None else (ctrl * feat_gain).mean(dim=0)
                loss = wkdf_gamma * wkdf_std_loss(pn, tn, _cmean, ratio=wkdf_ratio, tau=std_tau, eps=wkdf_eps)
            else:
                loss = wkdf_gamma * wkdf_loss(pn, tn_wkdf, ratio=wkdf_ratio, eps=wkdf_eps)
            base_val = float(loss.detach()) if _calib_pending else 0.0        # for the one-shot leg calibration print
            # §xcell-ccc SELF-NORMALISING LEG BALANCE (PertAdapt, Bai et al., bioRxiv 10.1101/2025.11.21.689655):
            # capture the WKD-F base MAGNITUDE every step so an added leg can be expressed as a SHARE of the base
            # instead of an absolute weight. Detaching an existing tensor adds no graph op and changes no number,
            # so this line is a no-op for every arm that does not use `*_autobalance`.
            _base_mag = loss.detach()
            # §6gt VISReg-inspired DECOUPLED SCALE/SHAPE term. `shape_gamma == 0` (DEFAULT) is BYTE-IDENTICAL to the
            # energy-only path (`pred` is the SAME single forward, no extra RNG draw). When >0, add a Sliced-Wasserstein
            # SHAPE loss between the student's and teacher's CENTERED cell clouds (each minus its own per-cloud mean),
            # so the term is PURE distributional shape -- the heterogeneity the mean/energy already own is subtracted
            # out and the linear/perturb_mean baseline captures only the mean. Fresh MC directions each step (drawn from
            # the seeded global RNG, so still deterministic). NOTE: this ADDS torch-RNG draws, so a shape run is NOT
            # byte-identical to an energy run -- it is a separate arm (distilled_shape), never the historical `distilled`.
            if shape_gamma > 0.0:
                ac = pn - pn.mean(0, keepdim=True)                           # CENTERED student cloud (pure shape)
                bc = tn - tn.mean(0, keepdim=True)                           # CENTERED teacher cloud
                # §6gt-w SHAPE-IN-WHITENED-SPACE: when `shape_whiten` (a d x d operator) is given, take the SW sketch in
                # the whitened/Mahalanobis coordinates (the centered clouds mapped by W) instead of raw gene space, so
                # the shape term rewards the drug-SPECIFIC sub-directions (down-weight the shared stress direction, §6gw)
                # rather than being dominated by the loud shared axis. `shape_whiten is None` (DEFAULT) is the raw-space
                # SW -- byte-identical to the historical distilled_shape path (the intermediate `ac/bc` carry the SAME
                # tensor values as the inline `pred - pred.mean(...)`, and the SW's RNG draw is unchanged). Only the SW
                # SKETCH is whitened; the base energy KD above stays raw (like distilled_shape), so its val criterion is
                # consistent with distilled_shape. W is fixed (fit once, no grad); with W==I this is a bit-for-bit no-op.
                if SWt is not None:
                    ac = ac @ SWt.transpose(0, 1)
                    bc = bc @ SWt.transpose(0, 1)
                # §6gz-combined: "centred" (DEFAULT) is the historical leg, unchanged. "standardized" replaces it by
                # the EXACT shape RESIDUAL of the 1-D W2^2 split (each projection also divided by its own std), which
                # is scale-free -- so it cannot re-fight the sigma leg of the WKD-F base it is combined with.
                # §6gz-combined-fixes F3 -- the 1-D per-slice ESTIMATOR. "w2" (DEFAULT) keeps the published call
                # EXACTLY as it was (same functions, same single RNG draw), so no existing arm can move; "cramer" /
                # "debiased" swap in the unbiased / self-term-subtracted estimators (`set_distill/energy.
                # sliced_shape_distance`), which is the only remedy that attacks the 43.6 %/80.6 % finite-sample
                # FLOOR a scalar leg weight provably cannot separate from signal (§6gz-combined-diagnosis §D).
                if shape_estimator == "w2":
                    sw = sliced_wasserstein_sq(ac, bc, n_proj=shape_n_proj) if shape_mode == "centred" \
                        else sliced_wasserstein_sq_standardized(ac, bc, n_proj=shape_n_proj)
                else:
                    sw = sliced_shape_distance(ac, bc, n_proj=shape_n_proj, mode=shape_mode,
                                               estimator=shape_estimator)
                # §6gz-combined-fixes F2 -- WKD's OWN cosine decay of the added leg (`COSINE_DECAY_EPOCH: 150` of
                # `EPOCHS: 240` in their CIFAR wkd_f config), applied to the SHAPE leg because here WKD-F is the
                # base. `shape_decay_frac <= 0` (DEFAULT) returns `shape_gamma` unchanged => byte-identical.
                g_shape = shape_gamma if shape_decay_frac <= 0.0 else \
                    cosine_decay_weight(shape_gamma, step, steps, shape_decay_frac)
                loss = loss + g_shape * sw
                # ONE-SHOT LEG CALIBRATION RECEIPT (§6gz-combined). Printed at the FIRST step of a COMBINED arm only
                # (both gammas > 0), so no existing arm's stdout or numbers move. The centred-SW leg is ~0.02x the
                # energy term at cell scale and the WKD-F base is a SUM over 2000 genes, so a naive gamma_s would be
                # numerically invisible: this line makes the actual weighted magnitudes -- and the fraction of the
                # total loss the shape leg carries -- auditable in the job log instead of silently mismatched.
                if _calib_pending:
                    _calib_pending = False
                    with torch.no_grad():                # both shape variants + the energy scale, for the record only
                        _raw = {"centred": float(sliced_wasserstein_sq(ac, bc, n_proj=shape_n_proj)),
                                "standardized": float(sliced_wasserstein_sq_standardized(ac, bc, n_proj=shape_n_proj)),
                                "energy_kd": float(kd_loss(pred, tgt, ctrl, space=kd_space))}
                    _sw_w = float(g_shape * sw.detach())
                    _tot = base_val + _sw_w
                    _par = {k: (base_val / v if v > 0 else float("nan")) for k, v in _raw.items()}
                    print(f"[calib] COMBINED arm step 1: wkdf base (gamma_w={wkdf_gamma}) = {base_val:.6g} | "
                          f"shape leg mode={shape_mode} raw={float(sw.detach()):.6g} weighted(gamma_s={shape_gamma})"
                          f"={_sw_w:.6g} | shape share of total = "
                          f"{(_sw_w / _tot if _tot != 0 else float('nan')):.4f} | RAW LEG MAGNITUDES "
                          + ", ".join(f"{k}={v:.6g}" for k, v in _raw.items())
                          + " | gamma_s that would make each leg EQUAL the wkdf base: "
                          + ", ".join(f"{k}={v:.6g}" for k, v in _par.items()), flush=True)
            # §6gt-v FULL VISReg VARIANCE leg: match the student cloud's per-gene std to the teacher's (mean-decoupled),
            # so the loss = energy_KD + shape_gamma*SW(centered) + var_gamma*variance_match. `var_gamma == 0` (DEFAULT)
            # adds NOTHING (no term, no RNG draw) -- byte-identical to the shape-only / energy-only path. This is the
            # explicit scale leg VISReg pairs with the sketch (`set_distill/energy.variance_match_sq`), added AFTER the
            # SW term so it never perturbs the SW's Monte-Carlo direction draw (the shape arm's numbers are unchanged).
            if var_gamma > 0.0:
                loss = loss + var_gamma * variance_match_sq(pn, tn)
            # §6gz-branchA REAL-CELL REWARD leg. `reward_gamma == 0.0` (DEFAULT) => this whole block is skipped (dead,
            # byte-identical). When >0 it adds `reward_gamma * (1 - corr_genes(student mean-delta, REAL-TRAIN mean-delta))`
            # -- BUT ONLY when the sampled drug `d` is a key of `reward_delta_t`. THE FIREWALL LIVES HERE: `reward_delta_t`
            # holds TRAIN drug indices ONLY (caller-asserted), so a step on a transductive EVAL-pert teacher cloud finds
            # `d not in reward_delta_t` and receives NO reward -- the reward provably never reads a held-out pert's real
            # cells. The reward uses the SAME `pred`/`ctrl` as the base step (no extra forward, no extra RNG draw). It is
            # a differentiable metric-shaped auxiliary (energy.delta_corr_loss), not RL machinery. On raw clouds (feat_gain
            # is only for the WKD-F bed): corr is affine-invariant, so the gain would not change the reward anyway.
            if reward_gamma > 0.0 and d in reward_delta_t:
                loss = loss + reward_gamma * delta_corr_loss(pred, ctrl, reward_delta_t[d])
            # §laplacian GENE-MANIFOLD DIRICHLET-ENERGY leg (design/gene_manifold_laplacian.md). `lap_L_t is None`
            # (DEFAULT) => this block is skipped (dead, byte-identical). When active it adds `lap_gamma * delta^T L delta`
            # -- the graph Dirichlet energy of the student's per-batch MEAN-DELTA `delta = mean(pred) - mean(ctrl)` -- BUT
            # ONLY when the sampled drug `d` is in `lap_train_set`. THE FIREWALL LIVES HERE: `lap_train_set` holds TRAIN
            # drug indices ONLY (caller-asserted), so a step on a transductive EVAL-pert teacher cloud finds `d not in
            # lap_train_set` and receives NO penalty; and L itself was built from CONTROL+TRAIN cells ONLY. It uses the
            # RAW `pred`/`ctrl` (NOT the feat_gain'd `pn`/`tn`) because L lives in the raw 2000-HVG gene space the gate
            # built it in and the Dirichlet form is quadratic (not scale-invariant); the same raw clouds the reward leg
            # uses. This is a FUNCTION-SPACE smoothness PRIOR on the student's OUTPUT (Belkin 2006; Shuman 2013), NOT a
            # target change -- a DIFFERENT mechanism from target-cleaning, which the small student self-absorbs
            # (§corr-teacher-GPU-RESULT). No extra student forward (reuses `pred`); no extra RNG draw.
            if lap_L_t is not None and d in lap_train_set:
                loss = loss + lap_gamma * laplacian_penalty(pred, ctrl, lap_L_t)   # + graph Dirichlet energy (smoothness)
            # §6gz-featalign FEATURE-LAYER-ALIGNMENT (FitNets) leg. `feat_gamma == 0.0` (DEFAULT) => this whole block
            # is skipped (dead, byte-identical). When >0 it adds `feat_gamma * MSE(feat_proj(h_student), h_teacher)`
            # -- BUT ONLY when the sampled drug `d` is a key of `feat_idx`. THE FIREWALL LIVES HERE: `feat_idx` holds
            # TRAIN drug indices ONLY (caller-asserted), so a step on a transductive EVAL-pert teacher cloud finds
            # `d not in feat_idx` and gets no feature loss -- the teacher feature is provably read for train perts only.
            # h_student = the student's backbone `_token_features` (res_pred) for the SAME `ctrl` batch produced by the
            # base forward `pred = G(ctrl, d)` above (no extra student forward). h_teacher = the FROZEN teacher's
            # `_token_features` for the IDENTICAL `ctrl` batch + drug `d` (one teacher forward under no_grad, detached),
            # so the two are the SAME representation at the SAME layer over the SAME cell set -- exact FitNets pairing.
            if feat_gamma > 0.0 and d in feat_idx:
                h_student = feat_core._token_features.reshape(-1, feat_proj.in_features)   # (b, H_student)
                h_teacher = teacher_features(teacher_model, ctrl, feat_idx[d])             # (b, 768) detached
                loss = loss + feat_gamma * ((feat_proj(h_student) - h_teacher) ** 2).mean()
            # §genfamily R-DROP stochastic-consistency leg (Liang NeurIPS'21). `rdrop_lambda == 0` (DEFAULT) =>
            # this block is skipped (dead, byte-identical; NO second forward, NO extra RNG draw). When >0 it takes a
            # SECOND stochastic forward on the SAME (ctrl, d) -- the student's forward injects blur noise per call,
            # so pred2 is an independent VIEW -- and adds `rdrop_lambda * mean-delta MSE(pred, pred2)` (the shared
            # control cancels). NO target is read (self-consistency only), so there is no leak surface. Reuses the
            # SAME ctrl/d as the base forward. The extra forward is deliberately on the raw student output.
            if rdrop_lambda > 0.0:
                _pred2 = G(ctrl, d)                                                        # 2nd stochastic view
                loss = loss + rdrop_lambda * rdrop_consistency(pred, _pred2)
            # §genfamily VICReg variance+covariance decorrelation leg (Bardes ICLR'22). `vicreg_gamma == 0`
            # (DEFAULT) => skipped (dead, byte-identical). When >0 it adds `vicreg_gamma * vicreg_penalty(h_student)`
            # on the student's backbone HIDDEN rep `core._token_features` from the SAME base forward (NO extra
            # forward) -- keep the features non-collapsed (per-dim std >= 1) and decorrelated (off-diagonal cov -> 0)
            # so they transfer better to unseen perts. Reads ONLY the student's own activations => no leak surface.
            if vicreg_gamma > 0.0:
                _Z = _vic_core._token_features.reshape(-1, int(_vic_core.hidden_dim))      # (b, H) student hidden rep
                loss = loss + vicreg_gamma * vicreg_penalty(_Z)
            # §genfamily RELATIONAL-KD gene-distance-structure leg (Park CVPR'19; Xu 2025 LDRLD). `rkd_gamma == 0`
            # (DEFAULT) => skipped (dead, byte-identical; NO gene-subsample draw). When >0 it adds `rkd_gamma *
            # rkd_relation_loss(pred, tgt, ctrl, gene_idx)` -- the MSE between the student's and teacher's NORMALISED
            # pairwise gene-distance matrices on a fresh random subset of `rkd_n_genes` genes (drawn from a DEDICATED
            # rng, isolated from the sampler). It matches a higher-order RELATION WKD-F's per-gene marginals miss.
            # Uses the SAME `tgt` the base loss distils (teacher or real train cloud) => no new data, no leak surface.
            if rkd_gamma > 0.0:
                _S = min(int(rkd_n_genes), pred.shape[1])
                _gidx = torch.as_tensor(rkd_rng.choice(pred.shape[1], size=_S, replace=False), device=device)
                loss = loss + rkd_gamma * rkd_relation_loss(pred, tgt, ctrl, _gidx)
            # §genfamily CONTRASTIVE-KD InfoNCE leg (Tian ICLR'20 CRD; BicKD 2026). `crd_gamma == 0` (DEFAULT) =>
            # skipped (dead, byte-identical). When >0 it adds `crd_gamma * crd_infonce(student delta, teacher-delta
            # BANK, positive-row, tau)` -- pull the student's per-pert delta toward its OWN teacher delta and push
            # from OTHER TRAIN perts' teacher deltas. THE FIREWALL LIVES HERE: `crd_row`/`crd_bank_t` hold TRAIN drug
            # indices ONLY (caller-asserted), and the leg fires ONLY when the sampled drug `d` is in `crd_row`, so a
            # step on a transductive EVAL-pert teacher cloud contributes NO contrast -- no held-out rep ever enters.
            if crd_gamma > 0.0 and d in crd_row:
                _s = pred.mean(dim=0) - ctrl.mean(dim=0)                                    # student per-pert delta
                loss = loss + crd_gamma * crd_infonce(_s, crd_bank_t, crd_row[d], crd_tau)
            # §beyondw SINKHORN-DIVERGENCE leg (Feydy AISTATS'19, via the OFFICIAL geomloss library).
            # `sinkhorn_gamma == 0` (DEFAULT) => this block is skipped (dead, byte-identical; NO geomloss import,
            # NO extra tensor op). When >0 (only distilled_plus_wkdf_sinkhorn) it adds `sinkhorn_gamma *
            # S_blur(pn, tn)` -- the entropic-OT divergence between the ACTUAL feat_gain'd student cloud `pn` and
            # teacher cloud `tn` (the SAME clouds WKD-F truncates to a diagonal Gaussian), so it distils what the
            # Gaussian truncation discards. blur is CALIBRATED on val. Reuses `pred`/`tgt` the base leg distils (no
            # new data, no leak surface); no extra student forward, no extra torch-RNG draw.
            if sinkhorn_gamma > 0.0:
                loss = loss + sinkhorn_gamma * sinkhorn_divergence(pn, tn, blur=sinkhorn_blur)
            # §beyondw CHARACTERISTIC-KERNEL MMD leg (Gretton et al. JMLR'12). `mmd_gamma == 0` (DEFAULT) => skipped
            # (dead, byte-identical). When >0 (only distilled_plus_wkdf_mmd) it adds `mmd_gamma * MMD_u^2(pn, tn)` --
            # the standard UNBIASED MMD^2 with a MULTI-SCALE RBF kernel whose bandwidths are the per-batch MEDIAN
            # HEURISTIC (`median_bandwidth`, detached) times the val-CALIBRATED `mmd_bw_scale`, so nothing is guessed.
            # Same ACTUAL clouds as the WKD-F base (pn/tn); a full-moment kernel discrepancy, the kernel counterpart
            # of the Sinkhorn arm. Reuses `pred`/`tgt` (no new data, no leak surface); no extra forward/RNG draw.
            if mmd_gamma > 0.0:
                _mmd_sig = multiscale_bandwidths(median_bandwidth(pn.detach(), tn.detach()) * mmd_bw_scale)
                loss = loss + mmd_gamma * mmd_rbf_sq(pn, tn, _mmd_sig)
            # §6gz-metalign METRIC-ALIGNED cross-gene delta-CORRELATION leg (design/metric_aligned_kd.md; the
            # mechanism is DIST, Huang et al. NeurIPS'22 arXiv:2205.10536, specialised to the perturbation
            # mean-delta -- cite DIST, do NOT claim 1-corr KD as ours). `metric_align_gamma == 0` (DEFAULT) =>
            # skipped (dead, byte-identical; no extra tensor op). When >0 (only distilled_plus_wkdf_metalign) it
            # adds `gamma * (1 - corr_genes(student mean-delta, TEACHER mean-delta))` via the already-audited
            # `delta_corr_loss`. WHY IT IS A DIFFERENT MECHANISM: every other leg here matches the cell-cloud
            # DISTRIBUTION with genes treated independently (WKD-F's diagonal is maximally gene-independent);
            # this matches the CROSS-GENE PATTERN of the mean-delta, which is the object cell-eval's
            # `pearson_delta` actually scores, and it is affine-invariant BY CONSTRUCTION so it never spends
            # student capacity on the per-pert scale/shift the metric discards (§6gz-beatwkdf-design (H)).
            # Target is the TEACHER delta (detached) -- the same substitution every distillation arm makes, so
            # no held-out real cell is ever read: task-ALIGNED, not test-leaking (design doc §5).
            # ADD-to-WKD-F is the pre-registered primary (§4): WKD-F supplies the absolute magnitude anchor that
            # `metalign ALONE` lacked when it lost -0.040 in §6gz-metalign-SCREEN.
            # Note: TEACHER-ONLY FIREWALL (audit 2026-07-28), mirroring `denoise_shift_t and src == "teacher"` above.
            # The dps cloud list is `tea_clouds + real_clouds`, and cloud_weights draws drug-uniform then
            # source-uniform, so with 347 real-train perts of 834 supervising clouds ~41.6% of steps would hand
            # `tgt` a REAL train cloud, NOT the teacher. Without this gate: (a) the design's §2/§5 claim that the
            # target is the TEACHER's delta is false on 42% of steps, (b) the arm becomes a near-duplicate of the
            # existing `distilled_reward` (same loss vs real train deltas), and (c) §6's "decisive" null control
            # is DILUTED -- `apply_null_teacher` scrambles only SIM, so a null run would still feed true
            # real-train delta patterns on those steps and could pass for the wrong reason.
            if metric_align_gamma > 0.0 and src == "teacher":
                _ma_target = (tgt.mean(dim=0) - ctrl.mean(dim=0)).detach()      # (G,) TEACHER mean-delta
                loss = loss + metric_align_gamma * delta_corr_loss(pred, ctrl, _ma_target)
            # §xcell-ccc LIN CONCORDANCE (CCC) + ANTI-COLLAPSE NORM-RATIO legs. Both 0 (DEFAULT) => skipped
            # (dead, byte-identical). CCC = rho * C_b: the SAME cross-gene rho the metric scores, TIMES an
            # accuracy factor that penalises the per-pert scale/shift `pearson_delta` grants for free. This is
            # the FIX for the documented failure of the affine-invariant leg above, not a variation on it:
            # a scale-invariant loss has dL/d||x_hat|| = 0 when x_hat ∝ x, so it supplies NO magnitude gradient
            # and merely DILUTES the base. X-Cell (bioRxiv 10.64898/2026.03.18.712807) instrumented per-loss
            # gradient RMS and measured Pearson/cosine at <5% of total vs CCC at 20-40%, with "conservative
            # collapse" (right direction, ||d_hat||/||d|| ~ 0.17-0.22); swapping to CCC + the norm penalty moved
            # their ablation DE-r 0.050 -> 0.123. Our own §6gz-metalign-SCREEN numbers are that failure mode
            # exactly: ALONE -0.040 (collapse), ADD +0.0075 (dilution). Same TEACHER-delta target, so equally
            # leak-free; no extra RNG draw, so the same-seed pairing to distilled_plus_wkdf stays valid.
            # Same TEACHER-ONLY FIREWALL as the metalign leg above, for the same three reasons.
            if (ccc_gamma > 0.0 or dnorm_gamma > 0.0) and src == "teacher":
                _cc_target = (tgt.mean(dim=0) - ctrl.mean(dim=0)).detach()      # (G,) TEACHER mean-delta
                # §xcell-ccc SELF-NORMALISING BALANCE. `leg_autobalance` (DEFAULT False) => the historical
                # absolute-weight path, byte-identical. When True, each leg is rescaled by base/leg (detached), so
                # `gamma` becomes the leg's TARGET SHARE of the base magnitude rather than an absolute weight:
                # gamma=1.0 makes the leg's contribution equal the base, 0.1 makes it 10%. This is PertAdapt's
                # alpha_a = stopgrad[(L_a+L_b)/L_a] in the equivalent two-term form, and it is the principled fix
                # for the drift the audit measured: WKD-F's legs are gene SUMS over G=2000 whose magnitude falls
                # ~2 orders of magnitude from init to convergence, so NO fixed gamma holds a constant share
                # (parity gamma ~O(10^3) at init, O(1-10) near convergence). The scale is DETACHED, so it
                # reweights the gradient without contributing a gradient of its own.
                def _bal(leg_val):
                    if not leg_autobalance:
                        return leg_val
                    return leg_val * (_base_mag / (leg_val.detach().abs() + 1e-12))
                if ccc_gamma > 0.0:
                    # §ccc-decay WKD'S OWN LEG SCHEDULE, applied to the concordance leg. The parent method's
                    # official CIFAR config decays its feature leg to zero over the last 37.5% of training
                    # (`COSINE_DECAY_EPOCH: 150` of `EPOCHS: 240`), and §6gz-combined-diagnosis measured a leg's
                    # gradient share swinging 127x inside 1000 steps -- so a weight fixed at step 1 governs
                    # nothing later. MECHANISM HERE: the correlation leg should help EARLY (directional shaping
                    # while the student is far from the target) and hurt LATE (fighting the mean leg's precise
                    # fit once the direction is right). A decay keeps the early benefit and removes the late
                    # interference -- which is exactly the shape of every measured CCC result: a small positive
                    # that never separates from zero. `ccc_decay_frac == 0` (DEFAULT) = constant weight, unchanged.
                    _g_ccc = (ccc_gamma if ccc_decay_frac <= 0.0
                              else cosine_decay_weight(ccc_gamma, step, steps, ccc_decay_frac))
                    loss = loss + _g_ccc * _bal(delta_ccc_loss(pred, ctrl, _cc_target,
                                                               cb_power=ccc_cb_power))
                if dnorm_gamma > 0.0:
                    loss = loss + dnorm_gamma * _bal(delta_norm_ratio_loss(pred, ctrl, _cc_target))
            # §crossfield-dg IRMv1 INTER-PERT INVARIANCE leg (Arjovsky et al. 2019). `dg_on` False (DEFAULT) OR fewer
            # than 2 firewall-valid environments => this block is SKIPPED (dead, byte-identical; NO extra forward, NO
            # dg_rng draw). When active it samples a GROUP of `dg_group` TRAIN perts (environments) from `dg_keys`
            # (TRAIN-pert teacher clouds ONLY -- the firewall), computes each environment's WKD-F risk under a SHARED
            # dummy scale=1.0 `classifier', and adds `dg_lambda * irm_penalty(risks, scale)` = the mean squared
            # gradient of the per-env risk w.r.t. that scale -- pushing the student toward pert-INVARIANT structure
            # that transfers to held-out perts. The extra forwards use the SAME feat_gain'd WKD-F bed as the base leg
            # (dps parity). THE SCRAMBLED-PERT-GROUPING NULL (`dg_scramble`, design/crossfield_dg_flow.md): pair each
            # environment's student conditioning `dj` with a RANDOM OTHER train pert's teacher target, destroying the
            # true per-pert grouping -- a gain that SURVIVES this is a generic gradient-norm effect, NOT pert-invariance.
            if dg_on and len(dg_keys) >= 2:
                _k = min(int(dg_group), len(dg_keys))
                _grp = [int(x) for x in dg_rng.choice(dg_keys, size=_k, replace=False)]
                _scale = torch.ones((), device=device, dtype=pred.dtype, requires_grad=True)
                _dg_pool = C[dg_ctrl_key]
                _dgb = min(bs, len(_dg_pool))
                _risks = []
                for _dj in _grp:
                    _tea = dg_pool[_dj]                                      # this environment's teacher cloud
                    _cc = _dg_pool[torch.randint(0, len(_dg_pool), (_dgb,), device=device)]
                    _pj = G(_cc, _dj)                                        # student under this pert's hard one-hot
                    _tj_src = _dj
                    if dg_scramble:                                         # NULL: random other train pert's target
                        _tj_src = int(dg_rng.choice([x for x in dg_keys if x != _dj]))
                    _teat = dg_pool[_tj_src]
                    _tj = _teat[torch.randint(0, len(_teat), (min(bs, len(_teat)),), device=device)]
                    _pnj = _pj if feat_gain is None else _pj * feat_gain     # feat_gain'd bed (dps parity)
                    _tnj = _tj if feat_gain is None else _tj * feat_gain
                    _risks.append(wkdf_gamma * wkdf_loss(_scale * _pnj, _tnj, ratio=wkdf_ratio, eps=wkdf_eps))
                loss = loss + dg_lambda * irm_penalty(_risks, _scale)
        opt.zero_grad()
        loss.backward()
        # §genfrontier SAM / Fisher-SAM (design/generalization_frontier.md). `sam_rho == 0` (DEFAULT) => this whole
        # block is SKIPPED and the update is the untouched Adam step below (byte-identical). When >0 it makes the
        # step SHARPNESS-AWARE (Foret ICLR'21): the FIRST backward above gave g = grad at w; perturb the weights to
        # the rho-ball ASCENT point w+eps (Euclidean SAM eps=rho*g/||g||; Fisher-SAM eps=rho*F^{-1}g/sqrt(g^T F^{-1}
        # g), the diagonal-Fisher/natural-gradient perturbation; sam_random => a random-direction eps of radius rho,
        # the NULL control), recompute the SAME dps WKD-F loss THERE (one extra forward+backward on the SAME batch),
        # then RESTORE w exactly so `opt.step()` updates the ORIGINAL weights using the gradient AT THE PERTURBED
        # POINT -> flat minima. The guard above ensures the inline `loss` is the pure WKD-F base, so the recompute
        # (`_sam_wkdf_loss`) is the identical objective at w+eps. eps is stored to undo the move bit-for-bit.
        # §genfamily ASAM (sam_asam: adaptive scale-invariant perturbation, eps=rho*|w|^2 g/||T_w g||), GSAM
        # (gsam_alpha: after the perturbed backward, DESCEND g_s while ascending the surrogate gap along the clean
        # gradient's component ORTHOGONAL to g_s), and the STACK (sam_fisher + swa_frac) all reuse THIS ONE seam:
        # ASAM only changes the perturbation `_eps` (via sam_epsilon(asam=True, params)); GSAM only rewrites the
        # final `.grad`; the STACK is Fisher-SAM here plus the SWA snapshot below. All inert when their knob is off.
        if sam_rho > 0.0:
            _sam_params = list(G.parameters())
            _sam_grads = [p.grad for p in _sam_params]
            # §genfamily GSAM needs the CLEAN gradient g AFTER the perturbed recompute overwrites .grad, so clone it
            # now (before opt.zero_grad below zeroes these SAME tensor objects). None unless gsam_alpha>0.
            _gsam_clean = ([None if g is None else g.detach().clone() for g in _sam_grads]
                           if gsam_alpha > 0.0 else None)
            if sam_random:                                                  # NULL: random direction, radius rho
                _sam_grads = [None if g is None else
                              torch.randn(g.shape, generator=sam_rng, device=g.device, dtype=g.dtype)
                              for g in _sam_grads]
            _eps = sam_epsilon(_sam_grads, sam_rho, fisher=(sam_fisher and not sam_random),
                               asam=(sam_asam and not sam_random), params=_sam_params)
            with torch.no_grad():
                for _p, _e in zip(_sam_params, _eps):
                    if _e is not None:
                        _p.add_(_e)                                         # ascend to w + eps
            opt.zero_grad()
            _p2 = G(ctrl, d)                                                # dps WKD-F loss recomputed at w+eps
            _pn2, _tn2 = (_p2, tgt) if feat_gain is None else (_p2 * feat_gain, tgt * feat_gain)
            _sam_loss = wkdf_gamma * wkdf_loss(_pn2, _tn2, ratio=wkdf_ratio, eps=wkdf_eps)
            _sam_loss.backward()                                            # grad AT w + eps  (== g_s)
            with torch.no_grad():
                for _p, _e in zip(_sam_params, _eps):
                    if _e is not None:
                        _p.sub_(_e)                                         # restore w exactly (undo the ascent)
                # §genfamily GSAM: replace g_s by the surrogate-gap update g_s - alpha*g_perp (g_perp = clean grad
                # component orthogonal to g_s, projected out globally). alpha==0 (every non-gsam arm) never enters.
                if gsam_alpha > 0.0:
                    _g_s = [p.grad for p in _sam_params]
                    _g_new = gsam_gradients(_gsam_clean, _g_s, gsam_alpha)
                    for _p, _ng in zip(_sam_params, _g_new):
                        if _ng is not None:
                            _p.grad = _ng
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(G.parameters(), max_grad_norm)   # §6gk STATE clips at 0.8
        opt.step()
        if sched is not None:
            sched.step()                                                    # §6gk warmup+cosine (no-op if disabled)
        # §ema maintain the CPU weight-EMA shadow ONCE per optimizer step (after the update). Done on CPU float32 so
        # it never grows GPU memory (students are small), and it touches NEITHER the live model NOR the training RNG
        # -- so with ema_decay==0 (ema_state is None) this is a dead branch and the run stays byte-identical.
        if ema_state is not None:
            sd = G.state_dict()
            for k in ema_state:
                ema_state[k].mul_(ema_decay).add_(sd[k].detach().float().cpu(), alpha=1.0 - ema_decay)
        if wb is not None:                              # live per-step training-energy curve (no-op if W&B off)
            wb.log({"train/energy": float(loss)}, step=step)
        if use_val and (step % eval_every == 0 or step == steps):
            vl = val_score()
            trace.append(vl)
            # OBSERVED-ONLY (§log_test_trace): record test pearson_delta on the REAL held-out EVAL perts. This is
            # the ONLY place test_trace is touched, and it is appended AFTER the checkpoint/early-stop decisions
            # read `vl` -- it can NEVER influence selection or stopping. RNG-neutral (same wrapper as the val call).
            if test_trace is not None:
                test_trace.append(float(_rng_neutral(lambda: test_trace_fn(G))))
            # §dualval OBSERVED-ONLY: append the OTHER metric's val score on the SAME eval steps. Like test_trace it
            # is never read by `improved`/the stopper -- it only ever gets appended, so selection is untouched.
            if alt_trace is not None:
                alt_trace.append(val_score_alt())
            # §ema OBSERVED-ONLY: score the weight-EMA shadow on the SAME eval step and record it. Like test_trace/
            # alt_trace it is NEVER read by `improved`/the stopper and does not change the returned best-val model --
            # it is recorded purely for a post-hoc EMA-vs-best-val comparison. The live weights are saved/restored
            # inside _eval_ema so this cannot perturb training. Only runs when ema_state is not None (ema_decay > 0).
            if ema_val_trace is not None:
                _ev, _et = _eval_ema()
                ema_val_trace.append(_ev)
                ema_steps.append(step)
                if ema_test_trace is not None:
                    ema_test_trace.append(_et)
                # §genfrontier EMA-SELECT: capture the EMA shadow at its BEST val iterate (a CPU clone), so the end
                # of the loop can return it iff it beats the best-val single point. ema_select=False (every other
                # arm) never enters here, so the observed-only EMA is byte-identical.
                if ema_select and (ema_sel_best is None
                                   or ((_ev > ema_sel_best["val"]) if higher_better else (_ev < ema_sel_best["val"]))):
                    ema_sel_best = {"val": _ev, "state": {k: v.clone() for k, v in ema_state.items()}}
            # §genfrontier SWA: snapshot the live weights at this eval (a CPU clone) into the tail buffer. swa_snaps
            # is None (every other arm) => byte-identical no-op. The tail (last swa_frac) is averaged at the END.
            if swa_snaps is not None:
                swa_snaps.append({k: v.detach().cpu().clone() for k, v in G.state_dict().items()})
            # SELECTION: energy is MIN, pearson_delta is MAX. `best["loss"]` holds the current best val SCORE
            # (misnamed for pearson but kept to minimise churn; `_best_val` surfaces it either way).
            improved = (vl > best["loss"]) if higher_better else (vl < best["loss"])
            if improved:
                best.update(loss=vl, step=step, state=snap())
            # LIVE VALIDATION CURVE -- the whole point (§6gz-wandb-default). Logged AFTER the selection update so
            # `val/best*` reflect THIS eval, which is what makes an EARLY PEAK visible while the job is running:
            # a `val/best_step` that stops moving thousands of steps ago is the 257112 signature (an arm peaking
            # at ~12% of the ceiling), and it now shows up in minutes instead of after 3 x 2h50m of GPU. The key
            # NAMES THE ACTUAL METRIC (VAL_WANDB_KEY) -- never a hardcoded `energy_norm`.
            if wb is not None:
                _k = VAL_WANDB_KEY[val_metric]
                _payload = {f"val/{_k}": float(vl),
                            f"val/best_{_k}": float(best["loss"]),
                            "val/best_step": int(best["step"])}
                # OBSERVED-ONLY series, logged only when the caller asked for them; they never select anything.
                if test_trace:
                    _payload["test/pearson_delta_observed"] = float(test_trace[-1])
                if alt_trace:
                    _payload[f"val_alt/{VAL_WANDB_KEY[alt_metric]}"] = float(alt_trace[-1])
                wb.log(_payload, step=step)
            # EARLY STOP once the SMOOTHED val metric has plateaued for `patience` evals (best-val ckpt untouched).
            # The stopper's mode (min/max) matches `higher_better`, so a rising-then-flat pearson stops correctly.
            # §trainfull-patience200 FLOOR: `stopper.update(vl)` is ALWAYS called (so the plateau counter ages during
            # the floor and a genuine plateau is recognised the instant we cross it), but the BREAK is WITHHELD until
            # step >= early_stop_min_steps, so no run can declare convergence on an early noise-plateau. The floor is
            # a MINIMUM only: it can only make a run train LONGER than patience alone would (>= the patience-45
            # trajectory), never shorter, so a converged result cannot get worse -- only be confirmed/extended.
            # early_stop_min_steps==0 (DEFAULT) => no floor, byte-identical to the pre-hardening early-stop path.
            _plateaued = stopper.update(vl) if stopper is not None else False
            # §trainfull periodic RESUMABLE checkpoint. No-op unless ckpt_dir set and ckpt_every>0. Written AFTER the
            # stopper ages (so the saved plateau counter matches THIS eval) at the ckpt cadence, at the ceiling, and
            # once at an early stop -- so a later --resume_from continues from the exact converged state.
            if _ckpt_path and ckpt_every > 0 and (step % ckpt_every == 0 or step == steps
                                                  or (_plateaued and step >= early_stop_min_steps)):
                _save_resume(step)
            if _plateaued and step >= early_stop_min_steps:
                early_stopped = True
                stop_step = step
                print(f"  [early-stop] val plateaued: no >{early_stop_min_delta:g} EMA improvement for "
                      f"{early_stop_patience} evals; stopping at step {step}/{steps} "
                      f"(peak was step {best['step']}, kept; floor min_steps={early_stop_min_steps})", flush=True)
                break

    if use_val:
        # §genfrontier POST-HOC OPTIMIZATION-GEOMETRY SELECTION (design/generalization_frontier.md). DEFAULT (swa
        # off, ema_select off) => `_gf_on` is False and this is the UNTOUCHED best-val load (byte-identical). When
        # a genfrontier arm is active, SWA/EMA are candidates that REPLACE the best-val single point ONLY when they
        # STRICTLY beat it on the SAME val criterion. Because SWA/EMA are observed-only during training, the best-val
        # single point IS the bit-for-bit dps model, so the returned model is NEVER worse than dps on val, and it
        # reduces to the exact dps model whenever the averaging does not win. Candidates scored RNG-neutrally.
        _gf_on = (swa_snaps is not None) or (ema_select and ema_sel_best is not None)
        if not _gf_on:
            G.load_state_dict(best["state"])        # the BEST iterate, not the final one
            _gf_by, _gf_val, _gf_tail_n = "best_val", best["loss"], 0
        else:
            def _gf_better(a, b):
                return (a > b) if higher_better else (a < b)        # energy MIN, pearson_delta MAX (strict)

            def _gf_score(state):
                """Load `state` into G and return its RNG-neutral val_score() (leaves G holding `state`)."""
                G.load_state_dict({k: v.to(device) for k, v in state.items()})
                return val_score()
            _gf_state, _gf_val, _gf_by, _gf_tail_n = best["state"], best["loss"], "best_val", 0
            if swa_snaps:                           # SWA: average the last swa_frac of the eval-step snapshots
                _gf_tail_n = max(1, int(math.ceil(swa_frac * len(swa_snaps))))
                _swa_state = swa_average_states(swa_snaps[-_gf_tail_n:], ref=best["state"])
                _swa_val = _gf_score(_swa_state)
                if _gf_better(_swa_val, _gf_val):
                    _gf_state, _gf_val, _gf_by = _swa_state, _swa_val, "swa"
            if ema_select and ema_sel_best is not None:     # EMA: the best-val EMA shadow iterate
                _ema_val = _gf_score(ema_sel_best["state"])
                if _gf_better(_ema_val, _gf_val):
                    _gf_state, _gf_val, _gf_by = ema_sel_best["state"], _ema_val, "ema"
            G.load_state_dict({k: v.to(device) for k, v in _gf_state.items()})   # the SELECTED iterate
        G._genfrontier_selected = _gf_by            # "best_val" (== dps) | "swa" | "ema": what was RETURNED
        G._genfrontier_val = _gf_val                # the returned model's val score (>= dps's, by construction)
        G._swa_frac = (swa_frac if swa_snaps is not None else None)
        G._swa_tail_n = _gf_tail_n                  # #snapshots averaged (0 unless SWA active)
        G._best_step = best["step"]                 # surfaced so the caller can report WHERE each arch peaked
        G._best_val = best["loss"]
        G._val_trace = trace                        # the exact criterion optimised (audited by the tests)
        G._val_metric = val_metric                  # which criterion (energy MIN vs pearson_delta MAX)
        G._early_stopped = early_stopped            # §6gc point 4: the CONVERGENCE RECEIPT (did we stop early?)
        G._stop_step = stop_step                    # ... and WHERE (best_step << stop_step << ceiling == genuine)
        G._test_trace = test_trace                  # §log_test_trace OBSERVED-ONLY test curve (None unless enabled)
        G._val_alt_trace = alt_trace                 # §dualval the OTHER metric's val curve (None unless log_dual_val)
        G._val_alt_metric = alt_metric
        # §ema OBSERVED-ONLY DIAGNOSTICS. The RETURNED model is STILL the best-val iterate above (EMA does NOT
        # substitute it) -- these attributes only surface the EMA curves so a reader can compare EMA-vs-best-val
        # against the oracle test_trace. All None unless ema_decay > 0. `_ema_best_step` is the training step whose
        # EMA-val is best (min energy / max pearson_delta); its test is ema_test_trace at the same index.
        G._ema_decay = (ema_decay if ema_state is not None else None)
        G._ema_val_trace = ema_val_trace
        G._ema_test_trace = ema_test_trace
        G._ema_final_val = (ema_val_trace[-1] if ema_val_trace else None)
        G._ema_final_test = (ema_test_trace[-1] if ema_test_trace else None)
        if ema_val_trace:
            _ebi = int(np.nanargmax(ema_val_trace)) if higher_better else int(np.nanargmin(ema_val_trace))
            G._ema_best_step = ema_steps[_ebi]
            G._ema_best_val = ema_val_trace[_ebi]
            G._ema_best_test = (ema_test_trace[_ebi] if ema_test_trace else None)
        else:
            G._ema_best_step = None
            G._ema_best_val = None
            G._ema_best_test = None
    return G


# =============================================================================================================
# EXPORT.  cell-eval's format -- ARC's evaluator scores every arm, on the same cells (6dn).
# =============================================================================================================
def write_celleval_adatas(outdir, pred_cells: dict, real_cells: dict, ctrl_cells, line: str, dim: int):
    """adata_pred.h5ad + adata_real.h5ad for `cell-eval run`, for ONE arm.

    Generalises the inline block in `m5_fair_distillation.main` (which can export only ONE arm per training
    run, forcing four identical retrains for four arms -- and any drift between those retrains is a confound
    between the arms). Here every arm is exported from ONE run, so the arms differ ONLY in supervision.

    cell-eval REQUIRES the control perturbation in BOTH adatas (it computes deltas against it). The SAME real
    held-out control cells go into both sides: the student does not predict controls, so using the real ones for
    both is the only honest choice and it makes the delta reference identical for pred and real.
    """
    import anndata as ad
    os.makedirs(outdir, exist_ok=True)
    perts = [p for p in sorted(pred_cells) if p in real_cells and len(pred_cells[p]) and len(real_cells[p])]
    if not perts:
        raise RuntimeError(f"nothing to export for {outdir!r}: no pert has BOTH predicted and real cells")
    gnames = [f"g{i}" for i in range(dim)]
    for src, tag in ((pred_cells, "pred"), (real_cells, "real")):
        # cell-eval HARD-REJECTS any value >= 15.0. Our student overshot on 3 of 25,996,000 values (0.000012%)
        # and cell-eval refused the whole run for it (6ee). Clip -- IDENTICALLY for every arm, and never silently:
        # labkit reports the clipped fraction and REFUSES if >1% is out of range (that would be a broken student,
        # and clipping would hide it behind a plausible score).
        # Clip ONLY the PREDICTIONS. You never clip ground truth -- the real cells are the measurement, and
        # bending them to fit the scorer would be exactly the kind of quiet data-massage this project has been
        # burned by. (Real cells max at 6.05, so this is a no-op for them anyway -- but the code must SAY so.)
        X = [(labkit.clip_to_celleval_range(src[p], f"{os.path.basename(outdir)}/{tag}") if tag == "pred"
              else np.asarray(src[p], dtype=np.float32)) for p in perts] \
            + [np.asarray(ctrl_cells, dtype=np.float32)]
        obs = [p for p in perts for _ in range(len(src[p]))] + [CONTROL] * len(ctrl_cells)
        A = ad.AnnData(X=np.vstack(X).astype(np.float32))
        A.var_names = gnames
        A.obs["drugname_drugconc"] = obs
        A.obs["cell_name"] = line
        A.write_h5ad(os.path.join(outdir, f"adata_{tag}.h5ad"))
    return perts


def assert_log1p(X, what: str, warn_above: float = 8.0) -> float:
    """STATE predicts in log1p; cell-eval refuses anything above 15.0. Every cloud that enters this pipeline --
    the teacher's INPUT controls, the teacher's OUTPUT cells, and the ground truth -- must live in that space
    (6dx: for weeks they did not, and every distilled student learned from the corruption).

    CAVEAT, and it matters: `state tx infer` CLIPS its gene-space output to [0, 14] internally
    (`_cli/_tx/_infer.py: clip_array`), so a max <= 15 on the TEACHER'S OUTPUT is nearly free -- the old,
    corrupt sim passed it at exactly 14.00. The load-bearing check is on the INPUT controls (max 4.82 vs Arc's
    4.81), plus the distribution warning below.
    """
    mx = float(np.asarray(X).max())
    if mx > LOG1P_MAX:
        raise SystemExit(f"FATAL (6dx): {what} is NOT log1p (max={mx:.2f} > cell-eval's bound of {LOG1P_MAX}). "
                         f"STATE predicts in log1p; anything else is out-of-distribution garbage.")
    if mx > warn_above:
        print(f"[WARN] {what}: max={mx:.2f} is well above Arc's ground truth (4.81). INVESTIGATE before "
              f"quoting any number from it.", flush=True)
    return mx


# =============================================================================================================
# RESIDUAL DISTILLATION (§6gs): distil the teacher's residual OVER the linear baseline, not the full signal.
# =============================================================================================================
def mean_perturbation_delta(real_train: dict, ctrl_pools: dict, pert_plate: dict, train_perts) -> np.ndarray:
    """`mbar` -- the LINEAR baseline's own predicted profile: the mean over TRAIN drugs of the plate-matched
    REAL perturbation delta `mean(real pert cells) - mean(that plate's control cells)`.

    This is EXACTLY the object the Ahlmann-Eltze/Huber/Anders linear model reduces to for a held-out drug in a
    single cell line -- `linear_fewshot.linear_holdout_delta`'s `center = rowMeans(Y)` (proven there, an executed
    no-op). Residual distillation (the `distilled_residual` arm) adds this analytic mean back AT EMISSION so the
    small student has to model ONLY the drug-specific RESIDUAL over it:

        * if the residual learns nothing, the arm reduces EXACTLY to the linear baseline (the 0.684 floor);
        * if `mbar == 0`, the arm reduces EXACTLY to plain `distilled` (the target is unshifted, no add-back).

    Computed from the SAME real train cells and plate-control pools the `realtrain` arm and the student's own
    conditioning use, so it is internally consistent with the run (NOT re-read from disk). It is the linear
    baseline's ESTIMATOR applied to this run's data; `tests/test_m7_residual.py::test_mbar_is_the_linear_baseline_
    mean` asserts it equals `linear_holdout_delta(Y)[0]` on the identical delta matrix (bit-for-bit, same object).

    real_train  : {pert: (n_cells, dim) real perturbed cells, gene-selected}
    ctrl_pools  : {plate_key: (n_ctrl, dim) control cells, gene-selected} -- the pools the student conditions on
    pert_plate  : {pert: plate_key}
    train_perts : the TRAIN perts (already proven leak-free by the caller's assert_no_test_leak)
    """
    if not train_perts:
        raise RuntimeError("mean_perturbation_delta needs >=1 train pert to form the linear-baseline mean.")
    cols = [np.asarray(real_train[p]).mean(axis=0) - np.asarray(ctrl_pools[pert_plate[p]]).mean(axis=0)
            for p in train_perts]
    Y = np.stack(cols, axis=1)                 # (dim, n_train) plate-matched REAL delta matrix (== linear's Y)
    return Y.mean(axis=1).astype(np.float32)   # rowMeans(Y) == perturb_mean == the linear baseline's profile


# =============================================================================================================
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", default=None, help="ARC's own C32 file (c26.h5ad), log1p. The ground truth.")
    ap.add_argument("--split_toml", required=True, help="ARC's generalization.toml (the fewshot release).")
    ap.add_argument("--teacher_sim", default=None, help="`state tx infer` output of the FEWSHOT checkpoint")
    ap.add_argument("--line", default="C32")
    ap.add_argument("--plate_filter", default="plate10",
                    help="the EVALUATION plate. c26 pools 14 plates and each drug sits on ONE of them, so "
                         "scoring across plates buys a +0.14 batch shortcut (6dt). REQUIRED by the hygiene "
                         "guard for any of OUR arms scored on c26.")
    ap.add_argument("--train_plates", default="all", choices=["all", "eval"],
                    help="where the REAL training cells come from. `all` = every train pert, each cloud paired "
                         "with ITS OWN plate's controls (the only setting where the teacher-free bar gets the "
                         "same 348-pert budget as the teacher). `eval` = the eval plate only -- strictly "
                         "plate-matched but only ~21 train perts, i.e. BIASED TOWARD THE TEACHER.")
    ap.add_argument("--fewshot_test_only", action="store_true",
                    help="REQUIRED for a fewshot teacher (6ea). Score ONLY the perts in Arc's TOML `test` list "
                         "(the 735 the teacher never trained on) and let no arm see the REAL cells of a "
                         "test/val pert. Without it a fewshot teacher would be scored on its own TRAIN perts.")
    ap.add_argument("--inductive", action="store_true",
                    help="distil ONLY on the teacher's predictions for the TRAIN perts; the student must "
                         "GENERALISE to the held-out ones. Default is TRANSDUCTIVE (the teacher also labels the "
                         "held-out perts -- no real label is used, and cheap labelling IS the value prop).")
    ap.add_argument("--dim", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=20000,
                    help="MAX gradient steps. With --val_frac 0 this is a FIXED budget (the final ckpt is kept, "
                         "unchanged behaviour). With --val_frac>0 it is a CEILING: the BEST-VALIDATION iterate "
                         "is returned, so a generous ceiling can no longer over- or under-train an arm.")
    ap.add_argument("--val_frac", type=float, default=0.0,
                    help="0 (DEFAULT) = fixed budget, BYTE-IDENTICAL to before -- existing results unaffected. "
                         ">0 = hold out this fraction of each TRAIN-pert cloud's cells, score the SAME energy "
                         "loss on it every --eval_every steps, and return the BEST-VAL checkpoint (§6fw/§6gc). "
                         "The slice is TRAIN-only (asserted); it never touches a held-out test/val pert.")
    ap.add_argument("--eval_every", type=int, default=1000,
                    help="steps between validation evaluations when --val_frac>0 (a measurement knob; the "
                         "returned model does not depend on it -- val evals are RNG-neutral).")
    ap.add_argument("--early_stop_patience", type=int, default=45,
                    help="§6gc point 5 PATIENCE-BASED EARLY STOPPING. DEFAULT 45 (§6gz-trainfull: the canonical "
                         "protocol.CELL_TRAIN_TO_FULL value, enforced by protocol.validate_cell for production; "
                         "was 0 = the unsafe never-early-stop default). 0 = DISABLED, byte-identical to the "
                         "fixed-ceiling code (no early break). >0 = with --val_frac>0, STOP training once the "
                         "EMA-smoothed val metric has not improved by >--early_stop_min_delta for this many "
                         "consecutive evals. The best-val checkpoint is UNCHANGED and still returned -- early stop "
                         "only decides WHEN to quit, so --steps becomes a generous CEILING every arch trains up to "
                         "its own convergence without wasting steps. Records early_stopped/stop_step in "
                         "summary.json.convergence so best_step << stop_step << ceiling (genuine) is auditable.")
    ap.add_argument("--early_stop_min_delta", type=float, default=1e-4,
                    help="§6gc: minimum improvement of the EMA-smoothed val metric (energy, lower is better) that "
                         "COUNTS as progress and resets the patience counter. Guards against noise-driven false "
                         "'improvements' that would hold patience open forever. Only used when patience>0.")
    ap.add_argument("--early_stop_ema", type=float, default=0.3,
                    help="§6gc: EMA smoothing factor in [0,1) for the noisy val metric before the improvement "
                         "check. 0 = no smoothing (raw); higher = smoother (more history). Robustness against a "
                         "single noisy dip/spike. Only used when patience>0.")
    ap.add_argument("--early_stop_min_steps", type=int, default=0,
                    help="§trainfull-patience200 THE EARLY-STOP FLOOR: an early stop MAY NOT fire before this many "
                         "optimiser steps. The plateau counter still ages during the floor, but the BREAK is "
                         "withheld until step >= this, so no run declares convergence on an early noise-plateau. "
                         "0 (DEFAULT) = no floor, byte-identical to the pre-hardening early-stop path. The canonical "
                         "production value is protocol.CELL_TRAIN_TO_FULL.early_stop_min_steps (120000), enforced by "
                         "validate_cell. STRICTLY CONSERVATIVE: it can only EXTEND a run past where patience alone "
                         "would stop (>= the patience-45 trajectory), never truncate it.")
    ap.add_argument("--resume_ckpt_every", type=int, default=0,
                    help="§trainfull RESUMABLE CHECKPOINTING cadence (optimiser steps). 0 (DEFAULT) = OFF, no "
                         "checkpoint written (byte-identical). When >0, each arm writes resume_<arm>.pt to --out "
                         "every this-many steps (and at the ceiling / an early stop) capturing model+optimizer+"
                         "scheduler+step+best-val tracker+early-stopper+RNG, so an undertrained run can be EXTENDED "
                         "later via --resume_from rather than re-run from scratch. Coarse cadences keep checkpoint "
                         "I/O low (relevant over sshfs, finding_sshfs_ckpt_wedge).")
    ap.add_argument("--resume_from", default=None,
                    help="§trainfull RESUME: a previous run's --out directory. For each arm, if resume_<arm>.pt "
                         "exists there, training CONTINUES from that checkpoint's step (opt+step+RNG+best-val "
                         "tracker restored) toward the current --steps ceiling, instead of starting fresh; a prior "
                         "early stop is re-opened so the extended ceiling can train past it. None (DEFAULT) = fresh "
                         "run. Bit-exact for arms without auxiliary stochastic legs (incl. the WKD-F / Fisher-SAM "
                         "train-to-full arms); approximate for mixup/random-SAM/rkd/dg arms (documented in the "
                         "trainer). Use with a NEW --out (or RUN_TAG) so the old run's artifacts are not clobbered.")
    ap.add_argument("--val_policy", default="strict", choices=["strict", "run_off", "per_arm"],
                    help="what to do if --val_frac cannot validate EVERY arm (some cloud < 2*MIN_VAL). strict "
                         "(default) = abort with guidance; run_off = fixed budget for ALL arms (uniform, fair); "
                         "per_arm = let validatable arms early-stop and mark the run CONFOUNDED on disk.")
    ap.add_argument("--val_target", default="own", choices=["own", "real"],
                    help="what the best-val slice is drawn from when --val_frac>0. own (DEFAULT) = a held-out slice "
                         "of each arm's OWN training cloud (teacher cells for distilled, real for realtrain) -- "
                         "BYTE-IDENTICAL to before. real (OPTION B, §6gd) = a held-out slice of the SHARED REAL "
                         "train cells for EVERY arm, so distilled is selected on real-cell fidelity (aligned with "
                         "the real-cell test metric) not on teacher-cloud fidelity -- fair across arms. Never "
                         "touches a test/val pert (asserted). Only meaningful with --val_frac>0.")
    ap.add_argument("--val_metric", default="pearson_delta", choices=["energy", "pearson_delta"],
                    help="WHICH criterion selects the best-val checkpoint (§val-test-mismatch fix). DEFAULT "
                         "pearson_delta (§6gz-trainfull: the REPORTED cell metric, enforced by "
                         "protocol.validate_cell for production; was energy, which selects on a metric the run "
                         "does not report). energy = MIN normalised val-energy vs the arm's own target (a declared "
                         "arm-neutral ABLATION selector -- pair with --allow-short). pearson_delta = MAX the "
                         "IN-PROCESS pearson_delta (Arc's TEST metric: cor(pred-"
                         "ctrl, real-ctrl) over genes, meaned over perts; computed WITHOUT the cell-eval binary), "
                         "so selection is on the SAME metric the run is finally scored by. Only meaningful with a "
                         "validation source (--val_frac>0 or --val_inductive_frac>0). NOTE the val-test "
                         "DISTRIBUTION mismatch (transductive-cell val vs inductive-drug test) is a separate axis "
                         "-- close it with --val_inductive_frac and/or --val_target real.")
    ap.add_argument("--val_inductive_frac", type=float, default=0.0,
                    help="0 (DEFAULT) = transductive-cell val (a within-cloud slice of TRAIN perts) -- unchanged. "
                         ">0 = hold out this fraction of the TRAINING DRUGS ENTIRELY from training (NO arm trains "
                         "on them) and validate on THEIR REAL cells -- an INDUCTIVE, real-cell val that matches "
                         "the held-out-drug TEST protocol. Leak-safe: the inductive-val drugs are disjoint from "
                         "BOTH the (reduced) training drugs AND the held-out TEST/VAL perts (asserted). Mutually "
                         "exclusive with --val_frac (two different validation sources). Reports train vs "
                         "inductive-val drug counts.")
    ap.add_argument("--val_on_state_val", action="store_true",
                    help="STATE'S OWN MODEL-SELECTION PROTOCOL (default off = byte-identical). Select the student "
                         "checkpoint on the REAL cells of Arc's 56-drug VAL list (split['VAL'] -- the DRUGS Arc "
                         "selects its own teacher on), not on a within-cloud cell holdout of TRAIN drugs. This is "
                         "INDUCTIVE (held-out drugs, matching the held-out-drug TEST distribution) at ZERO "
                         "training-data cost: those drugs are ALREADY excluded from every arm's training by "
                         "partition_perts, so NO train drug is carved out (every arm still trains on the FULL TRAIN "
                         "set -- unlike --val_inductive_frac). Fixes the val-test distribution mismatch of the "
                         "transductive --val_frac holdout. Mutually exclusive with --val_frac>0 and "
                         "--val_inductive_frac>0 (exactly one validation source). Pair with --val_metric "
                         "pearson_delta to select by Arc's TEST metric, as STATE does (higher-is-better, max-mode "
                         "early stopper). Leak-safe: the selection drugs are asserted to be split['VAL'] ONLY, "
                         "disjoint from TRAIN and from the 735 TEST perts. Records val_mode/n_state_val_perts.")
    ap.add_argument("--log_test_trace", action="store_true",
                    help="OBSERVED-ONLY DIAGNOSTIC (default off). At every eval step, ALSO compute the in-process "
                         "pearson_delta on the ACTUAL held-out EVAL perts (we have their real cells = the truth) "
                         "and record it as `test_trace` in summary.json.convergence[arm], alongside `val_trace`. "
                         "It NEVER influences checkpoint selection or early-stop (RNG-neutral, appended after the "
                         "decisions) -- it turns the val-test mismatch into a measured curve so a re-run shows "
                         "directly whether val tracks test. Energy distill_mode only.")
    ap.add_argument("--log_dual_val", action="store_true",
                    help="Also record the OTHER val metric's trace (energy<->pearson_delta) as val_alt_trace in "
                         "summary.json.convergence[arm], so energy-selection vs pearson-selection can be compared "
                         "post-hoc against the oracle test_trace. OBSERVED-ONLY: never drives selection.")
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--student_arch", default="state_xs")
    ap.add_argument("--kd_space", default="raw", choices=["raw", "delta", "zscore"],
                    help="USE raw (6dz). delta is a proven no-op; zscore is actively harmful.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3,
                    help="Adam LR. DEFAULT 1e-3 (byte-identical to the hardcoded value). Lower it for BIGGER "
                         "students (state_m/l) to test whether m<xs is untuned optimization vs a data-budget ceiling.")
    ap.add_argument("--ema_decay", type=float, default=0.0,
                    help="EMA decay for robust weight-averaging selection; 0=off (byte-identical). Try 0.999. "
                         "OBSERVED-ONLY by default (recorded in summary, does not change the returned best-val "
                         "model); pass --ema_select (§genfrontier) to PROMOTE it to a val-selected candidate.")
    # §6gk STATE-recipe optimizer (adopt STATE's regularized training for the BIGGER student). All 0 => byte-identical.
    ap.add_argument("--weight_decay", type=float, default=0.0,
                    help="AdamW weight decay; 0=off => plain Adam (byte-identical). STATE uses 0.01.")
    ap.add_argument("--max_grad_norm", type=float, default=0.0,
                    help="Gradient clip norm; 0=off (byte-identical). STATE uses 0.8.")
    ap.add_argument("--warmup_steps", type=int, default=0,
                    help="Linear-warmup steps then cosine decay to 0 over --steps; 0=off => constant lr (byte-identical).")
    ap.add_argument("--min_cells", type=int, default=100, help="a pert needs this many real cells to be used")
    ap.add_argument("--n_cells", type=int, default=300, help="real cells per TRAIN pert (the student's budget)")
    ap.add_argument("--n_eval_cells", type=int, default=500, help="real held-out cells per TEST pert (truth)")
    ap.add_argument("--n_ctrl", type=int, default=2000, help="control cells per plate")
    ap.add_argument("--max_test_perts", type=int, default=0, help="0 = all (debug only)")
    ap.add_argument("--max_train_perts", type=int, default=0, help="0 = all (debug only)")
    ap.add_argument("--null_teacher", default="none", choices=["none", "derange", "pool"],
                    help="MANDATORY control (6ce): re-point each pert at ANOTHER pert's teacher cells. A gain "
                         "that SURVIVES this is not drug knowledge -- it is a manifold/regularisation prior.")
    ap.add_argument("--distill_residual", action="store_true",
                    help="§6gs: add a `distilled_residual` arm that distils the teacher's RESIDUAL OVER THE LINEAR "
                         "BASELINE. Compute mbar = the linear baseline's mean train-delta (mean_perturbation_delta), "
                         "shift the teacher target clouds by -mbar (energy distance is translation-equivariant, so "
                         "matching SIM-mbar with G == matching SIM with mbar+G), and at EMISSION predict mbar + G "
                         "(clamped to expression >=0 by the exporter). If the residual learns nothing the arm "
                         "reduces EXACTLY to the linear baseline; combine with --null_teacher for the negative "
                         "control (a null-teacher residual arm must NOT beat linear, else the gain is the mbar "
                         "add-back, not residual knowledge).")
    ap.add_argument("--shape_gamma", type=float, default=0.0,
                    help="§6gt: >0 adds a `distilled_shape` arm = the energy-KD student PLUS a Sliced-Wasserstein "
                         "SHAPE term (weight gamma) between the student's and teacher's CENTERED cell clouds "
                         "(each minus its per-cloud mean), so the term is PURE distributional shape, DECOUPLED "
                         "from the mean/scale the energy term and the linear/perturb_mean baseline already own "
                         "(VISReg-inspired). 0 (DEFAULT) = no shape arm, byte-identical. Combine with "
                         "--null_teacher for the negative control (a null-teacher shape arm must NOT beat linear).")
    ap.add_argument("--shape_n_proj", type=int, default=50,
                    help="§6gt: number of random 1-D projections (Monte-Carlo slices) per step for the "
                         "Sliced-Wasserstein shape term. Fresh directions each step from the seeded RNG.")
    ap.add_argument("--shape_var_gamma", type=float, default=0.0,
                    help="§6gt-v FULL VISReg: >0 adds a `distilled_shapevar` arm = energy-KD + shape_gamma*SW(centered) "
                         "+ shape_var_gamma*variance_match (match the student cloud's PER-GENE STD to the teacher's, "
                         "mean-decoupled -- the VARIANCE leg VISReg pairs with the SW SKETCH). 0 (DEFAULT) = no arm, "
                         "byte-identical. If --shape_gamma is also >0 the arm is the FULL VISReg (energy+shape+var) and "
                         "runs ALONGSIDE distilled_shape (SW-only), giving the shape-vs-shape+var ablation in one run; "
                         "with --shape_gamma 0 it is the VARIANCE-ONLY ablation. Combine with --null_teacher for the "
                         "negative control (a null-teacher shapevar arm must NOT beat linear).")
    ap.add_argument("--shape_in_whitened", action="store_true",
                    help="§6gt-w SHAPE-IN-WHITENED-SPACE: adds a `distilled_shapewhiten` arm whose Sliced-Wasserstein "
                         "SKETCH is taken in the WHITENED/Mahalanobis coordinates (§6gw fit_whitener) instead of raw "
                         "gene space, so the shape term rewards the drug-SPECIFIC sub-directions (down-weight the shared "
                         "stress direction) -- combining the two working ideas (shape §6gt + whiten §6gw). Requires "
                         "--shape_gamma>0 and --shape_whiten_rank>0. The base energy KD stays RAW (only the sketch is "
                         "whitened). Runs alongside distilled_shape (raw SW), giving the raw-vs-whitened-sketch ablation "
                         "in one run; --whiten_alpha 0 collapses it to distilled_shape bit-for-bit (non-decorativeness). "
                         "Combine with --null_teacher for the negative control.")
    ap.add_argument("--wkdf_gamma", type=float, default=0.0,
                    help="§wkdf WKD-F BASELINE (Lv et al., NeurIPS 2024; official code github.com/JiamingLv/WKD, "
                         "ported verbatim in set_distill/wkd_baseline.py): >0 adds a `distilled_wkdf` arm whose loss "
                         "REPLACES the energy KD with WKD-F's feature objective "
                         "`--wkdf_ratio * MSE(per-gene mean) + MSE(per-gene std)` -- the closed-form squared "
                         "2-Wasserstein between two DIAGONAL Gaussians. This is the strongest published single-teacher "
                         "distributional-KD baseline and it already contains our variance leg exactly "
                         "(cov_loss == d * energy.variance_match_sq; design/prior_art_grounding.md §1b), so "
                         "distilled_wkdf vs distilled_shapevar is precisely the test of whether VISReg's EXTRA legs "
                         "(energy = full MMD, centred-SW = full marginal shape) carry knowledge the first two moments "
                         "do not. 0 (DEFAULT) = the arm never appears and every other arm is byte-identical. Since "
                         "WKD-F is the arm's WHOLE loss, gamma is a bare rescale that Adam is invariant to (no hidden "
                         "tuning knob); combine with --null_teacher for the negative control.")
    ap.add_argument("--reward_gamma", type=float, default=0.0,
                    help="§6gz-branchA THE REAL-CELL REWARD ARM (design/beyond_teacher.md Branch A): >0 adds a "
                         "`distilled_reward` arm whose loss is the WKD-F-to-teacher base (identical to distilled_wkdf, "
                         "so REQUIRES --wkdf_gamma > 0) PLUS `--reward_gamma * (1 - corr_genes(student mean-delta, "
                         "REAL-TRAIN mean-delta))`, the differentiable metric-shaped surrogate for cell-eval's "
                         "pearson_delta with the REAL cells of the SAME perturbation as target. THE FIREWALL: the real "
                         "delta is computed on the 348 TRAIN perts ONLY (assert_reward_targets_train_only + "
                         "assert_reward_delta_disjoint_eval prove it is disjoint from the 70 eval/plate10 TEST perts), "
                         "so the reward never reads a held-out pert's cells -- it can beat the teacher on eval only via "
                         "a train-systematic correction (§6gz-teacher-lever predicts teacher-bounded: 92%% of the "
                         "teacher's per-pert error is idiosyncratic). gamma is the GRADIENT-SHARE-calibrated weight "
                         "(experiments/branchA_screen.py measures gamma = 0.0219 * ||grad wkdf||/||grad reward||). "
                         "0 (DEFAULT) = the arm never appears and every other arm is byte-identical. Combine with "
                         "--null_teacher for the scrambled-real-cell control (must NOT beat linear 0.684).")
    ap.add_argument("--reward_scramble", action="store_true",
                    help="§6gz-branchA NULL-REWARD CONTROL: permute which TRAIN pert's real delta supervises each "
                         "TRAIN drug index (marginal deltas identical, drug<->delta pairing broken). The KEY control: "
                         "a distilled_reward gain that SURVIVES this is shared structure / a regulariser, not per-pert "
                         "real-cell knowledge. Still TRAIN-perts-only (firewall untouched). Only read with "
                         "--reward_gamma > 0. Off by default.")
    ap.add_argument("--feat_gamma", type=float, default=0.0,
                    help="§6gz-featalign THE FEATURE-LAYER-ALIGNMENT (FitNets) ARM (design/feature_align_and_ensemble.md "
                         "§AXIS-1): >0 adds a `distilled_featalign` arm whose loss is the WKD-F-to-teacher base "
                         "(identical to distilled_wkdf, so REQUIRES --wkdf_gamma > 0) PLUS `--feat_gamma * "
                         "MSE(project(student backbone feature), teacher backbone feature)`, the classic FitNets hint. "
                         "The teacher feature is the RELEASED fewshot STATE model's `_token_features` (res_pred, the "
                         "backbone last_hidden_state BEFORE its single linear decoder), read LIVE for the SAME control "
                         "batch + drug fed to the student, so the two are the SAME representation at the SAME layer; a "
                         "trained Linear(student_hidden->768) projector bridges the width. THE FIREWALL: the feature is "
                         "read for the 348 TRAIN perts ONLY (assert_featalign_targets_train_only + "
                         "assert_featalign_index_disjoint_eval prove the pert-index is disjoint from the 70 eval/plate10 "
                         "TEST perts), so it never reads a held-out pert's cells. gamma is GRADIENT-SHARE-calibrated "
                         "(experiments/_featalign_screen.py). 0 (DEFAULT) = the arm never appears, the teacher is never "
                         "loaded, and every other arm is byte-identical. Prior (§6gz-featalign-VERDICT): the decoder is "
                         "an INJECTIVE linear map, so the feature is a linear re-expression of the output WKD-F already "
                         "matches for a MEAN metric => expected to TIE distilled_wkdf, not beat it.")
    ap.add_argument("--featalign_scramble", action="store_true",
                    help="§6gz-featalign NULL-FEATURE CONTROL: permute which TRAIN pert's teacher feature supervises "
                         "each TRAIN drug index (the marginal set of teacher features is identical, the drug<->feature "
                         "pairing is broken). The KEY control: a distilled_featalign gain that SURVIVES this is shared "
                         "structure / a regulariser, NOT per-pert teacher-feature knowledge. Still TRAIN-perts-only "
                         "(firewall untouched). Only read with --feat_gamma > 0. Off by default.")
    ap.add_argument("--wkdf_ratio", type=float, default=2.0,
                    help="§wkdf their `cfg.WKD.MEAN_COV_RATIO`: weight of the MEAN leg relative to the STD leg. 2.0 "
                         "(DEFAULT) = their repo default and their ImageNet wkd_f yaml; 4.0 = their CIFAR-100 wkd_f "
                         "yaml. Only read when --wkdf_gamma > 0.")
    ap.add_argument("--wkdf_eps", type=float, default=1e-5,
                    help="§wkdf their `cfg.WKD.EPS` (1e-5), the stabiliser under sqrt(var+eps). Only read when "
                         "--wkdf_gamma > 0.")
    ap.add_argument("--huber_gamma", type=float, default=0.0,
                    help="§6gz-wkdf-battery THE ROBUST-HUBER WKD-F ARM (design/huber_wkdf.md). >0 adds the "
                         "`distilled_huberwkdf` (teacher-only, bar distilled_wkdf 0.802) AND "
                         "`distilled_plus_huberwkdf` (teacher+REAL train, THE headline bar distilled_plus_wkdf "
                         "0.884) arms: the SAME WKD-F base as distilled_wkdf/plus but with the MSE mean leg "
                         "REPLACED by a robust Huber (down-weights outlier genes' gradient -> more uniform "
                         "per-gene gradient, what the pearson_delta metric rewards). It is an ON/OFF SWITCH -- the "
                         "leg weight is the SAME wkdf_gamma as distilled_wkdf; the ONLY difference is MSE->Huber. "
                         "0.0 (DEFAULT) = byte-identical (the arm never appears, the huber loss is never called). "
                         "REQUIRES --wkdf_gamma > 0 (huber replaces the WKD-F mean leg, so it needs the WKD-F base). "
                         "The single null-passing loss-side candidate from the 10-arm CPU screen "
                         "(EXPERIMENTS.md §6gz-wkdf-battery).")
    ap.add_argument("--huber_delta", type=float, default=0.90,
                    help="§6gz-wkdf-battery THE delta-CALIBRATION KNOB (make-or-break). The Huber transition point "
                         "delta_h is set PER BATCH as this QUANTILE of |mu_s-mu_t| (the screen's `huber_q`): 0.90 "
                         "(DEFAULT) => only the top-10%% loudest-residual genes enter the LINEAR robust regime; the "
                         "other 90%% stay quadratic (WKD-F-like). A ROBUST SCALE of the per-gene mean error, "
                         "computed leak-free (residual to the TRAINING target only) and deterministically "
                         "(on the detached residual). >=1.0 => delta_h=max|r| => all-quadratic => the huber leg "
                         "equals the WKD-F MSE mean leg. Only read when --huber_gamma > 0.")
    # §corr-teacher THE CORRELATION-CONSISTENT (OPTIMAL LOW-RANK DENOISED) TEACHER (design/correlation_consistent
    # _teacher.md; pre-GPU self-consistency gate PASSED, EXPERIMENTS.md §corr-teacher-GATE). >0 (or mode=gd) adds
    # the `distilled_wkdf_denoise` (teacher-only, bar distilled_wkdf) AND `distilled_plus_wkdf_denoise`
    # (teacher+REAL train, THE headline bar distilled_plus_wkdf 0.884) arms: the SAME WKD-F base, but the MEAN
    # leg is distilled to the OPTIMALLY DENOISED teacher delta D_hat (low-rank shrinkage of the P x G TRAIN-pert
    # teacher delta matrix; the std leg is UNCHANGED). Paired to distilled_wkdf/distilled_plus_wkdf in the SAME
    # run so the +delta is a direct paired comparison (identical everything except the mean target = raw vs
    # denoised). FIREWALL: the SVD is fit on the TRAIN perts ONLY and the shift is applied to TRAIN-pert
    # TEACHER clouds only -- eval/val perts NEVER enter the SVD and the denoiser is NOT applied at inference.
    ap.add_argument("--teacher_denoise_rank", type=int, default=0,
                    help="§corr-teacher truncated-SVD rank R for optimal low-rank denoising of the teacher delta "
                         "matrix (mode=truncate). 0 (DEFAULT) = OFF => the denoise arms never appear and every "
                         "other arm is BYTE-IDENTICAL. R>=min(P,G) = the identity (full-rank) => the denoise arm "
                         "is BYTE-IDENTICAL to distilled_plus_wkdf (no shift). Only read when it is >0 (truncate) "
                         "or --teacher_denoise_mode=gd. See §corr-teacher-GATE: interior peak ~rank 24.")
    ap.add_argument("--teacher_denoise_mode", default="truncate", choices=["truncate", "gd"],
                    help="§corr-teacher the shrinker. `truncate` (DEFAULT) = hard rank-R truncated SVD (needs "
                         "--teacher_denoise_rank>0 to activate). `gd` = the parameter-free Frobenius-optimal "
                         "Gavish-Donoho (2017) singular-value shrinker (auto-selects the noise level and rank; "
                         "activates the arms regardless of --teacher_denoise_rank). Both REUSE the audited "
                         "experiments/_shrinkage_gate.py _truncate/_gavish_donoho verbatim.")
    # §fusion THE BIAS-AWARE TEACHER+REAL TARGET FUSION (design/bias_aware_fusion.md; pre-GPU §fusion-GATE PASSED
    # for ba_dn). != off adds the `distilled_plus_wkdf_fused` arm: the distilled_plus_wkdf WKD-F base (teacher+real
    # clouds, same std leg), but BOTH TRAIN-pert clouds' MEAN legs are redirected from the raw cell-count pool to a
    # bias-variance-aware fused mu_hat = mu_teacher + w*(mu_real - mu_teacher). It rebalances the pool toward the
    # UNBIASED real signal the count-weighting drowns (n_r << n_t). FIREWALL: mu_hat is built from TRAIN-pert real
    # cells only and the shift is applied to TRAIN-pert clouds only (never at inference). REQUIRES --wkdf_gamma > 0.
    ap.add_argument("--fusion_mode", default="off", choices=list(_FU.FUSION_MODES),
                    help="§fusion the fusion weight w on the real correction. `off` (DEFAULT) => the fused arm never "
                         "appears and every other arm is BYTE-IDENTICAL. `iv` = inverse-variance (precision) weight "
                         "(Gauss-Markov; == the count weight when per-cell variances are equal). `ba` = James-Stein "
                         "bias-aware (inflate w toward 1 where the teacher/real disagreement exceeds the combined "
                         "noise s.d. -- teacher-bias detected). `ba_dn` = `ba` with mu_real LOW-RANK DENOISED first "
                         "(Gavish-Donoho on the P x G real delta matrix) -- THE ONLY mode that beat the count pool in "
                         "the §fusion-GATE (iv/ba failed). Requires --wkdf_gamma>0 (the WKD-F base).")
    ap.add_argument("--fusion_scramble", action="store_true",
                    help="§fusion NULL CONTROL: permute which TRAIN pert's REAL cells BUILD each pert's fused mu_hat "
                         "(the teacher cells stay with the pert; the marginal set of real cells is identical, only "
                         "the drug<->real pairing is broken). The KEY control (the pre-GPU gate's decisive null): a "
                         "distilled_plus_wkdf_fused gain that SURVIVES this is generic smoothing, NOT per-pert real-cell "
                         "knowledge. Still TRAIN-perts-only (firewall untouched). Only read with --fusion_mode != off. "
                         "Off by default.")
    # §laplacian THE GENE-MANIFOLD GRAPH-LAPLACIAN REGULARIZER (design/gene_manifold_laplacian.md; pre-GPU
    # §laplacian-GATE PASSED). > 0 adds the `distilled_plus_wkdf_lap` arm: the distilled_plus_wkdf WKD-F base
    # (teacher+REAL train clouds -- byte-identical to dps) PLUS a Dirichlet-energy regularizer
    # `--laplacian_gamma * delta^T L delta` on the student's per-pert mean-delta, where L is the gene co-expression
    # graph Laplacian built from CONTROL+TRAIN cells ONLY (firewall). REQUIRES --wkdf_gamma > 0. It is a FUNCTION-
    # SPACE smoothness prior on the student's OUTPUT (a DIFFERENT mechanism from target-cleaning, which the small
    # student self-absorbs, §corr-teacher-GPU-RESULT). --laplacian_gamma is the GRADIENT-SHARE-calibrated weight
    # (0.0219 * ||grad wkdf||/||grad lap||; measured by experiments/_laplacian_screen.py -- do NOT guess/sweep it,
    # the value-vs-gradient trap cost a -0.19 collapse, §6gz-combined-diagnosis). 0 (DEFAULT) = byte-identical (the
    # arm never appears, L is never built).
    ap.add_argument("--laplacian_gamma", type=float, default=0.0,
                    help="§laplacian THE GENE-MANIFOLD GRAPH-LAPLACIAN ARM: >0 adds `distilled_plus_wkdf_lap` = the "
                         "distilled_plus_wkdf WKD-F base PLUS `laplacian_gamma * delta^T L delta` (graph Dirichlet "
                         "energy of the student's per-pert mean-delta), L = gene co-expression Laplacian from "
                         "CONTROL+TRAIN cells only (firewall). Requires --wkdf_gamma>0. Gradient-share-calibrated "
                         "(_laplacian_screen.py), NOT swept. 0 (DEFAULT) = byte-identical (arm never appears).")
    ap.add_argument("--laplacian_k", type=int, default=15,
                    help="§laplacian gene k-NN graph degree for L (each gene wired to its k most-correlated others). "
                         "Only read with --laplacian_gamma>0. Matches the §laplacian-GATE default (k=15).")
    ap.add_argument("--laplacian_normalized", type=int, default=1, choices=[0, 1],
                    help="§laplacian 1 (DEFAULT) = normalized L_sym (eigenvalues in [0,2], degree-robust -- the "
                         "gate's choice); 0 = combinatorial L=D-W. Only read with --laplacian_gamma>0.")
    ap.add_argument("--laplacian_scramble", action="store_true",
                    help="§laplacian NULL CONTROL: relabel L's gene nodes by a fixed random permutation (SAME graph "
                         "STRUCTURE, mis-aligned to genes). A `distilled_plus_wkdf_lap` gain that SURVIVES this is "
                         "generic low-pass smoothing, NOT the co-expression structure (the gate's decisive Test-2 "
                         "null). Still built from TRAIN+control cells only (firewall untouched). Only read with "
                         "--laplacian_gamma>0. Off by default.")
    # §genfrontier THE GENERALIZATION-FRONTIER FAMILY (design/generalization_frontier.md). FOUR default-inert arms
    # that keep the STATE teacher, state_xs student, WKD-F loss (distilled_plus_wkdf base), split and pearson_delta
    # eval ALL IDENTICAL to dps and change ONLY the OPTIMIZATION GEOMETRY -> flatter, more transferable minima. Each
    # is PAIRED to distilled_plus_wkdf in ONE run. REQUIRE --wkdf_gamma>0 (the WKD-F base). All off => byte-identical
    # (the arms never appear, the trainer's optimiser is the untouched Adam trajectory). See arm_genfrontier_dispatch.
    ap.add_argument("--swa_frac", type=float, default=0.0,
                    help="§genfrontier SWA (Izmailov 2018): >0 adds `distilled_plus_wkdf_swa` = the dps WKD-F base "
                         "whose RETURNED weights are the AVERAGE of the last swa_frac fraction of the eval-step "
                         "iterates, kept iff it beats the best-val single point on pearson_delta (so NEVER worse "
                         "than dps by construction). Requires --wkdf_gamma>0. 0 (DEFAULT) = byte-identical.")
    ap.add_argument("--ema_select", action="store_true",
                    help="§genfrontier EMA / Mean-Teacher (Tarvainen 2017): adds `distilled_plus_wkdf_ema` = the dps "
                         "WKD-F base that RETURNS the val-best EMA-of-weights shadow (decay --ema_decay) iff it beats "
                         "the best-val single point (NEVER worse than dps). Requires --wkdf_gamma>0 AND --ema_decay>0. "
                         "Off (DEFAULT) leaves --ema_decay purely OBSERVED-ONLY (byte-identical), as before.")
    ap.add_argument("--sam_rho", type=float, default=0.0,
                    help="§genfrontier SAM (Foret ICLR'21) / Fisher-SAM (Kim 2022): >0 adds the sharpness-aware arm "
                         "`distilled_plus_wkdf_sam` (or `distilled_plus_wkdf_fishersam` with --sam_fisher) = the dps "
                         "WKD-F base optimised with an ascent step of radius rho then the gradient THERE (flat minima). "
                         "rho is CALIBRATED on val (not guessed). Requires --wkdf_gamma>0 and the PURE WKD-F base "
                         "(no other leg). 0 (DEFAULT) = byte-identical (the untouched Adam step).")
    ap.add_argument("--sam_fisher", action="store_true",
                    help="§genfrontier make the SAM arm FISHER-SAM (the Riemannian one): precondition the ascent "
                         "perturbation by the DIAGONAL empirical Fisher (scale-free, no matrix inverse) -- steepest "
                         "ascent in the information geometry. Names the arm `distilled_plus_wkdf_fishersam`. Only read "
                         "with --sam_rho>0.")
    ap.add_argument("--sam_random", action="store_true",
                    help="§genfrontier THE DECISIVE NULL CONTROL: replace the SAM ascent direction with a RANDOM "
                         "direction of the same radius rho. A SAM/Fisher-SAM gain that SURVIVES this is noise-"
                         "injection, NOT sharpness -- the gain MUST vanish here. Only read with --sam_rho>0.")
    # §mixup PERTURBATION-MIXUP VICINAL DISTILLATION (design/pert_mixup_wkdf.md). Keep the STATE teacher, state_xs
    # student, WKD-F loss (distilled_plus_wkdf base), split and pearson_delta eval IDENTICAL to dps; add VICINAL
    # steps that regularize the drug->delta map toward perturbation-SMOOTHNESS (the proven frontier). REQUIRE
    # --wkdf_gamma>0 (the WKD-F base). All off (DEFAULT) => byte-identical (the arm never appears). See mixup_active.
    ap.add_argument("--mixup_frac", type=float, default=0.0,
                    help="§mixup >0 adds `distilled_plus_wkdf_mixup` = the dps WKD-F base where this FRACTION of "
                         "steps are VICINAL: the student is fed a MIXED drug-conditioning d_mix=lam*e_p+(1-lam)*e_q "
                         "of two TRAIN perts (lam~Beta(--mixup_beta)) and its mixed-condition mean is matched to the "
                         "interpolated teacher target lam*mu_p+(1-lam)*mu_q under the SAME WKD-F MEAN leg (std leg "
                         "unchanged) -- a vicinal-risk smoothness prior (mixup Zhang ICLR'18; manifold-mixup Verma "
                         "ICML'19). Reuses the dps teacher clouds for the targets (NO new teacher forward). Requires "
                         "--wkdf_gamma>0. frac/beta CALIBRATED on val (screen), not guessed. 0 (DEFAULT) = byte-identical.")
    ap.add_argument("--mixup_beta", type=float, default=1.0,
                    help="§mixup the Beta(a,a) concentration `a` for the mixup coefficient lam (a=1 => Uniform[0,1]; "
                         "a<1 => mass near the endpoints/near-plain-perts; a>1 => mass near lam=0.5). Only read with "
                         "--mixup_frac>0.")
    ap.add_argument("--mixup_scramble", action="store_true",
                    help="§mixup THE DECISIVE SHUFFLED-TARGET NULL: keep the mixed conditioning (p,q) but pair it "
                         "with a RANDOM other train pert r!=q's mean in the target (lam*mu_p+(1-lam)*mu_r). A mixup "
                         "gain that SURVIVES this mismatched target is generic noise-injection, NOT drug->delta "
                         "smoothness -- it MUST vanish here. Only read with --mixup_frac>0.")
    # §genfamily THE BOLDER GENERALIZATION-METHOD FAMILY v2 (design/generalization_family_v2.md). SEVEN more
    # default-inert arms on the dps WKD-F base -- SAME teacher/student/loss/split/pearson_delta, only an added
    # optimizer (ASAM/GSAM/stack) or regularizer (R-Drop/VICReg/RKD/CRD). REQUIRE --wkdf_gamma>0. All off (DEFAULT)
    # => byte-identical (the arms never appear). Each knob is CALIBRATED on val (not guessed). See arm_genfamily_dispatch.
    ap.add_argument("--asam_rho", type=float, default=0.0,
                    help="§genfamily ASAM (Kwon ICML'21): >0 adds `distilled_plus_wkdf_asam` = the dps WKD-F base "
                         "with an ADAPTIVE, scale-invariant sharpness ascent (eps=rho*|w|^2 g/||T_w g||, T_w=diag|w|) "
                         "-- often stronger than vanilla SAM. Its own radius (ASAM rho is typically larger than SAM's). "
                         "Requires --wkdf_gamma>0. 0 (DEFAULT) = byte-identical.")
    ap.add_argument("--gsam_alpha", type=float, default=0.0,
                    help="§genfamily GSAM (Zhuang ICLR'22): >0 adds `distilled_plus_wkdf_gsam` = the dps WKD-F base "
                         "with SURROGATE-GAP minimisation (descend the perturbed loss while shrinking the sharpness "
                         "gap along the clean-gradient direction orthogonal to the perturbed one). REQUIRES --sam_rho>0 "
                         "(the Euclidean ascent). 0 (DEFAULT) = byte-identical.")
    ap.add_argument("--fishersam_swa", action="store_true",
                    help="§genfamily THE STACK: >0 (with --sam_rho>0 --sam_fisher --swa_frac>0) adds "
                         "`distilled_plus_wkdf_fishersam_swa` = Fisher-SAM ascent (flat minima) STACKED with SWA "
                         "tail weight-averaging (compounded flatness). Reuses both existing seams. Off (DEFAULT) = "
                         "byte-identical (the stack arm never appears).")
    ap.add_argument("--rdrop_lambda", type=float, default=0.0,
                    help="§genfamily R-Drop (Liang NeurIPS'21): >0 adds `distilled_plus_wkdf_rdrop` = the dps WKD-F "
                         "base PLUS lambda*MSE between the mean-deltas of TWO stochastic forward passes (the student "
                         "is built with attention dropout --rdrop_dropout so the two views differ) -- a stochastic-"
                         "consistency regularizer. Requires --wkdf_gamma>0. 0 (DEFAULT) = byte-identical (no 2nd forward).")
    ap.add_argument("--rdrop_dropout", type=float, default=0.1,
                    help="§genfamily the attention/hidden dropout rate the R-Drop arm builds its student with (the "
                         "per-forward stochasticity source; STATE's default forward is deterministic). Only read "
                         "with --rdrop_lambda>0; the student is built dropout-free for every other arm.")
    ap.add_argument("--vicreg_gamma", type=float, default=0.0,
                    help="§genfamily VICReg (Bardes ICLR'22): >0 adds `distilled_plus_wkdf_vicreg` = the dps WKD-F "
                         "base PLUS gamma*(variance+covariance) regularizer on the student's HIDDEN rep (keep the "
                         "backbone features non-collapsed and decorrelated -> better transfer to unseen perts). "
                         "Requires --wkdf_gamma>0. 0 (DEFAULT) = byte-identical.")
    ap.add_argument("--rkd_gamma", type=float, default=0.0,
                    help="§genfamily RELATIONAL-KD (Park CVPR'19; Xu 2025 LDRLD): >0 adds `distilled_plus_wkdf_rkd` = "
                         "the dps WKD-F base PLUS gamma*MSE between the student's and teacher's NORMALISED pairwise "
                         "gene-DISTANCE structure of the mean-delta (a sampled gene subset) -- a higher-order relation "
                         "the per-gene moment matcher misses. Requires --wkdf_gamma>0. 0 (DEFAULT) = byte-identical.")
    ap.add_argument("--rkd_n_genes", type=int, default=64,
                    help="§genfamily RKD gene-subsample size S (the S x S pairwise-distance matrix matched per step).")
    ap.add_argument("--crd_gamma", type=float, default=0.0,
                    help="§genfamily CONTRASTIVE-KD (Tian ICLR'20 CRD; BicKD 2026): >0 adds `distilled_plus_wkdf_crd` "
                         "= the dps WKD-F base PLUS gamma*InfoNCE pulling the student's per-pert delta toward its OWN "
                         "teacher delta and pushing from OTHER TRAIN perts' teacher deltas (contrast set = TRAIN perts "
                         "ONLY, firewall-verified). Requires --wkdf_gamma>0. 0 (DEFAULT) = byte-identical.")
    ap.add_argument("--crd_tau", type=float, default=0.1,
                    help="§genfamily CRD InfoNCE temperature (the cosine-similarity logits are divided by it).")
    ap.add_argument("--logit_std", action="store_true",
                    help="§genfamily LOGIT-STANDARDIZATION (Sun CVPR'24): adds `distilled_plus_wkdf_std` = the dps "
                         "WKD-F base with the MEAN leg replaced by the per-pert Z-SCORED mean-delta match (metric-"
                         "shaped/correlation loss); std leg unchanged. Properly closes the standardization idea at "
                         "the trained-to-full bar (the prior refutation was a CPU screen only). Requires --wkdf_gamma>0. "
                         "Off (DEFAULT) = byte-identical.")
    ap.add_argument("--std_tau", type=float, default=1.0,
                    help="§genfamily logit-standardization temperature (scales the per-pert std in the z-score; "
                         "tau=1 = the plain per-pert z-score, the CVPR'24 recipe). CALIBRATED on val.")
    # §beyondw BEYOND-WASSERSTEIN cloud-distance arms (design/beat_wkdf_loss.md; report §12). Each adds `distilled_
    # plus_wkdf_<X>` = the dps WKD-F base PLUS an entropic-OT (Sinkhorn) or characteristic-kernel MMD leg on the
    # ACTUAL clouds. REQUIRE --wkdf_gamma>0. Off (DEFAULT) => byte-identical (the arms never appear). Knobs on val.
    ap.add_argument("--sinkhorn_gamma", type=float, default=0.0,
                    help="§beyondw SINKHORN DIVERGENCE (Feydy AISTATS'19, via OFFICIAL geomloss): >0 adds "
                         "`distilled_plus_wkdf_sinkhorn` = the dps WKD-F base PLUS gamma*S_blur(student cloud, "
                         "teacher cloud) -- entropic OT on the ACTUAL clouds (not WKD-F's diagonal-Gaussian "
                         "truncation). Requires --wkdf_gamma>0. 0 (DEFAULT) = byte-identical.")
    ap.add_argument("--sinkhorn_blur", type=float, default=0.05,
                    help="§beyondw Sinkhorn entropic blur (regularisation length scale; eps=blur^2). THE make-or-"
                         "break knob, CALIBRATED on val over a grid, not guessed. Small -> approaches W2; large -> MMD.")
    ap.add_argument("--mmd_gamma", type=float, default=0.0,
                    help="§beyondw MMD (Gretton JMLR'12): >0 adds `distilled_plus_wkdf_mmd` = the dps WKD-F base PLUS "
                         "gamma*unbiased-MMD^2 with a multi-scale characteristic RBF kernel between the ACTUAL "
                         "student/teacher clouds (a full-moment discrepancy). Requires --wkdf_gamma>0. 0 (DEFAULT) = "
                         "byte-identical.")
    ap.add_argument("--leg_autobalance", action="store_true",
                    help="§xcell-ccc SELF-NORMALISING leg balance (PertAdapt, Bai et al., bioRxiv "
                         "10.1101/2025.11.21.689655): rescale each added leg by base/leg (detached) so --ccc_gamma "
                         "/ --dnorm_gamma express the leg's TARGET SHARE of the WKD-F base magnitude instead of an "
                         "absolute weight (1.0 = leg equals base, 0.1 = 10%%). Fixes the fact that WKD-F's legs are "
                         "gene SUMS whose magnitude falls ~2 orders of magnitude from init to convergence, so no "
                         "fixed absolute gamma holds a constant share. Off (DEFAULT) = byte-identical.")
    ap.add_argument("--ensemble_barycenter", action="store_true",
                    help="§bary with --ensemble_from, emit the ACTUAL Agueh-Carlier W2 barycenter of the members "
                         "(mean of means, mean of stds) instead of their mixture. Pooling gives a mixture whose "
                         "variance also carries the BETWEEN-member disagreement; the barycenter does not. Because "
                         "pearson_delta is a first-moment statistic and the two share a first moment, this must "
                         "score IDENTICALLY -- which is an exact test of the theorem -- while second-moment "
                         "metrics can differ. Off (DEFAULT) = mixture, byte-identical.")
    ap.add_argument("--ensemble_snapshots", action="store_true",
                    help="§snap with --ensemble_from, pool BOTH states each checkpoint already holds: `best` (the "
                         "val-selected iterate) and `model` (the live iterate at write time) -- two points on the "
                         "same trajectory, ~100-200k steps apart. Doubles the ensemble size at ZERO training "
                         "cost; measured +0.0090 for a 2-snapshot pool, with the average beating BOTH members. "
                         "Off (DEFAULT) = best-val only, byte-identical.")
    ap.add_argument("--calib_frac", type=float, default=0.0,
                    help="§calib withhold this fraction of TRAIN perts from the REAL clouds while keeping their "
                         "TEACHER clouds, creating a fold whose supervision matches the eval perts' -- the "
                         "precondition for estimating the shared-across-perts output offset b0 without leaking. "
                         "The withheld perts' real cells are simply unused (TRAIN-only, so no TEST leak). "
                         "0.0 (DEFAULT) = byte-identical.")
    ap.add_argument("--ensemble_from", default=None,
                    help="§ens comma-list of run dirs whose BEST-VAL states are pooled at emit time (each must "
                         "contain resume_<arm>.pt). Emits the union of their predicted cells, so cell-eval scores "
                         "the mean of K independent students' mean-deltas. All members share this run's control "
                         "block, so the comparison to the single-model baseline changes ONLY the prediction. "
                         "None (DEFAULT) = the single-model path, byte-identical. Targets the seed-variance "
                         "channel (26%% of the metric deficit), which no per-step loss can see.")
    # §rebut (AAAI-27 rebuttal) emission controls. All four are read only on the --ensemble_from path and are
    # default-inert: block size 0 and one block reproduce the single `cte` block exactly.
    ap.add_argument("--emit_block_size", type=int, default=0,
                    help="§rebut with --ensemble_from, size S of each control-INPUT block (0 = the usual "
                         "min(bs, |ctrl_te|), byte-identical). Blocks are consecutive disjoint slices of the eval "
                         "control half `ctrl_te`, block 0 being the usual `cte`. The evaluator's control reference "
                         "is still all of `ctrl_te`, so only the predicted cells change.")
    ap.add_argument("--emit_n_blocks", type=int, default=1,
                    help="§rebut number B of disjoint input blocks (B*S <= |ctrl_te|). 1 (DEFAULT) = byte-identical.")
    ap.add_argument("--emit_block_assign", choices=["all", "member"], default="all",
                    help="§rebut `all`: every state emits on every block (one checkpoint, B*S DISTINCT cells -- the "
                         "same-checkpoint, matched-count control). `member`: state k emits on block k mod B only "
                         "(pooling over models AND over input draws).")
    ap.add_argument("--emit_members_npz", default=None,
                    help="§rebut write per-state, per-block, per-pert predicted MEANS (float64), the real eval means "
                         "and the control mean to this .npz, so pools, partitions and bootstraps can be scored "
                         "offline without re-emitting. With --offset_calib also each state's b0 and fold names.")
    ap.add_argument("--calib_folds_json", default=None,
                    help="§rebut {training seed: {calib_perts: [...]}} exported from the training runs' W&B configs, "
                         "for members whose summary.json predates the calib_perts record. Read only by --offset_calib.")
    ap.add_argument("--emit_members_cells", action="store_true",
                    help="§rebut also store block-0 predicted CELLS (float16) and the real eval cells in the npz, "
                         "for distribution-sensitive metrics.")
    ap.add_argument("--offset_calib", action="store_true",
                    help="§rebut apply Eq. (19) of the supplement, which the calib_frac runs never applied: for each "
                         "member, read its RECORDED fold F (`calib_perts` in the member's summary.json, else the "
                         "member's training seed in --calib_folds_json), estimate b0 = mean_{p in F}(mu_hat_p - "
                         "mu_real_p) from that member's own predictions on F (both in each fold pert's own frame: "
                         "the teacher target and the real cells share it), and shift every emitted eval cloud's "
                         "per-gene mean by -b0. The shift is realised inside the valid domain by a per-gene "
                         "rescale x * (m - b0)/m, which moves the mean exactly and keeps cells >= 0 and zeros zero; "
                         "genes where m - b0 < 0 saturate at 0 and are counted. Off (DEFAULT) = byte-identical.")
    ap.add_argument("--wkdf_exact_target", action="store_true",
                    help="§rb RAO-BLACKWELLISE the WKD-F target: use the FULL target cloud's per-gene mean/std "
                         "instead of a with-replacement resample of ~256 of its ~300 cells. The population "
                         "objective is IDENTICAL -- only the estimator variance falls. Measured: ~49%% of the mean "
                         "leg's value at convergence is resample noise (0.5917 of 0.6100), which roughly doubles "
                         "that leg's gradient variance. Off (DEFAULT) = byte-identical.")
    ap.add_argument("--ccc_decay_frac", type=float, default=0.0,
                    help="§ccc-decay cosine-decay the CCC leg to zero over the last (1-f) of training, WKD's own "
                         "schedule (their CIFAR config decays the feature leg from epoch 150 of 240). Rationale: "
                         "a correlation leg helps EARLY (directional shaping) and hurts LATE (fighting the mean "
                         "leg's precise fit). 0.0 (DEFAULT) = constant weight, byte-identical.")
    ap.add_argument("--ccc_cb_power", type=float, default=1.0,
                    help="§ccc-lambda the PRECISION/ACCURACY balance INSIDE the concordance leg. Lin's identity "
                         "is CCC = rho * C_b (rho = Pearson precision, C_b = accuracy, i.e. how far the best-fit "
                         "line sits from the 45-degree identity); this raises C_b to the given power, so 1.0 "
                         "(DEFAULT, bit-identical fast path) IS Lin's CCC and 0.0 reduces to plain Pearson. "
                         "Measured on this task the axis is NON-MONOTONIC -- Pearson dilutes (+0.0075 at best), "
                         "full CCC ties (-0.0007), and an accuracy-dominated norm penalty is catastrophic "
                         "(-0.2978) -- which brackets an INTERIOR optimum that no published form exposes.")
    ap.add_argument("--ccc_gamma", type=float, default=0.0,
                    help="§xcell-ccc LIN CONCORDANCE KD (Lin, Biometrics 1989; adopted by X-Cell, bioRxiv "
                         "10.64898/2026.03.18.712807): >0 adds `distilled_plus_wkdf_ccc` = the dps WKD-F base "
                         "PLUS gamma*(1 - CCC_genes(student mean-delta, teacher mean-delta)). CCC = rho * C_b is "
                         "the SCORED cross-gene rho TIMES an accuracy factor, so unlike --metric_align_gamma it "
                         "carries a MAGNITUDE gradient (scale-invariant losses have dL/d||x||=0 when x_hat is "
                         "parallel to x, hence X-Cell's measured Pearson<5%% vs CCC 20-40%% gradient RMS). "
                         "0 (DEFAULT) = byte-identical.")
    ap.add_argument("--dnorm_gamma", type=float, default=0.0,
                    help="§xcell-ccc ANTI-COLLAPSE delta-norm-ratio penalty (X-Cell Eq. A34): >0 adds "
                         "gamma*(1 - ||student delta||/||teacher delta||)^2, which directly punishes CONSERVATIVE "
                         "COLLAPSE (correct direction, suppressed magnitude) that an affine-invariant metric "
                         "silently permits. Complements --ccc_gamma (C_b constrains the centred profile, this "
                         "constrains the overall norm); X-Cell runs them together at equal weight. "
                         "0 (DEFAULT) = byte-identical.")
    ap.add_argument("--metric_align_gamma", type=float, default=0.0,
                    help="§6gz-metalign METRIC-ALIGNED KD (mechanism = DIST, Huang NeurIPS'22, specialised to the "
                         "perturbation mean-delta): >0 adds `distilled_plus_wkdf_metalign` = the dps WKD-F base "
                         "PLUS gamma*(1 - corr_genes(student mean-delta, teacher mean-delta)) -- the differentiable, "
                         "affine-invariant surrogate of the SCORED `pearson_delta`, which WKD-F's gene-INDEPENDENT "
                         "diagonal never optimises directly. Requires --wkdf_gamma>0 (the magnitude anchor: metalign "
                         "ALONE lost -0.040 in §6gz-metalign-SCREEN). 0 (DEFAULT) = byte-identical.")
    ap.add_argument("--mmd_bw_scale", type=float, default=1.0,
                    help="§beyondw MMD bandwidth scale: the per-batch MEDIAN-HEURISTIC sigma is multiplied by this "
                         "before the multi-scale set is built (1.0 = pure median heuristic). CALIBRATED on val.")
    # §crossfield-dg THE DOMAIN-GENERALIZATION / INVARIANCE ARM (design/crossfield_dg_flow.md). Keep the STATE
    # teacher, state_xs student, WKD-F loss (dps base), split and pearson_delta eval IDENTICAL to dps; add an
    # inter-pert INVARIANCE penalty (each TRAIN pert = a domain). REQUIRES --wkdf_gamma>0. Off (DEFAULT) => byte-
    # identical (the arm never appears). See dg_active / arm_dg_dispatch.
    ap.add_argument("--dg_lambda", type=float, default=0.0,
                    help="§crossfield-dg IRMv1 (Arjovsky'19): >0 adds `distilled_plus_wkdf_dg` = the dps WKD-F base "
                         "PLUS dg_lambda * mean_e (dR_e/dscale)^2 -- the IRM invariance penalty on the per-TRAIN-pert "
                         "WKD-F risk w.r.t. a dummy scale=1.0 classifier (each train pert is a domain), pushing the "
                         "student toward pert-INVARIANT structure that transfers to held-out perts. Requires "
                         "--wkdf_gamma>0. dg_lambda is CALIBRATED on val (a small grid), NOT guessed. 0 (DEFAULT) = "
                         "byte-identical (no invariance step fires).")
    ap.add_argument("--dg_group", type=int, default=4,
                    help="§crossfield-dg the number of TRAIN perts (environments) sampled per step to estimate the "
                         "inter-pert IRM penalty (the SGD analogue of `all environments'; >=2). Only read with "
                         "--dg_lambda>0.")
    ap.add_argument("--dg_scramble", action="store_true",
                    help="§crossfield-dg THE DECISIVE SCRAMBLED-PERT-GROUPING NULL: pair each environment's student "
                         "conditioning with a RANDOM OTHER train pert's teacher target, destroying the true per-pert "
                         "grouping. A dg gain that SURVIVES this is a generic gradient-norm effect, NOT pert-"
                         "invariance -- it MUST vanish here. Only read with --dg_lambda>0.")
    ap.add_argument("--wkdf_shape_gamma", type=float, default=0.0,
                    help="§6gz-combined THE COMBINED OBJECTIVE (design/combined_wkdf_shape.md): >0 adds a "
                         "`distilled_wkdf_shape` arm whose loss is `--wkdf_gamma * WKD-F(mean,std) + "
                         "--wkdf_shape_gamma * SW(shape)` -- WKD-F's diagonal-Gaussian moment legs COMPLETED by the "
                         "sliced-Wasserstein term that carries exactly what a diagonal Gaussian cannot express (the "
                         "1-D quantile-shape residual). Requires --wkdf_gamma > 0. It runs ALONGSIDE the unmixed "
                         "`distilled_wkdf` baseline and `distilled_shape`, so combined-vs-BOTH-parents is decided "
                         "inside ONE run with zero cross-run drift. This weight is SEPARATE from --shape_gamma on "
                         "purpose: the base is now WKD-F (a SUM over genes), not the energy distance, so the leg "
                         "magnitudes differ by orders of magnitude and reusing --shape_gamma would silently make the "
                         "shape leg negligible (the run prints a one-shot `[calib]` receipt of both legs). 0 "
                         "(DEFAULT) = the arm never appears and every other arm is byte-identical.")
    ap.add_argument("--wkdf_shape_mode", default="centred", choices=["centred", "standardized"],
                    help="§6gz-combined which shape leg the COMBINED arm uses. `centred` (DEFAULT) = the historical "
                         "§6gt leg, sliced-W2^2 of the mean-subtracted clouds -- it equals the sliced SCALE term PLUS "
                         "the shape residual, so it partially RESTATES WKD-F's sigma leg along random slices. "
                         "`standardized` = each projection also divided by its own std, which is EXACTLY the residual "
                         "term the 1-D W2^2 decomposition leaves over after the mean and std legs, and is scale-free "
                         "(so it cannot re-fight WKD-F's sigma leg). Only read when --wkdf_shape_gamma > 0.")
    # ---------------------------------------------------------------------------------------------------------
    # §6gz-combined-fixes -- THREE PRINCIPLED, LITERATURE-GROUNDED knobs for the REFUTED combined objective.
    # EXPLORATORY by construction: §6gz-combined-RESULT refuted the arm at its PRE-REGISTERED weight, so these
    # are rescue attempts, never the original hypothesis. Each defaults OFF and each targets a DIFFERENT
    # MEASURED defect (design/loss_balancing_prior_art.md §8; EXPERIMENTS.md §6gz-combined-diagnosis).
    # ---------------------------------------------------------------------------------------------------------
    ap.add_argument("--feat_norm", default="none", choices=["none", "gene_gain"],
                    help="§6gz-combined-fixes F1 FEATURE NORMALISATION of the WKD-F bed. `none` (DEFAULT) = the "
                         "published raw 2000-gene space, byte-identical. `gene_gain` fits ONE frozen per-gene gain "
                         "from the pooled TEACHER clouds (`set_distill/energy.fit_gene_gain`, the guarded diagonal "
                         "case of the §6gw whitener) and applies it to BOTH clouds inside every WKD-F-based arm "
                         "(`distilled_wkdf` AND `distilled_wkdf_shape`, so the paired comparison stays inside ONE "
                         "coordinate system). WHY: WKD-F's mandatory ConvReg BatchNorms the student immediately "
                         "before its feature loss and 4/10 mdistiller feature methods normalise outright -- our "
                         "cell bed normalises NOTHING, which is the structural difference between the bed that "
                         "behaved (CIFAR) and the bed that collapsed (cells). Energy-KD arms are NOT touched.")
    ap.add_argument("--wkdf_shape_decay_frac", type=float, default=0.0,
                    help="§6gz-combined-fixes F2 SCHEDULE. >0 cosine-decays the COMBINED arm's shape weight to 0 "
                         "over the last `1-frac` of the step ceiling, using WKD's OWN formula "
                         "(`repos/WKD/mdistiller/distillers/WKD.py:203-208`). 0.625 reproduces their CIFAR wkd_f "
                         "`COSINE_DECAY_EPOCH: 150` of `EPOCHS: 240`. WHY: the diagnosis measured the shape leg's "
                         "gradient share swinging 127x over training, so ANY fixed weight is wrong somewhere. "
                         "0.0 (DEFAULT) = no schedule, byte-identical. Only read for `distilled_wkdf_shape`.")
    ap.add_argument("--wkdf_shape_estimator", default="w2", choices=["w2", "cramer", "debiased"],
                    help="§6gz-combined-fixes F3 ESTIMATOR of the COMBINED arm's shape leg. `w2` (DEFAULT) = the "
                         "published quantile W2^2, byte-identical. `cramer` = the per-slice Cramer distance in its "
                         "U-statistic form (Bellemare et al. 2017: W2 has BIASED sample gradients, Cramer does "
                         "not). `debiased` = the Sinkhorn-divergence / debiased-minibatch-OT form with all six "
                         "terms at matched sample size (Feydy AISTATS'19, Fatras AISTATS'20). WHY: 43.6 pct "
                         "(centred) / 80.6 pct (standardized) of this leg is finite-sample FLOOR, and no scalar leg "
                         "weight can separate floor from signal. Only read for `distilled_wkdf_shape`.")
    ap.add_argument("--shape_whiten_rank", type=int, default=0,
                    help="§6gt-w: rank of the whitener fit for the SHAPE term's --shape_in_whitened sketch (same "
                         "delta/cells second-moment machinery as --whiten_rank, but a SEPARATE operator that does NOT "
                         "add the base-KD distilled_whitened arm -- keeps the shape-whiten run lean). 0 (DEFAULT) = off.")
    ap.add_argument("--whiten_rank", type=int, default=0,
                    help="§6gw MAHALANOBIS/WHITENED KD: >0 adds a `distilled_whitened` arm whose KD discrepancy is "
                         "the energy distance in the Mahalanobis ground metric M = W^T W, whitening the top-`rank` "
                         "eigen-directions of the teacher's per-drug delta second-moment (down-weight the shared/"
                         "loud stress direction the linear baseline already owns, up-weight the drug-specific ones). "
                         "0 (DEFAULT) = no arm, byte-identical. Combine with --null_teacher (a null-teacher whitened "
                         "arm must NOT beat linear) and with --whiten_alpha 0 (the NON-DECORATIVENESS collapse: "
                         "W == I, the arm reduces to plain `distilled`).")
    ap.add_argument("--whiten_alpha", type=float, default=1.0,
                    help="§6gw: blend of the whitener toward the identity. 1.0 = full whitening; 0.0 = W==I EXACTLY "
                         "(the arm collapses to raw energy KD -- the pre-registered non-decorativeness ablation).")
    ap.add_argument("--whiten_shrink", type=float, default=0.05,
                    help="§6gw: Ledoit-Wolf ridge (fraction of the mean retained eigenvalue) added before "
                         "inverting, so the whitening gains stay finite inside the retained subspace.")
    ap.add_argument("--whiten_gmin", type=float, default=0.2, help="§6gw: floor on the per-direction whitening gain.")
    ap.add_argument("--whiten_gmax", type=float, default=3.0, help="§6gw: cap on the per-direction whitening gain "
                    "(never amplify without bound -- the guard against the retired zscore-KD pathology, §6dz).")
    ap.add_argument("--whiten_source", default="delta", choices=["delta", "cells"],
                    help="§6gw: what the whitener is fit from. delta (DEFAULT) = the teacher's per-drug mean-delta "
                         "(teacher mean minus eval-plate control mean) second-moment -- its top eigenvector is the "
                         "shared stress direction, so whitening it directly de-emphasises the baseline direction. "
                         "cells = the pooled teacher-cell gene covariance (globally centered).")
    ap.add_argument("--emit_adata", default=None, help="dir; writes <arm>/adata_{pred,real}.h5ad for cell-eval")
    ap.add_argument("--dump_split", action="store_true",
                    help="parse Arc's TOML, write split.json (+ verify the teacher sim covers it) and EXIT. "
                         "Used by slurm_fewshot_teacher_infer.sh to record provenance next to the sim.")
    # §6gz-trainfull: the two escapes from the fail-closed train-to-full guard (protocol.validate_cell). Both
    # SKIP the guard and are stamped in summary.json's protocol receipt so the run can never be quoted as the
    # reported (train-to-full, pearson_delta-selected) headline.
    ap.add_argument("--smoke", action="store_true",
                    help="§6gz-trainfull escape: this is a THROWAWAY run; SKIP the train-to-full guard entirely. "
                         "Stamped mode=smoke in the protocol receipt and NEVER reportable.")
    ap.add_argument("--allow-short", "--allow_short", dest="allow_short", action="store_true",
                    help="§6gz-trainfull escape: a DECLARED non-train-to-full ablation (e.g. an energy-selected "
                         "or short-ceiling exploratory run). SKIPs the guard, stamped mode=allow-short "
                         "(quarantined from headline tables), never quoted as the reported pearson_delta result.")
    ap.add_argument("--out", required=True)
    # §6gz-arm-concurrency DEFAULT-INERT arm filter. Unset => train ALL built arms (byte-identical to now). Set to a
    # CSV subset (e.g. `--arms distilled_wkdf,distilled_plus_wkdf`) to restrict the TRAINING LOOP to those arms only,
    # WITHOUT touching how the arms dict, leg-weights, whiteners, gains or the val-feasibility gate are built (the
    # filter is applied LAST, right before the loop, so every kept arm runs a byte-identical training call). This is
    # the primitive the concurrent-GPU wrapper (ARM_CONCURRENCY>1) uses to fan the arms across processes on one GPU.
    # Unknown names are a HARD error listing the valid arms. teacher/mean are pseudo-arms (always emitted) and are
    # NOT valid --arms names.
    ap.add_argument("--arms", default=None,
                    help="CSV subset of trainable arms to run (default = ALL, byte-identical). Unknown name => error.")
    ap.add_argument("--wandb", action="store_true",
                    help="log per-arm training-energy + validation plateau curves + final energy/convergence to "
                         "W&B (offline by default; honours WANDB_MODE/WANDB_PROJECT/WANDB_DIR). Default off = "
                         "byte-identical to now (no run dir created).")
    # ---- §6gj FLAGSHIP: velocity-field (flow-matching) distillation. energy (DEFAULT) is BYTE-IDENTICAL to now.
    ap.add_argument("--distill_mode", default="energy", choices=["energy", "velocity"],
                    help="energy (DEFAULT) = the audited ENDPOINT energy-distance KD (byte-identical to every "
                         "prior run). velocity = match the teacher's CONSTRUCTED velocity field on the STUDENT's "
                         "own trajectory (§6gj; set_distill/flow.py). Same arms/data/eval/best-val; only the loss "
                         "and the student swap. Requires a state_* arch (the velocity net reuses the STATE core).")
    ap.add_argument("--flow_pairing", default="ot", choices=["ot", "random"],
                    help="velocity mode: control<->teacher coupling. ot (DEFAULT) = minibatch OT-CFM (straight "
                         "paths); random = independent CFM (ablation).")
    ap.add_argument("--flow_rollout", default="onpolicy", choices=["onpolicy", "cfm"],
                    help="velocity mode: onpolicy (DEFAULT) = match velocity on the STUDENT's own detached ODE "
                         "trajectory (reflow-style, the flagship); cfm = the off-policy straight interpolant.")
    ap.add_argument("--flow_roll_steps", type=int, default=4, help="onpolicy detached Euler substeps to reach x_t")
    ap.add_argument("--flow_lambda", type=float, default=0.1, help="weight of the endpoint energy regulariser")
    ap.add_argument("--flow_end_steps", type=int, default=4, help="ODE substeps for the endpoint energy term")
    ap.add_argument("--ode_steps", type=int, default=10, help="ODE integration steps at EVAL (sample perturbed cells)")
    ap.add_argument("--ode_method", default="euler", choices=["euler", "heun"], help="ODE integrator at eval")
    ap.add_argument("--flow_bound", default="none", choices=["none", "softplus"],
                    help="§6gt velocity endpoint parametrisation. none (DEFAULT, byte-identical). softplus applies "
                         "a SMOOTH non-negativity (grad-safe) in the anchor, val criterion and at emission so the "
                         "field LEARNS valid (>=0) endpoints. Only meaningful with --distill_mode velocity.")
    args = ap.parse_args()
    if args.distill_mode == "velocity" and not args.student_arch.startswith("state_"):
        raise SystemExit(f"--distill_mode velocity needs a state_* arch (the velocity net reuses the STATE core); "
                         f"got --student_arch {args.student_arch!r}.")
    if "_lora" in args.student_arch and args.distill_mode != "energy":
        raise SystemExit(f"--student_arch {args.student_arch!r} (§6gv drug-conditional low-rank adapter) is an "
                         f"ENERGY-KD student; the velocity trainer has no adapter path. Use --distill_mode energy.")
    if args.shape_gamma > 0.0 and args.distill_mode != "energy":
        raise SystemExit("--shape_gamma is an ENERGY-KD term (the velocity trainer has no shape term); "
                         "use --distill_mode energy, or drop --shape_gamma.")
    if (args.shape_var_gamma > 0.0 or args.shape_in_whitened) and args.distill_mode != "energy":
        raise SystemExit("--shape_var_gamma / --shape_in_whitened are ENERGY-KD terms (the velocity trainer has no "
                         "shape/variance term); use --distill_mode energy, or drop them.")
    if args.wkdf_gamma > 0.0 and args.distill_mode != "energy":
        raise SystemExit("--wkdf_gamma is a FEATURE-KD baseline that REPLACES the energy KD (the velocity trainer "
                         "has no such path); use --distill_mode energy, or drop --wkdf_gamma.")
    # §6gz-metalign / §xcell-ccc: these legs ADD to the WKD-F base (design metric_aligned_kd.md §4 chooses
    # ADD-to-WKD-F as the primary; the ALONE variant lost -0.040 on the screen). Their arm registration sits
    # inside `if args.wkdf_gamma > 0.0`, so WITHOUT this guard `--ccc_gamma 1.0` alone silently builds NO arm and
    # the run tests nothing while looking healthy. Fail loudly instead, as every other leg knob here does.
    for _knob in ("metric_align_gamma", "ccc_gamma", "dnorm_gamma"):
        if float(getattr(args, _knob, 0.0)) > 0.0 and args.wkdf_gamma <= 0.0:
            raise SystemExit(f"--{_knob} ADDS a leg to the WKD-F base and its arm is only registered when "
                             f"--wkdf_gamma > 0. Pass --wkdf_gamma (e.g. 1.0), or drop --{_knob}.")
    # §6gz-wkdf-battery: the robust-Huber arm REPLACES the WKD-F mean leg, so it needs the WKD-F base. Setting
    # --huber_gamma without --wkdf_gamma is a CONFIG ERROR (a huber-only arm is not the arm the design registers).
    if args.huber_gamma > 0.0 and args.wkdf_gamma <= 0.0:
        raise SystemExit("--huber_gamma > 0 needs --wkdf_gamma > 0: the robust-Huber arm IS the distilled_wkdf/"
                         "distilled_plus_wkdf WKD-F base with its MSE mean leg replaced by a Huber mean leg. "
                         "Without the WKD-F base there is nothing to make robust. Set --wkdf_gamma, or drop "
                         "--huber_gamma.")
    if not (0.0 < args.huber_delta):
        raise SystemExit(f"--huber_delta is the |residual| quantile that calibrates the Huber transition; it must "
                         f"be > 0 (got {args.huber_delta}). 0.90 = the screen default; >=1.0 = the MSE limit.")
    # §corr-teacher: the denoise arms ARE the distilled_wkdf/distilled_plus_wkdf WKD-F base with a denoised mean
    # target, so they need the WKD-F base. Activating the denoiser without --wkdf_gamma is a CONFIG ERROR.
    if denoise_active(args) and args.wkdf_gamma <= 0.0:
        raise SystemExit("--teacher_denoise_rank>0 / --teacher_denoise_mode=gd need --wkdf_gamma > 0: the "
                         "correlation-consistent-teacher arms ARE the distilled_wkdf/distilled_plus_wkdf WKD-F base "
                         "with the MEAN leg distilled to the denoised teacher delta. Set --wkdf_gamma, or drop them.")
    if args.teacher_denoise_rank < 0:
        raise SystemExit(f"--teacher_denoise_rank must be >= 0 (0 = OFF); got {args.teacher_denoise_rank}.")
    # §fusion: the fused arm IS the distilled_plus_wkdf WKD-F base with a bias-aware fused mean target, so it needs
    # the WKD-F base. Activating --fusion_mode without --wkdf_gamma is a CONFIG ERROR (never a silently-ignored flag).
    if fusion_active(args) and args.wkdf_gamma <= 0.0:
        raise SystemExit("--fusion_mode != off needs --wkdf_gamma > 0: the bias-aware fusion arm IS the "
                         "distilled_plus_wkdf WKD-F base with its mean leg redirected to the fused mu_hat. "
                         "Set --wkdf_gamma, or drop --fusion_mode.")
    # §laplacian: the Laplacian arm IS the distilled_plus_wkdf WKD-F base plus a Dirichlet-energy regularizer, so it
    # needs the WKD-F base. Activating --laplacian_gamma without --wkdf_gamma is a CONFIG ERROR (never silent).
    if laplacian_active(args) and args.wkdf_gamma <= 0.0:
        raise SystemExit("--laplacian_gamma > 0 needs --wkdf_gamma > 0: the gene-manifold Laplacian arm IS the "
                         "distilled_plus_wkdf WKD-F base plus a Dirichlet-energy regularizer on the student's "
                         "mean-delta. Set --wkdf_gamma, or drop --laplacian_gamma.")
    if args.laplacian_gamma < 0:
        raise SystemExit(f"--laplacian_gamma must be >= 0 (0 = OFF); got {args.laplacian_gamma}.")
    # §6gz-combined-fixes: each knob must be inert-by-construction unless the arm it belongs to actually exists,
    # so a run that sets one without the arm is a CONFIG ERROR, never a silently-ignored flag.
    if args.feat_norm != "none" and args.wkdf_gamma <= 0.0:
        raise SystemExit("--feat_norm is the F1 fix for the WKD-F BED; it is applied only to arms with a WKD-F "
                         "base, so it needs --wkdf_gamma > 0. Set it, or drop --feat_norm.")
    if (args.wkdf_shape_decay_frac > 0.0 or args.wkdf_shape_estimator != "w2") and args.wkdf_shape_gamma <= 0.0:
        raise SystemExit("--wkdf_shape_decay_frac / --wkdf_shape_estimator are F2/F3 fixes for the COMBINED arm's "
                         "shape leg; they need --wkdf_shape_gamma > 0. Set it, or drop them.")
    if not (0.0 <= args.wkdf_shape_decay_frac < 1.0):
        raise SystemExit(f"--wkdf_shape_decay_frac must be in [0,1) (0 = off; 0.625 = WKD's own CIFAR schedule); "
                         f"got {args.wkdf_shape_decay_frac}.")
    if args.shape_in_whitened and (args.shape_gamma <= 0.0 or args.shape_whiten_rank <= 0):
        raise SystemExit("--shape_in_whitened needs BOTH --shape_gamma>0 (the SW sketch to whiten) and "
                         "--shape_whiten_rank>0 (the whitener to fit). Set both, or drop --shape_in_whitened.")
    if args.whiten_rank > 0 and args.distill_mode != "energy":
        raise SystemExit("--whiten_rank is an ENERGY-KD ground metric (the velocity trainer has no whitened path); "
                         "use --distill_mode energy, or drop --whiten_rank.")
    # ---- §val-test-mismatch fix: guards for the three new, all-default-inert knobs ------------------------
    if args.val_inductive_frac < 0.0:
        raise SystemExit(f"--val_inductive_frac must be >= 0, got {args.val_inductive_frac}.")
    if args.val_inductive_frac > 0.0 and args.val_frac > 0.0:
        raise SystemExit("--val_inductive_frac and --val_frac are TWO DIFFERENT validation sources; pass only "
                         "one. --val_frac = a within-cloud CELL holdout of TRAIN perts (transductive); "
                         "--val_inductive_frac = whole DRUGS held out from training, validated on their REAL "
                         "cells (inductive). Set --val_frac 0 to use --val_inductive_frac.")
    # EXACTLY ONE validation source (§val_on_state_val). The three sources are mutually exclusive: --val_frac (a
    # within-cloud CELL holdout of TRAIN perts), --val_inductive_frac (whole TRAIN drugs held out), --val_on_state
    # _val (Arc's 56 VAL drugs, carved from nothing). Selecting on more than one is undefined; error if >1.
    _val_sources = [n for n, on in (("--val_frac>0", args.val_frac > 0.0),
                                    ("--val_inductive_frac>0", args.val_inductive_frac > 0.0),
                                    ("--val_on_state_val", args.val_on_state_val)) if on]
    if len(_val_sources) > 1:
        raise SystemExit(f"MORE THAN ONE validation source given ({', '.join(_val_sources)}); pass EXACTLY one. "
                         f"--val_frac = within-cloud CELL holdout of TRAIN perts (transductive); "
                         f"--val_inductive_frac = whole TRAIN drugs held out (inductive, carves training data); "
                         f"--val_on_state_val = Arc's 56 VAL drugs (inductive, STATE's protocol, no data carved).")
    if args.val_on_state_val and args.distill_mode != "energy":
        raise SystemExit("--val_on_state_val is wired into the energy trainer only (the velocity trainer takes its "
                         "own val path); use --distill_mode energy, or drop --val_on_state_val.")
    if (args.val_metric == "pearson_delta" and not (args.smoke or args.allow_short or args.dump_split)
            and not (args.val_frac > 0.0 or args.val_inductive_frac > 0.0 or args.val_on_state_val)):
        raise SystemExit("--val_metric pearson_delta SELECTS the checkpoint, so it needs a validation source: "
                         "pass --val_frac>0 (within-cloud), --val_inductive_frac>0 (held-out train drugs), or "
                         "--val_on_state_val (Arc's 56 VAL drugs).")
    if args.val_metric == "pearson_delta" and args.distill_residual:
        raise SystemExit("--val_metric pearson_delta with --distill_residual is not supported: the residual arm's "
                         "mbar add-back at EMISSION does not commute with the delta-correlation's control "
                         "reference (unlike energy, which is translation-equivariant, so the -mbar val shift is "
                         "exact). Use --val_metric energy for residual runs.")
    if args.val_inductive_frac > 0.0 and args.distill_mode != "energy":
        raise SystemExit("--val_inductive_frac is wired into the energy trainer only (the velocity trainer takes "
                         "its own val path); use --distill_mode energy, or drop --val_inductive_frac.")
    if args.log_test_trace and args.distill_mode != "energy":
        raise SystemExit("--log_test_trace is wired into the energy trainer only; use --distill_mode energy.")

    # ---- the fewshot guard, in code and not only in the hygiene test ------------------------------------
    # A fewshot teacher scored on its own TRAINING perts is a leak (6ea). The flag is what says "I have
    # restricted the evaluation to Arc's test list", so it is REQUIRED whenever the teacher is a fewshot one.
    sim_is_fewshot = bool(args.teacher_sim) and "fewshot" in os.path.basename(args.teacher_sim).lower()
    prov = (args.teacher_sim or "") + ".provenance.json"
    if os.path.exists(labkit.resolve_ssd(prov)):
        sim_is_fewshot |= bool(json.load(open(labkit.resolve_ssd(prov))).get("fewshot"))
    if sim_is_fewshot and not args.fewshot_test_only:
        raise SystemExit(
            "FATAL (6ea): the teacher sim comes from a FEWSHOT checkpoint, which TRAINED on 348 of C32's perts. "
            "Scoring it (or a student distilled from it) on those perts is a leak.\n"
            "  Pass --fewshot_test_only to restrict the evaluation to Arc's 735-pert TEST list.")

    # ---- §6gz-trainfull: TRAIN-TO-FULL / BEST-VAL PROTOCOL GUARD (fail-closed; the cell twin of the NLP guard) --
    # A PRODUCTION cell run MUST select the kept checkpoint on the REPORTED metric (pearson_delta), hold out a
    # real validation slice, run a real early-stop patience, and be given a ceiling high enough to plateau below
    # it (§6gz-rigor-undertrained: the 200k ceiling clipped 10/38 arms). protocol.validate_cell REFUSES to start
    # otherwise, naming the knob to fix -- nothing is silently coerced. Escapes: --smoke (throwaway) /
    # --allow-short (a declared non-train-to-full ablation); --dump_split trains nothing (eval_only). In-flight
    # jobs submitted BEFORE this landed load the CURRENT trainer but were queued at 200k, so they are
    # grandfathered to a WARNING (not fail-closed) -- enforcing the protocol must not retroactively kill them. The
    # resolved mode is stamped into summary.json.protocol so an undertrained/non-production run cannot be quoted.
    _jid = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID") or ""
    _grandfathered = (_jid in PROTO.IN_FLIGHT_EXEMPT_JOBS) and not (args.smoke or args.allow_short)
    if _grandfathered:
        print(f"[protocol] WARNING: SLURM job {_jid} was submitted BEFORE §6gz-trainfull landed (200k ceiling); "
              f"the train-to-full guard is GRANDFATHERED to a warning and this run is stamped mode=grandfathered "
              f"(quarantined, never a headline). Remove {_jid} from protocol.IN_FLIGHT_EXEMPT_JOBS once drained.",
              flush=True)
    run_mode = PROTO.validate_cell(
        steps=args.steps, val_metric=args.val_metric, early_stop_patience=args.early_stop_patience,
        eval_every=args.eval_every, val_frac=args.val_frac, val_inductive_frac=args.val_inductive_frac,
        val_on_state_val=args.val_on_state_val, early_stop_min_delta=args.early_stop_min_delta,
        early_stop_ema=args.early_stop_ema, early_stop_min_steps=args.early_stop_min_steps,
        smoke=args.smoke, allow_short=args.allow_short,
        eval_only=args.dump_split, grandfathered=_grandfathered)
    print(f"[protocol] mode={run_mode}  ({PROTO.describe_cell()})", flush=True)

    test_names, val_names = load_fewshot_split(args.split_toml, args.line)
    os.makedirs(args.out, exist_ok=True)

    # ---- --dump_split: provenance for the sim, and a fail-fast check that infer really covered the split ---
    if args.dump_split:
        cov = {}
        if args.teacher_sim:
            import anndata as ad
            S = ad.read_h5ad(labkit.require(args.teacher_sim, "teacher sim"), backed="r")
            sp = set(S.obs["drugname_drugconc"].astype(str).values)
            cov = {"sim_perts": len(sp), "sim_covers_test": len(sp & test_names),
                   "sim_covers_val": len(sp & val_names),
                   "sim_covers_other": len(sp - test_names - val_names - {CONTROL})}
            if cov["sim_covers_test"] == 0:
                raise SystemExit("FATAL: the teacher sim contains NONE of the TOML test perts. `state tx infer` "
                                 "needs --all-perts, or it only predicts the perts already in the input adata "
                                 "(which is 100% controls).")
        rec = {"fewshot": True, "line": args.line, "split_toml": os.path.abspath(args.split_toml),
               "teacher_sim": os.path.abspath(args.teacher_sim) if args.teacher_sim else None,
               "n_test_toml": len(test_names), "n_val_toml": len(val_names),
               "fewshot_test_only": bool(args.fewshot_test_only), **cov}
        json.dump({**rec, "test": sorted(test_names), "val": sorted(val_names)},
                  open(os.path.join(args.out, "split.json"), "w"), indent=2)
        if args.teacher_sim:
            json.dump(rec, open(labkit.resolve_ssd(prov), "w"), indent=2)
        print(f"[split] {json.dumps(rec, indent=2)}")
        print(f"[split] wrote {args.out}/split.json" + (f" and {prov}" if args.teacher_sim else ""))
        return

    if not args.truth or not args.teacher_sim:
        raise SystemExit("--truth and --teacher_sim are required (except with --dump_split)")
    args.truth = labkit.require(args.truth, "ground-truth h5ad (Arc's c26)")
    args.teacher_sim = labkit.require(args.teacher_sim, "teacher sim")
    labkit.no_clobber(args.out)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)
    prng = np.random.default_rng(args.seed + 20260713)
    print(f"[device] {device}  [arch] {args.student_arch}  [steps] {args.steps}  "
          f"[mode] {'INDUCTIVE' if args.inductive else 'TRANSDUCTIVE'}  [train_plates] {args.train_plates}",
          flush=True)

    # ---- the ground truth ------------------------------------------------------------------------------
    f = h5py.File(args.truth, "r")
    cn_cats, cn_codes = _cat_codes(f, "cell_name")
    dg_cats, dg_codes = _cat_codes(f, "drugname_drugconc")
    pl_cats, pl_codes = _cat_codes(f, "plate")
    if args.line not in cn_cats:
        raise SystemExit(f"--line {args.line!r} is not in {args.truth} ({cn_cats[:5]})")
    if args.plate_filter not in pl_cats:
        raise SystemExit(f"--plate_filter {args.plate_filter!r} not in {pl_cats}")
    ctrl_code = dg_cats.index(CONTROL)
    line_mask = cn_codes == cn_cats.index(args.line)
    eval_plate = pl_cats.index(args.plate_filter)
    eval_mask = line_mask & (pl_codes == eval_plate)

    # ---- the split, on the perts that actually exist ---------------------------------------------------
    present = {dg_cats[c] for c in np.unique(dg_codes[line_mask])}
    split = partition_perts(present, test_names, val_names)
    print(f"[split] {args.line}: {len(present)} perts present | TEST {len(split['TEST'])} "
          f"(TOML lists {len(test_names)}) | VAL {len(split['VAL'])} | TRAIN {len(split['TRAIN'])}", flush=True)

    def perts_with_cells(mask, names, n_min):
        """{pert_name: row indices} for perts in `names` with >= n_min cells under `mask`."""
        cnt = Counter(dg_codes[mask].tolist())
        out = {}
        for c, n in cnt.items():
            nm = dg_cats[c]
            if nm in names and n >= n_min:
                out[nm] = np.where(mask & (dg_codes == c))[0]
        return out

    # EVAL perts: the TOML test perts that live on the eval plate (see the PLATE COLLISION note above).
    eval_rows = perts_with_cells(eval_mask, split["TEST"], args.min_cells)
    if not args.fewshot_test_only:
        print("[WARN] --fewshot_test_only NOT set: evaluation is not restricted to Arc's test list. "
              "This is only safe for a ZEROSHOT teacher.", flush=True)
        eval_rows = perts_with_cells(eval_mask, present - {CONTROL}, args.min_cells)
    eval_perts = sorted(eval_rows)
    if args.max_test_perts:
        eval_perts = sorted(prng.choice(eval_perts, min(args.max_test_perts, len(eval_perts)),
                                        replace=False).tolist())

    # REAL-TRAIN perts: the TRAIN perts, on the allowed plates.
    train_mask = line_mask if args.train_plates == "all" else eval_mask
    train_rows = perts_with_cells(train_mask, split["TRAIN"], args.min_cells)
    train_perts = sorted(train_rows)
    if args.max_train_perts:
        train_perts = sorted(prng.choice(train_perts, min(args.max_train_perts, len(train_perts)),
                                         replace=False).tolist())
    assert_no_test_leak(train_perts, split, "the REAL-cell training set")     # THE invariant. raise, not assert.
    if args.train_plates == "eval":
        print(f"[!!] --train_plates eval: the TEACHER-FREE BAR gets only {len(train_perts)} of "
              f"{len(split['TRAIN'])} train perts (they are the ones on {args.plate_filter}), while the TEACHER "
              f"trained on ALL of them. THIS IS BIASED IN THE TEACHER'S FAVOUR -- sensitivity arm only.",
              flush=True)
    print(f"[perts] EVAL {len(eval_perts)} (of {len(split['TEST'])} held-out) | REAL-TRAIN {len(train_perts)} "
          f"(of {len(split['TRAIN'])})", flush=True)

    # ---- §val_inductive: carve a fraction of the TRAIN drugs out of TRAINING for an INDUCTIVE, real-cell val -
    # These `ival_perts` are held out ENTIRELY from every arm's training (they are removed from `train_perts`
    # BEFORE the arms/teacher clouds are built, so no arm ever sees them), and their REAL cells become the
    # validation set -- an inductive, real-cell proxy for the held-out-drug TEST protocol, unlike the default
    # transductive within-cloud val. Leak-safe: disjoint from BOTH the reduced train set AND TEST/VAL (asserted).
    # They still get a drug one-hot slot (added to `all_perts` below) so the student can be CONDITIONED on them
    # at val time, exactly as it is conditioned on the never-trained EVAL perts in --inductive mode.
    ival_perts = []
    if args.val_inductive_frac > 0.0:
        n_ival = int(round(len(train_perts) * args.val_inductive_frac))
        if n_ival < 1 or n_ival >= len(train_perts):
            raise SystemExit(f"--val_inductive_frac {args.val_inductive_frac} selects {n_ival} of "
                             f"{len(train_perts)} TRAIN drugs -- need 1 <= n_ival < n_train. Adjust the fraction "
                             f"(or lower --min_cells so more train drugs qualify).")
        _isel = prng.choice(len(train_perts), n_ival, replace=False)
        ival_perts = sorted(train_perts[i] for i in _isel)
        train_perts = sorted(p for p in train_perts if p not in set(ival_perts))
        assert_inductive_val_disjoint(ival_perts, train_perts, eval_perts, split, "the inductive-val split")
        print(f"[inductive-val] --val_inductive_frac {args.val_inductive_frac}: {len(train_perts)} TRAIN drugs "
              f"kept for training | {len(ival_perts)} drugs held out ENTIRELY as INDUCTIVE VAL (real cells).",
              flush=True)

    # ---- §val_on_state_val: select on the REAL cells of Arc's 56-drug VAL list (STATE'S OWN protocol) --------
    # These `sval_perts` are split["VAL"] drugs -- the DRUGS Arc selects its own teacher on. They are ALREADY
    # excluded from every arm's training by partition_perts (VAL is neither TRAIN nor TEST), so unlike
    # --val_inductive_frac this carves NO training drug: every arm still trains on the FULL `train_perts`. Their
    # REAL cells become an INDUCTIVE, real-cell validation set that matches the held-out-drug TEST distribution at
    # zero training-data cost. They get a drug one-hot slot (added to `all_perts` below) so the student can be
    # CONDITIONED on them at val time, exactly as it is on the never-trained EVAL perts. Leak-safe: asserted to be
    # split["VAL"] ONLY, disjoint from the FULL TRAIN set AND from the 735 TEST/eval perts. Empty by default.
    sval_perts = []
    if args.val_on_state_val:
        sval_rows = perts_with_cells(train_mask, split["VAL"], args.min_cells)
        sval_perts = sorted(sval_rows)
        if not sval_perts:
            raise SystemExit(f"--val_on_state_val: no split['VAL'] drug (of {len(split['VAL'])}) has "
                             f">= --min_cells ({args.min_cells}) real cells on the allowed plate(s) -- cannot "
                             f"select on STATE's val set. Lower --min_cells or check --train_plates.")
        assert_state_val_selection(sval_perts, train_perts, eval_perts, split, "the STATE-val selection set")
        train_rows.update(sval_rows)   # so the shared read loop below reads their rows (disjoint keys from TRAIN)
        print(f"[state-val] --val_on_state_val: selecting on {len(sval_perts)} of Arc's {len(split['VAL'])} VAL "
              f"drugs' REAL cells (STATE's INDUCTIVE model-selection protocol); NO train drug carved out -- every "
              f"arm trains on the full {len(train_perts)}-pert TRAIN set.", flush=True)

    # ---- read exactly the rows we use ------------------------------------------------------------------
    # Each real-train cloud is paired with the controls of ITS OWN plate (see train_multidrug_matched).
    pert_plate, want = {}, []
    for p in eval_perts:
        want.append(eval_rows[p][:args.n_eval_cells])
        pert_plate[p] = eval_plate
    for p in train_perts + ival_perts + sval_perts:   # ival/sval perts' rows are read too (their REAL cells = val)
        ii = train_rows[p]
        pl = Counter(pl_codes[ii].tolist()).most_common(1)[0][0]     # the plate this pert actually lives on
        ii = ii[pl_codes[ii] == pl][:args.n_cells]
        train_rows[p], pert_plate[p] = ii, pl
        want.append(ii)
    need_plates = sorted(set(pert_plate.values()) | {eval_plate})
    ctrl_rows = {}
    for pl in need_plates:
        ii = np.where(line_mask & (pl_codes == pl) & (dg_codes == ctrl_code))[0]
        if len(ii) > args.n_ctrl:
            ii = np.sort(rng.choice(ii, args.n_ctrl, replace=False))
        if len(ii) < 2:
            raise SystemExit(f"plate {pl_cats[pl]!r} has {len(ii)} control cells -- cannot condition on it")
        ctrl_rows[pl] = ii
        want.append(ii)
    rows = np.unique(np.concatenate(want))
    print(f"[data] reading {len(rows):,} rows from {len(need_plates)} plate(s)", flush=True)
    block = _read_rows(f["obsm"]["X_hvg"], rows).astype(np.float32)
    pos = {int(g): k for k, g in enumerate(rows)}
    getX = lambda ii: block[[pos[int(x)] for x in ii]]                       # noqa: E731
    assert_log1p(block, "the GROUND TRUTH (c26)")

    # ---- gene selection: the eval perts' cells NEVER touch it -------------------------------------------
    n_feat = block.shape[1]
    if args.dim >= n_feat:
        gsel = np.arange(n_feat)                     # X_hvg is already the 2000 HVGs: selection is the identity
        args.dim = n_feat
        gsrc = np.array([], dtype=int)
        print(f"[genes] --dim {args.dim} >= {n_feat} features: gene selection is the IDENTITY (no-op).",
              flush=True)
    else:
        gsrc = np.concatenate([train_rows[p] for p in train_perts] + [ctrl_rows[pl] for pl in need_plates])
        # HELD-OUT cells (TEST/eval AND the §val_on_state_val selection cells) must NEVER touch gene selection.
        heldout_cells = [eval_rows[p][:args.n_eval_cells] for p in eval_perts] \
            + [train_rows[p] for p in sval_perts]     # sval_perts is empty (no-op) unless --val_on_state_val
        bad = np.intersect1d(gsrc, np.concatenate(heldout_cells))
        if len(bad):
            raise RuntimeError(f"GENE-SELECTION LEAK: {len(bad)} held-out cells reached `gsel`.")
        gsel = np.argsort(-getX(gsrc).var(0))[: args.dim]
        print(f"[genes] top-{args.dim} HVGs from {len(gsrc):,} TRAIN+CONTROL cells only", flush=True)

    CTRL = {pl: getX(ctrl_rows[pl])[:, gsel] for pl in need_plates}
    # The eval plate's controls are split (seeded, not file order -- row order tracks the well layout): the
    # TRAIN half conditions the student during training, the EVAL half conditions it at prediction time and is
    # the control block handed to cell-eval. Controls are unperturbed and available to EVERY arm alike.
    ce = CTRL[eval_plate][prng.permutation(len(CTRL[eval_plate]))]
    hc = len(ce) // 2
    ctrl_tr, ctrl_te = ce[:hc], ce[hc:]
    CTRL[eval_plate] = ctrl_tr
    REAL_TRAIN = {p: getX(train_rows[p])[:, gsel] for p in train_perts}
    REAL_EVAL = {p: getX(eval_rows[p][:args.n_eval_cells])[:, gsel] for p in eval_perts}
    # §val_inductive: the REAL cells of the drugs held out entirely from training (the inductive val target).
    REAL_IVAL = {p: getX(train_rows[p])[:, gsel] for p in ival_perts}
    # §val_on_state_val: the REAL cells of Arc's 56-drug VAL list (STATE's selection target). Empty by default.
    REAL_SVAL = {p: getX(train_rows[p])[:, gsel] for p in sval_perts}

    # ---- the TEACHER's cells ---------------------------------------------------------------------------
    import anndata as ad
    S = ad.read_h5ad(args.teacher_sim)
    sx = np.asarray(S.obsm["X_hvg"] if "X_hvg" in S.obsm else S.X, dtype=np.float32)
    sp = S.obs["drugname_drugconc"].astype(str).values
    assert_log1p(sx, "the TEACHER's predicted cells")
    sup_perts = train_perts if args.inductive else sorted(set(train_perts) | set(eval_perts))
    SIM = {p: sx[sp == p][:, gsel] for p in sup_perts if int((sp == p).sum()) >= 20}
    SIM_EVAL = {p: sx[sp == p][:, gsel] for p in eval_perts if int((sp == p).sum()) >= 20}   # the CEILING arm
    del sx, S
    missing = [p for p in sup_perts if p not in SIM]
    if missing:
        print(f"[WARN] the teacher sim is missing {len(missing)}/{len(sup_perts)} supervising perts "
              f"(e.g. {missing[:2]}) -- `state tx infer` needs --all-perts", flush=True)
    if not SIM_EVAL:
        raise SystemExit("FATAL: the teacher sim has NO cells for any EVAL pert -- the ceiling arm is empty.")
    print(f"[teacher] {len(SIM)} supervising clouds ({'TRAIN perts only' if args.inductive else 'train+held-out'})"
          f" | {len(SIM_EVAL)} eval-pert clouds | ~{np.median([len(v) for v in SIM.values()]):.0f} cells/pert",
          flush=True)

    if args.null_teacher != "none":
        SIM = apply_null_teacher(SIM, sorted(SIM), args.null_teacher, args.seed)

    # ---- the arms --------------------------------------------------------------------------------------
    # `ival_perts` (§val_inductive) and `sval_perts` (§val_on_state_val) get a one-hot slot too -- the student is
    # CONDITIONED on them at val time, but NO training cloud references them (they are absent from train_perts,
    # hence from tea_clouds/real_clouds), so they are genuinely inductive. Both empty by default => all_perts
    # unchanged, byte-identical.
    all_perts = sorted(set(eval_perts) | set(train_perts) | set(ival_perts) | set(sval_perts))
    didx = {p: i for i, p in enumerate(all_perts)}                # the drug one-hot index -- SHARED by all arms
    n_drugs = len(all_perts)

    # ---- CAPACITY ACCOUNTING (§6gv): report TOTAL vs PER-FORWARD (active) trainable params, honestly. For the
    # drug-conditional low-rank adapter (state_*_lora<r>) the total grows with #drugs but the active per-forward
    # cost stays ~state_xs. A throwaway CPU instance is built ONLY to read param counts; the trainer re-seeds the
    # global RNG (torch.manual_seed) before it builds the real student, so this touches no reported number.
    _probe = make_student(args.student_arch, n_drugs, args.dim, args.hidden)
    param_total_m = sum(p.numel() for p in _probe.parameters() if p.requires_grad) / 1e6
    param_active_m = _probe.active_params() if hasattr(_probe, "active_params") else param_total_m
    print(f"[capacity] {args.student_arch} n_drugs={n_drugs}: TOTAL trainable {param_total_m:.3f}M | "
          f"PER-FORWARD active {param_active_m:.3f}M (state_s=5.22M, state_m=15.70M)", flush=True)
    del _probe
    tea_clouds = [(didx[p], x, "teacher", eval_plate) for p, x in SIM.items()]
    # §calib TEACHER-ONLY CALIBRATION FOLD. `--calib_frac f` (DEFAULT 0.0 => byte-identical) withholds a random
    # f of the TRAIN perts from `real_clouds` while KEEPING them in `tea_clouds`. Their supervision then matches
    # the EVAL perts' exactly (teacher cloud only, no real labels), which is the precondition for the offset
    # b0 = mean_p(delta_hat_p - delta_real_p) estimated on the fold to be unbiased for the eval perts' offset.
    # WHY THIS IS NEEDED: the measured shared-across-perts offset is 36% of the student's systematic bias
    # (||b0||^2 = 0.154 of ~0.43) and removing it scored +0.0191 LOO -- but LOO within the eval pool is not a
    # claim. A naive in-sample estimate will NOT transfer: correcting the student with the TEACHER's offset was
    # measured at 0.8606, i.e. WORSE than uncorrected (corr(b0_student, b0_teacher) = 0.368 only).
    # LEAK-FREE: the fold is drawn from TRAIN perts only, so no held-out TEST pert's real cells are ever read --
    # the same firewall assert_no_test_leak already guards. The fold's real cells are simply UNUSED in training.
    _calib_perts = []
    if float(getattr(args, "calib_frac", 0.0)) > 0.0:
        _crng = np.random.default_rng(args.seed + 90210)          # dedicated stream; does not perturb the sampler
        _k = max(1, int(round(float(args.calib_frac) * len(train_perts))))
        _calib_perts = sorted(_crng.choice(np.array(train_perts, dtype=object), size=_k, replace=False).tolist())
        print(f"[calib] holding out {len(_calib_perts)} of {len(train_perts)} TRAIN perts as a TEACHER-ONLY "
              f"calibration fold (their teacher clouds are kept; their real clouds are withheld), so their "
              f"supervision matches the eval perts'.", flush=True)
    _calib_set = set(_calib_perts)
    real_clouds = [(didx[p], REAL_TRAIN[p], "real", pert_plate[p]) for p in train_perts if p not in _calib_set]
    arms = {"distilled": tea_clouds, "realtrain": real_clouds, "distilled_plus": tea_clouds + real_clouds}

    # ---- §6gs RESIDUAL DISTILLATION: distil the teacher's residual OVER the linear baseline -----------------
    # mbar = the linear baseline's mean train-delta (== perturb_mean; see mean_perturbation_delta). The residual
    # arm trains the SAME student on teacher clouds SHIFTED by -mbar; at emission it predicts mbar + G. Energy
    # distance is translation-equivariant, so kd_loss(G, SIM-mbar) == kd_loss(mbar+G, SIM) -- training-time
    # shift and emission-time add-back are consistent, and the student spends its capacity only on the
    # drug-specific residual (the mean is supplied analytically, exactly as the linear baseline does). mbar comes
    # from the REAL train cells and is UNAFFECTED by --null_teacher (which only scrambles the teacher clouds), so
    # --distill_residual --null_teacher is the honest negative control (the mbar add-back is identical; only the
    # residual's knowledge is destroyed).
    mbar = None
    denoise_shift = None    # §corr-teacher {train_drug_idx: (G,) mean-leg shift}; stays None unless denoise_active
    fusion_shift = None     # §fusion {(train_drug_idx, source): (G,) mean-leg shift}; None unless fusion_active
    laplacian_L = None      # §laplacian (G,G) gene co-expression Laplacian; None unless laplacian_active
    lap_train_idx = None    # §laplacian the TRAIN drug indices the Dirichlet penalty fires on; None unless active
    mixup_target = None     # §mixup {train_drug_idx: (G,) teacher mean}; stays None unless mixup_active
    mixup_ctrl_key = None   # §mixup the control pool key a vicinal step draws from (the teacher clouds' eval_plate)
    crd_bank = None         # §genfamily {train_drug_idx: (G,) teacher mean-delta}; stays None unless crd_gamma>0
    dg_train_idx = None     # §crossfield-dg the set of TRAIN drug indices = IRM environments; None unless dg_active
    if args.distill_residual:
        mbar = mean_perturbation_delta(REAL_TRAIN, CTRL, pert_plate, train_perts)
        arms["distilled_residual"] = [(didx[p], x - mbar, "teacher", eval_plate) for p, x in SIM.items()]
        print(f"[residual] mbar = linear-baseline mean train-delta; ||mbar||={float(np.linalg.norm(mbar)):.3f} "
              f"(min {mbar.min():.3f} max {mbar.max():.3f}); emission predicts mbar + student(ctrl,drug)", flush=True)

    # ---- §6gt VISReg SHAPE DISTILLATION: energy-KD + a decoupled Sliced-Wasserstein centered-shape term --------
    # The `distilled_shape` arm distils the SAME teacher clouds as `distilled`, but its trainer adds the shape term
    # (per-arm shape_gamma below). The teacher clouds are IDENTICAL to distilled's -- the shape signal is injected
    # by the LOSS, not the data (contrast the residual arm, which shifts the data). Under --null_teacher the SIM is
    # already scrambled (applied above), so `distilled_shape --null_teacher` is the honest negative control: same
    # centered-shape term against a WRONG teacher cloud -- it must NOT beat linear, else the shape term is a
    # manifold/regulariser, not drug-specific shape knowledge.
    if args.shape_gamma > 0.0:
        arms["distilled_shape"] = tea_clouds
        # `distilled_plus_shape` = the `distilled_plus` cloud set (teacher + real) trained with the SAME decoupled
        # SW shape term as `distilled_shape` -- the VISReg shape-KD WITH the ground-truth task term. It completes
        # the 2x2 {teacher-only, teacher+real} x {energy-KD, +SW-shape}. Gated identically to distilled_shape (added
        # ONLY when shape_gamma>0), so shape_gamma==0 is byte-identical (this arm never appears). The shape signal is
        # injected by the LOSS (the per-arm shape_gamma below), not the data, and its predict/emit path is IDENTICAL
        # to distilled_plus (only the loss adds the shape term). Leak-free: real_clouds are TRAIN perts only (guarded
        # by assert_no_test_leak above, exactly as distilled_plus is).
        arms["distilled_plus_shape"] = tea_clouds + real_clouds
        print(f"[shape] distilled_shape arm: energy-KD + {args.shape_gamma} * SlicedWasserstein(centered student, "
              f"centered teacher), {args.shape_n_proj} projections/step (VISReg-inspired, decoupled from the mean)",
              flush=True)
        print(f"[shape] distilled_plus_shape arm: distilled_plus clouds (teacher + real) + the SAME {args.shape_gamma}"
              f" * SW(centered) shape term -- the shape-KD WITH the ground-truth task term (the 2x2 completion)",
              flush=True)

    # ---- §6gt-v FULL VISReg: energy-KD + shape (SW sketch) + VARIANCE (per-gene std matching) -------------------
    # The `distilled_shapevar` arm distils the SAME teacher clouds as `distilled`, but its loss adds BOTH the SW
    # shape sketch (shape_gamma) AND the mean-decoupled per-gene VARIANCE-matching leg (shape_var_gamma) -- the
    # variance term VISReg pairs with the sketch, which our shape-only arm was missing. When shape_gamma>0 too it
    # runs ALONGSIDE distilled_shape (SW-only), so distilled_shapevar vs distilled_shape isolates the variance leg's
    # contribution (the built-in ablation). Under --null_teacher SIM is already scrambled -> the honest negative
    # control (a null-teacher shapevar arm must NOT beat linear, else the variance term is a regulariser).
    if args.shape_var_gamma > 0.0:
        arms["distilled_shapevar"] = tea_clouds
        print(f"[shapevar] distilled_shapevar arm (FULL VISReg): energy-KD + {args.shape_gamma} * SW(centered) + "
              f"{args.shape_var_gamma} * variance_match (per-gene std, mean-decoupled); {args.shape_n_proj} proj/step",
              flush=True)

    # §wkdf THE PUBLISHED BASELINE (WKD-F, NeurIPS'24). `distilled_wkdf` distils the SAME teacher clouds as
    # `distilled` -- identical data, identical student init, identical sampler, identical best-val criterion --
    # and differs ONLY in the discrepancy: WKD-F's `ratio*MSE(mean) + MSE(std)` (the diagonal-Gaussian W2^2)
    # instead of the energy distance. Run it alongside distilled_shape/distilled_shapevar and the head-to-head
    # "does VISReg beat the published moment-matching KD" question is answered INSIDE ONE RUN, with no
    # cross-run drift. Under --null_teacher SIM is already scrambled -> the same honest negative control.
    if args.wkdf_gamma > 0.0:
        arms["distilled_wkdf"] = tea_clouds
        print(f"[wkdf] distilled_wkdf arm (WKD-F, NeurIPS'24 baseline): loss = {args.wkdf_gamma} * "
              f"({args.wkdf_ratio} * MSE(per-gene mean) + MSE(per-gene std)), eps={args.wkdf_eps}; REPLACES the "
              f"energy KD. Ported from github.com/JiamingLv/WKD::wkd_feature_loss (set_distill/wkd_baseline.py).",
              flush=True)
        # §6gz-papertable distilled_plus_wkdf = the SUPERVISION-MATCHED counterpart of distilled_plus_shape (dps):
        # the distilled_plus cloud set (teacher + real) trained with the SAME WKD-F feature loss as distilled_wkdf
        # (the per-arm wkdf_gamma is set in arm_leg_weights, which maps BOTH distilled_wkdf and distilled_plus_wkdf
        # to args.wkdf_gamma). It is the fair top-right cell of the 2x2 {teacher-only, teacher+real} x {WKD-F,
        # shape}: WKD-F given the SAME ground-truth label dps has, so dps-vs-WKD-F is compared at a MATCHED
        # supervision level. Gated identically to distilled_wkdf (added ONLY when wkdf_gamma>0), so wkdf_gamma==0 is
        # byte-identical (this arm never appears). Its predict/emit path is IDENTICAL to distilled_plus; only the
        # loss uses the WKD-F discrepancy. Leak-free: real_clouds are TRAIN perts only (guarded by the single
        # assert_no_test_leak(train_perts, ...) above, exactly as distilled_plus / distilled_plus_shape are).
        arms["distilled_plus_wkdf"] = tea_clouds + real_clouds
        print(f"[wkdf] distilled_plus_wkdf arm (§6gz-papertable, the dps supervision-matched WKD-F): distilled_plus"
              f" clouds (teacher + real) + the SAME WKD-F loss -- the WKD-F feature-KD WITH the ground-truth task "
              f"term (fills the 2x2's top-right cell so dps vs WKD-F is a MATCHED-supervision comparison)",
              flush=True)
        # §6gz-wkdf-battery THE ROBUST-HUBER ARMS. `distilled_huberwkdf` and `distilled_plus_huberwkdf` reuse the
        # SAME clouds as distilled_wkdf / distilled_plus_wkdf respectively (teacher-only / teacher+real), so they
        # are paired to the WKD-F bars in ONE run; only the LOSS differs (arm_leg_weights hands them huber_gamma>0,
        # which switches the mean leg MSE->Huber). Gated on args.huber_gamma>0 (which itself requires wkdf_gamma>0,
        # asserted above), so huber_gamma==0 leaves the arms dict byte-identical (they never appear). Leak-free:
        # distilled_plus_huberwkdf's real_clouds are TRAIN perts only, the SAME guarded set distilled_plus_wkdf uses.
        if args.huber_gamma > 0.0:
            arms["distilled_huberwkdf"] = tea_clouds
            arms["distilled_plus_huberwkdf"] = tea_clouds + real_clouds
            print(f"[huber] distilled_huberwkdf + distilled_plus_huberwkdf arms (§6gz-wkdf-battery): the WKD-F base "
                  f"({args.wkdf_gamma} * ({args.wkdf_ratio} * mean + std)) with the MSE mean leg REPLACED by a "
                  f"robust Huber (delta_h = the {args.huber_delta}-quantile of |mu_s-mu_t|, calibrated per batch). "
                  f"Paired to distilled_wkdf/distilled_plus_wkdf in this run; only MSE(mean)->Huber(mean) differs. "
                  f"The single null-passing loss-side candidate from the 10-arm CPU screen.", flush=True)
        # §corr-teacher THE CORRELATION-CONSISTENT (DENOISED) TEACHER ARMS (design/correlation_consistent_teacher.md;
        # §corr-teacher-GATE). `distilled_wkdf_denoise` (teacher-only, bar distilled_wkdf) and
        # `distilled_plus_wkdf_denoise` (teacher+REAL train, THE headline bar distilled_plus_wkdf 0.884) reuse the
        # SAME clouds as distilled_wkdf / distilled_plus_wkdf respectively, so they are PAIRED to the raw WKD-F bars
        # in ONE run; only the mean-leg TARGET differs (raw -> optimally low-rank denoised). Gated on
        # denoise_active(args) (rank>0 or mode=gd), which itself is inert by default AND requires wkdf_gamma>0 (this
        # block), so OFF leaves the arms dict byte-identical (they never appear). FIREWALL: the SVD is fit on the
        # TRAIN perts present in SIM ONLY, and the shift map (asserted disjoint from the eval perts) is applied to
        # TRAIN-pert TEACHER clouds only -- distilled_plus_wkdf_denoise's real_clouds are TRAIN perts only, untouched.
        if denoise_active(args):
            assert_denoise_targets_train_only(train_perts, split, "the teacher-denoise SVD input perts")
            dn_perts = [p for p in train_perts if p in SIM]     # TRAIN perts WITH a teacher cloud (SVD rows)
            denoise_shift, _dn_receipt = build_denoise_shift(
                SIM, CTRL[eval_plate], dn_perts, didx, args.teacher_denoise_mode, args.teacher_denoise_rank)
            assert_denoise_index_disjoint_eval(denoise_shift.keys(), {didx[p] for p in eval_perts},
                                               "the teacher-denoise shift map")
            arms["distilled_wkdf_denoise"] = tea_clouds
            arms["distilled_plus_wkdf_denoise"] = tea_clouds + real_clouds
            print(f"[denoise] distilled_wkdf_denoise + distilled_plus_wkdf_denoise arms (§corr-teacher): the WKD-F "
                  f"base with the MEAN leg distilled to the OPTIMALLY DENOISED teacher delta ({_dn_receipt}) over "
                  f"{len(dn_perts)} TRAIN perts (std leg UNCHANGED). Paired to distilled_wkdf/distilled_plus_wkdf; "
                  f"only the mean target differs (raw vs denoised). SVD fit TRAIN-only; shift NOT applied at "
                  f"inference. {len(denoise_shift)} shift rows (empty => inert/byte-identical).", flush=True)

        # §fusion THE BIAS-AWARE TEACHER+REAL FUSION ARM (design/bias_aware_fusion.md; §fusion-GATE PASSED for
        # ba_dn). `distilled_plus_wkdf_fused` reuses the SAME clouds as distilled_plus_wkdf (teacher + REAL train),
        # so it is PAIRED to the raw dps bar in ONE run; only the MEAN leg differs -- BOTH the teacher and the real
        # TRAIN-pert clouds are redirected from the raw cell-count pool to the SHARED bias-variance-aware fused
        # mu_hat (the std legs are UNCHANGED). Gated on fusion_active(args) (--fusion_mode != off), itself inert by
        # default AND requires wkdf_gamma>0 (this block), so OFF leaves the arms dict byte-identical (it never
        # appears). FIREWALL: mu_hat is built from the TRAIN-pert real cells ONLY, and the shift map (asserted
        # disjoint from the eval perts) is applied to TRAIN-pert clouds only -- eval/val perts never enter the fusion
        # and the shift is NOT applied at inference. Mutually exclusive with the denoise arms in practice (a run
        # sets one or the other), but the two shift maps are independent so both can be built without conflict.
        if fusion_active(args):
            assert_fusion_targets_train_only(train_perts, split, "the teacher+real fusion input perts")
            fus_perts = [p for p in train_perts if p in SIM and p in REAL_TRAIN]   # TRAIN perts with BOTH sources
            ctrl_by_pert = {p: CTRL[pert_plate[p]].mean(axis=0) for p in fus_perts}  # own-plate control (ba_dn delta)
            # §fusion NULL (--fusion_scramble): the fused mu_hat for pert p is built from a WRONG pert's real cells
            # (teacher stays with p). TRAIN-perts-only (the permutation is WITHIN fus_perts), so the firewall holds.
            real_for_target = None
            if args.fusion_scramble:
                _perm = np.random.default_rng(args.seed).permutation(len(fus_perts))
                real_for_target = {fus_perts[i]: REAL_TRAIN[fus_perts[_perm[i]]] for i in range(len(fus_perts))}
            fusion_shift, _fus_receipt = build_fusion_shift(
                SIM, REAL_TRAIN, ctrl_by_pert, fus_perts, didx, args.fusion_mode, real_for_target=real_for_target)
            assert_fusion_index_disjoint_eval(fusion_shift.keys(), {didx[p] for p in eval_perts},
                                              "the teacher+real fusion shift map")
            arms["distilled_plus_wkdf_fused"] = tea_clouds + real_clouds
            print(f"[fusion] distilled_plus_wkdf_fused arm (§fusion): the distilled_plus_wkdf WKD-F base with BOTH "
                  f"the teacher AND real TRAIN-pert clouds' MEAN legs redirected to the bias-aware fused mu_hat "
                  f"({_fus_receipt}{' [SCRAMBLED-REAL NULL]' if args.fusion_scramble else ''}) over "
                  f"{len(fus_perts)} TRAIN perts (std legs UNCHANGED). Paired to "
                  f"distilled_plus_wkdf; only the mean target differs (raw count-pool vs fused). Fusion built "
                  f"TRAIN-only; shift NOT applied at inference. {len(fusion_shift)} shift rows "
                  f"(empty => inert/byte-identical).", flush=True)

        # §laplacian THE GENE-MANIFOLD GRAPH-LAPLACIAN ARM (design/gene_manifold_laplacian.md; §laplacian-GATE
        # PASSED). `distilled_plus_wkdf_lap` reuses the SAME clouds as distilled_plus_wkdf (teacher + REAL train),
        # so it is PAIRED to the raw dps bar in ONE run; the loss is IDENTICAL (same WKD-F base, same raw count-pool
        # MEAN target -- NO target change) PLUS a Dirichlet-energy regularizer `laplacian_gamma * delta^T L delta` on
        # the student's per-pert mean-delta. Gated on laplacian_active(args) (--laplacian_gamma>0), itself inert by
        # default AND requiring wkdf_gamma>0 (this block), so OFF leaves the arms dict byte-identical (it never
        # appears). FIREWALL: L is built from the CONTROL+TRAIN cells ONLY (assert_laplacian_graph_train_only), and
        # the penalty fires on TRAIN drug indices only (assert_laplacian_index_disjoint_eval) -- eval/val perts and
        # eval cells never enter L, and the penalty is NOT applied at inference (only inside the training loop).
        # Mutually exclusive with the fusion/denoise arms in practice (a run sets one), but independent so all can
        # coexist. This is FUNCTION-SPACE regularization (a prior on the student's OUTPUT), not a target change.
        if laplacian_active(args):
            assert_laplacian_graph_train_only(train_perts, split, "the gene-graph Laplacian cell source")
            graph_perts = [p for p in train_perts if p in REAL_TRAIN]      # TRAIN perts with real cells (graph rows)
            graph_plates = sorted({pert_plate[p] for p in graph_perts})    # the plates those TRAIN perts live on
            lap_scramble_seed = (args.seed + 90_210) if args.laplacian_scramble else None   # gene-permuted-graph NULL
            laplacian_L, _lap_receipt = build_gene_laplacian(
                REAL_TRAIN, {pl: CTRL[pl] for pl in graph_plates}, graph_perts,
                args.laplacian_k, bool(args.laplacian_normalized), scramble_seed=lap_scramble_seed)
            lap_train_idx = {didx[p] for p in graph_perts}
            assert_laplacian_index_disjoint_eval(lap_train_idx, {didx[p] for p in eval_perts},
                                                 "the Laplacian-penalty train-pert set")
            arms["distilled_plus_wkdf_lap"] = tea_clouds + real_clouds
            print(f"[laplacian] distilled_plus_wkdf_lap arm (§laplacian): the distilled_plus_wkdf WKD-F base PLUS "
                  f"{args.laplacian_gamma} * delta^T L delta (graph Dirichlet energy of the student's mean-delta; "
                  f"{_lap_receipt}) on {len(lap_train_idx)} TRAIN perts. Paired to distilled_plus_wkdf; the loss "
                  f"differs ONLY by the added regularizer (same clouds, same WKD-F base + std leg, NO target change). "
                  f"L built from CONTROL+TRAIN cells only; penalty NOT applied at inference.", flush=True)

        # §genfrontier THE GENERALIZATION-FRONTIER FAMILY (design/generalization_frontier.md). Each arm reuses the
        # SAME clouds as distilled_plus_wkdf (teacher + REAL train), so it is PAIRED to the raw dps bar in ONE run;
        # the loss/target/clouds are IDENTICAL and ONLY the OPTIMIZATION GEOMETRY differs (arm_genfrontier_dispatch
        # forwards the optimizer kwargs; the loss legs are exactly dps's). Gated on genfrontier_active(args), itself
        # inert by default AND inside this wkdf_gamma>0 block, so OFF leaves the arms dict byte-identical (none
        # appears). There is NO firewall surface: these arms touch NO target and NO extra data -- they only change
        # HOW the SAME dps objective is minimised, so they cannot leak a held-out pert. The sam family requires the
        # pure WKD-F base (guarded in the trainer). NOT applied at inference: the student is just a set of weights.
        if genfrontier_active(args):
            if args.swa_frac > 0.0:
                arms["distilled_plus_wkdf_swa"] = tea_clouds + real_clouds
                print(f"[genfrontier] distilled_plus_wkdf_swa arm: the dps WKD-F base, RETURNING the SWA average of "
                      f"the last {args.swa_frac:g} of the eval-step iterates iff it beats best-val on pearson_delta "
                      f"(never worse than dps). Paired to distilled_plus_wkdf; ONLY the optimization geometry "
                      f"differs (flat-minima weight averaging).", flush=True)
            if args.ema_select and args.ema_decay > 0.0:
                arms["distilled_plus_wkdf_ema"] = tea_clouds + real_clouds
                print(f"[genfrontier] distilled_plus_wkdf_ema arm: the dps WKD-F base, RETURNING the val-best EMA-of-"
                      f"weights shadow (decay {args.ema_decay}) iff it beats best-val (never worse than dps). Paired "
                      f"to distilled_plus_wkdf; ONLY the optimization geometry differs (EMA/Mean-Teacher).", flush=True)
            if args.sam_rho > 0.0:
                _gf_sam_arm = "distilled_plus_wkdf_fishersam" if args.sam_fisher else "distilled_plus_wkdf_sam"
                arms[_gf_sam_arm] = tea_clouds + real_clouds
                print(f"[genfrontier] {_gf_sam_arm} arm ({'Fisher-SAM, diagonal-Fisher preconditioned' if args.sam_fisher else 'Euclidean SAM'}"
                      f"{', RANDOM-DIRECTION NULL' if args.sam_random else ''}): the dps WKD-F base optimised with an "
                      f"ascent step rho={args.sam_rho} then the gradient THERE (flat minima). Paired to "
                      f"distilled_plus_wkdf; ONLY the optimization geometry differs.", flush=True)

        # §mixup PERTURBATION-MIXUP VICINAL DISTILLATION (design/pert_mixup_wkdf.md). `distilled_plus_wkdf_mixup`
        # reuses the SAME clouds as distilled_plus_wkdf (teacher + REAL train), so it is PAIRED to the raw dps bar in
        # ONE run; its NORMAL steps ARE dps (same loss/target/clouds/std leg), and a FRACTION (--mixup_frac) are
        # VICINAL: a mixed drug-conditioning d_mix=lam*e_p+(1-lam)*e_q of two TRAIN perts matched to the interpolated
        # teacher mean lam*mu_p+(1-lam)*mu_q under the SAME WKD-F mean leg. Gated on mixup_active(args) AND inside
        # this wkdf_gamma>0 block, so OFF leaves the arms dict byte-identical (the arm never appears, no mixup step
        # fires). It REUSES the dps arm's own teacher clouds (SIM) for the interpolated targets -- NO new teacher
        # forward. FIREWALL: the targets/pairs are TRAIN perts only (assert_mixup_targets_train_only), and the dict
        # handed to the trainer carries TRAIN drug indices only (assert_mixup_index_disjoint_eval); a vicinal step
        # samples p,q (and the scramble null's r) from those keys ONLY, and mixup is NOT applied at inference. The
        # vicinal control batch is the teacher clouds' shared eval_plate pool (the pool mu_p,mu_q are deltas of), so
        # matching the interpolated ABSOLUTE mean equals matching the interpolated DELTA (the shared ctrl cancels).
        if mixup_active(args):
            assert_mixup_targets_train_only(train_perts, split, "the perturbation-mixup vicinal targets")
            mixup_target = build_mixup_targets(SIM, train_perts, didx)
            assert_mixup_index_disjoint_eval(mixup_target.keys(), {didx[p] for p in eval_perts},
                                             "the perturbation-mixup target dict")
            mixup_ctrl_key = eval_plate
            arms["distilled_plus_wkdf_mixup"] = tea_clouds + real_clouds
            print(f"[mixup] distilled_plus_wkdf_mixup arm (§mixup): the dps WKD-F base with {args.mixup_frac:g} of "
                  f"steps VICINAL -- mixed conditioning of two of {len(mixup_target)} TRAIN perts (lam~Beta("
                  f"{args.mixup_beta:g},{args.mixup_beta:g})) matched to the interpolated teacher mean under the SAME "
                  f"WKD-F mean leg (std leg unchanged{', SHUFFLED-TARGET NULL' if args.mixup_scramble else ''}). "
                  f"Paired to distilled_plus_wkdf; targets FIREWALL-verified disjoint from the {len(eval_perts)} eval "
                  f"perts; NOT applied at inference.", flush=True)

        # §genfamily THE BOLDER GENERALIZATION-METHOD FAMILY v2 (design/generalization_family_v2.md). Each arm
        # reuses the SAME clouds as distilled_plus_wkdf (teacher + REAL train), so it is PAIRED to the raw dps bar
        # in ONE run; the loss/target/clouds are IDENTICAL and ONLY an added optimizer (asam/gsam/stack) or loss
        # regularizer (rdrop/vicreg/rkd/crd) differs. Gated on genfamily_active(args), itself inert by default AND
        # inside this wkdf_gamma>0 block, so OFF leaves the arms dict byte-identical (none appears). The sharpness
        # arms need the pure WKD-F base (guarded in the trainer). rdrop/vicreg read NO target/data (self-consistency
        # / own-rep) -- no firewall surface; rkd reuses the SAME tgt the base distils -- no new data; crd's contrast
        # BANK is TRAIN perts only (asserted here, disjoint from eval), and fires only on a TRAIN-pert step.
        if genfamily_active(args):
            if args.asam_rho > 0.0:
                arms["distilled_plus_wkdf_asam"] = tea_clouds + real_clouds
                print(f"[genfamily] distilled_plus_wkdf_asam arm (ASAM, Kwon ICML'21): the dps WKD-F base with an "
                      f"ADAPTIVE scale-invariant sharpness ascent rho={args.asam_rho}. Paired to distilled_plus_wkdf; "
                      f"ONLY the optimization geometry differs.", flush=True)
            if args.gsam_alpha > 0.0:
                arms["distilled_plus_wkdf_gsam"] = tea_clouds + real_clouds
                print(f"[genfamily] distilled_plus_wkdf_gsam arm (GSAM, Zhuang ICLR'22): the dps WKD-F base with "
                      f"surrogate-gap minimisation (ascent rho={args.sam_rho}, alpha={args.gsam_alpha}). Paired to "
                      f"distilled_plus_wkdf; ONLY the optimization geometry differs.", flush=True)
            if genfamily_stack_active(args):
                arms["distilled_plus_wkdf_fishersam_swa"] = tea_clouds + real_clouds
                print(f"[genfamily] distilled_plus_wkdf_fishersam_swa arm (STACK): Fisher-SAM ascent (rho="
                      f"{args.sam_rho}) STACKED with SWA tail-averaging (frac {args.swa_frac}). Paired to "
                      f"distilled_plus_wkdf; ONLY the optimization geometry differs (compounded flat minima).", flush=True)
            if args.rdrop_lambda > 0.0:
                arms["distilled_plus_wkdf_rdrop"] = tea_clouds + real_clouds
                print(f"[genfamily] distilled_plus_wkdf_rdrop arm (R-Drop, Liang NeurIPS'21): the dps WKD-F base PLUS "
                      f"{args.rdrop_lambda} * mean-delta MSE between two stochastic forwards (blur-noise views). "
                      f"Paired to distilled_plus_wkdf; NO target read (self-consistency), NOT applied at inference.", flush=True)
            if args.vicreg_gamma > 0.0:
                arms["distilled_plus_wkdf_vicreg"] = tea_clouds + real_clouds
                print(f"[genfamily] distilled_plus_wkdf_vicreg arm (VICReg, Bardes ICLR'22): the dps WKD-F base PLUS "
                      f"{args.vicreg_gamma} * (variance+covariance) decorrelation on the student hidden rep. Paired "
                      f"to distilled_plus_wkdf; reads only the student's own activations (no leak surface).", flush=True)
            if args.rkd_gamma > 0.0:
                arms["distilled_plus_wkdf_rkd"] = tea_clouds + real_clouds
                print(f"[genfamily] distilled_plus_wkdf_rkd arm (RKD, Park CVPR'19): the dps WKD-F base PLUS "
                      f"{args.rkd_gamma} * pairwise gene-distance-structure MSE (S={args.rkd_n_genes} genes/step). "
                      f"Paired to distilled_plus_wkdf; reuses the SAME teacher/real target the base distils.", flush=True)
            if args.crd_gamma > 0.0:
                assert_mixup_targets_train_only(train_perts, split, "the contrastive-KD (CRD) teacher-delta bank")
                _crd_ctrl = CTRL[eval_plate].mean(axis=0)
                crd_bank = {didx[p]: (SIM[p].mean(axis=0) - _crd_ctrl).astype(np.float32) for p in train_perts}
                assert_mixup_index_disjoint_eval(crd_bank.keys(), {didx[p] for p in eval_perts},
                                                 "the contrastive-KD (CRD) teacher-delta bank")
                arms["distilled_plus_wkdf_crd"] = tea_clouds + real_clouds
                print(f"[genfamily] distilled_plus_wkdf_crd arm (CRD, Tian ICLR'20): the dps WKD-F base PLUS "
                      f"{args.crd_gamma} * InfoNCE (tau={args.crd_tau}) over {len(crd_bank)} TRAIN-pert teacher deltas "
                      f"(contrast set FIREWALL-verified disjoint from the {len(eval_perts)} eval perts). Paired to "
                      f"distilled_plus_wkdf; fires only on TRAIN-pert steps; NOT applied at inference.", flush=True)
            if args.logit_std:
                arms["distilled_plus_wkdf_std"] = tea_clouds + real_clouds
                print(f"[genfamily] distilled_plus_wkdf_std arm (LOGIT-STANDARDIZATION, Sun CVPR'24): the dps WKD-F "
                      f"base with the MEAN leg replaced by the per-pert Z-SCORED mean-delta match (tau={args.std_tau}); "
                      f"std leg unchanged. This is the metric-shaped/correlation loss, now TRAINED-TO-FULL (the prior "
                      f"refutation was a CPU screen only). Paired to distilled_plus_wkdf.", flush=True)
            # §beyondw the two beyond-Wasserstein cloud-distance arms: the dps WKD-F base PLUS an entropic-OT
            # (Sinkhorn, geomloss) OR a characteristic-kernel MMD leg on the ACTUAL clouds (not the diagonal-Gaussian
            # truncation). Each PAIRED to distilled_plus_wkdf in ONE run; knobs CALIBRATED on val. Mechanistic prior
            # (design/beat_wkdf_loss.md): TIE-or-LOSE for a first-moment cross-gene metric.
            if args.sinkhorn_gamma > 0.0:
                arms["distilled_plus_wkdf_sinkhorn"] = tea_clouds + real_clouds
                print(f"[genfamily] distilled_plus_wkdf_sinkhorn arm (Sinkhorn divergence, Feydy AISTATS'19, via "
                      f"OFFICIAL geomloss): the dps WKD-F base PLUS {args.sinkhorn_gamma} * S_blur(blur="
                      f"{args.sinkhorn_blur}) entropic OT between the actual student/teacher clouds. Paired to "
                      f"distilled_plus_wkdf; ONLY the added leg differs.", flush=True)
            if args.ccc_gamma > 0.0 or args.dnorm_gamma > 0.0:
                arms["distilled_plus_wkdf_ccc"] = tea_clouds + real_clouds
                # LEG-SHARE RECEIPT (audit 2026-07-28). WKD-F's legs are gene SUMS over G=2000 while the CCC /
                # norm-ratio / correlation legs are bounded in [0,2], so a naive gamma can be numerically
                # invisible -- AND the base's magnitude falls ~2 orders of magnitude from init to convergence, so
                # NO fixed gamma holds a constant share. Measured parity gamma is O(1)-O(10) near convergence but
                # O(10^3) at init. Calibrate on val; do not copy gamma=1.0 from the beyondw launchers.
                print(f"[genfamily] distilled_plus_wkdf_ccc arm (Lin concordance CCC = rho * C_b, + anti-collapse "
                      f"norm ratio; X-Cell bioRxiv 10.64898/2026.03.18.712807): the dps WKD-F base PLUS "
                      f"{args.ccc_gamma} * (1 - CCC_genes(student delta, teacher delta)) + {args.dnorm_gamma} * "
                      f"(1 - ||d_s||/||d_t||)^2. Paired to distilled_plus_wkdf; ONLY the added legs differ.",
                      flush=True)
            if args.metric_align_gamma > 0.0:
                arms["distilled_plus_wkdf_metalign"] = tea_clouds + real_clouds
                print(f"[genfamily] distilled_plus_wkdf_metalign arm (metric-aligned cross-gene delta correlation; "
                      f"mechanism = DIST, Huang NeurIPS'22, specialised to the mean-delta): the dps WKD-F base PLUS "
                      f"{args.metric_align_gamma} * (1 - corr_genes(student delta, teacher delta)). Paired to "
                      f"distilled_plus_wkdf; ONLY the added leg differs.", flush=True)
            if args.mmd_gamma > 0.0:
                arms["distilled_plus_wkdf_mmd"] = tea_clouds + real_clouds
                print(f"[genfamily] distilled_plus_wkdf_mmd arm (MMD, Gretton JMLR'12): the dps WKD-F base PLUS "
                      f"{args.mmd_gamma} * unbiased MMD^2 with a multi-scale RBF kernel (median heuristic x "
                      f"{args.mmd_bw_scale}) between the actual student/teacher clouds. Paired to distilled_plus_wkdf; "
                      f"ONLY the added leg differs.", flush=True)

        # §crossfield-dg THE DOMAIN-GENERALIZATION / INVARIANCE ARM (design/crossfield_dg_flow.md). Reuses the SAME
        # clouds as distilled_plus_wkdf (teacher + REAL train), so it is PAIRED to the raw dps bar in ONE run; the
        # loss/target/clouds are IDENTICAL and ONLY an added IRMv1 inter-pert invariance penalty differs. Gated on
        # dg_active(args), itself inert by default AND inside this wkdf_gamma>0 block, so OFF leaves the arms dict
        # byte-identical. FIREWALL: the invariance ENVIRONMENTS are the TRAIN perts ONLY -- asserted train-only
        # (assert_mixup_targets_train_only, reused) and eval-disjoint on the ACTUAL drug indices handed to the
        # trainer (assert_mixup_index_disjoint_eval, reused); the trainer's second line keeps dg_pool to TRAIN-pert
        # teacher clouds only. NOT applied at inference (a hard one-hot forward is).
        if dg_active(args):
            assert_mixup_targets_train_only(train_perts, split, "the domain-generalization (IRM) invariance environments")
            dg_train_idx = {didx[p] for p in train_perts}
            assert_mixup_index_disjoint_eval(dg_train_idx, {didx[p] for p in eval_perts},
                                             "the domain-generalization (IRM) invariance environments")
            arms["distilled_plus_wkdf_dg"] = tea_clouds + real_clouds
            print(f"[crossfield-dg] distilled_plus_wkdf_dg arm (IRMv1, Arjovsky'19): the dps WKD-F base PLUS "
                  f"{args.dg_lambda} * IRM inter-pert invariance penalty over groups of {args.dg_group} TRAIN perts "
                  f"({len(dg_train_idx)} environments FIREWALL-verified disjoint from the {len(eval_perts)} eval perts"
                  f"{', SCRAMBLED-PERT-GROUPING NULL' if args.dg_scramble else ''}). Paired to distilled_plus_wkdf; "
                  f"NOT applied at inference.", flush=True)

    # ---- §6gz-verifiable-reward THE VERIFIABLE-REWARD ARM (design/verifiable_reward.md) ---------------------------
    # `distilled_reward` = the `distilled_plus_wkdf` BASE (WKD-F loss on teacher+REAL train clouds -- the NEW SOTA
    # arm, §6gz-papertable: 0.879, ABOVE the teacher 0.848) PLUS a differentiable VERIFIABLE-REWARD leg
    # `reward_gamma * (1 - pearson_delta(student mean-delta, REAL-TRAIN mean-delta))` -- i.e. directly optimise the
    # EVAL METRIC (cell-eval's affine-invariant pearson_delta) against real TRAIN-pert cells. WHY IT COULD ADD OVER
    # the base: WKD-F matches ABSOLUTE per-gene moments; pearson_delta is affine-INVARIANT, so the reward can supply
    # the metric-relevant cross-gene correlation the moment matcher does not directly target. `reward_delta` is the
    # REAL mean-delta of each TRAIN pert (perturbed minus its OWN-plate control mean -- the biologically clean
    # within-plate delta, NOT eval-plate which reintroduces the 6dt plate offset), the SAME real cells `distilled_plus`
    # already uses. THE FIREWALL (make-or-break): the reward targets are TRAIN perts, provably DISJOINT from the 70
    # held-out eval/plate10 TEST perts (assert_reward_targets_train_only), and the dict handed to the trainer carries
    # TRAIN drug indices ONLY (assert_reward_delta_disjoint_eval) -- so a step on a held-out (teacher) cloud gets NO
    # reward and the reward never reads a held-out pert's real cells. Differentiable, so no RL rollout (the true-RL
    # generate->cell-eval->GRPO variant is the paper-§future form, design/verifiable_reward.md). Requires
    # --wkdf_gamma > 0 (the base). --reward_scramble is the NULL control (below).
    reward_delta = None
    if args.reward_gamma > 0.0:
        if args.wkdf_gamma <= 0.0:
            raise SystemExit("--reward_gamma > 0 needs --wkdf_gamma > 0: the verifiable-reward arm IS the "
                             "distilled_plus_wkdf base (WKD-F on teacher+real) plus the real-cell reward leg. Without "
                             "the WKD-F base it would be a reward-only arm, which is not the arm the design registers.")
        assert_reward_targets_train_only(train_perts, split, "the verifiable-reward real-cell reward targets")
        reward_delta = {didx[p]: (REAL_TRAIN[p].mean(axis=0) - CTRL[pert_plate[p]].mean(axis=0)).astype(np.float32)
                        for p in train_perts}
        # §6gz-verifiable-reward NULL-REWARD CONTROL (--reward_scramble): permute which TRAIN pert's real delta
        # supervises each TRAIN drug index. The marginal set of real deltas is IDENTICAL, but the drug<->delta pairing
        # is broken, so a gain that SURVIVES this is shared structure / a regulariser, NOT per-pert real-cell
        # knowledge (the make-or-break control). Still TRAIN-perts-only, so the firewall is untouched. Off by default.
        if args.reward_scramble:
            _keys = sorted(reward_delta)
            _perm = np.random.default_rng(args.seed).permutation(len(_keys))
            reward_delta = {_keys[i]: reward_delta[_keys[_perm[i]]] for i in range(len(_keys))}
        assert_reward_delta_disjoint_eval(reward_delta.keys(), {didx[p] for p in eval_perts},
                                          "the verifiable-reward reward_delta dict")
        # BASE = distilled_plus_wkdf: teacher + REAL train clouds (WKD-F loss), the 0.879 SOTA arm. The reward leg
        # applies on TRAIN drug indices only, whether the sampled cloud is a teacher or a real train cloud (both are
        # keyed by their own-plate control in tea_clouds/real_clouds), so it is leak-free either way.
        arms["distilled_reward"] = tea_clouds + real_clouds
        _rn = np.mean([float(np.linalg.norm(v)) for v in reward_delta.values()])
        print(f"[reward] distilled_reward arm (§6gz-verifiable-reward): base = distilled_plus_wkdf "
              f"({args.wkdf_gamma} * WKD-F(mean,std) on {len(tea_clouds)} teacher + {len(real_clouds)} REAL train "
              f"clouds) + {args.reward_gamma} * (1 - pearson_delta(student delta, REAL-TRAIN delta"
              f"{' [SCRAMBLED NULL]' if args.reward_scramble else ''})); reward targets = "
              f"{len(reward_delta)} TRAIN perts (own-plate real deltas, mean||delta||={_rn:.3f}), FIREWALL-verified "
              f"disjoint from the {len(eval_perts)} eval perts. gamma is gradient-share-calibrated "
              f"(0.0219 * ||grad wkdf||/||grad reward||; see branchA_screen.py).", flush=True)

    # ---- §6gz-featalign THE FEATURE-LAYER-ALIGNMENT (FitNets) ARM (design/feature_align_and_ensemble.md §AXIS-1) --
    # `distilled_featalign` distils the SAME teacher clouds as `distilled`/`distilled_wkdf` (WKD-F base, the strong
    # anchor) and ADDS a FitNets hint `feat_gamma * MSE(feat_proj(h_student), h_teacher)`. `teacher_model` is the
    # RELEASED fewshot STATE teacher (`set_distill/state_teacher.py`), and h_teacher is its backbone
    # `_token_features` read LIVE in the trainer for the SAME control batch + drug fed to the student, so the two
    # features are the SAME representation at the SAME layer. THE FIREWALL (make-or-break): the teacher-pert-index
    # is built for TRAIN perts ONLY, provably DISJOINT from the 70 held-out eval/plate10 TEST perts
    # (assert_featalign_targets_train_only), and the map handed to the trainer carries TRAIN drug indices ONLY
    # (assert_featalign_index_disjoint_eval) -- so a transductive EVAL-pert teacher cloud gets NO feature loss and
    # the teacher feature is never read for a held-out pert. Requires --wkdf_gamma > 0 (the base). The loader is
    # imported here (not at module top) so the state package stays off the CPU-test import path. BEFORE training we
    # RE-DERIVE the teacher's own predictions with our forward and assert they reproduce the released sim mean-delta
    # (validate_reproduces_sim) -- proof the pert one-hot encoding is correct and the extracted feature is real, not
    # a mis-encoded random vector (the exact bug make_state_arm_from_ckpt.py warns about).
    teacher_model = None
    teacher_pert_index = None
    if args.feat_gamma > 0.0:
        if args.wkdf_gamma <= 0.0:
            raise SystemExit("--feat_gamma > 0 needs --wkdf_gamma > 0: the feature-align arm IS the WKD-F base "
                             "(the strong anchor) plus the FitNets feature leg. Without the WKD-F base it would be "
                             "a feature-only arm, which is not the arm the design pre-registers.")
        assert_featalign_targets_train_only(train_perts, split, "the feature-align teacher-feature targets")
        import state_teacher as _ST                          # lazy: keeps the state package off CPU-test imports
        teacher_model = _ST.load_fewshot_teacher(device=str(device))
        pert_index_name = _ST.load_pert_index()              # {drugname_drugconc: teacher one-hot idx}
        missing_slots = [p for p in train_perts if p not in pert_index_name]
        if missing_slots:
            raise SystemExit(f"--feat_gamma: {len(missing_slots)} train pert(s) absent from the teacher's fewshot "
                             f"pert map (e.g. {missing_slots[:2]}) -- cannot read their teacher feature. Refusing.")
        # END-TO-END ENCODING CHECK: reproduce the released sim mean-delta on a few train perts (gsel already the
        # identity at dim>=2000; the teacher runs in full 2000-d, so pass the m7 gsel to score in the sim's genes).
        # BOTH the teacher-output delta and the sim delta are referenced to the SAME full eval-plate control mean, so
        # the correlation reflects the prediction, not a control-subset mismatch.
        _ctrl_full = getX(ctrl_rows[eval_plate])             # full 2000-d controls the teacher conditions on
        _sim_delta = {p: SIM[p].mean(axis=0) - _ctrl_full[:, gsel].mean(axis=0) for p in train_perts if p in SIM}
        _chk = [p for p in train_perts if p in _sim_delta][:8]
        _mc = _ST.validate_reproduces_sim(teacher_model, pert_index_name, _ctrl_full, _sim_delta, _chk,
                                          str(device), gene_sel=gsel, min_corr=0.85)
        teacher_pert_index = {didx[p]: pert_index_name[p] for p in train_perts}
        # §6gz-featalign NULL-FEATURE CONTROL (--featalign_scramble): permute which TRAIN pert's teacher feature
        # supervises each TRAIN drug index. The marginal set of teacher features is IDENTICAL, but the drug<->feature
        # pairing is broken, so a gain that SURVIVES this is shared structure / a regulariser, NOT per-pert
        # teacher-feature knowledge. Still TRAIN-perts-only, so the firewall is untouched. Off by default.
        if args.featalign_scramble:
            _keys = sorted(teacher_pert_index)
            _vals = [teacher_pert_index[k] for k in _keys]
            _perm = np.random.default_rng(args.seed).permutation(len(_keys))
            teacher_pert_index = {_keys[i]: _vals[_perm[i]] for i in range(len(_keys))}
        assert_featalign_index_disjoint_eval(teacher_pert_index.keys(), {didx[p] for p in eval_perts},
                                             "the feature-align teacher-pert-index")
        arms["distilled_featalign"] = tea_clouds
        print(f"[featalign] distilled_featalign arm (§6gz-featalign): loss = {args.wkdf_gamma} * WKD-F(mean,std) + "
              f"{args.feat_gamma} * MSE(project(student feat), teacher _token_features"
              f"{' [SCRAMBLED NULL]' if args.featalign_scramble else ''}); teacher-feature targets = "
              f"{len(teacher_pert_index)} TRAIN perts, FIREWALL-verified disjoint from the {len(eval_perts)} eval "
              f"perts; teacher forward reproduces the released sim mean-delta at across-gene corr={_mc:.3f} "
              f"(>=0.85 gate). gamma is gradient-share-calibrated (see _featalign_screen.py).", flush=True)

    # ---- §6gz-COMBINED: WKD-F's moment legs COMPLETED by the sliced-Wasserstein shape residual -----------------
    # `distilled_wkdf_shape` distils the SAME teacher clouds as `distilled`/`distilled_wkdf`/`distilled_shape`,
    # with the same student init, sampler, control pools, best-val criterion and cell-eval export -- and its loss
    # is `wkdf_gamma * WKD-F + wkdf_shape_gamma * SW(shape)`. WHY THIS IS NOT AN AD-HOC SUM: per projection the 1-D
    # W2^2 splits EXACTLY into (dmean)^2 + (dstd)^2 + a quantile-SHAPE residual; WKD-F fits the first two under a
    # DIAGONAL-Gaussian model and DISCARDS the third, which is precisely the SW leg (design/combined_wkdf_shape.md
    # derives it, and set_distill/tests/test_combined_wkdf_shape.py pins the identity numerically). It runs
    # ALONGSIDE both parents in the SAME run, so "does the combination beat BOTH?" needs no cross-run comparison.
    # The unmixed `distilled_wkdf` baseline is UNTOUCHED (it still gets shape_gamma == 0) -- the published method
    # has to stay published for the head-to-head to be honest.
    if args.wkdf_shape_gamma > 0.0:
        if args.wkdf_gamma <= 0.0:
            raise SystemExit("--wkdf_shape_gamma > 0 needs --wkdf_gamma > 0: the combined arm IS WKD-F plus the "
                             "shape residual, and without the WKD-F base it would just be a shape-only arm "
                             "(that arm already exists: --shape_gamma).")
        arms["distilled_wkdf_shape"] = tea_clouds
        print(f"[combined] distilled_wkdf_shape arm (§6gz-combined): loss = {args.wkdf_gamma} * "
              f"({args.wkdf_ratio} * MSE(per-gene mean) + MSE(per-gene std)) + {args.wkdf_shape_gamma} * "
              f"SW_{args.wkdf_shape_mode}(student, teacher), {args.shape_n_proj} proj/step. WKD-F's diagonal-Gaussian "
              f"truncation COMPLETED by its own discarded shape residual; runs alongside the unmixed distilled_wkdf "
              f"and distilled_shape parents.", flush=True)
        # §rebut-shape the same objective on dps's clouds (teacher + real TRAIN perts, the cloud set and leak guard
        # of distilled_plus_wkdf), so it is a within-seed paired arm against the frozen-protocol baseline.
        arms["distilled_plus_wkdf_shape"] = tea_clouds + real_clouds

    # ---- §6gw / §6gt-w MAHALANOBIS WHITENER: fit ONCE, reused by the base-KD and the shape-sketch whitened arms ---
    # W DOWN-weights the dominant shared-delta direction (which the linear baseline owns and plain distilled ties)
    # and UP-weights the drug-specific sub-directions. Leak-free: fit from TRAIN-pert teacher predictions + the
    # eval-plate control mean (no real held-out label -- the transductive-KD status the distilled arm already has).
    # --whiten_alpha 0 gives W==I EXACTLY (the non-decorativeness collapse). DRY: the SAME fitter serves both the
    # base-KD whitened arm (§6gw, distilled_whitened -- whitens the ENERGY ground metric) and the shape-sketch
    # whitened arm (§6gt-w, distilled_shapewhiten -- whitens only the SW SKETCH, base energy stays raw).
    def _fit_kd_whitener(rank_arg: int, label: str) -> np.ndarray:
        """Fit a whitener W (numpy d x d) from the teacher's per-drug delta (or pooled cell-cov) second-moment.

        `rank_arg` = top-k eigen-directions to reweight; `label` tags the log line. Leak-free (TRAIN-pert teacher
        predictions + eval-plate control mean only). Shared by --whiten_rank (base-KD) and --shape_whiten_rank
        (shape sketch); the whitening hyperparams (source/shrink/gmin/gmax/alpha) are common to both."""
        train_sup = [p for p in train_perts if p in SIM]            # TRAIN perts the teacher labelled (leak-free)
        if len(train_sup) < 2:
            raise SystemExit(f"--{label} needs >=2 TRAIN supervising perts to fit a delta second-moment; "
                             f"got {len(train_sup)}.")
        ctrl_mean = CTRL[eval_plate].mean(axis=0)                   # the reference the teacher cells were made from
        if args.whiten_source == "delta":
            D = np.stack([SIM[p].mean(axis=0) - ctrl_mean for p in train_sup], axis=1)   # (dim, n_train)
            M2 = (D @ D.T) / D.shape[1]                             # UNCENTERED second moment: top evec = shared dir
            src_desc = f"per-drug delta second-moment ({len(train_sup)} train perts)"
        else:                                                       # cells: pooled teacher-cell gene covariance
            X = np.concatenate([SIM[p] for p in train_sup], axis=0)
            Xc = X - X.mean(axis=0, keepdims=True)
            M2 = (Xc.T @ Xc) / max(1, Xc.shape[0] - 1)
            src_desc = f"pooled teacher-cell covariance ({X.shape[0]} cells)"
        rank = min(rank_arg, len(train_sup) if args.whiten_source == "delta" else args.dim)
        W = fit_whitener(torch.as_tensor(M2, dtype=torch.float32), rank=rank, shrink=args.whiten_shrink,
                         gmin=args.whiten_gmin, gmax=args.whiten_gmax, alpha=args.whiten_alpha).cpu().numpy()
        _evals = np.linalg.eigvalsh(0.5 * (M2 + M2.T))[::-1][:rank]
        _lbar = float(np.mean(_evals)); _g = np.clip(np.sqrt(_lbar / (_evals + args.whiten_shrink * _lbar)),
                                                     args.whiten_gmin, args.whiten_gmax)
        print(f"[{label}] W from {src_desc}, rank {rank}, alpha {args.whiten_alpha}; gain on top dir {_g[0]:.3f} "
              f"(shared, down-weighted), on retained tail {_g[-1]:.3f} (drug-specific, up-weighted); "
              f"||M2 top eval||={_evals[0]:.3f}", flush=True)
        return W

    whiten_W = None
    if args.whiten_rank > 0:
        whiten_W = _fit_kd_whitener(args.whiten_rank, "whiten")
        arms["distilled_whitened"] = tea_clouds
        print("[whiten] distilled_whitened arm: Mahalanobis ENERGY KD (base KD ground metric whitened)", flush=True)

    # ---- §6gt-w SHAPE-IN-WHITENED-SPACE: take the SW sketch in the whitened coordinates (combine §6gt + §6gw) -----
    shape_whiten_W = None
    if args.shape_in_whitened:
        shape_whiten_W = _fit_kd_whitener(args.shape_whiten_rank, "shapewhiten")
        arms["distilled_shapewhiten"] = tea_clouds
        print(f"[shapewhiten] distilled_shapewhiten arm: energy-KD + {args.shape_gamma} * SlicedWasserstein of the "
              f"WHITENED centered clouds ({args.shape_n_proj} proj/step); BASE energy stays raw (only the sketch is "
              f"whitened, so it rewards the drug-specific sub-directions). --whiten_alpha 0 -> collapses to "
              f"distilled_shape.", flush=True)

    # ---- §6gz-combined-fixes F1 PER-GENE FEATURE GAIN (fitted ONCE, frozen, shared by every WKD-F-based arm) --
    # Fitted from the pooled TEACHER cells -- the target law -- so it is a property of the bed, not of any
    # student, and it is identical for the WKD-F parent and the combined arm (they must be compared in ONE
    # coordinate system). `--feat_norm none` (DEFAULT) leaves this None and every arm byte-identical.
    feat_gain_t = None
    if args.feat_norm == "gene_gain":
        # `train_sup` = the TRAIN perts the teacher labelled (leak-free), the same set `_fit_kd_whitener` fits
        # its operator from -- recomputed here because that helper is a closure and this runs outside it.
        _sup = [p for p in train_perts if p in SIM]
        if len(_sup) < 2:
            raise SystemExit(f"--feat_norm gene_gain needs >=2 teacher-labelled TRAIN perts; got {len(_sup)}.")
        _X = np.concatenate([SIM[p] for p in _sup], axis=0)
        _var = torch.as_tensor(_X.var(axis=0), dtype=torch.float32)
        feat_gain_t = fit_gene_gain(_var, shrink=args.whiten_shrink, gmin=args.whiten_gmin, gmax=args.whiten_gmax)
        _q = np.quantile(feat_gain_t.numpy(), [0.0, 0.25, 0.5, 0.75, 1.0])
        print(f"[featnorm] F1 per-gene gain from {_X.shape[0]} pooled teacher cells over {len(_sup)} perts: "
              f"min {_q[0]:.3f} q25 {_q[1]:.3f} median {_q[2]:.3f} q75 {_q[3]:.3f} max {_q[4]:.3f}; "
              f"{int((feat_gain_t.numpy() >= args.whiten_gmax - 1e-6).sum())} genes at the gmax clip "
              f"(dropout/quiet, CAPPED not amplified -- the retired §6dz zscore pathology); applied to BOTH clouds "
              f"of distilled_wkdf AND distilled_wkdf_shape only.", flush=True)

    # ---- BEST-VAL CHECKPOINT SELECTION (§6fw issue 4 / §6gc): opt-in via --val_frac -------------------------
    # The val slice is a within-cloud CELL holdout of TRAIN-pert clouds ONLY. `train_perts` is already proven
    # leak-free (assert_no_test_leak above); assert the same for the SELECTION slice, then hand the trainer the
    # set of train-pert drug indices so a transductive test-pert teacher cloud is trained on but NEVER validated.
    # §val_inductive: the inductive validation clouds = the REAL cells of the drugs held out entirely from
    # training, keyed by their own plate's control pool. Built ONCE, shared by every arm's trainer (they are the
    # SAME held-out drugs for all arms). None (default) => the trainer's inductive branch is dead, byte-identical.
    val_inductive_clouds = None
    if args.val_inductive_frac > 0.0:
        val_inductive_clouds = [(didx[p], REAL_IVAL[p], "real", pert_plate[p]) for p in ival_perts
                                if len(REAL_IVAL[p]) > 0]
        if not val_inductive_clouds:
            raise SystemExit("[inductive-val] no held-out inductive-val drug has cells -- cannot validate.")
        print(f"[inductive-val] validation set = {len(val_inductive_clouds)} held-out drugs' REAL cells; "
              f"val_metric={args.val_metric} ({'MAX' if args.val_metric == 'pearson_delta' else 'MIN'}-selected); "
              f"--steps {args.steps} is a CEILING.", flush=True)
    elif args.val_on_state_val:
        # §val_on_state_val: STATE'S OWN selection set = the REAL cells of Arc's 56 VAL drugs, keyed by their own
        # plate's control pool. Fed through the SAME inductive-val trainer path (used WHOLE, no within-cloud slice,
        # val_frac=0 so val_pert_idx stays None) -- so the trainer needs ZERO changes and the max-mode stopper /
        # pearson_delta criterion are reused verbatim. Leak re-asserted on the ACTUAL cloud list against EVERY
        # arm's training clouds (`arms.values()`): no selection drug index appears in any training cloud.
        val_inductive_clouds = [(didx[p], REAL_SVAL[p], "real", pert_plate[p]) for p in sval_perts
                                if len(REAL_SVAL[p]) > 0]
        if not val_inductive_clouds:
            raise SystemExit("[state-val] no STATE-val (split['VAL']) drug has cells -- cannot validate.")
        assert_state_val_clouds_untrained(val_inductive_clouds, arms.values(), "the STATE-val selection clouds")
        print(f"[state-val] validation set = {len(val_inductive_clouds)} of Arc's VAL drugs' REAL cells "
              f"(STATE's protocol); val_metric={args.val_metric} "
              f"({'MAX' if args.val_metric == 'pearson_delta' else 'MIN'}-selected); --steps {args.steps} is a "
              f"CEILING.", flush=True)

    val_pert_idx = None
    val_real_clouds = None
    if args.val_frac > 0:
        assert_val_slice_train_only(train_perts, split, "the best-val selection slice")
        val_pert_idx = frozenset(didx[p] for p in train_perts)
        if args.val_target == "real":
            # OPTION B (§6gd): every arm validates on a held-out slice of the SHARED REAL train cells. Reuse
            # realtrain's OWN `real_clouds` (the REAL cells of the train perts) -- do not reload -- and reassert
            # train-pert-only on the actual cloud list handed to every arm's trainer.
            val_real_clouds = real_clouds
            assert_val_real_clouds_train_only(val_real_clouds, val_pert_idx, "the option-B val_real_clouds")
        # Run-level gate BEFORE any training: only the eligible clouds each arm is validated ON can be validated.
        # own = each arm's own train-pert clouds; real (option B) = the SHARED real train clouds, for EVERY arm.
        if args.val_target == "real":
            _real_sizes = [len(REAL_TRAIN[p]) for p in train_perts]
            eligible_sizes = {a: _real_sizes for a in ("distilled", "realtrain", "distilled_plus")}
        else:
            eligible_sizes = {
                "distilled":      [len(x) for p, x in SIM.items() if p in set(train_perts)],
                "realtrain":      [len(REAL_TRAIN[p]) for p in train_perts],
                "distilled_plus": [len(x) for p, x in SIM.items() if p in set(train_perts)]
                                  + [len(REAL_TRAIN[p]) for p in train_perts],
            }
        # distilled_residual validates on the SAME train-pert clouds as distilled (own = teacher clouds shifted by
        # -mbar, a within-cloud CELL holdout -- the shift does not change cell counts; real = the shared real
        # clouds). Its eligibility is therefore identical to distilled's.
        if args.distill_residual:
            eligible_sizes["distilled_residual"] = eligible_sizes["distilled"]
        # distilled_shape trains on the SAME teacher clouds as distilled (only the loss differs), so its val
        # eligibility is identical to distilled's.
        if args.shape_gamma > 0.0:
            eligible_sizes["distilled_shape"] = eligible_sizes["distilled"]
            # distilled_plus_shape trains on the SAME clouds as distilled_plus (teacher + real); only the loss adds
            # the SW shape term, so its val eligibility is identical to distilled_plus's.
            eligible_sizes["distilled_plus_shape"] = eligible_sizes["distilled_plus"]
        # distilled_shapevar / distilled_shapewhiten also train on the SAME teacher clouds as distilled (only the
        # loss differs), so their val eligibility is identical to distilled's.
        if args.shape_var_gamma > 0.0:
            eligible_sizes["distilled_shapevar"] = eligible_sizes["distilled"]
        if args.shape_in_whitened:
            eligible_sizes["distilled_shapewhiten"] = eligible_sizes["distilled"]
        # §wkdf distilled_wkdf also trains on the SAME teacher clouds as distilled (only the discrepancy differs),
        # so its val eligibility -- and therefore its checkpoint-selection protocol -- is identical to distilled's.
        if args.wkdf_gamma > 0.0:
            eligible_sizes["distilled_wkdf"] = eligible_sizes["distilled"]
            # §6gz-papertable distilled_plus_wkdf trains on the SAME clouds as distilled_plus (teacher + real);
            # only the loss uses the WKD-F discrepancy, so its val eligibility is identical to distilled_plus's.
            eligible_sizes["distilled_plus_wkdf"] = eligible_sizes["distilled_plus"]
            # §corr-teacher the two denoise arms train on the SAME clouds as distilled_wkdf / distilled_plus_wkdf
            # (only the mean-leg TARGET is shifted, not the data/counts), so their val eligibility is identical.
            if denoise_active(args):
                eligible_sizes["distilled_wkdf_denoise"] = eligible_sizes["distilled"]
                eligible_sizes["distilled_plus_wkdf_denoise"] = eligible_sizes["distilled_plus"]
            # §fusion distilled_plus_wkdf_fused trains on the SAME clouds as distilled_plus_wkdf (teacher + real);
            # only the mean-leg TARGET is shifted (not the data/counts), so its val eligibility = distilled_plus's.
            if fusion_active(args):
                eligible_sizes["distilled_plus_wkdf_fused"] = eligible_sizes["distilled_plus"]
            # §laplacian distilled_plus_wkdf_lap trains on the SAME clouds as distilled_plus_wkdf (teacher + real);
            # the Dirichlet penalty is an ADDED loss on the train-pert subset (not a data change), so its val
            # eligibility -- and checkpoint-selection protocol -- is identical to distilled_plus's.
            if laplacian_active(args):
                eligible_sizes["distilled_plus_wkdf_lap"] = eligible_sizes["distilled_plus"]
            # §genfrontier the four optimization-geometry arms train on the SAME clouds as distilled_plus_wkdf
            # (teacher + real) with the SAME loss -- ONLY the optimizer differs -- so val eligibility = distilled_plus's.
            if genfrontier_active(args):
                for _gf_arm in ("distilled_plus_wkdf_swa", "distilled_plus_wkdf_ema",
                                "distilled_plus_wkdf_sam", "distilled_plus_wkdf_fishersam"):
                    if _gf_arm in arms:
                        eligible_sizes[_gf_arm] = eligible_sizes["distilled_plus"]
            # §mixup distilled_plus_wkdf_mixup trains on the SAME clouds as distilled_plus_wkdf (teacher + real); the
            # vicinal steps are an ADDED objective (extra draws + a mean leg on interpolated TRAIN targets, not a data
            # change), so its val eligibility -- and checkpoint-selection protocol -- is identical to distilled_plus's.
            if mixup_active(args):
                eligible_sizes["distilled_plus_wkdf_mixup"] = eligible_sizes["distilled_plus"]
            # §genfamily the seven bolder-family arms train on the SAME clouds as distilled_plus_wkdf (teacher +
            # real); each adds only an optimizer or a regularizer (not a data change), so val eligibility = dps's.
            if genfamily_active(args):
                for _gfam_arm in GENFAMILY_ARMS:
                    if _gfam_arm in arms:
                        eligible_sizes[_gfam_arm] = eligible_sizes["distilled_plus"]
        # §6gz-verifiable-reward distilled_reward = the distilled_plus_wkdf base (teacher + REAL train clouds) + the
        # reward leg (an ADDED loss on the train-pert subset, not a data change), so its val eligibility is identical
        # to distilled_plus's.
        if args.reward_gamma > 0.0:
            eligible_sizes["distilled_reward"] = eligible_sizes["distilled_plus"]
        # §6gz-featalign distilled_featalign trains on the SAME teacher clouds as distilled (the FitNets feature MSE
        # is an ADDED loss leg on the train-pert subset, not a data change), so its val eligibility = distilled's.
        if args.feat_gamma > 0.0:
            eligible_sizes["distilled_featalign"] = eligible_sizes["distilled"]
        # §6gz-combined distilled_wkdf_shape likewise trains on the SAME teacher clouds as distilled (only the loss
        # differs: WKD-F base + shape leg), so it is validated and selected under the identical protocol.
        if args.wkdf_shape_gamma > 0.0:
            eligible_sizes["distilled_wkdf_shape"] = eligible_sizes["distilled"]
            eligible_sizes["distilled_plus_wkdf_shape"] = eligible_sizes["distilled_plus"]   # §rebut-shape: dps's clouds
        # distilled_whitened trains on the SAME teacher clouds as distilled (only the ground metric differs), so its
        # val eligibility is identical to distilled's.
        if args.whiten_rank > 0:
            eligible_sizes["distilled_whitened"] = eligible_sizes["distilled"]
        ok, bad_arms = val_feasibility(eligible_sizes, args.val_frac)
        if not ok:
            detail = ", ".join(f"{a} (min cloud {min(eligible_sizes[a])})" for a in bad_arms)
            if args.val_policy == "strict":
                raise SystemExit(
                    f"\n[val gate] --val_frac {args.val_frac} cannot validate {len(bad_arms)}/{len(eligible_sizes)} "
                    f"arms: {detail}. Every eligible cloud needs cells on both sides of the split.\n"
                    f"  Choose: raise --n_cells/--n_eval_cells so clouds clear MIN_VAL, or --val_policy run_off "
                    f"(fixed budget for EVERY arm, uniform), or --val_policy per_arm (marks the run CONFOUNDED).")
            if args.val_policy == "run_off":
                print(f"[val gate] {len(bad_arms)} arm(s) unvalidatable ({detail}); --val_policy run_off => "
                      f"VALIDATION OFF FOR THE WHOLE RUN (fixed budget, arms stay comparable).", flush=True)
                args.val_frac, val_pert_idx, val_real_clouds = 0.0, None, None
            else:
                print(f"[val gate] *** CONFOUNDED RUN (--val_policy per_arm) *** {len(bad_arms)} arm(s) get NO "
                      f"early stopping while others do: {detail}. Not reportable as a fair comparison.", flush=True)
        elif args.val_frac > 0:
            print(f"[val gate] every arm validatable at --val_frac {args.val_frac} (eval_every={args.eval_every}); "
                  f"best-val checkpoint selection is ON. --steps {args.steps} is now a CEILING.", flush=True)

    n_pred = min(args.bs, len(ctrl_te))
    cte = torch.tensor(ctrl_te[:n_pred], device=device)
    PRED, CONV = {}, {}
    # ONE W&B run per (run, arm, seed): the config below is shared; `arm` distinguishes the runs within a group.
    _wb_base = f"m7-{args.line}-{'ind' if args.inductive else 'trans'}-{args.student_arch}-s{args.seed}"
    # `val_metric` is in the config ON PURPOSE (§6gz-monitor-fixes FP3): WHICH criterion selects the kept
    # checkpoint is the single fact that made job 257112's comparison invalid, and until now it was nowhere in
    # the W&B record -- so a mid-run reader (monitor_health.py, a dashboard) had to GUESS it, and the monitor's
    # guess was a hardcoded "energy" printed on runs that were selecting on pearson_delta.
    _wb_cfg = {"experiment": "m7", "line": args.line, "student_arch": args.student_arch, "steps": args.steps,
               "val_metric": args.val_metric,
               "val_frac": args.val_frac, "eval_every": args.eval_every, "seed": args.seed,
               "mode": ("inductive" if args.inductive else "transductive"), "null_teacher": args.null_teacher,
               "kd_space": args.kd_space, "val_policy": args.val_policy, "val_target": args.val_target,
               "distill_mode": args.distill_mode, "shape_gamma": args.shape_gamma,
               "shape_var_gamma": args.shape_var_gamma, "shape_in_whitened": args.shape_in_whitened,
               "shape_whiten_rank": args.shape_whiten_rank,
               "wkdf_gamma": args.wkdf_gamma, "wkdf_ratio": args.wkdf_ratio, "wkdf_eps": args.wkdf_eps,
               "wkdf_shape_gamma": args.wkdf_shape_gamma, "wkdf_shape_mode": args.wkdf_shape_mode,
               "reward_gamma": args.reward_gamma, "feat_gamma": args.feat_gamma,
               "huber_gamma": args.huber_gamma, "huber_delta": args.huber_delta,
               "teacher_denoise_rank": args.teacher_denoise_rank, "teacher_denoise_mode": args.teacher_denoise_mode,
               "fusion_mode": args.fusion_mode, "fusion_scramble": args.fusion_scramble,
               "laplacian_gamma": args.laplacian_gamma, "laplacian_k": args.laplacian_k,
               "laplacian_normalized": args.laplacian_normalized, "laplacian_scramble": args.laplacian_scramble,
               "swa_frac": args.swa_frac, "ema_select": args.ema_select, "sam_rho": args.sam_rho,
               "sam_fisher": args.sam_fisher, "sam_random": args.sam_random,
               "mixup_frac": args.mixup_frac, "mixup_beta": args.mixup_beta, "mixup_scramble": args.mixup_scramble,
               "asam_rho": args.asam_rho, "gsam_alpha": args.gsam_alpha, "fishersam_swa": args.fishersam_swa,
               "rdrop_lambda": args.rdrop_lambda, "rdrop_dropout": args.rdrop_dropout,
               "vicreg_gamma": args.vicreg_gamma,
               "rkd_gamma": args.rkd_gamma, "crd_gamma": args.crd_gamma, "crd_tau": args.crd_tau,
               "logit_std": args.logit_std, "std_tau": args.std_tau,
               "sinkhorn_gamma": args.sinkhorn_gamma, "sinkhorn_blur": args.sinkhorn_blur,
               "mmd_gamma": args.mmd_gamma, "mmd_bw_scale": args.mmd_bw_scale,
               "metric_align_gamma": args.metric_align_gamma,
               "ccc_gamma": args.ccc_gamma, "dnorm_gamma": args.dnorm_gamma,
               "ccc_cb_power": args.ccc_cb_power, "ccc_decay_frac": args.ccc_decay_frac,
               "wkdf_exact_target": args.wkdf_exact_target,
               "calib_frac": args.calib_frac, "calib_perts": _calib_perts,
               "leg_autobalance": args.leg_autobalance,
               "whiten_rank": args.whiten_rank, "whiten_alpha": args.whiten_alpha, "whiten_source": args.whiten_source,
               "flow_pairing": args.flow_pairing, "flow_rollout": args.flow_rollout}
    # §6gz-arm-concurrency: DEFAULT-INERT arm filter, applied HERE -- after the arms dict, leg-weights, whiteners,
    # gains AND the run-level val-feasibility gate have ALL been built/decided over the FULL arm set -- so restricting
    # the loop cannot change any kept arm's training call, val decision or checkpoint selection (proven byte-identical
    # by the CPU determinism gate). Unset => every built arm trains, exactly as before. Unknown name => hard error.
    arms = filter_arms(arms, args.arms)
    for arm, clouds in arms.items():
        print(f"[train] {arm}: {len(clouds)} clouds, {args.steps} steps"
              + (f", best-val @ val_frac={args.val_frac}" if args.val_frac > 0 else " (fixed budget)"), flush=True)
        _wbrun = _wb.WandbRun(_wb.default_project(), f"{_wb_base}-{arm}", config=dict(_wb_cfg, arm=arm),
                              group=_wb_base, tags=[args.line, arm], save_dir=args.out, enabled=args.wandb)
        # OPTION B for the residual arm: it predicts mbar + G, so it must be SELECTED on the real cells SHIFTED by
        # -mbar (energy(mbar+G, real) == energy(G, real-mbar)); otherwise best-val would score its raw residual
        # output against full-expression real cells and mis-select. own-val / val_frac=0 need no change.
        vrc = val_real_clouds
        if arm == "distilled_residual" and val_real_clouds is not None:
            vrc = [(d, np.asarray(x) - mbar, s, k) for d, x, s, k in val_real_clouds]
        # §val_inductive: the inductive val clouds, with the SAME -mbar shift for the residual arm on the ENERGY
        # criterion (energy(mbar+G, real) == energy(G, real-mbar)); residual+pearson_delta is guarded out above.
        vic = val_inductive_clouds
        if arm == "distilled_residual" and val_inductive_clouds is not None:
            vic = [(d, np.asarray(x) - mbar, s, k) for d, x, s, k in val_inductive_clouds]
        # §log_test_trace OBSERVED-ONLY DIAGNOSTIC: a closure that scores the in-process pearson_delta on the REAL
        # held-out EVAL perts, mirroring THIS arm's emission (residual = clip(mbar + G)). The trainer calls it
        # RNG-neutrally at each eval step and only APPENDS its return to test_trace -- it can never affect training.
        test_trace_fn = None
        if args.log_test_trace:
            def test_trace_fn(G, _arm=arm):
                preds = {p: G(cte, didx[p]).cpu().numpy().astype(np.float32) for p in eval_perts}
                if _arm == "distilled_residual":
                    preds = {p: np.clip(v + mbar, 0.0, None).astype(np.float32) for p, v in preds.items()}
                return pearson_delta_over_perts(preds, REAL_EVAL, ctrl_te)
        if args.distill_mode == "velocity":
            G = flow.train_multidrug_velocity(
                clouds, CTRL, args.dim, n_drugs, args.steps, args.bs, device, args.seed,
                args.student_arch.split("_", 1)[1], pairing=args.flow_pairing, rollout=args.flow_rollout,
                roll_steps=args.flow_roll_steps, lam=args.flow_lambda, end_steps=args.flow_end_steps,
                end_method=args.ode_method, eval_steps=args.ode_steps, val_frac=args.val_frac,
                eval_every=args.eval_every, val_pert_idx=val_pert_idx, wb=_wbrun,
                val_target=args.val_target, val_real_clouds=vrc, bound=args.flow_bound)
        else:
            legw = arm_leg_weights(arm, args)
            arm_shape_gamma, arm_var_gamma = legw["shape_gamma"], legw["var_gamma"]
            arm_wkdf_gamma, arm_shape_mode = legw["wkdf_gamma"], legw["shape_mode"]
            # The two whiteners are fitted OBJECTS, so only the per-arm SELECTION is decided by arm_leg_weights.
            arm_shape_whiten = shape_whiten_W if legw["use_shape_whiten"] else None
            arm_whiten = whiten_W if legw["use_whiten"] else None
            # §6gz-combined-fixes F1: like the whiteners, the gain is a fitted OBJECT here and only the per-arm
            # SELECTION comes from arm_leg_weights. None for every energy-KD arm => byte-identical.
            arm_feat_gain = (feat_gain_t.to(device) if (feat_gain_t is not None and legw["use_feat_gain"])
                             else None)
            # §6gz-branchA the reward leg is wired ONLY into the distilled_reward arm: its weight comes from
            # arm_leg_weights (0.0 for every other arm), and the reward_delta dict (TRAIN-pert real deltas, built +
            # firewall-asserted above) is passed ONLY when that arm's reward_gamma > 0 -- so no other arm can receive
            # it and every non-reward arm's trainer call is byte-identical.
            arm_reward_gamma = legw["reward_gamma"]
            arm_reward_delta = reward_delta if arm_reward_gamma > 0.0 else None
            # §6gz-featalign the FitNets feature leg is wired ONLY into the distilled_featalign arm: its weight comes
            # from arm_leg_weights (0.0 for every other arm), and the frozen teacher + train-only pert-index are
            # passed ONLY when that arm's feat_gamma > 0 -- so no other arm loads the teacher or receives the leg,
            # and every non-featalign arm's trainer call is byte-identical.
            arm_feat_gamma = legw["feat_gamma"]
            arm_teacher_model = teacher_model if arm_feat_gamma > 0.0 else None
            arm_teacher_pidx = teacher_pert_index if arm_feat_gamma > 0.0 else None
            # §corr-teacher the denoised mean-leg shift is wired ONLY into the two denoise arms; every other arm
            # (incl. the raw distilled_wkdf / distilled_plus_wkdf siblings) gets None => its trainer call is
            # byte-identical and its mean target stays raw. The map itself is TRAIN-only + eval-disjoint (asserted
            # at build), so only these two arms can ever see a shifted teacher target.
            arm_denoise_shift = arm_denoise_dispatch(arm, denoise_shift)
            # §fusion the bias-aware fused mean-leg shift is wired ONLY into distilled_plus_wkdf_fused; every other
            # arm (incl. the raw distilled_plus_wkdf sibling the +delta is measured against) gets None => its trainer
            # call is byte-identical and its mean target stays the raw count-pool. TRAIN-only + eval-disjoint (build).
            arm_fusion_shift = arm_fusion_dispatch(arm, fusion_shift)
            # §laplacian the gene-graph Laplacian L is wired ONLY into distilled_plus_wkdf_lap; every other arm
            # (incl. the raw distilled_plus_wkdf sibling the +delta is measured against) gets None => no Dirichlet
            # leg and a byte-identical trainer call. L + the train-pert set are TRAIN-only + eval-disjoint (built +
            # asserted above), so only this arm can ever receive the smoothness penalty, on train perts only.
            arm_lap_gamma = legw["lap_gamma"]
            arm_laplacian_L = arm_laplacian_dispatch(arm, laplacian_L) if arm_lap_gamma > 0.0 else None
            arm_lap_train_idx = lap_train_idx if arm_lap_gamma > 0.0 else None
            # §genfrontier the OPTIMIZER kwargs are wired ONLY into their own arm; every other arm (incl. the RAW
            # distilled_plus_wkdf sibling the +delta is measured against) gets the INERT defaults => a byte-identical
            # optimiser (plain Adam) and a byte-identical trainer call. ema_decay stays global/observed-only for all.
            arm_gf = arm_genfrontier_dispatch(arm, args)
            # §mixup the vicinal-distillation knobs + target are wired ONLY into distilled_plus_wkdf_mixup; every
            # other arm (incl. the RAW distilled_plus_wkdf sibling the +delta is measured against) gets mixup_frac=0
            # and target=None => no mixup step fires and its trainer call is byte-identical. The target dict is
            # TRAIN-only + eval-disjoint (built + asserted above), so only this arm can ever see a vicinal step.
            arm_mixup = arm_mixup_dispatch(arm, args, mixup_target)
            # §genfamily the SEVEN bolder-family kwargs are wired ONLY into their own arm; every other arm (incl.
            # the RAW distilled_plus_wkdf sibling the +delta is measured against) gets the INERT defaults => a
            # byte-identical trainer call. The sharpness arms (asam/gsam/stack) populate the SAME sam/swa knobs the
            # SAM seam reads; since the genfamily and genfrontier arm names are DISJOINT, the OR-merge below picks
            # the populated one (arm_gf is inert for a genfamily arm, arm_fam is inert for a genfrontier arm). The
            # CRD bank is TRAIN-only + eval-disjoint (built + asserted above) and passed ONLY when crd_gamma>0.
            arm_fam = arm_genfamily_dispatch(arm, args)
            # §crossfield-dg the IRM invariance knobs are wired ONLY into distilled_plus_wkdf_dg; every other arm
            # (incl. the RAW distilled_plus_wkdf sibling the +delta is measured against) gets dg_lambda=0 => no
            # invariance step and a byte-identical trainer call. The train-pert environment set + its teacher-cloud
            # control key are passed ONLY when that arm's dg_lambda>0; the set is TRAIN-only + eval-disjoint (built +
            # asserted above), so only this arm can ever receive the penalty, over train perts only.
            arm_dg = arm_dg_dispatch(arm, args)
            arm_dg_train_idx = dg_train_idx if arm_dg["dg_lambda"] > 0.0 else None
            arm_dg_ctrl_key = eval_plate if arm_dg["dg_lambda"] > 0.0 else None
            _swa = arm_gf["swa_frac"] or arm_fam["swa_frac"]
            _srho = arm_gf["sam_rho"] or arm_fam["sam_rho"]
            _sfish = arm_gf["sam_fisher"] or arm_fam["sam_fisher"]
            _srand = arm_gf["sam_random"] or arm_fam["sam_random"]
            arm_crd_bank = crd_bank if arm_fam["crd_gamma"] > 0.0 else None
            G = train_multidrug_matched(clouds, CTRL, args.dim, n_drugs, args.steps, args.bs, device, args.seed,
                                        args.hidden, args.student_arch, kd_space=args.kd_space,
                                        val_frac=args.val_frac, eval_every=args.eval_every, val_pert_idx=val_pert_idx,
                                        wb=_wbrun, val_target=args.val_target, val_real_clouds=vrc,
                                        shape_gamma=arm_shape_gamma, shape_n_proj=args.shape_n_proj,
                                        whiten=arm_whiten, var_gamma=arm_var_gamma, shape_whiten=arm_shape_whiten,
                                        wkdf_gamma=arm_wkdf_gamma, wkdf_ratio=args.wkdf_ratio,
                                        wkdf_eps=args.wkdf_eps, shape_mode=arm_shape_mode,
                                        **arm_huber_dispatch(legw),
                                        shape_estimator=legw["shape_estimator"],
                                        shape_decay_frac=legw["shape_decay_frac"], feat_gain=arm_feat_gain,
                                        reward_gamma=arm_reward_gamma, reward_delta=arm_reward_delta,
                                        denoise_shift=arm_denoise_shift, fusion_shift=arm_fusion_shift,
                                        lap_gamma=arm_lap_gamma, laplacian_L=arm_laplacian_L,
                                        lap_train_idx=arm_lap_train_idx,
                                        feat_gamma=arm_feat_gamma, teacher_model=arm_teacher_model,
                                        teacher_pert_index=arm_teacher_pidx,
                                        early_stop_patience=args.early_stop_patience,
                                        early_stop_min_delta=args.early_stop_min_delta,
                                        early_stop_ema=args.early_stop_ema,
                                        early_stop_min_steps=args.early_stop_min_steps,
                                        ckpt_dir=args.out, ckpt_every=args.resume_ckpt_every,
                                        resume_from=args.resume_from, arm_name=arm,
                                        val_metric=args.val_metric, val_inductive_clouds=vic,
                                        test_trace_fn=test_trace_fn, log_dual_val=args.log_dual_val, lr=args.lr,
                                        ema_decay=args.ema_decay, weight_decay=args.weight_decay,
                                        max_grad_norm=args.max_grad_norm, warmup_steps=args.warmup_steps,
                                        swa_frac=_swa, ema_select=arm_gf["ema_select"],
                                        sam_rho=_srho, sam_fisher=_sfish, sam_random=_srand,
                                        sam_asam=arm_fam["sam_asam"], gsam_alpha=arm_fam["gsam_alpha"],
                                        rdrop_lambda=arm_fam["rdrop_lambda"], rdrop_dropout=arm_fam["rdrop_dropout"],
                                        vicreg_gamma=arm_fam["vicreg_gamma"],
                                        rkd_gamma=arm_fam["rkd_gamma"], rkd_n_genes=args.rkd_n_genes,
                                        crd_gamma=arm_fam["crd_gamma"], crd_tau=arm_fam["crd_tau"],
                                        crd_bank=arm_crd_bank,
                                        logit_std=arm_fam["logit_std"], std_tau=arm_fam["std_tau"],
                                        sinkhorn_gamma=arm_fam["sinkhorn_gamma"], sinkhorn_blur=arm_fam["sinkhorn_blur"],
                                        mmd_gamma=arm_fam["mmd_gamma"], mmd_bw_scale=arm_fam["mmd_bw_scale"],
                                        metric_align_gamma=arm_fam["metric_align_gamma"],
                                        ccc_gamma=arm_fam["ccc_gamma"], dnorm_gamma=arm_fam["dnorm_gamma"],
                                        leg_autobalance=arm_fam["leg_autobalance"],
                                        ccc_cb_power=arm_fam["ccc_cb_power"],
                                        ccc_decay_frac=arm_fam["ccc_decay_frac"],
                                        wkdf_exact_target=arm_fam["wkdf_exact_target"],
                                        mixup_frac=arm_mixup["mixup_frac"], mixup_beta=arm_mixup["mixup_beta"],
                                        mixup_scramble=arm_mixup["mixup_scramble"],
                                        mixup_target=arm_mixup["mixup_target"], mixup_ctrl_key=mixup_ctrl_key,
                                        dg_lambda=arm_dg["dg_lambda"], dg_group=arm_dg["dg_group"],
                                        dg_scramble=arm_dg["dg_scramble"], dg_train_idx=arm_dg_train_idx,
                                        dg_ctrl_key=arm_dg_ctrl_key)
        # CONVERGENCE record (§6gc point 2): where the arm peaked + the full val-energy curve, so a plateau
        # (final==best => best-val was a no-op) vs a real change (big student peaked early) is auditable on disk.
        bs_, bv_, vt_ = getattr(G, "_best_step", None), getattr(G, "_best_val", None), getattr(G, "_val_trace", None)
        # §6gc point 4 CONVERGENCE RECEIPT: early_stopped + stop_step alongside best_step let a reader verify
        # best_step << stop_step << ceiling (genuine convergence) vs best_step ~= ceiling (clipped/under-trained).
        es_, ss_ = getattr(G, "_early_stopped", False), getattr(G, "_stop_step", None)
        # §log_test_trace: the OBSERVED-ONLY test-pearson_delta curve (None unless --log_test_trace), stored
        # ALONGSIDE val_trace so a reader can overlay them and see whether val tracks test and whether the
        # val-selected checkpoint (best_step) is test-near-optimal. `val_metric` records WHICH criterion selected.
        tt_ = getattr(G, "_test_trace", None)
        CONV[arm] = {"best_step": bs_, "best_val": bv_, "final_val": (vt_[-1] if vt_ else None),
                     "n_evals": (len(vt_) if vt_ else 0), "validated": vt_ is not None, "val_trace": vt_,
                     "val_metric": getattr(G, "_val_metric", None), "test_trace": tt_,
                     "val_alt_trace": getattr(G, "_val_alt_trace", None),
                     "val_alt_metric": getattr(G, "_val_alt_metric", None),
                     "early_stopped": es_, "stop_step": ss_,
                     # §6gz-trainfull: the CEILING and the COMPUTED undertrained verdict, per arm, so an
                     # undertrained arm (ran the backstop still-improving, or best_step >= 0.95*ceiling) can never
                     # be silently quoted. None outside a production run (smoke/allow-short/grandfathered).
                     "ceiling": int(args.steps),
                     "undertrained": (None if run_mode != "production"
                                      else PROTO.cell_is_undertrained(bs_, es_, args.steps, stop_step=ss_)),
                     # §ema OBSERVED-ONLY weight-EMA robust-selection diagnostics (all None unless --ema_decay > 0).
                     # Recorded for an EMA-vs-best-val comparison; the returned/exported model is STILL best-val.
                     "ema_decay": getattr(G, "_ema_decay", None),
                     "ema_val_trace": getattr(G, "_ema_val_trace", None),
                     "ema_test_trace": getattr(G, "_ema_test_trace", None),
                     "ema_final_test": getattr(G, "_ema_final_test", None),
                     "ema_best_step": getattr(G, "_ema_best_step", None),
                     # §genfrontier which post-hoc weight-geometry candidate was RETURNED ("best_val"==dps | "swa" |
                     # "ema"), its val, and the SWA tail size. None on every non-genfrontier arm. Lets a reader see
                     # whether SWA/EMA actually beat the best-val single point (and if not, the arm == dps exactly).
                     "genfrontier_selected": getattr(G, "_genfrontier_selected", None),
                     "genfrontier_val": getattr(G, "_genfrontier_val", None),
                     "swa_frac": getattr(G, "_swa_frac", None),
                     "swa_tail_n": getattr(G, "_swa_tail_n", None)}
        if tt_ is not None and vt_ is not None:
            # WHERE test actually peaks vs where val selected: turns the mismatch into a single reported number.
            _ti = int(np.nanargmax(tt_))
            print(f"  [test-trace] {arm}: val-selected eval #{int(np.argmin(vt_)) if getattr(G,'_val_metric',None)=='energy' else int(np.nanargmax(vt_))}"
                  f" | test peaks @ eval #{_ti} (test pearson_delta {tt_[_ti]:.4f}); "
                  f"test @ final eval {tt_[-1]:.4f} (OBSERVED ONLY, never selected on)", flush=True)
        if vt_ is not None:
            _ut = CONV[arm]["undertrained"]
            _uttag = ("" if _ut is None else "  *** UNDERTRAINED (LOWER BOUND, raise --steps) ***" if _ut
                      else "  [trained-to-full]")
            print(f"  [conv] {arm}: peak @ step {bs_}/{args.steps} (val {bv_:.4f}); final-step val {vt_[-1]:.4f}; "
                  f"stopped @ {ss_}{' (EARLY)' if es_ else ''} "
                  f"-> best-val {'CHANGED this arm' if bs_ != ss_ else 'was a no-op (converged)'}{_uttag}",
                  flush=True)
        with torch.no_grad():
            if args.distill_mode == "velocity":     # generate perturbed cells by integrating the student ODE
                out = {p: flow.ode_sample(G, cte, didx[p], n_steps=args.ode_steps, method=args.ode_method,
                                          nonneg=True, bound=args.flow_bound)   # §6gr/§6gt: valid (>=0) cells + diag
                       .cpu().numpy().astype(np.float32) for p in eval_perts}
            else:
                # §ens PREDICTION ENSEMBLE. `--ensemble_from` (DEFAULT None) => the single-model path below,
                # byte-identical. When given a comma-list of run dirs, load each one's BEST-VAL state
                # (`resume_<arm>.pt` -> best["state"], i.e. the *reported* model, not the final iterate) and
                # emit the UNION of their predicted cells, so cell-eval reads the mean of K independent
                # students' mean-deltas.
                # WHY THIS IS THE RIGHT COMPARISON: every member uses the SAME control block `cte`, so the
                # shared-control reference is identical to the K=1 baseline's and the only thing that changes is
                # the prediction. (Varying the control block per member would ALSO cut control noise -- a second
                # effect, deliberately not conflated here.) K=1 with ensemble_from set is bit-identical to the
                # single-model path, which is the inert test.
                # MECHANISM: 26% of the metric deficit is the seed variance of the trained function
                # (measured: ||var||^2 = 0.2006 of a 0.7603 total error), and no per-step loss can see it.
                # Averaging K members shrinks that term by ~K. This is NOT a loss change and NOT a capacity
                # change at matched parameters: 5 x state_xs = 15.65M vs a single state_m 15.70M, which
                # §capacity-ladder-P200 measured as a TIE with state_xs.
                if getattr(args, "ensemble_from", None):
                    _ens_dirs = [d for d in args.ensemble_from.split(",") if d.strip()]
                    _live = {k: v.detach().clone() for k, v in G.state_dict().items()}   # restore afterwards
                    _mats = []
                    # §rebut input blocks: block 0 with the default size IS `cte`, so B=1, S=0 is byte-identical.
                    _bsz = int(args.emit_block_size) or n_pred
                    _n_blocks = int(args.emit_n_blocks)
                    if _bsz * _n_blocks > len(ctrl_te):
                        raise SystemExit(f"--emit_n_blocks {_n_blocks} x --emit_block_size {_bsz} exceeds the "
                                         f"{len(ctrl_te)} eval-half control cells; blocks must be disjoint.")
                    if _n_blocks > 1 and getattr(args, "ensemble_barycenter", False):
                        raise SystemExit("--ensemble_barycenter is defined per member, not per input block.")
                    _blocks = [cte if (_b == 0 and _bsz == n_pred) else
                               torch.tensor(ctrl_te[_b * _bsz:(_b + 1) * _bsz], device=device)
                               for _b in range(_n_blocks)]
                    _mats_by_state, _calib_log = [], []
                    for _d in _ens_dirs:
                        _cp = os.path.join(_d.strip(), f"resume_{arm}.pt")
                        if not os.path.exists(_cp):
                            # §div HETEROGENEOUS POOLS. Members trained under DIFFERENT arms save under different
                            # filenames (`resume_distilled_plus_wkdf_ccc.pt`, `..._mmd.pt`, ...), so requiring
                            # `resume_{arm}.pt` in every dir would rule out the one ablation that asks where the
                            # useful diversity comes from -- pooling across OBJECTIVES rather than across seeds.
                            # Pooling is in PREDICTION space: each member is loaded, emits, and only the emitted
                            # cells are averaged, so members need only share the ARCHITECTURE, not the loss. Every
                            # arm here is `state_xs`, and load_state_dict would fail loudly on any mismatch.
                            #
                            # DEFAULT-INERT: this branch is unreachable whenever `resume_{arm}.pt` exists, so the
                            # homogeneous path -- every result reported so far -- is byte-identical.
                            #
                            # It REFUSES on ambiguity rather than guessing: a member dir holding two arms' ckpts
                            # gives no principled way to pick one, and silently taking the first would make the
                            # pool's composition depend on directory order.
                            _alt = sorted(glob.glob(os.path.join(_d.strip(), "resume_*.pt")))
                            if len(_alt) == 1:
                                _cp = _alt[0]
                            elif len(_alt) > 1:
                                raise SystemExit(
                                    f"--ensemble_from: {_d.strip()} has no resume_{arm}.pt and {len(_alt)} other "
                                    f"checkpoints ({', '.join(os.path.basename(a) for a in _alt)}); which arm is "
                                    f"this member? Name it explicitly rather than letting directory order decide.")
                            else:
                                raise SystemExit(f"--ensemble_from: no {_cp} (need resume_{arm}.pt in every member)")
                        _st = torch.load(_cp, map_location="cpu", weights_only=False)
                        _bs = (_st.get("best") or {}).get("state")
                        if _bs is None:
                            raise SystemExit(f"--ensemble_from: {_cp} has no best-val state (was it run with "
                                             f"--val_frac > 0?)")
                        # §snap SNAPSHOT ENSEMBLING, at ZERO training cost. Each resume_<arm>.pt already stores
                        # TWO states: `best` (the val-selected iterate, what gets reported) and `model` (the LIVE
                        # iterate when the ckpt was written). They are different points on the SAME trajectory,
                        # typically ~100-200k steps apart. Averaging their PREDICTIONS was measured at +0.0090
                        # (seed0 0.8847->0.8925, seed1 0.8902->0.9003) -- and the average beat BOTH members,
                        # including the val-selected one. That is why SWA gave only +0.009 and EMA was moot:
                        # weight averaging is a within-basin approximation, while averaging PREDICTIONS is a
                        # different operator. `--ensemble_snapshots` (DEFAULT off) pools both states per member,
                        # doubling K without training anything.
                        _states = [_bs]
                        if getattr(args, "ensemble_snapshots", False) and _st.get("model") is not None:
                            _states.append(_st["model"])
                        # §rebut the member's realised calibration fold, read from its own summary.json (the fold
                        # is drawn at the TRAINING seed, so it cannot be recomputed from this run's --seed).
                        _fold = []
                        if getattr(args, "offset_calib", False):
                            _sj = os.path.join(_d.strip(), "summary.json")
                            _sm = json.load(open(_sj)) if os.path.exists(_sj) else {}
                            _fold = _sm.get("calib_perts") or []
                            if not _fold and getattr(args, "calib_folds_json", None):
                                # Older summaries (the B200 calib10 runs, and runs from before calib_perts was
                                # written there) do not record the fold; the training run's W&B config does. The
                                # fold must come from a RECORD of that run, keyed by its training seed, never be
                                # recomputed here: a recomputation cannot tell a calib run from a run trained
                                # on every real cloud, and would hand the latter an in-sample "fold".
                                _rec = json.load(open(args.calib_folds_json)).get(str(_sm.get("seed")), {})
                                _fold = _rec.get("calib_perts") or []
                            if not _fold:
                                raise SystemExit(f"--offset_calib: no RECORDED calibration fold for {_d.strip()} "
                                                 f"(neither its summary.json nor --calib_folds_json); a member "
                                                 f"trained without --calib_frac has no fold to calibrate on.")
                            _leak = sorted(set(_fold) & set(eval_perts))
                            if _leak:
                                raise SystemExit(f"--offset_calib: fold of {_d.strip()} contains {len(_leak)} EVAL "
                                                 f"perturbations ({_leak[:3]}...); refusing.")
                            _fold = [p for p in _fold if p in REAL_TRAIN and p in didx]
                            if not _fold:
                                raise SystemExit(f"--offset_calib: no usable fold perts for {_d.strip()}.")
                        for _sd in _states:
                            G.load_state_dict({k: v.to(device) for k, v in _sd.items()})
                            _si = len(_mats_by_state)
                            _mine = (range(_n_blocks) if args.emit_block_assign == "all"
                                     else [_si % _n_blocks])
                            _per_block = {}
                            with torch.no_grad():
                                for _b in _mine:
                                    _per_block[_b] = {p: G(_blocks[_b], didx[p]).cpu().numpy().astype(np.float32)
                                                      for p in eval_perts}
                                if _fold:
                                    # Eq. (19): b0 from this member's predictions on its fold, on block 0.
                                    _fm = {p: G(_blocks[0], didx[p]).cpu().numpy().astype(np.float64).mean(0)
                                           for p in _fold}
                                    _b0 = np.mean([_fm[p] - REAL_TRAIN[p].astype(np.float64).mean(0)
                                                   for p in _fold], axis=0)
                                    _sat = 0
                                    for _b in _per_block:
                                        for p in eval_perts:
                                            _X = _per_block[_b][p].astype(np.float64)
                                            _m = _X.mean(0)
                                            _tgt = np.maximum(_m - _b0, 0.0)
                                            _sat += int(((_m - _b0) < 0).sum())
                                            _r = np.divide(_tgt, _m, out=np.zeros_like(_m), where=_m > 1e-12)
                                            _per_block[_b][p] = (_X * _r).astype(np.float32)
                                    print(f"[offset_calib] {os.path.basename(_d.strip())}: |F|={len(_fold)}, "
                                          f"||b0||^2={float(_b0 @ _b0):.4f}, saturated gene-pert-blocks={_sat}",
                                          flush=True)
                                    _calib_log.append({"member": _d.strip(), "fold_n": len(_fold),
                                                       "b0_sq": float(_b0 @ _b0), "saturated": _sat,
                                                       "fold_means": _fm, "b0": _b0})
                            _mats_by_state.append(_per_block)
                            for _b in _mine:
                                _mats.append(_per_block[_b])
                    G.load_state_dict(_live)
                    out = {p: np.vstack([m[p] for m in _mats]) for p in eval_perts}
                    if getattr(args, "emit_members_npz", None):
                        _save = {"eval_perts": np.array(eval_perts, dtype=object),
                                 "ctrl_mean": ctrl_te.astype(np.float64).mean(0),
                                 "real_means": np.stack([REAL_EVAL[p].astype(np.float64).mean(0)
                                                         for p in eval_perts]),
                                 "members": np.array([d.strip() for d in _ens_dirs], dtype=object),
                                 "block_size": _bsz, "n_blocks": _n_blocks}
                        for _si, _pb in enumerate(_mats_by_state):
                            for _b, _mp in _pb.items():
                                _save[f"mean_s{_si}_b{_b}"] = np.stack([_mp[p].astype(np.float64).mean(0)
                                                                        for p in eval_perts])
                                if args.emit_members_cells and _b == 0:
                                    _save[f"cells_s{_si}_b0"] = np.stack([_mp[p] for p in eval_perts]
                                                                         ).astype(np.float16)
                        if args.emit_members_cells:
                            _save["real_cells"] = np.array([REAL_EVAL[p].astype(np.float16) for p in eval_perts],
                                                           dtype=object)
                            _save["ctrl_cells"] = ctrl_te.astype(np.float16)
                        for _ci, _c in enumerate(_calib_log):
                            _save[f"calib_b0_s{_ci}"] = _c["b0"]
                            _save[f"calib_fold_s{_ci}"] = np.array(sorted(_c["fold_means"]), dtype=object)
                        np.savez(args.emit_members_npz, **_save)
                        print(f"[rebut] wrote per-member means -> {args.emit_members_npz}", flush=True)
                    if getattr(args, "ensemble_barycenter", False):
                        # §bary EMIT THE ACTUAL W2 BARYCENTER, not the mixture.
                        # Pooling K clouds yields a MIXTURE, whose per-gene variance carries the BETWEEN-member
                        # disagreement on top of the within-member spread. The Agueh-Carlier barycenter of
                        # N(mu_k, diag(s_k^2)) is instead N(mu_bar, diag(s_bar^2)) with
                        #     mu_bar = (1/K) sum_k mu_k        (mean of the MEANS)
                        #     s_bar  = (1/K) sum_k s_k         (mean of the STDS; the diagonal fixed point
                        #                                       Sigma_bar = sum_k w_k (Sigma_bar^1/2 Sigma_k
                        #                                       Sigma_bar^1/2)^1/2 solves as s_bar = sum_k w_k s_k)
                        # We realise it by an affine per-gene rescale of the pooled cloud, which is deterministic
                        # (no parametric resampling, so no new RNG and no distributional assumption at emit time):
                        #     x' = mu_bar + (x - mu_pooled) * (s_bar / s_pooled)
                        # Note mu_pooled == mu_bar already (that is the theorem), so this changes ONLY the second
                        # moment. Consequence, and it is the point: pearson_delta is a FIRST-moment statistic, so
                        # this must score IDENTICALLY to pooling -- an exact check of the theorem -- while any
                        # second-moment metric (discrimination score, MAE) can differ.
                        for p in eval_perts:
                            _P = out[p].astype(np.float64)
                            _mu = _P.mean(0)
                            _sd_pool = _P.std(0, ddof=1)
                            _sd_bar = np.mean([m[p].astype(np.float64).std(0, ddof=1) for m in _mats], axis=0)
                            _scale = np.divide(_sd_bar, _sd_pool, out=np.ones_like(_sd_bar),
                                               where=_sd_pool > 1e-12)
                            # CLAMP TO THE MODEL'S OWN OUTPUT DOMAIN. The student is ReLU-terminated, so its
                            # cells are non-negative and SPARSE. For an exact zero the rescale evaluates
                            # mu - mu*scale, which suffers catastrophic cancellation in float32 when scale ~ 1 and
                            # rounds a few 1e-8 BELOW zero -- 7.95% of values on the first attempt, which
                            # `labkit.clip_to_celleval_range` correctly refused to score rather than silently clip.
                            # The exact-arithmetic result is >= 0 (verified: scale <= 1 for all 2000 genes, since
                            # s_bar = mean(s_k) <= sqrt(mean(s_k^2)) <= s_pooled by Jensen), so clamping restores
                            # the true value rather than masking a modelling error.
                            out[p] = np.maximum(_mu + (_P - _mu) * _scale, 0.0).astype(np.float32)
                        print(f"[ens] emitted the W2 BARYCENTER (mean of means, mean of stds), not the mixture",
                              flush=True)
                    print(f"[ens] {arm}: pooled {len(_ens_dirs)} best-val members -> "
                          f"{len(next(iter(out.values())))} predicted cells/pert (same control block)", flush=True)
                else:
                    out = {p: G(cte, didx[p]).cpu().numpy().astype(np.float32) for p in eval_perts}
        if arm == "distilled_residual":
            # EMISSION: the linear-baseline mean + the student's residual. `mbar + G` needs a non-negativity
            # projection, EXACTLY as the linear baseline does. Two facts make a high PER-CELL negative fraction
            # EXPECTED and benign here (NOT a broken student): (1) teacher cells are ~70% sparse, and the
            # energy-distance loss is dominated by the loud genes, so on quiet/dropout genes the ReLU student sits
            # near 0 and `mbar+G ~= mbar`, which is negative on the ~half of genes where the mean delta is negative;
            # (2) on those dropout genes the TRUE value is ~0, so clamping the small negative to 0 moves the
            # prediction TOWARD the truth. So we do NOT gate on the per-cell fraction. The meaningful sanity axis is
            # the per-pert MEAN PROFILE `mbar + mean(G)`: at convergence it must reconstruct the teacher's mean
            # (>=~0), so a LARGE-magnitude negative excursion there = an undertrained/broken residual student (e.g.
            # 300-step garbage) -- refuse THAT, so it never earns a clipped, plausible-looking cell-eval score.
            out = {p: v + mbar for p, v in out.items()}
            allv = np.concatenate([v.ravel() for v in out.values()])
            frac_neg = float((allv < 0).mean())
            prof_min = float(min((mbar + v.mean(0)).min() for v in out.values()))   # worst mean-profile negative
            prof_max_neg = max(0.0, -prof_min)
            print(f"[residual] emission mbar+G: per-cell non-negativity projection touches {frac_neg*100:.2f}% of "
                  f"values; worst MEAN-PROFILE negative {prof_max_neg:.3f} (clamped to 0 before export)", flush=True)
            if prof_max_neg > 0.5:
                raise SystemExit(
                    f"FATAL: distilled_residual MEAN PROFILE dips to {prof_min:.3f} -- the profile should "
                    f"reconstruct the teacher's mean (>=~0), so this is an UNDERTRAINED/broken residual student, "
                    f"not a benign dropout-gene tail. Refusing to score it. Raise --steps (state_xs peaks ~31k).")
            out = {p: np.clip(v, 0.0, None).astype(np.float32) for p, v in out.items()}
        PRED[arm] = out
        # arm run summary (internal energy is a cheap sanity axis; cell-eval pearson_delta/de_direction are added
        # later by wandb_backfill.py, which reads agg_results.csv the SLURM cell-eval step writes post-hoc).
        _arm_e = [MET.energy_distance(PRED[arm][p], REAL_EVAL[p]) for p in eval_perts if p in PRED[arm]]
        # `convergence/val_metric` + `.../ceiling` make the W&B summary SELF-IDENTIFYING: a reader must be able to
        # tell WHICH criterion picked best_step, and whether best_step sat at the ceiling (i.e. still improving
        # when the budget ran out) without opening summary.json (§6gz-wandb-default).
        _wbrun.summary({"final/median_energy_to_truth": float(np.median(_arm_e)) if _arm_e else float("nan"),
                        "convergence/best_step": bs_, "convergence/best_val": bv_,
                        "convergence/val_metric": getattr(G, "_val_metric", None),
                        "convergence/early_stopped": es_, "convergence/stop_step": ss_,
                        "convergence/ceiling": int(args.steps),
                        "convergence/final_val": (vt_[-1] if vt_ else None), "convergence/validated": vt_ is not None})
        _wbrun.finish()
    PRED["teacher"] = {p: SIM_EVAL[p] for p in eval_perts if p in SIM_EVAL}     # the ceiling
    PRED["mean"] = {p: ctrl_te[rng.integers(0, len(ctrl_te), size=n_pred)] for p in eval_perts}   # zero delta

    # ---- score: cell-eval is PRIMARY (below); the energy distance here is a cheap internal sanity axis ----
    res = {}
    for arm, P in PRED.items():
        e = [MET.energy_distance(P[p], REAL_EVAL[p]) for p in eval_perts if p in P]
        res[arm] = {"n_perts": len(e), "median_energy_to_truth": float(np.median(e))}
        print(f"  {arm:<16} median energy(pred, real) = {res[arm]['median_energy_to_truth']:.4f}  "
              f"(lower is better; cell-eval is the PRIMARY metric)", flush=True)

    if args.emit_adata:
        for arm, P in PRED.items():
            got = write_celleval_adatas(os.path.join(args.emit_adata, arm), P, REAL_EVAL, ctrl_te,
                                        args.line, args.dim)
            print(f"[cell-eval] {arm}: {len(got)} perts + {len(ctrl_te)} control cells -> "
                  f"{os.path.join(args.emit_adata, arm)}", flush=True)

    # §6gz-trainfull: the SELF-IDENTIFYING protocol receipt -- mode + a COMPUTED per-arm `undertrained` verdict,
    # from the SAME protocol.py the startup guard uses. `reportable()`/`quarantine_reason()` read it downstream,
    # so a non-production or undertrained run can never be silently quoted (the cell twin of the NLP receipt).
    _val_mode = ("state_val" if args.val_on_state_val
                 else "inductive" if args.val_inductive_frac > 0.0
                 else ("transductive_real" if args.val_target == "real" else "transductive")
                 if args.val_frac > 0.0 else "none")
    _protocol_receipt = PROTO.cell_receipt(
        mode=run_mode, steps=args.steps, eval_every=args.eval_every, val_frac=args.val_frac,
        val_metric=args.val_metric, early_stop_patience=args.early_stop_patience, val_mode=_val_mode, conv=CONV,
        early_stop_min_steps=args.early_stop_min_steps)
    if _protocol_receipt.get("undertrained") is True:
        _bad = [a for a, v in _protocol_receipt["arms"].items() if v.get("undertrained")]
        print(f"[protocol] *** {len(_bad)} arm(s) UNDERTRAINED at ceiling {args.steps}: {_bad}. These numbers are "
              f"LOWER BOUNDS -- raise --steps (or protocol.CELL_TRAIN_TO_FULL.ceiling) and re-run before quoting "
              f"as the headline. ***", flush=True)

    json.dump({"line": args.line, "truth": os.path.abspath(args.truth), "plate_filter": args.plate_filter,
               "train_plates": args.train_plates, "split_toml": os.path.abspath(args.split_toml),
               "teacher_sim": os.path.abspath(args.teacher_sim), "fewshot_test_only": args.fewshot_test_only,
               "inductive": args.inductive, "kd_space": args.kd_space, "null_teacher": args.null_teacher,
               "student_arch": args.student_arch, "steps": args.steps, "bs": args.bs, "dim": args.dim,
               "seed": args.seed, "n_drugs": n_drugs, "distill_mode": args.distill_mode,
               "param_total_m": float(param_total_m), "param_active_m": float(param_active_m),
               "flow_pairing": args.flow_pairing, "flow_rollout": args.flow_rollout,
               "flow_roll_steps": args.flow_roll_steps, "flow_lambda": args.flow_lambda,
               "flow_end_steps": args.flow_end_steps, "ode_steps": args.ode_steps, "ode_method": args.ode_method,
               "val_frac": args.val_frac, "eval_every": args.eval_every, "val_policy": args.val_policy,
               "val_target": args.val_target, "val_metric": args.val_metric,
               "val_inductive_frac": args.val_inductive_frac, "log_test_trace": bool(args.log_test_trace),
               "n_inductive_val_perts": len(ival_perts),
               # §val_on_state_val: which validation source selected the checkpoint, and how many of Arc's 56 VAL
               # drugs drove it (STATE's own protocol). Default (all sources off) => "state_val"?no: reflects the
               # active source, and n_state_val_perts == 0.
               "val_on_state_val": bool(args.val_on_state_val),
               "val_mode": _val_mode,
               "n_state_val_perts": len(sval_perts),
               "early_stop_patience": args.early_stop_patience,
               "early_stop_min_delta": args.early_stop_min_delta, "early_stop_ema": args.early_stop_ema,
               "early_stop_min_steps": args.early_stop_min_steps,
               "distill_residual": bool(args.distill_residual),
               "shape_gamma": args.shape_gamma, "shape_n_proj": args.shape_n_proj,
               "shape_var_gamma": args.shape_var_gamma, "shape_in_whitened": bool(args.shape_in_whitened),
               "shape_whiten_rank": args.shape_whiten_rank,
               "wkdf_gamma": args.wkdf_gamma, "wkdf_ratio": args.wkdf_ratio, "wkdf_eps": args.wkdf_eps,
               "wkdf_shape_gamma": args.wkdf_shape_gamma, "wkdf_shape_mode": args.wkdf_shape_mode,
               "reward_gamma": args.reward_gamma, "reward_scramble": bool(args.reward_scramble),
               "feat_gamma": args.feat_gamma, "featalign_scramble": bool(args.featalign_scramble),
               "huber_gamma": args.huber_gamma, "huber_delta": args.huber_delta,
               "teacher_denoise_rank": args.teacher_denoise_rank, "teacher_denoise_mode": args.teacher_denoise_mode,
               "fusion_mode": args.fusion_mode, "fusion_scramble": bool(args.fusion_scramble),
               "laplacian_gamma": args.laplacian_gamma, "laplacian_k": args.laplacian_k,
               "laplacian_normalized": args.laplacian_normalized, "laplacian_scramble": bool(args.laplacian_scramble),
               "whiten_rank": args.whiten_rank, "whiten_alpha": args.whiten_alpha,
               "whiten_shrink": args.whiten_shrink, "whiten_gmin": args.whiten_gmin,
               "whiten_gmax": args.whiten_gmax, "whiten_source": args.whiten_source,
               "mbar_l2_norm": (float(np.linalg.norm(mbar)) if mbar is not None else None),
               "convergence": CONV,
               "protocol": _protocol_receipt,     # §6gz-trainfull self-identifying receipt (mode + undertrained)
               "n_toml_test": len(test_names), "n_split_test": len(split["TEST"]),
               "n_split_train": len(split["TRAIN"]), "n_eval_perts": len(eval_perts),
               "n_real_train_perts": len(train_perts), "energy": res,
               # §rebut the realised calibration fold, so --offset_calib can read it instead of recomputing it
               "calib_frac": float(getattr(args, "calib_frac", 0.0)), "calib_perts": list(_calib_perts)},
              open(os.path.join(args.out, "summary.json"), "w"), indent=2)
    # PROVENANCE, so the no-leak claim is auditable FROM DISK: the exact perts each arm could see.
    np.savez_compressed(os.path.join(args.out, "provenance.npz"),
                        eval_perts=np.array(eval_perts, dtype=object),
                        real_train_perts=np.array(train_perts, dtype=object),
                        inductive_val_perts=np.array(sorted(ival_perts), dtype=object),  # §val_inductive (held-out drugs)
                        state_val_perts=np.array(sorted(sval_perts), dtype=object),      # §val_on_state_val (Arc's 56 VAL)
                        teacher_sup_perts=np.array(sorted(SIM), dtype=object),
                        toml_test=np.array(sorted(test_names), dtype=object),
                        toml_val=np.array(sorted(val_names), dtype=object),
                        gsel=gsel, ctrl_te_n=np.array([len(ctrl_te)]))
    print(f"\n[done] wrote {args.out}/summary.json + provenance.npz")
    print("  READ: `distilled` vs `realtrain` on Arc's cell-eval metrics, on the held-out perts. Above the bar "
          "=> the FM's pretraining transfers through KD. At the bar => the knowledge is real but our KD cannot "
          "move it (an OPD problem). Below `teacher` on everything => the ceiling is still the teacher.")


if __name__ == "__main__":
    main()
