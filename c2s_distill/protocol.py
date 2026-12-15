"""SINGLE SOURCE OF TRUTH for the TRAIN-TO-FULL / BEST-VAL experimental protocol (§6gz-protocol-enforced).

WHY THIS MODULE EXISTS
----------------------
The protocol ("give every arm a ceiling high enough to converge, early-stop on a plateau, and KEEP the
checkpoint that maximised the *reported task metric* on a large held-out TRAIN slice") was previously
COPY-PASTED as an env-var block into each SLURM wrapper. Copy-paste drifted:

  * `slurm_gkd_opd.sh`      hardcoded `--max_steps 1500` and passed NO `--early-stop-patience`
  * `slurm_gkd_math{,_anynode}.sh` hardcoded `--max_steps 1500` and passed NO best-val flags at all
  * `--val-em-n` was 200 in some wrappers and 256 in others -> arms selected on DIFFERENT val signals

That is how the §6gz-power PCGrad runs ended up at 1500 steps with `bestval=None`, which cost a retracted
claim. The fix is structural: the numbers live HERE, exactly once; `gkd_math.py` ENFORCES them (fail-closed,
never silently coerced); the wrappers DERIVE them (`protocol.sh` -> `load_protocol <task>`); and
`tests/test_train_to_full_protocol.py` re-proves every wrapper still agrees.

WHAT "TRAIN TO FULL" MEANS HERE
-------------------------------
  ceiling      -- `--max_steps` is a BACKSTOP, not a budget: >= `TARGET_EPOCHS` epochs of optimiser steps.
  early stop   -- patience on the SELECTION metric ends the run at the plateau, so the ceiling is rarely hit.
  selection    -- the kept iterate is the one that maximised the REPORTED TASK METRIC (gsm8k exact-match /
                  dolly ROUGE-L) on a held-out slice carved from TRAIN (never from the test split).
  reliability  -- that slice is >= `MIN_VAL_RECORDS` records and the metric is scored on >= `VAL_EM_N` of
                  them, so the selector is low-variance (the §6gz-selnoise em_n=64 failure).

Stdlib-only ON PURPOSE: the SLURM wrappers execute this module (`python protocol.py --sh --task ...`) before
any heavy env is warm, and the guard must be able to fail in <1 s.

It also owns the OBSERVABILITY half of the protocol (§6gz-wandb-default): which W&B project a task family
logs to, and whether this node can reach W&B online. Same reason, same shape -- one definition, derived by
both the shell wrappers (`protocol.sh` -> `wandb_setup <family>`) and the Python logger (`wandb_logk`).
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import os
import shlex
import socket

# The effective batch, pinned across every node so the experiment does not change with the hardware.
# DEFINED HERE (and re-exported by gkd_trl) so the steps-per-epoch arithmetic below and the trainer cannot
# disagree about what one optimiser step consumes.
EFF_BATCH = 16


@dataclasses.dataclass(frozen=True)
class TrainToFullProtocol:
    """The canonical train-to-full/best-val knob values. ONE instance (`TRAIN_TO_FULL`) is the truth.

    Fields:
      target_epochs      -- epochs of optimiser steps the CEILING must cover (the backstop).
      min_epochs         -- the hard floor a production ceiling must clear; below this the run cannot
                            plausibly have converged, so the guard REFUSES to start.
      evals_per_epoch    -- best-val cadence, in evals per epoch (1 => patience spans ~`patience` epochs).
      val_frac           -- fraction of TRAIN held out for selection.
      min_val_records    -- the held-out slice must contain at least this many records.
      val_em_n           -- how many of those records the generation task metric is scored on each eval.
      select_val         -- which curve chooses the kept iterate. "em" = the reported TASK metric.
      early_stop_patience/min_delta/ema -- the plateau detector on the SELECTION metric.
      undertrained_frac  -- a run is UNDERTRAINED when it did not early-stop and its best iterate sits at or
                            beyond this fraction of the ceiling (i.e. it was still improving when the budget
                            ran out).
      convergence_frac   -- the fraction of the CEILING an EARLY STOP must reach before it may be called
                            convergence. Below it the stopper MISFIRED (§6gz-guard-audit H2): a run stopped at
                            10% of the budget while still improving is undertrained, not converged. Derived
                            from min_epochs/target_epochs so it moves with the two epoch knobs.
    """

    target_epochs: int = 30
    min_epochs: int = 10
    evals_per_epoch: int = 1
    val_frac: float = 0.05
    min_val_records: int = 256
    val_em_n: int = 256
    select_val: str = "em"
    early_stop_patience: int = 3
    early_stop_min_delta: float = 1e-3
    early_stop_ema: float = 0.3
    undertrained_frac: float = 0.9

    @property
    def convergence_frac(self) -> float:
        """Fraction of the ceiling an early stop must reach to count as convergence (min_epochs/target_epochs)."""
        return float(self.min_epochs) / float(self.target_epochs)


TRAIN_TO_FULL = TrainToFullProtocol()

# The REPORTED task metric per task. `select_val="em"` means "the generation metric named here", NEVER the
# held-out CE proxy -- selecting an arm on a metric it does not optimise is the §6gv-artifact false negative.
TASK_METRIC = {"gsm8k": "exact_match", "dolly": "rougeL"}

# WHICH WAY IS "BETTER", per validation metric -- the ONE table (§6gz-guard-audit). `monitor_health.py` used to
# carry a second copy as a bare `== "pearson_delta"` literal, which made every `energy`-selected run (m7's
# argparse DEFAULT) print "!! UNHEALTHY". A direction mistake silently INVERTS every verdict a monitor reaches,
# so it is defined once, here, and an unknown metric raises rather than guessing.
VAL_METRIC_HIGHER_BETTER = {
    "pearson_delta": True,     # cell: correlation of the predicted vs real perturbation delta
    "energy": False,           # cell: normalised energy distance to the real cloud
    "energy_norm": False,      # cell: same quantity under its W&B series name
    "exact_match": True,       # gsm8k task metric
    "rougeL": True,            # dolly task metric
    "f1": True,                # rBio positive-class F1
    "ce": False,               # the held-out gold-CE PROXY (a legitimate OBSERVED series, see below)
}

# Selectors a run may legitimately be selected on WITHOUT the monitor crying wolf. `energy` is here because it
# is a declared, separately audited arm-neutral selector for the cell family (tests/test_energy_selection_audit),
# not because it is the reported metric. Anything NOT listed is flagged: selecting on a metric you do not report
# is the §6gv/§6gz-wkdf-invalid defect. `ce` is deliberately ABSENT -- that is exactly the defect.
DECLARED_SELECTORS = frozenset({"pearson_delta", "energy", "energy_norm", "exact_match", "rougeL", "f1"})


def val_metric_higher_better(metric: str) -> bool:
    """Direction of a validation metric ('is a larger value better?'), failing loudly on an unknown one."""
    try:
        return bool(VAL_METRIC_HIGHER_BETTER[str(metric)])
    except KeyError:
        raise ProtocolViolation(
            f"FATAL[protocol]: unknown val metric {metric!r} (known: {sorted(VAL_METRIC_HIGHER_BETTER)}). "
            f"Declare its direction in protocol.VAL_METRIC_HIGHER_BETTER -- guessing inverts every verdict.")


# Nominal training-set sizes -- the epoch arithmetic that JUSTIFIES the pinned per-task numbers below.
#   gsm8k -- the HF `openai/gsm8k` main train split (7473 rows -> ~467 optimiser steps/epoch at EFF_BATCH 16).
#   dolly -- the released MiniLLM `dolly/raw.jsonl` (12435 rows minus 15 prompt-colliding -> ~776 steps/epoch).
NOMINAL_TRAIN_SIZE = {"gsm8k": 7473, "dolly": 12420}

# PINNED per-task ceiling and best-val cadence. These are the numbers the whole §6gz campaign is already
# running on, so every arm -- including the jobs in flight -- is selected on the IDENTICAL validation signal.
# They are ~`target_epochs` epochs and ~1 epoch respectively (see NOMINAL_TRAIN_SIZE); they are PINNED rather
# than recomputed per run so that a dataset-size wobble can never silently change the selection cadence
# mid-campaign. `min_ceiling(n_train)` (derived, below) is what the guard enforces as the hard floor.
TASK_CEILING = {"gsm8k": 13000, "dolly": 27000}      # ~28 / ~35 epochs
TASK_EVAL_EVERY = {"gsm8k": 450, "dolly": 900}       # ~1 epoch of optimiser steps


class ProtocolViolation(SystemExit):
    """Raised (as SystemExit, so an unguarded SLURM run dies with a non-zero status) when a PRODUCTION run is
    configured in a way that cannot produce a train-to-full, best-val-selected number."""


def steps_per_epoch(n_train: int, eff_batch: int = EFF_BATCH) -> int:
    """Optimiser steps needed to consume `n_train` records once at the pinned effective batch (>=1)."""
    return max(1, int(math.ceil(int(n_train) / float(eff_batch))))


def canonical_ceiling(task: str) -> int:
    """The pinned `--max_steps` BACKSTOP for a task (~`target_epochs` epochs of optimiser steps)."""
    return _lookup(TASK_CEILING, task, "ceiling")


def canonical_eval_every(task: str) -> int:
    """The pinned best-val cadence for a task (~1 epoch, so patience spans ~`patience` epochs)."""
    return _lookup(TASK_EVAL_EVERY, task, "eval cadence")


def _lookup(table: dict, task: str, what: str) -> int:
    """Read a pinned per-task protocol number, failing loudly on an unknown task (no silent default)."""
    try:
        return int(table[str(task)])
    except KeyError:
        raise ProtocolViolation(
            f"FATAL[protocol]: no canonical {what} for task {task!r}. Add it to protocol.py "
            f"(known tasks: {sorted(table)}) -- a new task must declare its protocol, not inherit one.")


def min_ceiling(n_train: int, proto: TrainToFullProtocol = TRAIN_TO_FULL,
                eff_batch: int = EFF_BATCH) -> int:
    """The lowest `--max_steps` a PRODUCTION run may be given: `min_epochs` epochs of optimiser steps."""
    return proto.min_epochs * steps_per_epoch(n_train, eff_batch)


def convergence_floor(ceiling, proto: TrainToFullProtocol = TRAIN_TO_FULL) -> int:
    """The earliest step at which an EARLY STOP may be believed to be convergence.

    `min_epochs` of the `target_epochs` the ceiling covers. Below this the run has not had enough optimiser
    steps for a plateau to mean anything, so a stop there is a STOPPER MISFIRE (§6gz-guard-audit H2: an
    `--early-stop-min-delta 1e9` run whose val metric IMPROVES at every eval was stopped at 1350/13000 and
    stamped `trained_to_full=true`). Derived from the ceiling rather than from `n_train` so the ONE convergence
    verdict is computable from the receipt fields alone (no dataset access at read time).
    """
    return int(math.ceil(int(ceiling) * proto.convergence_frac))


def early_stop_is_convergence(best_step, stop_step, ceiling,
                              proto: TrainToFullProtocol = TRAIN_TO_FULL) -> bool:
    """Did the plateau detector fire because the run CONVERGED, or did it MISFIRE? (§6gz-guard-audit H2)

    An early stop is convergence only when BOTH hold, and it FAILS CLOSED when either cannot be shown:
      1. `stop_step >= convergence_floor(ceiling)` -- the run actually trained for `min_epochs`; a stop at 10%
         of the budget is a misconfigured stopper, not a plateau.
      2. `best_step < stop_step` -- the val metric had ALREADY stopped improving when the stopper fired. If the
         best iterate IS the stop iterate, the run was still improving at the moment it was cut, which is the
         literal signature of the `--early-stop-min-delta 1e9` bypass.
    A missing `stop_step` (an old receipt that never recorded one) is NOT evidence of convergence, so it
    returns False -- an unprovable claim is refused, never assumed.
    """
    if stop_step is None or best_step is None or ceiling in (None, 0):
        return False
    if int(stop_step) < convergence_floor(ceiling, proto):
        return False
    return int(best_step) < int(stop_step)


def is_undertrained(best_step, early_stopped, ceiling,
                    proto: TrainToFullProtocol = TRAIN_TO_FULL, stop_step=None) -> bool:
    """EXPLICIT undertraining test -- computed, never left for a reader to infer.

    UNDERTRAINED when ANY of:
      * there is no selection curve at all (`best_step is None`) or no ceiling -- nothing to certify;
      * the plateau detector never fired and the best iterate sits at/after `undertrained_frac` of the ceiling
        => the run was still improving when the budget ran out, so its number is a LOWER BOUND;
      * the plateau detector DID fire but the stop was not convergence (`early_stop_is_convergence` above).
        This last clause is §6gz-guard-audit H2: before it, ANY early stop -- including one provoked by an
        absurd `--early-stop-min-delta` at 10% of the budget -- was silently accepted as convergence, and
        8 finished rBio runs were stamped `trained_to_full=true` on that basis.
    `stop_step` is the step training actually ended at; pass it whenever it is known (every real caller does,
    via `convergence_receipt`/`receipt`). Without it an early stop can never be certified as convergence.
    """
    if best_step is None or ceiling in (None, 0):
        return True          # no selection curve at all => we cannot claim the run trained to full
    if bool(early_stopped):
        return not early_stop_is_convergence(best_step, stop_step, ceiling, proto)
    return int(best_step) >= proto.undertrained_frac * int(ceiling)


def convergence_receipt(best_step, early_stopped, final_step, max_steps,
                        proto: TrainToFullProtocol = TRAIN_TO_FULL) -> dict:
    """Machine-readable convergence receipt -- the ONE implementation (gkd_trl re-exports it).

    Fields:
      max_steps    -- the optimiser-step CEILING the run was given.
      stop_step    -- the step training actually ended at (early-stop OR the ceiling).
      early_stopped-- the patience stopper fired (budget shortened by convergence, not exhausted).
      converged    -- the stop was a genuine PLATEAU, not a stopper misfire (`early_stop_is_convergence`).
      undertrained -- see `is_undertrained`: the relaunch signal.
    """
    stop = None if final_step is None else int(final_step)
    return {"max_steps": int(max_steps),
            "stop_step": stop,
            "early_stopped": bool(early_stopped),
            "converged": (bool(early_stop_is_convergence(best_step, stop, max_steps, proto))
                          if bool(early_stopped) else None),
            "undertrained": is_undertrained(best_step, early_stopped, max_steps, proto, stop_step=stop)}


def validate(task, max_steps, val_frac, val_em_n, select_val, early_stop_patience, eval_every,
             n_train=None, smoke=False, eval_only=False, early_stop_min_delta=None, early_stop_ema=None,
             proto: TrainToFullProtocol = TRAIN_TO_FULL):
    """FAIL-CLOSED guard: refuse to start a PRODUCTION run that cannot yield a train-to-full number.

    A run is PRODUCTION unless `smoke=True` (the explicit `--smoke` escape flag) or `eval_only=True` (it
    trains nothing). NOTHING IS SILENTLY COERCED: every violated knob is named, with the value to set, and
    `ProtocolViolation` (a SystemExit subclass) is raised.

    Args:
      task: "gsm8k" | "dolly" -- selects the reported task metric that `select_val` must match.
      max_steps/val_frac/val_em_n/select_val/early_stop_patience/eval_every: the run's knobs.
      early_stop_min_delta/early_stop_ema: the plateau detector's SENSITIVITY -- the two knobs that decide WHEN
               TRAINING ENDS (§6gz-guard-audit H2). Unguarded, `--early-stop-min-delta 1e9` stops a still-
               improving run at 10% of the ceiling and it is stamped `trained_to_full=true`. `None` means the
               caller did not supply them: that is itself a violation for a production run, because a guard
               that a caller can opt out of by omission guards nothing.
      n_train: #TRAIN records actually loaded. When given, the ceiling is checked against `min_ceiling(n_train)`
               and the held-out slice against `min_val_records`; when None (pre-data startup check) only the
               data-independent knobs are checked, and `validate` is expected to be called AGAIN with n_train.
      smoke/eval_only: the two non-production modes (both skip every check and are recorded in the receipt).
    Returns:
      "smoke" | "eval-only" | "production" -- the mode string that belongs in the metrics.json receipt.
    Raises:
      ProtocolViolation: production run with a knob that makes train-to-full/best-val impossible.
    """
    if eval_only:
        return "eval-only"
    if smoke:
        return "smoke"

    metric = TASK_METRIC.get(str(task), "the task metric")
    bad = []

    if float(val_frac) <= 0:
        bad.append(f"--val_frac={val_frac}: no held-out slice => NO best-val selection (the run would report "
                   f"the FINAL iterate). Set --val_frac {proto.val_frac}.")
    if str(select_val) != proto.select_val:
        bad.append(f"--select-val={select_val!r}: the kept iterate must be chosen by the REPORTED task metric "
                   f"({metric}), not a proxy. Set --select-val {proto.select_val}.")
    if int(val_em_n) < proto.val_em_n:
        bad.append(f"--val-em-n={val_em_n}: the selection metric would be scored on too few records to be a "
                   f"reliable selector (§6gz-selnoise). Set --val-em-n {proto.val_em_n} (minimum).")
    if int(early_stop_patience) < proto.early_stop_patience:
        bad.append(f"--early-stop-patience={early_stop_patience}: without a plateau detector the run cannot "
                   f"declare convergence. Set --early-stop-patience {proto.early_stop_patience}.")
    # THE TWO KNOBS THAT DECIDE WHEN TRAINING ENDS (§6gz-guard-audit H2). They are as load-bearing as patience:
    # an over-large min_delta makes EVERY eval look like a plateau, so the stopper fires while the run is still
    # improving; an ema >= 1 is not a smoothing factor at all. Omission (None) is refused, not defaulted.
    if early_stop_min_delta is None:
        bad.append(f"--early-stop-min-delta was not passed to the guard: it decides WHEN training ends, so an "
                   f"unchecked value can stop a still-improving run at 10% of the ceiling and stamp it "
                   f"trained_to_full. Set --early-stop-min-delta {proto.early_stop_min_delta}.")
    elif float(early_stop_min_delta) > proto.early_stop_min_delta:
        bad.append(f"--early-stop-min-delta={early_stop_min_delta}: larger than the canonical "
                   f"{proto.early_stop_min_delta}, so real improvements are read as a plateau and the stopper "
                   f"MISFIRES (the 1350/13000 bypass). Set --early-stop-min-delta {proto.early_stop_min_delta}.")
    if early_stop_ema is None:
        bad.append(f"--early-stop-ema was not passed to the guard: it decides WHEN training ends. "
                   f"Set --early-stop-ema {proto.early_stop_ema}.")
    elif not (0.0 <= float(early_stop_ema) < 1.0):
        bad.append(f"--early-stop-ema={early_stop_ema}: must be in [0,1) to be a smoothing factor. "
                   f"Set --early-stop-ema {proto.early_stop_ema}.")
    want_every = canonical_eval_every(task)
    if int(eval_every) != want_every:
        bad.append(f"--eval_every={eval_every}: every arm of a task MUST be selected on the same cadence "
                   f"(otherwise the arms are selected on different validation signals). Set --eval_every "
                   f"{want_every} for task {task}.")
    # THE CEILING IS PINNED, NOT A FLOOR (§6gz-guard-audit H11). `MAX_STEPS=4680 sbatch ...` used to pass -- a
    # 10-epoch arm standing next to 28-epoch siblings, both stamped mode=production. Every arm of a task gets
    # the IDENTICAL budget; to change it, change TASK_CEILING here (once, for every arm), never per wrapper.
    want_ceiling = canonical_ceiling(task)
    if int(max_steps) != want_ceiling:
        bad.append(f"--max_steps={max_steps}: every arm of task {task} must be given the SAME pinned ceiling, "
                   f"or arms are compared at different budgets. Set --max_steps {want_ceiling} (change "
                   f"protocol.TASK_CEILING[{task!r}] if the whole campaign needs a different one).")
    if int(max_steps) < int(eval_every) * (int(early_stop_patience) + 2):
        bad.append(f"--max_steps={max_steps} with --eval_every={eval_every} and patience="
                   f"{early_stop_patience}: the ceiling allows fewer evals than patience needs, so the "
                   f"plateau detector can never fire. Raise --max_steps to at least "
                   f"{int(eval_every) * (int(early_stop_patience) + 2)}.")

    if n_train is not None:
        floor = min_ceiling(int(n_train), proto)
        if int(max_steps) < floor:
            bad.append(f"--max_steps={max_steps} is below the convergence floor {floor} "
                       f"({proto.min_epochs} epochs of {steps_per_epoch(int(n_train))} steps for "
                       f"{n_train} train records). Set --max_steps {canonical_ceiling(task)} "
                       f"(the pinned ~{proto.target_epochs}-epoch ceiling for {task}).")
        n_val = int(round(int(n_train) * float(val_frac)))
        if n_val < proto.min_val_records:
            need = proto.min_val_records / float(n_train)
            want = max(proto.val_frac, math.ceil(need * 1000) / 1000.0)
            if want > 1.0:
                # §6gz-guard-audit H12: with too few TRAIN records NO --val_frac can satisfy the minimum, and
                # the old advice was the impossible `--val_frac 1.280`. Say the true constraint instead.
                bad.append(f"--train-subset/{n_train} TRAIN records is too few to select on: even --val_frac 1.0 "
                           f"holds out {n_train} < {proto.min_val_records}. A production run needs at least "
                           f"{int(math.ceil(proto.min_val_records / (1.0 - proto.val_frac)))} TRAIN records "
                           f"(hold out {proto.min_val_records} and still have something to train on). Raise "
                           f"--train-subset, or run this low-data ablation with --smoke (unreportable).")
            else:
                bad.append(f"--val_frac={val_frac} holds out only {n_val} of {n_train} TRAIN records, below the "
                           f"{proto.min_val_records}-record minimum for a low-variance selector. Set --val_frac "
                           f"{want:.3f} or larger.")

    if bad:
        raise ProtocolViolation(
            "FATAL[protocol]: this is a PRODUCTION run (no --smoke) but it is NOT configured to train to full "
            "and select on the task metric. Fix the knob(s) below, or pass --smoke if this is deliberately a "
            "throwaway short run (it will be stamped smoke in metrics.json and must never be reported).\n  - "
            + "\n  - ".join(bad)
            + f"\n  canonical protocol: {describe(TRAIN_TO_FULL)}")
    return "production"


def describe(proto: TrainToFullProtocol = TRAIN_TO_FULL) -> str:
    """One-line human-readable summary of the canonical protocol (used in guard messages and logs)."""
    return (f"val_frac={proto.val_frac} val_em_n={proto.val_em_n} select_val={proto.select_val} "
            f"early_stop_patience={proto.early_stop_patience} eval_every=1 epoch "
            f"ceiling={proto.target_epochs} epochs (floor {proto.min_epochs})")


def receipt(mode, task, ceiling, eval_every, val_frac, val_em_n, select_val, early_stop_patience,
            early_stopped=None, stop_step=None, best_step=None, n_val_records=None, n_train=None,
            proto: TrainToFullProtocol = TRAIN_TO_FULL) -> dict:
    """The `protocol` block written into EVERY metrics.json -- a SELF-IDENTIFYING receipt.

    A future reader must never be able to mistake a 1500-step final-checkpoint number for a train-to-full
    best-val one, so the block carries the mode, every knob that was actually in force, WHICH metric selected
    the kept checkpoint, and the computed `undertrained` verdict.
    """
    undertrained = (None if mode != "production"
                    else is_undertrained(best_step, early_stopped, ceiling, proto, stop_step=stop_step))
    return {
        "mode": mode,                                   # production | smoke | eval-only
        "task": str(task),
        "select_metric": TASK_METRIC.get(str(task)),    # the metric the kept ckpt was chosen by
        "ceiling": (None if ceiling is None else int(ceiling)),
        "eval_every": (None if eval_every is None else int(eval_every)),
        "val_frac": float(val_frac),
        "val_em_n": int(val_em_n),
        "select_val": str(select_val),
        "early_stop_patience": int(early_stop_patience),
        "n_train": (None if n_train is None else int(n_train)),          # after --train-subset
        "n_val_records": (None if n_val_records is None else int(n_val_records)),
        "early_stopped": (None if early_stopped is None else bool(early_stopped)),
        "stop_step": (None if stop_step is None else int(stop_step)),
        "best_step": (None if best_step is None else int(best_step)),
        "undertrained": undertrained,
        "trained_to_full": (None if undertrained is None else (not undertrained)),
        "canonical": describe(proto),
    }


# =============================================================================================================
# CELL FAMILY -- the SAME train-to-full / best-val protocol for the STATE perturbation students (§6gz-trainfull)
#
# WHY A SECOND PROTOCOL OBJECT. The cell trainer (`experiments/m7_fewshot_distill.py`) answers a DIFFERENT
# question than the NLP one (does a distilled drug-conditioned student predict a HELD-OUT perturbation?), so its
# knobs differ: the REPORTED metric is `pearson_delta` (Arc's cell-eval delta-correlation, computed bit-exact
# in-process), the selection slice is a within-cloud CELL holdout (`--val_frac`), and natural convergence is far
# longer (hundreds of thousands of optimiser steps, not thousands). But the STRUCTURE is identical to the NLP
# side: pin the knobs HERE once, ENFORCE them fail-closed in the trainer (`validate_cell`), DERIVE them in the
# wrapper, and stamp a receipt (`cell_receipt`) whose `undertrained` verdict is COMPUTED -- so
# `tests/test_train_to_full_protocol.py` re-proves every cell wrapper agrees, exactly as it does for gkd_math.
#
# WHY THE CEILING IS 500k AND PATIENCE 45 (§6gz-rigor-undertrained -- the defect this fixes). The §6gz campaign
# ran the decisive 2x2 + teacher-lever at a 200k ceiling. With patience 45 and eval_every 1000 the plateau
# detector needs peak+45k steps of no-improvement to fire, so any arm whose val-pearson peaks after ~155k CANNOT
# early-stop before 200k -- and 10/38 reported arms did exactly that (early_stopped=False, best_step at/near the
# ceiling), making their numbers LOWER BOUNDS. The observed peaks were <=190k, so peak+45k <= 235k; a 500k
# backstop leaves >265k of headroom past the latest observed peak. This is not a guess: the 259160 / 259146 logs
# show EVERY converging arm early-stopping 45k past its peak (distilled peak29k/stop74k, realtrain peak69k/
# stop117k, distilled_wkdf peak90k/stop128k, ...), and the two undertrained arms are exactly the two that peaked
# >155k (distilled_plus_shape 190k, distilled_plus_wkdf 170k). So at 500k the stopper fires BEFORE the ceiling
# for every arm -- the definition of trained-to-full. If a future arm STILL hits the ceiling, raise
# CELL_TRAIN_TO_FULL.ceiling HERE (once, for every arm), never per-run; the receipt's `undertrained` flag is
# what makes that necessary and visible.
#
# §trainfull-patience200 HARDENING (2026-07-27, the current defaults). The patience-45 campaign APPEARED to
# converge (every reported arm early_stopped=True with final-step val ~= peak val, stopping 90-286k << the 500k
# ceiling), so 45 evals of no-improvement plausibly captured the plateau. But the user asked for a stronger
# safeguard + proof. Two knobs change, both STRICTLY CONSERVATIVE -- they can only make a run train LONGER, never
# shorter, so a genuinely-converged result cannot get WORSE, only be confirmed/extended:
#   patience 45 -> 200            train 200 (was 45) evals of no EMA-improvement before declaring a plateau.
#   early_stop_min_steps = 120000 NEW floor: a stop may not fire before 120k steps, so no run halts on an early
#                                 noise-plateau in the first ~1/6 of training.
#   ceiling 500k -> 800k          the backstop RISES so patience 200 (peak + ~200k) does not force ceiling-hits:
#                                 typical peaks 150-260k + 200k patience + the 120k floor all fit under 800k, and
#                                 the guard's `steps >= eval_every*(patience+2)` (1000*202 = 202k) still passes.
# The point of the change is VALIDATION, not a new number: re-running the WKD-F headline + Fisher-SAM at
# patience 200 + min_steps 120k must reproduce the patience-45 numbers within noise (=> patience 45 was
# sufficient, the campaign's conclusions HOLD) or reveal a material rise (=> the campaign was undertrained).
# =============================================================================================================

# In-flight jobs submitted BEFORE this protocol landed run under the CURRENT m7_fewshot_distill.py (SLURM copies
# only the wrapper at submit time, not the trainer it calls). Enforcing train-to-full must not retroactively KILL
# work already queued at the old 200k ceiling, so these SLURM (array) job ids are GRANDFATHERED to mode=
# "grandfathered" (quarantined, never a headline) instead of fail-closed. TEMPORARY: remove an id once its array
# has drained. A new run gets a higher id and is fully enforced. (259190 featalign-run / 259191 featalign-null,
# both 200k pearson_delta -- §6gz-featalign-run.)
IN_FLIGHT_EXEMPT_JOBS = frozenset({"259190", "259191"})


@dataclasses.dataclass(frozen=True)
class CellTrainToFullProtocol:
    """The canonical train-to-full/best-val knob values for the CELL family. ONE instance
    (`CELL_TRAIN_TO_FULL`) is the truth. See the section header for why ceiling=500000 / patience=45.

    Fields:
      select_metric      -- the REPORTED cell metric the kept checkpoint MUST be chosen by (`pearson_delta`); the
                            `energy` selector is a declared, arm-neutral ABLATION selector (test_energy_selection_
                            audit), never the reported headline, so a production run selecting on it is quarantined.
      ceiling            -- the `--steps` BACKSTOP; the plateau detector fires first (justified above). A FLOOR, not
                            a pinned equality: a HIGHER ceiling with early-stop returns the IDENTICAL best-val
                            iterate, so the only failure mode is a ceiling too LOW to let an arm plateau.
      eval_every         -- best-val cadence (steps between val evals); pinned so every arm is selected on ONE signal.
      val_frac           -- fraction of each TRAIN-pert cloud's cells held out for selection (the transductive source).
      early_stop_patience/min_delta/ema -- the plateau detector on the SELECTION metric (shared set_distill/earlystop.py).
      early_stop_min_steps -- the FLOOR: an early stop MAY NOT fire before this many steps (§trainfull-patience200).
                            Patience is raised 45 -> 200 AND a stop is withheld below this floor, so a run trains far
                            longer on a plateau before declaring convergence -- a strictly conservative safeguard that
                            can only EXTEND training past the patience-45 trajectory, never shorten it.
      undertrained_frac  -- an arm is UNDERTRAINED when it did NOT early-stop OR its best iterate sits at/beyond this
                            fraction of the ceiling (still improving when the backstop ran out => a LOWER BOUND).
    """

    select_metric: str = "pearson_delta"
    ceiling: int = 800_000
    eval_every: int = 1_000
    val_frac: float = 0.15
    min_inductive_frac: float = 0.05     # floor for the held-out-DRUG sources (inductive); an ~empty 1e-9 slice
    #                                      cannot pass -- the analogue of the val_frac>=0.15 floor
    early_stop_patience: int = 200
    early_stop_min_delta: float = 1e-4
    early_stop_ema: float = 0.3
    early_stop_min_steps: int = 120_000   # §trainfull-patience200 HARDENING: an EARLY STOP MAY NOT FIRE before this
    #                                       many optimiser steps, so no run can declare convergence on an EARLY
    #                                       NOISE-PLATEAU (a flat patch in the first ~1/6 of training). The plateau
    #                                       detector still AGES its counter during the floor; the BREAK is simply
    #                                       withheld until step >= this. Purely conservative: it can only EXTEND a
    #                                       run past where patience-45 would have stopped, never truncate it.
    undertrained_frac: float = 0.95


CELL_TRAIN_TO_FULL = CellTrainToFullProtocol()

# The selectors a PRODUCTION cell run may be chosen on: ONLY the reported metric. `energy` is a legitimate,
# separately audited arm-neutral selector (tests/test_energy_selection_audit) but is NOT the reported cell
# headline, so an energy-selected run is a declared ablation (--allow-short), never a production one.
CELL_DECLARED_SELECTORS = frozenset({"pearson_delta"})


def describe_cell(proto: CellTrainToFullProtocol = CELL_TRAIN_TO_FULL) -> str:
    """One-line human-readable summary of the canonical CELL protocol (used in guard messages and receipts)."""
    return (f"select_metric={proto.select_metric} val_frac={proto.val_frac} eval_every={proto.eval_every} "
            f"early_stop_patience={proto.early_stop_patience} early_stop_min_delta={proto.early_stop_min_delta} "
            f"early_stop_ema={proto.early_stop_ema} early_stop_min_steps={proto.early_stop_min_steps} "
            f"ceiling={proto.ceiling} (backstop; early-stop fires first, but never before min_steps)")


def cell_is_undertrained(best_step, early_stopped, ceiling, stop_step=None,
                         proto: CellTrainToFullProtocol = CELL_TRAIN_TO_FULL) -> bool:
    """EXPLICIT cell-arm undertraining test -- computed, never left for a reader to infer (§6gz-rigor-undertrained).

    UNDERTRAINED (the relaunch signal) when ANY of:
      * there is no selection curve (`best_step is None`) or no ceiling -- nothing to certify as trained-to-full;
      * the plateau detector did NOT fire (`early_stopped` false) -- the arm ran the full backstop, i.e. it was
        still improving (or noisily so) when the budget ended, so its number is a LOWER BOUND. At the pinned 500k
        backstop a genuinely converged arm early-stops ~45k past its peak (the 259160/259146 receipts), so a
        not-early-stopped arm is undertrained by construction -- the direct fix for the 10/38 arms that hit the
        old 200k ceiling with early_stopped=False;
      * it DID early-stop but its best iterate sits at/beyond `undertrained_frac` of the ceiling (the stop landed
        against the backstop -- ceiling too low even for the stopper).
    This is the §6gz-rigor-undertrained rule VERBATIM (`early_stopped==False OR best_step >= 0.95*ceiling`), plus
    the unprovable-claim guard (a missing best_step is refused, never assumed converged). It is DELIBERATELY
    stricter than the NLP `is_undertrained` on the not-early-stopped branch: the cell campaign sets the ceiling
    HIGH ENOUGH that convergence MUST manifest as an early stop, so `not early_stopped` is a still-improving
    signal here, whereas the NLP ceiling is a pinned equality an early-peaking arm may legitimately run out to.
    """
    if best_step is None or ceiling in (None, 0):
        return True
    if not bool(early_stopped):
        return True
    if stop_step is not None and int(best_step) >= int(stop_step):
        return True                                  # best IS the stop iterate => still improving when cut (misfire)
    return int(best_step) >= proto.undertrained_frac * float(ceiling)


def validate_cell(steps, val_metric, early_stop_patience, eval_every, val_frac,
                  val_inductive_frac=0.0, val_on_state_val=False,
                  early_stop_min_delta=None, early_stop_ema=None, early_stop_min_steps=None,
                  smoke=False, allow_short=False, eval_only=False, grandfathered=False,
                  proto: CellTrainToFullProtocol = CELL_TRAIN_TO_FULL):
    """FAIL-CLOSED guard: refuse to start a PRODUCTION cell run that cannot yield a train-to-full,
    pearson_delta-selected number. The cell twin of `validate()`; NOTHING IS SILENTLY COERCED.

    A run is PRODUCTION unless one of the four non-production modes is declared:
      smoke        -- the `--smoke` throwaway escape (skip every check).
      allow_short  -- a DECLARED non-train-to-full ablation (e.g. an energy-selected or short-ceiling exploratory
                      run); stamped mode=allow-short and quarantined from headline tables.
      eval_only    -- the run trains nothing (e.g. --dump_split).
      grandfathered-- an in-flight job submitted before this protocol landed (IN_FLIGHT_EXEMPT_JOBS); a WARNING,
                      not a fail, so enforcing the protocol does not retroactively kill queued work.

    Args mirror the m7 knobs: `steps` (--steps backstop), `val_metric` (--val_metric selector), `early_stop_
    patience/min_delta/ema`, `eval_every`, and the three mutually-exclusive validation SOURCES (`val_frac`
    within-cloud, `val_inductive_frac` held-out drugs, `val_on_state_val` Arc's VAL drugs) -- at least one must be
    active, or there is no best-val selection at all. `early_stop_min_delta`/`early_stop_ema` are the two knobs
    that decide WHEN training ends (the NLP-H2 defect, mirrored): omission (None) is a violation, not a default,
    and an over-large min_delta or an out-of-range ema stops a still-improving run.

    Returns: "smoke"|"allow-short"|"eval-only"|"grandfathered"|"production" -- the mode for the summary.json receipt.
    Raises: ProtocolViolation (a SystemExit subclass) naming every violated knob and the value to set.
    """
    if eval_only:
        return "eval-only"
    if smoke:
        return "smoke"
    if allow_short:
        return "allow-short"
    if grandfathered:
        return "grandfathered"

    bad = []
    if str(val_metric) != proto.select_metric:
        bad.append(f"--val_metric={val_metric!r}: the kept checkpoint MUST be chosen by the REPORTED cell metric "
                   f"({proto.select_metric}), not a proxy. `energy` is a declared arm-neutral ABLATION selector, "
                   f"never the reported headline. Set --val_metric {proto.select_metric} (or pass --allow-short to "
                   f"declare this an energy-selection ablation, unreportable as the headline).")
    has_source = (float(val_frac) > 0.0) or (float(val_inductive_frac) > 0.0) or bool(val_on_state_val)
    if not has_source:
        bad.append(f"no validation source: {proto.select_metric} SELECTS the checkpoint, so it needs a held-out "
                   f"slice. Set --val_frac {proto.val_frac} (within-cloud), or --val_inductive_frac>0 (held-out "
                   f"drugs), or --val_on_state_val (Arc's VAL drugs) -- else the run keeps the FINAL iterate.")
    elif float(val_frac) > 0.0 and float(val_frac) < proto.val_frac:
        bad.append(f"--val_frac={val_frac}: the within-cloud selection slice is below the reliable minimum "
                   f"{proto.val_frac}, so the noisy 70-pert selector is under-powered. Set --val_frac {proto.val_frac}.")
    elif float(val_inductive_frac) > 0.0 and float(val_inductive_frac) < proto.min_inductive_frac:
        bad.append(f"--val_inductive_frac={val_inductive_frac}: the held-out-drug selection slice is below the "
                   f"reliable minimum {proto.min_inductive_frac}, so the inductive selector is under-powered (an "
                   f"~empty slice would pass otherwise). Set --val_inductive_frac >= {proto.min_inductive_frac}.")
    if int(early_stop_patience) < proto.early_stop_patience:
        bad.append(f"--early_stop_patience={early_stop_patience}: too small to certify a plateau on the noisy val "
                   f"metric (0 = the unsafe default that never early-stops). Set --early_stop_patience "
                   f"{proto.early_stop_patience}.")
    if early_stop_min_delta is None:
        bad.append(f"--early_stop_min_delta was not passed to the guard: it decides WHEN training ends, so an "
                   f"unchecked value can stop a still-improving run. Set --early_stop_min_delta "
                   f"{proto.early_stop_min_delta}.")
    elif float(early_stop_min_delta) > proto.early_stop_min_delta:
        bad.append(f"--early_stop_min_delta={early_stop_min_delta}: larger than the canonical "
                   f"{proto.early_stop_min_delta}, so real improvements read as a plateau and the stopper MISFIRES. "
                   f"Set --early_stop_min_delta {proto.early_stop_min_delta}.")
    elif float(early_stop_min_delta) < 0.0:
        bad.append(f"--early_stop_min_delta={early_stop_min_delta}: a negative improvement threshold is not a "
                   f"plateau detector (the stopper never fires). Set --early_stop_min_delta {proto.early_stop_min_delta}.")
    if early_stop_ema is None:
        bad.append(f"--early_stop_ema was not passed to the guard: it decides WHEN training ends. "
                   f"Set --early_stop_ema {proto.early_stop_ema}.")
    elif not (0.0 <= float(early_stop_ema) < 1.0):
        bad.append(f"--early_stop_ema={early_stop_ema}: must be in [0,1) to be a smoothing factor. "
                   f"Set --early_stop_ema {proto.early_stop_ema}.")
    # §trainfull-patience200 THE EARLY-STOP FLOOR. A stop before this many steps would be a convergence claim on an
    # EARLY NOISE-PLATEAU (the first ~1/6 of training), so it is refused. Omission (None) is a violation like the
    # other end-timing knobs -- a floor a caller can drop by forgetting the flag is no floor. It must be at least the
    # canonical value (a LARGER floor is more conservative and allowed) and STRICTLY below the ceiling with room for
    # the patience window, or the stop could never fire.
    if early_stop_min_steps is None:
        bad.append(f"--early_stop_min_steps was not passed to the guard: it is the FLOOR below which no early stop "
                   f"may fire, so an unchecked run could halt on an early noise-plateau and be stamped "
                   f"trained_to_full. Set --early_stop_min_steps {proto.early_stop_min_steps}.")
    elif int(early_stop_min_steps) < proto.early_stop_min_steps:
        bad.append(f"--early_stop_min_steps={early_stop_min_steps}: below the canonical floor "
                   f"{proto.early_stop_min_steps}, so an early noise-plateau in the first ~1/6 of training could "
                   f"stop the run. Set --early_stop_min_steps {proto.early_stop_min_steps} (a larger floor is fine).")
    elif int(early_stop_min_steps) + int(eval_every) * (int(early_stop_patience) + 2) > int(steps):
        bad.append(f"--early_stop_min_steps={early_stop_min_steps} with --steps={steps}, --eval_every={eval_every} "
                   f"and patience={early_stop_patience}: the floor plus a full patience window "
                   f"({int(early_stop_min_steps) + int(eval_every) * (int(early_stop_patience) + 2)}) exceeds the "
                   f"ceiling, so an early stop could never fire above the floor. Raise --steps (canonical "
                   f"{proto.ceiling}).")
    if int(eval_every) != proto.eval_every:
        bad.append(f"--eval_every={eval_every}: every arm MUST be selected on the same cadence, or arms are "
                   f"selected on different validation signals. Set --eval_every {proto.eval_every}.")
    if int(steps) < proto.ceiling:
        bad.append(f"--steps={steps}: below the pinned train-to-full backstop {proto.ceiling}. The old 200k "
                   f"ceiling CLIPPED 10 arms that peaked <=190k (patience {proto.early_stop_patience} needs "
                   f"peak+~{proto.early_stop_patience * proto.eval_every // 1000}k steps to fire). Set --steps "
                   f"{proto.ceiling} (raise CELL_TRAIN_TO_FULL.ceiling in protocol.py if an arm still hits it).")
    if int(steps) < int(eval_every) * (int(early_stop_patience) + 2):
        bad.append(f"--steps={steps} with --eval_every={eval_every} and patience={early_stop_patience}: the "
                   f"backstop allows fewer evals than patience needs, so the plateau detector can never fire. "
                   f"Raise --steps to at least {int(eval_every) * (int(early_stop_patience) + 2)}.")

    if bad:
        raise ProtocolViolation(
            "FATAL[protocol]: this is a PRODUCTION cell run (no --smoke/--allow-short) but it is NOT configured to "
            "train to full and select on the reported cell metric. Fix the knob(s) below, or pass --allow-short if "
            "this is a deliberately non-train-to-full ablation (it will be stamped mode=allow-short in summary.json "
            "and must never be reported as a headline).\n  - " + "\n  - ".join(bad)
            + f"\n  canonical cell protocol: {describe_cell(proto)}")
    return "production"


def cell_receipt(mode, steps, eval_every, val_frac, val_metric, early_stop_patience,
                 val_mode=None, conv=None, early_stop_min_steps=None,
                 proto: CellTrainToFullProtocol = CELL_TRAIN_TO_FULL) -> dict:
    """The `protocol` block written into the CELL summary.json -- a SELF-IDENTIFYING receipt (cell twin of
    `receipt()`). `conv` is summary.json['convergence'] (arm-name -> {best_step, early_stopped, stop_step, ...});
    each TRAINED arm gets a COMPUTED `undertrained` verdict so no undertrained arm can be silently quoted, and the
    run-level `undertrained` is True iff ANY trained arm is undertrained (the relaunch signal). Reference arms
    (teacher/mean) train nothing and carry no convergence record, so they never appear in the verdicts. Because
    the block carries top-level `mode` and `undertrained`, the SAME `quarantine_reason`/`reportable` reader that
    guards the NLP artifacts guards these -- an undertrained or non-production cell run is refused downstream."""
    arms = {}
    any_under = False
    for name, c in (conv or {}).items():
        if not isinstance(c, dict):
            continue
        ceil_arm = c.get("ceiling") or int(steps)
        u = (None if mode != "production"
             else cell_is_undertrained(c.get("best_step"), c.get("early_stopped"), ceil_arm,
                                       stop_step=c.get("stop_step"), proto=proto))
        arms[name] = {"best_step": c.get("best_step"), "early_stopped": c.get("early_stopped"),
                      "stop_step": c.get("stop_step"), "ceiling": int(ceil_arm), "undertrained": u}
        if u is True:
            any_under = True
    return {
        "mode": mode,                                    # production | smoke | allow-short | eval-only | grandfathered
        "family": "cell",
        "select_metric": proto.select_metric,            # the metric a production run's kept ckpt MUST be chosen by
        "val_metric": str(val_metric),                   # the selector actually in force this run
        "ceiling": int(steps),
        "eval_every": int(eval_every),
        "val_frac": float(val_frac),
        "val_mode": val_mode,                            # transductive | transductive_real | inductive | state_val | none
        "early_stop_patience": int(early_stop_patience),
        "early_stop_min_steps": (None if early_stop_min_steps is None    # §trainfull-patience200 the early-stop FLOOR
                                 else int(early_stop_min_steps)),        #   in force this run (self-identifying)
        "arms": arms,                                    # per-arm COMPUTED undertrained verdict
        "undertrained": (None if mode != "production" else any_under),
        "trained_to_full": (None if mode != "production" else (not any_under)),
        "canonical": describe_cell(proto),
    }


# =============================================================================================================
# QUARANTINE -- the receipt is READ, not merely written (§6gz-guard-audit H3)
#
# `receipt()` stamps every metrics.json with mode/undertrained. The audit found that NOTHING downstream ever
# looked at that stamp: `grep -rn "protocol" <every aggregator>` returned zero hits, so a `--smoke` run landed
# in a results table indistinguishable from a train-to-full one. These two functions are the ONE reader; every
# aggregator/plot/report script calls `reportable()` (or `quarantine_reason()`) before quoting a number.
# =============================================================================================================
REPORTABLE_MODE = "production"


def quarantine_reason(metrics) -> str | None:
    """Why this metrics.json may NOT be quoted as a result -- or None if it may.

    `metrics` is the parsed metrics.json (or its "protocol" sub-block). Refuses, in order:
      * `mode != "production"`  -- a smoke / eval-only / `--allow-short` run; the number is a throwaway.
      * `undertrained is True`  -- the run never converged, so the number is a LOWER BOUND, not a result.
      * a missing `protocol` block -- an artifact produced BEFORE the receipt existed, whose protocol is
        unknown. Unknown is refused, not assumed good: that is how the 1500-step §6gz-power numbers got quoted.
    Returns a human-readable one-liner so the caller can print WHY a run was dropped (silent dropping is its
    own failure mode).
    """
    if not isinstance(metrics, dict):
        return "metrics.json is not a JSON object"
    block = metrics.get("protocol", metrics if "mode" in metrics else None)
    if not isinstance(block, dict):
        return ("no protocol receipt (pre-§6gz-protocol-enforced artifact): the ceiling, selector and "
                "convergence of this run are unknown, so it cannot be reported")
    mode = str(block.get("mode"))
    if mode != REPORTABLE_MODE:
        return f"mode={mode!r} (not {REPORTABLE_MODE!r}) -- a declared throwaway run, never reportable"
    if block.get("undertrained") is True:
        arms = block.get("arms")
        if isinstance(arms, dict):     # cell receipt: name the offending arm(s), not the (absent) top-level step
            bad = sorted(a for a, v in arms.items() if isinstance(v, dict) and v.get("undertrained") is True)
            return (f"undertrained=true (ceiling={block.get('ceiling')}; undertrained arm(s): {bad or '?'}) "
                    f"-- a lower bound, not a converged result")
        return (f"undertrained=true (best_step={block.get('best_step')} of ceiling={block.get('ceiling')}, "
                f"early_stopped={block.get('early_stopped')}) -- a lower bound, not a converged result")
    return None


def reportable(metrics) -> bool:
    """True iff this metrics.json may be quoted as a result (see `quarantine_reason` for the refusals)."""
    return quarantine_reason(metrics) is None


def run_reportable(run_dir):
    """(verdict, reason) for a CELL run DIRECTORY: load <run_dir>/summary.json and apply reportable()/
    quarantine_reason() to its receipt. Verdict is True (quotable), False (HAS a receipt but is refused --
    undertrained / non-production), or None (no readable summary.json, or a pre-protocol run with no receipt --
    UNCERTIFIED, distinct from a positive refusal). The m7/m8 cell aggregators call this and DROP the False rows
    (§6gz-guard-audit H3: the receipt is READ, not merely written) while loudly WARN-and-including the None
    rows (legacy dirs), so an undertrained arm can never be SILENTLY quoted as a headline."""
    import json as _json
    path = os.path.join(str(run_dir), "summary.json")
    try:
        m = _json.load(open(path))
    except Exception as e:
        return None, f"no readable summary.json ({e})"
    if not isinstance(m, dict) or not isinstance(m.get("protocol"), dict):
        return None, "no protocol receipt (pre-§6gz-trainfull run) -- uncertified"
    reason = quarantine_reason(m)
    return (reason is None), reason


def shell_exports(task: str, proto: TrainToFullProtocol = TRAIN_TO_FULL) -> str:
    """Emit the canonical protocol as shell assignments for the SLURM wrappers (`protocol.sh` evals this).

    Uses `: "${VAR:=default}"` so an operator's explicit `VAR=... sbatch ...` still wins -- but the Python
    guard then re-checks it, so a bad override FAILS the run instead of silently producing a short number.
    """
    lines = [
        f': "${{MAX_STEPS:={canonical_ceiling(task)}}}"',
        f': "${{EVAL_EVERY:={canonical_eval_every(task)}}}"',
        f': "${{VAL_FRAC:={proto.val_frac}}}"',
        f': "${{VAL_EM_N:={proto.val_em_n}}}"',
        f': "${{SELECT_VAL:={proto.select_val}}}"',
        f': "${{PATIENCE:={proto.early_stop_patience}}}"',
        "export MAX_STEPS EVAL_EVERY VAL_FRAC VAL_EM_N SELECT_VAL PATIENCE",
    ]
    return "\n".join(lines)


# =============================================================================================================
# W&B -- EVERY EXPERIMENT LOGS ITS VALIDATION CURVE, ONLINE, BY DEFAULT (§6gz-wandb-default)
#
# WHY THIS LIVES HERE. The user's standing requirement is that every experiment records the information needed
# to judge it -- above all the VALIDATION-METRIC CURVE -- to W&B, online, without anyone remembering to ask.
# The motivating waste: job 257112 burned 3 x 2h50m on an invalid comparison whose signature (an arm peaking at
# ~12% of the ceiling and never improving again) sat in the val trace within the first few thousand steps, but
# `summary.json` is written only at the END and W&B was off, so nothing was visible until the money was spent.
#
# ONLINE IS NOW CORRECT. Verified 2026-07-23: node-a, node-b AND node-c all reach api.wandb.ai. The old
# project rule ("compute nodes have no internet => offline + `wandb sync` from a login node") is OBSOLETE.
# Credentials come from ~/.netrc and are never in the repo.
#
# BUT LOGGING MAY NEVER KILL A RUN. `resolve_wandb_mode` PROBES the endpoint and falls back to `offline` (the
# run still lands on disk and can be `wandb sync`ed later) rather than letting an online `wandb.init` stall or
# raise inside a 12-hour GPU job. ONE implementation of that probe, used by the shell wrappers (via
# `wandb_shell_exports`) and by `wandb_logk._mode` alike -- the copy-paste that caused §6gz-protocol-enforced
# is not repeated here.
# =============================================================================================================
WANDB_HOST = "api.wandb.ai"          # the endpoint whose reachability decides online vs offline
WANDB_PORT = 443
WANDB_PROBE_TIMEOUT = 8.0            # seconds; a probe is not worth more of a job's startup than this
WANDB_FALLBACK_PROJECT = "scdistill"  # used when a caller names no family (wandb_logk.default_project agrees)

# The W&B project per TASK FAMILY. One name per family so a dashboard shows one campaign, and so a wrapper can
# never invent a project name of its own (the drift that made curves unfindable).
WANDB_PROJECTS = {
    "nlp": "visreg-nlp",         # gkd_math.py / gkd_frgtc.py / bstar_trl.py -- gsm8k + dolly
    "cell": "scdistill-cell",    # m7/m8 perturbation students + the C2S run_distill arm
    # image_kd runs mdistiller's/WKD's OWN tools/train.py, which calls `wandb.init(project=cfg.EXPERIMENT.PROJECT)`
    # -- so the project is decided by THEIR config, not by $WANDB_PROJECT. This entry mirrors the value in
    # image_kd/configs/**.yaml so the two cannot disagree; it also names an output subdirectory there, so it is
    # not free to rename (renaming it would move every run's checkpoints).
    "image": "cifar100_imgkd",
    "rbio": "scdistill-rbio",    # rBio reasoning-distillation arm
}


def wandb_project(family: str | None = None) -> str:
    """The W&B project for a task family ('nlp'|'cell'|'image'|'rbio'), failing loudly on an unknown one."""
    if family in (None, ""):
        return WANDB_FALLBACK_PROJECT
    try:
        return WANDB_PROJECTS[str(family)]
    except KeyError:
        raise ProtocolViolation(
            f"FATAL[protocol]: no W&B project for family {family!r} (known: {sorted(WANDB_PROJECTS)}). "
            f"Add it to protocol.WANDB_PROJECTS -- a new family must declare its project, not invent one.")


def wandb_reachable(host: str = WANDB_HOST, port: int = WANDB_PORT,
                    timeout: float = WANDB_PROBE_TIMEOUT) -> bool:
    """True iff a TCP connection to the W&B API opens from THIS node (route + DNS + firewall all fine).

    Deliberately a plain socket connect rather than an HTTP request: it needs no `curl`, no wandb import and no
    credentials, and finishes in milliseconds on a healthy node. Never raises.
    """
    try:
        with socket.create_connection((host, int(port)), timeout=float(timeout)):
            return True
    except Exception:
        return False


def resolve_wandb_mode(explicit: str | None = None) -> str:
    """The wandb mode to use: explicit arg > $WANDB_MODE > ONLINE if reachable else OFFLINE.

    This is the ONE place the online/offline decision is made. An unrecognised explicit/env value is returned
    UNCHANGED so the caller (wandb_logk) keeps its own warn-and-fall-back behaviour rather than being silently
    second-guessed here.
    """
    return resolve_wandb_mode_why(explicit)[0]


def resolve_wandb_mode_why(explicit: str | None = None) -> tuple:
    """`(mode, why)` -- the mode AND the REASON it was chosen ("explicit" | "env" | "probe-ok" | "probe-fail").

    §6gz-guard-audit H9c: the shell block hardcoded "api.wandb.ai unreachable" in its offline notice, so an
    operator's explicit `WANDB_MODE=offline` was reported in the job log as a network failure that never
    happened. A notice must be based on WHY, so it is carried alongside the decision instead of guessed.
    """
    if explicit and str(explicit).strip():
        return str(explicit).strip().lower(), "explicit"
    env = (os.environ.get("WANDB_MODE") or "").strip().lower()
    if env:
        return env, "env"
    return ("online", "probe-ok") if wandb_reachable() else ("offline", "probe-fail")


def wandb_shell_exports(family: str | None = None) -> str:
    """Emit the W&B block a SLURM wrapper evals (`protocol.sh` -> `wandb_setup <family>`).

    Sets, in the sourcing shell: `WANDB` (1/0), `WANDB_FLAG` (`--wandb` or empty -- append it verbatim to the
    trainer invocation), `WANDB_MODE` and `WANDB_PROJECT`. DEFAULT IS ON: an operator opts out with
    `WANDB=0 sbatch ...`, which is loud (it prints) and never silent. The endpoint is probed only when logging
    is actually on, so an opted-out run pays nothing.

    THREE INHERITED-ENVIRONMENT HOLES this closes (§6gz-guard-audit H9; `sbatch --export=ALL` means the
    submitting shell's environment reaches every job):
      H9a  an inherited `WANDB_MODE=disabled` used to yield `WANDB=1 --wandb` with NOTHING recorded anywhere,
           while the job log asserted "the run still lands on disk". `disabled` is now treated as the opt-out
           it is: WANDB=0, empty flag, and the log says so.
      H9b  an inherited `WANDB_PROJECT` silently replaced EVERY family's project and was printed as if it were
           the family's own. The FAMILY project now always wins and the ignored override is warned about.
      H9c  the offline notice is based on WHY offline was chosen, so an explicit choice is never reported as a
           network failure.
    """
    on = str(os.environ.get("WANDB", "1")).strip().lower() not in ("0", "", "no", "false", "off")
    project = wandb_project(family)                 # the FAMILY's project ALWAYS wins (H9b)
    q = shlex.quote(project)
    inherited = (os.environ.get("WANDB_PROJECT") or "").strip()
    pre = ([f'echo "[wandb] WARNING: ignoring inherited WANDB_PROJECT={shlex.quote(inherited)}; this is a '
            f'{family} run so its curve belongs in {q} (sbatch --export=ALL leaks your shell env)" >&2']
           if inherited and inherited != project else [])

    mode, why = resolve_wandb_mode_why()
    if not on or mode == "disabled":
        reason = ("WANDB=0" if not on else
                  f"WANDB_MODE=disabled inherited from the submitting shell ({why})")
        return "\n".join(pre + [
            'WANDB=0', 'WANDB_FLAG=""', "export WANDB WANDB_MODE=disabled", f"export WANDB_PROJECT={q}",
            f'echo "[wandb] OFF for this run ({reason}) -- NO curve will be recorded anywhere '
            f'(disabled writes nothing to disk either)."',
        ])
    if mode == "online":
        note = f'echo "[wandb] ONLINE -> project {project} (val curve is live while the job runs)"'
    else:
        _cause = (f"{WANDB_HOST} unreachable" if why == "probe-fail" else
                  f"WANDB_MODE=offline chosen explicitly ({why}); the endpoint was NOT probed")
        note = (f'echo "[wandb] {_cause} -> WANDB_MODE=offline; the run still lands on disk '
                f'(sync later: wandb sync <save_dir>/wandb/offline-run-*)" >&2')
    return "\n".join(pre + [
        "WANDB=1", 'WANDB_FLAG="--wandb"', f"export WANDB WANDB_MODE={mode}", f"export WANDB_PROJECT={q}", note,
    ])


def _main() -> None:
    """CLI: `python protocol.py --sh --task gsm8k` / `--wandb-sh --family nlp` print the shell blocks."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", default="gsm8k", choices=sorted(TASK_CEILING))
    ap.add_argument("--sh", action="store_true", help="emit shell assignments instead of a human summary")
    ap.add_argument("--wandb-sh", action="store_true", help="emit the W&B shell block (see --family)")
    ap.add_argument("--family", default=None, choices=sorted(WANDB_PROJECTS),
                    help="task family whose W&B project to use (nlp|cell|image|rbio)")
    a = ap.parse_args()
    if a.wandb_sh:
        print(wandb_shell_exports(a.family))
        return
    print(shell_exports(a.task) if a.sh else
          f"{a.task}: {describe()} ceiling={canonical_ceiling(a.task)} "
          f"eval_every={canonical_eval_every(a.task)}")


if __name__ == "__main__":
    _main()
