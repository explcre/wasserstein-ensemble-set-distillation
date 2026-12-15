"""Shared patience-based early-stopper for the distillation training loops.

`_EarlyStopper` is a tiny, pure/stateful decision object (`update(val) -> bool`, no model/GPU/RNG) that both
distillation harnesses use to end training once a NOISY held-out val metric has genuinely plateaued, while a
generous step CEILING is left in place. It lives here (a dependency-free module both trees can import) so the
STATE/cell side (`experiments/m7_fewshot_distill.py`) and the C2S GKD side (`c2s_distill/gkd_trl.py`) share ONE
audited implementation instead of two drifting copies. `patience <= 0` DISABLES it (byte-identical no-op), which
is the default, so wiring it in never changes any existing run unless the knob is turned on.
"""


class _EarlyStopper:
    """Patience-based early-stopping on a NOISY val metric. A small, pure/stateful decision object, factored out
    of the training loop so it can be unit-driven with a synthetic val sequence (tests/test_m7_earlystop.py)
    independent of any GPU/model.

    DIRECTION (`mode`). `mode="min"` (DEFAULT) = LOWER IS BETTER, the normalised val ENERGY this trainer
    minimises -- BYTE-IDENTICAL to the original stopper (sign==+1, arithmetic unchanged). `mode="max"` = HIGHER
    IS BETTER, for the in-process val PEARSON_DELTA (§val_metric): it is scored by mapping the value through
    `sign=-1` so LOWER `sign*val` is always "better", and the identical Keras-EarlyStopping plateau logic then
    applies in one place (no duplicated branch). So a RISING-then-flat pearson never triggers a stop during the
    rise and stops ~patience evals into the plateau -- the mirror image of the energy case, proven in the tests.

    `patience <= 0` DISABLES it: `update()` ALWAYS returns False, so the trainer's loop is byte-identical to the
    no-early-stop code (the object is not even constructed when patience==0). This is the DEFAULT.

    NOISE ROBUSTNESS (the whole point -- the 70-pert val metric is noisy):
      * the improvement test is on an EMA-SMOOTHED signal (factor `ema` in [0,1); ema==0 => raw, no smoothing;
        higher => more smoothing), so a single noisy DIP does not look like real progress and a single noisy
        SPIKE does not trigger a stop.
      * only an improvement of MORE THAN `min_delta` below the running-best smoothed value RESETS the patience
        counter (Keras-EarlyStopping semantics); noise-sized wiggles below that threshold do NOT reset it, so
        patience cannot be held open forever by noise.
    Training STOPS once `patience` consecutive evals pass with no such improvement.
    """

    def __init__(self, patience: int = 0, min_delta: float = 1e-4, ema: float = 0.0, mode: str = "min"):
        if not (0.0 <= float(ema) < 1.0):
            raise ValueError(f"early_stop_ema must be in [0,1), got {ema!r}")
        if mode not in ("min", "max"):
            raise ValueError(f"_EarlyStopper mode must be 'min' or 'max', got {mode!r}")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.ema = float(ema)
        self.mode = mode
        self.sign = 1.0 if mode == "min" else -1.0   # map val -> sign*val so LOWER is always "better"
        self.smoothed = None        # running EMA of the (signed) val metric (None until the first update)
        self.best_smoothed = None   # smoothed value at the last >min_delta improvement (the running best)
        self.since_improve = 0      # evals since that last genuine improvement

    def update(self, val: float) -> bool:
        """Feed ONE val measurement (direction per `mode`); return True iff training should STOP now."""
        v = self.sign * float(val)   # sign==+1 for mode='min' (byte-identical); sign==-1 flips 'higher is better'
        self.smoothed = v if self.smoothed is None else self.ema * self.smoothed + (1.0 - self.ema) * v
        if self.best_smoothed is None or self.smoothed < self.best_smoothed - self.min_delta:
            self.best_smoothed = self.smoothed     # genuine improvement -> reset patience
            self.since_improve = 0
        else:
            self.since_improve += 1                # plateau / noise -> age the counter
        return self.patience > 0 and self.since_improve >= self.patience
