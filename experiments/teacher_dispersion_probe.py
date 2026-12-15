#!/usr/bin/env python
"""CPU probe: does correcting STATE's under-dispersion raise the DISTILLATION CEILING?

Context
-------
In the STATE cell-distillation study (EXPERIMENTS.md 6ea/6gs) the *teacher* arm --- Arc's
released STATE model's simulated cells (`C32_simulated_fewshot.h5ad`) --- has a FIXED
`median_energy_to_truth = 0.130`. That is the ceiling every student saturates and it is why
student scaling is flat. STATE is documented (EXPERIMENTS.md M1b) to UNDER-DISPERSE: its
per-gene spread is 0.61x real (std 0.45 vs 0.73).

Hypothesis: inflating the teacher's per-gene spread toward the real dispersion should lower
its energy distance to the real cells --- i.e. RAISE the ceiling.

What this script does (three numbers, all on the exact m7 eval clouds)
----------------------------------------------------------------------
  (0) BASELINE GATE. Reproduce m7's teacher `median energy(SIM_EVAL[p], REAL_EVAL[p])` over
      the eval perts, using the SAME energy fn (`metrics.energy_distance`, the BIASED
      V-statistic m7 calls at m7_fewshot_distill.py:1765) and the SAME data pairing/space.
      MUST land near 0.130; if not, the pairing is wrong and we STOP.
  (1) HONEST fixed inflation. Per eval pert, per teacher cell:
          cell <- mean_p + 1.64 * (cell - mean_p)
      where `mean_p` is the TEACHER's own per-gene mean for that pert and 1.64 = 1/0.61 is a
      FIXED constant from the documented under-dispersion. NO test truth is peeked at ->
      leak-free. This is the honest test of the hypothesis.
  (2) ORACLE / LEAKY upper bound. Per eval pert, per gene:
          factor_g = real_std_g / teacher_std_g   (estimated from REAL_EVAL[p] -- THE TEST TRUTH)
          cell <- mean_p + factor_g * (cell - mean_p)
      This PEEKS AT TEST VARIANCE and is therefore NOT a valid result. It is reported only to
      show the maximum achievable if per-gene dispersion were matched perfectly.

Correctness notes
-----------------
* Energy fn: imported `metrics.energy_distance` verbatim (NOT `energy_distance_unbiased`).
* Data loading is the faithful m7 path: same c26 ground truth, `--plate_filter plate10`,
  `--fewshot_test_only` TEST perts, `--dim 2000` (gene selection is the identity so held-out
  cells never touch it), `n_eval_cells=500`, `min_cells=100`, teacher clouds require >=20
  cells. Eval is deterministic (no shuffle, no seed) --- which is exactly why the m7 teacher
  ceiling is quoted as a single fixed 0.130.
* CPU-only; no torch/model is instantiated.

Run:
  cd experiments && python teacher_dispersion_probe.py
"""
from __future__ import annotations

import os
import sys

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

import metrics as MET  # noqa: E402  the EXACT energy fn m7 scores with (biased V-statistic)
from m7_fewshot_distill import load_fewshot_split, partition_perts  # noqa: E402  Arc's split, verbatim
from m1_drug_blindness import _cat_codes, _read_rows, CONTROL  # noqa: E402  h5 categorical/row readers

# ---- the exact m7 fewshot invocation (slurm_m7_fewshot.sh) --------------------------------------------------
SSD = os.environ.get("SCD_DATA", "data")
TRUTH = f"{SSD}/arc_data/tahoe_holdout_h5ad/c26.h5ad"                 # Arc's C32 ground truth, log1p
TOML = f"{SSD}/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml"  # Arc's fewshot split
SIM = f"{SSD}/scdistill_fewshot/C32_simulated_fewshot.h5ad"           # the fewshot STATE teacher's cells
LINE = "C32"
PLATE_FILTER = "plate10"
DIM = 2000            # == n_feat -> gene selection is the identity (no-op) on the eval clouds
MIN_CELLS = 100       # a TEST pert needs this many real cells on the eval plate to be scored
N_EVAL_CELLS = 500    # real held-out cells per TEST pert (the truth cloud)
MIN_SIM_CELLS = 20    # a teacher cloud needs this many cells to be an eval arm (m7:1371)

INFLATE = 1.0 / 0.61  # ~= 1.64, the FIXED honest constant from STATE's documented 0.61x under-dispersion


def inflate_isotropic(sim: np.ndarray, factor: float) -> np.ndarray:
    """Scale a teacher cloud's per-gene spread about its OWN per-gene mean by a scalar `factor`.

    cell -> mean + factor*(cell - mean). Leak-free: `mean` and the spread come only from the
    teacher's own cells. factor=1.64 recovers real spread IF STATE is uniformly 0.61x too tight.
    """
    mean = sim.mean(0, keepdims=True)
    return mean + factor * (sim - mean)


def inflate_pergene_oracle(sim: np.ndarray, real: np.ndarray) -> np.ndarray:
    """LEAKY per-gene std-match: factor_g = real_std_g / teacher_std_g (PEEKS at test truth `real`).

    Upper bound only -- shows the max the ceiling could move if dispersion were matched exactly.
    Genes with ~0 teacher spread keep factor 1 (nothing to rescale).
    """
    mean = sim.mean(0, keepdims=True)
    tstd = sim.std(0, keepdims=True)
    rstd = real.std(0, keepdims=True)
    factor = np.where(tstd > 1e-8, rstd / np.maximum(tstd, 1e-8), 1.0)
    return mean + factor * (sim - mean)


def perts_with_cells(dg_cats, dg_codes, mask, names, n_min):
    """{pert_name: sorted row indices} for perts in `names` with >= n_min cells under `mask`.

    Faithful copy of m7_fewshot_distill.main()'s nested helper (it is not importable).
    """
    from collections import Counter
    cnt = Counter(dg_codes[mask].tolist())
    out = {}
    for c, n in cnt.items():
        nm = dg_cats[c]
        if nm in names and n >= n_min:
            out[nm] = np.where(mask & (dg_codes == c))[0]
    return out


def load_eval_clouds():
    """Return (eval_perts, REAL_EVAL, SIM_EVAL) exactly as m7's teacher-ceiling scoring sees them."""
    # ---- ground truth: the TEST perts on plate10 (m7 lines 1200-1235, 1357) -------------------------------
    f = h5py.File(TRUTH, "r")
    cn_cats, cn_codes = _cat_codes(f, "cell_name")
    dg_cats, dg_codes = _cat_codes(f, "drugname_drugconc")
    pl_cats, pl_codes = _cat_codes(f, "plate")
    line_mask = cn_codes == cn_cats.index(LINE)
    eval_plate = pl_cats.index(PLATE_FILTER)
    eval_mask = line_mask & (pl_codes == eval_plate)

    test_names, val_names = load_fewshot_split(TOML, LINE)
    present = {dg_cats[c] for c in np.unique(dg_codes[line_mask])}
    split = partition_perts(present, test_names, val_names)

    # --fewshot_test_only: restrict eval to Arc's held-out TEST list that lives on the eval plate.
    eval_rows = perts_with_cells(dg_cats, dg_codes, eval_mask, split["TEST"], MIN_CELLS)
    eval_perts = sorted(eval_rows)
    print(f"[perts] EVAL {len(eval_perts)} TEST perts on {PLATE_FILTER} "
          f"(of {len(split['TEST'])} held-out) | dim {DIM} (gene-selection = identity)", flush=True)

    # DIM == n_feat -> gsel is the identity (m7 line 1332). Read only the eval rows we score on.
    xh = f["obsm"]["X_hvg"]
    assert xh.shape[1] == DIM, f"X_hvg has {xh.shape[1]} genes, expected {DIM} -> gsel would NOT be identity"
    REAL_EVAL = {p: _read_rows(xh, eval_rows[p][:N_EVAL_CELLS]).astype(np.float32) for p in eval_perts}
    f.close()

    # ---- teacher cells: SIM_EVAL[p] = teacher cloud for eval pert p (m7 lines 1364-1371) ------------------
    import anndata as ad
    S = ad.read_h5ad(SIM)
    sx = np.asarray(S.obsm["X_hvg"] if "X_hvg" in S.obsm else S.X, dtype=np.float32)
    sp = S.obs["drugname_drugconc"].astype(str).values
    SIM_EVAL = {p: sx[sp == p] for p in eval_perts if int((sp == p).sum()) >= MIN_SIM_CELLS}
    del sx, S
    return eval_perts, REAL_EVAL, SIM_EVAL


def median_energy(clouds: dict, REAL_EVAL: dict, eval_perts) -> tuple[float, dict]:
    """median over eval perts of MET.energy_distance(clouds[p], REAL_EVAL[p]); also per-pert dict."""
    per = {p: MET.energy_distance(clouds[p], REAL_EVAL[p]) for p in eval_perts if p in clouds}
    med = float(np.median(list(per.values()))) if per else float("nan")
    return med, per


def main() -> None:
    for path, what in [(TRUTH, "c26 truth"), (TOML, "split toml"), (SIM, "teacher sim")]:
        if not os.path.exists(path):
            raise SystemExit(f"MISSING {what}: {path}")

    eval_perts, REAL_EVAL, SIM_EVAL = load_eval_clouds()
    scored = [p for p in eval_perts if p in SIM_EVAL]
    print(f"[clouds] {len(scored)} eval perts have >= {MIN_SIM_CELLS} teacher cells (scored arms)\n", flush=True)

    # ---- (0) BASELINE GATE ---------------------------------------------------------------------------------
    base_med, base_per = median_energy(SIM_EVAL, REAL_EVAL, eval_perts)
    print("=" * 78)
    print(f"(0) TEACHER BASELINE  median energy(teacher, real) = {base_med:.4f}   (target m7 ceiling ~ 0.130)")
    gate_ok = abs(base_med - 0.130) <= 0.01
    print(f"    GATE |{base_med:.4f} - 0.130| = {abs(base_med - 0.130):.4f} "
          f"{'<= 0.01  PASS' if gate_ok else '>  0.01  FAIL -- pairing/space is wrong, STOPPING'}")
    print("=" * 78, flush=True)
    if not gate_ok:
        raise SystemExit("BASELINE did NOT reproduce 0.130 -- refusing to report inflation numbers.")

    # ---- (1) HONEST fixed 1.64 inflation (leak-free) -------------------------------------------------------
    honest = {p: inflate_isotropic(SIM_EVAL[p], INFLATE) for p in scored}
    honest_med, honest_per = median_energy(honest, REAL_EVAL, eval_perts)

    # ---- (2) ORACLE / LEAKY per-gene std-match (peeks at test) ---------------------------------------------
    oracle = {p: inflate_pergene_oracle(SIM_EVAL[p], REAL_EVAL[p]) for p in scored}
    oracle_med, oracle_per = median_energy(oracle, REAL_EVAL, eval_perts)

    print(f"\n(1) HONEST fixed x{INFLATE:.2f} inflation   median energy = {honest_med:.4f}   "
          f"(delta vs baseline {honest_med - base_med:+.4f})")
    print(f"    -> honest inflation {'LOWERS (ceiling RISES)' if honest_med < base_med else 'RAISES (ceiling WORSENS)'} "
          f"energy by {abs(honest_med - base_med):.4f}  ({100*(honest_med-base_med)/base_med:+.1f}%)")
    print(f"\n(2) ORACLE/LEAKY per-gene std-match  median energy = {oracle_med:.4f}   "
          f"(delta vs baseline {oracle_med - base_med:+.4f})")
    print("    *** LEAKY upper bound: factor = real_std/teacher_std PEEKS AT TEST VARIANCE. NOT a valid")
    print("    *** result -- only the max achievable if dispersion were matched perfectly.")

    # ---- per-pert delta summary ----------------------------------------------------------------------------
    hd = np.array([honest_per[p] - base_per[p] for p in scored])
    od = np.array([oracle_per[p] - base_per[p] for p in scored])
    print("\n--- per-pert energy deltas (pred - baseline; negative = lower energy = better) ---")
    print(f"  HONEST x{INFLATE:.2f}:  mean {hd.mean():+.4f} | median {np.median(hd):+.4f} | "
          f"min {hd.min():+.4f} | max {hd.max():+.4f} | frac improved {float((hd < 0).mean()):.2%}")
    print(f"  ORACLE     :  mean {od.mean():+.4f} | median {np.median(od):+.4f} | "
          f"min {od.min():+.4f} | max {od.max():+.4f} | frac improved {float((od < 0).mean()):.2%}")

    print("\n--- headline ---")
    print(f"  teacher baseline (GATE) : {base_med:.4f}  (reproduces 0.130: {gate_ok})")
    print(f"  honest fixed x{INFLATE:.2f}      : {honest_med:.4f}  ({honest_med - base_med:+.4f})")
    print(f"  oracle/leaky (INVALID)  : {oracle_med:.4f}  ({oracle_med - base_med:+.4f})")


if __name__ == "__main__":
    main()
