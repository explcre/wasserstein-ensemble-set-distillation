"""§pertnorm-PROBE — is WKD-F's PER-PERTURBATION weighting mis-aligned with `pearson_delta`?

TRAINING-FREE, LEAK-FREE, CPU-only. A pre-GPU gate in the style of `beat_wkdf_probe.py` / `_fusion_gate.py`:
decide the mechanism on cheap evidence BEFORE spending GPU, and accept a negative as a valid outcome.

------------------------------------------------------------------------------------------------------------
THE MATH THIS TESTS

§6gz-beatwkdf-design established result (H): for the scored quantity, to second order in the error,

    1 - corr_g(Δ̂, Δ)  ≈  ‖P_⊥ η_c‖²  /  ( 2 ‖Δ_c‖² )                                          (H)

with η = Δ̂ - Δ, subscript c = centred over genes, and P_⊥ the projector onto the complement of the single
along-Δ (scale) direction. (Derivation: with a = Δ_c and η_c = αa + e_⊥, both <a+η_c, a> and ‖a+η_c‖ pick up
the same (1+α) factor, which cancels in the quotient, so the along-Δ part enters only at higher order.)

(H) contains TWO separate corrections to WKD-F's mean leg, which is the unweighted  Σ_p ‖η_p‖²:

  (C1) PER-DIRECTION:  P_⊥ removes 1 of G directions.  G = 2000, so this is an O(1/G) = 0.05% effect.
       This is exactly what a correlation/affine-invariant loss buys, and it is why §6gz-metalign-SCREEN
       measured only +0.0075 ± 0.0067 for WKD-F+corr. (C1) is essentially EXHAUSTED.

  (C2) PER-PERTURBATION:  the 1/‖Δ_{c,p}‖² denominator makes the metric weight each perturbation by the
       INVERSE SQUARED MAGNITUDE of its delta. WKD-F weights every perturbation's ABSOLUTE error equally.
       If ‖Δ_c‖ varies across perts by a factor R, the implied per-pert weights differ by R².
       *** (C2) HAS NEVER BEEN TESTED. Every reweighting tried here (Huber, Mahalanobis, precision/EB,
       DE-weighting) is PER-GENE. (H) is precisely the statement that per-GENE reweighting cannot help
       (the weights are uniform over the complement) -- it says NOTHING about per-PERT weighting. ***

This project's perts are 1138 drug-DOSE pairs (~380 drugs x 3 doses: 0.05 / 0.5 / 5.0 uM) plus many inert
drugs, so a priori ‖Δ_c‖ should span a wide range -- that is the premise this probe either confirms or kills.

------------------------------------------------------------------------------------------------------------
WHAT IS MEASURED (no student, no training)

On the m7-faithful 70 held-out TEST perts of C32 on plate10, with the teacher's own delta as the predictor:

    Δᵗ_p = mean(teacher cells_p) - ctrl_mean        (the predictor whose error we analyse)
    Δ_p  = mean(real cells_p)    - ctrl_mean        (the reference the metric scores against)
    r_p  = 1 - corr_g(Δᵗ_p, Δ_p)                    (the ACTUAL per-pert metric deficit)

Three candidate SURROGATES for r_p, i.e. three candidate training losses:

    S_raw  = ‖η_p‖²                       <- WKD-F's mean leg (no C1, no C2)
    S_c1   = ‖P_⊥ η_p‖²                   <- + per-direction correction only  (what corr-KD buys)
    S_c2   = ‖P_⊥ η_p‖² / ‖Δᵗ_{c,p}‖²     <- + per-pert correction too        (H) in full  == THE PROPOSAL

GATE. A loss is a good surrogate iff it RANKS perts the way the metric does. So score each surrogate by its
Spearman and Pearson correlation with r_p ACROSS the 70 perts. If S_c2 tracks r_p substantially better than
S_raw, then re-weighting WKD-F's mean leg per-pert by 1/‖Δᵗ_c‖² makes the training loss a strictly better
proxy for the metric -- a first-order effect, unlike (C1)'s O(1/G).

LEAK-FREEDOM. The proposed WEIGHT uses ONLY ‖Δᵗ_c‖ (teacher quantities), so it is computable at training time
with no held-out information. Real deltas appear in this probe ONLY to form the analysis target r_p, exactly
as `beat_wkdf_probe.py` uses real deltas to compute its upper bounds. Nothing here trains.

NULL. `--null` shuffles the pert pairing between Δᵗ and Δ, which must destroy every surrogate's correlation
with r_p. Guards against a spurious "any monotone quantity tracks anything" artifact.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _point_probe_at_this_box(ssd: str) -> None:
    """Re-point `teacher_dispersion_probe`'s node-a-hardcoded paths at this box, then reuse its loaders VERBATIM.

    The probe module hardcodes SSD=$SCD_DATA (node-a). Rather than re-implement its cloud
    loading -- which is the m7-faithful path (Arc's split, plate10 filter, MIN_CELLS) and must not drift -- we
    rebind its module constants and call its own `load_eval_clouds()`.
    """
    import teacher_dispersion_probe as P

    P.SSD = ssd
    P.TRUTH = f"{ssd}/arc_data/tahoe_holdout_h5ad/c26.h5ad"
    P.TOML = f"{ssd}/arc_state_se/st_hvg_tahoe/fewshot/generalization.toml"
    P.SIM = f"{ssd}/scdistill_fewshot/C32_simulated_fewshot.h5ad"
    for name, path in (("TRUTH", P.TRUTH), ("TOML", P.TOML), ("SIM", P.SIM)):
        if not os.path.exists(path):
            raise SystemExit(f"FATAL: {name} not found at {path}")


def _centred(v: np.ndarray) -> np.ndarray:
    """Centre a (G,) vector over genes -- the operation Pearson applies before correlating."""
    return v - v.mean()


def _corr(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    ac, bc = _centred(a), _centred(b)
    den = np.linalg.norm(ac) * np.linalg.norm(bc)
    return float(ac @ bc / den) if den > eps else 0.0


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rho without a scipy dependency: Pearson on ranks (average ranks for ties)."""
    def ranks(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v), dtype=np.float64)
        r[order] = np.arange(1, len(v) + 1, dtype=np.float64)
        # average ties
        _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
        if (cnt > 1).any():
            sums = np.zeros(len(cnt)); np.add.at(sums, inv, r)
            r = (sums / cnt)[inv]
        return r
    return _corr(ranks(x), ranks(y))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ssd", default=os.environ.get("SCD_DATA", "data"), help="data root holding arc_data/, arc_state_se/, scdistill_fewshot/")
    ap.add_argument("--null", action="store_true", help="shuffle the teacher<->real pert pairing (control: must destroy all signal)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    _point_probe_at_this_box(args.ssd)
    import teacher_dispersion_probe as P

    eval_perts, REAL, SIM = P.load_eval_clouds()
    ctrl = P.CTRL_MEAN if hasattr(P, "CTRL_MEAN") else None
    if ctrl is None:  # derive the plate10 control mean the same way m7 scores (ctrl_te)
        import beyond_teacher_probe as B
        B.TRUTH, B.TOML, B.SIM = P.TRUTH, P.TOML, P.SIM
        _plates, ctrl = B.per_plate_ctrl_means()
    ctrl = np.asarray(ctrl, dtype=np.float64).ravel()

    rng = np.random.default_rng(args.seed)
    perts = list(eval_perts)
    order = rng.permutation(len(perts)) if args.null else np.arange(len(perts))

    rows = []
    for i, p in enumerate(perts):
        t = np.asarray(SIM[p], dtype=np.float64)
        rl = np.asarray(REAL[perts[order[i]]], dtype=np.float64)
        if t.ndim == 2:
            t = t.mean(axis=0)
        if rl.ndim == 2:
            rl = rl.mean(axis=0)
        dt = t - ctrl                       # teacher mean-delta (the predictor)
        dr = rl - ctrl                      # real mean-delta    (the metric's reference)
        dtc, drc = _centred(dt), _centred(dr)
        ndt, ndr = np.linalg.norm(dtc), np.linalg.norm(drc)
        if ndt < 1e-9 or ndr < 1e-9:
            continue

        r = 1.0 - _corr(dt, dr)             # the ACTUAL per-pert metric deficit

        eta_c = dtc - drc                   # centred error
        u = drc / ndr                       # the along-Δ (free) direction, per (H)
        eta_perp = eta_c - (eta_c @ u) * u  # P_⊥ η

        rows.append(dict(pert=p, r=r, dt=dtc, dr=drc,
                         dnorm_t=float(ndt), dnorm_r=float(ndr)))

    n = len(rows)
    r = np.array([x["r"] for x in rows])
    dn = np.array([x["dnorm_t"] for x in rows])
    print(f"\n[probe] {n} held-out TEST perts, plate10{'  (NULL: pairing shuffled)' if args.null else ''}")
    print(f"[probe] teacher per-pert metric deficit r = 1-corr : mean {r.mean():.4f}  "
          f"=> teacher pearson_delta {1-r.mean():.4f}")

    # ---- (A) THE PREMISE: does the metric's implied per-pert weight actually vary? ----------------------
    q = np.percentile(dn, [0, 10, 50, 90, 100])
    print("\n=== (A) PREMISE — spread of the teacher centred delta norm ‖Δᵗ_c‖ across perts ===")
    print(f"  min {q[0]:.3f} | p10 {q[1]:.3f} | median {q[2]:.3f} | p90 {q[3]:.3f} | max {q[4]:.3f}")
    print(f"  CV = {dn.std(ddof=1)/dn.mean():.3f}    max/min ratio R = {q[4]/max(q[0],1e-9):.1f}")
    print(f"  => the metric's implied per-pert WEIGHT 1/‖Δᵗ_c‖² spans R² = {(q[4]/max(q[0],1e-9))**2:.0f}x")
    print(f"     (p90/p10 weight ratio = {(q[3]/max(q[1],1e-9))**2:.1f}x — the robust version)")
    print(f"  WKD-F weights all perts EQUALLY. For reference, (C1) is worth O(1/G) = {1/len(ctrl)*100:.3f}%.")

    # ---- (B) THE GATE: does per-pert reweighting help a CAPACITY-LIMITED fit of the teacher? ------------
    #
    # WHY NOT the naive "which surrogate correlates with r" test: it is CIRCULAR. With centred real a and
    # teacher b, and u = a/‖a‖, we have η_⊥ = (b-a) - ((b-a)·u)u = b - (b·u)u because a ∥ u. Hence
    #     ‖η_⊥‖² = ‖b‖²(1 - corr²)      =>      ‖η_⊥‖²/‖b‖² = 1 - corr² = r(2-r),
    # a strictly monotone function of r, so that "surrogate" scores Spearman 1.0 BY ALGEBRA while telling us
    # nothing about training. Any probe whose predictor IS the teacher and whose denominator IS the teacher's
    # own norm reconstructs the metric. It must be avoided.
    #
    # THE NON-CIRCULAR QUESTION. The student is CAPACITY-SATURATED (§capacity-ladder-P200: state_xs 0.886 ties
    # state_m 0.884), so it cannot fit all 417 teacher deltas exactly -- it must ALLOCATE limited capacity
    # across perts. Weighted least squares is precisely the statement of how that allocation is made. So:
    #
    #   fit a RANK-r approximation of the teacher delta matrix Dᵗ (P x G) -- the canonical capacity-limited
    #   estimator -- under (a) UNIFORM per-pert weights [= what WKD-F's mean leg does] versus
    #   (b) metric-consistent weights 1/‖Δᵗ_c‖² [= (H)'s per-pert term], then score BOTH against the REAL
    #   held-out deltas with the true metric.
    #
    # Weighted rank-r fit in closed form: row-scale by w^(1/2), truncate the SVD, un-scale. Minimises
    # Σ_p w_p ‖row_p - fit_p‖² over rank-r matrices. Uniform w recovers the plain SVD.
    # NON-CIRCULAR: the fit sees ONLY teacher rows and teacher-derived weights; REAL deltas appear only in the
    # score. LEAK-FREE for the same reason -- w_p uses ‖Δᵗ_c‖ alone.
    print("\n=== (B) GATE — capacity-limited (rank-r) fit of the teacher: uniform vs metric-consistent weights ===")
    DT = np.stack([np.asarray(x["dt"]) for x in rows])          # (P,G) teacher deltas
    DR = np.stack([np.asarray(x["dr"]) for x in rows])          # (P,G) real deltas (SCORING ONLY)
    w = 1.0 / (dn ** 2)                                          # metric-consistent per-pert weight, teacher-only
    w = w / w.mean()                                             # scale-free; only relative weights matter

    def rank_fit(M: np.ndarray, weights: np.ndarray | None, r_rank: int) -> np.ndarray:
        s = np.ones(M.shape[0]) if weights is None else np.sqrt(weights)
        U, S, Vt = np.linalg.svd(s[:, None] * M, full_matrices=False)
        approx = (U[:, :r_rank] * S[:r_rank]) @ Vt[:r_rank]
        return approx / s[:, None]

    def score(M: np.ndarray) -> float:
        """mean_p pearson_delta(fit_p, real_p) -- the reported metric, on the held-out real deltas."""
        return float(np.mean([_corr(M[i], DR[i]) for i in range(M.shape[0])]))

    print(f"  {'rank':>4} {'uniform w (WKD-F)':>18} {'metric w (1/‖Δᵗc‖²)':>21} {'paired Δ':>10}")
    gains = []
    for rk in (1, 2, 3, 5, 8, 12, 20, 35):
        if rk >= min(DT.shape):
            continue
        a_u, a_w = rank_fit(DT, None, rk), rank_fit(DT, w, rk)
        su, sw = score(a_u), score(a_w)
        gains.append(sw - su)
        print(f"  {rk:>4} {su:>18.4f} {sw:>21.4f} {sw-su:>+10.4f}")
    print(f"  (teacher itself, full rank, scores {1-r.mean():.4f} — the ceiling both fits approach)")

    best = max(gains) if gains else 0.0
    mean_gain = float(np.mean(gains)) if gains else 0.0
    print("\n=== VERDICT ===")
    print(f"  mean paired Δ over ranks {mean_gain:+.4f} | best {best:+.4f}")
    if args.null:
        print("  NULL run: the pairing is shuffled, so BOTH fits should collapse and Δ should be ~0.")
        print("  A large Δ here would mean the weighting exploits an artifact — do NOT trust the real run.")
    elif best > 0.005:
        print(f"  PASS: metric-consistent per-pert weights give a better capacity-limited fit (best {best:+.4f}).")
        print("  => WKD-F's mean leg is mis-weighted ACROSS PERTS at fixed capacity. Worth a GPU arm.")
    else:
        print(f"  FAIL/WEAK: reweighting buys at most {best:+.4f} at fixed capacity — inside GPU noise (se~0.026).")
        print("  Report the negative plainly; do NOT spend GPU. (Premise (A) can hold and this still fail:")
        print("   weights varying is necessary but NOT sufficient — the fit must actually reallocate usefully.)")


if __name__ == "__main__":
    main()
