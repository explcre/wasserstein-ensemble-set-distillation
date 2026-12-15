| Result | One-line message | File / theorem names | Proof idea |
|---|---|---|---|
| 1 | A mean-only metric cannot distinguish pooling from a barycenter. | [MeanCoincidence](Scdistill/MeanCoincidence.lean): `first_moment_coincidence` | Translate toward the weighted mean to lower transport cost. |
| 2 | Pearson deficit sees sideways error, with uniform quadratic weight. | [Angle](Scdistill/Angle.lean): `uniform_weighting`, `quotient_projector` | Orthogonal decomposition, Pythagoras, and scalar remainder bounds. |
| 3 | Removing sampling noise can recover only its energy. | [NoiseCap](Scdistill/NoiseCap.lean): `deficit_eq_bias_add_noise`, `first_moment_cap`, `cap_attainment` | The mean-zero cross term vanishes; projection contracts. |
| 4 | Averaging removes spread around the centroid. | [Pooling](Scdistill/Pooling.lean): `pooling_gain`, `expected_pooling_error`, `pairwise_disagreement` | Sum squared residuals; count diagonal and cross moments. |
| 5 | Disagreement measures finite pooling gain. | [Disagreement](Scdistill/Disagreement.lean): `disagreement_measures_gain` | Integrate result 4 and divide by K−1. |
| 6 | A shared correction removes aligned bias and preserves spread. | [SharedOffset](Scdistill/SharedOffset.lean): `shared_offset_correction`, `own_centroid_invariance`, `correction_commutes_with_pooling` | Cancel common noise and translate the centroid. |

Import `Scdistill`; theorem names have prefix `Scdistill.Clean`.
The supplement's Proofs section is the specification; measured numbers connect the results to
experiments and are not hypotheses.

**Notation.** `⟪x,y⟫` is the real inner product, `‖x‖` length, `c • x` scalar multiplication,
`∑ k` a finite sum, and `∫ ω, f ω ∂μ` an integral (expectation for probability μ).
`MemLp f 2 μ` means square integrability; `∀ᵐ ω ∂μ` means almost surely; `let` names a formula.
`K` denotes the real-valued cardinality of the finite index type; `mean` is its uniform centroid
and `disagreement` its Bessel-corrected S². `Cloud.mean` instead uses probability weights.

1. **Finite clouds:** nonnegative weights sum to one; the candidate minimizes over translations.
   Transport cost is the genuine infimum over couplings. This proves the finite-cloud claim for
   any mean-only score, without assuming existence of a barycenter or an optimal coupling.

2. **Centered vectors:** Δc ≠ 0 and 1+α > 0. Pearson correlation is their cosine.
   The theorem gives its exact value and remainder envelope, rather than a separate big-O limit;
   the coordinate corollary gives the projector formula, isolated-gene energy, and bounds.

3. **Fixed bias:** square-integrable, mean-zero errors on a probability space; A = ‖Δc‖² > 0.
   The ambient inner-product space is complete; S is the quotient subspace. `deficit` and `noise`
   are expected projected energies divided by 2A; both cap equalities are characterized almost surely.

4. **Nonempty finite family:** `pooling_gain` states the unnormalized ambiguity identity.
   Divide by K for the paper's gain. Common second moments a and c give c+(a−c)/K and 2(a−c);
   independence, exchangeability, and probability mass one are unnecessary.

5. **K ≥ 2:** the same square-integrability and common-moment hypotheses give E[S²] = a−c
   and gain (1−1/K)E[S²]. The result applies to correlated seeds or emitted blocks.

6. **Fixed common h:** the expected gain uses result 3's assumptions; translation and equal gains
   need only a nonempty finite family. The implementation estimates offsets per run and clips:
   its member/pool gains +0.0145/+0.0094 are not an equality test for one common h.

## Build and check

```sh
lake exe cache get && lake build
lake env lean Scdistill/Axioms.lean   # each theorem: [propext, Classical.choice, Quot.sound]
```

This library replaced an earlier, longer formalization of the same six results; a check that it implies the earlier headline theorems with identical statements was run during development. Neither the earlier library nor that check is part of this release: the files above are the complete, self-contained formalization.
