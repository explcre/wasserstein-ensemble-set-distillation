module

public import Scdistill.Basic

/-!
Pooling keeps the centroid of the error arrows and removes their spread around it.
Expanding the squared sum counts K diagonal and K(K−1) off-diagonal terms.
Common second moments suffice; independence and exchangeability are unnecessary.
The resulting pool-size law underlies the paper's fit R² = 0.999.
-/
@[expose] public section

noncomputable section
open scoped BigOperators RealInnerProductSpace
open MeasureTheory
namespace Scdistill.Clean
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*} [Fintype ι] [Nonempty ι]
local notation "K" => (Fintype.card ι : ℝ)
variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

private lemma integrable_inner {f g : Ω → E} (hf : MemLp f 2 μ) (hg : MemLp g 2 μ) :
    Integrable (fun ω => ⟪f ω, g ω⟫) μ := by
  -- Cauchy–Schwarz bounds the cross term by a product of square-integrable norms.
  exact (hf.norm.integrable_mul hg.norm).mono'
    (hf.aestronglyMeasurable.inner hg.aestronglyMeasurable)
    (Filter.Eventually.of_forall fun ω => norm_inner_le_norm (f ω) (g ω))

/-- Pooling removes exactly the members' squared spread about their centroid.
Paper: Proposition 4(i); dividing this ambiguity identity by K gives the realized gain. -/
theorem pooling_gain (u : ι → E) :
    (∑ k, ‖u k - mean u‖ ^ 2) = (∑ k, ‖u k‖ ^ 2) - K * ‖mean u‖ ^ 2 := by
  -- The summed cross term is twice K times the centroid's squared norm.
  have hn : K ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have hm : (∑ i, u i) = K • mean u := by
    simp [mean, smul_smul, hn]
  simp_rw [norm_sub_sq_real]
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← sum_inner, hm]
  simp [real_inner_smul_left]
  ring

section CommonMoments
variable (U : ι → Ω → E) (hU : ∀ k, MemLp (U k) 2 μ)
variable (a c : ℝ) (ha : ∀ k, ∫ ω, ‖U k ω‖ ^ 2 ∂μ = a)
variable (hc : ∀ k l, k ≠ l → ∫ ω, ⟪U k ω, U l ω⟫ ∂μ = c)
include hU ha hc

/-- A pool of K members keeps cross moment c plus one K-th of their excess energy.
Paper: Proposition 4(ii); the pool-size law c+(a−c)/K separates shared and removable error. -/
theorem expected_pooling_error :
    (∫ ω, ‖mean (fun k => U k ω)‖ ^ 2 ∂μ) = c + (a - c) / K := by
  -- Integrate the double sum, then count diagonal and off-diagonal entries.
  classical
  have hn : K ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have hinner (i j : ι) := integrable_inner (hU i) (hU j)
  have hrow (i : ι) : (∑ j, ∫ ω, ⟪U i ω, U j ω⟫ ∂μ) =
      a + (K - 1) * c := by
    -- Start every entry at c, then add a−c on the diagonal.
    have hentry (j : ι) : (∫ ω, ⟪U i ω, U j ω⟫ ∂μ) =
        c + if j = i then a - c else 0 := by
      by_cases h : j = i
      · subst j; simp [ha]
      · rw [hc i j (Ne.symm h)]; simp [h]
    simp_rw [hentry]
    simp [Finset.sum_add_distrib]
    ring
  have hnorm (u : ι → E) : ‖mean u‖ ^ 2 =
      K⁻¹ ^ 2 * ∑ i, ∑ j, ⟪u i, u j⟫ := by
    unfold mean
    rw [← real_inner_self_eq_norm_sq, real_inner_smul_left, real_inner_smul_right]
    simp_rw [sum_inner, inner_sum]
    ring
  simp_rw [hnorm]
  rw [integral_const_mul]
  rw [integral_finsetSum _ (fun i _ => integrable_finsetSum _ (fun j _ => hinner i j))]
  simp_rw [integral_finsetSum _ (fun j _ => hinner _ j), hrow]
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  field_simp
  ring

omit [Fintype ι] [Nonempty ι]

/-- Two distinct members have expected squared distance twice their excess energy a−c.
Paper: Proposition 4(ii); measures a−c from seed pairs, used for Proposition 5's 26.4% share. -/
theorem pairwise_disagreement :
    ∀ k l, k ≠ l → (∫ ω, ‖U k ω - U l ω‖ ^ 2 ∂μ) = 2 * (a - c) := by
  intro i j hij
  -- A pair's squared difference has two diagonal terms and two cross terms.
  simp_rw [norm_sub_sq_real]
  have hcross := (integrable_inner (hU i) (hU j)).const_mul 2
  erw [integral_add ((hU i).norm.integrable_sq.sub hcross) (hU j).norm.integrable_sq,
    integral_sub (hU i).norm.integrable_sq hcross,
    integral_const_mul, ha, ha, hc i j hij]
  ring
end CommonMoments
end Scdistill.Clean
