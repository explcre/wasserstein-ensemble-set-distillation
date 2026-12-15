module

public import Scdistill.NoiseCap
public import Scdistill.Pooling

/-!
Averaging contracts a cloud around its center; a common correction translates it.
Translation helps when its alignment with the bias outweighs its own squared length.
Distances about the cloud's own centroid are unchanged, so pooling's gain is preserved.
-/

@[expose] public section

noncomputable section
open scoped BigOperators RealInnerProductSpace
open MeasureTheory
namespace Scdistill.Clean
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

section ExpectedCorrection
variable [CompleteSpace E]
variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
variable (S : Submodule ℝ E) [S.HasOrthogonalProjection] {A : ℝ} (hA : 0 < A)
variable (b h : E) (z : Ω → E) (hz : MemLp z 2 μ) (hzero : ∫ ω, z ω ∂μ = 0)
include hA hz hzero

/-- A shared correction helps exactly when its alignment with the bias pays for its energy.
Paper: Proposition 6; the implemented correction is on the helpful side,
gaining +0.0145 on members. -/
theorem shared_offset_correction :
    deficit S A μ b z - deficit S A μ (b - h) z =
      (2 * ⟪S.starProjection b, S.starProjection h⟫ - ‖S.starProjection h‖ ^ 2) / (2 * A) ∧
    (0 ≤ deficit S A μ b z - deficit S A μ (b - h) z ↔
      ‖S.starProjection h‖ ^ 2 ≤ 2 * ⟪S.starProjection b, S.starProjection h⟫) := by
  -- The identical noise terms cancel, leaving just the change in squared bias.
  rw [deficit_eq_bias_add_noise S A b z hz hzero,
    deficit_eq_bias_add_noise S A (b - h) z hz hzero, add_sub_add_right_eq_sub,
    ← sub_div, map_sub, norm_sub_sq_real]
  constructor
  · ring
  · rw [le_div_iff₀ (by positivity : 0 < 2 * A), zero_mul]
    ring_nf
    exact sub_nonneg
end ExpectedCorrection

section FiniteFamily
variable {ι : Type*} [Fintype ι] [Nonempty ι] (u : ι → E) (h : E)
local notation "K" => (Fintype.card ι : ℝ)

/-- A common translation moves the centroid equally and preserves residuals and disagreement.
Paper: Proposition 6; predicts no gain against the own centroid:
measured +0.0027 (t = 0.96), a tie. -/
theorem own_centroid_invariance :
    mean (fun k => u k - h) = mean u - h ∧
      (∀ k, (u k - h) - mean (fun l => u l - h) = u k - mean u) ∧
      disagreement (fun k => u k - h) = disagreement u := by
  have hm : mean (fun k => u k - h) = mean u - h := by
    -- Linearity of the mean and averaging a constant account for the common translation.
    have hK : K ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
    simp only [mean, Finset.sum_sub_distrib, smul_sub]
    congr 1
    rw [Finset.smul_sum, ← Finset.sum_smul]
    simp [hK]
  have hr (k : ι) : (u k - h) - mean (fun l => u l - h) = u k - mean u := by
    rw [hm]; abel
  exact ⟨hm, hr, by simp only [disagreement, hr]⟩

/-- A common correction gives the same gain to the average member and the pool.
Paper: Proposition 6, for one common h. The implemented offset is estimated per run,
so it also holds seed-specific error that pooling already removes; consistent with this,
it gains +0.0094 on the pool versus +0.0145 on members. -/
theorem correction_commutes_with_pooling :
    (∑ k, (‖u k‖ ^ 2 - ‖u k - h‖ ^ 2)) / K =
      ‖mean u‖ ^ 2 - ‖mean u - h‖ ^ 2 := by
  -- Proposition 4 has the same spread term before and after translation.
  obtain ⟨hm, _, _⟩ := own_centroid_invariance u h
  have h₁ := pooling_gain u
  have h₂ := pooling_gain (fun k => u k - h)
  simp only [hm, sub_sub_sub_cancel_right] at h₂
  have hK : K ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  rw [Finset.sum_sub_distrib, div_eq_iff hK]
  -- Subtract the two shared ambiguity identities, then divide by K.
  linarith
end FiniteFamily
end Scdistill.Clean
