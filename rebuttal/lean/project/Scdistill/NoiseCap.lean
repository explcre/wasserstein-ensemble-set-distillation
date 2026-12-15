module

public import Scdistill.Basic

/-!
At fixed emitted mean m, the error is a fixed bias b plus mean-zero sampling error z.
Projection preserves this decomposition, and the cross term has zero expectation.
Removing the fluctuations can recover their projected energy, but cannot remove the bias.
-/

@[expose] public section

noncomputable section
open scoped RealInnerProductSpace
open MeasureTheory
namespace Scdistill.Clean
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
variable (S : Submodule ℝ E) [S.HasOrthogonalProjection] (A : ℝ)

/-- Expected quadratic deficit for fixed bias b and sampling error z; A = ‖Δ_c‖². -/
def deficit (μ : Measure Ω) (b : E) (z : Ω → E) : ℝ :=
  (∫ ω, ‖S.starProjection (b + z ω)‖ ^ 2 ∂μ) / (2 * A)

/-- The projected sampling contribution to the quadratic deficit. -/
def noise (μ : Measure Ω) (z : Ω → E) : ℝ := (∫ ω, ‖S.starProjection (z ω)‖ ^ 2 ∂μ) / (2 * A)

variable [CompleteSpace E] [IsProbabilityMeasure μ]

/-- Mean-zero sampling error adds its projected variance to the fixed bias deficit.
Paper: Proposition 3; separates fixed bias from the removable sampling contribution. -/
theorem deficit_eq_bias_add_noise (b : E) (z : Ω → E)
    (hz : MemLp z 2 μ) (hzero : ∫ ω, z ω ∂μ = 0) :
    deficit S A μ b z = ‖S.starProjection b‖ ^ 2 / (2 * A) + noise S A μ z := by
  unfold deficit noise
  rw [← add_div]
  congr 1
  -- Square integrability on a probability space also gives a finite first moment.
  have hzint := hz.integrable (by norm_num : (1 : ENNReal) ≤ 2)
  have hp := S.starProjection.integrable_comp hzint
  have hi := (hp.const_inner (𝕜 := ℝ) (S.starProjection b)).const_mul 2
  -- The projected cross term has mean zero because E[z] = 0.
  have hc : (∫ ω, ⟪S.starProjection b, S.starProjection (z ω)⟫ ∂μ) = 0 := by
    rw [integral_inner hp, S.starProjection.integral_comp_comm hzint, hzero,
      map_zero, inner_zero_right]
  have hp2 := (S.starProjection.comp_memLp' hz).norm.integrable_sq
  simp_rw [map_add, norm_add_sq_real]
  erw [integral_add ((integrable_const (‖S.starProjection b‖ ^ 2)).add hi) hp2,
    integral_add (integrable_const _) hi]
  rw [integral_const_mul, hc]
  simp

section Cap
variable {A} (b : E) (z₁ z₂ : Ω → E) (hA : 0 < A)
variable (hz₁ : MemLp z₁ 2 μ) (hz₂ : MemLp z₂ 2 μ)
variable (hzero₁ : ∫ ω, z₁ ω ∂μ = 0) (hzero₂ : ∫ ω, z₂ ω ∂μ = 0)
include hA hz₁ hz₂ hzero₁ hzero₂

/-- At fixed mean, the gain equals removed noise and is capped by the old sampling energy.
Paper: Proposition 3; tested by caps 0.0063 and 0.0064 versus exact-score gain 0.0068. -/
theorem first_moment_cap :
    deficit S A μ b z₁ - deficit S A μ b z₂ = noise S A μ z₁ - noise S A μ z₂ ∧
      deficit S A μ b z₁ - deficit S A μ b z₂ ≤ noise S A μ z₁ ∧
      noise S A μ z₁ ≤ (∫ ω, ‖z₁ ω‖ ^ 2 ∂μ) / (2 * A) := by
  rw [deficit_eq_bias_add_noise S A b z₁ hz₁ hzero₁,
    deficit_eq_bias_add_noise S A b z₂ hz₂ hzero₂, add_sub_add_left_eq_sub]
  refine ⟨rfl, ?_, ?_⟩
  · -- The replacement noise has nonnegative energy.
    exact sub_le_self _ (div_nonneg (integral_nonneg fun _ => sq_nonneg _) (by positivity))
  · -- Orthogonal projection contracts each sampling error.
    apply div_le_div_of_nonneg_right _ (by positivity)
    apply integral_mono (S.starProjection.comp_memLp' hz₁).norm.integrable_sq hz₁.norm.integrable_sq
    intro ω
    exact pow_le_pow_left₀ (norm_nonneg _) (S.norm_starProjection_apply_le _) 2

/-- The projected cap is attained when new quotient noise vanishes; the raw cap is exact
when old noise lies in the quotient, in each case almost surely.
Paper: Proposition 3, attaining-the-cap remark; characterizes both equality cases. -/
theorem cap_attainment :
    (deficit S A μ b z₁ - deficit S A μ b z₂ = noise S A μ z₁ ↔
      ∀ᵐ ω ∂μ, S.starProjection (z₂ ω) = 0) ∧
    (noise S A μ z₁ = (∫ ω, ‖z₁ ω‖ ^ 2 ∂μ) / (2 * A) ↔ ∀ᵐ ω ∂μ, z₁ ω ∈ S) := by
  have hden : 2 * A ≠ 0 := ne_of_gt (by positivity)
  have hp₁ : Integrable (fun ω => ‖S.starProjection (z₁ ω)‖ ^ 2) μ :=
    (S.starProjection.comp_memLp' hz₁).norm.integrable_sq
  have hp₂ : Integrable (fun ω => ‖S.starProjection (z₂ ω)‖ ^ 2) μ :=
    (S.starProjection.comp_memLp' hz₂).norm.integrable_sq
  constructor
  · -- Nonnegative integrable energy has zero mean exactly when it vanishes almost surely.
    rw [(first_moment_cap S b z₁ z₂ hA hz₁ hz₂ hzero₁ hzero₂).1, sub_eq_self,
      noise, div_eq_zero_iff, or_iff_left hden]
    simpa [Filter.EventuallyEq] using integral_eq_zero_iff_of_nonneg (fun ω => sq_nonneg _) hp₂
  · -- Equality in projection contraction means the original vector lies in S.
    rw [noise, div_left_inj' hden, integral_eq_iff_of_ae_le hp₁ hz₁.norm.integrable_sq
      (Filter.Eventually.of_forall fun ω =>
        pow_le_pow_left₀ (norm_nonneg _) (S.norm_starProjection_apply_le _) 2)]
    apply Filter.eventually_congr
    filter_upwards [] with ω
    rw [sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _), ← S.mem_iff_norm_starProjection]
end Cap
end Scdistill.Clean
