module

public import Mathlib.Analysis.InnerProductSpace.Projection.FiniteDimensional
public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.Tactic

/-!
Correlation measures an angle: sideways error turns a prediction, while parallel error
changes its length. After gene-centering removes the constant direction, orthogonal
projection onto Δ_c's complement isolates the quadratic deficit.
Pearson correlation of nonzero gene-centered vectors is exactly their cosine.
-/

@[expose] public section

noncomputable section
open scoped BigOperators RealInnerProductSpace
namespace Scdistill.Clean
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

private lemma scalar_deficit_bounds {x : ℝ} (hx : 0 ≤ x) :
    x / 2 - 3 * x ^ 2 / 8 ≤ 1 - 1 / Real.sqrt (1 + x) ∧
      1 - 1 / Real.sqrt (1 + x) ≤ x / 2 := by
  let t := Real.sqrt (1 + x)
  have ht : 0 < t := Real.sqrt_pos.mpr (by linarith)
  have ht1 : 1 ≤ t := Real.one_le_sqrt.mpr (by linarith)
  have hxt : x = t ^ 2 - 1 := by rw [Real.sq_sqrt (by linarith)]; ring
  change x / 2 - 3 * x ^ 2 / 8 ≤ 1 - 1 / t ∧ 1 - 1 / t ≤ x / 2
  -- The two gaps factor into nonnegative expressions for t ≥ 1.
  have hlower : 1 - 1 / t - (x / 2 - 3 * x ^ 2 / 8) =
      (t - 1) ^ 3 * (3 * t ^ 2 + 9 * t + 8) / (8 * t) := by
    rw [hxt]; field_simp; ring
  have hupper : x / 2 - (1 - 1 / t) = (t - 1) ^ 2 * (t + 2) / (2 * t) := by
    rw [hxt]; field_simp; ring
  constructor <;> apply sub_nonneg.mp
  · rw [hlower]; positivity
  · rw [hupper]; positivity

/-- Pearson deficit has uniform quadratic weight perpendicular to the true change.
Paper: Proposition 2; tested by the quadratic approximation recovering 0.938 × exact deficit. -/
theorem uniform_weighting (Δ_c η_c : E) (hΔ : Δ_c ≠ 0) :
    let α := ⟪η_c, Δ_c⟫ / ‖Δ_c‖ ^ 2
    0 < 1 + α →
    let P_perp := (ℝ ∙ Δ_c)ᗮ.starProjection
    let r_sq := ‖P_perp η_c‖ ^ 2 / ((1 + α) ^ 2 * ‖Δ_c‖ ^ 2)
    let corr := ⟪Δ_c + η_c, Δ_c⟫ / (‖Δ_c + η_c‖ * ‖Δ_c‖)
    corr = 1 / Real.sqrt (1 + r_sq) ∧
      r_sq / 2 - 3 * r_sq ^ 2 / 8 ≤ 1 - corr ∧ 1 - corr ≤ r_sq / 2 := by
  intro α hparallel P_perp r_sq corr
  let e := P_perp η_c
  have heq : e = η_c - α • Δ_c := by
    simp [e, P_perp, α, Submodule.starProjection_orthogonal_val, Submodule.starProjection_singleton,
      real_inner_comm Δ_c η_c]
  have he : ⟪e, Δ_c⟫ = 0 :=
    Submodule.mem_orthogonal_singleton_iff_inner_left.mp
      ((ℝ ∙ Δ_c)ᗮ.starProjection_apply_mem η_c)
  have hsplit : Δ_c + η_c = (1 + α) • Δ_c + e := by rw [heq]; module
  have he' : ⟪Δ_c, e⟫ = 0 := by rw [real_inner_comm, he]
  have hn : 0 < ‖Δ_c‖ := norm_pos_iff.mpr hΔ
  -- Pythagoras factors the total energy as parallel energy times (1+r²).
  have hnormsq : ‖Δ_c + η_c‖ ^ 2 = ((1 + α) * ‖Δ_c‖) ^ 2 * (1 + r_sq) := by
    rw [hsplit, norm_add_sq_real, real_inner_smul_left, he',
      norm_smul, Real.norm_eq_abs, abs_of_pos hparallel]
    dsimp [r_sq, e]
    field_simp [ne_of_gt hparallel, ne_of_gt hn]
    ring
  -- Take the positive square root, extracting the parallel length.
  have hnorm : ‖Δ_c + η_c‖ = (1 + α) * ‖Δ_c‖ * Real.sqrt (1 + r_sq) := by
    rw [← Real.sqrt_sq (norm_nonneg (Δ_c + η_c)), hnormsq,
      Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (by positivity)]
  have hinner : ⟪Δ_c + η_c, Δ_c⟫ = (1 + α) * ‖Δ_c‖ ^ 2 := by
    rw [hsplit, inner_add_left, real_inner_smul_left, he,
      add_zero, real_inner_self_eq_norm_sq]
  have hcorr : corr = 1 / Real.sqrt (1 + r_sq) := by
    dsimp [corr]
    rw [hinner, hnorm]
    field_simp [ne_of_gt hparallel, ne_of_gt hn]
  refine ⟨hcorr, ?_⟩
  -- With t = √(1+r²), the scalar envelope factors into nonnegative polynomials.
  rw [hcorr]
  exact scalar_deficit_bounds (by positivity)

/-- In gene coordinates the quotient removes the constant and reference directions;
its diagonal is the energy of an isolated gene error and lies between 0 and 1−1/G.
Paper: Proposition 2; tested by diagonal sensitivities ranging from 0.758 to 0.9995. -/
theorem quotient_projector {G : ℕ} (Δ_c : EuclideanSpace ℝ (Fin G))
    (hΔ : Δ_c ≠ 0) (hcenter : ∑ g, Δ_c g = 0) :
    let ones : EuclideanSpace ℝ (Fin G) := WithLp.toLp 2 (fun _ => 1)
    let P_perp := ((ℝ ∙ ones)ᗮ ⊓ (ℝ ∙ Δ_c)ᗮ).starProjection
    let diagonal := fun g => 1 - 1 / (G : ℝ) - Δ_c g ^ 2 / ‖Δ_c‖ ^ 2
    (∀ x, P_perp x = x - ((∑ g, x g) / G) • ones - (⟪x, Δ_c⟫ / ‖Δ_c‖ ^ 2) • Δ_c) ∧
      ∀ g, ‖P_perp (EuclideanSpace.single g 1)‖ ^ 2 = diagonal g ∧
        0 ≤ diagonal g ∧ diagonal g ≤ 1 - 1 / (G : ℝ) := by
  classical
  intro ones P_perp diagonal
  let S := (ℝ ∙ ones)ᗮ ⊓ (ℝ ∙ Δ_c)ᗮ
  have hsum (x : EuclideanSpace ℝ (Fin G)) : ⟪x, ones⟫ = ∑ g, x g := by
    simp [PiLp.inner_apply, ones]
  have h11 : ⟪ones, ones⟫ = (G : ℝ) := by rw [hsum]; simp [ones]
  have hc : ⟪Δ_c, ones⟫ = 0 := by rw [hsum, hcenter]
  have hc' : ⟪ones, Δ_c⟫ = 0 := by rw [real_inner_comm, hc]
  -- A nonzero reference forces a nonempty coordinate set and positive reference energy.
  have hG : G ≠ 0 := by rintro rfl; exact hΔ (Subsingleton.elim _ _)
  have hGr : (G : ℝ) ≠ 0 := by exact_mod_cast hG
  have hΔn : ‖Δ_c‖ ^ 2 ≠ 0 := pow_ne_zero _ (norm_ne_zero_iff.mpr hΔ)
  -- Characterize the projection by membership and an orthogonal residual.
  have hp (x : EuclideanSpace ℝ (Fin G)) : S.starProjection x =
      x - ((∑ g, x g) / G) • ones - (⟪x, Δ_c⟫ / ‖Δ_c‖ ^ 2) • Δ_c := by
    apply S.eq_starProjection_of_mem_of_inner_eq_zero
    · simp only [S, Submodule.mem_inf, Submodule.mem_orthogonal_singleton_iff_inner_left,
        inner_sub_left, real_inner_smul_left, hc, hc', h11, real_inner_self_eq_norm_sq,
        mul_zero, sub_zero, hsum x]
      constructor <;> field_simp <;> ring
    · intro w hw
      simp only [S, Submodule.mem_inf, Submodule.mem_orthogonal_singleton_iff_inner_left] at hw
      rw [real_inner_comm]
      simp [inner_sub_right, real_inner_smul_right, hw.1, hw.2]
  refine ⟨hp, fun g => ?_⟩
  have hd : (S.starProjection (EuclideanSpace.single g 1)) g = diagonal g := by
    rw [hp]; simp [ones, diagonal, EuclideanSpace.inner_single_left]; ring
  -- Self-adjointness and idempotence identify the diagonal with projected energy.
  have henergy : ‖S.starProjection (EuclideanSpace.single g 1)‖ ^ 2 = diagonal g := by
    simpa [EuclideanSpace.inner_single_right, hd] using
      (S.re_inner_starProjection_eq_normSq (EuclideanSpace.single g 1)).symm
  refine ⟨henergy, henergy ▸ sq_nonneg _, ?_⟩
  exact sub_le_self _ (by positivity)
end Scdistill.Clean
