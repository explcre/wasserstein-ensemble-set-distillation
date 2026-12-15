module

public import Scdistill.Pooling

/-!
The members' spread around their own mean measures the error that averaging removes.
Bessel's correction makes this an unbiased estimate of a−c, even for correlated members.
A finite pool recovers the fraction 1−1/K of that quantity, for seeds or emitted blocks.
-/
@[expose] public section

noncomputable section
open scoped BigOperators RealInnerProductSpace
open MeasureTheory
namespace Scdistill.Clean
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*} [Fintype ι]
local notation "K" => (Fintype.card ι : ℝ)
variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

/-- Expected sample disagreement measures the finite pooling gain for seeds or blocks.
Paper: Proposition 5; tested by predicted gain 0.0058 versus observed 0.0057. -/
theorem disagreement_measures_gain (U : ι → Ω → E) (hU : ∀ k, MemLp (U k) 2 μ)
    (a c : ℝ) (ha : ∀ k, ∫ ω, ‖U k ω‖ ^ 2 ∂μ = a)
    (hc : ∀ k l, k ≠ l → ∫ ω, ⟪U k ω, U l ω⟫ ∂μ = c)
    (hK : 2 ≤ K) :
    (∫ ω, disagreement (fun k => U k ω) ∂μ) = a - c ∧
      ∀ k, (∫ ω, ‖U k ω‖ ^ 2 ∂μ) - (∫ ω, ‖mean (fun l => U l ω)‖ ^ 2 ∂μ) =
        (1 - 1 / K) * (∫ ω, disagreement (fun l => U l ω) ∂μ) := by
  have : Nonempty ι := Fintype.card_pos_iff.mp (by exact_mod_cast (by linarith : 0 < K))
  have hKn : K ≠ 0 := by linarith
  have hK1 : K - 1 ≠ 0 := by linarith
  have hpool := expected_pooling_error U hU a c ha hc
  -- Integrating the realized ambiguity identity gives (K−1)(a−c).
  have hm : MemLp (fun ω => mean (fun k => U k ω)) 2 μ :=
    (memLp_finsetSum Finset.univ (fun k _ => hU k)).const_smul _
  have hs := integrable_finsetSum Finset.univ (fun k _ => (hU k).norm.integrable_sq)
  have hS : (∫ ω, disagreement (fun k => U k ω) ∂μ) = a - c := by
    simp_rw [disagreement, pooling_gain]
    rw [integral_div, integral_sub hs (hm.norm.integrable_sq.const_mul _),
      integral_const_mul, integral_finsetSum _ (fun k _ => (hU k).norm.integrable_sq), hpool]
    simp_rw [ha]
    simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    field_simp
    ring
  refine ⟨hS, fun k => ?_⟩
  rw [ha, hpool, hS]
  ring
end Scdistill.Clean
