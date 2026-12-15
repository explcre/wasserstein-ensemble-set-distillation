module

public import Mathlib.Analysis.InnerProductSpace.Projection.Basic
public import Mathlib.MeasureTheory.Function.L2Space
public import Mathlib.Tactic

/-!
A pool keeps the centroid of its members and removes their spread around it.
The sum of squared distances from that centroid, divided by K−1, measures the
sample disagreement used to predict finite pooling gain.
-/

@[expose] public section

noncomputable section
open scoped BigOperators
namespace Scdistill.Clean
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*} [Fintype ι]
local notation "K" => (Fintype.card ι : ℝ)

/-- The paper's `ū = K⁻¹ ∑ k, u k`, where `K = Fintype.card ι`. -/
def mean (u : ι → E) : E := K⁻¹ • ∑ k, u k

/-- The paper's Bessel-corrected `S²`; its statistical use requires `K ≥ 2`. -/
def disagreement (u : ι → E) : ℝ :=
  (∑ k, ‖u k - mean u‖ ^ 2) / (K - 1)
end Scdistill.Clean
