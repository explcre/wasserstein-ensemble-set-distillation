module

public import Mathlib.Analysis.InnerProductSpace.Basic
public import Mathlib.Geometry.Convex.ConvexSpace.Defs
public import Mathlib.Tactic

/-!
Translating a cloud toward the members' weighted mean lowers its transport objective
until the means coincide. The mixture has that same mean by linearity, so every
mean-only score agrees. Every coupling receives the same cost increment, so its
infimum shifts by that amount; no optimal coupling is needed.
-/

@[expose] public section

noncomputable section
open scoped BigOperators RealInnerProductSpace
namespace Scdistill.Clean
open Convexity

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι κ : Type*} [Fintype ι] [Fintype κ]

/-- Points with probability weights: `StdSimplex` means nonnegative weights summing to one.
Repeated points and zero weights are allowed. -/
structure Cloud (ι : Type*) (E : Type*) where
  point : ι → E
  prob : StdSimplex ℝ ι

namespace Cloud
/-- The first moment of a finite probability cloud. -/
def mean (ν : Cloud ι E) : E := ∑ i, ν.prob.weights i • ν.point i

/-- Translate the support without changing the weights. -/
def translate (ν : Cloud ι E) (t : E) : Cloud ι E :=
  ⟨fun i => ν.point i + t, ν.prob⟩
end Cloud

/-- A transport plan with the prescribed row and column marginals. -/
structure Coupling (p : StdSimplex ℝ ι) (q : StdSimplex ℝ κ) where
  mass : ι → κ → ℝ
  nonneg : ∀ i j, 0 ≤ mass i j
  row : ∀ i, ∑ j, mass i j = p.weights i
  col : ∀ j, ∑ i, mass i j = q.weights j

namespace Coupling
/-- The independent product plan witnesses that couplings exist. -/
private def product (p : StdSimplex ℝ ι) (q : StdSimplex ℝ κ) : Coupling p q where
  mass i j := p.weights i * q.weights j
  nonneg i j := mul_nonneg (p.nonneg i) (q.nonneg j)
  row i := by rw [← Finset.mul_sum, q.total_of_fintype, mul_one]
  col j := by rw [← Finset.sum_mul, p.total_of_fintype, one_mul]

variable {p : StdSimplex ℝ ι} {q : StdSimplex ℝ κ}

/-- Squared Euclidean transport cost of a plan. -/
def cost (π : Coupling p q) (x : ι → E) (y : κ → E) : ℝ :=
  ∑ i, ∑ j, π.mass i j * ‖x i - y j‖ ^ 2

/-- Translating one marginal shifts every plan's cost by the same mean-dependent amount. -/
private lemma cost_translate (π : Coupling p q) (x : ι → E) (y : κ → E) (t : E) :
    π.cost (fun i => x i + t) y = π.cost x y +
      2 * ⟪t, (∑ i, p.weights i • x i) - ∑ j, q.weights j • y j⟫ + ‖t‖ ^ 2 := by
  have hpoint (i : ι) (j : κ) : ‖x i + t - y j‖ ^ 2 =
      ‖x i - y j‖ ^ 2 + 2 * ⟪t, x i - y j⟫ + ‖t‖ ^ 2 := by
    rw [show x i + t - y j = (x i - y j) + t by abel, norm_add_sq_real,
      real_inner_comm (x i - y j) t]
  have hmean : (∑ i, ∑ j, π.mass i j • (x i - y j)) =
      (∑ i, p.weights i • x i) - ∑ j, q.weights j • y j := by
    simp_rw [smul_sub, Finset.sum_sub_distrib]
    congr 1
    · simp_rw [← Finset.sum_smul, π.row]
    · rw [Finset.sum_comm]; simp_rw [← Finset.sum_smul, π.col]
  have htotal : (∑ i, ∑ j, π.mass i j) = 1 := by simp_rw [π.row]; exact p.total_of_fintype
  calc
    π.cost (fun i => x i + t) y = π.cost x y +
        2 * ⟪t, ∑ i, ∑ j, π.mass i j • (x i - y j)⟫ +
        (∑ i, ∑ j, π.mass i j) * ‖t‖ ^ 2 := by
      simp only [cost, hpoint, inner_sum, real_inner_smul_right,
        mul_add, Finset.sum_add_distrib, Finset.mul_sum, Finset.sum_mul]
      -- Distribute the common cost increment over the weighted sum.
      congr 2
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro j _
      ring
    _ = _ := by rw [hmean, htotal, one_mul]

end Coupling

namespace Cloud
/-- Squared Wasserstein transport cost, defined as the infimum over all couplings. -/
def W2sq (ν : Cloud ι E) (ξ : Cloud κ E) : ℝ :=
  sInf (Set.range fun π : Coupling ν.prob ξ.prob => π.cost ν.point ξ.point)

private lemma W2sq_translate (ν : Cloud ι E) (ξ : Cloud κ E) (t : E) :
    W2sq (ν.translate t) ξ = W2sq ν ξ + 2 * ⟪t, ν.mean - ξ.mean⟫ + ‖t‖ ^ 2 := by
  -- The product plan makes the cost set nonempty; nonnegative costs bound it below.
  let : Nonempty (Coupling ν.prob ξ.prob) := ⟨Coupling.product ν.prob ξ.prob⟩
  have hbound : BddBelow (Set.range fun π : Coupling ν.prob ξ.prob =>
      π.cost ν.point ξ.point) := by
    refine ⟨0, ?_⟩
    rintro _ ⟨π, rfl⟩
    exact Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ =>
      mul_nonneg (π.nonneg i j) (sq_nonneg _)
  -- Translation leaves the plans unchanged and shifts every cost by one constant.
  change (⨅ π : Coupling ν.prob ξ.prob, π.cost (fun i => ν.point i + t) ξ.point) = _
  simp_rw [Coupling.cost_translate, add_assoc]
  -- Adding a constant is an order isomorphism, so it commutes with this infimum.
  exact ((OrderIso.addRight (2 * ⟪t, ν.mean - ξ.mean⟫ + ‖t‖ ^ 2)).map_ciInf hbound).symm
end Cloud

section Barycenter
variable {J : Type*} [Fintype J] {I : J → Type*} [∀ k, Fintype (I k)]
/-- Weighted mean of the component means. -/
def familyMean (w : StdSimplex ℝ J) (ν : ∀ k, Cloud (I k) E) : E :=
  ∑ k, w.weights k • (ν k).mean

/-- The discrete barycenter objective. -/
def transportObjective (w : StdSimplex ℝ J) (ν : ∀ k, Cloud (I k) E)
    (candidate : Cloud ι E) : ℝ := ∑ k, w.weights k * candidate.W2sq (ν k)

private lemma objective_translate (w : StdSimplex ℝ J) (ν : ∀ k, Cloud (I k) E)
    (candidate : Cloud ι E) (t : E) :
    transportObjective w ν (candidate.translate t) = transportObjective w ν candidate +
      2 * ⟪t, candidate.mean - familyMean w ν⟫ + ‖t‖ ^ 2 := by
  have hm : (∑ k, w.weights k • (candidate.mean - (ν k).mean)) =
      candidate.mean - familyMean w ν := by
    simp [smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul, w.total_of_fintype, familyMean]
  calc
    transportObjective w ν (candidate.translate t) = transportObjective w ν candidate +
        2 * ⟪t, ∑ k, w.weights k • (candidate.mean - (ν k).mean)⟫ +
        (∑ k, w.weights k) * ‖t‖ ^ 2 := by
      simp only [transportObjective, Cloud.W2sq_translate, mul_add, Finset.sum_add_distrib,
        inner_sum, real_inner_smul_right, Finset.mul_sum, Finset.sum_mul]
      -- Distribute the common cost increment over the weighted sum.
      congr 2
      apply Finset.sum_congr rfl
      intro k _
      ring
    _ = _ := by rw [hm, w.total_of_fintype, one_mul]

/-- Mixture of finite probability clouds, using a dependent sum of their support indices. -/
def mixture (w : StdSimplex ℝ J) (ν : ∀ k, Cloud (I k) E) : Cloud (Σ k, I k) E where
  point i := (ν i.1).point i.2
  prob := {
    -- On a finite index type, every weight function is finitely supported.
    weights := Finsupp.equivFunOnFinite.symm (fun i => w.weights i.1 * (ν i.1).prob.weights i.2)
    nonneg := fun i => mul_nonneg (w.nonneg i.1) ((ν i.1).prob.nonneg i.2)
    total := by
      rw [Finsupp.sum_fintype _ _ (by simp)]
      change ∑ i : Σ k, I k, w.weights i.1 * (ν i.1).prob.weights i.2 = 1
      -- Each component has mass one, and the outer weights also sum to one.
      simp_rw [Fintype.sum_sigma, ← Finset.mul_sum, (ν _).prob.total_of_fintype, mul_one]
      exact w.total_of_fintype }

/-- A barycenter and the mixture have the same mean, hence the same mean-only score.
Paper: Proposition 1; tested by the post-clamp score difference −3.2 × 10⁻⁵. -/
theorem first_moment_coincidence (w : StdSimplex ℝ J) (ν : ∀ k, Cloud (I k) E)
    (candidate : Cloud ι E)
    (hmin : ∀ t, transportObjective w ν candidate ≤
      transportObjective w ν (candidate.translate t)) (score : E → ℝ) :
    candidate.mean = familyMean w ν ∧ (mixture w ν).mean = familyMean w ν ∧
      score candidate.mean = score (mixture w ν).mean := by
  -- Translating opposite the mean discrepancy lowers the objective by its squared norm.
  have h := hmin (-(candidate.mean - familyMean w ν))
  rw [objective_translate, inner_neg_left, real_inner_self_eq_norm_sq, norm_neg] at h
  have hn : ‖candidate.mean - familyMean w ν‖ = 0 := by
    nlinarith [norm_nonneg (candidate.mean - familyMean w ν)]
  have hb := sub_eq_zero.mp (norm_eq_zero.mp hn)
  -- The mixture's mean follows directly by interchanging the two finite sums.
  have hm : (mixture w ν).mean = familyMean w ν := by
    simp only [Cloud.mean, mixture, familyMean, Finsupp.coe_equivFunOnFinite_symm,
      Fintype.sum_sigma, mul_smul, Finset.smul_sum]
  exact ⟨hb, hm, congrArg score (hb.trans hm.symm)⟩
end Barycenter
end Scdistill.Clean
