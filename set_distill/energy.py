"""Differentiable (torch) energy distance for set-valued distillation.

The energy distance (Szekely-Rizzo) between two point clouds A (n,d) and B (m,d):

    E(A,B) = 2 * E||a-b|| - E||a-a'|| - E||b-b'||

is a proper (kernel-MMD with negative-Euclidean kernel) discrepancy: E >= 0 and
E = 0 iff A and B share a law. It is exactly the set-level object STATE / X-Cell are
trained under, which is why we distil against it here.

THAT IS THE POPULATION STATEMENT. The estimator below is the BIASED (V-statistic) one:
it averages the intra-cloud distances over all n^2 pairs, diagonal included, exactly as
../experiments/metrics.py does. Algebraically

    E_V(A,B) = E_U(A,B) + (1/n) * mean_{i!=j}||a_i-a_j|| + (1/m) * mean_{i!=j}||b_i-b_j||

so on two FINITE samples of the SAME law it converges to ~(1/n + 1/m) * E||x-x'||, not to 0.
That is the O(1/n) "floor" this project measured -- it is arithmetic, not a mismatch signal
(a loss of ~0.03 at n = m = 256 can be entirely floor). It also means the loss carries a
+(1/n) * (the STUDENT's own spread) term, i.e. a small (~0.4% at bs=256) pull toward shrinking
the predicted cloud. Kept as-is because every published number in this project was trained
against it; pinned by experiments/tests/test_metric_and_models.py.

`energy_distance_torch` is fully differentiable in BOTH arguments, so gradients flow
into a student that produces the predicted set A. The eval-side numpy twin lives in
../experiments/metrics.py; test 1 checks the two agree to <1e-4.
"""
from __future__ import annotations
import torch


def _pairwise_dist(A: torch.Tensor, B: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Euclidean distances between rows of A (n,d) and B (m,d) -> (n,m).

    Uses the (|a|^2 + |b|^2 - 2 a.b) expansion, clamped at 0 before sqrt, and adds a
    tiny eps so the sqrt has a finite gradient at coincident points (matches the numpy
    `metrics.energy_distance`, which also adds 1e-12 under the root).
    """
    a2 = (A * A).sum(1, keepdim=True)            # (n,1)
    b2 = (B * B).sum(1, keepdim=True).transpose(0, 1)  # (1,m)
    d2 = a2 + b2 - 2.0 * A @ B.transpose(0, 1)
    d2 = d2.clamp_min(0.0)
    return torch.sqrt(d2 + eps)


def energy_distance_torch(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Differentiable energy distance E(A,B) = 2 E||a-b|| - E||a-a'|| - E||b-b'||.

    A, B : (n,d), (m,d) point clouds in a shared latent space. Returns a scalar tensor
    that carries gradient to both A and B. Matches ../experiments/metrics.energy_distance
    (same 1e-12 under-root regularizer) to floating tolerance.
    """
    dxy = _pairwise_dist(A, B).mean()
    dxx = _pairwise_dist(A, A).mean()
    dyy = _pairwise_dist(B, B).mean()
    return 2.0 * dxy - dxx - dyy


# =============================================================================================================
# WHITENED / MAHALANOBIS KD  -- §6gw geometry-aware output metric (Fisher-Rao-style ground metric).
# =============================================================================================================
def fit_whitener(second_moment: torch.Tensor, rank: int, shrink: float = 0.05,
                 gmin: float = 0.2, gmax: float = 3.0, alpha: float = 1.0) -> torch.Tensor:
    """Build a whitening operator W (d,d) from a d x d symmetric second-moment / covariance matrix.

    WHY THIS EXISTS (§6gw, and the diagnosis it attacks). The KD loss is the ISOTROPIC energy distance in raw
    gene space; it is dominated by the loud, high-variance genes -- the SHARED stress-response direction every
    drug moves along. The linear baseline already captures that direction (pearson_delta 0.684) and plain
    distilled TIES it (0.68) because its gradient pours into the same dominant axis. To beat linear the student
    must fit the drug-SPECIFIC residual. A Mahalanobis (whitened) ground metric M = W^T W re-weights the gene
    space by the inverse of `second_moment`: it DOWN-weights the dominant (shared) eigen-directions and
    UP-weights the informative sub-dominant ones, so gradient is reallocated toward the drug-specific structure
    the metric rewards above the baseline.

    THE WELL-CONDITIONING (the load-bearing difference from the RETIRED `zscore` KD space, EXPERIMENTS §6dz).
    `zscore` divided each gene by its CONTROL SD; 27.9% of genes have control SD exactly 0, so the clamp
    AMPLIFIED dropout genes 1000x and the loss collapsed onto genes that are zero in every cell. This whitener
    NEVER touches the low-eigenvalue tail: it whitens ONLY inside the top-`rank` eigen-subspace (where the k
    LARGEST eigenvalues live, all bounded well away from 0), clips every per-direction gain to [gmin, gmax], and
    leaves the entire orthogonal complement -- including every dropout gene -- at gain EXACTLY 1 (isotropic).
    So no direction is ever amplified without bound, and the `zscore` pathology is structurally impossible.

    THE OPERATOR.  Let U_k (d,k), lambda_k be the top-`rank` eigenpairs of `second_moment`, lam_bar their mean.
    Per-direction whitening gain  g_i = clip( sqrt( lam_bar / (lambda_i + shrink*lam_bar) ), gmin, gmax ):
    a DOMINANT direction (lambda_i >> lam_bar) gets g_i < 1 (down-weighted); a sub-dominant one (lambda_i <<
    lam_bar) gets g_i > 1 (up-weighted, capped). The map is
        W = I + alpha * U_k diag(g - 1) U_k^T
    so M = W^T W has eigenvalues (1 + alpha(g_i-1))^2 on span(U_k) and 1 on its complement. `alpha` blends
    toward the identity: **alpha == 0 gives W == I EXACTLY** (the outer-product term is multiplied by 0), i.e.
    the whitened energy reduces bit-for-bit to the raw energy KD -- the pre-registered NON-DECORATIVENESS
    ablation. `shrink` is Ledoit-Wolf-style ridge (fraction of lam_bar) that keeps g_i finite even at a tiny
    lambda_i inside the retained subspace.

    second_moment : (d,d) symmetric PSD (e.g. delta @ delta.T / n, or a gene covariance).
    returns       : W (d,d), same dtype/device. Apply as `X @ W.T` (rows are cells) before energy_distance_torch.
    """
    S = second_moment
    if S.dim() != 2 or S.shape[0] != S.shape[1]:
        raise ValueError(f"fit_whitener needs a square (d,d) matrix; got {tuple(S.shape)}")
    d = S.shape[0]
    S = 0.5 * (S + S.transpose(0, 1))                       # symmetrize (kill tiny asymmetry before eigh)
    k = int(min(rank, d))
    if k <= 0:
        raise ValueError(f"fit_whitener rank must be >=1 (got {rank})")
    evals, evecs = torch.linalg.eigh(S)                    # ascending; evecs columns orthonormal
    lam = evals[-k:].clamp_min(0.0)                        # top-k eigenvalues (largest), PSD-clamped
    Uk = evecs[:, -k:]                                     # (d,k) top-k eigenvectors
    lam_bar = lam.mean().clamp_min(1e-12)
    g = torch.sqrt(lam_bar / (lam + shrink * lam_bar)).clamp(gmin, gmax)   # (k,) per-direction gain
    W = torch.eye(d, dtype=S.dtype, device=S.device) + alpha * (Uk * (g - 1.0)) @ Uk.transpose(0, 1)
    return W


def whitened_energy_distance(A: torch.Tensor, B: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """Energy distance in the whitened ground metric M = W^T W: E(A W^T, B W^T).

    Equivalent to a Mahalanobis energy distance with metric M -- every pairwise Euclidean norm inside
    `energy_distance_torch` becomes ||x-y||_M. Fully differentiable in A (the student's predicted cloud); W is a
    fixed operator (fit once from the teacher, no grad). With W == I this is byte-for-byte `energy_distance_torch`
    (identity matmul is exact for finite values), which is why the alpha=0 collapse is exact."""
    return energy_distance_torch(A @ W.transpose(0, 1), B @ W.transpose(0, 1))


# =============================================================================================================
# SLICED-WASSERSTEIN SHAPE TERM  -- §6gt VISReg-inspired DECOUPLED scale/shape distillation.
# =============================================================================================================
def sliced_wasserstein_sq(A: torch.Tensor, B: torch.Tensor, n_proj: int = 50,
                          generator: torch.Generator | None = None) -> torch.Tensor:
    """Squared Sliced-Wasserstein-2 distance between two point clouds A (n,d) and B (m,d).

    THE ESTIMATOR (Bonneel et al. 2015; the standard random-projection SW). For each of `n_proj` random UNIT
    directions theta in S^{d-1}:
      * project both clouds onto theta   -> two 1-D samples  a = A@theta (n,), b = B@theta (m,);
      * the 1-D Wasserstein-2 between two empirical laws is the L2 distance between their QUANTILE functions,
        which for samples is computed by SORTING each and taking the mean squared difference of the sorted,
        quantile-matched values (`_w2_sq_1d` below handles n != m by interpolating to a common grid);
      * SW^2 = MEAN over directions of that per-direction squared 1-D W2.

    It is a proper metric (0 iff A,B share a law), fully DIFFERENTIABLE in both A and B (torch.sort carries
    gradient through the gather, and interpolation is linear), and much cheaper than full OT in high dim.

    WHY IT IS THE §6gt SHAPE TERM. The energy-KD loss is scale-dominated (it matches the mean/loud-gene delta,
    exactly what the linear/perturb_mean baseline already captures). To add the teacher's ABOVE-baseline
    knowledge -- the response SHAPE: which cells respond, the heterogeneity/multimodality -- the caller passes
    CENTERED clouds (each minus its own per-cloud mean), so this term is PURE shape, DECOUPLED from the scale the
    energy term (and the mean baseline) already own. This is the VICReg/VISReg decoupling (variance/scale term
    vs. a sliced-Wasserstein distributional-shape "sketch"), specialised to teacher->student single-cell KD.

    `n_proj` : number of random 1-D slices (Monte-Carlo directions). Drawn from the GLOBAL torch RNG unless a
               private `generator` is given, so a caller inside a seeded training loop stays deterministic.
    """
    if A.dim() != 2 or B.dim() != 2 or A.shape[1] != B.shape[1]:
        raise ValueError(f"sliced_wasserstein_sq needs (n,d),(m,d) with equal d; got {tuple(A.shape)},{tuple(B.shape)}")
    theta = _unit_directions(A, n_proj, generator)                        # (d, n_proj) unit directions
    pa = A @ theta                                                        # (n, n_proj)
    pb = B @ theta                                                        # (m, n_proj)
    return _w2_sq_1d(pa, pb).mean()


def _unit_directions(A: torch.Tensor, n_proj: int, generator: torch.Generator | None) -> torch.Tensor:
    """Draw `n_proj` random UNIT directions in R^d as a (d, n_proj) matrix, on A's device/dtype.

    Factored out of `sliced_wasserstein_sq` so the standardised variant below draws its slices the SAME way
    (same distribution, same RNG consumption, same normalisation) instead of re-deriving them. The two lines are
    byte-for-byte the ones `sliced_wasserstein_sq` used before the extraction; `set_distill/tests/
    test_combined_wkdf_shape.py::test_sliced_wasserstein_sq_unchanged_by_refactor` pins the function's output
    against values captured BEFORE this helper existed, so the refactor cannot have moved any published number.
    """
    d = A.shape[1]
    theta = torch.randn(d, n_proj, device=A.device, dtype=A.dtype, generator=generator)
    return theta / theta.norm(dim=0, keepdim=True).clamp_min(1e-12)


def sliced_wasserstein_sq_standardized(A: torch.Tensor, B: torch.Tensor, n_proj: int = 50,
                                       generator: torch.Generator | None = None,
                                       eps: float = 1e-8) -> torch.Tensor:
    """Sliced squared W2 between the STANDARDISED (centred AND unit-scaled) 1-D marginals -- the SHAPE RESIDUAL.

    WHY IT EXISTS (§6gz-combined, `design/combined_wkdf_shape.md`). For any two 1-D laws the squared
    2-Wasserstein splits EXACTLY (proved + numerically pinned in the design doc and in
    `set_distill/tests/test_combined_wkdf_shape.py::test_w2_decomposition_is_exact`) into

        W2^2(a,b) = (mu_a - mu_b)^2  +  (sig_a - sig_b)^2  +  sig_a*sig_b * W2^2(a_std, b_std),
                    \\____ MEAN ____/    \\____ SCALE ____/    \\________ SHAPE RESIDUAL ________/

    where `x_std = (x - mu_x) / sig_x`. WKD-F (NeurIPS'24) models features as DIAGONAL Gaussians and therefore
    fits exactly the first two terms; the third -- everything non-Gaussian about the marginal (skew, multimodality,
    tail mass) -- is what its Gaussian truncation DISCARDS. This function is that discarded term, averaged over
    random slices: project both clouds on a unit direction, standardise EACH projection by its own mean and std,
    and take the 1-D quantile W2^2 of the standardised samples.

    THE ONE DELIBERATE DEPARTURE FROM THE IDENTITY (stated so the framing is not oversold): the exact residual
    carries the weight `sig_a*sig_b`, which this function DROPS. Keeping it would make the shape leg grow with the
    clouds' scale and hand it a second, indirect gradient on the very scale WKD-F's sigma leg already owns -- the
    "legs fighting" failure mode. Dropped, the leg is SCALE-FREE (invariant to A -> s*A + c and B -> s'*B + c'),
    so it can only ever say "the standardised marginals differ in SHAPE", which is precisely the statement a
    diagonal Gaussian cannot make. `sliced_wasserstein_sq` on CENTRED clouds -- the §6gt leg -- is the other
    natural choice: it equals the sliced SCALE term PLUS the sliced residual, i.e. it re-states part of WKD-F's
    sigma leg (along random slices rather than gene axes). Both are exposed; the design doc pre-registers which.

    KNOWN LIMIT (design 5, F7): a random projection sums d coordinates, so the CLT re-Gaussianises marginals that
    are non-Gaussian INDEPENDENTLY per gene. A sliced leg sees COHERENT structure (a responder subpopulation
    shared across genes) strongly and independent per-gene non-Gaussianity only weakly; both directions are
    asserted in `test_wkdf_is_blind_to_a_shape_gap_the_leg_sees`.

    `eps` floors the per-slice std so a constant projection (possible if a cloud collapses) gives a finite
    gradient rather than a NaN. Differentiable in both A and B. RNG: consumes ONE `torch.randn(d, n_proj)` draw
    from `generator` (or the global RNG), exactly like `sliced_wasserstein_sq`.
    """
    if A.dim() != 2 or B.dim() != 2 or A.shape[1] != B.shape[1]:
        raise ValueError("sliced_wasserstein_sq_standardized needs (n,d),(m,d) with equal d; "
                         f"got {tuple(A.shape)},{tuple(B.shape)}")
    theta = _unit_directions(A, n_proj, generator)                        # (d, n_proj) unit directions
    pa, pb = A @ theta, B @ theta                                         # (n, n_proj), (m, n_proj)
    pa = (pa - pa.mean(dim=0, keepdim=True)) / (pa.std(dim=0, unbiased=False, keepdim=True) + eps)
    pb = (pb - pb.mean(dim=0, keepdim=True)) / (pb.std(dim=0, unbiased=False, keepdim=True) + eps)
    return _w2_sq_1d(pa, pb).mean()


def sliced_shape_distance(A: torch.Tensor, B: torch.Tensor, n_proj: int = 50,
                          generator: torch.Generator | None = None, mode: str = "centred",
                          estimator: str = "w2", eps: float = 1e-8) -> torch.Tensor:
    """The §6gt/§6gz SHAPE leg, with the 1-D per-slice ESTIMATOR made a choice instead of a hard-coded `W2^2`.

    ONE function for the (preprocessing x estimator) grid, so nothing is re-implemented and the defaults REDUCE
    EXACTLY to the published legs (`set_distill/tests/test_shape_estimators.py::test_reduces_to_published_legs`
    pins both reductions bit-for-bit, same RNG consumption included):

        mode="centred",      estimator="w2"  ==  sliced_wasserstein_sq(A, B, n_proj, generator)
        mode="standardized", estimator="w2"  ==  sliced_wasserstein_sq_standardized(A, B, n_proj, generator, eps)

    `mode` -- what each 1-D projection is normalised by BEFORE the estimator sees it.
        "centred"      the caller already centred the clouds; the projections are used as-is (the §6gt leg).
        "standardized" each projection is additionally divided by its own std -- the EXACT non-Gaussian residual
                       of the 1-D `W2^2` split (see `sliced_wasserstein_sq_standardized`).

    `estimator` -- WHY THIS KNOB EXISTS (§6gz-combined-fixes F3). `§6gz-combined-diagnosis` §D measured that
    **43.6 % (centred) / 80.6 % (standardized) of this leg's value is finite-sample FLOOR** -- what two disjoint
    halves of the SAME cloud already pay. No scalar leg weight can separate floor from signal, because it scales
    both. The literature has two standard, cheap remedies and both are implemented here:
        "w2"       the plain quantile `W2^2` (Bonneel et al. 2015) -- the published, DEFAULT leg. Biased upward
                   by an O(1/n) floor, and Bellemare et al. 2017 (arXiv 1705.10743) Thm 1 shows a sample
                   Wasserstein loss has non-vanishing gradient bias, so "minimizing the sample Wasserstein loss
                   by SGD may in general fail to converge to the minimum of the true loss".
        "cramer"   the per-slice CRAMER distance (= 1/2 the 1-D energy distance), in its U-statistic form, whose
                   sample gradients are UNBIASED -- Bellemare et al. Thm 2, "of all the l_p^p distances, only the
                   Cramer (p=2) has this property". Its expectation under the null (A, B from ONE law) is
                   EXACTLY 0, so the floor is removed at the root rather than re-weighted.
        "debiased" the Sinkhorn-divergence / debiased-minibatch-OT construction
                   `W2^2(A,B) - 1/2 W2^2(A,A') - 1/2 W2^2(B,B')` (Feydy et al. AISTATS 2019; Fatras et al.
                   AISTATS 2020), evaluated so that every term is at the SAME sample size -- see
                   `_w2_sq_1d_debiased` -- which is what makes its null expectation exactly 0 too.

    Differentiable in both A and B. Consumes exactly ONE `torch.randn(d, n_proj)` draw from `generator`, like the
    two published legs, so swapping the estimator does not move any other seeded draw in a training loop.
    """
    if A.dim() != 2 or B.dim() != 2 or A.shape[1] != B.shape[1]:
        raise ValueError(f"sliced_shape_distance needs (n,d),(m,d) with equal d; got {tuple(A.shape)},{tuple(B.shape)}")
    theta = _unit_directions(A, n_proj, generator)                        # (d, n_proj) unit directions
    pa, pb = A @ theta, B @ theta                                         # (n, n_proj), (m, n_proj)
    if mode == "standardized":
        pa = (pa - pa.mean(dim=0, keepdim=True)) / (pa.std(dim=0, unbiased=False, keepdim=True) + eps)
        pb = (pb - pb.mean(dim=0, keepdim=True)) / (pb.std(dim=0, unbiased=False, keepdim=True) + eps)
    elif mode != "centred":
        raise ValueError(f"unknown shape mode {mode!r} (expected 'centred' or 'standardized')")
    if estimator == "w2":
        per_slice = _w2_sq_1d(pa, pb)
    elif estimator == "cramer":
        per_slice = _cramer_sq_1d(pa, pb)
    elif estimator == "debiased":
        per_slice = _w2_sq_1d_debiased(pa, pb)
    else:
        raise ValueError(f"unknown shape estimator {estimator!r} (expected 'w2', 'cramer' or 'debiased')")
    return per_slice.mean()


def _cramer_sq_1d(pa: torch.Tensor, pb: torch.Tensor, unbiased: bool = True) -> torch.Tensor:
    """Per-column 1-D CRAMER distance between the samples in pa (n,k) and pb (m,k) -> (k,).

    The Cramer (l_2^2) distance between two 1-D laws is `int (F_P - F_Q)^2 dx`, and the classical identity
    (Szekely-Rizzo; Bellemare et al. 2017 §2) is that it equals HALF the 1-D energy distance

        2 * int (F_P - F_Q)^2 dx  =  2 E|a-b| - E|a-a'| - E|b-b'|.

    So this returns `0.5 * (2*E|a-b| - E|a-a'| - E|b-b'|)`, computed from the samples. With `unbiased=True`
    (DEFAULT) the two intra-cloud terms EXCLUDE the diagonal (`i != j`, the U-statistic), which makes the whole
    estimator an unbiased estimate of the population Cramer distance: under the null (A, B drawn from ONE law)
    its expectation is EXACTLY 0, so it carries **no finite-sample floor** -- the defect `§6gz-combined-diagnosis`
    §D measured at 43.6 %/80.6 % for the `W2^2` leg. `unbiased=False` gives the V-statistic (diagonal included),
    which is what `energy.energy_distance_torch` uses and which DOES carry the O(1/n) floor documented at the top
    of this file; it exists only so a test can exhibit the difference.

    Cost is O(n*m*k) memory-light broadcasting rather than a sort: at the trainer's n = m = 256, k = 50 that is a
    3.3 M-element intermediate (~13 MB fp32). Differentiable in both arguments (`torch.abs` has gradient 0 at the
    exactly-coincident diagonal, which the unbiased form drops anyway).
    """
    n, m = pa.shape[0], pb.shape[0]
    if n < 2 or m < 2:
        raise ValueError(f"_cramer_sq_1d needs >=2 samples per cloud; got n={n}, m={m}")
    cross = (pa.unsqueeze(1) - pb.unsqueeze(0)).abs().mean(dim=(0, 1))          # (k,) E|a-b|
    aa = (pa.unsqueeze(1) - pa.unsqueeze(0)).abs().sum(dim=(0, 1))              # (k,) sum_ij |a_i-a_j|
    bb = (pb.unsqueeze(1) - pb.unsqueeze(0)).abs().sum(dim=(0, 1))
    if unbiased:
        aa = aa / (n * (n - 1))                                                 # i != j (the diagonal is 0)
        bb = bb / (m * (m - 1))
    else:
        aa = aa / (n * n)
        bb = bb / (m * m)
    return 0.5 * (2.0 * cross - aa - bb)


def _w2_sq_1d_debiased(pa: torch.Tensor, pb: torch.Tensor) -> torch.Tensor:
    """Per-column DEBIASED squared 1-D W2 between pa (n,k) and pb (m,k) -> (k,). Null expectation EXACTLY 0.

    The Sinkhorn-divergence construction (Feydy et al. AISTATS 2019) and the debiased-minibatch-OT loss (Fatras
    et al. AISTATS 2020) both subtract the SELF terms:  `S(a,b) = D(a,b) - 1/2 D(a,a') - 1/2 D(b,b')`.

    TWO THINGS HAVE TO BE GOT RIGHT, and they are why this is not a two-liner. BOTH were established by
    measurement on this repo's own null protocol BEFORE any arm was run, and each has a test that exhibits the
    naive version failing.

    (1) MATCHED SAMPLE SIZE. `E[W2^2]` between two independent n-samples of ONE law shrinks with n, so
    subtracting a self term computed on HALVES (size n/2) from a cross term computed on the FULL clouds (size n)
    OVER-subtracts by roughly 2x and drives the leg negative. Here every one of the six terms is evaluated at the
    SAME size h = floor(n/2): the clouds are split into disjoint halves A1,A2 and B1,B2, the cross term is the
    mean over ALL FOUR cross pairs (A1,B1), (A1,B2), (A2,B1), (A2,B2), and the self terms are (A1,A2), (B1,B2).

    (2) MATCHED PREPROCESSING. The SHAPE leg feeds clouds that were each centred by their OWN mean. That is a
    data-dependent map: it removes the sampling fluctuation of the mean DIFFERENCE from the cross terms but not
    from the self terms, so the six terms stop being exchangeable and the null expectation lands ~31 se BELOW 0
    (measured). Every half is therefore re-centred by its own projected mean here, which restores exchangeability
    (measured null: 0.4 se from 0, with the shape signal intact) and makes the leg invariant to whatever centring
    the caller did -- appropriate for a term whose entire job is SHAPE. This is the same discipline the Sinkhorn
    divergence uses: identical treatment of the cross and the two self terms, or the correction is not a
    correction.

    With both in place the null expectation is EXACTLY 0 while the plain `W2^2` sits on its positive floor.
    The halves are taken as the first/second block of ROWS, which is valid because the rows of a training batch
    are an i.i.d. draw (the trainer samples cells with `torch.randint`), so any block split is exchangeable.
    Differentiable; costs 6 sorts of half-length instead of 1 of full length (~3x the sort work of `_w2_sq_1d`).
    """
    n, m = pa.shape[0], pb.shape[0]
    h = min(n, m) // 2
    if h < 2:
        raise ValueError(f"_w2_sq_1d_debiased needs >=4 samples per cloud; got n={n}, m={m}")
    a1, a2, b1, b2 = pa[:h], pa[h:2 * h], pb[:h], pb[h:2 * h]
    a1, a2, b1, b2 = [x - x.mean(dim=0, keepdim=True) for x in (a1, a2, b1, b2)]     # (2) matched preprocessing
    cross = 0.25 * (_w2_sq_1d(a1, b1) + _w2_sq_1d(a1, b2) + _w2_sq_1d(a2, b1) + _w2_sq_1d(a2, b2))
    return cross - 0.5 * _w2_sq_1d(a1, a2) - 0.5 * _w2_sq_1d(b1, b2)


# =============================================================================================================
# PER-GENE FEATURE NORMALISATION -- §6gz-combined-fixes F1, the DIAGONAL case of the §6gw whitener above.
# =============================================================================================================
def fit_gene_gain(var: torch.Tensor, shrink: float = 0.05, gmin: float = 0.2,
                  gmax: float = 3.0) -> torch.Tensor:
    """Per-gene diagonal gain `g` (d,) from a per-gene VARIANCE vector `var` (d,). Apply as `X * g`.

    WHY THIS EXISTS (§6gz-combined-fixes F1). Every feature-KD method in `design/loss_balancing_prior_art.md`
    §4 either normalises the matched quantity outright (AT, NST, SP, CRD) or pushes the student through a
    **BatchNorm-terminated projector** -- including WKD-F itself, whose mandatory
    `ConvReg(use_relu=True, use_bn=True)` (`repos/WKD/mdistiller/distillers/_common.py:44-70`) BatchNorms the
    student feature immediately before `wkd_feature_loss`. BatchNorm2d normalises PER CHANNEL over the batch and
    spatial positions; under this repo's cloud<->feature-map mapping (`set_distill/wkd_baseline.py`: channel =
    gene, spatial position = cell) that is exactly a PER-GENE rescale over the cells. **Our cell bed does
    neither** -- it is the structural difference between the bed that behaved (CIFAR, §6gz-combined-IMAGE) and
    the bed that collapsed (cells, §6gz-combined-RESULT).

    TWO DELIBERATE DEPARTURES FROM BatchNorm, both so the arm stays the SAME objective in new coordinates:
      * the gain is **frozen** (fit once from the teacher clouds, no grad, no learnable affine) -- a running-stats
        BatchNorm at inference, not a trainable projector. WKD's projector is trainable because it has to align a
        student's CHANNEL COUNT to the teacher's; here both clouds already live in the same 2000-gene space, which
        is why `wkd_baseline.py` did not port `ConvReg` in the first place.
      * it is applied to **both** clouds. A student-only rescale would move the objective's fixed point (the
        student would have to predict pre-normalisation cells); the same diagonal map on both sides is an
        invertible change of coordinates, so the arm still targets the teacher's law -- only the METRIC changes.

    THE WELL-CONDITIONING, and the retired pathology it must not reproduce (§6dz). A bare `1/sd` z-score is
    exactly the retired `zscore` KD space: 27.9 % of genes have control SD 0, the clamp amplified dropout genes
    ~1000x, and the loss collapsed onto genes that are zero in every cell. This uses the SAME guarded form as
    `fit_whitener` above -- a Ledoit-Wolf-style ridge `shrink * var_bar` and a hard clip to [gmin, gmax]:

        g_i = clip( sqrt( var_bar / (var_i + shrink * var_bar) ), gmin, gmax )

    so a LOUD gene (var >> var_bar) is DOWN-weighted, a quiet one is UP-weighted by at most `gmax`, and a
    dead/dropout gene (var = 0) gets `sqrt(1/shrink) = 4.47` clipped to `gmax = 3.0` rather than 1000x. It is the
    rank-d DIAGONAL special case of `fit_whitener`, pinned against it in
    `set_distill/tests/test_shape_estimators.py::test_gene_gain_is_the_diagonal_whitener`.

    `var` : (d,) non-negative per-gene variance, e.g. `torch.cat(teacher_clouds).var(0, unbiased=False)`.
    returns: (d,) gain, same dtype/device. `g == 1` everywhere iff every gene has the same variance.
    """
    if var.dim() != 1:
        raise ValueError(f"fit_gene_gain needs a (d,) per-gene variance vector; got {tuple(var.shape)}")
    if not (gmax >= gmin > 0):
        raise ValueError(f"fit_gene_gain needs 0 < gmin <= gmax; got gmin={gmin}, gmax={gmax}")
    v = var.clamp_min(0.0)
    vbar = v.mean().clamp_min(1e-12)
    return torch.sqrt(vbar / (v + shrink * vbar)).clamp(gmin, gmax)


def variance_match_sq(A: torch.Tensor, B: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Per-gene VARIANCE/SCALE matching term between two point clouds A (n,d) and B (m,d), MEAN-DECOUPLED.

    THE VISReg "V" (variance) TERM WE WERE MISSING (§6gt-v). Our `distilled_shape` arm has only the SKETCHING
    component (the sliced-Wasserstein shape); VISReg = Variance-Invariance-Sketching. This adds the variance leg:
    match the student cloud's per-gene standard deviation to the teacher's, so the student reproduces the teacher's
    per-gene DISPERSION (how heterogeneous each gene's response is), not just the mean (energy/linear own the mean).

        variance_match_sq(A,B) = mean_g ( sqrt(Var_g[A] + eps) - sqrt(Var_g[B] + eps) )^2

    It is DECOUPLED from the mean because variance is translation-invariant: shifting A (or B) by any constant
    vector leaves the term unchanged (`test_variance_match_is_mean_decoupled`). NOTE (honest labelling): this is a
    SYMMETRIC std-MATCHING term (std_A - std_B)^2, NOT VICReg's original one-sided anti-collapse hinge
    max(0, gamma - std) -- matching is the right target for teacher->student KD (reproduce the teacher's dispersion,
    not merely avoid collapse). Only the `sqrt(var+eps)` stabiliser is borrowed from VICReg (finite gradient at zero
    variance, unlike a bare sqrt). Fully differentiable in A (the student's cloud); B (the teacher) is a no-grad target.

    Complementary to `sliced_wasserstein_sq`: SW matches the WHOLE 1-D marginal shape along random directions (it
    already implies matching the variance ALONG those directions), while this term matches the AXIS-ALIGNED
    per-gene variance directly and cheaply -- the explicit scale leg VISReg pairs with the sketch. `eps` keeps the
    gradient finite where a gene is constant in one cloud (e.g. a dropout gene at exactly 0 in every cell).
    """
    if A.dim() != 2 or B.dim() != 2 or A.shape[1] != B.shape[1]:
        raise ValueError(f"variance_match_sq needs (n,d),(m,d) with equal d; got {tuple(A.shape)},{tuple(B.shape)}")
    sa = torch.sqrt(A.var(dim=0, unbiased=False) + eps)     # (d,) per-gene std of the student cloud
    sb = torch.sqrt(B.var(dim=0, unbiased=False) + eps)     # (d,) per-gene std of the teacher cloud
    return ((sa - sb) ** 2).mean()


def delta_corr_loss(pred: torch.Tensor, ctrl: torch.Tensor, target_delta: torch.Tensor,
                    eps: float = 1e-8, tol: float = 1e-9) -> torch.Tensor:
    """L = 1 - Pearson_corr_ACROSS_GENES( mean(pred) - mean(ctrl), target_delta ).

    A METRIC-SHAPED, DIFFERENTIABLE auxiliary that pushes the student's predicted mean-delta PATTERN toward a
    FIXED target delta vector, via exactly the affine-invariant Pearson correlation ACROSS GENES that cell-eval's
    `pearson_delta` scores (`m7_fewshot_distill.pearson_delta_1`). `pred` is a student cell cloud (n,G); `ctrl` is
    the control cloud (m,G) that defines the delta reference; `target_delta` is a precomputed (G,) tensor -- for
    the §6gz Branch-A real-cell reward it is the REAL mean-delta of the SAME perturbation, computed on the TRAIN
    perts only. Gradient flows only through `pred`; `ctrl` and `target_delta` are treated as fixed targets (the
    caller passes a detached `target_delta`; `ctrl.mean(0)` is subtracted as a constant reference).

    The correlation is over the G gene coordinates of the two mean-delta vectors, so the loss is invariant to a
    per-pert affine transform of the student delta (`a*d + b` FOR a > 0; for a < 0 it maps L -> 2 - L, which is
    required so that anti-correlation is penalised) -- exactly the scale/shift `pearson_delta` discards.
    Returns a tensor in [0, 2]; 0 = perfect gene-pattern correlation.

    Note: GRADIENT BLOW-UP AT THE DEAD-STUDENT POINT, and the `tol` guard that fixes it (audit 2026-07-28). An
    earlier version of this docstring claimed the gradient "is bounded ... no 1/sigma inflation" and that a
    degenerate delta gives "no gradient toward a dead/flat student". BOTH WERE FALSE: d/d(pred) carries a
    1/||dpc|| factor, so as the student's centred mean-delta dies the gradient EXPLODES. Measured (G=2000,
    n=256), grad norm w.r.t. `pred` as the student delta's scale shrinks:
        std 1.0 -> 2.3e-2 | 1e-2 -> 2.2e0 | 1e-4 -> 2.3e2 | 1e-6 -> 2.1e4 | exactly 0 -> 5.4e6
    i.e. maximal precisely where the old comment promised zero. That is dangerous here because `--max_grad_norm`
    defaults to 0.0 (clipping OFF) in the production protocol, so one degenerate step can hijack the update and
    poison Adam's second moment for ~1/(1-beta2) ~ 1000 steps.
    `tol` therefore reproduces `m7_fewshot_distill.pearson_delta_1`'s own dead-student convention: when the
    student's centred delta is negligible the correlation is taken to be 0 and this returns a CONSTANT 1.0 with
    NO gradient, instead of a spurious correlation computed out of float noise. `eps` still guards the division.
    (`delta_ccc_loss` below does not need this: its denominator keeps the teacher's variance, so it is bounded --
    measured flat at 1.4e-1 across the whole range above.)

    This is NOT RL machinery: the metric is differentiable, so the 'reward' is a plain auxiliary loss leg -- no
    policy-gradient/sampling needed."""
    dp = pred.mean(0) - ctrl.mean(0)                 # (G,) student mean-delta, grad flows through pred
    dt = target_delta.detach()                       # (G,) FIXED target delta (grad NEVER flows into the target)
    dpc = dp - dp.mean()
    dtc = dt - dt.mean()
    dpc_n, dtc_n = dpc.norm(), dtc.norm()
    # DEAD-STUDENT GUARD (see docstring): match pearson_delta_1 -- correlation := 0, loss := 1.0, NO gradient.
    if float(dpc_n) < tol or float(dtc_n) < tol:
        return torch.ones((), device=dp.device, dtype=dp.dtype)
    num = (dpc * dtc).sum()
    den = dpc_n * dtc_n + eps
    return 1.0 - num / den


def _w2_sq_1d(pa: torch.Tensor, pb: torch.Tensor) -> torch.Tensor:
    """Per-column squared 1-D Wasserstein-2 between the samples in each column of pa (n,k) and pb (m,k).

    Sorts each column; if n == m the sorted samples are already quantile-matched (mean squared difference is
    the exact empirical W2^2). If n != m, both sorted columns are linearly interpolated onto a common grid of
    max(n,m) equi-spaced quantiles first, then differenced -- the standard finite-sample quantile-function L2.
    Returns a (k,) vector of per-direction W2^2. Differentiable (sort gathers, interp is linear).
    """
    n, m = pa.shape[0], pb.shape[0]
    sa = torch.sort(pa, dim=0).values
    sb = torch.sort(pb, dim=0).values
    if n == m:
        return ((sa - sb) ** 2).mean(dim=0)
    q = max(n, m)
    ga = _interp_quantiles(sa, q)
    gb = _interp_quantiles(sb, q)
    return ((ga - gb) ** 2).mean(dim=0)


def _interp_quantiles(s: torch.Tensor, q: int) -> torch.Tensor:
    """Linearly interpolate SORTED columns s (n,k) onto q equi-spaced quantile levels -> (q,k). Differentiable."""
    n = s.shape[0]
    if n == q:
        return s
    src = torch.linspace(0.0, 1.0, n, device=s.device, dtype=s.dtype)     # quantile level of each sorted sample
    tgt = torch.linspace(0.0, 1.0, q, device=s.device, dtype=s.dtype)     # target quantile levels
    idx = torch.searchsorted(src, tgt).clamp(1, n - 1)                    # right bin edge per target level
    lo, hi = idx - 1, idx
    x0, x1 = src[lo], src[hi]
    w = ((tgt - x0) / (x1 - x0).clamp_min(1e-12)).unsqueeze(1)            # (q,1) interp weight
    return s[lo] * (1.0 - w) + s[hi] * w                                  # (q,k)


# =============================================================================================================
# §beyondw  BEYOND-WASSERSTEIN CLOUD DISTANCES -- entropic OT (Sinkhorn) + kernel MMD, as ADDED KD legs on the
# actual student/teacher clouds (NOT the diagonal-Gaussian truncation WKD-F uses). See report/RESULTS_wkdf_
# campaign.md §12 and design/beat_wkdf_loss.md: for a FIRST-MOMENT cross-gene metric (pearson_delta) these differ
# from WKD-F only in the higher-moment/shape residual (Nadjahi CLT => empty for our sliced case), so the honest
# MECHANISTIC PRIOR is TIE-or-LOSE. Cramer's unbiased-gradient advantage does NOT apply because WKD-F is
# closed-form (exact gradients). The value of these arms is a SOLID empirical confirmation with OFFICIAL code.
# =============================================================================================================
def _sq_pairwise_dist(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """SQUARED Euclidean distances between rows of A (n,d) and B (m,d) -> (n,m), via the |a|^2+|b|^2-2a.b expansion.

    The unrooted twin of `_pairwise_dist` (an RBF kernel wants ||x-y||^2 directly, so taking a sqrt then squaring
    would only add a needless eps and a gradient kink at coincident points). Clamped at 0 so tiny negative
    round-off cannot make an RBF kernel exceed 1. Differentiable in both arguments.
    """
    a2 = (A * A).sum(1, keepdim=True)                                     # (n,1)
    b2 = (B * B).sum(1, keepdim=True).transpose(0, 1)                     # (1,m)
    return (a2 + b2 - 2.0 * A @ B.transpose(0, 1)).clamp_min(0.0)


def median_bandwidth(A: torch.Tensor, B: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """The MEDIAN-HEURISTIC RBF bandwidth sigma_med for two clouds A (n,d), B (m,d): sqrt(0.5 * median ||x-y||^2).

    THE STANDARD HEURISTIC (Gretton et al. JMLR'12 §8; Garreau et al. 2017 make it precise). Pool both clouds and
    take the median of ALL pairwise SQUARED distances of the pooled sample, then set sigma^2 = median/2 so that the
    RBF kernel `exp(-||x-y||^2 / (2 sigma^2)) = exp(-1)` at the median separation -- i.e. the kernel is neither
    saturated at 1 nor collapsed to 0 across the bulk of the data, which is what makes MMD sensitive. Returned as a
    0-d tensor (detached: a bandwidth is a fixed kernel hyper-parameter, not a thing to backprop through), on A's
    device/dtype. Used to build the multi-scale set in `multiscale_bandwidths`; the trainer can also override with
    an explicit calibrated list.
    """
    Z = torch.cat([A, B], dim=0).detach()
    d2 = _sq_pairwise_dist(Z, Z)
    n = Z.shape[0]
    off = d2.flatten()[torch.arange(n * n, device=Z.device) % (n + 1) != 0]   # drop the zero diagonal
    med = torch.median(off) if off.numel() > 0 else d2.new_tensor(1.0)
    return torch.sqrt(0.5 * med.clamp_min(eps))


def multiscale_bandwidths(sigma_med: torch.Tensor,
                          mults: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)) -> torch.Tensor:
    """The multi-scale RBF bandwidth SET sigma_med * mults (a 1-D tensor). A SUM/MEAN of RBF kernels at several
    bandwidths is a CHARACTERISTIC kernel (Gretton et al. JMLR'12; the deep-MMD / MMD-GAN standard, Li et al. 2015),
    so the MMD is a proper metric -- 0 iff the two laws coincide -- rather than blind to structure at scales the
    single median bandwidth cannot see. `mults` spans two octaves either side of the median heuristic."""
    return sigma_med * torch.as_tensor(mults, device=sigma_med.device, dtype=sigma_med.dtype)


def mmd_rbf_sq(A: torch.Tensor, B: torch.Tensor, sigmas: torch.Tensor,
               unbiased: bool = True) -> torch.Tensor:
    """Unbiased MMD^2 (Gretton et al. JMLR'12) between clouds A (n,d), B (m,d) with a MULTI-SCALE RBF kernel.

    THE KERNEL. `k(x,y) = mean_s exp(-||x-y||^2 / (2 sigma_s^2))` averaged over the bandwidths in `sigmas` (S,), a
    characteristic multi-scale RBF (see `multiscale_bandwidths`). Bounded in (0, 1], so MMD^2 is bounded and the
    leg needs no separate rescale beyond its calibrated gamma.

    THE ESTIMATOR -- the STANDARD UNBIASED MMD^2 (Gretton et al. JMLR'12, Lemma 6 / eq. for unequal samples):

        MMD_u^2 = 1/(n(n-1)) sum_{i!=j} k(x_i,x_j)  +  1/(m(m-1)) sum_{i!=j} k(y_i,y_j)  -  2/(nm) sum_{i,j} k(x_i,y_j)

    The two SELF terms EXCLUDE the diagonal (i!=j), which is exactly what removes the finite-sample bias: under the
    null (A, B drawn from ONE law) E[MMD_u^2] = 0. The CROSS term is a full (n x m) mean -- x and y are independent
    samples, so it carries no diagonal to drop and is already unbiased. `unbiased=False` gives the biased V-statistic
    (diagonals kept), used only so a test can exhibit the difference. Requires n, m >= 2.

    WHY THIS AS A KD LEG (design/beat_wkdf_loss.md). MMD with a characteristic kernel is a full-distribution
    discrepancy -- ALL moments, not the first two WKD-F's diagonal Gaussian keeps. On the actual clouds it is the
    kernel counterpart of the Sinkhorn arm. Fully differentiable in A (the student cloud); B (teacher) is a no-grad
    target and `sigmas` is a fixed hyper-parameter. Cost O(n*m*S) -- at the trainer's n=m=256, S=5 that is trivial.
    """
    if A.dim() != 2 or B.dim() != 2 or A.shape[1] != B.shape[1]:
        raise ValueError(f"mmd_rbf_sq needs (n,d),(m,d) with equal d; got {tuple(A.shape)},{tuple(B.shape)}")
    n, m = A.shape[0], B.shape[0]
    if n < 2 or m < 2:
        raise ValueError(f"mmd_rbf_sq needs >=2 samples per cloud; got n={n}, m={m}")
    sig = torch.as_tensor(sigmas, device=A.device, dtype=A.dtype).reshape(-1)
    g = 1.0 / (2.0 * sig ** 2)                                            # (S,) inverse-bandwidths gamma_s

    def _kern(d2: torch.Tensor) -> torch.Tensor:                          # mean over scales of exp(-g * d2)
        return torch.exp(-d2.unsqueeze(-1) * g).mean(dim=-1)

    Kaa, Kbb, Kab = _kern(_sq_pairwise_dist(A, A)), _kern(_sq_pairwise_dist(B, B)), _kern(_sq_pairwise_dist(A, B))
    if unbiased:
        aa = (Kaa.sum() - Kaa.diagonal().sum()) / (n * (n - 1))
        bb = (Kbb.sum() - Kbb.diagonal().sum()) / (m * (m - 1))
    else:
        aa, bb = Kaa.mean(), Kbb.mean()
    return aa + bb - 2.0 * Kab.mean()


def sinkhorn_divergence(A: torch.Tensor, B: torch.Tensor, blur: float = 0.05, p: int = 2,
                        scaling: float = 0.9) -> torch.Tensor:
    """Sinkhorn DIVERGENCE S_eps(A,B) between clouds A (n,d), B (m,d), via the OFFICIAL geomloss library.

    NOT REIMPLEMENTED. This is a thin wrapper over `geomloss.SamplesLoss("sinkhorn", p=p, blur=blur, ...)` (Feydy
    et al., *Interpolating between Optimal Transport and MMD using Sinkhorn Divergences*, AISTATS'19 -- the paper's
    own library, github.com/jeanfeydy/geomloss). geomloss returns the DEBIASED Sinkhorn divergence
    `S(A,B) = OT_eps(A,B) - 1/2 OT_eps(A,A) - 1/2 OT_eps(B,B)`, which is >= 0, metrises convergence in law, and has
    S(A,A)=0 EXACTLY (verified in the test) -- so unlike a raw entropic-OT cost it carries no self-bias floor. As
    blur -> 0 it approaches the true (unregularised) W2^p; as blur -> inf it approaches an MMD -- i.e. the Sinkhorn
    and MMD arms are the two ends of ONE family (Feydy §2), which is why the campaign runs both.

    `blur` is the entropic length scale (the regularisation strength, in the SAME units as the ground distance;
    eps = blur^p). It is THE make-or-break knob and is CALIBRATED on VAL, not guessed (§beyondw). `p=2` gives the
    squared-Euclidean ground cost matching WKD-F's W2. `backend="tensorized"` is forced so the call is a pure-torch,
    pykeops-free path (pykeops is not installed here) and is fully differentiable in A (the student cloud); B is a
    no-grad target.

    OFFICIAL-CODE POLICY (feedback: prefer official code; the campaign's standard). geomloss IS the official code
    and is used directly. If it were ever unimportable in an env, the documented fallback is POT's `ot.sinkhorn2`
    (already installed) with the SAME debiasing subtraction -- but that path is NOT taken while geomloss imports.
    """
    try:
        from geomloss import SamplesLoss
    except ImportError as e:                                              # pragma: no cover - env-dependent
        raise ImportError("geomloss is required for the Sinkhorn-divergence KD leg (pip install geomloss). "
                          "Documented fallback: POT ot.sinkhorn2 with self-term debiasing.") from e
    if A.dim() != 2 or B.dim() != 2 or A.shape[1] != B.shape[1]:
        raise ValueError(f"sinkhorn_divergence needs (n,d),(m,d) with equal d; got {tuple(A.shape)},{tuple(B.shape)}")
    loss = SamplesLoss("sinkhorn", p=p, blur=blur, scaling=scaling, backend="tensorized", debias=True)
    return loss(A, B)


def delta_ccc_loss(pred: torch.Tensor, ctrl: torch.Tensor, target_delta: torch.Tensor,
                   eps: float = 1e-8, cb_power: float = 1.0) -> torch.Tensor:
    """L = 1 - CCC_ACROSS_GENES( mean(pred) - mean(ctrl), target_delta )   [Lin's concordance correlation].

    §xcell-ccc. THE OBJECT `pearson_delta` WOULD BE IF IT DID NOT GRANT THE AFFINE GAUGE.
    Lin (*A concordance correlation coefficient to evaluate reproducibility*, Biometrics 45:255-268, 1989):

        CCC(x,y) = 2*Cov(x,y) / ( Var(x) + Var(y) + (mean(x) - mean(y))^2 )  =  rho * C_b
                   rho = Pearson correlation        -- PRECISION: scatter about the best-fit line
                   C_b = 2 s_x s_y / (s_x^2 + s_y^2 + (mu_x - mu_y)^2)
                                                    -- ACCURACY: departure of that line from the 45-degree identity

    so CCC is exactly Pearson TIMES a soft `a=1, b=0` prior. Taking the statistics ACROSS THE G GENES of the
    mean-delta makes `rho` literally the scored `pearson_delta` (cf. `m7_fewshot_distill.pearson_delta_1`),
    with the per-pert scale/shift that the metric discards now PENALISED instead of granted.

    WHY NOT plain `1 - Pearson` (`delta_corr_loss` above): a scale-invariant loss has d L / d ||x_hat|| = 0
    whenever x_hat is parallel to x, so it supplies NO magnitude gradient. X-Cell (Xaira Therapeutics, *Scaling
    Causal Perturbation Prediction Across Diverse Cellular Contexts via Diffusion Language Models*, bioRxiv
    10.64898/2026.03.18.712807) instrumented per-loss gradient RMS and found exactly this: their Pearson/cosine
    legs carried <5% of total gradient versus 20-40% for CCC, and "diluted the MMD gradient without fixing
    collapse". Their large models showed CONSERVATIVE COLLAPSE -- correct direction, suppressed magnitude
    (rho = ||d_mu_hat|| / ||d_mu|| ~ 0.17-0.22). Swapping Pearson -> CCC (+ the norm penalty below) moved their
    one-factor ablation DE-r 0.050 -> 0.123 and rho_hat 0.22 -> 0.32 (their Table A1, 1.75B, Replogle-Nadig).
    Locally this predicts our own two numbers: §6gz-metalign-SCREEN measured `metalign ALONE` -0.040 (collapse)
    and `WKD-F + metalign` only +0.0075 +- 0.0067 (dilution).

    IMPLEMENTATION GOTCHA (X-Cell's printed Eq. A31 is ill-typed for vectors -- do not copy it literally). The
    accuracy term is the SQUARED DIFFERENCE OF THE TWO GENE-MEANS,
        ( mean_g(d_hat) - mean_g(d_t) )^2          <- correct, a scalar location offset
    NOT the mean of squared per-gene differences,
        mean_g( (d_hat_g - d_t_g)^2 )              <- WRONG: that is an MSE and destroys the rho * C_b identity.

    Population (biased, 1/G) moments are used, which is Lin's definition and keeps the identity exact.
    Gradient flows through `pred` only; `ctrl` and `target_delta` are fixed references (caller passes a detached
    `target_delta`). Returns a tensor in [0, 2]; 0 = perfect concordance. `eps` guards a degenerate flat delta.
    """
    dp = pred.mean(0) - ctrl.mean(0)                 # (G,) student mean-delta, grad flows through pred
    dt = target_delta.detach()                       # (G,) FIXED target delta
    mp, mt = dp.mean(), dt.mean()
    dpc, dtc = dp - mp, dt - mt
    var_p = (dpc * dpc).mean()
    var_t = (dtc * dtc).mean()
    cov = (dpc * dtc).mean()
    if cb_power == 1.0:
        # Lin's CCC exactly -- the historical path, kept bit-identical (no pow, no extra op).
        return 1.0 - 2.0 * cov / (var_p + var_t + (mp - mt) ** 2 + eps)
    # §ccc-lambda TUNABLE PRECISION/ACCURACY BALANCE. Lin's identity is CCC = rho * C_b, with rho the Pearson
    # PRECISION factor and C_b the ACCURACY factor (how far the best-fit line sits from the 45-degree identity).
    # Full CCC gives C_b weight exactly 1. Measured on this task, that axis is NON-MONOTONIC:
    #   C_b weight 0   (pure Pearson)              -> scale-blind, dilutes; +0.0075 at best (§6gz-metalign-SCREEN)
    #   C_b weight 1   (Lin's CCC)                 -> ties, -0.0007 +- 0.0022 (n=3)
    #   accuracy-dominated (the norm-ratio penalty) -> CATASTROPHIC, -0.2978
    # Three bracketing points with the middle one best implies an INTERIOR optimum that no published form
    # exposes, so generalise: L = 1 - rho * C_b^lambda. lambda=0 recovers Pearson, lambda=1 recovers Lin's CCC,
    # and lambda in (0,1) buys some scale-sensitivity without the collapse the pure accuracy penalty causes.
    # C_b > 0 always (it is a ratio of positive quantities), so the power is well defined; rho may be negative,
    # which is correct -- anti-correlation must stay penalised.
    sp, st = torch.sqrt(var_p + eps), torch.sqrt(var_t + eps)
    rho = cov / (sp * st + eps)
    c_b = 2.0 * sp * st / (var_p + var_t + (mp - mt) ** 2 + eps)
    return 1.0 - rho * c_b.clamp_min(eps) ** cb_power


def delta_norm_ratio_loss(pred: torch.Tensor, ctrl: torch.Tensor, target_delta: torch.Tensor,
                          eps: float = 1e-8) -> torch.Tensor:
    """L = (1 - ||mean(pred)-mean(ctrl)||_2 / (||target_delta||_2 + eps))^2 -- the ANTI-COLLAPSE penalty.

    §xcell-ccc. X-Cell's `L_rho` (their Eq. A34). Directly penalises CONSERVATIVE COLLAPSE: a student that gets
    the perturbation DIRECTION right but systematically under-shoots its MAGNITUDE. An affine-invariant metric
    such as `pearson_delta` silently permits this (it quotients the scale out), so nothing in a correlation-only
    objective pushes the delta norm back up -- which is why X-Cell measured rho = ||d_mu_hat||/||d_mu|| ~ 0.17-0.22
    in their 3.5B runs, i.e. deltas ~5x too small while direction was already correct.

    Complementary to `delta_ccc_loss` rather than redundant: CCC's C_b term penalises a location/scale mismatch
    of the CENTRED gene profile, while this term constrains the OVERALL delta norm. X-Cell run them together at
    equal weight. Uncentred L2 norms, per their Eq. A34.

    Gradient flows through `pred` only. Non-negative; 0 iff the student's delta norm matches the target's.
    """
    dp = pred.mean(0) - ctrl.mean(0)
    dt = target_delta.detach()
    ratio = dp.norm() / (dt.norm() + eps)
    return (1.0 - ratio) ** 2
