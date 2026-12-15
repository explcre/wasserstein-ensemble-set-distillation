"""VELOCITY-FIELD (flow-matching) DISTILLATION of a perturbation FM into a small student -- the §6gj FLAGSHIP.

===============================================================================================================
THE IDEA, AND WHY IT IS NOT THE ENERGY-KD INCUMBENT
===============================================================================================================
The audited harness (m7/m8) distils STATE by matching only the teacher's ENDPOINT perturbed-cell CLOUD with the
energy distance (`set_distill/energy`). That is a single, weak, high-variance set-level signal, and it is exactly
what FAILED to transfer to UNSEEN drugs (§6fz inductive distilled-realtrain = -0.08 N.S.). This module matches the
teacher's VELOCITY FIELD along a control->perturbed transport, evaluated ON THE STUDENT'S OWN TRAJECTORY -- a
dense, per-state, on-policy signal that should be more sample-efficient AND transfer better inductively (it copies
the transport DYNAMICS, not just the outputs).

NOVELTY GUARD + PROVENANCE (§6ge/§6gj; verified against repos/state). STATE is a DIRECT set-TRANSITION predictor
(control cloud -> perturbed cloud) trained with geomloss `SamplesLoss("energy")` -- an energy/OT DISTRIBUTIONAL
loss on the ENDPOINT cell cloud. It has NO velocity field, NO ODE, NO continuous flow anywhere; even Arc's
`old_neural_ot.py` uses OT only AS A LOSS (energy/Sinkhorn on the OUTPUT cloud), still endpoint prediction, still
not a flow. So this module is NOT "fixing" or "extracting" a velocity STATE already has -- STATE never computes
one. We CONSTRUCT a conditional-flow-matching velocity as OUR OWN modeling choice, from the teacher's transport
(control -> teacher-predicted-perturbed interpolation), which is why the CFM citation below is load-bearing: it is
what makes the constructed target principled rather than an ad-hoc finite difference. The DISTINCTIONS to state in
any writeup: (a) STATE / old_neural_ot = endpoint matching (OT/energy AS LOSS); (b) ours = a velocity FIELD the
student integrates as an ODE (OT/energy appears here only as the CFM COUPLING and as the endpoint regulariser,
never as a novelty claim). The energy distance is NOT ours (STATE owns MMD/energy; §6ge); we never claim
Sinkhorn>energy (settled against us in high-dim). The NOVEL object is solely the DISTILLATION MECHANISM: a
velocity/flow objective for teacher->student single-cell KD, which the §6gj audit verified is un-scooped.

===============================================================================================================
1. THE TEACHER VELOCITY TARGET -- a principled CONDITIONAL FLOW MATCHING construction, not a hack
===============================================================================================================
STATE is a TRANSITION MAP (control cloud -> perturbed cloud), not a continuous flow, so it has no native velocity.
We build one with Conditional Flow Matching (Lipman et al., "Flow Matching for Generative Modeling", 2210.02747;
Tong et al., "Conditional Flow Matching / OT-CFM", 2302.00482):

  * pair a control cell x0 with a teacher-predicted perturbed cell x1 (the coupling; see PAIRING below),
  * the conditional probability path is the linear (displacement) interpolant  x_t = (1-t)*x0 + t*x1,  t~U(0,1),
  * whose conditional velocity is CONSTANT along the path:   v_theta(x_t, t | x0, x1) = x1 - x0.

That is the target vector field. Its marginal (the field the student learns) is v*(x,t) = E[x1-x0 | x_t = x], the
Benamou-Brenier constant-speed transport from the control law to the teacher-perturbed law -- a FAITHFUL flow
surrogate for STATE's transition map, because with OT pairing (below) the interpolation IS the McCann displacement
geodesic in Wasserstein-2. Linear interpolation is therefore a fair flow, not an ad-hoc choice.

PAIRING (OT vs random), justified:
  * `ot` (DEFAULT): minibatch exact optimal transport (Hungarian on the squared-Euclidean cost) between the
    control batch and the teacher batch -- OT-CFM (Tong 2302.00482; Pooladian et al. 2304.14772). It STRAIGHTENS
    the paths (lower-variance target, straighter marginal field => fewer ODE steps at eval, better sample
    efficiency), and it is the coupling the single-cell transport literature uses (CellOT, Bunne 2022; MFM
    2405.14780). It gives the McCann displacement map.
  * `random`: independent coupling (Lipman independent CFM). A valid CFM (correct marginals) but a curvier field.
    Kept as an ablation to show OT is doing work, not as the headline.

===============================================================================================================
2. ON-POLICY (the whole point) vs off-policy CFM
===============================================================================================================
  * `onpolicy` (DEFAULT): the state x_t at which the velocity is matched is the STUDENT'S OWN trajectory --
    integrate the student ODE from x0 to time t (a few detached Euler substeps), then match v_phi(x_t^phi, t) to
    the conditional target x1-x0. This is GKD-STYLE ON-POLICY MATCHING (Agarwal et al., "GKD", 2306.13649: query
    the teacher target on STUDENT-sampled states) lifted to a continuous velocity field -- the single-cell analogue
    of on-policy sequence KD. Its FIXED POINT coincides with a straightened/rectified flow (cf. Liu et al.,
    "Rectified Flow", 2209.03003), but note we do NOT run Liu's literal reflow (iterative re-coupling by full ODE
    simulation): we keep the teacher's OT coupling as the target and evaluate it on the student trajectory, with
    the lam*endpoint-energy anchor (below) keeping the marginal correct. The rollout is DETACHED (stop-grad through
    the sampler, as in GKD / score-distillation): gradient flows only through the final velocity evaluation, so
    this is a clean per-state regression, not backprop-through-time.
  * `cfm`: the off-policy straight interpolant x_t = (1-t)*x0 + t*x1. Standard CFM. The ablation the on-policy arm
    must beat to justify "on-policy".

===============================================================================================================
3. LOSS  and  4. ODE EVAL
===============================================================================================================
  L = E_{x_t~student, t~U(0,1)} || v_phi(x_t,t) - (x1-x0) ||^2   +   lambda * E-dist( ODE-sampled endpoint, target )

The endpoint term (`set_distill/energy`, the SAME discrepancy the incumbent uses) integrates the student ODE from
control fully to t=1 and anchors the marginal cell cloud -- the object cell-eval scores -- so on-policy drift is
regularised. At EVAL, perturbed cells are generated by integrating dx/dt = v_phi(x,t) from the (held-out line's)
control cells with Euler or Heun -- `ode_sample`.

CAPACITY FAIRNESS. `VelocityStudent` reuses the teacher's OWN class at the SAME `state_xs` size as the energy-KD
`StateSetStudent` (identical core param count), plus only a small sinusoidal time-embedding MLP -- reported by
`n_params()` so the comparison is apples-to-apples. The control CONTEXT enters, exactly as for STATE, through the
ODE's INITIAL CONDITION (the held-out control cells), so the field itself is Markovian v_phi(x,t|pert) -- the
correct form for an ODE sampler.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from energy import energy_distance_torch, sliced_wasserstein_sq  # set_distill is on sys.path (m7/m8 add it)


# =============================================================================================================
# TIME EMBEDDING + THE VELOCITY STUDENT
# =============================================================================================================
def sinusoidal_time_embed(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Standard transformer/diffusion sinusoidal embedding of a (b,) time vector -> (b, dim).

    Frequencies are geometric over [1, 1e4], matching the DDPM/flow-matching convention. `dim` is even.
    """
    t = t.reshape(-1).float()
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device).float() / max(half - 1, 1))
    ang = t[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros(len(t), 1, device=t.device)], dim=1)
    return emb


class VelocityStudent(nn.Module):
    """v_phi(x, t | pert): the teacher's OWN set-transformer class as a VELOCITY NET (§6gj).

    Reuses `build_small_state(size, predict_residual=False)` (raw projection, NOT residual-to-basal so the field
    is not biased toward zero-delta) and replaces the count-space `relu` (state_transition.py:516) with Identity
    so a velocity may be NEGATIVE. The current state x_t enters as `ctrl_cell_emb` (processed with STATE's own
    bidirectional set attention across the cell population); time enters as a sinusoidal embedding projected to
    gene space and ADDED to x_t (leaves the core untouched, adds only a tiny MLP); the perturbation enters as the
    one-hot `pert_emb`, exactly as `StateSetStudent`. Same `forward` set-contract (any k, no padding).
    """

    def __init__(self, n_perts: int, dim: int = 2000, size: str = "xs", cell_set_len: int = 256,
                 time_embed_dim: int = 128):
        super().__init__()
        import sys, os
        sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments")]
        from state_arch_student import build_small_state

        self.dim = dim
        self.n_perts = n_perts
        self.cell_set_len = cell_set_len
        self.pert_dim = max(n_perts, 2)
        self.batch_dim = 8
        self.time_embed_dim = time_embed_dim
        self.core = build_small_state(size, gene_dim=dim, pert_dim=self.pert_dim, batch_dim=self.batch_dim,
                                      cell_set_len=cell_set_len, predict_residual=False)
        self.core.relu = nn.Identity()               # velocities are signed; disable STATE's count-space ReLU
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, time_embed_dim), nn.SiLU(), nn.Linear(time_embed_dim, dim))
        nn.init.normal_(self.time_mlp[-1].weight, std=1e-2)   # start near a null time contribution
        nn.init.zeros_(self.time_mlp[-1].bias)

    def forward(self, x: torch.Tensor, t, pert_idx: int) -> torch.Tensor:
        """(k, dim) states at scalar time `t` -> (k, dim) velocities, with set attention across the k cells."""
        n = x.shape[0]
        if not torch.is_tensor(t):
            t = torch.tensor(float(t), device=x.device, dtype=x.dtype)
        tvec = self.time_mlp(sinusoidal_time_embed(t, self.time_embed_dim).to(x.dtype))   # (1, dim) or (k, dim)
        x_in = x + tvec                                                                    # broadcast add
        pert = torch.zeros(n, self.pert_dim, device=x.device, dtype=x.dtype)
        pert[:, pert_idx] = 1.0
        batch = torch.zeros(n, self.batch_dim, device=x.device, dtype=x.dtype)
        out = self.core({"ctrl_cell_emb": x_in, "pert_emb": pert, "batch": batch}, padded=False)
        y = out[0] if isinstance(out, (tuple, list)) else out
        return y.reshape(n, -1)

    def n_params(self) -> float:
        """Millions of TRAINABLE params (llama's frozen embed_tokens excluded, as in StateSetStudent)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad) / 1e6


# =============================================================================================================
# COUPLING, ON-POLICY STATE, ODE SAMPLING  -- the CFM machinery
# =============================================================================================================
def ot_couple(x0: torch.Tensor, x1: torch.Tensor, mode: str = "ot") -> torch.Tensor:
    """Return an index vector `p` (len = len(x0)) so that x1[p][i] is paired with x0[i].

    `ot`     : minibatch EXACT optimal transport -- Hungarian assignment on the squared-Euclidean cost (OT-CFM,
               Tong 2302.00482). Straightens the interpolation paths (McCann displacement coupling).
    `random` : identity pairing. Because x0 and x1 are drawn as INDEPENDENT minibatches, row-i<->row-i already IS
               an independent coupling (Lipman independent CFM). The ablation that shows OT is doing work.
    """
    n = x0.shape[0]
    if mode == "random":
        return torch.arange(n, device=x1.device)
    if mode != "ot":
        raise ValueError(f"unknown pairing {mode!r} (ot | random)")
    from scipy.optimize import linear_sum_assignment
    with torch.no_grad():
        C = torch.cdist(x0, x1) ** 2                       # (n, n) squared-Euclidean transport cost
        _, col = linear_sum_assignment(C.detach().cpu().numpy())
    return torch.as_tensor(col, device=x1.device, dtype=torch.long)


def onpolicy_state(G: VelocityStudent, x0: torch.Tensor, pert_idx: int, t: float, roll_steps: int) -> torch.Tensor:
    """The STUDENT's own state at time `t`: integrate its ODE from x0 with `roll_steps` DETACHED Euler substeps.

    Stop-grad through the rollout (as in GKD on-policy KD / score-distillation): the returned state carries NO
    gradient, so the velocity loss is a clean per-state regression at a state the student actually visits.
    """
    with torch.no_grad():
        if roll_steps <= 0 or t <= 0:
            return x0
        x = x0
        dt = t / roll_steps
        for k in range(roll_steps):
            x = x + dt * G(x, k * dt, pert_idx)
        return x


def ode_sample(G: VelocityStudent, ctrl: torch.Tensor, pert_idx: int, n_steps: int = 10,
               method: str = "euler", grad: bool = False, nonneg: bool = False,
               bound: str = "none") -> torch.Tensor:
    """Generate perturbed cells: integrate dx/dt = v_phi(x,t) from control `ctrl` over t in [0,1].

    `euler` (default) or `heun` (2nd-order, one extra velocity eval per step). `grad=True` keeps the graph (for
    the endpoint energy term during training); the eval path uses `grad=False` under `torch.no_grad`.

    `nonneg=True` clamps the FINAL endpoint to [0, inf) -- expression is log1p, so a valid cell is >= 0, exactly
    the constraint STATE's count-space ReLU enforces for the energy-KD student (§6gr). Use ONLY at emission, never
    on the training endpoint-energy anchor (a ReLU there would zero the gradient in the negative region, so the
    field would never learn to STOP drifting negative -- the anchor must penalise negatives via energy distance).
    """
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        x = ctrl
        dt = 1.0 / n_steps
        for k in range(n_steps):
            t = k * dt
            v = G(x, t, pert_idx)
            if method == "heun" and k < n_steps:
                x_pred = x + dt * v
                v2 = G(x_pred, t + dt, pert_idx)
                x = x + 0.5 * dt * (v + v2)
            elif method == "euler":
                x = x + dt * v
            else:
                raise ValueError(f"unknown ODE method {method!r} (euler | heun)")
        # §6gr/§6gt HONESTY DIAGNOSTIC. Measure the RAW field's validity (fraction of values < 0) BEFORE any bound
        # is applied -- this is the load-bearing "did the field LEARN to produce valid (>=0) endpoints?" telemetry.
        # It MUST be taken pre-bound: softplus/relu map everything >=0, so measuring post-bound always reports ~0%
        # and silently defeats the diagnostic (audit §6gt). `nonneg` or any `bound` triggers the report.
        if nonneg or bound in ("softplus", "relu"):
            neg = float((x < 0).float().mean())
            if neg > 0.05:                                   # large => the field is still drifting negative
                print(f"[ode_sample] WARN {100*neg:.1f}% of RAW generated values <0 before bound "
                      f"(field undertrained?)", flush=True)
        # §6gt VARIATION: `bound="softplus"` is a SMOOTH non-negativity applied in the endpoint anchor at TRAIN time
        # too (gradient flows for x<0, unlike relu), so the field LEARNS to produce valid endpoints instead of the
        # clamp merely hiding negatives at emission. `nonneg`/relu is the hard emission-only clamp (§6gr). NOTE the
        # softplus ln2 offset: softplus(0)=0.693, so a truly-zero (dropout) gene is inflated ~0.69 -- watch the
        # sparse-gene means; the endpoint-energy anchor (lam) is what pushes those raw values negative to cancel it.
        if bound == "softplus":
            x = torch.nn.functional.softplus(x)
        elif bound == "relu":
            x = x.clamp_min(0.0)
        if nonneg:
            x = x.clamp_min(0.0)                             # hard safety clamp (a no-op after softplus/relu)
        return x


def flow_step_loss(G, x0, x1_cloud, pert_idx, t, ctrl_pool, *, pairing="ot", rollout="onpolicy",
                   roll_steps=4, lam=0.1, end_steps=4, end_method="euler", bound="none", lam_shape=0.0,
                   sw_nproj=50):
    """One velocity-distillation training loss at scalar time `t`.

    x0        : (b, dim) control batch (the trajectory origins).
    x1_cloud  : (m, dim) the teacher's (or real) perturbed cells for this drug -- the endpoint law.
    ctrl_pool : (P, dim) control pool for the endpoint term's fresh trajectory origins.
    `bound`   : §6gt endpoint parametrisation for the anchor's ODE endpoint. "none" (DEFAULT, byte-identical to
                the prior code) integrates the raw field. "softplus" wraps the endpoint in a SMOOTH non-negativity
                (softplus) so the anchor's energy target is the SAME transform used at emission and the field
                LEARNS to produce valid (>=0) endpoints -- crucially gradient still flows for x<0 (softplus'>0),
                unlike a hard relu clamp which would zero it and never teach the field to stop drifting negative.
    `lam_shape` (§6gx-opd -- the VISReg-inspired OPD term): weight of a MEAN-DECOUPLED Sliced-Wasserstein SHAPE
                anchor on the SAME ODE-generated endpoint cloud the energy anchor uses. The VISReg shape term
                (`sliced_wasserstein_sq`, the arm that beat linear on the offline KD side, §6gt=0.724) supervises
                the ON-POLICY generated cloud: l_shape = SW( center(ode_endpoint), center(teacher_cloud) ), where
                center = subtract per-cloud mean so the term is PURE shape (mean/scale is left to the energy anchor
                and the perturb_mean/linear baseline). It ADDS to (lam>0) or REPLACES (lam=0) the energy endpoint
                anchor. **lam_shape==0 (DEFAULT) draws NO extra RNG and is byte-identical to the prior velocity
                path** (the SW's `torch.randn` slices are drawn only when lam_shape>0). Grad flows through the ODE
                (xe is `grad=True`), so this is a genuine on-policy shape objective on the student's own trajectory.
    `sw_nproj`: number of random 1-D slices for the SW estimator (only consulted when lam_shape>0).
    Returns (loss, {"vel":.., "end":.., "shape":..}) -- vel = ||v_phi-(x1-x0)||^2, end = endpoint energy (or 0),
    shape = mean-decoupled sliced-Wasserstein^2 on the generated endpoint cloud (or 0).
    """
    b = x0.shape[0]
    x1 = x1_cloud[torch.randint(0, len(x1_cloud), (b,), device=x0.device)]
    x1 = ot_couple_apply(x0, x1, pairing)
    u = x1 - x0                                             # the CONDITIONAL velocity target (constant on path)
    if rollout == "cfm":
        xt = (1.0 - t) * x0 + t * x1                        # off-policy straight interpolant
    elif rollout == "onpolicy":
        xt = onpolicy_state(G, x0, pert_idx, t, roll_steps)  # student's own (detached) trajectory
    else:
        raise ValueError(f"unknown rollout {rollout!r} (onpolicy | cfm)")
    v = G(xt, t, pert_idx)
    l_vel = ((v - u) ** 2).mean()                          # per-coordinate MSE (standard CFM loss scale)
    l_end = torch.zeros((), device=x0.device)
    l_shape = torch.zeros((), device=x0.device)
    if lam > 0 or lam_shape > 0:
        # ONE ODE-generated endpoint cloud + ONE teacher sample, SHARED by the energy and shape anchors so no extra
        # RNG is drawn for the shape term (lam_shape==0 => this whole block is exactly the prior `if lam>0` block).
        x0e = ctrl_pool[torch.randint(0, len(ctrl_pool), (b,), device=x0.device)]
        # §6gt: the anchor integrates to the endpoint through the SAME `bound` used at emission, so with
        # bound="softplus" the field is trained to make softplus(endpoint) match the teacher cloud (grad-safe).
        xe = ode_sample(G, x0e, pert_idx, n_steps=end_steps, method=end_method, grad=True, bound=bound)
        tgt = x1_cloud[torch.randint(0, len(x1_cloud), (b,), device=x0.device)]
        if lam > 0:
            l_end = energy_distance_torch(xe, tgt)
        if lam_shape > 0:
            # §6gx-opd VISReg SHAPE anchor: subtract each cloud's own mean (PURE shape, mean-decoupled), then the
            # sliced-Wasserstein^2 between the CENTERED generated endpoint cloud and the CENTERED teacher cloud.
            # Grad flows through the ODE endpoint xe (grad=True) -> a genuine on-policy shape signal (audit item).
            xe_c = xe - xe.mean(dim=0, keepdim=True)
            tgt_c = tgt - tgt.mean(dim=0, keepdim=True)
            l_shape = sliced_wasserstein_sq(xe_c, tgt_c, n_proj=sw_nproj)
    return (l_vel + lam * l_end + lam_shape * l_shape,
            {"vel": float(l_vel), "end": float(l_end), "shape": float(l_shape)})


def ot_couple_apply(x0: torch.Tensor, x1: torch.Tensor, mode: str) -> torch.Tensor:
    """x1 reordered so row i pairs with x0[i] (thin wrapper over `ot_couple`, kept separate for testability)."""
    return x1[ot_couple(x0, x1, mode)]


# =============================================================================================================
# THE TRAINER -- mirrors m7.train_multidrug_matched (control pools, cloud sampling, best-val), swaps the loss.
# =============================================================================================================
def train_multidrug_velocity(clouds, ctrl_pools, dim, n_drugs, steps, bs, device, seed, size,
                             *, pairing="ot", rollout="onpolicy", roll_steps=4, lam=0.1, end_steps=4,
                             end_method="euler", eval_steps=10, val_frac=0.0, eval_every=1000,
                             val_pert_idx=None, cell_set_len=256, wb=None,
                             val_target="own", val_real_clouds=None, bound="none", lam_shape=0.0):
    """ONE velocity-net student over many (drug, source) clouds, each with ITS OWN control pool.

    Structure mirrors `m7.train_multidrug_matched` (same cloud list `(drug_idx, cells, source, ctrl_key)`, same
    per-pool control pairing so a training-line/plate delta is never learned as a batch offset, same uniform
    cloud draw, same optional BEST-VAL selection). ONLY the per-step loss and the student change:
      * student = `VelocityStudent` at `size` (== the energy-KD state_xs core, +time MLP) instead of StateSetStudent;
      * loss    = `flow_step_loss` (on-policy velocity match + endpoint energy) instead of energy-only `kd_loss`.

    BEST-VAL criterion = the ENDPOINT ENERGY on a held-out CELL slice of the TRAIN-pert clouds (same object as the
    energy arm's selector and the thing cell-eval scores), so best-val is comparable across distill modes. The
    VelocityStudent forward is DETERMINISTIC (no generative noise), so validation consumes no training RNG and
    needs no save/reseed dance. The val slice is a within-cloud CELL holdout of ELIGIBLE (train-pert) clouds only,
    matching the energy path's leak-free selection; `val_pert_idx=None` => every cloud eligible (correct for the
    inductive / cross-line runs, where every training cloud is already a train pert/line).

    `bound` (§6gt endpoint parametrisation): "none" (DEFAULT, byte-identical) integrates the raw ODE endpoint;
    "softplus" applies a SMOOTH non-negativity to the endpoint in the anchor (grad-safe), the val criterion and
    (via the caller) at emission, so the field LEARNS to produce valid (>=0) endpoints instead of the emission
    clamp merely hiding negatives. Passed through to `flow_step_loss` and the val `ode_sample`.

    `lam_shape` (§6gx-opd VISReg-inspired OPD): weight of a MEAN-DECOUPLED Sliced-Wasserstein SHAPE anchor on the
    ODE-generated endpoint cloud (l = vel + lam*energy(endpoint,teacher) + lam_shape*SW(center(endpoint),
    center(teacher))). Fuses the on-policy flow-matching velocity loss with the VISReg shape term that beat the
    linear baseline offline (§6gt). ADDS to (lam>0) or REPLACES (lam=0) the energy endpoint anchor. **lam_shape==0
    (DEFAULT) is byte-identical to the prior velocity path** (no extra RNG is drawn). The best-val criterion is
    left as the endpoint ENERGY (the cell-eval-aligned selector), unchanged, so best-val stays comparable across
    velocity modes regardless of the training loss. Passed through to `flow_step_loss`.

    OPTION B (`val_target="real"`, §6gd) mirrors m7 exactly. `val_target="own"` (DEFAULT) is BYTE-IDENTICAL to the
    pre-option-B code (all new logic gated behind `val_target=="real"`). With `val_target="real"` the caller passes
    `val_real_clouds` (the REAL cells of the train perts/lines, ALWAYS real regardless of arm); the endpoint-energy
    best-val criterion is scored against a held-out slice of THOSE real cells for EVERY arm, so the distilled arm --
    trained on its FULL teacher clouds -- is selected on REAL-cell fidelity. Leak-free by the same rule: teacher
    clouds are trained in full (they never contain the real val cells); a REAL cloud drops its val slice.
    """
    from m5_fair_distillation import can_validate                 # the audited val-feasibility rule, reused

    if val_target not in ("own", "real"):
        raise ValueError(f"val_target must be 'own' or 'real', got {val_target!r}")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    G = VelocityStudent(n_drugs, dim=dim, size=size, cell_set_len=cell_set_len).to(device)
    opt = torch.optim.Adam(G.parameters(), lr=1e-3)
    C = {k: torch.tensor(v, device=device) for k, v in ctrl_pools.items()}
    T_all = [(int(d), torch.tensor(x, device=device), s, k) for d, x, s, k in clouds if len(x) > 0]
    if not T_all:
        return G
    missing = {k for _, _, _, k in T_all} - set(C)
    if missing:
        raise RuntimeError(f"cloud(s) reference control pools that do not exist: {sorted(missing)}")

    # ---- validation split: a within-cloud CELL holdout of TRAIN-pert clouds ONLY (mirrors m7) ----------------
    eligible = (lambda d: (val_pert_idx is None or d in val_pert_idx))
    T, V = [], []                                   # T: [(d,cells,source,key)]; V: [(d,valcells,key)]
    if val_frac > 0 and val_target == "real":
        # ===== OPTION B (§6gd): validate EVERY arm on a held-out slice of the SHARED REAL train cells (mirrors m7)
        vr = [(int(d), torch.tensor(x, device=device), s, k)
              for d, x, s, k in (val_real_clouds or []) if len(x) > 0]
        vmiss = {k for _, _, _, k in vr} - set(C)
        if vmiss:
            raise RuntimeError(f"val_real_clouds reference control pools that do not exist: {sorted(vmiss)}")
        elig_sizes = [len(x) for d, x, _, _ in vr if eligible(d)]
        if elig_sizes and all(can_validate(n, val_frac) for n in elig_sizes):
            keep = {}                               # (drug,key) -> train-side keep slice of a REAL cloud
            for d, x, s, k in vr:
                if eligible(d):
                    n_val = int(round(len(x) * val_frac))
                    perm = torch.randperm(len(x),
                                          generator=torch.Generator(device="cpu").manual_seed(seed)).to(x.device)
                    V.append((d, x[perm[:n_val]], k))
                    keep[(d, k)] = x[perm[n_val:]]
            for d, x, s, k in T_all:                # teacher clouds full; a REAL cloud drops its val slice
                T.append((d, keep[(d, k)], s, k) if (s == "real" and (d, k) in keep) else (d, x, s, k))
        else:
            T = T_all
    elif val_frac > 0:
        elig_sizes = [len(x) for d, x, _, _ in T_all if eligible(d)]
        if elig_sizes and all(can_validate(n, val_frac) for n in elig_sizes):
            for d, x, s, k in T_all:
                if eligible(d):
                    n_val = int(round(len(x) * val_frac))
                    perm = torch.randperm(len(x),
                                          generator=torch.Generator(device="cpu").manual_seed(seed)).to(x.device)
                    V.append((d, x[perm[:n_val]], k))
                    T.append((d, x[perm[n_val:]], s, k))
                else:
                    T.append((d, x, s, k))
        else:
            T = T_all
    else:
        T = T_all
    use_val = bool(V)

    if use_val:
        vgen = torch.Generator(device="cpu").manual_seed(seed + 4242)
        vctrl = {}
        for k in sorted({kk for _, _, kk in V}, key=repr):
            pool = C[k]
            vctrl[k] = pool[torch.randint(0, len(pool), (min(bs, len(pool)),), generator=vgen).to(pool.device)]

        def val_energies():
            """Endpoint energy per held-out cloud: ODE-sample from the fixed val controls, energy vs held cells."""
            G.eval()
            with torch.no_grad():
                # §6gt: the val criterion integrates through the SAME `bound` as training/emission, so best-val
                # selects the checkpoint whose BOUNDED (deployed) endpoint best matches the held-out cells.
                L = [float(energy_distance_torch(
                        ode_sample(G, vctrl[k], d, n_steps=eval_steps, method=end_method, bound=bound),
                        v[:min(len(v), bs)]))
                     for d, v, k in V]
            G.train()
            return L

        snap = lambda: {kk: vv.detach().clone() for kk, vv in G.state_dict().items()}
        scale0 = val_energies()
        if not all(np.isfinite(s) for s in scale0):
            raise RuntimeError(f"validation energy is not finite at step 0 ({scale0}) -- refusing to select a "
                               f"checkpoint on a broken criterion")
        scale0 = [s if abs(s) > 1e-8 else 1.0 for s in scale0]
        trace = [1.0]
        best = {"loss": 1.0, "step": 0, "state": snap()}

        def val_score():
            return float(np.mean([l / s for l, s in zip(val_energies(), scale0)]))

    # uniform cloud draw when balanced (matches m7's fast path); velocity clouds are balanced 1/drug/source too
    from m6_state_protocol import cloud_weights
    w = cloud_weights([(d, None, s) for d, _, s, _ in T])
    uniform = bool(np.allclose(w, w[0]))
    import time as _time
    _t0 = _time.time()
    for step in range(1, steps + 1):
        if step % 500 == 0:                              # §6gj step-rate telemetry (diagnose the 13x slowdown)
            _r = step / max(_time.time() - _t0, 1e-9)
            print(f"[flow] step {step}/{steps}  {_r:.1f} steps/s  ({1000/_r:.0f} ms/step)", flush=True)
        i = int(rng.integers(0, len(T))) if uniform else int(rng.choice(len(T), p=w))
        d, t_cloud, _, k = T[i]
        b = min(bs, len(t_cloud))
        pool = C[k]
        x0 = pool[torch.randint(0, len(pool), (b,), device=device)]
        t = float(rng.random())                                  # t ~ U(0,1), per-batch scalar (clean set attention)
        loss, parts = flow_step_loss(G, x0, t_cloud, d, t, pool, pairing=pairing, rollout=rollout,
                                     roll_steps=roll_steps, lam=lam, end_steps=end_steps, end_method=end_method,
                                     bound=bound, lam_shape=lam_shape)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if wb is not None:
            wb.log({"train/loss": float(loss), "train/vel": parts["vel"], "train/endpoint_energy": parts["end"],
                    "train/shape_sw": parts["shape"]}, step=step)
        if use_val and (step % eval_every == 0 or step == steps):
            vl = val_score()
            trace.append(vl)
            if wb is not None:
                wb.log({"val/energy_norm": float(vl)}, step=step)
            if vl < best["loss"]:
                best.update(loss=vl, step=step, state=snap())

    if use_val:
        G.load_state_dict(best["state"])
        G._best_step = best["step"]
        G._best_val = best["loss"]
        G._val_trace = trace
    return G
